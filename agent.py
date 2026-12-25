import time
from typing import Annotated, List, Optional, TypedDict
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from tools import ALL_TOOLS
from safety import SafetyGuard
from logger import TrajectoryLogger

load_dotenv()


# ==============================================================================
# 1. Pydantic-модель для структурованої відповіді та Стан графа
# ==============================================================================
class AgentResponse(BaseModel):
    answer: str = Field(
        description="Чітка, корисна фінальна відповідь користувачу українською мовою."
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Рівень впевненості у відповіді від 0.0 до 1.0."
    )
    sources: List[str] = Field(
        default_factory=list,
        description="Список назв інструментів (tools), використаних для відповіді."
    )


class AgentState(TypedDict):
    messages: Annotated[List[AnyMessage], add_messages]
    step_count: int
    stop_reason: Optional[str]
    structured_response: Optional[AgentResponse]


# ==============================================================================
# 2. Ініціалізація LLM
# ==============================================================================
SYSTEM_PROMPT = SystemMessage(
    content=(
        "Ти — розумний спортивний ReAct-асистент. "
        "Використовуй доступні інструменти (tools), щоб перевіряти історію тренувань, "
        "рахувати спалені калорії, оцінювати рівень відновлення та підбирати тренування. "
        "Не вигадуй дані про тренування користувача — завжди викликай відповідний інструмент. "
        "Відповідай українською мовою."
    )
)

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
llm_with_tools = llm.bind_tools(ALL_TOOLS)
structured_llm = llm.with_structured_output(AgentResponse)


def _extract_text(content) -> str:
    """Безпечно дістає текст із content (працює для str і для списку блоків Gemini 3)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    return str(content)


# ==============================================================================
# 3. Збірка графа з SafetyGuard та TrajectoryLogger
# ==============================================================================
def build_agent(safety: SafetyGuard, logger: TrajectoryLogger):
    raw_tools_node = ToolNode(ALL_TOOLS)
    log_step_counter = {"n": 0}

    def _next_log_step() -> int:
        log_step_counter["n"] += 1
        return log_step_counter["n"]

    def agent_node(state: AgentState) -> dict:
        t0 = time.monotonic()
        current_step = state.get("step_count", 0)
        last_input = _extract_text(state["messages"][-1].content) if state["messages"] else ""

        # 1) Перевірка max_steps та timeout перед викликом LLM
        limit_reason = safety.check_limits(current_step)
        if limit_reason:
            partial_msg = AIMessage(
                content=(
                    f"[Часткова відповідь — виконання зупинено] {limit_reason} "
                    "Спробуйте уточнити запит або збільшити ліміти."
                )
            )
            logger.log_step(
                step_number=_next_log_step(),
                node_name="agent",
                input_data=last_input,
                output_data=partial_msg.content,
                tool_calls=[],
                duration_ms=(time.monotonic() - t0) * 1000,
            )
            return {
                "messages": [partial_msg],
                "step_count": current_step,
                "stop_reason": limit_reason,
            }

        # 2) Виклик LLM
        messages = [SYSTEM_PROMPT] + state["messages"]
        response = llm_with_tools.invoke(messages)
        tool_calls = getattr(response, "tool_calls", None) or []

        # 3) Перевірка на зациклення (LoopDetector)
        loop_reason = safety.check_loop(tool_calls)
        if loop_reason:
            stop_msg = AIMessage(
                content=(
                    f"[Часткова відповідь — виявлено цикл] {loop_reason} "
                    "Виконання примусово завершено."
                )
            )
            logger.log_step(
                step_number=_next_log_step(),
                node_name="agent",
                input_data=last_input,
                output_data=stop_msg.content,
                tool_calls=tool_calls,
                duration_ms=(time.monotonic() - t0) * 1000,
            )
            return {
                "messages": [stop_msg],
                "step_count": current_step + 1,
                "stop_reason": loop_reason,
            }

        logger.log_step(
            step_number=_next_log_step(),
            node_name="agent",
            input_data=last_input,
            output_data=_extract_text(response.content),
            tool_calls=tool_calls,
            duration_ms=(time.monotonic() - t0) * 1000,
        )
        return {
            "messages": [response],
            "step_count": current_step + 1,
            "stop_reason": None,
        }

    def logged_tools_node(state: AgentState) -> dict:
        t0 = time.monotonic()
        last_ai_msg = state["messages"][-1]
        tool_calls = getattr(last_ai_msg, "tool_calls", None) or []

        result = raw_tools_node.invoke(state)
        tool_outputs = [
            {"tool": m.name, "output": _extract_text(m.content)}
            for m in result.get("messages", [])
        ]

        logger.log_step(
            step_number=_next_log_step(),
            node_name="tools",
            input_data=tool_calls,
            output_data=tool_outputs,
            tool_calls=tool_calls,
            duration_ms=(time.monotonic() - t0) * 1000,
        )
        return result

    def should_continue(state: AgentState) -> str:
        if state.get("stop_reason"):
            return "formatter"
        last_message = state["messages"][-1]
        if getattr(last_message, "tool_calls", None):
            return "tools"
        return "formatter"

    def formatter_node(state: AgentState) -> dict:
        t0 = time.monotonic()
        last_message = state["messages"][-1]
        raw_answer = _extract_text(last_message.content)
        stop_reason = state.get("stop_reason")

        used_tools = list(
            dict.fromkeys(
                msg.name
                for msg in state["messages"]
                if isinstance(msg, ToolMessage) and getattr(msg, "name", None)
            )
        )

        if stop_reason:
            structured = AgentResponse(
                answer=raw_answer,
                confidence=0.2,
                sources=used_tools,
            )
        else:
            prompt = (
                "Сформуй структуровану відповідь на основі фінального тексту асистента.\n"
                f"Використані інструменти (sources): {used_tools}\n\n"
                f"Фінальний текст асистента:\n{raw_answer}"
            )
            structured = structured_llm.invoke(prompt)
            if not structured.sources and used_tools:
                structured.sources = used_tools

        logger.log_step(
            step_number=_next_log_step(),
            node_name="formatter",
            input_data=raw_answer,
            output_data=structured.model_dump(),
            tool_calls=[],
            duration_ms=(time.monotonic() - t0) * 1000,
        )
        return {"structured_response": structured}

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", logged_tools_node)
    graph.add_node("formatter", formatter_node)

    graph.add_edge(START, "agent")
    graph.add_conditional_edges(
        "agent",
        should_continue,
        {"tools": "tools", "formatter": "formatter"},
    )
    graph.add_edge("tools", "agent")
    graph.add_edge("formatter", END)

    return graph.compile()


def run_agent(
    query: str,
    max_steps: int = 10,
    timeout_sec: float = 60.0,
    log_file: str = "trajectory.json",
) -> dict:
    """Точка запуску агента із захистом і збереженням trajectory.json."""
    safety = SafetyGuard(max_steps=max_steps, timeout_sec=timeout_sec, loop_threshold=3)
    logger = TrajectoryLogger(filepath=log_file)
    app = build_agent(safety=safety, logger=logger)

    result = app.invoke(
        {
            "messages": [HumanMessage(content=query)],
            "step_count": 0,
            "stop_reason": None,
            "structured_response": None,
        }
    )
    logger.save()
    return result