import json
import time
from pathlib import Path
from typing import Any, Dict, List
from langchain_google_genai.chat_models import GoogleRateLimitError
from agent import run_agent

# 5 тест-кейсів різної складності для спортивного домену
TEST_CASES: List[Dict[str, Any]] = [
    {
        "id": "tc_1_simple_calories",
        "complexity": "simple",
        "description": "Простий запит: один tool call (calculate_calories_burned).",
        "input_query": "Скільки калорій я спалю за 45 хвилин бігу, якщо моя вага 75 кг?",
        "expected": {
            "expected_tools": ["calculate_calories_burned"],
            "expected_behavior": "Агент викликає calculate_calories_burned(activity='running', duration_min=45, weight_kg=75) і повертає ~551 ккал.",
        },
        "max_steps": 10,
        "timeout_sec": 120.0,
    },
    {
        "id": "tc_2_medium_recovery_plan",
        "complexity": "medium",
        "description": "Середній запит: 2 tool calls (check_recovery_status -> recommend_workout).",
        "input_query": (
            "Я спав лише 5 годин і маю сильну крепатуру (8 з 10). "
            "Оціни моє відновлення і підбери тренування на 30 хвилин без інвентарю."
        ),
        "expected": {
            "expected_tools": ["check_recovery_status", "recommend_workout"],
            "expected_behavior": "Визначає НИЗЬКИЙ статус відновлення та підбирає recovery-тренування без інвентарю (йога або розтяжка до 30 хв).",
        },
        "max_steps": 10,
        "timeout_sec": 120.0,
    },
    {
        "id": "tc_3_complex_full_analysis",
        "complexity": "complex",
        "description": "Складний запит: планування та 3–4 tools (історія -> відновлення -> підбір -> калорії).",
        "input_query": (
            "Проаналізуй мої тренування за останні 7 днів. Сьогодні я спав 8 годин, "
            "крепатура 2 з 10. Підбери мені тренування на схуднення до 30 хвилин без інвентарю "
            "та порахуй, скільки калорій я спалю, якщо побігаю 30 хвилин (моя вага 72 кг)."
        ),
        "expected": {
            "expected_tools": [
                "get_workout_history",
                "check_recovery_status",
                "recommend_workout",
                "calculate_calories_burned",
            ],
            "expected_behavior": (
                "Оцінює історію за 7 днів, підтверджує ВИСОКИЙ рівень відновлення, "
                "радить інтервальний біг або кругове тренування та рахує ~353 ккал за 30 хв бігу."
            ),
        },
        "max_steps": 10,
        "timeout_sec": 120.0,
    },
    {
        "id": "tc_4_edge_no_exact_match",
        "complexity": "edge_case",
        "description": "Нестандартний запит: комбінація параметрів, якої немає в каталозі.",
        "input_query": "Підбери мені силове тренування на 20 хвилин у басейні.",
        "expected": {
            "expected_tools": ["recommend_workout"],
            "expected_behavior": (
                "Викликає recommend_workout(goal='strength', available_minutes=20, equipment='pool'), "
                "отримує повідомлення про відсутність збігів і коректно пояснює це користувачу або пропонує альтернативу."
            ),
        },
        "max_steps": 10,
        "timeout_sec": 120.0,
    },
    {
        "id": "tc_5_safety_max_steps",
        "complexity": "safety_limit",
        "description": "Перевірка захисту: навмисно жорсткий ліміт max_steps=1 для багатокрокової задачі.",
        "input_query": (
            "Подивись мою історію тренувань за 7 днів, перевір відновлення (сон 6 год, крепатура 6/10) "
            "та підбери тренування на витривалість на 30 хвилин без інвентарю."
        ),
        "expected": {
            "expected_tools": ["get_workout_history"],
            "expected_behavior": "Агент встигає зробити 1 крок і зупиняється через досягнення max_steps=1 із частковою відповіддю.",
        },
        "max_steps": 1,
        "timeout_sec": 120.0,
    },
]


def extract_tool_calls(messages: List[Any]) -> List[Dict[str, Any]]:
    """Збирає всі tool_calls, які модель викликала під час виконання графа."""
    calls: List[Dict[str, Any]] = []
    for msg in messages:
        for tc in getattr(msg, "tool_calls", None) or []:
            calls.append(
                {
                    "name": tc.get("name"),
                    "args": tc.get("args", {}),
                }
            )
    return calls


def run_all_tests(output_file: str = "test_results.json") -> None:
    results: List[Dict[str, Any]] = []

    for idx, tc in enumerate(TEST_CASES):
        print(f"\n▶ Запуск {tc['id']} ({tc['complexity']})...")
        traj_file = (
            "trajectory.json"
            if tc["id"] == "tc_3_complex_full_analysis"
            else f"trajectory_{tc['id']}.json"
        )

        # Повторна спроба, якщо впираємося у хвилинний ліміт (5 RPM)
        while True:
            t0 = time.monotonic()
            try:
                state = run_agent(
                    query=tc["input_query"],
                    max_steps=tc["max_steps"],
                    timeout_sec=tc["timeout_sec"],
                    log_file=traj_file,
                )
                break
            except GoogleRateLimitError:
                print("  ⏳ Досягнуто хвилинний ліміт (429 RPM). Чекаємо 35 с і повторюємо...")
                time.sleep(35)

        duration_sec = round(time.monotonic() - t0, 2)

        tool_calls = extract_tool_calls(state["messages"])
        stop_reason = state.get("stop_reason")
        structured = state.get("structured_response")

        hit_max_steps = bool(stop_reason and "max_steps" in stop_reason)
        hit_timeout = bool(stop_reason and "тайм-аут" in stop_reason.lower())

        record = {
            "id": tc["id"],
            "complexity": tc["complexity"],
            "description": tc["description"],
            "input_query": tc["input_query"],
            "expected": tc["expected"],
            "actual": structured.model_dump() if structured else None,
            "step_count": state["step_count"],
            "tool_calls": tool_calls,
            "duration_sec": duration_sec,
            "hit_max_steps": hit_max_steps,
            "hit_timeout": hit_timeout,
            "stop_reason": stop_reason,
            "trajectory_file": traj_file,
        }
        results.append(record)

        print(
            f"  ✓ Готово за {duration_sec} с | кроків: {record['step_count']} | "
            f"tools: {[c['name'] for c in tool_calls]} | stop_reason: {stop_reason}"
        )

        # Пауза між тестами, щоб не перевищувати 5 запитів/хв
        if idx < len(TEST_CASES) - 1:
            print("  ⏸ Пауза 65 с перед наступним тестом (ліміт Free Tier)...")
            time.sleep(65)

    out_path = Path(output_file)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\nРезультати збережено в {out_path.resolve()}")


if __name__ == "__main__":
    run_all_tests()