from pydantic import ValidationError

from tools import (
    get_workout_history,
    calculate_calories_burned,
    check_recovery_status,
    recommend_workout,
)
from agent import run_agent
from safety import LoopDetector


def demo_task1_tools():
    """Завдання 1: Unit-тести кожного інструмента та перевірка Pydantic v2 валідації."""
    print("\n" + "#" * 70)
    print("ЗАВДАННЯ 1: Unit-тести інструментів та Pydantic v2 валідації")
    print("#" * 70)

    print("\n1. get_workout_history:")
    print(get_workout_history.invoke({"days": 7}))
    try:
        get_workout_history.invoke({"days": 0})
    except ValidationError as e:
        print("Очікувана помилка (days=0):", e.errors()[0]["msg"])

    print("\n2. calculate_calories_burned:")
    print(
        calculate_calories_burned.invoke(
            {"activity": "running", "duration_min": 45, "weight_kg": 75}
        )
    )
    try:
        calculate_calories_burned.invoke(
            {"activity": "skydiving", "duration_min": 45, "weight_kg": 75}
        )
    except ValidationError as e:
        print("Очікувана помилка (невідома активність):", e.errors()[0]["msg"])

    print("\n3. check_recovery_status:")
    print(check_recovery_status.invoke({"sleep_hours": 5.0, "muscle_soreness": 8}))
    try:
        check_recovery_status.invoke({"sleep_hours": 20.0, "muscle_soreness": 3})
    except ValidationError as e:
        print("Очікувана помилка (sleep_hours=20):", e.errors()[0]["msg"])

    print("\n4. recommend_workout:")
    print(
        recommend_workout.invoke(
            {"goal": "recovery", "available_minutes": 30, "equipment": "none"}
        )
    )
    try:
        recommend_workout.invoke(
            {"goal": "strength", "available_minutes": 5, "equipment": "none"}
        )
    except ValidationError as e:
        print("Очікувана помилка (available_minutes=5):", e.errors()[0]["msg"])


def demo_task2_react():
    """Завдання 2: Демонстрація ReAct-циклу (LangGraph) та Structured Output."""
    print("\n" + "#" * 70)
    print("ЗАВДАННЯ 2: ReAct-цикл (LangGraph) та Structured Output")
    print("#" * 70)

    examples = [
        "Подивись мої тренування за останні 7 днів і скажи, чи не забагато в мене високої інтенсивності.",
        "Я спав лише 5 годин і маю сильну крепатуру (8 з 10). Перевір мій стан відновлення та підбери тренування на 30 хвилин без інвентарю.",
        "Скільки калорій я спалю за 45 хвилин бігу, якщо моя вага 75 кг?",
    ]

    for idx, query in enumerate(examples, start=1):
        print(f"\n--- Приклад {idx}: {query} ---")
        res = run_agent(
            query=query,
            max_steps=10,
            timeout_sec=120.0,
            log_file=f"trajectory_demo_{idx}.json",
        )
        print(f"Кроків агента (step_count): {res['step_count']}")
        print(
            res["structured_response"].model_dump_json(
                indent=2, ensure_ascii=False
            )
        )


def demo_task3_safety():
    """Завдання 3: Демонстрація захисних механізмів (max_steps, timeout, LoopDetector)."""
    print("\n" + "#" * 70)
    print("ЗАВДАННЯ 3: Захисні механізми (max_steps, timeout, LoopDetector)")
    print("#" * 70)

    print("\n--- 1. max_steps (ліміт = 1 крок) ---")
    res_steps = run_agent(
        "Подивись історію тренувань за 7 днів, порахуй калорії для бігу 40 хв при вазі 75 кг і підбери тренування.",
        max_steps=1,
        timeout_sec=120.0,
        log_file="trajectory_max_steps.json",
    )
    print("stop_reason:", res_steps["stop_reason"])
    print("Answer:", res_steps["structured_response"].answer)

    print("\n--- 2. timeout (ліміт = 0.001 с) ---")
    res_timeout = run_agent(
        "Скільки калорій спалюється за 30 хвилин плавання при вазі 70 кг?",
        max_steps=10,
        timeout_sec=0.001,
        log_file="trajectory_timeout.json",
    )
    print("stop_reason:", res_timeout["stop_reason"])
    print("Answer:", res_timeout["structured_response"].answer)

    print("\n--- 3. LoopDetector (3 однакові виклики) ---")
    detector = LoopDetector(threshold=3, window_size=10)
    repeated_call = [
        {
            "name": "recommend_workout",
            "args": {
                "goal": "strength",
                "available_minutes": 20,
                "equipment": "pool",
            },
        }
    ]
    for attempt in range(1, 4):
        reason = detector.check_and_record(repeated_call)
        print(f"Спроба {attempt}: {reason or 'OK (цикл не виявлено)'}")


if __name__ == "__main__":
    demo_task1_tools()
    demo_task2_react()
    demo_task3_safety()