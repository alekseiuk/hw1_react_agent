from datetime import datetime, timedelta
from typing import List, Literal, Dict, Any
from pydantic import BaseModel, Field, field_validator
from langchain_core.tools import tool

# --- Mock-база даних (локальний стан для демонстрації ReAct-агента) ---
ALLOWED_ACTIVITIES = {
    "running": 9.8,    # приблизний коефіцієнт MET (інтенсивність)
    "cycling": 7.5,
    "swimming": 8.0,
    "strength": 5.0,
    "yoga": 2.5,
    "walking": 3.5,
}

# Імітація історії тренувань (дані прив'язані до відносної кількості днів тому)
def _get_mock_history() -> List[Dict[str, Any]]:
    today = datetime.now().date()
    return [
        {
            "date": (today - timedelta(days=1)).isoformat(),
            "activity": "running",
            "duration_min": 45,
            "intensity": "high",
            "calories": 510,
        },
        {
            "date": (today - timedelta(days=2)).isoformat(),
            "activity": "strength",
            "duration_min": 60,
            "intensity": "high",
            "calories": 350,
        },
        {
            "date": (today - timedelta(days=4)).isoformat(),
            "activity": "swimming",
            "duration_min": 40,
            "intensity": "medium",
            "calories": 370,
        },
        {
            "date": (today - timedelta(days=6)).isoformat(),
            "activity": "yoga",
            "duration_min": 30,
            "intensity": "low",
            "calories": 90,
        },
    ]

WORKOUT_HISTORY = _get_mock_history()

WORKOUT_CATALOG = [
    {"name": "Легка пробіжка", "goal": "endurance", "duration_min": 30, "equipment": "none", "intensity": "low"},
    {"name": "Інтервальний біг", "goal": "fat_loss", "duration_min": 30, "equipment": "none", "intensity": "high"},
    {"name": "Розтяжка та мобільність", "goal": "recovery", "duration_min": 20, "equipment": "none", "intensity": "low"},
    {"name": "Йога для відновлення", "goal": "recovery", "duration_min": 30, "equipment": "none", "intensity": "low"},
    {"name": "Базова силова з гантелями", "goal": "strength", "duration_min": 45, "equipment": "dumbbells", "intensity": "medium"},
    {"name": "Інтенсивний фулбоді у залі", "goal": "strength", "duration_min": 60, "equipment": "gym", "intensity": "high"},
    {"name": "Плавання (розминка + техніка)", "goal": "recovery", "duration_min": 40, "equipment": "pool", "intensity": "low"},
    {"name": "Кругове тренування без інвентарю", "goal": "fat_loss", "duration_min": 25, "equipment": "none", "intensity": "high"},
]


# ==============================================================================
# 1. Історія тренувань (get_workout_history)
# ==============================================================================
class WorkoutHistoryInput(BaseModel):
    days: int = Field(
        default=7,
        description="Кількість останніх днів для перегляду історії тренувань (від 1 до 90)."
    )

    @field_validator("days")
    @classmethod
    def validate_days(cls, v: int) -> int:
        if not (1 <= v <= 90):
            raise ValueError("Параметр 'days' має бути в діапазоні від 1 до 90 днів.")
        return v


@tool(args_schema=WorkoutHistoryInput)
def get_workout_history(days: int = 7) -> str:
    """
    Повертає історію тренувань користувача за вказану кількість останніх днів.
    Використовуй цей інструмент першим, коли потрібно оцінити недавню активність,
    перевірити частоту тренувань, порахувати загальний час або спалені калорії.
    """
    cutoff = (datetime.now().date() - timedelta(days=days)).isoformat()
    recent = [w for w in WORKOUT_HISTORY if w["date"] >= cutoff]

    if not recent:
        return f"За останні {days} дн. тренувань не знайдено."

    lines = [f"Знайдено {len(recent)} тренувань за останні {days} дн.:"]
    for w in recent:
        lines.append(
            f"- {w['date']}: {w['activity']} ({w['duration_min']} хв, інтенсивність: {w['intensity']}, ~{w['calories']} ккал)"
        )
    return "\n".join(lines)


# ==============================================================================
# 2. Розрахунок спалених калорій (calculate_calories_burned)
# ==============================================================================
class CaloriesInput(BaseModel):
    activity: str = Field(
        description=f"Тип фізичної активності. Доступні варіанти: {', '.join(ALLOWED_ACTIVITIES.keys())}."
    )
    duration_min: int = Field(
        description="Тривалість тренування у хвилинах (від 5 до 300)."
    )
    weight_kg: float = Field(
        description="Вага користувача в кілограмах (від 30 до 250)."
    )

    @field_validator("activity")
    @classmethod
    def validate_activity(cls, v: str) -> str:
        normalized = v.strip().lower()
        if normalized not in ALLOWED_ACTIVITIES:
            allowed = ", ".join(ALLOWED_ACTIVITIES.keys())
            raise ValueError(f"Невідома активність '{v}'. Доступні: {allowed}.")
        return normalized

    @field_validator("duration_min")
    @classmethod
    def validate_duration(cls, v: int) -> int:
        if not (5 <= v <= 300):
            raise ValueError("Тривалість тренування має бути від 5 до 300 хвилин.")
        return v

    @field_validator("weight_kg")
    @classmethod
    def validate_weight(cls, v: float) -> float:
        if not (30.0 <= v <= 250.0):
            raise ValueError("Вага має бути в межах від 30 до 250 кг.")
        return v


@tool(args_schema=CaloriesInput)
def calculate_calories_burned(activity: str, duration_min: int, weight_kg: float) -> str:
    """
    Розраховує приблизну кількість спалених калорій за формулою на основі MET.
    Використовуй, коли користувач запитує, скільки калорій він спалив або спалить
    під час конкретного виду спорту.
    """
    met = ALLOWED_ACTIVITIES[activity]
    # Стандартна формула: ккал ≈ MET * вага(кг) * (тривалість_хв / 60)
    calories = round(met * weight_kg * (duration_min / 60.0))
    return (
        f"Орієнтовні витрати енергії для '{activity}' ({duration_min} хв, вага {weight_kg} кг): "
        f"~{calories} ккал."
    )


# ==============================================================================
# 3. Оцінка відновлення (check_recovery_status)
# ==============================================================================
class RecoveryInput(BaseModel):
    sleep_hours: float = Field(
        description="Кількість годин сну минулої ночі (від 0 до 16)."
    )
    muscle_soreness: int = Field(
        description="Рівень крепатури / втоми м'язів за шкалою від 1 (немає) до 10 (дуже сильна)."
    )

    @field_validator("sleep_hours")
    @classmethod
    def validate_sleep(cls, v: float) -> float:
        if not (0.0 <= v <= 16.0):
            raise ValueError("Кількість годин сну має бути від 0 до 16.")
        return v

    @field_validator("muscle_soreness")
    @classmethod
    def validate_soreness(cls, v: int) -> int:
        if not (1 <= v <= 10):
            raise ValueError("Рівень крепатури має бути цілим числом від 1 до 10.")
        return v


@tool(args_schema=RecoveryInput)
def check_recovery_status(sleep_hours: float, muscle_soreness: int) -> str:
    """
    Оцінює рівень відновлення організму на основі тривалості сну та рівня крепатури.
    Використовуй перед тим, як радити інтенсивне тренування або якщо користувач скаржиться на втому.
    Повертає рекомендацію щодо допустимої інтенсивності (recovery / low / medium / high).
    """
    if sleep_hours < 5.5 or muscle_soreness >= 8:
        return (
            "Статус відновлення: НИЗЬКИЙ (ризик перетренованості). "
            "Рекомендована інтенсивність: 'recovery' (йога, розтяжка або повний відпочинок)."
        )
    if sleep_hours < 7.0 or muscle_soreness >= 5:
        return (
            "Статус відновлення: ПОМІРНИЙ. "
            "Рекомендована інтенсивність: 'low' або 'medium' (уникай відмовних підходів)."
        )
    return (
        "Статус відновлення: ВИСОКИЙ. "
        "Організм готовий до тренувань інтенсивності 'medium' або 'high'."
    )


# ==============================================================================
# 4. Підбір тренування (recommend_workout)
# ==============================================================================
class RecommendWorkoutInput(BaseModel):
    goal: Literal["strength", "endurance", "fat_loss", "recovery"] = Field(
        description="Ціль тренування: 'strength' (сила), 'endurance' (витривалість), 'fat_loss' (схуднення), 'recovery' (відновлення)."
    )
    available_minutes: int = Field(
        description="Максимальний доступний час у хвилинах (від 15 до 120)."
    )
    equipment: Literal["none", "dumbbells", "gym", "pool"] = Field(
        default="none",
        description="Доступний інвентар: 'none' (без інвентарю), 'dumbbells' (гантелі), 'gym' (зал), 'pool' (басейн)."
    )

    @field_validator("available_minutes")
    @classmethod
    def validate_minutes(cls, v: int) -> int:
        if not (15 <= v <= 120):
            raise ValueError("Доступний час має бути в діапазоні від 15 до 120 хвилин.")
        return v


@tool(args_schema=RecommendWorkoutInput)
def recommend_workout(
    goal: str,
    available_minutes: int,
    equipment: str = "none",
) -> str:
    """
    Підбирає відповідне тренування з локального каталогу за ціллю, доступним часом та інвентарем.
    Використовуй цей інструмент, коли користувач просить скласти або порадити конкретне тренування на сьогодні.
    """
    matches = [
        w for w in WORKOUT_CATALOG
        if w["goal"] == goal
        and w["duration_min"] <= available_minutes
        and w["equipment"] == equipment
    ]

    if not matches:
        return (
            f"Точних збігів для goal='{goal}', max_time={available_minutes} хв, "
            f"equipment='{equipment}' не знайдено. Спробуй змінити ціль, час або інвентар."
        )

    lines = ["Знайдені варіанти тренувань:"]
    for w in matches:
        lines.append(
            f"- {w['name']} ({w['duration_min']} хв, інтенсивність: {w['intensity']}, інвентар: {w['equipment']})"
        )
    return "\n".join(lines)


# Список усіх інструментів для зручного імпорту в agent.py
ALL_TOOLS = [
    get_workout_history,
    calculate_calories_burned,
    check_recovery_status,
    recommend_workout,
]
