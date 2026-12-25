import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


class TrajectoryLogger:
    """Логує кожен крок виконання графа та зберігає повну траєкторію у JSON."""

    def __init__(self, filepath: str = "trajectory.json"):
        self.filepath = Path(filepath)
        self.steps: List[Dict[str, Any]] = []

    def log_step(
        self,
        step_number: int,
        node_name: str,
        input_data: Any,
        output_data: Any,
        tool_calls: Optional[List[Dict[str, Any]]] = None,
        duration_ms: float = 0.0,
    ) -> None:
        entry = {
            "step_number": step_number,
            "node_name": node_name,
            "input": input_data,
            "output": output_data,
            "tool_calls": tool_calls or [],
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "duration_ms": round(duration_ms, 2),
        }
        self.steps.append(entry)

    def save(self) -> Path:
        with self.filepath.open("w", encoding="utf-8") as f:
            json.dump(self.steps, f, indent=2, ensure_ascii=False)
        return self.filepath