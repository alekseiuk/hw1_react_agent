import json
import time
from collections import deque
from typing import Any, Dict, List, Optional


class LoopDetector:
    """
    Зберігає останні `window_size` tool calls (назва + аргументи).
    Якщо той самий виклик повторюється `threshold` (3) рази — зупиняє виконання.
    """

    def __init__(self, threshold: int = 3, window_size: int = 10):
        self.threshold = threshold
        self.history: deque[str] = deque(maxlen=window_size)

    def _make_signature(self, tool_call: Dict[str, Any]) -> str:
        normalized = {
            "name": tool_call.get("name"),
            "args": tool_call.get("args", {}),
        }
        return json.dumps(normalized, sort_keys=True, ensure_ascii=False)

    def check_and_record(self, tool_calls: List[Dict[str, Any]]) -> Optional[str]:
        if not tool_calls:
            return None

        for tc in tool_calls:
            sig = self._make_signature(tc)
            self.history.append(sig)
            count = self.history.count(sig)
            if count >= self.threshold:
                return (
                    f"Виявлено зациклення (LoopDetector): інструмент '{tc.get('name')}' "
                    f"із тими самими аргументами викликано {count} рази серед останніх {len(self.history)} викликів."
                )
        return None


class SafetyGuard:
    """Об'єднує перевірки max_steps, timeout (time.monotonic) та LoopDetector."""

    def __init__(
        self,
        max_steps: int = 10,
        timeout_sec: float = 60.0,
        loop_threshold: int = 3,
    ):
        self.max_steps = max_steps
        self.timeout_sec = timeout_sec
        self.start_time = time.monotonic()
        self.loop_detector = LoopDetector(threshold=loop_threshold)

    @property
    def elapsed_sec(self) -> float:
        return time.monotonic() - self.start_time

    def check_limits(self, step_count: int) -> Optional[str]:
        """Перевіряє ліміт кроків та загальний тайм-аут виконання."""
        if step_count >= self.max_steps:
            return (
                f"Досягнуто ліміт кроків (max_steps={self.max_steps}). "
                "Виконання зупинено для запобігання неконтрольованому циклу."
            )
        if self.elapsed_sec >= self.timeout_sec:
            return (
                f"Перевищено тайм-аут виконання ({self.timeout_sec:.1f} с; "
                f"минуло {self.elapsed_sec:.2f} с)."
            )
        return None

    def check_loop(self, tool_calls: List[Dict[str, Any]]) -> Optional[str]:
        return self.loop_detector.check_and_record(tool_calls)