"""A wall-clock deadline around one research question.

The agent and its tools run synchronously in the evaluation worker's main thread. A real-time
signal can therefore interrupt Python that never returns to the harness, which a cooperative check
inside a tool cannot do.
"""

from __future__ import annotations

import signal
import threading
from contextlib import contextmanager
from typing import Iterator

__all__ = ["QuestionTimeout", "question_deadline", "validate_timeout"]


class QuestionTimeout(BaseException):
    """The current question exceeded its declared wall-clock budget."""

    def __init__(self, timeout_s: int) -> None:
        super().__init__(f"question exceeded its {timeout_s}-second wall-clock timeout")
        self.timeout_s = timeout_s
        self.trajectory: list[dict] = []


def validate_timeout(value: object) -> int:
    """Return a positive integral timeout, or reject the experiment setting."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(
            f"evaluation.question_timeout_s must be a positive whole number, got {value!r}")
    return value


@contextmanager
def question_deadline(timeout_s: int) -> Iterator[None]:
    """Raise ``QuestionTimeout`` when one question runs for ``timeout_s`` seconds."""
    timeout_s = validate_timeout(timeout_s)
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("a question deadline requires the evaluation worker's main thread")
    previous_timer = signal.getitimer(signal.ITIMER_REAL)
    if previous_timer != (0.0, 0.0):
        raise RuntimeError(f"a real-time timer is already active: {previous_timer}")
    previous_handler = signal.getsignal(signal.SIGALRM)

    def expired(_signum: int, _frame: object) -> None:
        raise QuestionTimeout(timeout_s)

    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, timeout_s)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
