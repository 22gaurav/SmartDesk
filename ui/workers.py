"""Background worker so scanning, inference and file operations never block the UI."""
from __future__ import annotations

import logging
import traceback
from typing import Any, Callable

from PySide6.QtCore import QThread, Signal

log = logging.getLogger(__name__)


class Worker(QThread):
    """Runs ``fn(progress, cancelled)`` in a thread.

    ``progress(stage: str, fraction: float)`` reports status;
    ``cancelled()`` returns True after :meth:`cancel` was called.
    """

    progress = Signal(str, float)
    succeeded = Signal(object)
    failed = Signal(str, object)

    def __init__(self, fn: Callable[[Callable, Callable], Any], parent=None) -> None:
        super().__init__(parent)
        self._fn = fn
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    def is_cancelled(self) -> bool:
        return self._cancel

    def run(self) -> None:
        try:
            result = self._fn(lambda s, f: self.progress.emit(s, float(f)), self.is_cancelled)
        except Exception as exc:
            log.error("Worker failed: %s\n%s", exc, traceback.format_exc())
            self.failed.emit(str(exc), exc)
            return
        self.succeeded.emit(result)
