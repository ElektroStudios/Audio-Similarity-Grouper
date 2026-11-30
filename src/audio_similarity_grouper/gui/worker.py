"""Qt bridge running UI-agnostic tasks in a QThread and relaying their events through signals."""

from __future__ import annotations

import time
import traceback
from typing import Callable

from PySide6.QtCore import QObject, Qt, QThread, Signal, Slot

from ..clustering import ClusteringCancelled
from ..scanner import ScanCancelled
from ..tasks import TaskCancelled, TaskContext, TaskControl, TaskRequest, TaskResult, execute_task


class TaskWorker(QObject):
    """Runs execute_task() (or any callable(ctx) -> result) inside a worker thread."""
    log = Signal(str, str)
    progress = Signal(str, int, int)
    status = Signal(str)
    backupDone = Signal(str)
    finished = Signal(object)   # TaskResult or arbitrary result
    failed = Signal(str, str)   # message, traceback
    cancelled = Signal(object)  # partial result (may be None)
    done = Signal()             # Always emitted last.

    def __init__(self, request: TaskRequest | None = None, job: Callable[[TaskContext], object] | None = None,
                 embedder_factory=None, decoder=None):
        super().__init__()
        self.request = request
        self.job = job
        self.embedder_factory = embedder_factory
        self.decoder = decoder
        self.control = TaskControl()
        self._last_progress_emit = 0.0

    def _emit_progress(self, phase: str, done: int, total: int) -> None:
        # Throttle UI updates to ~20 per second, but always deliver the final step.
        now = time.monotonic()
        if done >= total or now - self._last_progress_emit >= 0.05:
            self._last_progress_emit = now
            self.progress.emit(phase, int(done), int(total))

    @Slot()
    def run(self) -> None:
        ctx = TaskContext(control=self.control, log=self.log.emit, progress=self._emit_progress,
                          status=self.status.emit, backup_done=self.backupDone.emit)
        try:
            if self.job is not None:
                result = self.job(ctx)
            else:
                kwargs = {}
                if self.decoder is not None:
                    kwargs["decoder"] = self.decoder
                result = execute_task(ctx, self.request, self.embedder_factory, **kwargs)
            if isinstance(result, TaskResult) and result.cancelled:
                self.cancelled.emit(result)
            else:
                self.finished.emit(result)
        except (ScanCancelled, ClusteringCancelled, TaskCancelled):
            self.cancelled.emit(None)
        except Exception as ex:  # noqa: BLE001 - surfaced to the UI, never silent
            self.failed.emit(f"{type(ex).__name__}: {ex}" if not str(ex) else str(ex), traceback.format_exc())
        finally:
            self.done.emit()


def start_worker(worker: TaskWorker, parent: QObject | None = None) -> QThread:
    """Moves the worker to a new QThread, wires cleanup and starts it."""
    thread = QThread(parent)
    worker.moveToThread(thread)
    thread.started.connect(worker.run)
    # Direct: QThread.quit() is thread-safe, so the thread's loop ends right after run() returns,
    # letting the GUI join it deterministically (no 'QThread destroyed while running').
    worker.done.connect(thread.quit, Qt.DirectConnection)
    thread.finished.connect(worker.deleteLater)
    thread.start()
    return thread
