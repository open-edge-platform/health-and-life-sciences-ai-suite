"""Runs one child process per extra patient room, so every room has its own compiled model."""

import glob
import logging
import os
import re
import subprocess
import threading
from typing import Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

ROOM_ID_RE = re.compile(r"^room-\d{2,3}$")
_SUPERVISE_SECONDS = 3.0


class RoomWorkers:
    def __init__(self, workload: str, command: Callable[[str], List[str]],
                 enabled: Callable[[], bool] = lambda: True):
        self._workload = workload
        self._command = command
        self._enabled = enabled
        self._rooms: Dict[str, Optional[subprocess.Popen]] = {}
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def add(self, room_id: str) -> None:
        with self._lock:
            self._rooms.setdefault(room_id, None)
            if self._thread is None:
                self._thread = threading.Thread(target=self._supervise, daemon=True, name="room-workers")
                self._thread.start()
        self._wake.set()

    def remove(self, room_id: str) -> None:
        with self._lock:
            proc = self._rooms.pop(room_id, None)
        self._stop(room_id, proc)

    def sync(self) -> None:
        """Apply a change of the enabled state now instead of at the next supervise round."""
        self._wake.set()

    def rooms(self) -> Dict[str, dict]:
        with self._lock:
            return {room_id: {"running": proc is not None and proc.poll() is None}
                    for room_id, proc in sorted(self._rooms.items())}

    def clear_snapshots(self, room_id: str = "room-*") -> None:
        # A dead worker's latency snapshot would be reported as "unavailable" by the metrics collector.
        directory = os.getenv("INFERENCE_METRICS_DIR")
        if not directory:
            return
        for path in glob.glob(os.path.join(directory, f"inference_{self._workload}-{room_id}__*")):
            try:
                os.remove(path)
            except OSError:
                pass

    def _supervise(self) -> None:
        while True:
            self._wake.wait(_SUPERVISE_SECONDS)
            self._wake.clear()
            enabled = self._enabled()
            with self._lock:
                rooms = list(self._rooms.items())
            for room_id, proc in rooms:
                running = proc is not None and proc.poll() is None
                if enabled and not running:
                    self._replace(room_id, self._spawn(room_id))
                elif not enabled and proc is not None:
                    self._stop(room_id, proc)
                    self._replace(room_id, None)

    def _replace(self, room_id: str, proc: Optional[subprocess.Popen]) -> None:
        with self._lock:
            if room_id in self._rooms:
                self._rooms[room_id] = proc
                return
        # The room was removed while its worker was starting.
        self._stop(room_id, proc)

    def _spawn(self, room_id: str) -> Optional[subprocess.Popen]:
        try:
            proc = subprocess.Popen(self._command(room_id), env={**os.environ, "ROOM_ID": room_id})
        except OSError as exc:
            logger.error("cannot start %s worker for %s: %s", self._workload, room_id, exc)
            return None
        logger.info("started %s worker for %s (pid %d)", self._workload, room_id, proc.pid)
        return proc

    def _stop(self, room_id: str, proc: Optional[subprocess.Popen]) -> None:
        if proc is not None:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            logger.info("stopped %s worker for %s", self._workload, room_id)
        self.clear_snapshots(room_id)
