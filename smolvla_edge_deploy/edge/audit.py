"""Non-blocking JSONL audit logging for autonomous control runs."""

import json
from pathlib import Path
import queue
import threading
import time


class JsonlAuditWriter:
    """Write bounded audit events in a background thread."""

    def __init__(self, root, max_events=4096):
        self.root = Path(root)
        self.path = self.root / f"run_{time.time_ns()}"
        self._queue = queue.Queue(maxsize=max_events)
        self._stop = threading.Event()
        self._thread = None
        self._events = None
        self.dropped_events = 0

    def start(self):
        self.path.mkdir(parents=True, exist_ok=False)
        self._events = (self.path / "events.jsonl").open("w", encoding="utf-8")
        self._thread = threading.Thread(target=self._run, daemon=True, name="smolvla-audit")
        self._thread.start()
        return self.path

    def write(self, event):
        try:
            self._queue.put_nowait(dict(event))
        except queue.Full:
            self.dropped_events += 1

    def _run(self):
        while not self._stop.is_set() or not self._queue.empty():
            try:
                event = self._queue.get(timeout=0.05)
            except queue.Empty:
                continue
            self._events.write(json.dumps(event, sort_keys=True) + "\n")
            self._events.flush()

    def close(self):
        if self._thread is None:
            return
        self._stop.set()
        self._thread.join(timeout=2.0)
        self._events.close()
        (self.path / "summary.json").write_text(
            json.dumps({"dropped_events": self.dropped_events}, indent=2) + "\n",
            encoding="utf-8",
        )
        self._thread = None
