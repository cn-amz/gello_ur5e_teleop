"""Dedicated, non-blocking GUI for the wrist and external camera feeds."""

import threading
import time


class DualCameraPreview:
    """Render the latest frames without ever waiting on the teleop loop.

    Capture callbacks only replace a reference under a short lock. A separate
    GUI thread rate-limits resizing, composition, ``imshow`` and ``waitKey``;
    slow X11/OpenCV drawing can therefore only make the preview stale, never
    delay RTDE watchdog traffic.
    """

    def __init__(self, max_fps=20.0, window_name="GELLO cameras"):
        self.max_fps = max_fps
        self.window_name = window_name
        self._lock = threading.Lock()
        self._wrist = None
        self._external = None
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name="dual-camera-preview")
        self._thread.start()

    def submit_wrist(self, frame):
        with self._lock:
            self._wrist = frame["rgb"]

    def submit_external(self, frame):
        with self._lock:
            self._external = frame["rgb"]

    def _run(self):
        import cv2
        import numpy as np

        period = 1.0 / self.max_fps
        try:
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
            while not self._stop.is_set():
                started = time.monotonic()
                with self._lock:
                    wrist = self._wrist
                    external = self._external
                if wrist is not None and external is not None:
                    # Keep visualisation cheap even when the external stream
                    # records at a higher resolution.
                    target_height = 480
                    def resize(image):
                        height, width = image.shape[:2]
                        target_width = max(1, round(width * target_height / height))
                        return cv2.resize(image, (target_width, target_height),
                                          interpolation=cv2.INTER_AREA)
                    left, right = resize(wrist), resize(external)
                    canvas = np.hstack((left, right))
                    cv2.putText(canvas, "Wrist D435i RGB", (12, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                    cv2.putText(canvas, "External RGB", (left.shape[1] + 12, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                    cv2.imshow(self.window_name,
                               cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
                    # Q only closes this preview; it never affects teleop.
                    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                        break
                self._stop.wait(max(0.0, period - (time.monotonic() - started)))
        except Exception as exc:
            # Camera visualisation is observational: an unavailable DISPLAY
            # must never stop a real hardware session.
            print(f"[Camera preview] Disabled: {exc}")
        finally:
            try:
                cv2.destroyWindow(self.window_name)
            except Exception:
                pass

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
