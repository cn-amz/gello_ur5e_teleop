"""Asynchronous UVC capture for the fixed external RGB camera."""

from pathlib import Path
import threading
import time


# Resolved during the hardware survey on 2026-07-28.  This by-id path is
# stable across USB enumeration, unlike /dev/video8.
DEFAULT_EXTERNAL_CAMERA = (
    "/dev/v4l/by-id/usb-LRCP_P1080P_LRCP_P1080P_200901010001-video-index0"
)


class ExternalCameraStream:
    """Read RGB frames from a fixed UVC camera on a worker thread."""

    def __init__(self, on_frame, device=DEFAULT_EXTERNAL_CAMERA,
                 width=640, height=480, fps=30):
        self.on_frame = on_frame
        self.device = str(device)
        self.width = width
        self.height = height
        self.fps = fps
        self.cap = None
        self._thread = None
        self._stop = threading.Event()
        self.metadata = None

    def start(self):
        try:
            import cv2
        except ImportError as exc:
            raise ImportError("OpenCV is required for the external camera") from exc
        if not Path(self.device).exists():
            raise ConnectionError(f"External camera device is absent: {self.device}")
        self.cap = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            raise ConnectionError(f"Cannot open external camera: {self.device}")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS, self.fps)
        self.metadata = {
            "device": self.device, "device_realpath": str(Path(self.device).resolve()),
            "requested": {"width": self.width, "height": self.height, "fps": self.fps},
            "actual": {"width": int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                       "height": int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                       "fps": self.cap.get(cv2.CAP_PROP_FPS),
                       "fourcc": int(self.cap.get(cv2.CAP_PROP_FOURCC))},
            "color_order": "RGB",
        }
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name="external-camera-capture")
        self._thread.start()
        actual = self.metadata["actual"]
        print("[External camera] Capturing %dx%d@%.1f from %s" %
              (actual["width"], actual["height"], actual["fps"], self.device))
        return dict(self.metadata)

    def _run(self):
        while not self._stop.is_set():
            ok, bgr = self.cap.read()
            if not ok:
                print("[External camera] Frame read failed")
                self._stop.wait(0.1)
                continue
            # OpenCV returns BGR; raw sessions standardise every RGB stream.
            self.on_frame({"host_timestamp_ns": time.time_ns(),
                           "rgb": bgr[:, :, ::-1].copy(),
                           "device": self.device})

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self.cap is not None:
            self.cap.release()
            self.cap = None
