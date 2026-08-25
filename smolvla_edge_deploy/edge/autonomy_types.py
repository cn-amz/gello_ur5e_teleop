"""Immutable data contracts shared by autonomous edge components."""

from dataclasses import dataclass

import numpy as np


class SensorNotReady(RuntimeError):
    """Observations cannot be used safely at the current control tick."""


@dataclass(frozen=True)
class CameraFrame:
    """One already-owned RGB frame and its host monotonic timestamp."""

    rgb: np.ndarray
    captured_ns: int

    def __post_init__(self):
        image = np.asarray(self.rgb)
        if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
            raise ValueError("camera frame must be HWC uint8 RGB")
        if not isinstance(self.captured_ns, (int, np.integer)):
            raise ValueError("camera timestamp must be an integer nanosecond value")


@dataclass(frozen=True)
class Observation:
    """Synchronized dual-camera observation and robot state for one request."""

    cam1: CameraFrame
    cam2: CameraFrame
    state: np.ndarray
    observed_ns: int


@dataclass(frozen=True)
class InferenceRequest:
    """Parent-to-child request carrying the newest usable observation."""

    observation: Observation
    requested_ns: int
    request_id: int = 0


@dataclass(frozen=True)
class InferenceResult:
    """Child-to-parent joint-action chunk with full timing provenance."""

    chunk: np.ndarray
    observed_ns: int
    started_ns: int
    finished_ns: int
    requested_ns: int | None = None
    cam1_captured_ns: int | None = None
    cam2_captured_ns: int | None = None
    input_state: np.ndarray | None = None
    fixed_diffusion_noise_seed: int | None = None
    request_id: int = 0
    image_enqueued: bool = False
    normalized_chunk: np.ndarray | None = None
    rtc_used: bool = False
    inference_delay_steps: int = 0
