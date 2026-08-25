#!/usr/bin/env python3
"""Control-loop consumer for the RTC edge deployment.

``RTCEdgeScheduler.step`` is called once per control tick: it pushes the latest
observation to the worker, pops the next action from the queue, and reports
metrics.  It does NOT talk to RTDE / servoJ — the integrator wires the returned
action to the robot, so no low-level control code is touched here.

Two operating modes:

* RTC mode (queue ``rtc_enabled=True``): actions are dispatched straight from the
  queue.  Continuity comes from the model's inpainting, NOT from interpolation.
  On an underrun (model slower than control) the last action is held — never
  invented.

* Fallback mode (``rtc_enabled=False``): the queue appends chunks (old unconsumed
  prefix is preserved), and an optional 200 ms smoothstep blends the transition
  between the old chunk tail and the new chunk head.  This output-stage
  interpolation is the deployment's current behavior and is explicitly NOT RTC.
"""
from __future__ import annotations

import time

import numpy as np


def smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


class SmoothStepBlender:
    """Blends between two action sequences over a time window.

    ``begin`` starts a blend from the current action toward ``target``.  During
    the window the emitted action moves from the blend-start action to the target
    with a smoothstep curve.  Used only in fallback mode.
    """

    def __init__(self, window_s: float = 0.2):
        self.window_s = window_s
        self.active = False
        self._from = None
        self._to = None
        self._t0 = 0.0

    def begin(self, from_action: np.ndarray, to_action: np.ndarray, now: float) -> None:
        self.active = True
        self._from = np.asarray(from_action, dtype=np.float32).copy()
        self._to = np.asarray(to_action, dtype=np.float32).copy()
        self._t0 = now

    def sample(self, now: float) -> np.ndarray:
        if not self.active or self._from is None:
            raise RuntimeError("blender.sample() called while inactive")
        t = (now - self._t0) / max(self.window_s, 1e-9)
        if t >= 1.0:
            self.active = False
            return self._to.copy()
        a = float(smoothstep(np.array([t]))[0])
        return (1.0 - a) * self._from + a * self._to


class RTCEdgeScheduler:
    def __init__(self, worker, queue, *, control_dt: float = 0.02,
                 blend_window_s: float = 0.2, blend_enabled: bool | None = None):
        """Args:
            worker: InferenceWorker (owns the model + latency tracking).
            queue: ActionQueue.
            control_dt: seconds per control tick.
            blend_enabled: force output blending in fallback mode.  Defaults to
                ``not queue.rtc_enabled`` (blend only when NOT real RTC), so a
                truly RTC pipeline never interpolates the output.
        """
        self.worker = worker
        self.queue = queue
        self.control_dt = control_dt
        self.blend_window_s = blend_window_s
        self.blend_enabled = (not queue.rtc_enabled) if blend_enabled is None else blend_enabled
        self.blender = SmoothStepBlender(blend_window_s)
        self.rtc_used = bool(queue.rtc_enabled)
        self.last_action = None
        self.underruns = 0
        self.blend_events = 0
        self.history = []

    def notify_observation(self, img_cam1, img_cam2, state) -> None:
        self.worker.notify_observation(img_cam1, img_cam2, state)

    def step(self, img_cam1, img_cam2, state) -> dict:
        """One control tick.  Returns {'action': [7]|None, **metrics}."""
        self.worker.notify_observation(img_cam1, img_cam2, state)
        now = time.perf_counter()
        action = self.queue.get()

        metrics = {
            "rtc_used": self.rtc_used,
            "active_index": max(0, self.queue.get_action_index() - 1),
            "qsize": self.queue.qsize(),
            "chunk_seq": self.queue.produced_seq,
            "chunk_age_s": max(0.0, now - self.queue.produced_at) if self.queue.produced_seq >= 0 else 0.0,
            "latency_max_s": self.worker.latency.max(),
            "inference_delay_steps": self.queue.real_delay_last,
            "worker_chunks": self.worker.chunks_produced,
        }

        if action is None:
            self.underruns += 1
            metrics["underrun"] = True
            # Underrun: hold the last commanded action (never invent a motion).
            action = self.last_action.copy() if self.last_action is not None else None
            return self._finish_step(action, metrics, now)

        metrics["underrun"] = False
        next_index = self.queue.get_action_index()
        # Fallback output-stage blending (explicitly NOT RTC).
        if self.blender.active:
            action = self.blender.sample(now)
            metrics["blend_active"] = True
        elif self.blend_enabled and not self.rtc_used and self.last_action is not None \
                and next_index <= 1:
            # A fresh chunk just became active: blend from the previously
            # dispatched action into the new chunk head over the window.
            self.blender.begin(self.last_action, action, now)
            self.blend_events += 1
            metrics["blend_started"] = True
            action = self.blender.sample(now)  # t=0 -> blend start (== last_action)

        if self.last_action is not None:
            metrics["action_delta"] = float(np.linalg.norm(action - self.last_action))
        else:
            metrics["action_delta"] = 0.0
        self.last_action = action.copy()
        self.history.append(metrics)
        if len(self.history) > 5000:
            self.history.pop(0)
        return {"action": action, **metrics}

    def _finish_step(self, action, metrics, now):
        if self.blender.active:
            action = self.blender.sample(now)
            metrics["blend_active"] = True
        if action is not None:
            self.last_action = action.copy()
        self.history.append(metrics)
        return {"action": action, **metrics}

    # ---------- simulation / replay ----------
    def replay(self, observations, on_action=None, realtime: bool = False) -> list[dict]:
        """Drive the scheduler over a list of (img1, img2, state) observations.

        The worker must be started separately (or driven via process_once in a
        test harness).  Returns the per-tick metrics list.
        """
        for obs in observations:
            out = self.step(*obs)
            if on_action is not None:
                on_action(out["action"], out)
            if realtime:
                time.sleep(self.control_dt)
        return list(self.history)
