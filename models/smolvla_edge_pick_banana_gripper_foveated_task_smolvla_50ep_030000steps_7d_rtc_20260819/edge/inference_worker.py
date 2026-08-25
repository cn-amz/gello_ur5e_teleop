#!/usr/bin/env python3
"""Background thread that produces action chunks asynchronously (RTC-aware).

Mirrors lerobot's RTC inference loop: on each iteration it reads the latest
observation, asks the queue for the unconsumed normalized prefix
(``get_left_over``), estimates ``inference_delay`` from measured latency, runs
the model, and merges the result.  ``process_once`` is exposed so tests can
drive one iteration synchronously; the thread loops over it.
"""
from __future__ import annotations

import math
import threading
import time
import traceback

try:
    from .action_queue import LatencyTracker   # package import (`edge.inference_worker`)
except ImportError:                            # flat import (`python edge/inference_worker.py`)
    from action_queue import LatencyTracker


class InferenceWorker(threading.Thread):
    def __init__(self, adapter, queue, *, control_dt: float = 0.02,
                 queue_threshold: int = 30, max_guidance_weight=None,
                 execution_horizon=None, fixed_noise=None, name="RTCInference"):
        """Args:
            adapter: object with ``compute_action_chunk_full(...)`` and
                ``rtc_used`` (from RTCAdapter).
            queue: ActionQueue (its ``rtc_enabled`` must match adapter.rtc_used).
            control_dt: seconds per control tick (1/fps).
            queue_threshold: stop producing while qsize is above this, so a fast
                model cannot grow the queue without bound.
            max_guidance_weight / execution_horizon: passed through to the model
                interface for RTC tuning (ignored by today's ONNX).
            fixed_noise: [1,50,32] deterministic noise (self-test only).
        """
        super().__init__(name=name, daemon=True)
        self.adapter = adapter
        self.queue = queue
        self.control_dt = control_dt
        self.queue_threshold = queue_threshold
        self.max_guidance_weight = max_guidance_weight
        self.execution_horizon = execution_horizon
        self.fixed_noise = fixed_noise
        self.latency = LatencyTracker(maxlen=100)
        self._obs = None
        self._obs_lock = threading.Lock()
        # NOTE: must not be named ``_stop`` — that shadows threading.Thread._stop()
        # (an internal method) and breaks join().
        self._stop_event = threading.Event()
        self.chunks_produced = 0
        self.last_info = {}

    # ---------- observation ingestion (called from control thread) ----------
    def notify_observation(self, img_cam1, img_cam2, state) -> None:
        with self._obs_lock:
            self._obs = (img_cam1, img_cam2, state)

    def stop(self) -> None:
        self._stop_event.set()

    # ---------- producer ----------
    def run(self):
        try:
            while not self._stop_event.is_set():
                if not self.process_once():
                    time.sleep(0.005)
        except Exception:
            self.last_info = {"error": traceback.format_exc()}
            raise

    def process_once(self) -> bool:
        """One producer iteration: infer a chunk and merge it into the queue.

        Returns True if inference+merge ran, False if there was nothing to do.
        Deterministic enough for tests to drive synchronously.
        """
        with self._obs_lock:
            obs = self._obs
        if obs is None or self.queue.qsize() > self.queue_threshold:
            return False
        img1, img2, state = obs

        idx_before = self.queue.get_action_index()
        # The RTC prefix is the unconsumed NORMALIZED tail of the current chunk.
        # In fallback mode (rtc_used False) the plain model cannot use it -> None.
        prev = self.queue.get_left_over() if self.adapter.rtc_used else None
        delay = self._delay_from_latency()

        t0 = time.perf_counter()
        norm, raw, info = self.adapter.compute_action_chunk_full(
            img1, img2, state,
            prev_chunk_left_over=prev,
            inference_delay=delay,
            guidance_weight=self.max_guidance_weight,
            execution_horizon=self.execution_horizon,
            noise=self.fixed_noise,
        )
        latency = time.perf_counter() - t0
        self.latency.add(latency)
        new_delay = self._delay_from_latency(latency)
        produced_at = time.perf_counter()
        meta = self.queue.merge(norm, raw, new_delay, idx_before, produced_at=produced_at)
        self.chunks_produced += 1
        self.last_info = {
            **info,
            "merge": meta,
            "latency_s": latency,
            "inference_delay": new_delay,
            "chunk_seq": self.queue.produced_seq,
        }
        return True

    def _delay_from_latency(self, latency=None) -> int:
        l = latency if latency is not None else self.latency.max()
        if not l:
            return 0
        return int(math.ceil(l / self.control_dt))
