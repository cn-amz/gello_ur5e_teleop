#!/usr/bin/env python3
"""RTC action queue + latency tracking (numpy port of lerobot's ActionQueue).

Two merge modes, matching lerobot's semantics exactly:

* RTC mode (``rtc_enabled=True``): a new chunk **replaces** the whole queue.
  The first ``real_delay`` steps are dropped (they correspond to control ticks
  already executed while the chunk was being computed); the model is expected
  to have repaired the overlap with the previous chunk's leftover via guidance
  (inpainting), so continuity comes from the model, not from concatenation.

* Non-RTC fallback (``rtc_enabled=False``): the new chunk is **appended** to
  the unconsumed tail of the old chunk, so continuity is guaranteed by
  construction. This is the mode that works with today's exported ONNX.

``original_queue`` stores the model output BEFORE unnormalization (normalized
[50,32]); ``queue`` stores the raw [50,7] actions actually dispatched.  The
leftover prefix fed back into the model is taken from ``original_queue`` so it
lives in the same normalized space the model denoises in.
"""
from __future__ import annotations

from collections import deque
from threading import Lock

import numpy as np


class LatencyTracker:
    """Sliding window of inference latencies; provides max / percentile queries."""

    def __init__(self, maxlen: int = 100):
        self._values = deque(maxlen=maxlen)
        self.max_latency = 0.0

    def reset(self) -> None:
        self._values.clear()
        self.max_latency = 0.0

    def add(self, latency: float) -> None:
        val = float(latency)
        if val < 0:
            return
        self._values.append(val)
        self.max_latency = max(self.max_latency, val)

    def __len__(self) -> int:
        return len(self._values)

    def max(self) -> float:
        return self.max_latency

    def percentile(self, q: float) -> float:
        if not self._values:
            return 0.0
        if q <= 0.0:
            return min(self._values)
        if q >= 1.0:
            return self.max_latency
        arr = np.array(list(self._values), dtype=np.float32)
        return float(np.quantile(arr, q))

    def p95(self) -> float:
        return self.percentile(0.95)


class ActionQueue:
    """Thread-safe queue for real-time chunk consumption.

    Attributes:
        queue: raw [T,7] actions for dispatch (post-unnormalize).
        original_queue: normalized [T,32] model output (pre-unnormalize).
        last_index: index of the next action to consume (== active_index).
        rtc_enabled: merge semantics (replace vs append).
    """

    def __init__(self, rtc_enabled: bool = False, action_dim: int = 7,
                 max_action_dim: int = 32):
        self.rtc_enabled = rtc_enabled
        self.action_dim = action_dim
        self.max_action_dim = max_action_dim
        self.queue: np.ndarray | None = None            # raw [T,7]
        self.original_queue: np.ndarray | None = None   # normalized [T,32]
        self.lock = Lock()
        self.last_index = 0
        self.produced_seq = -1     # which chunk (seq) produced the current queue
        self.produced_at = 0.0     # monotonic time the current chunk was produced
        self.real_delay_last = 0   # delay applied in the last merge

    # ---------- consumption ----------
    def get(self) -> np.ndarray | None:
        """Pop the next raw action row [7]; None when the queue is exhausted."""
        with self.lock:
            if self.queue is None or self.last_index >= len(self.queue):
                return None
            action = self.queue[self.last_index]
            self.last_index += 1
            return action.copy()

    def qsize(self) -> int:
        with self.lock:
            if self.queue is None:
                return 0
            return len(self.queue) - self.last_index

    def empty(self) -> bool:
        return self.qsize() <= 0

    def get_action_index(self) -> int:
        with self.lock:
            return self.last_index

    # ---------- RTC prefix ----------
    def get_left_over(self) -> np.ndarray | None:
        """Unconsumed normalized [n,32] tail of the current chunk (RTC prefix)."""
        with self.lock:
            if self.original_queue is None:
                return None
            return self.original_queue[self.last_index:].copy()

    def get_processed_left_over(self) -> np.ndarray | None:
        """Unconsumed raw [n,7] tail of the current chunk."""
        with self.lock:
            if self.queue is None:
                return None
            return self.queue[self.last_index:].copy()

    # ---------- production ----------
    def clear(self) -> None:
        with self.lock:
            self.queue = None
            self.original_queue = None
            self.last_index = 0
            self.produced_seq = -1
            self.produced_at = 0.0

    def merge(self, original_actions: np.ndarray, processed_actions: np.ndarray,
              real_delay: int, action_index_before_inference: int | None = None,
              produced_at: float = 0.0) -> dict:
        """Merge a freshly computed chunk.

        Args:
            original_actions: normalized [50,32] model output (pre-unnormalize).
            processed_actions: raw [50,7] actions for dispatch.
            real_delay: control ticks spent during inference (latency / control_dt).
            action_index_before_inference: queue index when inference started
                (used to cross-check the delay against actually consumed actions).
            produced_at: monotonic timestamp the chunk finished computing.

        Returns:
            A dict of what the merge actually did (metrics / debug).
        """
        with self.lock:
            delay = self._check_and_resolve_delays(
                real_delay, action_index_before_inference)
            if self.rtc_enabled:
                return self._replace_actions_queue(
                    original_actions, processed_actions, delay, produced_at)
            return self._append_actions_queue(
                original_actions, processed_actions, produced_at)

    def _replace_actions_queue(self, original, processed, delay, produced_at) -> dict:
        """RTC mode: drop the first `delay` steps, then replace the queue."""
        clamped = int(max(0, min(delay, len(original), len(processed))))
        self.original_queue = original[clamped:].copy()
        self.queue = processed[clamped:].copy()
        self.last_index = 0
        self.produced_seq += 1
        self.produced_at = produced_at
        self.real_delay_last = clamped
        return {"mode": "replace", "dropped_steps": clamped, "qsize": len(self.queue)}

    def _append_actions_queue(self, original, processed, produced_at) -> dict:
        """Non-RTC mode: keep unconsumed tail, append the new chunk."""
        if self.queue is None:
            self.original_queue = original.copy()
            self.queue = processed.copy()
            self.produced_seq += 1
            self.produced_at = produced_at
            return {"mode": "append", "dropped_steps": 0, "qsize": len(self.queue)}

        self.original_queue = np.concatenate(
            [self.original_queue[self.last_index:], original.copy()], axis=0)
        self.queue = np.concatenate(
            [self.queue[self.last_index:], processed.copy()], axis=0)
        self.last_index = 0
        self.produced_seq += 1
        self.produced_at = produced_at
        return {"mode": "append", "dropped_steps": 0, "qsize": len(self.queue)}

    def _check_and_resolve_delays(self, real_delay: int,
                                  action_index_before_inference: int | None) -> int:
        """Return how many leading steps of the new chunk to drop.

        The dropped steps correspond to timeline positions already covered by
        actions executed from the previous chunk while this chunk was being
        computed.  ``indexes_diff`` (how many actions were actually consumed
        during inference) is ground truth; the latency estimate
        ``ceil(latency / control_dt)`` is only a fallback when no baseline was
        recorded (e.g. right after a reset).  Using the consumed count keeps the
        dispatched action index contiguous regardless of scheduling jitter.
        """
        effective = max(0, int(real_delay))
        if action_index_before_inference is not None:
            indexes_diff = max(0, self.last_index - action_index_before_inference)
            if indexes_diff > 0:
                return indexes_diff
        return effective
