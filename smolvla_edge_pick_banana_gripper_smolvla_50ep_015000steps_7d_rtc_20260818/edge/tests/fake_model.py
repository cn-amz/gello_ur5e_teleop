#!/usr/bin/env python3
"""Deterministic stand-in for the edge runtime + RTC-capable model.

The fake reproduces the OBSERVABLE behaviour the deploy relies on, not the
internal transformer math:

* ``rtc_capable=True``: when ``prev_chunk_left_over`` is supplied, the first
  ``n = len(prev)`` rows of the new normalized chunk equal ``prev`` (the model
  "repaired" the overlap exactly) and rows ``n..`` continue the trajectory from
  ``prev[-1]``.  This is what inpainting/guidance is supposed to deliver.
* ``rtc_capable=False``: the chunk is a fresh deterministic ramp (plain chunk),
  RTC arguments are ignored.

Rows are encoded so tests can verify continuity by reading coordinate 0.
"""
import time

import numpy as np


class FakeRuntime:
    CHUNK = 50
    MAX_ACTION_DIM = 32
    ACTION_DIM = 7
    NUM_STEPS = 10
    DT = -0.1

    def __init__(self, rtc_capable: bool = True, latency_s: float = 0.0):
        self._rtc_capable = rtc_capable
        self.latency_s = latency_s
        self.action_std = np.ones(self.ACTION_DIM, dtype=np.float32)
        self.action_mean = np.zeros(self.ACTION_DIM, dtype=np.float32)
        self.last_value = 0.0

    def rtc_support(self):
        return {
            "prev_chunk_left_over": self._rtc_capable,
            "prev_chunk_mask": False,
            "inference_delay": self._rtc_capable,
            "guidance_weight": False,
            "execution_horizon": False,
            "model_rtc": self._rtc_capable,
        }

    def compute_action_chunk_full(self, img_cam1, img_cam2, state, noise=None,
                                  inference_delay=0, prev_chunk_left_over=None,
                                  guidance_weight=None, execution_horizon=None):
        if self.latency_s:
            time.sleep(self.latency_s)

        chunk, dim = self.CHUNK, self.MAX_ACTION_DIM
        norm = np.zeros((chunk, dim), dtype=np.float32)

        if self._rtc_capable and prev_chunk_left_over is not None:
            prev = np.asarray(prev_chunk_left_over, dtype=np.float32)
            n = int(min(prev.shape[0], chunk))
            norm[:n] = prev[:n]
            start = float(prev[n - 1, 0] + 1.0) if n > 0 else self.last_value
        else:
            n = 0
            start = self.last_value

        for i in range(n, chunk):
            norm[i, 0] = start + (i - n)
        self.last_value = start + (chunk - n)

        raw = norm[:, : self.ACTION_DIM] * self.action_std + self.action_mean
        return norm, raw
