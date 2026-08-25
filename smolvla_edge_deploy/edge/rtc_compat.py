"""ONNX RTC capability detection and prefix-mask construction.

This module is deliberately independent of the model package.  A legacy ONNX
directory remains supported; RTC is enabled only when the loaded G2 graph
exposes both required inputs.
"""
from __future__ import annotations

import numpy as np


def detect_rtc_support(g2_input_names, g1_input_names=()):
    g2 = set(g2_input_names)
    g1 = set(g1_input_names)
    support = {
        "prev_chunk_left_over": "prev_chunk_left_over" in g2,
        "prev_chunk_mask": "prev_chunk_mask" in g2,
        "inference_delay": "inference_delay" in g2,
        "guidance_weight": "guidance_weight" in g2,
        "execution_horizon": "execution_horizon" in g2,
        "g1_prev_chunk_left_over": "prev_chunk_left_over" in g1,
    }
    support["model_rtc"] = (
        support["prev_chunk_left_over"] and support["prev_chunk_mask"]
    )
    return support


def build_prefix_mask(prefix_len, inference_delay, execution_horizon=10, total=50):
    """Build the LeRobot-compatible linear prefix weights."""
    total = int(total)
    prefix_len = min(max(int(prefix_len), 0), total)
    if prefix_len == 0:
        return np.zeros(total, dtype=np.float32)
    start = min(max(int(inference_delay), 0), total)
    end = min(max(int(execution_horizon), 0), prefix_len, total)
    if end <= start:
        return np.r_[np.ones(start, dtype=np.float32),
                     np.zeros(total - start, dtype=np.float32)]
    ramp = np.linspace(1.0, 0.0, end - start + 2, dtype=np.float32)[1:-1]
    return np.r_[np.ones(start, dtype=np.float32), ramp,
                 np.zeros(total - end, dtype=np.float32)]
