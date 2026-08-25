#!/usr/bin/env python3
"""RTC capability detection + model interface adapter for the edge runtime.

The deployment must never *fake* RTC: if the loaded ONNX models do not expose the
RTC inputs, we run the plain chunk path and say so.  ``detect_rtc_support`` reads
the actual session input names; ``RTCAdapter`` routes every call through that
detection.

The shipped RTC model adds exactly two inputs to ``g2_denoise.onnx``:
    prev_chunk_left_over : float32 [1,50,32]  normalized, zero-padded to 50 rows
    prev_chunk_mask      : float32 [1,50]     lerobot prefix weights
        ones(prefix) ++ linspace(1,0,horizon-delay+2)[1:-1] ++ zeros(50-horizon)
        all-zeros  => guidance OFF (the no-previous-chunk / first-inference case)
        produced here by :func:`build_prefix_mask` from (prefix_len, inference_delay,
        execution_horizon=10).  inference_delay itself is NOT a graph input — it is
        consumed at the edge to build the mask.

Optional inputs some models may expose (then fed through if present):
    inference_delay      : int64  [1]         control ticks elapsed during inference
    guidance_weight      : float32 [1]        per-step guidance scale; -1 = auto
    execution_horizon    : int64  [1]         prefix-ramp length (default 10)

See the top-level RTC report for the full model-side contract.
"""
from __future__ import annotations

import numpy as np


# RTC inputs the edge may feed to G2, in the order they are detected.
RTC_G2_INPUTS = (
    "prev_chunk_left_over",
    "prev_chunk_mask",
    "inference_delay",
    "guidance_weight",
    "execution_horizon",
)
RTC_G1_INPUTS = ("prev_chunk_left_over",)


def detect_rtc_support(g2_input_names, g1_input_names=None) -> dict:
    """Report which RTC inputs the loaded sessions actually accept."""
    g2 = set(g2_input_names)
    g1 = set(g1_input_names or [])
    support = {k: k in g2 for k in RTC_G2_INPUTS}
    support["g1_prev_chunk_left_over"] = "prev_chunk_left_over" in g1
    # A model is only "truly RTC" if it can condition the denoiser on the
    # leftover prefix AND we can switch guidance on/off per step.  The shipped
    # model does both via prev_chunk_left_over + prev_chunk_mask.
    support["model_rtc"] = support["prev_chunk_left_over"] and support["prev_chunk_mask"]
    return support


def build_prefix_mask(prefix_len: int, inference_delay: int,
                      execution_horizon: int, total: int) -> np.ndarray:
    """Prefix weights over [0,total): 1.0 on [0, delay), LINEAR 1->0 ramp over
    [delay, horizon), 0 beyond.  Mirrors lerobot ``get_prefix_weights`` with the
    LINEAR ``prefix_attention_schedule`` (the training-side default):

        ones(delay) ++ linspace(1,0, horizon-delay+2)[1:-1] ++ zeros(total-horizon)

    Only used if a future model exposes ``prev_chunk_mask`` as an input.  If the
    model instead derives the mask internally from ``inference_delay`` +
    ``execution_horizon``, the edge does NOT pass this input.
    """
    start = int(min(inference_delay, prefix_len))
    end = int(min(execution_horizon, prefix_len))
    if end > start:
        linspace_steps = total - max(total - end, 0) - start
        ramp = np.linspace(1.0, 0.0, linspace_steps + 2, dtype=np.float32)[1:-1]
    else:
        ramp = np.array([], dtype=np.float32)
    weights = np.concatenate([
        np.ones(start, dtype=np.float32),
        ramp,
        np.zeros(total - end, dtype=np.float32),
    ])
    return weights


class RTCAdapter:
    """Wraps a runtime and exposes a single RTC-aware chunk interface.

    ``compute_action_chunk_full`` returns BOTH the normalized [50,32] model output
    (needed as the RTC prefix / ``original_queue``) and the raw [50,7] actions for
    dispatch.  RTC arguments are forwarded to G2 only when the model supports them;
    otherwise they are ignored and a plain chunk is computed (``rtc_used=False``).

    Args:
        runtime: object exposing ``compute_action_chunk_full``, ``rtc_support()``,
            ``NUM_STEPS``, ``CHUNK``, ``MAX_ACTION_DIM`` (the edge runtime).
        requested: "on"  -> require real model RTC (raise if the model lacks it);
                   "auto" -> use model RTC if available, else fall back;
                   "off"  -> always fall back (plain chunks).
    """

    def __init__(self, runtime, requested: str = "auto"):
        self.runtime = runtime
        if requested not in ("on", "auto", "off"):
            raise ValueError(f"requested must be on|auto|off, got {requested!r}")
        self.requested = requested
        self.support = runtime.rtc_support()
        self.rtc_capable = bool(self.support.get("model_rtc"))
        self.rtc_used = self.rtc_capable and requested in ("on", "auto")
        self.degraded = requested == "on" and not self.rtc_capable

    def describe(self) -> str:
        return (f"rtc_capable={self.rtc_capable} requested={self.requested} "
                f"rtc_used={self.rtc_used} degraded={self.degraded}")

    def compute_action_chunk_full(self, img_cam1, img_cam2, state, noise=None,
                                  prev_chunk_left_over=None, inference_delay: int = 0,
                                  guidance_weight=None, execution_horizon: int = None):
        """Returns (normalized [50,32], raw [50,7], info-dict)."""
        rtc_feed = self._build_rtc_feed(
            prev_chunk_left_over, inference_delay, guidance_weight, execution_horizon)
        norm, raw = self.runtime.compute_action_chunk_full(
            img_cam1, img_cam2, state, noise=noise, **rtc_feed)
        info = {"rtc_used": self.rtc_used, "support": dict(self.support)}
        if not self.rtc_used and (prev_chunk_left_over is not None or inference_delay):
            info["rtc_args_ignored"] = True
        return norm, raw, info

    def _build_rtc_feed(self, prev_chunk_left_over, inference_delay,
                        guidance_weight, execution_horizon) -> dict:
        if not self.rtc_used:
            return {}
        feed = {"inference_delay": int(inference_delay)}
        if prev_chunk_left_over is not None:
            feed["prev_chunk_left_over"] = prev_chunk_left_over
        if guidance_weight is not None:
            feed["guidance_weight"] = float(guidance_weight)
        if execution_horizon is not None:
            feed["execution_horizon"] = int(execution_horizon)
        return feed
