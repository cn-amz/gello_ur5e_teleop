#!/usr/bin/env python3
"""Cross-backend consistency harness for an RTC-capable model.

Once the model team re-exports g2_denoise.onnx with RTC inputs, the SAME input
bundle must produce the same chunk through every backend.  Run this on the edge
machine:

    python verify_rtc_model.py --models <onnx dir> \
        [--pytorch <ckpt>] [--trt <engines dir>] [--tol 1e-3]

It compares PyTorch vs ONNX vs TensorRT (whichever are available) on identical
inputs, including RTC-conditional inputs (prev_chunk_left_over, inference_delay).

The ``--fake`` smoke mode exercises the plumbing with the deterministic fake and
is what CI runs before a real RTC model exists.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

_EDGE = Path(__file__).resolve().parent
sys.path.insert(0, str(_EDGE))                       # top-level fallback
sys.path.insert(0, str(_EDGE.parent))                # deploy/ for `edge`/`tests`
from edge.rtc_compat import RTCAdapter          # noqa: E402
from edge.tests.fake_model import FakeRuntime   # noqa: E402


def _bundle(rt, rtc_enabled, seed=7):
    rng = np.random.RandomState(seed)
    img = rng.rand(1, 3, 480, 640).astype(np.float32)
    state = (rng.rand(1, 7).astype(np.float32) * 2 - 1)
    noise = rng.randn(1, rt.CHUNK, rt.MAX_ACTION_DIM).astype(np.float32)
    prev = (rng.rand(23, rt.MAX_ACTION_DIM).astype(np.float32) * 2 - 1) if rtc_enabled else None
    return {"img1": img, "img2": img, "state": state, "noise": noise,
            "prev_chunk_left_over": prev, "inference_delay": 2}


def numpy_backend(runtime, rtc_enabled):
    adapter = RTCAdapter(runtime, "on" if rtc_enabled else "off")

    def run(b):
        norm, raw, info = adapter.compute_action_chunk_full(
            b["img1"], b["img2"], b["state"], noise=b["noise"],
            prev_chunk_left_over=b["prev_chunk_left_over"],
            inference_delay=b["inference_delay"])
        assert info["rtc_used"] == rtc_enabled
        return norm
    return run


def onnx_backend(models_dir, rtc_enabled):
    from runtime import SmolVLARuntime
    rt = SmolVLARuntime(models_dir, provider="cpu")
    return numpy_backend(rt, rtc_enabled), rt


def pytorch_backend(ckpt):
    raise NotImplementedError(
        "PyTorch RTC backend: load SmolVLAPolicy.from_pretrained(ckpt) with "
        "rtc_config.enabled=True, run policy.predict_action_chunk(batch, "
        "inference_delay=..., prev_chunk_left_over=...), and return the "
        "normalized chunk. Not wired up until the model team delivers it.")


def trt_backend(engines_dir, rtc_enabled):
    from runtime import SmolVLARuntime
    rt = SmolVLARuntime(models_dir, provider="trt", engines_dir=engines_dir)
    return numpy_backend(rt, rtc_enabled), rt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="onnx")
    ap.add_argument("--pytorch", default=None, help="checkpoint dir with an RTC-enabled policy")
    ap.add_argument("--trt", default=None, help="TensorRT engines dir")
    ap.add_argument("--rtc", action="store_true", help="feed RTC-conditional inputs")
    ap.add_argument("--fake", action="store_true", help="smoke-test with the fake runtime")
    ap.add_argument("--tol", type=float, default=1e-3)
    args = ap.parse_args()

    backends = {}

    if args.fake:
        # Each backend gets its OWN runtime: the fake is stateful (last_value),
        # and real backends own independent sessions anyway.
        def direct_backend(rt2, rtc_enabled):
            def run(b):
                norm, raw = rt2.compute_action_chunk_full(
                    b["img1"], b["img2"], b["state"], noise=b["noise"],
                    prev_chunk_left_over=b["prev_chunk_left_over"],
                    inference_delay=b["inference_delay"])
                return norm
            return run
        backends["numpy(adapter)"] = numpy_backend(
            FakeRuntime(rtc_capable=args.rtc), args.rtc)
        backends["numpy(direct)"] = direct_backend(
            FakeRuntime(rtc_capable=args.rtc), args.rtc)
    else:
        onnx_fn, _ = onnx_backend(Path(args.models), args.rtc)
        backends["onnx"] = onnx_fn
        if args.pytorch:
            backends["pytorch"] = pytorch_backend(args.pytorch)
        if args.trt:
            trt_fn, _ = trt_backend(args.trt, args.rtc)
            backends["tensorrt"] = trt_fn

    if len(backends) < 2:
        raise SystemExit("need at least two backends (use --fake plus one more, or ONNX + TRT)")

    rt_ref = FakeRuntime(rtc_capable=args.rtc)
    b = _bundle(rt_ref, args.rtc)
    outs = {name: fn(b) for name, fn in backends.items()}

    names = list(outs)
    ok = True
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, c = outs[names[i]], outs[names[j]]
            d = float(np.abs(a - c).max())
            status = "PASS" if d < args.tol else "FAIL"
            ok &= d < args.tol
            print(f"  [{status}] {names[i]:14s} vs {names[j]:14s}: max_abs_diff = {d:.3e} "
                  f"(tol {args.tol})")
    print("CONSISTENT" if ok else "INCONSISTENT")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
