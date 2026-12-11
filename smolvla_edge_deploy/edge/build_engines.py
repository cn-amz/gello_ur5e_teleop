#!/usr/bin/env python3
"""
Build diagnostic native TensorRT plans for g1_prefix.onnx + g2_denoise.onnx on
the EDGE machine (the 4060 laptop). Engines are bound to this exact
GPU/driver/TRT version — do NOT transfer engines between machines.

The deployed SmolVLA runtime uses ONNX Runtime's TensorRT EP with its own
engine cache (``onnx/engines/ort_trt_fp32`` or ``ort_trt_fp16``), not these
native plans. Use the ``smolvla_autonomy_2hz_trt_*.yaml`` configs for normal
runtime benchmarking.

Usage:
  python build_engines.py --models <onnx dir> --out <engines dir> [--fp16]

Recommended first pass: fp32 (correct, no precision risk, ~1-2 min build).
Then fp16 (faster on 4060) once fp32 self_test passes.

Requires: tensorrt python package + matching CUDA/driver on the edge.
"""
import argparse
import os
import time
from pathlib import Path

import numpy as np


def build(model_path, out_path, fp16):
    import tensorrt as trt
    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(model_path)):
        for i in range(parser.num_errors):
            print(parser.get_error(i))
        raise RuntimeError(f"failed to parse {model_path}")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)  # 2 GiB
    if fp16 and builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)

    t0 = time.perf_counter()
    engine = builder.build_serialized_network(network, config)
    out_path.write_bytes(engine)
    print(f"built {out_path.name}: {os.path.getsize(out_path)/1e6:.0f} MB in "
          f"{time.perf_counter()-t0:.0f}s ({'fp16' if fp16 else 'fp32'})")


def main():
    ap = argparse.ArgumentParser()
    _HERE = Path(__file__).resolve().parent.parent  # package root (edge/..)
    ap.add_argument("--models", default=str(_HERE / "onnx"))
    ap.add_argument("--out", default="engines")
    ap.add_argument("--fp16", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("g1_prefix.onnx", "g2_denoise.onnx"):
        build(Path(args.models) / name, out / (Path(name).stem + ".engine"), args.fp16)
    print("done. engines in", out)


if __name__ == "__main__":
    main()
