---
name: smolvla-rtc-deploy
description: Validate, benchmark, and run legacy or RTC SmolVLA ONNX deployments in gello_teleop. Use when switching model packages, checking RTC capability, rebuilding target TensorRT engines, or diagnosing inference and chunk continuity.
---

# SmolVLA RTC deployment

Use this workflow in `/home/kaly-guo/CodeSpcae/gello_teleop`.

## Model selection

`--models` must point to a model package's `onnx/` directory containing
`deploy_config.json`, `norm.npz`, `g1_prefix.onnx`, and `g2_denoise.onnx`.
Do not infer RTC from the directory name. Detect it from the loaded G2 session:
both `prev_chunk_left_over` and `prev_chunk_mask` are required for
`model_mode=rtc`; otherwise use `model_mode=legacy`.
The same path may be stored as `models:` in the timing YAML; an explicit
`--models` argument takes precedence.

## Validation

Run the runtime self-test before cameras or RTDE:

```bash
python -m smolvla_edge_deploy.edge.runtime --models "$SMOLVLA_MODELS"
```

Stop on CPU fallback, missing CUDA, or self-test failure. The RTC inputs are
normalized leftover actions `[1,50,32]` and prefix weights `[1,50]`.

## TensorRT

Export ONNX in the training project, but build `.engine` files on the target edge
GPU with matching CUDA/driver/TensorRT versions. Validate FP32 first, then FP16.
Never transfer an engine between different GPUs or software stacks.

## Runtime

After integration, keep the command shape unchanged:

```bash
python -m smolvla_edge_deploy.edge.autonomy \
  --models "$SMOLVLA_MODELS" \
  --execute --confirm-fixed-task
```

RTC inference carries the normalized unconsumed prefix and measured
`inference_delay_steps` into G2. Output smoothing is not RTC. Legacy models
retain the fallback scheduler.

To throttle policy inference without changing the 50 Hz servo loop, pass
`--config` with a YAML `timing` mapping. For example, `inference_hz: 2` and
`execution_points: 25` means one policy request every 25 control ticks. Reject
configs whose frequency and point count disagree.

## Safety and evidence

Always run dry-run first. Inspect `autonomy_runs/*/events.jsonl`; RTC runs must
contain `rtc_used=true` and `inference_delay_steps`. Stop on sensor, timeout,
backend, or stale-action errors. Keep model metadata and ONNX hashes with the
run when diagnosing regressions.
