# SmolVLA Fixed-Task Autonomous Execution Design

**Status:** approved for planning

## Purpose and scope

Run the exported SmolVLA policy for one fixed task: pick the banana and place it
on the white paper in the training layout. The first hardware stage is a
read-only-actuation dry run; physical motion requires a separate explicit
`--execute` opt-in. The operator manually ends a successful run, and every run
has a 60-second hard timeout.

This design adds a policy execution path without changing GELLO teleoperation
behaviour, calibration values, or the existing real-hardware safety contract.

## Verified model and hardware contract

The deployment package is `smolvla_edge_deploy/`:

- `cam1`: wrist D435i RGB; `cam2`: fixed external RGB.
- Both images are RGB `640x480`; the exported graph performs remaining image
  preprocessing.
- Observation state is seven raw values: six UR5e joint positions in radians
  followed by gripper closedness (`0=open`, `1=closed`).
- Each inference returns a `[50, 7]` **joint-action** chunk: six joint targets
  in radians plus gripper closedness. It is not an end-effector pose, so no IK
  transforms the policy output.
- On the local RTX 4060 Laptop GPU, CUDA ONNX Runtime 1.28.0 passes the saved
  A800 reference check with `max|chunk-ref| = 2.21e-04` (acceptance limit
  `2e-02`). Steady full-chunk latency is median `235.8 ms`, P95 `236.8 ms`.

The 50 Hz action stream therefore cannot synchronously re-infer every 20 ms.
It must consume an action chunk while the next chunk is being inferred.

## Process and module boundaries

The implementation turns `smolvla_edge_deploy` and its `edge` directory into
Python packages. The user-facing command, run from the repository root, is:

```bash
python -m smolvla_edge_deploy.edge.autonomy \
  --models smolvla_edge_deploy/onnx
```

`--execute` is absent by default and is the only way to arm physical motion.

### Control process

The parent process owns all physical interfaces and is the only process allowed
to call the real backend:

1. Start the existing D435i and external-camera capture workers and retain each
   source's newest RGB frame and capture timestamp.
2. Read the UR5e's current joints at the 50 Hz control period.
3. Check sensor freshness and camera-pair skew, schedule inference requests,
   select a valid action, and call `RealBackend.step()`.
4. Own lifecycle shutdown: `disengage()` is reached for every armed exit path,
   so `servoStop()` and `stopScript()` remain the existing single shutdown path.

The control process has exactly one RTDE owner. It never shares its RTDE or
gripper objects with another process.

### Inference process

A spawned child process owns `SmolVLARuntime` and CUDA. It starts with Python's
`spawn` method, not `fork`, so CUDA is initialized only in the child.

The parent-to-child request mailbox has capacity one. A request contains the
latest paired RGB frames, the matching current state, and a monotonic capture
timestamp. If an inference is already underway, a new request replaces any
waiting request rather than accumulating stale camera data. The result mailbox
also has capacity one and returns the chunk, source timestamp, and inference
start/end timestamps.

This boundary prevents GPU execution and model logging from blocking the 50 Hz
RTDE loop. Copying two RGB frames about four times per second is acceptable for
the first safe implementation; shared-memory transport is an explicitly
deferred optimisation.

### Scheduling and dispatch

After a result arrives, the action scheduler calculates:

```text
first_index = ceil((result_monotonic - observation_monotonic) / 0.020 s)
```

It starts consuming at `first_index`, rather than `chunk[0]`, because the first
roughly 12 actions describe instants that passed during 4060 inference. The
control loop then consumes one remaining action each 20 ms while immediately
requesting the next inference from the newest observations. A result whose
first index is outside the 50-action chunk is rejected as stale.

For every candidate action:

1. Reject a wrong-shaped or non-finite result.
2. Clip the gripper scalar to `[0, 1]` and convert it to the established
   `0..255` control convention.
3. Pass the six joint targets and gripper control through `RealBackend.step()`.
   This preserves the mandatory `SafetyFilter`, RTDE health check, velocity and
   acceleration shaping, joint limits, tracking-lag guard, TCP-floor guard, and
   DH-gripper writer thread.

No policy code may call `servoJ` directly. Kinematics remain diagnostic only:
the existing forward-kinematics TCP-floor check stays active; IK is neither
needed nor permitted for the policy's joint-space action output.

## Safety state machine

```text
INIT -> WAITING -> DRY_RUN | EXECUTING -> STOPPED
```

- **INIT** loads CUDA, runs the saved ONNX numerical self-test, and warms up
  inference. Any failure exits before opening the control path.
- **WAITING** gathers sensors and connects read/control plumbing without
  issuing a target. It requires both frames no older than 100 ms and a camera
  pair skew no greater than 50 ms.
- **DRY_RUN** exercises the full observation, inference, latency compensation,
  output validation, and SafetyFilter chain, but uses the backend's dry-run
  command sink and forcibly disables gripper writes. It records commands that
  would have been sent.
- **EXECUTING** is available only with explicit `--execute`; it has the same
  guards as dry run and uses the real backend.
- **STOPPED** stops the inference child and leaves the backend through its
  normal disengage path. It never resumes automatically.

In an armed state, immediately stop on camera expiry/skew, an inference error
or latency above 300 ms, an exhausted or stale chunk, invalid model output, a
SafetyFilter disengage request, unhealthy RTDE state, operator exit, or the
60-second timeout. Returning to execution always requires a fresh `WAITING`
cycle.

## Runtime environment

`smolvla_ur5e` uses `onnxruntime-gpu==1.28.0` with CUDA 13 / cuDNN 9 libraries
installed under its Python site-packages directory. The autonomy launcher must
derive and prepend these two directories to its child process
`LD_LIBRARY_PATH`:

```text
$CONDA_PREFIX/lib/python3.12/site-packages/nvidia/cu13/lib
$CONDA_PREFIX/lib/python3.12/site-packages/nvidia/cudnn/lib
```

This is process-local; the launcher must not modify shell startup files or
global system library configuration. Startup verifies that
`CUDAExecutionProvider` is the provider actually selected, not merely listed as
available.

## Logs and acceptance gates

Each run creates a timestamped audit directory containing structured events:

- sensor timestamps, frame ages, camera skew, and current state;
- inference source/result timestamps, latency, action-chunk index, and CUDA
  provider;
- raw policy action, post-validation action, SafetyFilter outcome, and the
  dry-run `would_send` flag;
- RTDE health and the terminal stop reason.

Acceptance proceeds in this order:

1. Offline unit tests covering frame freshness, mailbox replacement,
   latency-index selection, invalid/stale chunks, timeout exits, and the
   guarantee that dry-run writes neither RTDE motion nor gripper registers.
2. RTX 4060 self-test confirming CUDA execution and reference error no greater
   than `0.02`.
3. A 60-second real-sensor dry run confirming fresh dual-camera observations,
   no inference timeout, and sensible filtered `would_send` commands.
4. A supervised fixed-task `--execute` run with the emergency stop accessible.
   The operator ends the run manually; any safety event ends it automatically.

## Deferred TensorRT optimisation

The current CUDA path emits ONNX Runtime fallback warnings and takes about
236 ms per chunk. After the above path is accepted, separately build local
TensorRT engines on the RTX 4060, run the same reference self-test in FP32 then
FP16, and remeasure latency. TensorRT optimisation must not change the
asynchronous action-chunk architecture or relax any safety guard.

## Out of scope

- Generalisation beyond the original banana/white-paper layout.
- Automatic task-success classification.
- IK-based action conversion.
- Changes to GELLO mapping, `UR5E_HOME`, RTDE control constants, or existing
  `SafetyFilter` semantics.
