# Runtime Package TCP Trajectory Analysis Design

## Goal

Provide a read-only, offline command that turns a recorded SmolVLA runtime
package into human-viewable SVG diagnostics, including the **actual executed
TCP** trajectory reconstructed from RTDE measured joints.

## Scope and constraints

- The tool is a new standalone script at
  `smolvla_edge_deploy/edge/analyze_runtime_package.py`.
- It must never import, create, connect to, or command an RTDE control client,
  camera, gripper, or inference worker.
- It consumes an existing `run_<time_ns>/control.npz`; it does not modify the
  runtime package.
- The endpoint is the scene's `gripper_pinch` site (the physical gripper TCP),
  not the wrist flange.
- Joint positions come only from finite rows whose `event_type` is
  `dispatch`, using `measured_q`; these are the actual RTDE executions rather
  than policy targets.
- Positions are expressed in the real UR5e `base_link` convention, in metres.
  This requires the already-verified transformation from the menagerie `base`
  body, including its 180-degree Z-axis frame difference.
- No new Python dependency is introduced.  The existing `mujoco` and `numpy`
  packages perform FK; the Python standard library writes SVG and JSON.
- Output is explicit through `--output PATH`; no file is written to the run
  directory.  This supports inspecting packages on an intentionally read-only
  data disk.

## Data flow

```
control.npz
  └─ valid dispatch measured_q[*, 6], monotonic_ns
       └─ MuJoCo FK at gripper_pinch
            └─ TCP xyz in base_link metres
                 ├─ tcp_trajectory.svg
                 ├─ joint_tracking.svg
                 └─ summary.json
```

The script loads the same `scene_ur5e_gripper.xml` and applies the same AG95
and D435i mount functions as the autonomy runner.  For each retained joint
row, it calls `mujoco.mj_kinematics`, obtains `gripper_pinch` in world
coordinates, and converts it with
`(base_rot @ Rz(pi)).T @ (tcp_world - base_pos)`.  The `Rz(pi)` term is
required: the menagerie `base` body is the URDF `base` frame, while RTDE uses
`base_link`, whose X/Y axes differ by 180 degrees.  The gripper-pinch
position includes the physical TCP offset.

## Command-line interface

```
python -m smolvla_edge_deploy.edge.analyze_runtime_package \
  --run /media/kaly-guo/gello_data/smolvla_diagnostics/run_<time_ns> \
  --output /tmp/run_<time_ns>_analysis
```

- `--run` is required and must be a directory containing `control.npz`.
- `--output` is required, its parent must be writable, and the output path
  itself must not already exist.
- Success prints the output directory and summary file path.
- Missing files, malformed arrays, no finite `dispatch`/`measured_q` rows,
  unavailable scene resources, and non-writable output paths fail before any
  output is published, with an actionable `ValueError` or `RuntimeError`.

## Reports

### `tcp_trajectory.svg`

A single static SVG with four panels:

1. XY projection of actual TCP path.
2. XZ projection.
3. YZ projection.
4. X, Y, and Z position against elapsed seconds.

Each projection marks the first and last sample and uses equal units on its
two axes, so apparent loops are not distorted by plotting scale.  The time
plot makes periodic back-and-forth motion visible even when its spatial path
overlaps itself.

### `joint_tracking.svg`

Six time-series panels, one per UR5e joint.  Each overlays the finite dispatch
samples for:

- `raw_action[:, :6]` — policy target after chunk blending, before safety
  filtering;
- `filtered_joint_target` — target sent through the safety path; and
- `measured_q` — actual RTDE joint position.

The legend explicitly names these sources so a reversal can be localized to
the policy, filter output, or plant response.

### `summary.json`

The machine-readable report includes: retained sample count, duration, TCP
start/end positions, path length, per-axis min/max ranges, maximum and 95th
percentile consecutive TCP displacement, maximum and 95th percentile TCP
speed, plus mean/95th/max absolute filtered-target-to-measured joint error.
Values remain numeric SI units (metres, metres per second, radians).

## Error handling and publication

All source data is validated before graphics are written.  Artifacts are
written into a temporary sibling directory and atomically renamed to
`--output` only after the SVGs and summary succeed, so a failed analysis never
looks like a completed report.  An existing `--output` is always rejected.

## Testing

Unit tests will create a temporary minimal runtime package with finite
dispatch rows and a non-dispatch hold row.  They will assert that:

- only dispatch `measured_q` rows contribute to the reconstructed TCP series;
- a known static joint sequence produces finite TCP coordinates in metres;
- required SVG and JSON outputs are published only on valid input;
- malformed/no-valid-sample packages fail without publishing an output
  directory; and
- the summary records the expected sample count and non-negative path metrics.

Tests use the real MuJoCo scene and FK implementation, not mocked geometry.
