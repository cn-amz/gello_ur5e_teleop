# Dual-Camera Calibration Design

## Goal

Provide a reproducible, two-stage calibration workflow for the UR5e dual-camera
setup.  During GELLO teleoperation, an operator explicitly records stable
calibration samples.  A separate offline command estimates camera intrinsics,
distortion, and robot-camera extrinsics using the Park and Horaud hand-eye
methods.

## Physical Setup

- Calibration target: planar checkerboard with **12 by 9 inner corners** and
  **10 mm** square length (`0.010 m`).  The board's 150 mm physical outer
  dimension is informational; OpenCV geometry uses the inner-corner count and
  square length.
- `eye-in-hand`: use the wrist-mounted Intel RealSense D435i.  Keep the board
  rigidly fixed in the workspace.  The desired result is `tcp_T_d435i`.
- `eye-to-hand`: use the fixed external UVC camera.  Rigidly mount the board
  to the robot TCP.  The desired result is `base_T_external_camera`.

The board orientation, TCP, and camera must remain rigid for every sample in a
session.  A session may contain only one mode and one selected camera.

## Architecture

### Capture command

Add `calibration/capture_calibration.py`, launched as a GELLO teleoperation
session with one explicit compatible pair:

```bash
python calibration/capture_calibration.py --mode eye-in-hand --camera d435i
python calibration/capture_calibration.py --mode eye-to-hand --camera external
```

It reuses the established real-teleop path and starts only the selected camera.
Robot movement remains exclusively the existing GELLO teleoperation path; the
calibration sampler itself only reads RTDE state and must not alter the
motion-control thread.

`S` writes one sample only when all 12 x 9 corners are detected, the image is
sharp enough, and measured robot velocity is below the stationary threshold.
`Q` completes the session safely.  `SPACE` is not claimed by calibration so it
remains available for the existing viewer engagement control.

The capture command owns the sampling UI and writes data, but does not estimate
intrinsics or extrinsics.

### Offline solve command

Add `calibration/solve_calibration.py`:

```bash
python calibration/solve_calibration.py path/to/calibration_session
```

It validates the session manifest and samples, runs OpenCV chessboard
calibration for the selected camera, re-estimates each board pose with the
fitted intrinsics, and calculates external transforms independently with
`cv2.CALIB_HAND_EYE_PARK` and `cv2.CALIB_HAND_EYE_HORAUD`.

The solver is pure offline computation: it cannot open cameras or connect to
the robot.  A saved session can therefore be solved again with a future OpenCV
version without recollecting hardware data.

## Data Format

Each capture creates a user-selected session directory:

```text
session/
  session.json
  images/000000.png
  samples/000000.json
  images/000001.png
  samples/000001.json
```

`session.json` stores format version, start/end timestamps, selected mode and
camera, image dimensions, checkerboard inner-corner dimensions `[12, 9]`,
square length metres `0.010`, camera device metadata, and sample count.

Each `samples/NNNNNN.json` stores the image-relative path, capture timestamp,
the UR5e measured `q_rad` (six values), measured `tcp_pose` as RTDE
`[x,y,z,rx,ry,rz]`, optional joint velocity, image size, and detected image
corners.  The PNG is finalized before its JSON is atomically replaced; the JSON
file is therefore the completion record.  The solver only accepts samples with
both a valid JSON completion record and its referenced image.

## Geometry and Outputs

All transforms use the unambiguous `parent_T_child` notation.  RTDE TCP poses
are converted to `base_T_tcp` with Rodrigues rotation-vector semantics.

For eye-in-hand, each observed pose is `d435i_T_board`; OpenCV hand-eye uses
the recorded `base_T_tcp` and returns `tcp_T_d435i` directly.

For eye-to-hand, each observed pose is `external_T_board`; the board moves
rigidly with TCP.  The solver reparameterizes the motion equation rather than
using the eye-in-hand result as if the external camera moved:

```text
external_T_board(i) = inverse(base_T_external) * base_T_tcp(i) * tcp_T_board
```

For each method it first estimates the constant `tcp_T_board` from relative
motions, then calculates one `base_T_external` candidate per sample and
averages it on SE(3).  The per-sample residuals verify the fixed-camera model.

The output `calibration_result.json` contains:

- Fitted `camera_matrix`, `distortion`, image size, RMS reprojection error,
  and per-image reprojection errors.
- For both `park` and `horaud`, the requested external transform
  (`tcp_T_d435i` or `base_T_external_camera`), its 4x4 matrix and its
  inverse.
- Sample count, input session metadata, rotation/translation diversity,
  method-to-method translation and rotation differences, and fixed-transform
  residuals.

No default method is silently chosen.  Consumers must explicitly select Park
or Horaud from the output.

## Quality Gates and Failure Behavior

- Reject incompatible mode/camera selections.
- Reject a save request with missing corners, blur below the documented
  threshold, or moving robot.
- Require at least 15 valid samples and at least 20 degrees of TCP rotational
  span before external calibration.
- Reject sample/image/metadata inconsistency, mixed image dimensions, invalid
  joint/TCP shape, and unreadable images before solving.
- Preserve failed detections only as console feedback; they are not samples.
- Report insufficient diversity and high Park-vs-Horaud disagreement as clear
  actionable errors rather than emitting a deceptively valid transform.

## Testing

Unit tests run without cameras, RTDE, or a robot.  They cover checkerboard
object-point construction, RTDE pose conversion, sample/manifest validation,
mode-camera compatibility, homogeneous-transform algebra, synthetic
eye-in-hand recovery, synthetic eye-to-hand recovery, result serialization,
and quality gate failures.  Hardware capture is documented as a manual
acceptance procedure.

## Non-goals

- This work does not perform ordinary stereo calibration: one camera moves
  with the robot and their relative pose is not constant.
- It does not continuously record every teleoperation frame or attempt
  automatic pose selection.
- It does not issue motion commands, alter real-robot safety limits, or change
  the existing dual-camera data-recording format.
