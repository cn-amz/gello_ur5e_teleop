# Dual-Camera Calibration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an operator-triggered GELLO calibration capture workflow and an offline checkerboard solver for D435i eye-in-hand and external-camera eye-to-hand calibration, including intrinsic, distortion, Park, and Horaud results.

**Architecture:** Keep all calibration geometry and the on-disk schema in a pure `calibration/common.py` module. `capture_calibration.py` attaches a selected camera and read-only feedback sampler to the existing `GelloTeleop` loop, while `solve_calibration.py` reads only completed sessions and performs all calibration offline. The external-camera solver uses the moving-board equation to recover the fixed base-to-camera transform; it never treats the fixed camera as eye-in-hand.

**Tech Stack:** Python 3, NumPy, OpenCV chessboard calibration and `calibrateHandEye`, existing `pyrealsense2`, UVC/OpenCV capture, UR RTDE wrapper, and plain Python assertion test scripts.

## Global Constraints

- Checkerboard geometry is exactly 12 by 9 inner corners with a `0.010` metre square length; the 150 mm outer board size is not an OpenCV calibration input.
- `eye-in-hand` accepts only `d435i` and outputs `tcp_T_d435i`; `eye-to-hand` accepts only `external` and outputs `base_T_external_camera`.
- Capture moves the arm only through the existing GELLO teleoperation path; calibration code must not send robot or gripper commands.
- A completed sample consists of one finalized PNG and one atomically published JSON record with measured six-axis joint positions and TCP pose.
- The solver is offline only: it must not open cameras, import RTDE, or connect to a robot.
- External calibration requires at least 15 valid samples and 20 degrees of TCP rotational span; it must report instead of silently accepting poor data.
- Output must contain intrinsics, distortion, image size, reprojection metrics, Park and Horaud transforms, inverse transforms, residuals, and method disagreement.

---

## File Structure

- Create `calibration/common.py`: checkerboard constants, transforms, schema validation, quality metrics, JSON/PNG session persistence, and SE(3) aggregation.
- Create `calibration/capture_calibration.py`: CLI argument validation, selected-camera startup, latest-frame cache, stable-sample save request handling, and real-teleop orchestration.
- Create `calibration/solve_calibration.py`: session loading, intrinsic calibration, per-frame PnP, eye-in-hand and eye-to-hand Park/Horaud solvers, result writing.
- Create `calibration/test_common.py`: no-hardware contract tests for geometry, transforms, mode compatibility, and session persistence.
- Create `calibration/test_solve_calibration.py`: no-hardware synthetic recovery and solver quality-gate tests.
- Create `calibration/test_capture_calibration.py`: no-hardware latest-frame, stationary, blur, and save-request behavior tests.
- Modify `teleop/gello_teleop.py`: expose an optional, non-blocking auxiliary key/tick hook so `S` can trigger capture without duplicating or changing the motion loop.
- Modify `calibration/README.md`: replace Charuco/stereo wording and document physical setup, commands, output, and acceptance checks.

### Task 1: Calibration primitives and session schema

**Files:**
- Create: `calibration/common.py`
- Create: `calibration/test_common.py`

**Interfaces:**
- Produces `CHECKERBOARD_INNER_CORNERS = (12, 9)`, `SQUARE_LENGTH_M = 0.010`, `validate_mode_camera(mode, camera)`, `object_points()`, `rtde_pose_to_transform(pose)`, `invert_transform(T)`, `transform_distance(T_a, T_b)`, `rotation_span_deg(transforms)`, and `CalibrationSessionWriter`.
- Consumed by `capture_calibration.py` and `solve_calibration.py`; functions accept/return `numpy.ndarray` transforms with shape `(4, 4)` and JSON-compatible dictionaries.

- [ ] **Step 1: Write the failing no-hardware contract test**

```python
from calibration.common import (CHECKERBOARD_INNER_CORNERS, SQUARE_LENGTH_M,
    object_points, validate_mode_camera, rtde_pose_to_transform, invert_transform)

assert CHECKERBOARD_INNER_CORNERS == (12, 9)
assert SQUARE_LENGTH_M == 0.010
assert object_points().shape == (108, 3)
assert validate_mode_camera("eye-in-hand", "d435i") is None
try:
    validate_mode_camera("eye-in-hand", "external")
    raise AssertionError("incompatible camera was accepted")
except ValueError:
    pass
T = rtde_pose_to_transform([1, 2, 3, 0, 0, 0])
assert (T[:3, 3] == [1, 2, 3]).all()
assert (T @ invert_transform(T)).round(12).tolist() == __import__("numpy").eye(4).tolist()
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `python calibration/test_common.py`

Expected: `ModuleNotFoundError: No module named 'calibration.common'`.

- [ ] **Step 3: Implement the minimal primitives**

```python
CHECKERBOARD_INNER_CORNERS = (12, 9)
SQUARE_LENGTH_M = 0.010

def object_points():
    columns, rows = CHECKERBOARD_INNER_CORNERS
    grid = np.zeros((columns * rows, 3), np.float32)
    grid[:, :2] = np.mgrid[0:columns, 0:rows].T.reshape(-1, 2)
    grid[:, :2] *= SQUARE_LENGTH_M
    return grid

def validate_mode_camera(mode, camera):
    if {"eye-in-hand": "d435i", "eye-to-hand": "external"}.get(mode) != camera:
        raise ValueError(f"{mode} requires its compatible camera")
```

Implement Rodrigues pose conversion, rigid inverse, quaternion/rotation-matrix averaging helper, transformation angular/translation distance, diversity report, strict shape checks, and `CalibrationSessionWriter.create(...)` / `.write_sample(...)`. The writer must publish `samples/NNNNNN.json` with `Path.replace()` only after `images/NNNNNN.png` has been finalized.

- [ ] **Step 4: Run the test to verify it passes**

Run: `python calibration/test_common.py`

Expected: `PASS calibration common contracts`.

- [ ] **Step 5: Add writer completion and malformed-input cases**

```python
writer = CalibrationSessionWriter.create(root, mode="eye-in-hand", camera="d435i")
writer.write_sample(np.zeros((12, 12, 3), np.uint8), sample_payload)
assert (root / "images/000000.png").exists()
assert json.loads((root / "samples/000000.json").read_text())["q_rad"] == [0.0] * 6
```

Add cases that reject non-6D `q_rad`, non-6D `tcp_pose`, missing image, mixed image sizes, and transform matrices not shaped `(4,4)`.

- [ ] **Step 6: Run all Task 1 tests and commit**

Run: `python calibration/test_common.py`

Expected: all common-schema assertions pass.

```bash
git add calibration/common.py calibration/test_common.py
git commit -m "feat: add calibration session primitives"
```

### Task 2: Offline checkerboard intrinsic calibration and validation

**Files:**
- Modify: `calibration/common.py`
- Create: `calibration/solve_calibration.py`
- Modify: `calibration/test_solve_calibration.py`

**Interfaces:**
- Consumes `CalibrationSessionWriter` session layout and `object_points()`.
- Produces `load_completed_session(path) -> (manifest, samples)`, `fit_intrinsics(samples) -> (camera_matrix, distortion, rms, per_image_error)`, and `estimate_board_poses(samples, camera_matrix, distortion) -> list[np.ndarray]` where each pose is `camera_T_board`.

- [ ] **Step 1: Write the failing synthetic-intrinsics test**

```python
from calibration.solve_calibration import fit_intrinsics

K = np.array([[600., 0., 320.], [0., 610., 240.], [0., 0., 1.]])
dist = np.zeros(5)
samples = synthetic_checkerboard_samples(K, dist, image_size=(640, 480), count=16)
fitted_K, fitted_dist, rms, errors = fit_intrinsics(samples)
assert rms < 1e-4
assert np.max(np.abs(fitted_K - K)) < 1e-2
assert len(errors) == 16
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `python calibration/test_solve_calibration.py`

Expected: `ImportError` for `fit_intrinsics`.

- [ ] **Step 3: Implement session loading and intrinsic fit**

```python
def fit_intrinsics(samples):
    obj = [object_points() for _ in samples]
    img = [np.asarray(s["corners"], np.float32).reshape(-1, 1, 2) for s in samples]
    size = tuple(samples[0]["image_size"])
    rms, K, distortion, rvecs, tvecs = cv2.calibrateCamera(obj, img, size, None, None)
    return K, distortion.reshape(-1), float(rms), reprojection_errors(obj, img, rvecs, tvecs, K, distortion)
```

`load_completed_session` must reject a missing completion JSON, a referenced absent/unreadable PNG, board metadata differing from `(12,9,0.010)`, empty sessions, and image dimensions that differ from the manifest. `estimate_board_poses` uses `cv2.solvePnP` and returns a 4x4 `camera_T_board` for every accepted sample.

- [ ] **Step 4: Run the test to verify it passes**

Run: `python calibration/test_solve_calibration.py`

Expected: `PASS intrinsic calibration on synthetic projections`.

- [ ] **Step 5: Add offline-only rejection test**

```python
assert "rtde" not in inspect.getsource(solve_calibration).lower()
with raises(ValueError, match="image dimensions"):
    load_completed_session(mixed_size_session)
```

Use a local `raises` context manager or explicit `try/except`; the test must verify malformed sessions fail before OpenCV calibration.

- [ ] **Step 6: Run Task 2 tests and commit**

Run: `python calibration/test_solve_calibration.py`

Expected: intrinsic and input-validation assertions pass.

```bash
git add calibration/common.py calibration/solve_calibration.py calibration/test_solve_calibration.py
git commit -m "feat: calibrate checkerboard intrinsics offline"
```

### Task 3: Park and Horaud extrinsic solvers

**Files:**
- Modify: `calibration/solve_calibration.py`
- Modify: `calibration/test_solve_calibration.py`

**Interfaces:**
- Consumes `base_T_tcp: list[np.ndarray]` and `camera_T_board: list[np.ndarray]` from Task 2.
- Produces `solve_eye_in_hand(base_T_tcp, d435i_T_board) -> dict[str, np.ndarray]` and `solve_eye_to_hand(base_T_tcp, external_T_board) -> dict[str, EyeToHandResult]`; each dictionary has exactly `park` and `horaud` keys.
- `EyeToHandResult` contains `base_T_camera`, `tcp_T_board`, and per-sample fixed-camera residuals.

- [ ] **Step 1: Write failing synthetic eye-in-hand recovery tests**

```python
truth_tcp_T_camera = random_transform(seed=4)
base_T_tcp = diverse_transforms(count=20, seed=5)
camera_T_board = [invert_transform(truth_tcp_T_camera) @ invert_transform(tcp)
                  @ base_T_board for tcp in base_T_tcp]
for result in solve_eye_in_hand(base_T_tcp, camera_T_board).values():
    translation, degrees = transform_distance(result, truth_tcp_T_camera)
    assert translation < 1e-6 and degrees < 1e-5
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `python calibration/test_solve_calibration.py`

Expected: `ImportError` for `solve_eye_in_hand`.

- [ ] **Step 3: Implement eye-in-hand Park and Horaud calls**

```python
METHODS = {"park": cv2.CALIB_HAND_EYE_PARK, "horaud": cv2.CALIB_HAND_EYE_HORAUD}

def solve_eye_in_hand(base_T_tcp, camera_T_board):
    return {name: handeye(base_T_tcp, camera_T_board, method)
            for name, method in METHODS.items()}
```

`handeye` passes the rotations/translations of `base_T_tcp` and
`camera_T_board` to `cv2.calibrateHandEye`, then builds a homogeneous
`tcp_T_camera`. Reject fewer than 15 inputs or less than 20 degrees of TCP
rotational span before calling OpenCV.

- [ ] **Step 4: Add failing synthetic eye-to-hand recovery test**

```python
truth_base_T_camera = random_transform(seed=8)
truth_tcp_T_board = random_transform(seed=9)
base_T_tcp = diverse_transforms(count=20, seed=10)
external_T_board = [invert_transform(truth_base_T_camera) @ tcp @ truth_tcp_T_board
                    for tcp in base_T_tcp]
for result in solve_eye_to_hand(base_T_tcp, external_T_board).values():
    translation, degrees = transform_distance(result.base_T_camera, truth_base_T_camera)
    assert translation < 1e-6 and degrees < 1e-5
```

- [ ] **Step 5: Run the new test to verify it fails**

Run: `python calibration/test_solve_calibration.py`

Expected: `ImportError` for `solve_eye_to_hand`.

- [ ] **Step 6: Implement moving-board eye-to-hand recovery**

For each method, construct relative pairs from
`external_T_board(i) = inverse(base_T_external) * base_T_tcp(i) * tcp_T_board`.
Solve the AX=XB equation for `tcp_T_board` with the method-specific OpenCV
hand-eye routine using the convention validated by the synthetic test. Then
form every fixed-camera candidate:

```python
base_T_external_i = base_T_tcp_i @ tcp_T_board @ invert_transform(external_T_board_i)
```

Average candidate rotation matrices by SVD projection and translations by
arithmetic mean. Store each candidate's distance from the aggregate in
`EyeToHandResult.residuals`. Do not reuse an eye-in-hand result as
`base_T_external`.

- [ ] **Step 7: Run the solver test suite to verify it passes**

Run: `python calibration/test_solve_calibration.py`

Expected: both methods recover exact synthetic eye-in-hand and eye-to-hand
transforms, and insufficient-sample/diversity cases raise `ValueError`.

- [ ] **Step 8: Serialize complete results and commit**

Add `write_result(path, ...)` and tests requiring `calibration_result.json` to
contain `camera_matrix`, `distortion`, `rms_reprojection_error`, `park`,
`horaud`, forward/inverse matrices, method disagreement, diversity, and
residuals.

```bash
git add calibration/solve_calibration.py calibration/test_solve_calibration.py
git commit -m "feat: solve Park and Horaud camera extrinsics"
```

### Task 4: Non-blocking calibration capture core

**Files:**
- Create: `calibration/capture_calibration.py`
- Create: `calibration/test_capture_calibration.py`

**Interfaces:**
- Consumes `CalibrationSessionWriter`, selected camera streams, and a hardware-state snapshot shaped as `{"q_rad", "qd_rad_s", "tcp_pose", "host_timestamp_ns"}`.
- Produces `LatestFrameCache`, `CalibrationCapture`, `detect_checkerboard(rgb)`, `blur_score(rgb)`, and `CalibrationCapture.request_save()` / `.consume_save_request(state)`.

- [ ] **Step 1: Write failing capture-quality tests**

```python
capture = CalibrationCapture(writer, min_sharpness=20.0, max_joint_speed=0.02)
capture.update_frame({"rgb": sharp_board_rgb, "host_timestamp_ns": 100})
capture.request_save()
assert capture.consume_save_request(stationary_state) == "saved"
capture.update_frame({"rgb": blurred_board_rgb, "host_timestamp_ns": 101})
capture.request_save()
assert capture.consume_save_request(stationary_state) == "rejected: blurry"
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `python calibration/test_capture_calibration.py`

Expected: `ImportError` for `CalibrationCapture`.

- [ ] **Step 3: Implement cache, detection, and quality gates**

```python
def detect_checkerboard(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    ok, corners = cv2.findChessboardCornersSB(gray, CHECKERBOARD_INNER_CORNERS)
    return None if not ok else corners.reshape(-1, 2)

def blur_score(rgb):
    return float(cv2.Laplacian(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var())
```

`LatestFrameCache.update(frame)` copies only the newest RGB and timestamp
under a lock. `request_save()` sets an event and returns immediately from the
viewer callback. `consume_save_request(state)` runs outside the key callback,
requires a fresh frame, all 108 corners, blur score at least the configured
threshold, finite 6D state, and `max(abs(qd_rad_s)) <= max_joint_speed`; it
then writes the image and completion JSON through Task 1's writer.

- [ ] **Step 4: Run the test to verify it passes**

Run: `python calibration/test_capture_calibration.py`

Expected: valid sharp/stationary input saves exactly one sample; blurry,
moving, missing-corner, and stale-state input each produce the documented
rejection string and no completion JSON.

- [ ] **Step 5: Add camera startup factory tests**

```python
stream = start_selected_camera("d435i", cache.update)
assert stream.__class__.__name__ == "D435iStream"
```

Inject stream constructors in the test. The implementation must import
`pyrealsense2` only through `D435iStream.start()` and must not instantiate
`ExternalCameraStream` for D435i mode (or vice versa).

- [ ] **Step 6: Run Task 4 tests and commit**

Run: `python calibration/test_capture_calibration.py`

Expected: all capture behavior tests pass without a robot or camera.

```bash
git add calibration/capture_calibration.py calibration/test_capture_calibration.py
git commit -m "feat: add checkerboard calibration capture core"
```

### Task 5: Attach calibration capture to the existing GELLO teleop loop

**Files:**
- Modify: `teleop/gello_teleop.py`
- Modify: `calibration/capture_calibration.py`
- Modify: `calibration/test_capture_calibration.py`

**Interfaces:**
- `GelloTeleop.run(auxiliary_key_handler=None, auxiliary_tick_handler=None)` receives callbacks as `keycode: int` and `state: dict`.
- The tick state contains `phase`, `gello_angles`, `requested_q`, `gripper_ctrl`, and `engaged`; the calibration handler fetches only the latest snapshot from `HardwareStateSampler`.
- `capture_calibration.main()` creates `GelloTeleop(target="mirror")`, starts exactly one selected stream plus `HardwareStateSampler`, and maps `S` to `CalibrationCapture.request_save`.

- [ ] **Step 1: Write a failing hook-preservation test**

```python
seen = []
teleop = minimal_teleop_fixture()
teleop.run(auxiliary_key_handler=lambda key: seen.append(key))
trigger_viewer_key(83)  # S
assert seen == [83]
assert existing_space_engagement_flag_is_true()
```

Use the same lightweight module stubs as `teleop/real/test_engagement.py`; do
not import hardware SDKs in this test.

- [ ] **Step 2: Run the test to verify it fails**

Run: `python calibration/test_capture_calibration.py`

Expected: `TypeError` because `GelloTeleop.run` does not yet accept the hooks.

- [ ] **Step 3: Add optional hooks without changing existing behavior**

```python
def run(self, auxiliary_key_handler=None, auxiliary_tick_handler=None):
    ...
    def key_callback(keycode):
        if keycode in known_keys:
            ...
        elif auxiliary_key_handler is not None:
            auxiliary_key_handler(keycode)
```

At the end of each `_loop` iteration call `auxiliary_tick_handler` with a new
plain dictionary only when provided. Exceptions from either auxiliary callback
must be printed and disable that callback for the remainder of the session;
they must not stop the safety loop. Preserve `SPACE`, `ESC/X`, `G`, and `C`
semantics exactly.

- [ ] **Step 4: Run regression and hook tests**

Run: `python teleop/real/test_sim_regression.py && python teleop/real/test_engagement.py && python calibration/test_capture_calibration.py`

Expected: existing teleop behavior passes unchanged and the calibration `S`
hook is observed once.

- [ ] **Step 5: Implement capture CLI orchestration**

```python
parser.add_argument("--mode", choices=("eye-in-hand", "eye-to-hand"), required=True)
parser.add_argument("--camera", choices=("d435i", "external"), required=True)
parser.add_argument("--output", type=Path, required=True)
```

Validate the pair before connecting anything. Connect the existing backend and
GELLO in the same safe order as `teleop.gello_teleop.main`; start only the
selected stream and `HardwareStateSampler`; create `CalibrationSessionWriter`;
pass the `S` handler and a tick handler that calls
`capture.consume_save_request(state_sampler.snapshot()[0])`; always stop the
stream/sampler and finalize `session.json` in `finally`.

- [ ] **Step 6: Add CLI validation test and run all Task 5 checks**

```python
assert parse_args(["--mode", "eye-in-hand", "--camera", "external", "--output", "x"]).camera == "external"
assert main([...]) == 2  # incompatible pair, before GelloTeleop construction
```

Run: `python calibration/test_capture_calibration.py && python teleop/real/test_backends.py && python teleop/real/test_sim_regression.py`

Expected: all no-hardware calibration and teleop regressions pass.

- [ ] **Step 7: Commit Task 5**

```bash
git add teleop/gello_teleop.py calibration/capture_calibration.py calibration/test_capture_calibration.py
git commit -m "feat: capture calibration samples during GELLO teleop"
```

### Task 6: Documentation, end-to-end offline verification, and acceptance procedure

**Files:**
- Modify: `calibration/README.md`
- Modify: `calibration/test_solve_calibration.py`
- Modify: `docs/QUICKSTART_REAL_DATA_COLLECTION.md`

**Interfaces:**
- Documents the final `capture_calibration.py` and `solve_calibration.py` command lines and the `calibration_result.json` format produced by Tasks 2–5.

- [ ] **Step 1: Write a failing end-to-end offline session test**

```python
make_synthetic_completed_session(root, mode="eye-to-hand", count=20)
assert solve_main([str(root)]) == 0
result = json.loads((root / "calibration_result.json").read_text())
assert set(result["methods"]) == {"park", "horaud"}
assert result["result_transform"] == "base_T_external_camera"
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `python calibration/test_solve_calibration.py`

Expected: failure because the CLI result schema is incomplete or absent.

- [ ] **Step 3: Implement CLI output and user documentation**

`solve_calibration.py` must parse one session directory and optional output
path, write `calibration_result.json` by default, print the two method
transforms with mm/degree disagreement, and return nonzero for a quality-gate
failure. Replace Charuco references in `calibration/README.md` with the exact
two physical setups, `S`/`Q` controls, at-least-15 pose collection advice,
and commands:

```bash
python calibration/capture_calibration.py --mode eye-in-hand --camera d435i --output calibration/wrist_20260728
python calibration/solve_calibration.py calibration/wrist_20260728
python calibration/capture_calibration.py --mode eye-to-hand --camera external --output calibration/external_20260728
python calibration/solve_calibration.py calibration/external_20260728
```

Document that 150 mm is outer-board information, not the value passed to the
solver. Add a concise link from the real-data quickstart to this README.

- [ ] **Step 4: Run end-to-end offline tests to verify they pass**

Run: `python calibration/test_common.py && python calibration/test_capture_calibration.py && python calibration/test_solve_calibration.py`

Expected: all no-hardware test scripts print their PASS lines and exit zero.

- [ ] **Step 5: Run existing regression checks**

Run: `python data_collection/test_recorder.py && python teleop/real/test_backends.py && python teleop/real/test_engagement.py && python teleop/real/test_sim_regression.py`

Expected: existing recorder and teleop regression scripts pass unchanged.

- [ ] **Step 6: Perform documented hardware acceptance, then commit**

With the robot in its established safe real-teleop configuration, collect 15+
wide-rotation D435i samples with a fixed board, run the solver, then collect
15+ wide-rotation external-camera samples with the board fixed to TCP and run
the solver. Check that no capture operation commands motion, every sample has
PNG plus JSON, and both result files contain Park/Horaud results with sensible
residuals.

```bash
git add calibration/README.md docs/QUICKSTART_REAL_DATA_COLLECTION.md calibration/test_solve_calibration.py calibration/solve_calibration.py
git commit -m "docs: document dual-camera calibration workflow"
```

## Plan Self-Review

- Spec coverage: Tasks 1–2 implement the 12×9/10 mm schema plus intrinsics and distortion; Task 3 implements Park/Horaud transforms for both physical setups; Tasks 4–5 implement selected-camera, GELLO-triggered image/joint/TCP capture; Task 6 implements results, documentation, offline verification, and hardware acceptance.
- Placeholder scan: no unresolved requirement, generic error-handling instruction, or deferred implementation item remains; every task names files, public interfaces, a failing test, a verification command, and a commit.
- Type consistency: samples use `q_rad`, `qd_rad_s`, `tcp_pose`, `image_size`, and `corners` in every task; transforms use `parent_T_child` `(4,4)` matrices; the solver methods use only `park` and `horaud` throughout.
