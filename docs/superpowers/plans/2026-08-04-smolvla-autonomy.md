# SmolVLA Autonomous Execution Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a fail-closed fixed-task SmolVLA runner that uses the RTX 4060 to convert paired real-camera observations into 50 Hz, safety-filtered UR5e joint commands, with dry run as the default.

**Architecture:** A spawned CUDA inference child owns ONNX Runtime and publishes only the newest 50-step joint-action chunk through a capacity-one result mailbox. The parent exclusively owns camera capture, RTDE, the existing `RealBackend`, and the 50 Hz scheduler; it compensates for inference latency before consuming a chunk and routes every candidate through `RealBackend.step()`. Sensor capture, inference, audit writing, and hardware dispatch have focused modules and no shared RTDE objects.

**Tech Stack:** Python 3.12, NumPy, `onnxruntime-gpu==1.28.0`, CUDA 13, cuDNN 9, `multiprocessing` with `spawn`, existing `pyrealsense2`, OpenCV, MuJoCo, `ur_rtde`, and DH AG-100 driver.

## Global Constraints

- The sole real-hardware environment is Conda `smolvla_ur5e`.
- `cam1` is wrist D435i RGB and `cam2` is external RGB; pass both as RGB `640x480` arrays.
- Model output is `[50, 7]`: six joint targets in radians plus gripper closedness; do not use IK.
- The control period is `teleop.real.config.CONTROL_DT` (`0.020 s`), and every hardware joint target passes through `RealBackend.step()` / `SafetyFilter`.
- The control process is the only RTDE and DH-gripper owner. No policy module may call `servoJ` directly.
- Dry run is the default, creates no RTDE control interface, and forces `use_gripper=False`.
- Physical motion requires `--execute`; every armed exit reaches `backend.disengage()`.
- Stop on camera age over `100 ms`, camera skew over `50 ms`, inference latency over `300 ms`, invalid/stale chunk, backend rejection, operator exit, or `60 s` timeout.
- RTX 4060 startup requires selected `CUDAExecutionProvider`; CPU fallback is failure. Saved reference error remains at or below `0.02`.
- Preserve GELLO mapping, `UR5E_HOME`, `SafetyFilter` semantics, and legacy teleop behaviour.

---

## File Structure

| File | Responsibility |
|---|---|
| `smolvla_edge_deploy/__init__.py`, `smolvla_edge_deploy/edge/__init__.py` | Package markers for the public module command. |
| `smolvla_edge_deploy/edge/environment.py` | Derive process-local CUDA/cuDNN dynamic-library paths. |
| `smolvla_edge_deploy/edge/runtime.py` | Existing ONNX runtime; add selected-provider assertion. |
| `smolvla_edge_deploy/edge/autonomy_types.py` | Frozen camera, observation, request, and result dataclasses. |
| `smolvla_edge_deploy/edge/latest.py` | Locked latest-frame pair cache and freshness checks. |
| `smolvla_edge_deploy/edge/scheduler.py` | Pure latency-compensated chunk selection and 50 Hz consumption. |
| `smolvla_edge_deploy/edge/inference_worker.py` | Spawned CUDA worker and capacity-one mailbox lifecycle. |
| `smolvla_edge_deploy/edge/audit.py` | Bounded asynchronous JSONL audit writer. |
| `teleop/real/fk.py` | Shared MuJoCo TCP-height checker. |
| `smolvla_edge_deploy/edge/controller.py` | Parent lifecycle, camera callbacks, safety dispatch, and shutdown. |
| `smolvla_edge_deploy/edge/autonomy.py` | CLI parsing and dependency construction. |
| `smolvla_edge_deploy/edge/test_*.py`, `teleop/real/test_fk.py` | Hardware-free component and regression tests. |
| `docs/OPERATION.md` | Exact dry-run and execute operating procedure. |

## Task 1: Package the deployment bundle and make CUDA startup fail closed

**Files:**
- Create: `smolvla_edge_deploy/__init__.py`
- Create: `smolvla_edge_deploy/edge/__init__.py`
- Create: `smolvla_edge_deploy/edge/environment.py`
- Create: `smolvla_edge_deploy/edge/test_environment.py`
- Modify: `smolvla_edge_deploy/edge/runtime.py:35-106`

**Interfaces:**
- Produces `cuda_library_dirs(conda_prefix: Path, python_version: tuple[int, int]) -> tuple[Path, Path]`.
- Produces `cuda_child_environment(base: Mapping[str, str], conda_prefix: Path | None = None) -> dict[str, str]`.
- Produces `SmolVLARuntime.require_provider(provider_name: str) -> None`.

- [ ] **Step 1: Write failing environment tests**

```python
def test_cuda_library_dirs_use_conda_site_packages():
    root = Path("/opt/conda/envs/smolvla")
    cublas, cudnn = cuda_library_dirs(root, (3, 12))
    assert cublas == root / "lib/python3.12/site-packages/nvidia/cu13/lib"
    assert cudnn == root / "lib/python3.12/site-packages/nvidia/cudnn/lib"

def test_child_environment_prepends_without_mutating_parent():
    base = {"LD_LIBRARY_PATH": "/existing", "KEEP": "yes"}
    result = cuda_child_environment(base, Path("/opt/conda/envs/smolvla"))
    assert result["KEEP"] == "yes"
    assert result["LD_LIBRARY_PATH"].endswith(":/existing")
    assert base["LD_LIBRARY_PATH"] == "/existing"
```

- [ ] **Step 2: Verify failing test**

Run: `python smolvla_edge_deploy/edge/test_environment.py`

Expected: import failure because `environment.py` is absent.

- [ ] **Step 3: Implement package markers, environment helper, and provider assertion**

```python
def cuda_child_environment(base, conda_prefix=None):
    prefix = Path(conda_prefix or os.environ["CONDA_PREFIX"])
    cublas, cudnn = cuda_library_dirs(prefix, sys.version_info[:2])
    result = dict(base)
    inherited = result.get("LD_LIBRARY_PATH", "")
    result["LD_LIBRARY_PATH"] = ":".join(
        [str(cublas), str(cudnn), *([inherited] if inherited else [])]
    )
    return result

def require_provider(self, provider_name):
    actual = self.sess_g1.get_providers()
    if provider_name not in actual:
        raise RuntimeError(f"required provider {provider_name} was not selected; got {actual}")
```

Add empty package marker files. The environment helper never mutates `os.environ` and the assertion checks selected providers after session creation.

- [ ] **Step 4: Run focused checks**

Run: `python smolvla_edge_deploy/edge/test_environment.py && python -m compileall -q smolvla_edge_deploy`

Expected: PASS and no compile errors.

- [ ] **Step 5: Commit**

```bash
git add smolvla_edge_deploy/__init__.py smolvla_edge_deploy/edge/__init__.py smolvla_edge_deploy/edge/environment.py smolvla_edge_deploy/edge/test_environment.py smolvla_edge_deploy/edge/runtime.py
git commit -m "feat: bootstrap CUDA edge runtime"
```

## Task 2: Define observation contracts and latest-frame storage

**Files:**
- Create: `smolvla_edge_deploy/edge/autonomy_types.py`
- Create: `smolvla_edge_deploy/edge/latest.py`
- Create: `smolvla_edge_deploy/edge/test_latest.py`

**Interfaces:**
- Produces `CameraFrame(rgb: np.ndarray, captured_ns: int)`.
- Produces `Observation(cam1: CameraFrame, cam2: CameraFrame, state: np.ndarray, observed_ns: int)`.
- Produces `InferenceRequest(observation: Observation, requested_ns: int)`.
- Produces `InferenceResult(chunk: np.ndarray, observed_ns: int, started_ns: int, finished_ns: int)`.
- Produces `LatestCameraPair.update_cam1(frame)`, `.update_cam2(frame)`, and `.snapshot(state, now_ns)`.
- `snapshot()` raises `SensorNotReady` on absent input, invalid shape, age over 100 ms, skew over 50 ms, or state shape other than `(7,)`.

- [ ] **Step 1: Write failing latest-frame tests**

```python
def test_snapshot_preserves_wrist_cam1_and_external_cam2_order():
    store = LatestCameraPair(max_age_ns=100_000_000, max_skew_ns=50_000_000, frame_shape=(2, 2, 3))
    store.update_cam1(CameraFrame(np.full((2, 2, 3), 1, np.uint8), 1_000))
    store.update_cam2(CameraFrame(np.full((2, 2, 3), 2, np.uint8), 1_010))
    observation = store.snapshot(np.zeros(7, np.float32), now_ns=2_000)
    assert observation.cam1.rgb[0, 0, 0] == 1
    assert observation.cam2.rgb[0, 0, 0] == 2

def test_snapshot_rejects_skewed_frames():
    store = LatestCameraPair(max_age_ns=100, max_skew_ns=50, frame_shape=(1, 1, 3))
    store.update_cam1(CameraFrame(np.zeros((1, 1, 3), np.uint8), 0))
    store.update_cam2(CameraFrame(np.zeros((1, 1, 3), np.uint8), 100))
    with pytest.raises(SensorNotReady, match="skew"):
        store.snapshot(np.zeros(7, np.float32), now_ns=100)
```

- [ ] **Step 2: Verify failing test**

Run: `python smolvla_edge_deploy/edge/test_latest.py`

Expected: import failure because contracts and frame store are absent.

- [ ] **Step 3: Implement locked frame storage**

```python
class LatestCameraPair:
    def snapshot(self, state, now_ns):
        with self._lock:
            cam1, cam2 = self._cam1, self._cam2
        if cam1 is None or cam2 is None:
            raise SensorNotReady("both camera frames are required")
        oldest_age = now_ns - min(cam1.captured_ns, cam2.captured_ns)
        if oldest_age > self.max_age_ns:
            raise SensorNotReady(f"camera age {oldest_age} ns exceeds limit")
        skew = abs(cam1.captured_ns - cam2.captured_ns)
        if skew > self.max_skew_ns:
            raise SensorNotReady(f"camera skew {skew} ns exceeds limit")
        return Observation(cam1, cam2, np.asarray(state, np.float32).copy(), now_ns)
```

Production uses `frame_shape=(480, 640, 3)`; tests inject a small explicit shape. Require `uint8` RGB and seven finite `float32` state values.

- [ ] **Step 4: Run latest-frame tests**

Run: `python smolvla_edge_deploy/edge/test_latest.py`

Expected: PASS for ordering, missing frame, stale frame, skew, wrong state, and wrong image contract.

- [ ] **Step 5: Commit**

```bash
git add smolvla_edge_deploy/edge/autonomy_types.py smolvla_edge_deploy/edge/latest.py smolvla_edge_deploy/edge/test_latest.py
git commit -m "feat: add autonomy observation contracts"
```

## Task 3: Implement latency-compensated action scheduling

**Files:**
- Create: `smolvla_edge_deploy/edge/scheduler.py`
- Create: `smolvla_edge_deploy/edge/test_scheduler.py`

**Interfaces:**
- Consumes `InferenceResult`.
- Produces `ActionChunkScheduler(control_dt_ns: int, chunk_size: int = 50)`.
- Produces `publish(result: InferenceResult) -> int`, `next_action() -> np.ndarray | None`, and `active_index -> int | None`.

- [ ] **Step 1: Write failing scheduler tests**

```python
def result(observed_ns, finished_ns):
    return InferenceResult(
        chunk=np.arange(50 * 7, dtype=np.float32).reshape(50, 7),
        observed_ns=observed_ns, started_ns=observed_ns + 1, finished_ns=finished_ns,
    )

def test_publish_skips_actions_expired_during_236ms_inference():
    scheduler = ActionChunkScheduler(control_dt_ns=20_000_000)
    assert scheduler.publish(result(0, 236_000_000)) == 12
    assert np.array_equal(scheduler.next_action(), np.arange(84, 91))
    assert scheduler.active_index == 13

def test_publish_rejects_result_with_no_unexpired_action():
    scheduler = ActionChunkScheduler(control_dt_ns=20_000_000)
    with pytest.raises(StaleActionChunk):
        scheduler.publish(result(0, 1_000_000_000))
```

- [ ] **Step 2: Verify failing test**

Run: `python smolvla_edge_deploy/edge/test_scheduler.py`

Expected: import failure because `ActionChunkScheduler` is absent.

- [ ] **Step 3: Implement one-action-per-tick consumption**

```python
first_index = math.ceil((result.finished_ns - result.observed_ns) / self.control_dt_ns)
if first_index >= len(result.chunk):
    raise StaleActionChunk("all actions expired before result arrival")
self._chunk = result.chunk.copy()
self._index = first_index

def next_action(self):
    if self._chunk is None or self._index >= len(self._chunk):
        return None
    action = self._chunk[self._index].copy()
    self._index += 1
    return action
```

Reject non-finite data and shape other than `(50, 7)`. Ignore older results instead of rewinding an active plan.

- [ ] **Step 4: Run scheduler tests**

Run: `python smolvla_edge_deploy/edge/test_scheduler.py`

Expected: PASS for 236 ms compensation, exhaustion, stale chunk, non-finite action, and older-result rejection.

- [ ] **Step 5: Commit**

```bash
git add smolvla_edge_deploy/edge/scheduler.py smolvla_edge_deploy/edge/test_scheduler.py
git commit -m "feat: schedule latency-compensated action chunks"
```

## Task 4: Add a spawned inference worker with capacity-one mailboxes

**Files:**
- Create: `smolvla_edge_deploy/edge/inference_worker.py`
- Create: `smolvla_edge_deploy/edge/test_inference_worker.py`

**Interfaces:**
- Consumes `InferenceRequest`, `InferenceResult`, `cuda_child_environment()`, and `SmolVLARuntime`.
- Produces `replace_latest(queue, value) -> None`, `take_latest(queue) -> T | None`, and `start_inference_worker(models_dir: Path) -> InferenceWorkerHandle`.
- Parent-only handle methods: `.submit(request)`, `.take_result()`, `.raise_if_failed(timeout_s)`, and `.close()`.

- [ ] **Step 1: Write failing mailbox and startup-failure tests**

```python
def test_replace_latest_discards_stale_request():
    queue = multiprocessing.get_context("spawn").Queue(maxsize=1)
    replace_latest(queue, "old")
    replace_latest(queue, "new")
    assert take_latest(queue) == "new"

def test_worker_handle_surfaces_child_startup_failure():
    handle = start_inference_worker(Path("missing-model-directory"))
    with pytest.raises(RuntimeError, match="inference worker"):
        handle.raise_if_failed(timeout_s=5)
    handle.close()
```

- [ ] **Step 2: Verify failing test**

Run: `python smolvla_edge_deploy/edge/test_inference_worker.py`

Expected: import failure because worker module is absent.

- [ ] **Step 3: Implement worker lifecycle**

```python
def worker_main(requests, results, status, stop_event, models_dir):
    runtime = SmolVLARuntime(models_dir, provider="cuda", verbose=False)
    runtime.require_provider("CUDAExecutionProvider")
    if not runtime.self_test():
        raise RuntimeError("ONNX reference self-test failed")
    runtime.warmup()
    status.put(("ready", None))
    while not stop_event.is_set():
        request = take_latest(requests)
        if request is None:
            stop_event.wait(0.002)
            continue
        started_ns = time.monotonic_ns()
        chunk = runtime.compute_action_chunk(request.observation.cam1.rgb, request.observation.cam2.rgb, request.observation.state)
        replace_latest(results, InferenceResult(chunk, request.observation.observed_ns, started_ns, time.monotonic_ns()))
```

Use `multiprocessing.get_context("spawn")`. Bootstrap child environment before importing runtime. Send `("error", traceback.format_exc())` through status on every exception, then exit.

- [ ] **Step 4: Run worker contract tests**

Run: `python smolvla_edge_deploy/edge/test_inference_worker.py`

Expected: PASS for replacement, startup error reporting, clean close, and timestamp preservation; no GPU required.

- [ ] **Step 5: Commit**

```bash
git add smolvla_edge_deploy/edge/inference_worker.py smolvla_edge_deploy/edge/test_inference_worker.py
git commit -m "feat: isolate smolvla inference worker"
```

## Task 5: Extract the reusable TCP-height checker

**Files:**
- Create: `teleop/real/fk.py`
- Create: `teleop/real/test_fk.py`
- Modify: `teleop/gello_teleop.py:185-217`

**Interfaces:**
- Produces `MujocoTcpHeightChecker(model, joint_qpos_ids, base_body="base", tcp_site="gripper_pinch")`.
- Produces `MujocoTcpHeightChecker.__call__(q: np.ndarray) -> float`.
- `GelloTeleop.tcp_height_for_joints()` delegates to this checker; autonomy passes it to `RealBackend(..., fk_check=checker)`.

- [ ] **Step 1: Write failing FK equivalence test**

```python
def test_extracted_checker_matches_existing_gello_height_at_home():
    teleop = GelloTeleop(target="sim")
    checker = MujocoTcpHeightChecker(teleop.model, teleop.joint_qpos_ids)
    assert checker(UR5E_HOME) == pytest.approx(teleop.tcp_height_for_joints(UR5E_HOME), abs=1e-9)
```

- [ ] **Step 2: Verify failing test**

Run: `python teleop/real/test_fk.py`

Expected: import failure because `teleop.real.fk` is absent.

- [ ] **Step 3: Implement helper and delegate from GELLO**

```python
class MujocoTcpHeightChecker:
    def __init__(self, model, joint_qpos_ids, base_body="base", tcp_site="gripper_pinch"):
        self._model = model
        self._data = mujoco.MjData(model)
        self._joint_qpos_ids = list(joint_qpos_ids)
        self._base_id = model.body(base_body).id
        self._tcp_site_id = model.site(tcp_site).id

    def __call__(self, q):
        self._data.qpos[self._joint_qpos_ids] = np.asarray(q, dtype=np.float64)
        mujoco.mj_kinematics(self._model, self._data)
        base_rot = self._data.xmat[self._base_id].reshape(3, 3)
        return float((base_rot.T @ (self._data.site_xpos[self._tcp_site_id] - self._data.xpos[self._base_id]))[2])
```

Keep the existing base-frame transform exactly; do not simplify it to world-coordinate subtraction.

- [ ] **Step 4: Run FK and legacy regressions**

Run: `python teleop/real/test_fk.py && python teleop/real/test_sim_regression.py && python teleop/real/test_backends.py`

Expected: all PASS and legacy `tcp_height_for_joints()` output unchanged.

- [ ] **Step 5: Commit**

```bash
git add teleop/real/fk.py teleop/real/test_fk.py teleop/gello_teleop.py
git commit -m "refactor: share mujoco tcp height checker"
```

## Task 6: Build audit writing and controller state machine

**Files:**
- Create: `smolvla_edge_deploy/edge/audit.py`
- Create: `smolvla_edge_deploy/edge/controller.py`
- Create: `smolvla_edge_deploy/edge/test_controller.py`

**Interfaces:**
- Consumes `LatestCameraPair`, `ActionChunkScheduler`, `InferenceWorkerHandle`, `RealBackend`, and `MujocoTcpHeightChecker`.
- Produces `JsonlAuditWriter(directory: Path, max_events: int = 4096)` with `.start()`, `.write(event)`, and `.close()`.
- Produces `RunMode.DRY_RUN`, `RunMode.EXECUTING`, `RunState.INIT`, `WAITING`, `ARMED`, and `STOPPED`.
- Produces `AutonomyController(...).run() -> str`, the terminal reason.

- [ ] **Step 1: Write failing controller tests with fakes**

```python
def test_dry_run_records_would_send_without_gripper_write(tmp_path):
    backend = FakeBackend()
    controller = AutonomyController(backend=backend, frames=ready_frames(), worker=FakeWorker(valid_result()), mode=RunMode.DRY_RUN, audit_dir=tmp_path, monotonic_ns=FakeClock())
    reason = controller.run(max_ticks=2)
    assert backend.steps == [("would_send",)]
    assert backend.gripper_writes == 0
    assert read_events(tmp_path)[-1]["would_send"] is True
    assert reason == "tick_limit"

def test_sensor_expiry_disengages_without_dispatch():
    backend = FakeBackend()
    controller = AutonomyController(backend=backend, frames=expired_frames(), worker=FakeWorker(), mode=RunMode.DRY_RUN, monotonic_ns=FakeClock())
    assert controller.run(max_ticks=1) == "sensor_not_ready"
    assert backend.steps == []
    assert backend.disengaged is True
```

- [ ] **Step 2: Verify failing test**

Run: `python smolvla_edge_deploy/edge/test_controller.py`

Expected: import failure because controller and audit modules are absent.

- [ ] **Step 3: Implement bounded audit writer**

```python
class JsonlAuditWriter:
    def write(self, event):
        try:
            self._queue.put_nowait(dict(event))
        except queue.Full:
            self.dropped_events += 1
```

Write JSONL in a background thread. Every event has `event`, `monotonic_ns`, `mode`, and `would_send`. Close drains for at most two seconds and writes `summary.json`; control never waits on disk.

- [ ] **Step 4: Implement lifecycle and safety dispatch**

```python
def _dispatch(self, action):
    joints = np.asarray(action[:6], dtype=np.float64)
    gripper_ctrl = float(np.clip(action[6], 0.0, 1.0) * 255.0)
    ok, message = self.backend.step(joints, gripper_ctrl)
    self.audit.write({"event": "dispatch", "raw_action": action.tolist(), "joint_target": joints.tolist(), "gripper_ctrl": gripper_ctrl, "would_send": self.mode is RunMode.DRY_RUN, "backend_ok": ok, "message": message})
    if not ok:
        raise StopRun(f"backend_rejected: {message}")
```

`INIT` waits for worker readiness before `backend.connect()`. `WAITING` snapshots fresh frames plus current joints and submits requests. `ARMED` publishes latest result and consumes one action per tick. Stop on no action, worker error, result older than 300 ms, sensor failure, manual stop, or 60-second deadline. The single `finally` calls `backend.disengage()` after engagement and `backend.close()` always. Call `backend.start_loop()` only immediately before execute ticks, never in dry run.

- [ ] **Step 5: Run controller tests**

Run: `python smolvla_edge_deploy/edge/test_controller.py`

Expected: PASS for dry-run `would_send`, forced no-gripper construction, expiry/skew, 300 ms timeout, invalid action, exhaustion, 60-second stop, backend rejection, manual stop, audit events, and exactly-once disengage.

- [ ] **Step 6: Commit**

```bash
git add smolvla_edge_deploy/edge/audit.py smolvla_edge_deploy/edge/controller.py smolvla_edge_deploy/edge/test_controller.py
git commit -m "feat: add safe smolvla autonomy controller"
```

## Task 7: Add CLI, real dependency construction, and operating guide

**Files:**
- Create: `smolvla_edge_deploy/edge/autonomy.py`
- Create: `smolvla_edge_deploy/edge/test_autonomy_cli.py`
- Modify: `docs/OPERATION.md`

**Interfaces:**
- Produces `build_parser() -> argparse.ArgumentParser` and `main(argv: Sequence[str] | None = None) -> int`.
- Public command: `python -m smolvla_edge_deploy.edge.autonomy --models smolvla_edge_deploy/onnx`.

- [ ] **Step 1: Write failing CLI tests**

```python
def test_cli_defaults_to_dry_run_and_disables_gripper(monkeypatch, tmp_path):
    observed = {}
    monkeypatch.setattr(autonomy, "build_controller", fake_builder(observed))
    assert autonomy.main(["--models", "models", "--log-dir", str(tmp_path)]) == 0
    assert observed["mode"] is RunMode.DRY_RUN
    assert observed["use_gripper"] is False

def test_execute_requires_fixed_task_confirmation():
    with pytest.raises(SystemExit, match="--confirm-fixed-task"):
        autonomy.main(["--models", "models", "--execute"])
```

- [ ] **Step 2: Verify failing test**

Run: `python smolvla_edge_deploy/edge/test_autonomy_cli.py`

Expected: import failure because `autonomy.py` is absent.

- [ ] **Step 3: Implement parser and real dependency construction**

```python
parser.add_argument("--models", type=Path, required=True)
parser.add_argument("--execute", action="store_true")
parser.add_argument("--confirm-fixed-task", action="store_true")
parser.add_argument("--robot-ip", default=real_config.UR5E_IP)
parser.add_argument("--external-camera", default=DEFAULT_EXTERNAL_CAMERA)
parser.add_argument("--log-dir", type=Path, default=Path("autonomy_runs"))

if args.execute and not args.confirm_fixed_task:
    parser.error("--execute requires --confirm-fixed-task")
mode = RunMode.EXECUTING if args.execute else RunMode.DRY_RUN
backend = RealBackend(ip=args.robot_ip, dry_run=(mode is RunMode.DRY_RUN), use_gripper=(mode is RunMode.EXECUTING), fk_check=checker)
```

Construct the same MuJoCo scene and mounts used by `GelloTeleop`, then construct `MujocoTcpHeightChecker`. Camera callbacks only create `CameraFrame` and update the latest store; they never run inference or hardware control.

- [ ] **Step 4: Add exact runbook commands**

```bash
conda activate smolvla_ur5e
cd ~/CodeSpcae/gello_teleop

# Real cameras and RTDE receive; no arm or gripper command.
python -m smolvla_edge_deploy.edge.autonomy --models smolvla_edge_deploy/onnx

# Only after a clean dry run, with e-stop accessible.
python -m smolvla_edge_deploy.edge.autonomy --models smolvla_edge_deploy/onnx --execute --confirm-fixed-task
```

Document fixed layout, manual completion, 60-second timeout, terminal stop controls, and audit review before `--execute`.

- [ ] **Step 5: Run CLI and static checks**

Run: `python smolvla_edge_deploy/edge/test_autonomy_cli.py && python -m compileall -q smolvla_edge_deploy teleop/real`

Expected: PASS with no camera, RTDE, or GPU dependency.

- [ ] **Step 6: Commit**

```bash
git add smolvla_edge_deploy/edge/autonomy.py smolvla_edge_deploy/edge/test_autonomy_cli.py docs/OPERATION.md
git commit -m "feat: expose smolvla autonomy dry run"
```

## Task 8: Run offline regression and RTX 4060 acceptance

**Files:**
- Modify: `docs/OPERATION.md` only if a verified command differs from Task 7.

**Interfaces:**
- Consumes completed edge feature and existing real-hardware test suite.
- Produces a verified offline baseline and RTX 4060 inference result; it never commands the robot.

- [ ] **Step 1: Run all edge contract tests**

Run:

```bash
conda run -n smolvla_ur5e python smolvla_edge_deploy/edge/test_environment.py
conda run -n smolvla_ur5e python smolvla_edge_deploy/edge/test_latest.py
conda run -n smolvla_ur5e python smolvla_edge_deploy/edge/test_scheduler.py
conda run -n smolvla_ur5e python smolvla_edge_deploy/edge/test_inference_worker.py
conda run -n smolvla_ur5e python smolvla_edge_deploy/edge/test_controller.py
conda run -n smolvla_ur5e python smolvla_edge_deploy/edge/test_autonomy_cli.py
```

Expected: every test passes without cameras or robot.

- [ ] **Step 2: Run legacy safety gates**

Run: `conda run -n smolvla_ur5e python teleop/real/run_tests.py && conda run -n smolvla_ur5e python teleop/real/test_fk.py`

Expected: all legacy safety and simulation checks pass unchanged.

- [ ] **Step 3: Verify CUDA provider and reference result on RTX 4060**

Run:

```bash
conda activate smolvla_ur5e
gpu_lib_root="$CONDA_PREFIX/lib/python3.12/site-packages/nvidia"
export LD_LIBRARY_PATH="$gpu_lib_root/cu13/lib:$gpu_lib_root/cudnn/lib:$LD_LIBRARY_PATH"
python smolvla_edge_deploy/edge/runtime.py --models smolvla_edge_deploy/onnx --provider cuda
```

Expected: `G1 providers` includes `CUDAExecutionProvider`, `self_test PASS`, and maximum error no greater than `0.02`.

- [ ] **Step 4: Run 60-second real-sensor dry run**

Run: `python -m smolvla_edge_deploy.edge.autonomy --models smolvla_edge_deploy/onnx`

Expected: health logged at 50 Hz, all planned commands `would_send=true`, zero RTDE motion commands and zero gripper writes, then timeout or operator stop.

- [ ] **Step 5: Inspect audit**

Run: `rg -n 'sensor_not_ready|inference_timeout|backend_rejected|would_send' autonomy_runs/*/events.jsonl`

Expected: no timeout/rejection before terminal event and every dispatch has valid `joint_target` plus `would_send: true`.

- [ ] **Step 6: Commit only a verified documentation correction**

```bash
git add docs/OPERATION.md
git commit -m "docs: record smolvla autonomy verification"
```

Do not create this commit when verification needs no documentation correction.

## Plan Self-Review

### Spec coverage

- Fixed dual-camera/state contract: Tasks 2 and 7.
- 4060 CUDA startup, selected provider, and reference check: Tasks 1, 4, and 8.
- Separate inference, control, dispatch, and audit ownership: Tasks 2, 4, and 6.
- 236 ms latency compensation with 50 Hz consumption: Tasks 3 and 6.
- Mandatory `SafetyFilter` / no direct `servoJ`: Task 6.
- Dry run without arm or gripper writes: Tasks 6, 7, and 8.
- Existing TCP-floor safety: Tasks 5 and 7.
- Explicit execute, manual end, timeout, and fail-closed stops: Tasks 6 and 7.
- TensorRT stays a separate follow-up after Task 8 acceptance.

### Placeholder scan

The plan has no incomplete task, deferred placeholder, or unspecified test command.

### Type consistency

`CameraFrame`, `Observation`, `InferenceRequest`, and `InferenceResult` are defined in Task 2 and are the only capture/IPC objects used later. `ActionChunkScheduler.publish()` consumes `InferenceResult`; controller code never accesses chunks directly. `AutonomyController` owns only `InferenceWorkerHandle`, while the worker alone owns `SmolVLARuntime` and CUDA.
