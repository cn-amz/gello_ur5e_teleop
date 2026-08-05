# SmolVLA Action-Chunk Blending Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Remove periodic autonomous-arm jerks by time-aligning model action chunks and blending each new prediction over 200 ms without weakening any existing safety gate.

**Architecture:** Keep the model and `servoJ` streams at 50 Hz. Replace integer-row, latest-wins consumption with a pure scheduler that evaluates each 50 Hz chunk on the shared monotonic time axis and represents a new result as a 200 ms smoothstep blend from the currently active trajectory. The controller dispatches only the scheduler's six blended arm coordinates through `RealBackend.step()`; the gripper keeps its existing discrete, acknowledged command semantics.

**Tech Stack:** Python 3, NumPy, standard-library `dataclasses`, existing executable offline tests, UR RTDE through the existing `teleop.real` backend.

## Global Constraints

- The model remains `chunk_size=50`, `action_dim=7`, `fps=50`; a policy point represents `observed_ns + k × 20 ms`.
- The control loop and `servoJ` remain at 50 Hz (20 ms) for this change; do not reinterpret policy points as 25 Hz and do not add 100 Hz output.
- Blend only arm joints `action[:6]` for exactly `200_000_000` ns with `smoothstep(s) = 3s² - 2s³`; do not numerically blend the gripper dimension.
- Every arm target continues through `RealBackend.step()` and `SafetyFilter`; no autonomy code may call `servoJ` directly.
- Stale/invalid/older chunks, safety holds, floor veto, gripper acknowledgement, and fail-closed stopping retain their current behavior.
- Audit remains bounded and asynchronous. Do not add ONNX weights or `autonomy_runs/` output to Git.

---

## File Structure

| File | Responsibility |
|---|---|
| `smolvla_edge_deploy/edge/scheduler.py` | Pure time-aligned policy trajectory sampling, blend composition, expiration checks, and selection metadata. |
| `smolvla_edge_deploy/edge/test_scheduler.py` | Deterministic unit contracts for sampling, 200 ms blending, interrupted blends, and retained fail-closed cases. |
| `smolvla_edge_deploy/edge/controller.py` | Seed the scheduler on arm engagement, publish at actual dispatch time, pass selection metadata into audit, and retain discrete gripper dispatch. |
| `smolvla_edge_deploy/edge/test_controller.py` | Controller-level contracts for seeded blended targets and audit fields. |
| `teleop/real/backends.py` | Expose read-only safety output diagnostics and the last safe arm target without creating a bypass. |
| `teleop/real/test_backends.py` | Verify safety diagnostic values reflect the target that is actually streamed or held. |
| `docs/SMOLVLA_AUTONOMY_RUNBOOK.md` | Dry-run review commands and explicit acceptance criteria for the new audit fields. |

### Task 1: Build the time-aligned, composable scheduler

**Files:**
- Modify: `smolvla_edge_deploy/edge/scheduler.py`
- Modify: `smolvla_edge_deploy/edge/test_scheduler.py`

**Interfaces:**
- Consumes: `InferenceResult(chunk: np.ndarray, observed_ns: int, started_ns: int, finished_ns: int)` with a finite `(50, 7)` chunk.
- Produces: `ActionPublication(block_id: int, first_action_index: int, first_action_position: float)` from `publish(result, dispatch_ns)` and `ScheduledAction(action: np.ndarray, action_time_ns: int, block_id: int, outgoing_block_id: int | None, blend_weight: float, outgoing_joint_target: np.ndarray, incoming_joint_target: np.ndarray)` from `next_action_at(dispatch_ns)`.
- Produces: `seed(joints: np.ndarray, at_ns: int) -> None`, which creates the initial constant outgoing trajectory from six finite joint values before the first policy result.

- [ ] **Step 1: Write failing scheduler contracts for interpolation and the first blend tick**

  In `test_scheduler.py`, add a helper that creates a chunk whose first joint equals its row number, the remaining arm joints are zero, and whose gripper column has distinct row values. Add this test:

  ```python
  def test_new_block_blends_from_seed_and_samples_policy_time_continuously():
      scheduler = ActionChunkScheduler(control_dt_ns=20_000_000)
      scheduler.seed(np.zeros(6), at_ns=0)
      chunk = np.zeros((50, 7), np.float32)
      chunk[:, 0] = np.arange(50, dtype=np.float32)
      chunk[:, 6] = np.arange(50, dtype=np.float32) / 50.0

      publication = scheduler.publish(result(0, 220_000_000, chunk), 220_000_000)
      first = scheduler.next_action_at(220_000_000)
      middle = scheduler.next_action_at(320_000_000)
      complete = scheduler.next_action_at(420_000_000)

      assert publication.first_action_index == 11
      assert first.blend_weight == 0.0
      assert first.action[0] == 0.0
      assert middle.incoming_joint_target[0] == 16.0
      assert middle.blend_weight == 0.5
      assert middle.action[0] == 8.0
      assert complete.blend_weight == 1.0
      assert complete.action[0] == 21.0
      assert middle.action[6] == chunk[16, 6]
  ```

  The gripper assertion establishes that its selected policy row is retained as a discrete value while only six joint values are interpolated and blended.

- [ ] **Step 2: Run the new test to verify the old integer-index scheduler cannot satisfy it**

  Run:

  ```bash
  conda run -n smolvla_ur5e python smolvla_edge_deploy/edge/test_scheduler.py
  ```

  Expected: failure because `seed()` and/or the `ScheduledAction` metadata API do not exist, and because current output returns a raw NumPy row rather than a continuous blend.

- [ ] **Step 3: Add failing contracts for a pre-empted blend and retained fail-closed behavior**

  Add these tests before changing scheduler implementation:

  ```python
  def test_new_publish_during_blend_uses_the_current_composite_as_its_outgoing_path():
      scheduler = ActionChunkScheduler(control_dt_ns=20_000_000)
      scheduler.seed(np.zeros(6), at_ns=0)
      old = np.zeros((50, 7), np.float32); old[:, :6] = 10.0
      new = np.zeros((50, 7), np.float32); new[:, :6] = 30.0
      scheduler.publish(result(0, 220_000_000, old), 220_000_000)
      assert scheduler.next_action_at(320_000_000).action[0] == 5.0

      scheduler.publish(result(320_000_000, 320_000_000, new), 320_000_000)
      restart = scheduler.next_action_at(320_000_000)
      halfway = scheduler.next_action_at(420_000_000)
      assert restart.action[0] == 5.0
      assert halfway.action[0] == 20.0


  def test_scheduler_still_rejects_invalid_old_and_expired_chunks():
      scheduler = ActionChunkScheduler(control_dt_ns=20_000_000)
      scheduler.seed(np.zeros(6), at_ns=0)
      assert_raises(
          InvalidActionChunk,
          scheduler.publish,
          result(0, 0, np.zeros((50, 6), np.float32)),
          0,
      )
      scheduler.publish(result(100, 100, np.zeros((50, 7), np.float32)), 100)
      assert scheduler.publish(result(99, 99, np.zeros((50, 7), np.float32)), 100) is None
      assert_raises(StaleActionChunk, scheduler.next_action_at, 1_100_000_000)
  ```

  Add a small local `assert_raises(expected_exception, callback, *args, **kwargs)` helper using only the standard library. It must fail if the callback raises no exception or a different exception, and replace all exception contracts with it. This keeps the executable suite self-contained in the specified Conda environment, which does not install pytest.

- [ ] **Step 4: Implement the smallest trajectory types and scheduler API that meet those contracts**

  In `scheduler.py`:

  1. Define frozen `ActionPublication` and `ScheduledAction` dataclasses near the exception classes. `ScheduledAction.action` is a new finite `float32` `(7,)` copy; metadata arrays are independent `float64` `(6,)` copies.
  2. Represent a policy block by its `block_id`, copied `(50, 7)` array, and `observed_ns`. Implement a private sampling function that rejects `t < observed_ns` or `t > observed_ns + 49 * control_dt_ns`; otherwise interpolate arm values using `floor(u)`, `ceil(u)`, and the fractional part. Select the gripper from `ceil(u)` clamped to `[0, 49]`; do not interpolate it.
  3. Represent an active trajectory as either the seeded constant six-joint trajectory, a policy block, or a blend storing `outgoing`, `incoming`, `started_ns`, and `ends_ns`. Its sampling method recursively evaluates outgoing and incoming at the requested global time and applies `w = 3*s*s - 2*s*s*s` with `s` clamped to `[0, 1]`.
  4. Implement `seed()` to validate shape `(6,)` and finite values, store the constant trajectory, clear prior block state, and reset block numbering only for a new controller session.
  5. Change `publish()` to accept `dispatch_ns`. Validate result shape/finite values and ignore non-newer observations as today. Calculate `first_action_position = (dispatch_ns - observed_ns) / control_dt_ns`; calculate `first_action_index = ceil(first_action_position)` for audit compatibility; reject a new block if it cannot be sampled throughout its required 200 ms blend window. Install a new blend from the current active trajectory to the new block, then return `ActionPublication`.
  6. Change `next_action_at()` to sample the active composite at exactly `dispatch_ns`, raise `StaleActionChunk` when no active trajectory can provide a timely target, and return `ScheduledAction`. Preserve its `None` result only for an intentionally unseeded scheduler with no published result.

  Do not let `finished_ns` define the action-time coordinate: it remains inference provenance; `observed_ns` is the origin of model action time.

- [ ] **Step 5: Run scheduler tests and inspect all existing timing assertions**

  Run:

  ```bash
  conda run -n smolvla_ur5e python smolvla_edge_deploy/edge/test_scheduler.py
  ```

  Expected: all legacy expiration/older-result contracts and the three new continuity contracts pass without a pytest dependency. Update legacy expectations to `ScheduledAction.action[...]` and pass explicit `dispatch_ns` to `publish()`; do not remove a stale/invalid test merely because blending changes normal selection.

- [ ] **Step 6: Commit the scheduler-only deliverable**

  ```bash
  git add smolvla_edge_deploy/edge/scheduler.py smolvla_edge_deploy/edge/test_scheduler.py
  git commit -m "feat: blend time-aligned action chunks"
  ```

### Task 2: Carry blended selections through the safe backend and audited controller

**Files:**
- Modify: `teleop/real/backends.py`
- Modify: `teleop/real/test_backends.py`
- Modify: `smolvla_edge_deploy/edge/controller.py`
- Modify: `smolvla_edge_deploy/edge/test_controller.py`

**Interfaces:**
- Consumes: `ScheduledAction` from Task 1 and the existing `BackendStepResult` iterable `(ok, message)` contract.
- Produces: optional `BackendStepResult` audit fields `filtered_joint_target: np.ndarray | None`, `filter_clamped: tuple[str, ...]`, and `filter_reason: str`; all default values preserve simulation and fake-backend behavior.
- Produces: `RealBackend.last_safe_joint_target` returning a finite copy of `SafetyFilter.prev_target` after `engage()`, and `RealBackend.get_current_joint_velocities()` returning the six RTDE velocities in simulation joint convention.

- [ ] **Step 1: Write failing backend tests for read-only safety diagnostics**

  In `test_backends.py`, add a focused group after the existing feasible-motion group:

  ```python
  print("[3b] backend result exposes the filtered target without bypassing safety")
  b = new()
  result = b.step(START + np.radians([25, 0, 0, 0, 0, 0]) * rc.CONTROL_DT, 0.0)
  check("result carries the streamed safety target",
        result.filtered_joint_target is not None and
        np.allclose(result.filtered_joint_target, b.robot.sent[-1]))
  check("result carries safety clamp stages",
        isinstance(result.filter_clamped, tuple))
  check("last safe target is a finite independent copy",
        np.all(np.isfinite(b.last_safe_joint_target)) and
        b.last_safe_joint_target is not b.filter.prev_target)
  ```

  Add an assertion in the existing floor-veto group that `filtered_joint_target` equals the previously held target and `filter_reason` contains the floor-veto reason. The tests must not access a new command path or call `servo_joints()` directly.

- [ ] **Step 2: Run the backend executable to confirm the diagnostic fields are absent**

  Run:

  ```bash
  conda run -n smolvla_ur5e python teleop/real/test_backends.py
  ```

  Expected: the new group fails with `AttributeError` for `filtered_joint_target` or `last_safe_joint_target`; all pre-existing safety groups run unchanged up to that point.

- [ ] **Step 3: Extend backend results without changing safety decisions**

  In `backends.py`:

  1. Append the three optional diagnostic fields to `BackendStepResult` with defaults `None`, `()`, and `""`, retaining the existing first five fields and `__iter__` exactly as-is.
  2. Add `last_safe_joint_target` as a `RealBackend` property. It returns `None` before filtering is seeded and otherwise `self.filter.prev_target.copy()` after validating `(6,)` finite data.
  3. Add `get_current_joint_velocities()` to `RealBackend`; delegate only when the attached robot exposes it and return `None` for simulation/fakes that do not. Update `UR5eRTDE.get_joint_velocities()` to apply `SIM_TO_REAL_SIGN`, matching the joint-position convention used by autonomy.
  4. In every successful or held `RealBackend.step()` result, populate diagnostics from the already-computed `FilterResult`: copy `result.target` when present, `tuple(result.clamped)`, and `result.reason`. On health or RTDE rejection, keep default diagnostic fields rather than inventing a target.

  The values are reporting data only. Do not use them to accept a rejected target or alter gripper permission.

- [ ] **Step 4: Write failing controller tests for seeded blending and audit payloads**

  In `test_controller.py`, make `FakeBackend.step()` accept and retain an optional expanded `BackendStepResult`. Add a `SequenceWorker` whose `take_result()` returns an all-zero block on the first tick and an all-10 arm block on the fifth tick. With `ManualClock` advanced by the injected `sleep`, add:

  ```python
  def test_controller_dispatches_scheduler_blend_and_audits_trajectory_metadata(tmp_path):
      clock = ManualClock()
      backend = FakeBackend()
      worker = SequenceWorker([
          result_with_chunk(np.zeros((50, 7), np.float32), observed_ns=0, finished_ns=0),
          result_with_chunk(np.pad(np.full((50, 6), 10.0, np.float32), ((0, 0), (0, 1))),
                            observed_ns=80_000_000, finished_ns=80_000_000),
      ], release_on_take_calls={1, 5})
      controller = AutonomyController(
          backend=backend, frames=ReadyFrames(), worker=worker,
          state_reader=lambda: np.zeros(7, np.float32), mode=RunMode.DRY_RUN,
          audit_root=tmp_path, monotonic_ns=clock,
          sleep=lambda seconds: clock.advance(seconds * 1e9),
      )
      assert controller.run(max_ticks=7) == "tick_limit"
      sent = [entry[1][0] for entry in backend.steps]
      assert sent[4] == 0.0
      assert 0.0 < sent[5] < 10.0
      dispatches = [e for e in read_events(tmp_path) if e["event"] == "dispatch"]
      assert {"action_time_ns", "block_id", "blend_weight", "outgoing_joint_target",
              "incoming_joint_target", "blended_joint_target", "measured_q"} <= dispatches[-1].keys()
  ```

  Make `result_with_chunk()` accept keyword-only `observed_ns` and `finished_ns`, preserving its existing default timestamps for all older tests.

- [ ] **Step 5: Run the controller test suite to verify the API transition is visible**

  Run:

  ```bash
  conda run -n smolvla_ur5e python smolvla_edge_deploy/edge/test_controller.py
  ```

  Expected: failure at controller construction/run because it still calls `scheduler.publish(result)` and treats `next_action_at()` as a raw array; new audit fields are absent.

- [ ] **Step 6: Integrate scheduler selection and backend diagnostics in the controller**

  In `controller.py`:

  1. Immediately after `backend.engage(state[:6])`, call `scheduler.seed()` using a finite `backend.last_safe_joint_target` when available, otherwise the just-read `state[:6]`. Keep the original `state[:6]` hold behavior until a result produces a selectable action.
  2. After `dispatch_ns` is captured, call `publication = scheduler.publish(result, dispatch_ns)` and audit `block_id`, `first_action_index`, `first_action_position`, `observed_ns`, `finished_ns`, and `dispatch_ns` on the `inference_result` event.
  3. Replace direct array consumption with `selection = scheduler.next_action_at(dispatch_ns)`. Pass `selection.action` into `_dispatch()` and pass `selection` only as audit metadata; direct unit calls to `_dispatch(audit, raw_action)` must continue to work without a selection.
  4. In `_dispatch()`, retain existing gripper conversion/confirmation logic. Add `action_time_ns`, block IDs, blend weight, outgoing/incoming/blended six-joint values, plus backend diagnostics (`filtered_joint_target`, `filter_clamped`, `filter_reason`) to the dispatch event. Existing `joint_target` remains the six-joint candidate passed to `backend.step()`.
  5. Set `measured_q` from the current state read used for the observation. Obtain `measured_dq` only by an optional `backend.get_current_joint_velocities()` call; validate six finite values and record `None` on absent/malformed/failed optional telemetry without affecting control.

  Preserve `inference_timeout`, `StaleActionChunk`, `backend_rejected`, hold, watchdog, and gripper-state update conditions exactly.

- [ ] **Step 7: Run focused and full offline safety verification**

  Run:

  ```bash
  conda run -n smolvla_ur5e python smolvla_edge_deploy/edge/test_scheduler.py
  conda run -n smolvla_ur5e python smolvla_edge_deploy/edge/test_controller.py
  conda run -n smolvla_ur5e python teleop/real/test_backends.py
  conda run -n smolvla_ur5e python teleop/real/run_tests.py
  ```

  Expected: every suite passes. In particular, invalid chunk, stale result, floor veto close-only gripper, exact gripper acknowledgement, and watchdog-only hold tests must remain green.

- [ ] **Step 8: Commit the safe controller and audit deliverable**

  ```bash
  git add teleop/real/backends.py teleop/real/ur5e_rtde.py teleop/real/test_backends.py \
      smolvla_edge_deploy/edge/controller.py smolvla_edge_deploy/edge/test_controller.py
  git commit -m "feat: audit blended autonomy dispatch"
  ```

### Task 3: Document and conduct the dry-run gate before operator-led hardware validation

**Files:**
- Modify: `docs/SMOLVLA_AUTONOMY_RUNBOOK.md`
- Modify: `docs/EXPERIMENTS/2026-08-04-smolvla-autonomy-dry-run.md` only after a new dry-run has actually completed

**Interfaces:**
- Consumes: JSONL `inference_result` and `dispatch` events from Task 2.
- Produces: a reproducible dry-run acceptance checklist and a dated result record that distinguishes dry-run evidence from operator-led true-hardware evidence.

- [ ] **Step 1: Add the dry-run audit acceptance checklist to the runbook**

  In `SMOLVLA_AUTONOMY_RUNBOOK.md`, immediately after the existing dry-run log inspection step, document these checks:

  ```text
  1. Every dispatch has action_time_ns, block_id, blend_weight,
     outgoing_joint_target, incoming_joint_target, blended_joint_target,
     filtered_joint_target, and measured_q.
  2. In each block transition, blend_weight begins at 0, rises monotonically,
     and reaches 1 within 200 ms unless a newer block pre-empts it.
  3. Compare adjacent blended_joint_target values around each block ID change;
     there must be no direct 2–11° replacement jump.
  4. Verify no sensor_not_ready, inference_timeout, backend_rejected, or
     controller_error event ended the run, and dispatch cadence stays near 20 ms.
  5. Treat any floor-veto/hold interval as a separate safety event; do not
     count it as evidence that normal block blending is correct.
  ```

  Keep the existing prohibition on committing `autonomy_runs/` logs and the warning not to call `servoJ` directly.

- [ ] **Step 2: Run documentation and source sanity checks**

  Run:

  ```bash
  git diff --check
  conda run -n smolvla_ur5e python -m compileall -q smolvla_edge_deploy/edge teleop/real
  ```

  Expected: no whitespace errors and no Python syntax errors.

- [ ] **Step 3: Run the non-moving dry-run gate**

  Run only in the hardware environment with both required cameras connected:

  ```bash
  conda activate smolvla_ur5e
  cd /home/kaly-guo/CodeSpcae/gello_teleop/.worktrees/floor-veto-gripper
  export SMOLVLA_MODELS=/home/kaly-guo/CodeSpcae/gello_teleop/smolvla_edge_deploy/onnx
  python -m smolvla_edge_deploy.edge.autonomy --models "$SMOLVLA_MODELS"
  ```

  Expected: this remains dry-run only: it opens the two cameras and reads RTDE state but creates no RTDE control interface and writes no arm or gripper command. Inspect the resulting JSONL against Step 1 before any `--execute` command.

- [ ] **Step 4: Record dry-run evidence, then hand off an operator-led short hardware test**

  Append actual date, run directory, dispatch cadence, blend-transition metrics, stop reason, and any floor-veto count to `docs/EXPERIMENTS/2026-08-04-smolvla-autonomy-dry-run.md`; do not pre-fill claimed results. Commit only the documentation, never the `autonomy_runs/` directory:

  ```bash
  git add docs/SMOLVLA_AUTONOMY_RUNBOOK.md docs/EXPERIMENTS/2026-08-04-smolvla-autonomy-dry-run.md
  git commit -m "docs: record action blending dry run"
  ```

  Only after the dry-run checklist passes may the operator choose to execute the existing explicit command under the runbook's fixed-scene, clear workspace, emergency-stop, and teach-pendant requirements:

  ```bash
  python -m smolvla_edge_deploy.edge.autonomy --models "$SMOLVLA_MODELS" --execute --confirm-fixed-task
  ```

  The operator stops the short test immediately if motion is not smooth, a safety state changes unexpectedly, or any audit error appears. This plan does not authorize unattended physical execution.

## Plan Self-Review

| Specification requirement | Plan coverage |
|---|---|
| Preserve 50 Hz model/control timing and reject 25 Hz reinterpretation | Global constraints; Task 1 action-time coordinate; Task 3 cadence gate. |
| Global-time interpolation and 200 ms smoothstep blending | Task 1 Steps 1–5. |
| Continuous pre-emption during an unfinished blend | Task 1 Step 3 and composite trajectory in Step 4. |
| Six arm joints only; existing gripper semantics untouched | Global constraints; Task 1 gripper assertion; Task 2 integration instruction. |
| Preserve `RealBackend.step()` / `SafetyFilter` and failure modes | Global constraints; Task 2 Steps 3, 6, and 7. |
| Audit raw blend, filtered target, RTDE q/dq, and rejection context | Task 2 Steps 3, 4, and 6; Task 3 review checklist. |
| Offline tests, dry-run, then user-operated hardware validation | Tasks 1–3. |

Every work item names its concrete contract, code location, verification command, and commit. `ActionPublication`, `ScheduledAction`, `seed`, and optional backend audit fields are defined in Task 1 or Task 2 before later tasks consume them. The scope remains one cohesive scheduler-and-audit change; it does not include model retraining, tool calibration, or a 100 Hz controller migration.
