# Gripper Acknowledgement Canonicalization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make gripper policy feedback and audit use the Modbus-acknowledged effective control value, while fail-closing every invalid gripper input.

**Architecture:** `RealBackend` returns the effective confirmed control value alongside its one-shot `gripper_applied` flag. `AutonomyController` retains the raw policy request for audit but updates policy closedness only from a finite confirmed value; field-less legacy two-tuples are unconfirmed. The scalar validator treats all conversion failures as blocked input.

**Tech Stack:** Python 3.12, NumPy, RTDE fake backends, DH AG-100 offline fake writer tests.

## Global Constraints

- Keep `MIN_TCP_HEIGHT = 0.03` and do not change FK/TCP calibration.
- A real TCP floor veto alone may yield `close_only`, and may only close the gripper.
- Preserve arm hold and asynchronous DH writer behavior; Modbus acknowledgement is not finger-travel completion.
- Invalid scalar conversion, non-scalars, NaN, and infinities return `gripper_permission="blocked"` without gripper writes.
- Policy state changes only after a finite confirmed write, using the effective confirmed control value; field-less legacy outcomes never advance it.
- Run no hardware command and never invoke `edge.autonomy --execute`.

---

### Task 1: Propagate confirmed effective gripper control

**Files:**

- Modify: `teleop/real/backends.py:27-48,254-357,430-440`
- Modify: `teleop/real/test_backends.py:156-270`
- Modify: `smolvla_edge_deploy/edge/controller.py:220-248`
- Modify: `smolvla_edge_deploy/edge/test_controller.py:408-505`

**Interfaces:**

- Produces: `BackendStepResult(..., gripper_applied_ctrl: float | None = None)` after `gripper_permission`.
- Produces: `_apply_gripper(...) -> float | None` and `_apply_gripper_close_only(...) -> float | None`, returning only the deadband-coalesced control that received a new Modbus acknowledgement.
- Produces: dispatch events with raw `gripper_ctrl` and `gripper_applied_ctrl`.

- [ ] **Step 1: Write failing backend regressions**

Add this sequence to `teleop/real/test_backends.py` with the existing `FakeGripper`:

```python
b = new(); b.gripper = FakeGripper()
assert b.step(START, 255.0).gripper_applied is False
b.gripper.acknowledged_ctrl = 255.0
deadband_ack = b.step(START, 254.5)
check("deadband acknowledgement is reported", deadband_ack.gripper_applied)
check("deadband acknowledgement names effective control",
      deadband_ack.gripper_applied_ctrl == 255.0)

for path_name, fk in (("normal", lambda q: 0.35),
                      ("floor veto", lambda q: 0.01)):
    b = new(fk=fk); b.gripper = FakeGripper()
    blocked = b.step(START, [[255.0], [255.0, 0.0]])
    check(f"{path_name} blocks ragged gripper input",
          blocked.gripper_permission == "blocked" and
          blocked.gripper_applied is False and b.gripper.commands == [])
```

- [ ] **Step 2: Write the failing dispatch regression**

In `smolvla_edge_deploy/edge/test_controller.py`, add a normal-path real-backend dispatch test that queues `255.0`, sets fake acknowledgement to `255.0`, then dispatches `254.5 / 255.0`. Assert that the event records raw `gripper_ctrl == 254.5`, `gripper_applied_ctrl == 255.0`, and reader closedness exactly `1.0`.

Also add two regressions discovered during review: a field-less successful legacy backend outcome must leave policy gripper state unchanged, and `SimBackend.step()`/`hold()` must not write or report applied for NaN, infinity, vectors, or ragged nested gripper inputs.

- [ ] **Step 3: Verify RED**

Run:

```bash
/home/kaly-guo/anaconda3/envs/smolvla_ur5e/bin/python teleop/real/test_backends.py
/home/kaly-guo/anaconda3/envs/smolvla_ur5e/bin/python smolvla_edge_deploy/edge/test_controller.py
```

Expected: missing `gripper_applied_ctrl`, raw deadband feedback, a ragged-input `ValueError`, legacy state advancement without confirmation, and simulated invalid-input writes.

- [ ] **Step 4: Implement the minimal propagation and validation**

Add `gripper_applied_ctrl: float | None = None` after `gripper_permission` in `BackendStepResult`; forward it through `MirrorBackend.step()`.

Make the validator fail closed:

```python
try:
    value = np.asarray(gripper_ctrl)
    if value.ndim != 0:
        return None
    ctrl = float(value)
except Exception:
    return None
if not np.isfinite(ctrl):
    return None
return float(np.clip(ctrl, 0.0, 255.0))
```

Change `_apply_gripper()` and `_apply_gripper_close_only()` to return `None` until the active deadband-coalesced target is acknowledged, then return that exact target once. In `step()`, derive `gripper_applied` from that optional value and place it in `BackendStepResult`.

In `_dispatch()`, add `gripper_applied_ctrl` to the audit. When applied, update `RobotStateReader` only from a finite confirmed value; field-less legacy backends are audited as unconfirmed and never advance the reader. Reuse the same scalar validator in `SimBackend.step()` and `SimBackend.hold()` so invalid inputs neither write an actuator nor report an applied value.

- [ ] **Step 5: Verify GREEN and regressions**

Run:

```bash
/home/kaly-guo/anaconda3/envs/smolvla_ur5e/bin/python -m compileall -q teleop/real smolvla_edge_deploy/edge
/home/kaly-guo/anaconda3/envs/smolvla_ur5e/bin/python teleop/real/test_backends.py
/home/kaly-guo/anaconda3/envs/smolvla_ur5e/bin/python teleop/real/run_tests.py
/home/kaly-guo/anaconda3/envs/smolvla_ur5e/bin/python smolvla_edge_deploy/edge/test_controller.py
git diff --check
```

- [ ] **Step 6: Commit the implementation**

```bash
git add teleop/real/backends.py teleop/real/test_backends.py smolvla_edge_deploy/edge/controller.py smolvla_edge_deploy/edge/test_controller.py
git commit -m "fix: canonicalize acknowledged gripper control"
```

### Task 2: Record implementation status and verification boundary

**Files:**

- Modify: `docs/superpowers/specs/2026-08-04-gripper-ack-canonicalization-design.md:3-42`
- Modify: `docs/EXPERIMENTS/2026-08-04-smolvla-autonomy-dry-run.md`

**Interfaces:**

- Produces: a traceable record that distinguishes an acknowledged Modbus register write from completed finger travel and from unperformed physical validation.

- [ ] **Step 1: Update records**

Set design status to `已实现，待真机验证`. In the experiment record, state that policy feedback uses the effective Modbus-acknowledged control value; raw action remains separately audited; invalid gripper input fails closed; finger travel and physical validation remain unperformed.

- [ ] **Step 2: Check and commit records**

Run:

```bash
git diff --check
```

Then commit:

```bash
git add docs/superpowers/specs/2026-08-04-gripper-ack-canonicalization-design.md docs/EXPERIMENTS/2026-08-04-smolvla-autonomy-dry-run.md
git commit -m "docs: record gripper acknowledgement semantics"
```
