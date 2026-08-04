# Floor-veto Gripper Closure Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Permit a physically connected gripper to continue closing when the TCP floor guard holds the arm, without permitting a floor-vetoed action to open the gripper or weaken arm safety.

**Architecture:** `SafetyFilter` declares a narrow close-only permission for a genuine TCP floor veto. `RealBackend` preserves the arm hold, accepts only monotonic closing gripper commands in that state, and returns the permission for audit. The autonomy controller writes the permission and changes policy gripper state only after an actual write.

**Tech Stack:** Python 3.12, NumPy, existing `SafetyFilter`, `RealBackend`, offline script-style tests, JSONL autonomy audit.

## Global Constraints

- Keep `MIN_TCP_HEIGHT = 0.03` m unchanged and do not bypass the FK floor veto.
- Floor veto may hold arm joints and allow only `gripper_ctrl` to increase toward 255; it must never open a gripper.
- Invalid input, stale input, jump rejection, FK exception, health failure, RTDE rejection, and watchdog-only hold keep gripper permission blocked.
- Preserve `FilterResult.accepted` semantics and existing fail-closed stop behavior.
- Dry-run never creates or writes a physical gripper.
- Do not modify action-chunk smoothing, TCP calibration, or model-data behavior.

---

### Task 1: Add and test floor-veto close-only permission

**Files:**

- Modify: `teleop/real/safety.py:50-90,291-307,318-338`
- Modify: `teleop/real/backends.py:27-49,254-291,311-320`
- Modify: `teleop/real/test_backends.py:156-197`

**Interfaces:**

- Produces: `FilterResult(..., allow_gripper_close: bool = False)`.
- Produces: `BackendStepResult(..., gripper_permission: str = "normal")`; concrete real-backend values are `"normal"`, `"close_only"`, or `"blocked"`.
- Produces: `RealBackend._apply_gripper_close_only(gripper_ctrl) -> bool`.

- [ ] **Step 1: Write the failing backend test**

Replace the existing `[8e]` block in `teleop/real/test_backends.py` with:

```python
print("[8e] a floor-vetoed action may close but never open the gripper")
b = new(fk=lambda q: 0.01); b.gripper = FakeGripper()
close = b.step(START, 255.0)
ok, msg = close
check("floor veto remains a hold", ok is True, msg)
check("floor veto grants close-only permission",
      close.gripper_permission == "close_only")
check("floor veto applies a closing command", b.gripper.commands == [255.0])
check("closing command is reported applied", close.gripper_applied is True)

open_attempt = b.step(START, 0.0)
check("floor veto remains close-only on a later action",
      open_attempt.gripper_permission == "close_only")
check("floor veto never opens a gripper", b.gripper.commands == [255.0])
check("blocked opening is not reported applied", open_attempt.gripper_applied is False)

b = new(); b.gripper = FakeGripper()
invalid = b.step(np.full(6, np.nan), 255.0)
check("invalid arm input keeps gripper blocked",
      invalid.gripper_permission == "blocked")
check("invalid arm input does not close gripper", b.gripper.commands == [])
```

- [ ] **Step 2: Run the test and verify red**

Run:

```bash
/home/kaly-guo/anaconda3/envs/smolvla_ur5e/bin/python teleop/real/test_backends.py
```

Expected: the new floor-veto assertions fail because `RealBackend.step()` skips every gripper command when `result.accepted` is false and `BackendStepResult` lacks `gripper_permission`.

- [ ] **Step 3: Implement the minimum production change**

In `teleop/real/safety.py`, add `allow_gripper_close` to `FilterResult.__slots__` and its constructor with default `False`. Add keyword-only `allow_gripper_close=False` to `_hold()`; preserve it in the returned `FilterResult`. The `tcp_z < self.min_tcp_height` path alone calls:

```python
return self._hold(
    now,
    f"TCP z={tcp_z * 100:.1f}cm below floor "
    f"{self.min_tcp_height * 100:.0f}cm",
    allow_gripper_close=True,
)
```

In `teleop/real/backends.py`, add `gripper_permission: str = "normal"` after `gripper_applied` in `BackendStepResult`. Add:

```python
def _apply_gripper_close_only(self, gripper_ctrl):
    ctrl = float(np.clip(gripper_ctrl, 0.0, 255.0))
    previous = 0.0 if self._last_gripper_ctrl is None else self._last_gripper_ctrl
    if ctrl <= previous + 1.0:
        return False
    return self._apply_gripper(ctrl)
```

Replace the final gripper branch in `RealBackend.step()` with:

```python
if result.accepted:
    gripper_permission = "normal"
    gripper_applied = self._apply_gripper(gripper_ctrl)
elif result.allow_gripper_close:
    gripper_permission = "close_only"
    gripper_applied = self._apply_gripper_close_only(gripper_ctrl)
else:
    gripper_permission = "blocked"
    gripper_applied = False
return BackendStepResult(
    True,
    result.reason if not result.accepted else "ok",
    gripper_applied,
    gripper_permission,
)
```

Every early failure in `RealBackend.step()` returns `BackendStepResult` with `gripper_permission="blocked"`.

- [ ] **Step 4: Run the test and verify green**

Run:

```bash
/home/kaly-guo/anaconda3/envs/smolvla_ur5e/bin/python teleop/real/test_backends.py
```

Expected: exit code 0; floor veto streams the held arm target, writes `255.0` once, and rejects the `0.0` opening command.

- [ ] **Step 5: Commit the completed task**

```bash
git add teleop/real/safety.py teleop/real/backends.py teleop/real/test_backends.py
git commit -m "feat: allow gripper closure during floor hold"
```

### Task 2: Audit close-only dispatches and preserve truthful policy state

**Files:**

- Modify: `smolvla_edge_deploy/edge/controller.py:220-244`
- Modify: `smolvla_edge_deploy/edge/test_controller.py:408-451,690-709`

**Interfaces:**

- Consumes: `BackendStepResult.gripper_permission`.
- Produces: each dispatch event contains `gripper_permission`.
- Preserves: `RobotStateReader.set_gripper_closedness()` runs only when `gripper_applied` is true.

- [ ] **Step 1: Write the failing controller/audit test**

Replace `test_safety_hold_does_not_falsify_policy_gripper_state()` with a test that drives a real-backend-style floor veto through `controller._dispatch()` and asserts:

```python
controller._dispatch(
    audit, np.concatenate((start, [1.0])).astype(np.float32)
)
assert backend.gripper.commands == [255.0]
assert reader()[-1] == 1.0
assert audit.events[-1]["gripper_permission"] == "close_only"
assert audit.events[-1]["gripper_applied"] is True

controller._dispatch(
    audit, np.concatenate((start, [0.0])).astype(np.float32)
)
assert backend.gripper.commands == [255.0]
assert reader()[-1] == 1.0
assert audit.events[-1]["gripper_permission"] == "close_only"
assert audit.events[-1]["gripper_applied"] is False
```

Keep a separate generic safety-hold assertion that `gripper_permission == "blocked"` and policy closedness is unchanged.

- [ ] **Step 2: Run the test and verify red**

Run:

```bash
/home/kaly-guo/anaconda3/envs/smolvla_ur5e/bin/python smolvla_edge_deploy/edge/test_controller.py
```

Expected: the `gripper_permission` assertion fails because `AutonomyController._dispatch()` does not yet write that field.

- [ ] **Step 3: Implement audit propagation**

In `AutonomyController._dispatch()`, derive the permission before the audit write:

```python
gripper_permission = getattr(
    outcome, "gripper_permission", "normal" if ok else "blocked"
)
```

Add `gripper_permission=gripper_permission` to the existing `_write(..., "dispatch", ...)` payload. Keep the existing `gripper_applied` calculation and conditional state-reader update unchanged.

- [ ] **Step 4: Run the test and verify green**

Run:

```bash
/home/kaly-guo/anaconda3/envs/smolvla_ur5e/bin/python smolvla_edge_deploy/edge/test_controller.py
```

Expected: exit code 0; a floor hold closes exactly once, cannot reopen, and audit/policy state match fake-gripper writes.

- [ ] **Step 5: Commit the completed task**

```bash
git add smolvla_edge_deploy/edge/controller.py smolvla_edge_deploy/edge/test_controller.py
git commit -m "feat: audit floor-hold gripper permission"
```

### Task 3: Verify the offline safety gate and update the records

**Files:**

- Modify: `docs/EXPERIMENTS/2026-08-04-smolvla-autonomy-dry-run.md`
- Modify: `docs/superpowers/specs/2026-08-04-floor-veto-gripper-design.md`

**Interfaces:**

- Consumes: passing test results from Tasks 1 and 2.
- Produces: records that distinguish offline verification from unperformed physical validation.

- [ ] **Step 1: Mark implementation status precisely**

Change the design status to `已实现，待真机验证`. In the experiment record, state that a floor veto holds the arm while allowing only monotonically closing gripper commands; state that no floor height changed and the required next test is a short empty-gripper real run at the existing 3 cm gate.

- [ ] **Step 2: Run static checks and every offline suite**

Run:

```bash
/home/kaly-guo/anaconda3/envs/smolvla_ur5e/bin/python -m compileall -q teleop/real smolvla_edge_deploy/edge
/home/kaly-guo/anaconda3/envs/smolvla_ur5e/bin/python teleop/real/run_tests.py
/home/kaly-guo/anaconda3/envs/smolvla_ur5e/bin/python smolvla_edge_deploy/edge/test_controller.py
git diff --check
```

Expected: every command exits 0. Do not start `edge.autonomy --execute` in this task.

- [ ] **Step 3: Commit the verified records**

```bash
git add docs/EXPERIMENTS/2026-08-04-smolvla-autonomy-dry-run.md docs/superpowers/specs/2026-08-04-floor-veto-gripper-design.md
git commit -m "docs: record floor-hold gripper verification"
```
