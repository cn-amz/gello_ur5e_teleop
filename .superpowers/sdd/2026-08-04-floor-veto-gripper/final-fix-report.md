# Floor-veto gripper final fix report

Date: 2026-08-04

## Outcome

Both Important final-review findings are resolved without changing the 3 cm TCP floor guard, forward-kinematics calibration, arm hold behavior, or the existing rule that only a true TCP-floor veto may grant close-only gripper permission.

`gripper_applied` now becomes true only after the DH writer has received a successful Modbus write acknowledgement for the requested target, and only once for that acknowledged target. Merely queueing the target leaves it false. Non-scalar, NaN, and infinite gripper inputs are blocked before either the normal or close-only gripper path.

No hardware command, hardware diagnostic, or `edge.autonomy --execute` command was run.

## Architecture choice

The arm control loop remains non-blocking. A synchronous gripper write in `RealBackend.step()` would add the approximately 5 ms Modbus round trip to a 100 Hz arm loop, so the existing background-writer architecture is retained.

The acknowledgement crosses the thread boundary through the existing `_last_written` state:

1. `DHGripper.set_position()` queues the clamped target under `_target_lock` and reports whether that exact target equals the most recently Modbus-acknowledged position.
2. The background writer updates `_last_written` under the same lock only after `write_position_now()` returns true. Failed writes leave `_last_written` unchanged and remain eligible for retry.
3. `RealBackend` continues polling the queued target on repeated control frames. It separates the last queued control value from the last acknowledgement already reported, so `gripper_applied=True` is emitted once after acknowledgement rather than at queue time or on every later frame.
4. In close-only mode, a repeated equal target is allowed to poll for acknowledgement, any lower control value remains blocked as an opening attempt, and only a sufficiently higher value queues more closure.
5. `AutonomyController` already gates audit/policy feedback on `gripper_applied`; with the corrected backend contract, policy state now advances only after the acknowledgement.

The acknowledgement is the Modbus function-0x06 echo confirming the register write. It does not claim that the fingers have completed their physical travel; that would require separate position/status feedback and is outside this review requirement.

## Changed files

- `teleop/real/dh_gripper.py`
  - Made queue operations return acknowledgement state.
  - Synchronized `_last_written` reads/writes with `_target_lock`.
  - Added offline writer-thread coverage for failed and successful writes.
- `teleop/real/backends.py`
  - Added separate last-reported acknowledgement state.
  - Reports an applied gripper target once, only after writer acknowledgement.
  - Allows equal close-only targets to poll acknowledgement without permitting opening.
  - Validates gripper controls as scalar and finite before normal or close-only application; invalid controls return `gripper_permission="blocked"` and `gripper_applied=False`.
  - Clarified the `BackendStepResult.gripper_applied` contract.
- `teleop/real/test_backends.py`
  - Added end-to-end offline checks for queued versus acknowledged closes, one-shot acknowledgement reporting, repeated failed writes, NaN/infinity on normal and floor-veto paths, and non-scalar input.
- `smolvla_edge_deploy/edge/test_controller.py`
  - Proved policy state and audit remain unchanged while a close is only queued, then update after acknowledgement.

## TDD evidence

The new tests were run before production edits and failed for the expected missing behavior:

- DH offline selftest: 17 passed, 2 failed; both new acknowledgement checks failed because queue methods returned no acknowledgement.
- Real backend script: 11 failures, including queued commands being reported applied, acknowledgements not surfacing later, and NaN/infinity/non-scalar commands reaching the gripper.
- Focused controller test: failed because policy closedness changed to `1.0` immediately when the target was only queued.

After the implementation, the same focused tests passed:

- DH offline selftest: 20 passed, 0 failed.
- Real backend integration script: 0 failures.
- Focused controller acknowledgement test: 1 passed.

## Final verification

- `/home/kaly-guo/anaconda3/envs/smolvla_ur5e/bin/python teleop/real/run_tests.py`
  - Exit 0.
  - All seven registered offline L0 suites passed: data recorder, safety filter, DH gripper, reset command, real backends, engagement rules, and simulation regression.
- `python3 -m pytest -q smolvla_edge_deploy/edge/test_controller.py`
  - Exit 0; 20 passed.
- `python3 -m compileall -q teleop/real smolvla_edge_deploy/edge`
  - Exit 0.
- `git diff --check`
  - Exit 0.

## Constraints rechecked

- `MIN_TCP_HEIGHT` and the 3 cm floor guard were not modified.
- FK/TCP calibration code and documentation were not modified.
- A true TCP-floor veto still holds the arm at the last safe target and grants only monotonic closing.
- Invalid arm input, non-floor safety rejection, robot health failure, RTDE rejection, and watchdog-only hold still block gripper commands.
- Non-finite or non-scalar gripper input is blocked even when the arm action is otherwise accepted or specifically floor-vetoed.
- Audit and policy gripper state change only after an acknowledged write.

## Remaining concerns

- A background acknowledgement is observed on the next backend control frame carrying the same queued target. If dispatch stops immediately after the write, policy feedback intentionally remains unchanged until another step observes the acknowledgement; it never advances speculatively.
- Offline tests simulate both successful and repeatedly failed Modbus writes, but the AG-100 register map and behavior still require the already-planned hardware verification. No hardware verification was performed in this fix wave.
