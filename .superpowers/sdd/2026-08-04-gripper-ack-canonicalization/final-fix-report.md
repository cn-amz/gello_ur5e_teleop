# Final fix report: function-0x06 acknowledgement identity

Date: 2026-08-04

## Outcome

The final-review acknowledgement gap is fixed. A DH gripper function-0x06
write now succeeds only when the CRC-valid, non-exception reply payload exactly
equals the request payload: slave ID, function, register address, and register
value must all match. A valid but non-identical payload increments
`error_count`, does not increment `write_count`, and returns `False`.

Because the background writer updates `_last_written` only after
`write_position_now()` returns `True`, a mismatched echo can no longer advance
the writer acknowledgement. `RealBackend` therefore cannot report such a
command as physically applied.

The requested trailing whitespace on line 3 of the acknowledgement design was
also removed.

## Root cause

`DHGripper._transact()` already rejected short frames, bad CRCs, Modbus
exceptions, and serial failures. However, after `_transact()` returned any
correctly sized payload, `write_register()` unconditionally incremented
`write_count` and returned `True`. It never checked the returned function-0x06
echo against the request. The background writer trusted that boolean and set
`_last_written`, which allowed a reply for a different slave, function,
register, or value to be treated as acknowledgement of the queued target.

## TDD evidence

### RED

Tests were added before changing `write_register()`:

- CRC-valid, eight-byte replies with a mismatched slave ID, function, register,
  or value must return `False`, increment `error_count` once, and leave
  `write_count` at zero.
- An exact function-0x06 echo must retain the prior success behavior.
- A real background-writer loop receiving a CRC-valid value mismatch must not
  report acknowledgement or change `_last_written`.

Command:

```text
/home/kaly-guo/anaconda3/envs/smolvla_ur5e/bin/python teleop/real/dh_gripper.py --selftest --offline-only
```

Pre-fix result: exit 1, 23 passed and 14 failed. All four mismatch classes were
incorrectly accepted (`error_count=0`, `write_count=1`), and the background
writer incorrectly reported acknowledgement with `last_written=0`. The exact
echo controls passed, proving the failure was specific to missing echo identity
validation rather than the fake serial framing.

### GREEN

Minimal production change: compare the six-byte reply payload to the six-byte
request in `write_register()`. On inequality, increment `error_count` and return
`False`; increment `write_count` only after equality.

The same focused command then exited 0 with 37 passed and 0 failed. All four
mismatch classes were rejected and counted as protocol errors, the exact echo
was accepted, and the writer retained `last_written=None` after the mismatched
reply.

The writer test was subsequently synchronized on either an error or an
acknowledgement state transition to remove thread scheduling as a source of
test nondeterminism. Its fresh verification remained green.

## Exact final verification

All commands ran from:

```text
/home/kaly-guo/CodeSpcae/gello_teleop/.worktrees/floor-veto-gripper
```

1. Focused DH protocol and writer tests:

   ```text
   /home/kaly-guo/anaconda3/envs/smolvla_ur5e/bin/python teleop/real/dh_gripper.py --selftest --offline-only
   ```

   Result: exit 0; 37 passed, 0 failed; live checks skipped by
   `--offline-only`.

2. Bytecode compilation:

   ```text
   /home/kaly-guo/anaconda3/envs/smolvla_ur5e/bin/python -m compileall -q teleop/real smolvla_edge_deploy/edge
   ```

   Result: exit 0; no output.

3. Seven-suite offline teleop runner:

   ```text
   /home/kaly-guo/anaconda3/envs/smolvla_ur5e/bin/python teleop/real/run_tests.py
   ```

   Result: exit 0. PASS for data recorder, safety filter, DH gripper, reset
   command, real backends, engagement rules, and sim regression. The runner's
   DH suite contained 37 passed and 0 failed; safety contained 43 passed and 0
   failed; real backend, engagement, and sim regression suites each reported 0
   failures.

4. Autonomous controller test:

   ```text
   /home/kaly-guo/anaconda3/envs/smolvla_ur5e/bin/python smolvla_edge_deploy/edge/test_controller.py
   ```

   Result: exit 0; `PASS autonomous controller`.

5. Whitespace verification:

   ```text
   git diff --check
   ```

   Result: exit 0; no output. The staged aggregate was also checked with
   `git diff --cached --check` before commit.

## Scope and safety boundary

No changes were made to the 3 cm TCP floor guard, FK/TCP calibration, close-only
permission, arm holding, gripper conversion/calibration, or hardware execution
paths. No hardware test, serial device access, robot execution, or
`edge.autonomy --execute` command was run. The seven-suite reset tests use
offline fakes even when their test log describes an execute-mode scenario.

## Remaining concern

The repository already documents that the register map has not been validated
against the physical unit. This fix deliberately does not authorize or perform
that hardware validation.
