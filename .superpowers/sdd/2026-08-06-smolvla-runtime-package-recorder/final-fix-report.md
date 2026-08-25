# SmolVLA runtime package final-fix report

Date: 2026-08-06

Worktree: `/home/kaly-guo/CodeSpcae/gello_teleop/.worktrees/floor-veto-gripper`

Fix range: `bd67e1c..2aff203`

Commits:

- `718fbd7 fix: bound runtime package shutdown`
- `2aff203 fix: preserve cleanup after writer timeouts`

## Outcome

All four final-review findings were addressed in one focused commit. Runtime recording remains opt-in; no hardware command, `--execute`, ONNX weight, run data, or `TEMP_HANDOFF_AUTONOMY_JITTER.md` was touched.

## Finding resolutions

### 1. Unique production request IDs and non-overwriting inference images

Root cause: `AutonomyController` constructed every production `InferenceRequest` without an explicit ID, so the compatibility default `0` propagated through the mailbox, worker result, inference rows, and JPEG filename.

Resolution:

- `AutonomyController` now owns a per-instance, 1-based monotonic counter.
- It allocates and increments the ID immediately before every `worker.submit()` call. A failed latest-only publish may therefore leave a gap, as allowed, but no later submission reuses the ID.
- The existing mailbox and worker result paths continue preserving the supplied ID unchanged.
- `inference.npz` now contains deterministic `cam1_image_path` and `cam2_image_path` string arrays derived from the normalized row ID.
- A controller integration test runs two real production submission cycles through a fake echo worker, the real parent recorder, and the real JPEG recorder. It asserts request IDs `[1, 2]`, two numeric inference rows, matching audit events and image-path arrays, and four distinct JPEG files (`cam{1,2}/{1,2}.jpg`).

Design decision: production starts at `1`, leaving dataclass default `0` as a backward-compatible fallback/sentinel for older fixtures and callers.

### 2. Bounded parent and worker image-writer shutdown

Root cause: both writers used a blocking sentinel `Queue.put()` and unbounded `Thread.join()`. Parent NPZ compression and summary writes also ran synchronously after the join, so a stalled external filesystem could prevent backend/audit/camera cleanup.

Resolution:

- Both writers now signal shutdown with `threading.Event`; no stop item is inserted into a possibly full queue.
- Both continue using bounded queues and `put_nowait` on producer hot paths.
- Writer loops poll with a finite timeout, drain already accepted work, and then finalize on their daemon writer thread.
- `RuntimePackageRecorder.close()` waits at most 2.0 seconds by default; `InferenceImageRecorder.close()` waits at most 1.0 second by default. Both timeouts are documented constructor parameters for deterministic offline testing.
- Parent NPZ compression, atomic replacement, and summary writing now occur on the parent writer thread, never on the controller cleanup thread.
- `WriterShutdownStatus` reports `complete`, `timed_out`, and derived `incomplete` state in memory. Deadline failure remains sticky even if a blocked write later resumes.
- `summary.json` and `image_summary.json`, when they can be written, expose `shutdown_complete`, `shutdown_timed_out`, and `shutdown_incomplete`.
- The worker shares a recording-only integer drain state with the parent. `InferenceWorkerHandle.close()` returns `InferenceWorkerShutdownStatus`; the controller passes that status to the runtime recorder, whose summary exposes `worker_image_drain_status` as `complete`, `incomplete`, or `not_reported`.
- Default-off worker launch allocates no image-drain IPC state.
- The existing parent process shutdown window remains finite: 2.0 seconds graceful join followed, when necessary, by terminate and a 1.0-second join.
- The controller retains the returned parent-writer status and writes a `runtime_package_shutdown` event directly to the still-open audit when the package deadline is missed. This makes timeout evidence parent-visible before a stalled package filesystem is released.
- Exceptions from `worker.close()` are isolated inside the cleanup chain. They synthesize an incomplete child-image status and cannot skip package finalization, backend close, or audit close.

Deterministic tests block `_write_npz` and `_write_pair` on release events. They prove both close calls return inside a bounded interval with timed-out/incomplete status. A controller cleanup test holds the parent writer blocked past its deadline and proves cleanup order remains `disengage`, worker close, stopped event, package close return, backend close, audit close; before releasing the stall it verifies both in-memory status and the audit timeout event, then verifies the worker image-drain failure reaches the eventual parent summary. A separate throwing-worker test proves package, backend, and audit cleanup all still complete.

Limitation by design: Python cannot cancel a thread stuck in a kernel/filesystem call. On timeout the daemon writer may remain blocked, but control cleanup no longer waits for it. If the process exits before the filesystem recovers, only the in-memory timeout status is guaranteed; an eventual durable summary is best-effort.

### 3. Watchdog hold measured state

Root cause: `_hold()` received the current seven-element state but recorded neither the measured joints nor optional backend velocity telemetry.

Resolution:

- Hold events now include `measured_q=state[:6]` after the existing finite-vector validation.
- Hold events sample optional `measured_dq` through the same backend helper used by normal and diagnostic-servo-hold dispatches.
- No raw action, joint target, blended target, filtered target, or gripper command is fabricated.
- The real-NPZ controller test asserts exact measured `q/dq` and NaN for every unavailable target field.

### 4. Deterministic expected image paths in inference schema

Resolution:

- Added `cam1_image_path` and `cam2_image_path` to `INFERENCE_FIELDS`.
- Each row stores `frames/cam1/<request_id>.jpg` and `frames/cam2/<request_id>.jpg` as NumPy string arrays, regardless of `image_enqueued`; actual availability remains determined by `image_enqueued` plus `image_summary.json`, matching the approved design.
- Tests cover one-row schema output and the two-request end-to-end mapping.

## Preserved constraints

- Runtime recording remains disabled by default.
- Numeric and image producer paths still use bounded queues and `put_nowait`.
- JPEG remains RGB input converted through OpenCV and encoded at quality exactly 80.
- The worker still records the exact coherent snapshot it consumed.
- No direct `servoJ` path was added; controller commands remain behind `backend.step()` / `RealBackend` / `SafetyFilter`.
- Scheduler blending, floor-veto close-only behavior, acknowledged gripper feedback, backend rejection, and controller recorder-exception isolation were not changed.
- Controller cleanup still disengages first and retains the established normal ordering.

## Changed files

- `smolvla_edge_deploy/edge/controller.py`
- `smolvla_edge_deploy/edge/inference_worker.py`
- `smolvla_edge_deploy/edge/runtime_package.py`
- `smolvla_edge_deploy/edge/test_controller.py`
- `smolvla_edge_deploy/edge/test_inference_worker.py`
- `smolvla_edge_deploy/edge/test_runtime_package.py`

The approved design/spec was not changed because the inference schema now matches it; the new summary fields refine the already specified shutdown-status contract.

## Verification

All commands used the required interpreter `/home/kaly-guo/anaconda3/envs/smolvla_ur5e/bin/python`.

- `.../python smolvla_edge_deploy/edge/test_runtime_package.py` — `PASS runtime package`
- `.../python smolvla_edge_deploy/edge/test_inference_worker.py` — `PASS inference worker lifecycle` (run with local multiprocessing IPC escalation)
- `.../python smolvla_edge_deploy/edge/test_controller.py` — `PASS autonomous controller`
- `.../python smolvla_edge_deploy/edge/test_autonomy_cli.py` — `PASS autonomous CLI`
- `.../python smolvla_edge_deploy/edge/test_scheduler.py` — `PASS latency-compensated action scheduling`
- `.../python teleop/real/run_tests.py` — all seven offline suites passed; safety filter `43 passed, 0 failed`, gripper `37 passed, 0 failed`, remaining suites reported `0 failures`
- `git diff --check` — exit 0, no output

After scoped review identified cleanup/status gaps, the final follow-up commit was verified with:

- `.../python smolvla_edge_deploy/edge/test_controller.py` — `PASS autonomous controller`
- `.../python smolvla_edge_deploy/edge/test_runtime_package.py` — `PASS runtime package`
- `git diff --check` — exit 0, no output

The complete Task 6 suite was then rerun against final HEAD `2aff203`:

- runtime package — PASS
- controller — PASS
- autonomy CLI — PASS
- scheduler — PASS
- `teleop/real/run_tests.py` — all seven offline suites PASS
- `git diff --check bd67e1c..HEAD` — exit 0, no output
- inference worker — two escalation attempts timed out in the approval reviewer before process creation, so no final-HEAD worker process result was produced. The same worker suite passed earlier in this wave (`PASS inference worker lifecycle`), and `inference_worker.py` plus its tests are unchanged between `718fbd7` and `2aff203`.

Focused regression tests were observed failing before their production fixes and passing afterward:

- missing `cam1_image_path` / repeated production IDs;
- missing hold `measured_q`;
- missing bounded-close constructor/behavior;
- missing child image-drain shutdown status;
- default-off image-drain IPC allocation.

Optional local ONNX integration was skipped because `SMOLVLA_MODELS` is unset. Hardware validation remains operator-only and was not run.

## Residual concerns

- A permanently blocked filesystem call cannot be force-cancelled safely inside Python. The bounded caller behavior and explicit timeout status are implemented, but the affected diagnostic files may remain absent or partial.
- Optional ONNX integration and physical hardware validation remain unexecuted for the same reasons recorded in the prior ledger: no configured `SMOLVLA_MODELS`, and hardware execution is reserved for the on-site operator.
- The final redundant worker-suite rerun was blocked before launch by two IPC escalation-approval timeouts; the prior passing worker result covers unchanged worker code.
- The pre-existing untracked `TEMP_HANDOFF_AUTONOMY_JITTER.md` remains untouched.

## Review status

Scoped review of `bd67e1c..718fbd7` found no Critical issues and two Important cleanup/status issues:

1. A never-resuming parent writer had only in-memory timeout evidence, while the controller discarded the close return.
2. An exception from `worker.close()` could skip package/backend/audit cleanup.

Both were addressed in `2aff203`: the controller now retains and audits incomplete package status before writer release, and worker-close errors are isolated with an explicit incomplete child-drain status. The parent agent will perform the required independent scoped re-review over the final range.
