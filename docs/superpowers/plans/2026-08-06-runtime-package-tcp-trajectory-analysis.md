# Runtime Package TCP Trajectory Analysis Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a read-only offline command that reconstructs the actual UR5e gripper TCP path from a recorded runtime package and publishes SVG diagnostics plus a numerical summary.

**Architecture:** Add a reusable vector-valued MuJoCo FK helper beside the existing height-only helper, then build a CLI that filters recorded `dispatch`/`measured_q` data, reconstructs `gripper_pinch` in `base_link`, and writes static SVG through the standard library.  The report is prepared in a temporary sibling directory and only renamed to the requested output after all artifacts succeed.

**Tech Stack:** Python 3.12, NumPy, MuJoCo, standard-library `argparse`/`json`/`xml`-safe SVG text, existing AG95/D435i scene mounting.

## Global Constraints

- Never connect to or command RTDE, cameras, gripper, or inference worker.
- Analyze `control.npz` only; never alter the input run package.
- TCP is `gripper_pinch`, in real UR5e `base_link` metres.
- Reconstruct TCP only from finite `event_type == "dispatch"` rows of `measured_q`.
- Do not add third-party dependencies; matplotlib is unavailable in the target environment.
- `--output` must not already exist; publish only after every artifact is complete.

---

### Task 1: Expose reusable TCP position FK

**Files:**
- Modify: `teleop/real/fk.py`
- Modify: `teleop/real/test_fk.py`

**Interfaces:**
- Produces: `MujocoTcpPositionChecker(model, joint_qpos_ids, base_body="base", tcp_site="gripper_pinch")`.
- Produces: `MujocoTcpPositionChecker.__call__(q) -> np.ndarray`, a fresh finite `(3,)` float64 position in real `base_link` metres, including the required menagerie-`base` to RTDE-`base_link` Rz(180 degrees) correction.
- Preserves: `MujocoTcpHeightChecker.__call__(q) -> float` and its current public behavior.

- [ ] **Step 1: Write the failing FK-position regression test**

  In `teleop/real/test_fk.py`, add the import and test below before changing `fk.py`:

  ```python
  from teleop.real.fk import MujocoTcpHeightChecker, MujocoTcpPositionChecker

  def test_position_checker_returns_base_link_tcp_and_matches_height():
      teleop = GelloTeleop(target="sim")
      position = MujocoTcpPositionChecker(teleop.model, teleop.joint_qpos_ids)
      height = MujocoTcpHeightChecker(teleop.model, teleop.joint_qpos_ids)
      q = np.asarray(UR5E_HOME, dtype=np.float64)

      xyz = position(q)
      assert xyz.shape == (3,)
      assert np.all(np.isfinite(xyz))
      assert abs(xyz[2] - height(q)) < 1e-9
      scratch = mujoco.MjData(teleop.model)
      scratch.qpos[teleop.joint_qpos_ids] = q
      mujoco.mj_kinematics(teleop.model, scratch)
      base_id = teleop.model.body("base").id
      tcp_id = teleop.model.site("gripper_pinch").id
      in_menagerie_base = (
          scratch.xmat[base_id].reshape(3, 3).T
          @ (scratch.site_xpos[tcp_id] - scratch.xpos[base_id])
      )
      assert np.allclose(xyz, [-in_menagerie_base[0], -in_menagerie_base[1], in_menagerie_base[2]])
      xyz[:] = 0.0
      assert not np.allclose(position(q), 0.0)
  ```

  Add `import mujoco`, `import numpy as np`, and call this test from the file's
  `__main__` block.

- [ ] **Step 2: Run the FK test and verify RED**

  Run:

  ```bash
  /home/kaly-guo/anaconda3/envs/smolvla_ur5e/bin/python teleop/real/test_fk.py
  ```

  Expected: fail with `ImportError` because `MujocoTcpPositionChecker` does not yet exist.

- [ ] **Step 3: Implement the minimal vector FK helper**

  In `teleop/real/fk.py`, add `MujocoTcpPositionChecker` that owns scratch
  `MjData`, the supplied qpos addresses, base body id, and TCP site id.  Its
  call must set the six qpos values, run `mujoco.mj_kinematics`, apply the
  required menagerie-`base` to RTDE-`base_link` `Rz(pi)` correction, then
  return:

  ```python
  (base_rot @ Rz_pi).T @ (tcp_world - base_pos)
  ```

  Refactor `MujocoTcpHeightChecker` to delegate to this checker and return
  `float(position(q)[2])`; retain its constructor signature exactly.

- [ ] **Step 4: Run the FK test and verify GREEN**

  Run:

  ```bash
  /home/kaly-guo/anaconda3/envs/smolvla_ur5e/bin/python teleop/real/test_fk.py
  ```

  Expected: `PASS shared TCP height checker` with both the existing height
  regression and new vector-position regression passing.

- [ ] **Step 5: Commit the FK primitive**

  ```bash
  git add teleop/real/fk.py teleop/real/test_fk.py
  git commit -m "feat: expose TCP position forward kinematics"
  ```

### Task 2: Implement atomic offline analysis and SVG reports

**Files:**
- Create: `smolvla_edge_deploy/edge/analyze_runtime_package.py`
- Create: `smolvla_edge_deploy/edge/test_analyze_runtime_package.py`

**Interfaces:**
- Consumes: `MujocoTcpPositionChecker` from Task 1, the fixed scene at
  `scenes/scene_ur5e_gripper.xml`, and `control.npz` fields `event_type`,
  `monotonic_ns`, `raw_action`, `filtered_joint_target`, and `measured_q`.
- Produces: `analyze_run(run: Path, output: Path) -> dict[str, object]`.
- Produces: `main(argv: Sequence[str] | None = None) -> int`; it accepts
  required `--run PATH` and `--output PATH`.
- Produces in `output`: `tcp_trajectory.svg`, `joint_tracking.svg`, and
  `summary.json`.

- [ ] **Step 1: Write failing analysis tests**

  Create `test_analyze_runtime_package.py`.  Add a helper that saves a minimal
  `control.npz` with all five required fields and three rows: an invalid
  `hold`, followed by two finite `dispatch` rows at `UR5E_HOME` and a small
  J1 displacement.  Add these tests:

  ```python
  def test_analyze_run_publishes_actual_tcp_reports(tmp_path):
      run = make_run(tmp_path, ["hold", "dispatch", "dispatch"])
      output = tmp_path / "analysis"
      summary = analyze_run(run, output)

      assert summary["tcp_sample_count"] == 2
      assert (output / "tcp_trajectory.svg").is_file()
      assert (output / "joint_tracking.svg").is_file()
      saved = json.loads((output / "summary.json").read_text())
      assert saved["tcp_sample_count"] == 2
      assert saved["tcp_path_length_m"] > 0.0
      assert "base_link" in (output / "tcp_trajectory.svg").read_text()

  def test_analyze_run_rejects_no_valid_actual_dispatch_without_output(tmp_path):
      run = make_run(tmp_path, ["hold", "hold"])
      output = tmp_path / "analysis"

      try:
          analyze_run(run, output)
      except ValueError as exc:
          assert "finite dispatch measured_q" in str(exc)
      else:
          raise AssertionError("no-valid-sample run must fail")
      assert not output.exists()
  ```

  Use the repository's normal direct-test style rather than adding a pytest
  dependency: import `tempfile`, call both tests with a `TemporaryDirectory()`
  in `__main__`, and print `PASS runtime package TCP analysis` only after both
  finish.

- [ ] **Step 2: Run the analysis test and verify RED**

  Run:

  ```bash
  /home/kaly-guo/anaconda3/envs/smolvla_ur5e/bin/python smolvla_edge_deploy/edge/test_analyze_runtime_package.py
  ```

  Expected: fail with `ModuleNotFoundError` because the analysis module does
  not yet exist.

- [ ] **Step 3: Implement validated data loading and actual-TCP FK**

  Create the module with a `DispatchSeries` dataclass containing elapsed
  seconds and the three `(N, 6)` joint arrays.  `load_dispatch_series(run)`
  must:

  1. Reject a missing/non-directory run or missing `control.npz`.
  2. Validate all five required arrays have the same first dimension and the
     three joint arrays have shape `(N, 6)` or `(N, >= 6)` for `raw_action`
     (taking its first six columns).
  3. Select only `event_type == "dispatch"` rows with finite `measured_q` and
     finite `monotonic_ns`; reject an empty selection with `ValueError("no
     finite dispatch measured_q samples")`.
  4. Convert retained monotonic timestamps to elapsed seconds from the first
     retained point.  Keep non-finite policy/filter components as `NaN` so
     plotting can omit them without falsifying actual TCP samples.

  Build the MuJoCo model exactly as `build_tcp_height_checker` does: load the
  fixed scene, call `mount_ag95_at_flange` and `mount_d435i_aligned_to_park`,
  resolve the six `_UR5E_JOINT_NAMES`, and construct
  `MujocoTcpPositionChecker(..., tcp_site="gripper_pinch")`.  Iterate only
  the selected `measured_q` rows to create `(N, 3)` `tcp_xyz_m`.

- [ ] **Step 4: Implement numerical summary and dependency-free SVG rendering**

  Implement `build_summary(series, tcp_xyz_m)`.  Its JSON-safe dictionary
  must contain `tcp_sample_count`, `duration_s`, `tcp_start_m`, `tcp_end_m`,
  `tcp_path_length_m`, `tcp_axis_min_m`, `tcp_axis_max_m`,
  `tcp_max_step_m`, `tcp_p95_step_m`, `tcp_max_speed_m_s`,
  `tcp_p95_speed_m_s`, `joint_abs_error_mean_rad`,
  `joint_abs_error_p95_rad`, and `joint_abs_error_max_rad`.  Calculate speed
  only for positive timestamp deltas; emit `0.0` for a single sample or no
  positive intervals.  Calculate joint errors only where both filtered target
  and measured joints are finite.

  Write two SVG strings with the standard library:

  - `render_tcp_trajectory_svg(times_s, tcp_xyz_m)` creates XY, XZ, and YZ
    equal-scale projections, marks first/last points, and adds X/Y/Z against
    elapsed seconds.  Its title and axis labels say `base_link` and metres.
  - `render_joint_tracking_svg(times_s, raw_action, filtered, measured)`
    creates six rows with a shared time scale, line labels `policy blended`,
    `safety filtered`, and `RTDE measured`, and skips non-finite point runs.

  The coordinate mapper must expand zero data ranges by a fixed small padding
  before scaling, preventing a static robot trajectory from division by zero.

- [ ] **Step 5: Implement atomic publication and CLI**

  In `analyze_run`, reject an existing output path.  Create the temporary
  directory via `tempfile.mkdtemp(dir=output.parent,
  prefix=f".{output.name}.tmp-")`, write all three artifacts there, and call
  `Path.replace(output)` only after all writes succeed.  On any exception,
  remove the temporary directory with `shutil.rmtree(..., ignore_errors=True)`
  and re-raise.  `main` parses arguments, calls `analyze_run`, prints the
  absolute report paths, and returns `0`; its `if __name__ == "__main__"`
  block raises `SystemExit(main())`.

- [ ] **Step 6: Run analysis tests and verify GREEN**

  Run:

  ```bash
  /home/kaly-guo/anaconda3/envs/smolvla_ur5e/bin/python smolvla_edge_deploy/edge/test_analyze_runtime_package.py
  ```

  Expected: `PASS runtime package TCP analysis`.

- [ ] **Step 7: Commit the offline analyzer**

  ```bash
  git add smolvla_edge_deploy/edge/analyze_runtime_package.py \
    smolvla_edge_deploy/edge/test_analyze_runtime_package.py
  git commit -m "feat: analyze recorded TCP trajectories"
  ```

### Task 3: Document the operator workflow and run full offline verification

**Files:**
- Modify: `docs/SMOLVLA_AUTONOMY_RUNBOOK.md`
- Test: `teleop/real/test_fk.py`
- Test: `smolvla_edge_deploy/edge/test_analyze_runtime_package.py`
- Test: `smolvla_edge_deploy/edge/test_runtime_package.py`

**Interfaces:**
- Consumes: the Task 2 CLI and a completed runtime package.
- Produces: a copy-pasteable post-run analysis command that writes to `/tmp`.

- [ ] **Step 1: Add a post-recording analysis subsection**

  After the current runtime-package inspection commands in
  `docs/SMOLVLA_AUTONOMY_RUNBOOK.md`, add:

  ```bash
  export RUN=$(ls -dt /media/kaly-guo/gello_data/smolvla_diagnostics/run_* | head -1)
  export REPORT="/tmp/$(basename "$RUN")_analysis_$(date +%s%N)"
  /home/kaly-guo/anaconda3/envs/smolvla_ur5e/bin/python \
    -m smolvla_edge_deploy.edge.analyze_runtime_package \
    --run "$RUN" --output "$REPORT"
  eog "$REPORT/tcp_trajectory.svg"
  eog "$REPORT/joint_tracking.svg"
  ```

  State that the tool is offline/read-only, uses `measured_q` to reconstruct
  `gripper_pinch` in `base_link`, and writes under `/tmp` deliberately because
  the data disk may be mounted read-only after recording.

- [ ] **Step 2: Run all relevant offline verification**

  Run:

  ```bash
  /home/kaly-guo/anaconda3/envs/smolvla_ur5e/bin/python teleop/real/test_fk.py
  /home/kaly-guo/anaconda3/envs/smolvla_ur5e/bin/python smolvla_edge_deploy/edge/test_analyze_runtime_package.py
  /home/kaly-guo/anaconda3/envs/smolvla_ur5e/bin/python smolvla_edge_deploy/edge/test_runtime_package.py
  /home/kaly-guo/anaconda3/envs/smolvla_ur5e/bin/python -m compileall -q teleop/real smolvla_edge_deploy/edge
  ```

  Expected: all commands exit zero; the three test scripts print their PASS
  sentinel and compileall emits no errors.

- [ ] **Step 3: Analyze the already recorded package as an integration check**

  Run:

  ```bash
  export RUN=/media/kaly-guo/gello_data/smolvla_diagnostics/run_1786015155025505084
  export REPORT="/tmp/run_1786015155025505084_analysis_$(date +%s%N)"
  /home/kaly-guo/anaconda3/envs/smolvla_ur5e/bin/python \
    -m smolvla_edge_deploy.edge.analyze_runtime_package \
    --run "$RUN" --output "$REPORT"
  test -s "$REPORT/tcp_trajectory.svg"
  test -s "$REPORT/joint_tracking.svg"
  /home/kaly-guo/anaconda3/envs/smolvla_ur5e/bin/python -m json.tool \
    "$REPORT/summary.json"
  ```

  Expected: all report files are non-empty and `summary.json` contains the
  actual TCP metrics for the 2,876 finite dispatch samples.

- [ ] **Step 4: Commit documentation and verification-facing changes**

  ```bash
  git add docs/SMOLVLA_AUTONOMY_RUNBOOK.md
  git commit -m "docs: explain TCP trajectory analysis"
  ```
