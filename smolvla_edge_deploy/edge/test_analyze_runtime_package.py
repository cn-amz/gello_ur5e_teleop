"""Direct integration tests for the offline runtime-package analyzer."""

import json
from pathlib import Path
import sys
import tempfile

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from teleop.gello_teleop import UR5E_HOME
from smolvla_edge_deploy.edge.analyze_runtime_package import analyze_run, load_dispatch_series


def make_run(tmp_path, event_types):
    """Write a minimal control package with invalid holds and finite dispatches."""
    run = tmp_path / "run"
    run.mkdir()
    count = len(event_types)
    measured = np.full((count, 6), np.nan, dtype=np.float64)
    dispatch_indexes = [
        index for index, event_type in enumerate(event_types)
        if event_type == "dispatch"
    ]
    for offset, index in enumerate(dispatch_indexes):
        measured[index] = UR5E_HOME
        measured[index, 0] += np.radians(1.0 * offset)
    raw_action = np.full((count, 7), np.nan, dtype=np.float64)
    filtered = np.full((count, 6), np.nan, dtype=np.float64)
    for index in dispatch_indexes:
        raw_action[index, :6] = measured[index]
        filtered[index] = measured[index]
    np.savez(
        run / "control.npz",
        event_type=np.asarray(event_types),
        monotonic_ns=np.arange(count, dtype=np.int64) * 20_000_000,
        raw_action=raw_action,
        filtered_joint_target=filtered,
        measured_q=measured,
    )
    return run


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


def test_load_dispatch_series_rejects_scalar_joint_array(tmp_path):
    """A malformed archive must fail validation rather than be partially read."""
    run = tmp_path / "run"
    run.mkdir()
    np.savez(
        run / "control.npz",
        event_type=np.asarray(["dispatch"]),
        monotonic_ns=np.asarray([1]),
        raw_action=np.asarray(0.0),
        filtered_joint_target=np.zeros((1, 6)),
        measured_q=np.zeros((1, 6)),
    )
    try:
        load_dispatch_series(run)
    except ValueError as exc:
        assert "first dimension" in str(exc)
    else:
        raise AssertionError("scalar joint array must be rejected")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        test_analyze_run_publishes_actual_tcp_reports(Path(directory))
    with tempfile.TemporaryDirectory() as directory:
        test_analyze_run_rejects_no_valid_actual_dispatch_without_output(Path(directory))
    with tempfile.TemporaryDirectory() as directory:
        test_load_dispatch_series_rejects_scalar_joint_array(Path(directory))
    print("PASS runtime package TCP analysis")
