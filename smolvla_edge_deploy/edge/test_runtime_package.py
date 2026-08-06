import json
from pathlib import Path
import sys
import tempfile
import threading
import time

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from smolvla_edge_deploy.edge.autonomy_types import InferenceResult
from smolvla_edge_deploy.edge.runtime_package import (
    InferenceImageRecorder, RuntimePackageRecorder,
)


def test_runtime_package_writes_inference_control_and_manifest(tmp_path):
    recorder = RuntimePackageRecorder(
        tmp_path, manifest={"schema_version": 1, "mode": "dry_run"}
    )
    package = recorder.start()
    result = InferenceResult(
        chunk=np.arange(350, dtype=np.float32).reshape(50, 7),
        observed_ns=10, started_ns=11, finished_ns=12,
        requested_ns=9, cam1_captured_ns=7, cam2_captured_ns=8,
        input_state=np.arange(7, dtype=np.float32), request_id=42,
        image_enqueued=True,
    )
    recorder.record_inference(result, dispatch_ns=13, image_enqueued=True)
    recorder.record_event({
        "event": "dispatch", "monotonic_ns": 14, "mode": "dry_run",
        "raw_action": [0.0] * 7, "joint_target": [0.0] * 6,
        "blended_joint_target": [0.0] * 6,
        "filtered_joint_target": [0.0] * 6,
        "measured_q": [0.0] * 6, "measured_dq": [0.0] * 6,
        "backend_ok": True,
    })
    recorder.close("tick_limit")
    inference = np.load(package / "inference.npz")
    control = np.load(package / "control.npz")
    assert inference["request_id"].tolist() == [42]
    assert inference["cam1_image_path"].tolist() == ["frames/cam1/42.jpg"]
    assert inference["cam2_image_path"].tolist() == ["frames/cam2/42.jpg"]
    assert inference["raw_action_chunk"].shape == (1, 50, 7)
    assert control["event_type"].tolist() == ["dispatch"]
    assert json.loads((package / "manifest.json").read_text())["schema_version"] == 1
    assert json.loads((package / "summary.json").read_text())["reason"] == "tick_limit"


def test_runtime_package_rejects_a_file_as_root_before_any_writer_thread(tmp_path):
    root_file = tmp_path / "not-a-directory"
    root_file.write_text("x")
    recorder = RuntimePackageRecorder(root_file, manifest={"schema_version": 1})
    try:
        recorder.start()
    except FileExistsError:
        pass
    else:
        raise AssertionError("file root must reject package startup")
    assert recorder.thread_started is False


def test_runtime_package_preserves_inference_with_missing_optional_values(tmp_path):
    recorder = RuntimePackageRecorder(tmp_path, manifest={"schema_version": 1})
    package = recorder.start()
    recorder.record_inference(
        InferenceResult(
            chunk=np.zeros((50, 7), dtype=np.float32),
            observed_ns=1,
            started_ns=2,
            finished_ns=3,
        ),
        dispatch_ns=4,
        image_enqueued=False,
    )
    recorder.close("done")
    inference = np.load(package / "inference.npz")
    assert inference["request_id"].tolist() == [0]
    assert inference["requested_ns"].tolist() == [-1]
    assert inference["input_state"].shape == (1, 7)
    assert np.isnan(inference["input_state"]).all()
    assert inference["fixed_diffusion_noise_seed"].tolist() == [-1]
    assert inference["fixed_diffusion_noise_seed_valid"].tolist() == [False]


def test_runtime_package_close_times_out_if_finalization_stalls(tmp_path):
    recorder = RuntimePackageRecorder(
        tmp_path,
        manifest={"schema_version": 1},
        shutdown_timeout_s=0.05,
    )
    package = recorder.start()
    entered = threading.Event()
    release = threading.Event()
    original_write_npz = recorder._write_npz

    def stalled_write_npz(filename, arrays):
        entered.set()
        release.wait(timeout=2.0)
        original_write_npz(filename, arrays)

    recorder._write_npz = stalled_write_npz
    started = time.monotonic()
    try:
        status = recorder.close("stalled_writer")
        elapsed = time.monotonic() - started
        assert entered.wait(timeout=0.5)
        assert elapsed < 0.5
        assert status.timed_out is True
        assert status.incomplete is True
        assert recorder.shutdown_status == status
    finally:
        release.set()
        if recorder._thread is not None:
            recorder._thread.join(timeout=1.0)

    summary = json.loads((package / "summary.json").read_text())
    assert summary["shutdown_timed_out"] is True
    assert summary["shutdown_incomplete"] is True


def test_image_recorder_writes_two_jpegs_named_by_request_id(tmp_path):
    (tmp_path / "frames" / "cam1").mkdir(parents=True)
    (tmp_path / "frames" / "cam2").mkdir(parents=True)
    images = InferenceImageRecorder(tmp_path, max_pairs=2)
    images.start()
    assert images.offer(31, np.full((4, 4, 3), 20, np.uint8),
                        np.full((4, 4, 3), 40, np.uint8)) is True
    images.close()
    for camera in ("cam1", "cam2"):
        assert (tmp_path / "frames" / camera / "31.jpg").read_bytes()[:2] == b"\xff\xd8"


def test_image_recorder_drops_full_queue_without_waiting(tmp_path):
    images = InferenceImageRecorder(tmp_path, max_pairs=1)
    images._queue.put_nowait((1, np.zeros((1, 1, 3), np.uint8),
                              np.zeros((1, 1, 3), np.uint8)))
    started = time.monotonic()
    assert images.offer(2, np.zeros((1, 1, 3), np.uint8),
                        np.zeros((1, 1, 3), np.uint8)) is False
    assert time.monotonic() - started < 0.1
    assert images.dropped_pairs == 1


def test_image_recorder_rejects_nonstandard_jpeg_quality(tmp_path):
    try:
        InferenceImageRecorder(tmp_path, jpeg_quality=95)
    except ValueError as exc:
        assert "80" in str(exc)
    else:
        raise AssertionError("runtime packages require JPEG quality 80")
    assert not (tmp_path / "image_summary.json").exists()


def test_image_recorder_records_encoder_failure_in_summary(tmp_path):
    (tmp_path / "frames" / "cam1").mkdir(parents=True)
    (tmp_path / "frames" / "cam2").mkdir(parents=True)
    images = InferenceImageRecorder(tmp_path, max_pairs=2)
    images.start()
    original_write_pair = images._write_pair

    def fail_write_pair(*_args):
        raise OSError("disk")

    images._write_pair = fail_write_pair
    try:
        assert images.offer(9, np.zeros((2, 2, 3), np.uint8),
                            np.zeros((2, 2, 3), np.uint8)) is True
    finally:
        images.close()
        images._write_pair = original_write_pair
    assert json.loads((tmp_path / "image_summary.json").read_text())["failed_pairs"] == 1


def test_image_recorder_close_times_out_if_image_write_stalls(tmp_path):
    (tmp_path / "frames" / "cam1").mkdir(parents=True)
    (tmp_path / "frames" / "cam2").mkdir(parents=True)
    images = InferenceImageRecorder(
        tmp_path,
        max_pairs=1,
        shutdown_timeout_s=0.05,
    )
    images.start()
    entered = threading.Event()
    release = threading.Event()
    original_write_pair = images._write_pair

    def stalled_write_pair(*args):
        entered.set()
        release.wait(timeout=2.0)
        original_write_pair(*args)

    images._write_pair = stalled_write_pair
    assert images.offer(
        71,
        np.zeros((2, 2, 3), dtype=np.uint8),
        np.zeros((2, 2, 3), dtype=np.uint8),
    ) is True
    assert entered.wait(timeout=1.0)
    started = time.monotonic()
    try:
        status = images.close()
        elapsed = time.monotonic() - started
        assert elapsed < 0.5
        assert status.timed_out is True
        assert status.incomplete is True
    finally:
        release.set()
        if images._thread is not None:
            images._thread.join(timeout=1.0)

    summary = json.loads((tmp_path / "image_summary.json").read_text())
    assert summary["shutdown_timed_out"] is True
    assert summary["shutdown_incomplete"] is True


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        test_runtime_package_writes_inference_control_and_manifest(root / "package")
        bad_root = root / "bad-root"
        bad_root.mkdir()
        test_runtime_package_rejects_a_file_as_root_before_any_writer_thread(bad_root)
        test_runtime_package_preserves_inference_with_missing_optional_values(
            root / "optional"
        )
        test_runtime_package_close_times_out_if_finalization_stalls(
            root / "stalled-parent-writer"
        )
        images_root = root / "images"
        images_root.mkdir()
        test_image_recorder_writes_two_jpegs_named_by_request_id(images_root)
        test_image_recorder_drops_full_queue_without_waiting(root / "backpressure")
        test_image_recorder_rejects_nonstandard_jpeg_quality(root / "quality")
        failure_root = root / "failure"
        failure_root.mkdir()
        test_image_recorder_records_encoder_failure_in_summary(failure_root)
        stalled_images_root = root / "stalled-image-writer"
        stalled_images_root.mkdir()
        test_image_recorder_close_times_out_if_image_write_stalls(
            stalled_images_root
        )
    print("PASS runtime package")
