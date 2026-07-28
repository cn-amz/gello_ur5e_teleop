"""Offline contracts for checkerboard intrinsic calibration and pose recovery."""

import inspect
import json
from pathlib import Path
import sys
import tempfile

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from calibration.common import (
    CalibrationSessionWriter,
    invert_transform,
    object_points,
    transform_distance,
)
from calibration.solve_calibration import (
    estimate_board_poses,
    fit_intrinsics,
    load_completed_session,
    main as solve_main,
    solve_eye_in_hand,
    solve_eye_to_hand,
    write_result,
)
import calibration.solve_calibration as solve_calibration


def raises_value_error(action, message):
    """Assert that malformed input is rejected with a useful error."""
    try:
        action()
    except ValueError as exc:
        assert message in str(exc), str(exc)
        return
    raise AssertionError("expected ValueError")


def synthetic_checkerboard_samples(camera_matrix, distortion, *, image_size, count):
    """Create exact checkerboard projections from varied, front-facing board poses."""
    samples = []
    for index in range(count):
        rotation_vector = np.array([
            0.08 * ((index % 4) - 1.5),
            0.06 * (((index // 4) % 4) - 1.5),
            0.03 * ((index % 3) - 1),
        ])
        translation_vector = np.array([
            0.025 * ((index % 5) - 2),
            0.020 * (((index // 5) % 3) - 1),
            0.55 + 0.025 * (index % 4),
        ])
        corners, _ = cv2.projectPoints(
            object_points(), rotation_vector, translation_vector, camera_matrix, distortion
        )
        samples.append({
            "corners": corners.reshape(-1, 2).tolist(),
            "image_size": list(image_size),
            "expected_rvec": rotation_vector,
            "expected_tvec": translation_vector,
        })
    return samples


def random_transform(seed):
    """Create a deterministic rigid transform for exact recovery tests."""
    generator = np.random.default_rng(seed)
    rotation_vector = generator.normal(size=3)
    rotation_vector *= generator.uniform(0.2, 1.2) / np.linalg.norm(rotation_vector)
    rotation, _ = cv2.Rodrigues(rotation_vector)
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = generator.uniform(-0.4, 0.4, size=3)
    return transform


def diverse_transforms(count, seed):
    """Create deterministic poses with ample rotational excitation."""
    generator = np.random.default_rng(seed)
    transforms = []
    for _ in range(count):
        rotation_vector = generator.normal(size=3)
        rotation_vector *= generator.uniform(0.2, 2.4) / np.linalg.norm(rotation_vector)
        rotation, _ = cv2.Rodrigues(rotation_vector)
        transform = np.eye(4)
        transform[:3, :3] = rotation
        transform[:3, 3] = generator.uniform(-0.5, 0.5, size=3)
        transforms.append(transform)
    return transforms


def completed_session(root, *, image_size=(640, 480)):
    """Create a disk-backed Task 1 session with one synthetically detected board."""
    writer = CalibrationSessionWriter.create(root, mode="eye-in-hand", camera="d435i")
    sample = synthetic_checkerboard_samples(
        np.array([[600.0, 0.0, 320.0], [0.0, 610.0, 240.0], [0.0, 0.0, 1.0]]),
        np.zeros(5),
        image_size=image_size,
        count=1,
    )[0]
    writer.write_sample(
        np.zeros((image_size[1], image_size[0], 3), np.uint8),
        {"q_rad": [0.0] * 6, "tcp_pose": [0.0] * 6, "corners": sample["corners"]},
    )
    return sample


def make_synthetic_completed_session(root, *, mode, count):
    """Write a full, noise-free session that the public solver can consume."""
    camera = "d435i" if mode == "eye-in-hand" else "external"
    writer = CalibrationSessionWriter.create(root, mode=mode, camera=camera)
    camera_matrix = np.array(
        [[600.0, 0.0, 320.0], [0.0, 610.0, 240.0], [0.0, 0.0, 1.0]]
    )
    image_size = (640, 480)
    base_T_tcp = diverse_transforms(count=count, seed=101)
    if mode == "eye-to-hand":
        base_T_camera = random_transform(seed=102)
        tcp_T_board = random_transform(seed=103)
        camera_T_board = [
            invert_transform(base_T_camera) @ tcp @ tcp_T_board
            for tcp in base_T_tcp
        ]
    else:
        tcp_T_camera = random_transform(seed=104)
        base_T_board = random_transform(seed=105)
        camera_T_board = [
            invert_transform(tcp_T_camera) @ invert_transform(tcp) @ base_T_board
            for tcp in base_T_tcp
        ]
    for tcp, board in zip(base_T_tcp, camera_T_board):
        rotation_vector, _ = cv2.Rodrigues(board[:3, :3])
        corners, _ = cv2.projectPoints(
            object_points(), rotation_vector, board[:3, 3], camera_matrix, np.zeros(5)
        )
        tcp_rotation_vector, _ = cv2.Rodrigues(tcp[:3, :3])
        writer.write_sample(
            np.zeros((image_size[1], image_size[0], 3), np.uint8),
            {
                "q_rad": [0.0] * 6,
                "tcp_pose": [*tcp[:3, 3], *tcp_rotation_vector.reshape(3)],
                "corners": corners.reshape(-1, 2).tolist(),
            },
        )


def test_solver_cli_writes_default_result_for_completed_external_session():
    """A CLI that skips solving or writing its default artifact breaks users' workflow."""
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory) / "session"
        make_synthetic_completed_session(root, mode="eye-to-hand", count=20)

        assert solve_main([str(root)]) == 0

        result = json.loads((root / "calibration_result.json").read_text(encoding="utf-8"))
    assert set(result["methods"]) == {"park", "horaud"}
    assert result["result_transform"] == "base_T_external_camera"


def test_solver_cli_honors_an_explicit_output_path():
    """Ignoring --output would overwrite or hide a caller-selected result artifact."""
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory) / "session"
        output = Path(directory) / "results" / "external.json"
        make_synthetic_completed_session(root, mode="eye-to-hand", count=20)

        assert solve_main([str(root), "--output", str(output)]) == 0

        assert output.is_file()
        assert not (root / "calibration_result.json").exists()


def test_solver_cli_returns_nonzero_when_quality_gate_rejects_session():
    """Returning success after fewer than 15 poses would allow unsafe results to be used."""
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory) / "session"
        make_synthetic_completed_session(root, mode="eye-to-hand", count=14)

        assert solve_main([str(root)]) == 1
        assert not (root / "calibration_result.json").exists()


def test_intrinsic_calibration_on_synthetic_projections():
    """A wrong calibration routine would not recover exact noise-free intrinsics."""
    camera_matrix = np.array([[600.0, 0.0, 320.0], [0.0, 610.0, 240.0], [0.0, 0.0, 1.0]])
    distortion = np.zeros(5)
    samples = synthetic_checkerboard_samples(camera_matrix, distortion, image_size=(640, 480), count=16)

    fitted_matrix, fitted_distortion, rms, errors = fit_intrinsics(samples)

    assert rms < 1e-4
    assert np.max(np.abs(fitted_matrix - camera_matrix)) < 1e-2
    assert fitted_distortion.shape == (5,)
    assert len(errors) == 16
    assert max(errors) < 1e-4


def test_load_completed_session_reads_task_one_layout():
    """A loader that ignores finalized records would pass incomplete acquisitions onward."""
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory) / "session"
        expected = completed_session(root)

        manifest, samples = load_completed_session(root)

        assert manifest["sample_count"] == 1
        assert len(samples) == 1
        assert samples[0]["image"] == "images/000000.png"
        assert np.allclose(samples[0]["corners"], expected["corners"])


def test_load_completed_session_rejects_incomplete_or_invalid_sessions():
    """Invalid stored sessions must fail before they reach OpenCV calibration."""
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory) / "session"
        raises_value_error(lambda: load_completed_session(root), "completion JSON")

        completed_session(root)
        (root / "samples/000000.json").unlink()
        raises_value_error(lambda: load_completed_session(root), "completion JSON")

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory) / "session"
        completed_session(root)
        (root / "images/000000.png").unlink()
        raises_value_error(lambda: load_completed_session(root), "image")

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory) / "session"
        completed_session(root)
        sample_path = root / "samples/000000.json"
        sample = json.loads(sample_path.read_text(encoding="utf-8"))
        sample["image"] = "/tmp/outside-session.png"
        sample_path.write_text(json.dumps(sample), encoding="utf-8")
        raises_value_error(lambda: load_completed_session(root), "relative path")

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory) / "session"
        completed_session(root)
        sample_path = root / "samples/000000.json"
        sample = json.loads(sample_path.read_text(encoding="utf-8"))
        sample["image"] = "../outside-session.png"
        sample_path.write_text(json.dumps(sample), encoding="utf-8")
        raises_value_error(lambda: load_completed_session(root), "relative path")

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory) / "session"
        completed_session(root)
        manifest_path = root / "session.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["checkerboard_inner_corners"] = [11, 9]
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        raises_value_error(lambda: load_completed_session(root), "checkerboard")

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory) / "session"
        writer = CalibrationSessionWriter.create(root, mode="eye-in-hand", camera="d435i")
        assert writer is not None
        raises_value_error(lambda: load_completed_session(root), "empty")

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory) / "session"
        completed_session(root)
        cv2.imwrite(str(root / "images/000000.png"), np.zeros((479, 640, 3), np.uint8))
        raises_value_error(lambda: load_completed_session(root), "image dimensions")


def test_board_pose_estimation_recovers_camera_from_board_transform():
    """Swapping pose direction or skipping solvePnP would break the recovered transform."""
    camera_matrix = np.array([[600.0, 0.0, 320.0], [0.0, 610.0, 240.0], [0.0, 0.0, 1.0]])
    samples = synthetic_checkerboard_samples(camera_matrix, np.zeros(5), image_size=(640, 480), count=2)

    poses = estimate_board_poses(samples, camera_matrix, np.zeros(5))

    assert len(poses) == 2
    for pose, sample in zip(poses, samples):
        expected_rotation, _ = cv2.Rodrigues(sample["expected_rvec"])
        assert pose.shape == (4, 4)
        assert np.allclose(pose[:3, :3], expected_rotation, atol=1e-6)
        assert np.allclose(pose[:3, 3], sample["expected_tvec"], atol=1e-6)
        assert np.array_equal(pose[3], [0.0, 0.0, 0.0, 1.0])


def test_eye_in_hand_recovers_tcp_from_camera_for_park_and_horaud():
    """Wrong OpenCV transform directions would not recover the mounted camera."""
    truth_tcp_T_camera = random_transform(seed=4)
    base_T_board = random_transform(seed=6)
    base_T_tcp = diverse_transforms(count=20, seed=5)
    camera_T_board = [
        invert_transform(truth_tcp_T_camera) @ invert_transform(tcp) @ base_T_board
        for tcp in base_T_tcp
    ]

    results = solve_eye_in_hand(base_T_tcp, camera_T_board)

    assert set(results) == {"park", "horaud"}
    for result in results.values():
        translation, degrees = transform_distance(result, truth_tcp_T_camera)
        assert translation < 1e-6
        assert degrees < 1e-5


def test_eye_to_hand_recovers_fixed_camera_for_park_and_horaud():
    """Inverting the wrong external-camera motion would not recover its fixed pose."""
    truth_base_T_camera = random_transform(seed=8)
    truth_tcp_T_board = random_transform(seed=9)
    base_T_tcp = diverse_transforms(count=20, seed=10)
    external_T_board = [
        invert_transform(truth_base_T_camera) @ tcp @ truth_tcp_T_board
        for tcp in base_T_tcp
    ]

    results = solve_eye_to_hand(base_T_tcp, external_T_board)

    assert set(results) == {"park", "horaud"}
    for result in results.values():
        translation, degrees = transform_distance(
            result.base_T_camera, truth_base_T_camera
        )
        assert translation < 1e-6
        assert degrees < 1e-5
        board_translation, board_degrees = transform_distance(
            result.tcp_T_board, truth_tcp_T_board
        )
        assert board_translation < 1e-6
        assert board_degrees < 1e-5
        assert len(result.residuals) == 20
        assert max(
            residual["translation_m"] for residual in result.residuals
        ) < 1e-6
        assert max(
            residual["rotation_deg"] for residual in result.residuals
        ) < 1e-5


def test_extrinsic_solvers_reject_fewer_than_fifteen_samples():
    """Removing the sample-count gate would allow underconstrained calibration."""
    base_T_camera = random_transform(seed=12)
    tcp_T_board = random_transform(seed=13)
    base_T_tcp = diverse_transforms(count=14, seed=14)
    camera_T_board = [
        invert_transform(base_T_camera) @ tcp @ tcp_T_board
        for tcp in base_T_tcp
    ]

    raises_value_error(
        lambda: solve_eye_in_hand(base_T_tcp, camera_T_board), "at least 15"
    )
    raises_value_error(
        lambda: solve_eye_to_hand(base_T_tcp, camera_T_board), "at least 15"
    )


def test_extrinsic_solvers_reject_under_twenty_degrees_rotation_span():
    """Removing the excitation gate would emit an underconstrained extrinsic."""
    base_T_camera = random_transform(seed=15)
    tcp_T_board = random_transform(seed=16)
    base_T_tcp = []
    for index in range(15):
        tcp = np.eye(4)
        tcp[:3, 3] = [0.01 * index, -0.005 * index, 0.002 * index]
        base_T_tcp.append(tcp)
    camera_T_board = [
        invert_transform(base_T_camera) @ tcp @ tcp_T_board
        for tcp in base_T_tcp
    ]

    raises_value_error(
        lambda: solve_eye_in_hand(base_T_tcp, camera_T_board), "20 degrees"
    )
    raises_value_error(
        lambda: solve_eye_to_hand(base_T_tcp, camera_T_board), "20 degrees"
    )


def test_extrinsic_solvers_reject_mismatched_pose_counts():
    """Dropping one board observation must not silently misalign paired poses."""
    base_T_tcp = diverse_transforms(count=20, seed=17)
    camera_T_board = diverse_transforms(count=19, seed=18)

    raises_value_error(
        lambda: solve_eye_in_hand(base_T_tcp, camera_T_board), "counts must match"
    )
    raises_value_error(
        lambda: solve_eye_to_hand(base_T_tcp, camera_T_board), "counts must match"
    )


def test_extrinsic_solvers_reject_degenerate_open_cv_solution():
    """Nominal span around only one axis must not leak OpenCV NaNs as calibration."""
    truth_tcp_T_camera = random_transform(seed=27)
    truth_base_T_board = random_transform(seed=28)
    truth_base_T_camera = random_transform(seed=25)
    truth_tcp_T_board = random_transform(seed=26)
    base_T_tcp = []
    for index, angle in enumerate(np.linspace(-0.5, 0.5, 15)):
        tcp = np.eye(4)
        tcp[:3, :3], _ = cv2.Rodrigues(np.array([0.0, 0.0, angle]))
        tcp[:3, 3] = [0.01 * index, 0.003 * index, -0.002 * index]
        base_T_tcp.append(tcp)
    d435i_T_board = [
        invert_transform(truth_tcp_T_camera)
        @ invert_transform(tcp)
        @ truth_base_T_board
        for tcp in base_T_tcp
    ]
    external_T_board = [
        invert_transform(truth_base_T_camera) @ tcp @ truth_tcp_T_board
        for tcp in base_T_tcp
    ]

    raises_value_error(
        lambda: solve_eye_in_hand(base_T_tcp, d435i_T_board),
        "underconstrained",
    )
    raises_value_error(
        lambda: solve_eye_to_hand(base_T_tcp, external_T_board),
        "underconstrained",
    )


def test_write_result_serializes_complete_external_calibration():
    """Omitting either method, transform direction, or quality evidence breaks the artifact."""
    truth_base_T_camera = random_transform(seed=19)
    truth_tcp_T_board = random_transform(seed=20)
    base_T_tcp = diverse_transforms(count=20, seed=21)
    external_T_board = [
        invert_transform(truth_base_T_camera) @ tcp @ truth_tcp_T_board
        for tcp in base_T_tcp
    ]
    extrinsics = solve_eye_to_hand(base_T_tcp, external_T_board)

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "calibration_result.json"
        written = write_result(
            path,
            camera_matrix=np.array(
                [[600.0, 0.0, 320.0], [0.0, 610.0, 240.0], [0.0, 0.0, 1.0]]
            ),
            distortion=np.array([0.1, -0.2, 0.003, -0.004, 0.05]),
            image_size=(640, 480),
            rms_reprojection_error=0.25,
            per_image_reprojection_errors=[0.25] * 20,
            extrinsics=extrinsics,
            result_transform="base_T_external_camera",
            base_T_tcp=base_T_tcp,
            session_metadata={"mode": "eye-to-hand", "camera": "external"},
        )
        payload = json.loads(path.read_text(encoding="utf-8"))

    assert written == path
    assert payload["camera_matrix"] == [
        [600.0, 0.0, 320.0],
        [0.0, 610.0, 240.0],
        [0.0, 0.0, 1.0],
    ]
    assert payload["distortion"] == [0.1, -0.2, 0.003, -0.004, 0.05]
    assert payload["image_size"] == [640, 480]
    assert payload["rms_reprojection_error"] == 0.25
    assert payload["per_image_reprojection_errors"] == [0.25] * 20
    assert payload["sample_count"] == 20
    assert payload["input_session"]["mode"] == "eye-to-hand"
    assert payload["result_transform"] == "base_T_external_camera"
    assert set(payload["methods"]) == {"park", "horaud"}
    assert payload["diversity"]["rotation_span_deg"] >= 20.0
    assert payload["diversity"]["translation_span_m"] > 0.0
    assert payload["method_disagreement"]["translation_m"] < 1e-6
    assert payload["method_disagreement"]["rotation_deg"] < 1e-5
    for method in payload["methods"].values():
        assert method["transform"] == "base_T_external_camera"
        assert method["inverse_transform"] == "external_camera_T_base"
        assert np.allclose(method["matrix"], truth_base_T_camera, atol=1e-6)
        assert np.allclose(
            np.asarray(method["matrix"]) @ np.asarray(method["inverse_matrix"]),
            np.eye(4),
            atol=1e-12,
        )
        assert np.allclose(method["tcp_T_board"], truth_tcp_T_board, atol=1e-6)
        assert len(method["residuals"]) == 20


def test_write_result_rejects_incomplete_per_sample_evidence():
    """Artifact cardinalities must stay aligned with the calibrated sample pairs."""
    truth_base_T_camera = random_transform(seed=29)
    truth_tcp_T_board = random_transform(seed=30)
    base_T_tcp = diverse_transforms(count=20, seed=31)
    external_T_board = [
        invert_transform(truth_base_T_camera) @ tcp @ truth_tcp_T_board
        for tcp in base_T_tcp
    ]
    extrinsics = solve_eye_to_hand(base_T_tcp, external_T_board)

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "calibration_result.json"
        common_arguments = {
            "camera_matrix": np.eye(3),
            "distortion": np.zeros(5),
            "image_size": (640, 480),
            "rms_reprojection_error": 0.0,
            "extrinsics": extrinsics,
            "result_transform": "base_T_external_camera",
            "base_T_tcp": base_T_tcp,
            "session_metadata": {"mode": "eye-to-hand", "camera": "external"},
        }
        raises_value_error(
            lambda: write_result(
                path,
                per_image_reprojection_errors=[0.0] * 19,
                **common_arguments,
            ),
            "per-image",
        )
        extrinsics["park"].residuals.pop()
        raises_value_error(
            lambda: write_result(
                path,
                per_image_reprojection_errors=[0.0] * 20,
                **common_arguments,
            ),
            "residual",
        )


def test_write_result_serializes_eye_in_hand_forward_and_inverse():
    """Treating mounted-camera matrices as external result records breaks serialization."""
    truth_tcp_T_camera = random_transform(seed=22)
    base_T_board = random_transform(seed=23)
    base_T_tcp = diverse_transforms(count=20, seed=24)
    camera_T_board = [
        invert_transform(truth_tcp_T_camera) @ invert_transform(tcp) @ base_T_board
        for tcp in base_T_tcp
    ]
    extrinsics = solve_eye_in_hand(base_T_tcp, camera_T_board)

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "calibration_result.json"
        write_result(
            path,
            camera_matrix=np.eye(3),
            distortion=np.zeros(5),
            image_size=(640, 480),
            rms_reprojection_error=0.0,
            per_image_reprojection_errors=[0.0] * 20,
            extrinsics=extrinsics,
            result_transform="tcp_T_d435i",
            base_T_tcp=base_T_tcp,
            session_metadata={"mode": "eye-in-hand", "camera": "d435i"},
        )
        payload = json.loads(path.read_text(encoding="utf-8"))

    for method in payload["methods"].values():
        assert method["transform"] == "tcp_T_d435i"
        assert method["inverse_transform"] == "d435i_T_tcp"
        assert np.allclose(method["matrix"], truth_tcp_T_camera, atol=1e-6)
        assert np.allclose(
            np.asarray(method["matrix"]) @ np.asarray(method["inverse_matrix"]),
            np.eye(4),
            atol=1e-12,
        )
        assert method["residuals"] == []
        assert "tcp_T_board" not in method


def test_solver_stays_offline_and_rejects_mixed_dimensions():
    """Networked capture and mixed image sizes are invalid in this offline solver."""
    assert "connect(" not in inspect.getsource(solve_calibration).lower()
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory) / "session"
        completed_session(root)
        manifest_path = root / "session.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["image_size"] = [320, 240]
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        raises_value_error(lambda: load_completed_session(root), "image dimensions")


def main():
    test_solver_cli_writes_default_result_for_completed_external_session()
    test_solver_cli_honors_an_explicit_output_path()
    test_solver_cli_returns_nonzero_when_quality_gate_rejects_session()
    test_intrinsic_calibration_on_synthetic_projections()
    test_load_completed_session_reads_task_one_layout()
    test_load_completed_session_rejects_incomplete_or_invalid_sessions()
    test_board_pose_estimation_recovers_camera_from_board_transform()
    test_eye_in_hand_recovers_tcp_from_camera_for_park_and_horaud()
    test_eye_to_hand_recovers_fixed_camera_for_park_and_horaud()
    test_extrinsic_solvers_reject_fewer_than_fifteen_samples()
    test_extrinsic_solvers_reject_under_twenty_degrees_rotation_span()
    test_extrinsic_solvers_reject_mismatched_pose_counts()
    test_extrinsic_solvers_reject_degenerate_open_cv_solution()
    test_write_result_serializes_complete_external_calibration()
    test_write_result_rejects_incomplete_per_sample_evidence()
    test_write_result_serializes_eye_in_hand_forward_and_inverse()
    test_solver_stays_offline_and_rejects_mixed_dimensions()
    print("PASS offline checkerboard calibration contracts")


if __name__ == "__main__":
    main()
