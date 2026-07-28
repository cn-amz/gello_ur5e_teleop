"""Read-only Charuco hand-eye calibration for the UR5e camera system.

This replaces ordinary stereo calibration: the wrist D435i moves with the
robot while the external camera is fixed, so their relative pose is *not*
constant.  Calibrate them independently against the UR5e TCP/base frames:

1. ``wrist``: fix the Charuco board in the workspace; move the wrist camera
   through diverse poses. Output is ``T_tcp_from_d435i``.
2. ``external``: rigidly attach the Charuco board to the TCP; move the robot
   through diverse poses while the fixed camera observes it. Output is
   ``T_base_from_external``.

The script only opens RTDEReceiveInterface and cameras. It never sends an arm
or gripper command. Capture only while the robot is stationary; SPACE stores
one image/RTDE-pose pair, ENTER solves, ESC discards.
"""

import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from data_collection.external_camera import DEFAULT_EXTERNAL_CAMERA


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("wrist", "external"))
    parser.add_argument("--robot-ip", default="192.168.1.10")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--capture-dir", type=Path, default=None)
    parser.add_argument("--external-device", default=DEFAULT_EXTERNAL_CAMERA)
    parser.add_argument("--squares-x", type=int, default=7)
    parser.add_argument("--squares-y", type=int, default=5)
    parser.add_argument("--square-mm", type=float, default=30.0)
    parser.add_argument("--marker-mm", type=float, default=22.0)
    parser.add_argument("--minimum-samples", type=int, default=15)
    return parser.parse_args()


def make_board(args):
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    board = cv2.aruco.CharucoBoard((args.squares_x, args.squares_y),
                                   args.square_mm / 1000.0,
                                   args.marker_mm / 1000.0, dictionary)
    return board, cv2.aruco.CharucoDetector(board)


def detect_target_pose(rgb, board, detector, camera_matrix, distortion):
    corners, ids, _, _ = detector.detect(rgb)
    if ids is None or len(ids) < 8:
        return None
    object_points = board.getChessboardCorners()[ids.flatten()].astype(np.float32)
    ok, rvec, tvec = cv2.solvePnP(object_points, corners, camera_matrix, distortion)
    if not ok:
        return None
    rotation, _ = cv2.Rodrigues(rvec)
    return rotation, tvec.reshape(3), corners, ids


def matrix_from_rtde_pose(pose):
    rotation, _ = cv2.Rodrigues(np.asarray(pose[3:], dtype=np.float64))
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = np.asarray(pose[:3], dtype=np.float64)
    return transform


def invert(transform):
    out = np.eye(4)
    out[:3, :3] = transform[:3, :3].T
    out[:3, 3] = -out[:3, :3] @ transform[:3, 3]
    return out


def diversity_report(poses):
    if len(poses) < 2:
        return {"translation_span_m": 0.0, "rotation_span_deg": 0.0}
    translations = np.array([p[:3, 3] for p in poses])
    max_translation = max(np.linalg.norm(a - b) for a in translations for b in translations)
    rotations = [p[:3, :3] for p in poses]
    max_angle = 0.0
    for a in rotations:
        for b in rotations:
            angle = np.degrees(np.arccos(np.clip((np.trace(a.T @ b) - 1.0) / 2.0, -1, 1)))
            max_angle = max(max_angle, float(angle))
    return {"translation_span_m": float(max_translation), "rotation_span_deg": max_angle}


def solve_handeye(mode, tcp_poses, target_to_camera):
    # OpenCV expects gripper->base (base T tcp) and target->camera (cam T target).
    gripper_to_base = tcp_poses if mode == "wrist" else [invert(p) for p in tcp_poses]
    methods = {
        "tsai": cv2.CALIB_HAND_EYE_TSAI,
        "park": cv2.CALIB_HAND_EYE_PARK,
        "horaud": cv2.CALIB_HAND_EYE_HORAUD,
        "andreff": cv2.CALIB_HAND_EYE_ANDREFF,
        "daniilidis": cv2.CALIB_HAND_EYE_DANIILIDIS,
    }
    results = {}
    for name, method in methods.items():
        rotation, translation = cv2.calibrateHandEye(
            [p[:3, :3] for p in gripper_to_base], [p[:3, 3] for p in gripper_to_base],
            [p[:3, :3] for p in target_to_camera], [p[:3, 3] for p in target_to_camera],
            method=method)
        transform = np.eye(4)
        transform[:3, :3], transform[:3, 3] = rotation, translation.reshape(3)
        results[name] = transform
    reference = results["park"]
    spread_m = max(float(np.linalg.norm(t[:3, 3] - reference[:3, 3]))
                   for t in results.values())
    return results, spread_m


def start_source(args):
    if args.mode == "wrist":
        import pyrealsense2 as rs
        pipeline, cfg = rs.pipeline(), rs.config()
        cfg.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 30)
        profile = pipeline.start(cfg)
        intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        matrix = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]], dtype=float)
        distortion = np.asarray(intr.coeffs, dtype=float)
        return pipeline, matrix, distortion, lambda: np.asanyarray(
            pipeline.wait_for_frames(1000).get_color_frame().get_data())
    cap = cv2.VideoCapture(args.external_device, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise ConnectionError(f"cannot open external camera {args.external_device}")
    # Intrinsics are jointly fitted from collected Charuco images below.
    return cap, None, None, lambda: (lambda ok, bgr: cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                                      if ok else None)(*cap.read())


def main():
    args = parse_args()
    try:
        import rtde_receive
    except ImportError as exc:
        raise SystemExit("ur_rtde is required; activate smolvla_ur5e") from exc
    board, detector = make_board(args)
    capture_dir = args.capture_dir or args.output.with_suffix("").parent / (args.mode + "_captures")
    capture_dir.mkdir(parents=True, exist_ok=True)
    source, camera_matrix, distortion, read_frame = start_source(args)
    receiver = rtde_receive.RTDEReceiveInterface(args.robot_ip, 50.0)
    tcp_poses, target_to_camera, external_observations = [], [], []
    latest = None
    try:
        print("SPACE capture stationary pose; ENTER solve; ESC discard")
        while True:
            rgb = read_frame()
            if rgb is None:
                continue
            if args.mode == "external" and camera_matrix is None:
                # Detection before intrinsic fit uses a provisional pinhole model;
                # captures are re-estimated after calibration below.
                h, w = rgb.shape[:2]
                provisional = np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1]], dtype=float)
                latest = detect_target_pose(rgb, board, detector, provisional, np.zeros(5))
            else:
                latest = detect_target_pose(rgb, board, detector, camera_matrix, distortion)
            preview = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            cv2.putText(preview, f"{args.mode}: samples={len(tcp_poses)} valid={latest is not None}",
                        (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.75,
                        (0, 255, 0) if latest else (0, 0, 255), 2)
            cv2.imshow("UR5e camera hand-eye", preview)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                return 1
            if key == 32 and latest is not None:
                index = len(tcp_poses)
                path = capture_dir / f"{index:03d}.png"
                cv2.imwrite(str(path), preview)
                tcp_poses.append(matrix_from_rtde_pose(receiver.getActualTCPPose()))
                target_to_camera.append(np.block([[latest[0], latest[1].reshape(3, 1)], [np.zeros((1, 3)), np.ones((1, 1))]]))
                external_observations.append((latest[2], latest[3], rgb))
                print(f"captured {index + 1}")
            if key in (10, 13):
                if len(tcp_poses) < args.minimum_samples:
                    print(f"need {args.minimum_samples} samples")
                    continue
                break
    finally:
        receiver.disconnect()
        source.stop() if args.mode == "wrist" else source.release()
        cv2.destroyAllWindows()

    if args.mode == "external":
        object_points = [board.getChessboardCorners()[ids.flatten()].astype(np.float32)
                         for _, ids, _ in external_observations]
        image_points = [corners for corners, _, _ in external_observations]
        image_size = external_observations[0][2].shape[1::-1]
        _, camera_matrix, distortion, _, _ = cv2.calibrateCamera(object_points, image_points,
                                                                   image_size, None, None)
        # Re-estimate all board poses using the fitted external intrinsics.
        target_to_camera = []
        for _, _, rgb in external_observations:
            result = detect_target_pose(rgb, board, detector, camera_matrix, distortion)
            target_to_camera.append(np.block([[result[0], result[1].reshape(3, 1)],
                                               [np.zeros((1, 3)), np.ones((1, 1))]]))
    diversity = diversity_report(tcp_poses)
    if diversity["rotation_span_deg"] < 20.0:
        raise SystemExit(f"insufficient pose rotation diversity: {diversity}")
    methods, spread_m = solve_handeye(args.mode, tcp_poses, target_to_camera)
    result_name = "T_tcp_from_d435i" if args.mode == "wrist" else "T_base_from_external"
    payload = {"mode": args.mode, "result_transform": result_name,
               "methods": {name: value.tolist() for name, value in methods.items()},
               "recommended": "park", "diversity": diversity,
               "method_translation_spread_m": spread_m,
               "sample_count": len(tcp_poses), "camera_matrix": camera_matrix.tolist(),
               "distortion": distortion.reshape(-1).tolist()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"saved {args.output}; {result_name}; method spread={spread_m * 1000:.1f}mm")


if __name__ == "__main__":
    main()
