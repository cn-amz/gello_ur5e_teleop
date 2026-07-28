"""Interactive wrist-D435i ↔ fixed-UVC Charuco calibration.

Usage (after pyrealsense2 is installed):
    python calibration/charuco_stereo.py --output calibration/wrist_to_external.yml

Print an OpenCV Charuco board, hold it visible to both cameras, and press
SPACE 20-40 times across the usable workspace.  ESC writes no calibration.
The resulting transform maps D435i RGB-camera coordinates to the external
RGB-camera coordinates.
"""

import argparse
from pathlib import Path
import sys
import time

import cv2
import numpy as np

# ``python calibration/charuco_stereo.py`` puts calibration/, rather than the
# repository root, on sys.path.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from data_collection.external_camera import DEFAULT_EXTERNAL_CAMERA


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--external-device", default=DEFAULT_EXTERNAL_CAMERA)
    parser.add_argument("--output", default="calibration/wrist_to_external.yml")
    parser.add_argument("--squares-x", type=int, default=7)
    parser.add_argument("--squares-y", type=int, default=5)
    parser.add_argument("--square-mm", type=float, default=30.0)
    parser.add_argument("--marker-mm", type=float, default=22.0)
    parser.add_argument("--min-pairs", type=int, default=20)
    return parser.parse_args()


def make_board(args):
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    return cv2.aruco.CharucoBoard((args.squares_x, args.squares_y),
                                   args.square_mm / 1000.0,
                                   args.marker_mm / 1000.0, dictionary)


def corners(image, detector):
    """Detect Charuco corners using the OpenCV 4.13 detector API."""
    charuco_corners, charuco_ids, _, _ = detector.detect(image)
    if charuco_ids is None or len(charuco_ids) < 8:
        return None, None
    return charuco_corners, charuco_ids


def camera_matrix_from_rs(profile):
    intrinsics = profile.as_video_stream_profile().get_intrinsics()
    matrix = np.array([[intrinsics.fx, 0.0, intrinsics.ppx],
                       [0.0, intrinsics.fy, intrinsics.ppy],
                       [0.0, 0.0, 1.0]], dtype=np.float64)
    return matrix, np.asarray(intrinsics.coeffs, dtype=np.float64)


def main():
    args = parse_args()
    try:
        import pyrealsense2 as rs
    except ImportError as exc:
        raise SystemExit("pyrealsense2 is not installed in smolvla_ur5e") from exc

    board = make_board(args)
    detector = cv2.aruco.CharucoDetector(board)
    pipeline, cfg = rs.pipeline(), rs.config()
    cfg.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 30)
    profile = pipeline.start(cfg)
    wrist_matrix, wrist_dist = camera_matrix_from_rs(profile.get_stream(rs.stream.color))
    ext = cv2.VideoCapture(args.external_device, cv2.CAP_V4L2)
    if not ext.isOpened():
        pipeline.stop()
        raise SystemExit(f"cannot open external camera: {args.external_device}")

    wrist_corners, wrist_ids, ext_corners, ext_ids = [], [], [], []
    print("SPACE capture a valid pair; ENTER calibrate; ESC cancel")
    try:
        while True:
            frames = pipeline.wait_for_frames(1000)
            wrist = np.asanyarray(frames.get_color_frame().get_data())
            ok, external_bgr = ext.read()
            if not ok:
                print("external camera frame failed")
                continue
            external = cv2.cvtColor(external_bgr, cv2.COLOR_BGR2RGB)
            wc, wi = corners(wrist, detector)
            ec, ei = corners(external, detector)
            preview = np.hstack((cv2.cvtColor(wrist, cv2.COLOR_RGB2BGR), external_bgr))
            valid = wc is not None and ec is not None
            cv2.putText(preview, f"pairs={len(wrist_corners)} valid={valid}",
                        (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 255, 0) if valid else (0, 0, 255), 2)
            cv2.imshow("D435i wrist (left) / external (right)", preview)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                return 1
            if key == 32 and valid:
                wrist_corners.append(wc); wrist_ids.append(wi)
                ext_corners.append(ec); ext_ids.append(ei)
                print(f"captured pair {len(wrist_corners)} @ {time.time():.3f}")
            if key in (10, 13):
                if len(wrist_corners) < args.min_pairs:
                    print(f"need at least {args.min_pairs} valid pairs")
                    continue
                break
    finally:
        pipeline.stop(); ext.release(); cv2.destroyAllWindows()

    image_size = (external.shape[1], external.shape[0])
    board_corners = board.getChessboardCorners()
    ext_object_points = [board_corners[ids.flatten()].astype(np.float32)
                         for ids in ext_ids]
    _, ext_matrix, ext_dist, _, _ = cv2.calibrateCamera(
        ext_object_points, ext_corners, image_size, None, None)
    object_points, wrist_points, ext_points = [], [], []
    for wc, wi, ec, ei in zip(wrist_corners, wrist_ids, ext_corners, ext_ids):
        common = sorted(set(wi.flatten()) & set(ei.flatten()))
        if len(common) < 6:
            continue
        objects = board_corners[common].astype(np.float32)
        wi_map = {int(i): p for p, i in zip(wc, wi.flatten())}
        ei_map = {int(i): p for p, i in zip(ec, ei.flatten())}
        object_points.append(objects)
        wrist_points.append(np.array([wi_map[i] for i in common], dtype=np.float32))
        ext_points.append(np.array([ei_map[i] for i in common], dtype=np.float32))
    rms, _, _, _, _, rotation, translation, _, _ = cv2.stereoCalibrate(
        object_points, wrist_points, ext_points, wrist_matrix, wrist_dist,
        ext_matrix, ext_dist, (640, 480), flags=cv2.CALIB_FIX_INTRINSIC)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fs = cv2.FileStorage(str(output), cv2.FILE_STORAGE_WRITE)
    fs.write("rms_reprojection_error_px", rms)
    fs.write("wrist_camera_matrix", wrist_matrix); fs.write("wrist_distortion", wrist_dist)
    fs.write("external_camera_matrix", ext_matrix); fs.write("external_distortion", ext_dist)
    fs.write("R_external_from_wrist", rotation); fs.write("t_external_from_wrist_m", translation)
    fs.write("external_device", args.external_device); fs.release()
    print(f"saved {output}; stereo RMS={rms:.3f}px")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
