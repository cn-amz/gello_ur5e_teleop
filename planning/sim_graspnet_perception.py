"""Run the first MuJoCo RGB-D -> GraspNet -> NMS perception loop.

This entry point intentionally stops after candidate generation.  It creates
no robot command, so it is the safe place to verify depth scale, camera frame,
banana mask and grasp orientation before adding Pinocchio or OMPL.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from planning.graspnet_runtime import (
    GraspNetRuntime,
    nms_grasp_candidates,
    point_cloud_from_depth,
)
from planning.pick_place_env import PickPlaceEnv


DEFAULT_OUTPUT_DIR = Path("/tmp/gello_graspnet_sim")

CAMERA_MODEL_NAMES = {
    "wrist": "d435i_rgb_camera",
    "external": "external_rgb_camera",
    "overview": "scene_overview",
}


def camera_intrinsic_from_mujoco(env: PickPlaceEnv, camera: str, width: int, height: int) -> np.ndarray:
    """Return the OpenCV-style intrinsic matrix for a MuJoCo render camera."""
    camera_id = env.model.camera(CAMERA_MODEL_NAMES[camera]).id
    fovy_rad = np.deg2rad(float(env.model.cam_fovy[camera_id]))
    fy = 0.5 * height / np.tan(0.5 * fovy_rad)
    # MuJoCo cameras use square pixels; the horizontal FOV follows the aspect ratio.
    fx = fy
    return np.array(
        [[fx, 0.0, (width - 1) * 0.5], [0.0, fy, (height - 1) * 0.5], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )


def world_T_opencv_from_mujoco_camera_pose(
    camera_position_world: np.ndarray, camera_xmat_world: np.ndarray
) -> np.ndarray:
    """Build ``world_T_opencv_camera`` from MuJoCo camera pose data.

    MuJoCo camera coordinates are right/up/back whereas the depth
    back-projection and GraspNet use OpenCV right/down/forward.  The fixed
    ``diag(1, -1, -1)`` basis change is therefore required before using a
    wrist-camera grasp position as a world-frame planning target.
    """
    position = np.asarray(camera_position_world, dtype=np.float64)
    rotation = np.asarray(camera_xmat_world, dtype=np.float64).reshape(3, 3)
    if position.shape != (3,):
        raise ValueError("camera_position_world must have shape (3,)")
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation @ np.diag([1.0, -1.0, -1.0])
    transform[:3, 3] = position
    return transform


def world_T_opencv_camera(env: PickPlaceEnv, camera: str) -> np.ndarray:
    """Return the current optical-camera-to-world transform for a MuJoCo camera."""
    camera_id = env.model.camera(CAMERA_MODEL_NAMES[camera]).id
    return world_T_opencv_from_mujoco_camera_pose(
        env.data.cam_xpos[camera_id], env.data.cam_xmat[camera_id]
    )


def transform_grasp_candidates(
    candidates: np.ndarray, target_T_camera: np.ndarray
) -> np.ndarray:
    """Express 17-D GraspNet candidates in another rigid coordinate frame."""
    source = np.asarray(candidates, dtype=np.float32)
    transform = np.asarray(target_T_camera, dtype=np.float64)
    if source.ndim != 2 or source.shape[1] != 17:
        raise ValueError("candidates must have shape (N, 17)")
    if transform.shape != (4, 4):
        raise ValueError("target_T_camera must have shape (4, 4)")
    converted = source.copy()
    converted[:, 13:16] = (
        source[:, 13:16] @ transform[:3, :3].T + transform[:3, 3]
    )
    rotations = source[:, 4:13].reshape(-1, 3, 3)
    converted[:, 4:13] = (transform[:3, :3] @ rotations).reshape(-1, 9)
    return converted


def _rgb_to_hsv(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorised RGB-to-HSV conversion with all components in [0, 1]."""
    colour = np.asarray(rgb, dtype=np.float32) / 255.0
    maximum = colour.max(axis=-1)
    minimum = colour.min(axis=-1)
    delta = maximum - minimum
    saturation = np.divide(delta, maximum, out=np.zeros_like(delta), where=maximum > 1e-6)
    hue = np.zeros_like(maximum)
    nonzero = delta > 1e-6
    red = nonzero & (colour[..., 0] == maximum)
    green = nonzero & (colour[..., 1] == maximum)
    blue = nonzero & (colour[..., 2] == maximum)
    hue[red] = ((colour[..., 1][red] - colour[..., 2][red]) / delta[red]) % 6.0
    hue[green] = (colour[..., 2][green] - colour[..., 0][green]) / delta[green] + 2.0
    hue[blue] = (colour[..., 0][blue] - colour[..., 1][blue]) / delta[blue] + 4.0
    return hue / 6.0, saturation, maximum


def banana_mask_from_rgb(rgb: np.ndarray) -> np.ndarray:
    """Initial simulation-only yellow banana segmenter; replace with a learned model later."""
    hue, saturation, value = _rgb_to_hsv(rgb)
    # Banana material has hue ~0.13; table brown is below this interval.
    return (hue >= 0.10) & (hue <= 0.19) & (saturation >= 0.35) & (value >= 0.25)


def _save_preview(output_dir: Path, rgb: np.ndarray, mask: np.ndarray) -> None:
    from PIL import Image

    preview = np.asarray(rgb).copy()
    preview[mask] = np.array([0, 255, 0], dtype=np.uint8)
    Image.fromarray(preview).save(output_dir / "banana_mask_preview.png")
    Image.fromarray(rgb).save(output_dir / "rgb.png")


def banana_principal_axis_endpoints(
    banana_cloud: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return a PCA axis and two *non-semantic* visible-cloud endpoints."""
    points = np.asarray(banana_cloud, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 3:
        raise ValueError("banana_cloud must have at least three XYZ points")
    centre = points.mean(axis=0)
    _, _, right_vectors = np.linalg.svd(points - centre, full_matrices=False)
    axis = right_vectors[0]
    # SVD has a sign ambiguity. Fix it only so A/B stay stable between runs.
    first_nonzero = np.flatnonzero(np.abs(axis) > 1e-6)
    if len(first_nonzero) and axis[first_nonzero[0]] < 0.0:
        axis = -axis
    projection = (points - centre) @ axis
    return axis.astype(np.float32), points[np.argmin(projection)], points[np.argmax(projection)]


def _visualize_candidates(
    scene_cloud: np.ndarray,
    banana_cloud: np.ndarray,
    candidates: np.ndarray,
    *,
    max_candidates: int,
) -> None:
    """Open3D inspection view for scene context, visible banana and grasps."""
    import open3d as o3d

    scene = o3d.geometry.PointCloud()
    scene.points = o3d.utility.Vector3dVector(scene_cloud)
    scene.paint_uniform_color([0.42, 0.42, 0.42])
    banana = o3d.geometry.PointCloud()
    banana.points = o3d.utility.Vector3dVector(banana_cloud)
    banana.paint_uniform_color([0.96, 0.76, 0.03])
    geometries = [scene, banana]

    _, endpoint_a, endpoint_b = banana_principal_axis_endpoints(banana_cloud)
    axis_line = o3d.geometry.LineSet(
        points=o3d.utility.Vector3dVector([endpoint_a, endpoint_b]),
        lines=o3d.utility.Vector2iVector([[0, 1]]),
    )
    axis_line.colors = o3d.utility.Vector3dVector([[0.2, 0.95, 0.2]])
    geometries.append(axis_line)
    for point, colour in ((endpoint_a, [1.0, 0.1, 0.1]), (endpoint_b, [0.1, 0.25, 1.0])):
        marker = o3d.geometry.TriangleMesh.create_sphere(radius=0.012)
        marker.translate(point)
        marker.paint_uniform_color(colour)
        geometries.append(marker)

    for candidate in candidates[:max_candidates]:
        transform = np.eye(4)
        transform[:3, :3] = candidate[4:13].reshape(3, 3)
        transform[:3, 3] = candidate[13:16]
        frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.025)
        frame.transform(transform)
        geometries.append(frame)
    o3d.visualization.draw_geometries(
        geometries,
        window_name="GraspNet: grey scene, yellow banana, green PCA, red/blue A/B",
    )


def filter_candidates_near_banana(
    candidates: np.ndarray, banana_cloud: np.ndarray, max_distance_m: float
) -> np.ndarray:
    """Keep scene-level candidates whose grasp centre is near banana points."""
    if max_distance_m <= 0.0:
        raise ValueError("max_distance_m must be positive")
    if len(candidates) == 0 or len(banana_cloud) == 0:
        return np.empty((0, 17), dtype=np.float32)
    centres = candidates[:, 13:16]
    try:
        from scipy.spatial import cKDTree

        distances, _ = cKDTree(banana_cloud).query(centres, k=1)
    except ImportError:  # allows MuJoCo-only diagnostics without the GraspNet env
        distances = np.empty(len(centres), dtype=np.float32)
        for start in range(0, len(centres), 512):
            chunk = centres[start:start + 512]
            distances[start:start + len(chunk)] = np.sqrt(
                np.min(np.sum((chunk[:, None, :] - banana_cloud[None, :, :]) ** 2, axis=-1), axis=1)
            )
    return candidates[distances <= max_distance_m]


def run(args: argparse.Namespace) -> None:
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    env = PickPlaceEnv(domain_randomization=args.domain_randomization)
    try:
        env.reset(seed=args.seed)
        rendered = env.render_camera(
            args.camera, include_depth=True, width=args.width, height=args.height
        )
        rgb = rendered["rgb"]
        depth_m = rendered["depth_m"]
        mask = banana_mask_from_rgb(rgb)
        if not np.any(mask):
            raise RuntimeError(
                f"no banana pixels detected from {args.camera!r}; "
                "use --camera external for the initial home-pose check, or move the wrist camera first"
            )
        intrinsic = camera_intrinsic_from_mujoco(env, args.camera, args.width, args.height)
        # GraspNet expects a dense *scene* cloud. Banana pixels are deliberately
        # not repeated to 20k: they are used only after inference to select
        # banana-centred grasps from the scene-level candidate set.
        scene_cloud = point_cloud_from_depth(
            depth_m, intrinsic, num_points=args.num_points, seed=args.seed
        )
        banana_cloud = point_cloud_from_depth(
            depth_m, intrinsic, workspace_mask=mask, num_points=None, seed=args.seed
        )
        if not args.no_save:
            _save_preview(output_dir, rgb, mask)
            np.save(output_dir / "depth_m.npy", depth_m)
            np.save(output_dir / "banana_mask.npy", mask)
            np.save(output_dir / "scene_cloud_camera.npy", scene_cloud)
            np.save(output_dir / "banana_cloud_camera.npy", banana_cloud)
        print(
            f"camera={args.camera}; banana_pixels={int(mask.sum())}; "
            f"banana_cloud={banana_cloud.shape}; scene_cloud={scene_cloud.shape}"
        )
        if not args.no_save:
            print(f"saved RGB-D and banana cloud under {output_dir}")

        if args.no_infer:
            return
        runtime = GraspNetRuntime()
        raw_candidates = runtime.load().infer(scene_cloud)
        raw_candidates = raw_candidates[np.argsort(raw_candidates[:, 0])[::-1]]
        nms_candidates = nms_grasp_candidates(raw_candidates)
        nms_candidates = nms_candidates[np.argsort(nms_candidates[:, 0])[::-1]]
        candidates = filter_candidates_near_banana(
            nms_candidates, banana_cloud, args.banana_distance_threshold
        )
        if not args.no_save:
            np.save(output_dir / "grasp_candidates_raw.npy", raw_candidates)
            np.save(output_dir / "grasp_candidates_nms_all.npy", nms_candidates)
            np.save(output_dir / "grasp_candidates_banana.npy", candidates)
        print(
            "candidate_counts: "
            f"raw={len(raw_candidates)}, nms={len(nms_candidates)}, "
            f"banana_near={len(candidates)} "
            f"(threshold={args.banana_distance_threshold:.3f}m)"
        )
        if len(candidates) == 0:
            print(
                "GraspNet produced no banana-near candidates; "
                f"raw={len(raw_candidates)}, increase --banana-distance-threshold if needed"
            )
            return
        top = candidates[0]
        print(
            "top candidate (camera frame): "
            f"score={top[0]:.4f}, width={top[1]:.4f}m, depth={top[3]:.4f}m, "
            f"translation={top[13:16]}"
        )
        if args.visualize:
            _, endpoint_a, endpoint_b = banana_principal_axis_endpoints(banana_cloud)
            print(
                "visible-banana PCA endpoints (camera frame; arbitrary A/B, not stalk/tip): "
                f"A={endpoint_a}, B={endpoint_b}; "
                f"visualizing top {min(len(candidates), args.visualize_top_k)} candidates"
            )
            _visualize_candidates(
                scene_cloud, banana_cloud, candidates, max_candidates=args.visualize_top_k
            )
    finally:
        env.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", choices=("wrist", "external", "overview"), default="external")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=960)
    parser.add_argument("--num-points", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--domain-randomization", action="store_true")
    parser.add_argument("--banana-distance-threshold", type=float, default=0.080)
    parser.add_argument("--visualize", action="store_true", help="open an Open3D candidate-frame viewer")
    parser.add_argument(
        "--visualize-top-k",
        type=int,
        default=50,
        help="maximum banana-near candidates shown in the Open3D viewer",
    )
    parser.add_argument("--no-infer", action="store_true", help="render and segment only; do not load GraspNet")
    parser.add_argument("--no-save", action="store_true", help="do not write RGB-D, masks or candidates")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
