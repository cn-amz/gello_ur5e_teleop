"""Shared calibrated camera mounts for every MuJoCo simulation entry point."""

import json
from pathlib import Path

import mujoco
import numpy as np

from teleop.ag95_geometry import DEFAULT_FLANGE_T_AG95_BASE


PARK_FLANGE_T_D435I_OPTICAL = np.array([
    [0.9999260417476584, -0.012135974194023725, 0.0007931993589035402, -0.03375460694331013],
    [0.01213212262935244, 0.9999153927071134, 0.004692443700970245, -0.08626109903526002],
    [-0.0008500796241143471, -0.004682473464143119, 0.9999886758393266, 0.023096297129583995],
    [0.0, 0.0, 0.0, 1.0],
])

# The original MuJoCo site/render frame has the same origin as the RGB
# optical frame but differs by a 180-degree rotation about +Y.  Keeping this
# convention preserves the proven viewer image orientation.
LEGACY_SITE_T_OPENCV = np.array([
    [-1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, -1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
])

# A standalone MuJoCo camera looks along local -Z with local +Y upward,
# whereas an OpenCV optical frame looks along +Z with +Y downward.  This is
# intentionally separate from the legacy wrist-site conversion above: using
# that legacy convention for the external camera rolls its image by 180°.
OPENCV_T_MUJOCO_RENDER_CAMERA = np.array([
    [1.0, 0.0, 0.0, 0.0],
    [0.0, -1.0, 0.0, 0.0],
    [0.0, 0.0, -1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
])

LEGACY_D435I_BODY_T_SITE = np.array([
    [1.0, 0.0, 0.0, 0.04],
    [0.0, -1.0, 0.0, 0.0],
    [0.0, 0.0, -1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
])

# MuJoCo menagerie's ``base`` differs from UR's RTDE ``base_link`` by a 180°
# rotation about Z.  Keep this next to the camera conversion rather than
# letting each offline visualizer rediscover the convention.
MENAGERIE_BASE_T_RTDE_BASE_LINK = np.array([
    [-1.0, 0.0, 0.0, 0.0],
    [0.0, -1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
])


def _matrix_from_pos_quat(position: np.ndarray, quaternion: np.ndarray) -> np.ndarray:
    rotation_flat = np.empty(9)
    mujoco.mju_quat2Mat(rotation_flat, quaternion)
    transform = np.eye(4)
    transform[:3, :3] = rotation_flat.reshape(3, 3)
    transform[:3, 3] = position
    return transform


def _set_body_relative_transform(model: mujoco.MjModel, body_name: str,
                                 parent_body_id: int, transform: np.ndarray) -> None:
    body_id = model.body(body_name).id
    quaternion = np.empty(4)
    mujoco.mju_mat2Quat(quaternion, transform[:3, :3].reshape(-1))
    model.body_parentid[body_id] = parent_body_id
    model.body_pos[body_id] = transform[:3, 3]
    model.body_quat[body_id] = quaternion


def _attachment_in_parent(model: mujoco.MjModel) -> tuple[int, np.ndarray]:
    attachment_id = model.site("attachment_site").id
    return model.site_bodyid[attachment_id], _matrix_from_pos_quat(
        model.site_pos[attachment_id], model.site_quat[attachment_id]
    )


def mount_ag95_at_flange(model: mujoco.MjModel) -> None:
    """Place AG95 at the project flange reference using its configured transform."""
    parent_id, parent_T_flange = _attachment_in_parent(model)
    _set_body_relative_transform(model, "ag95_base_link", parent_id,
                                 parent_T_flange @ DEFAULT_FLANGE_T_AG95_BASE)


def mount_legacy_d435i(model: mujoco.MjModel) -> None:
    """Restore the original verified MuJoCo D435i wrist pose.

    PARK_FLANGE_T_D435I_OPTICAL remains a calibration reference only.  The
    difference between it and d435i_optical_center is the sim-to-real gap.
    """
    body_id = model.body("d435i").id
    model.body_parentid[body_id] = model.body("wrist_3_link").id
    model.body_pos[body_id] = [0.0, 0.13, 0.10]
    model.body_quat[body_id] = [0.0, 0.0, 0.707107, 0.707107]


def mount_d435i_aligned_to_park(model: mujoco.MjModel) -> None:
    """Align the legacy MuJoCo view convention with the Park OpenCV extrinsic."""
    parent_id, parent_T_flange = _attachment_in_parent(model)
    flange_T_legacy_site = PARK_FLANGE_T_D435I_OPTICAL @ np.linalg.inv(
        LEGACY_SITE_T_OPENCV
    )
    parent_T_body = (parent_T_flange @ flange_T_legacy_site
                     @ np.linalg.inv(LEGACY_D435I_BODY_T_SITE))
    _set_body_relative_transform(model, "d435i", parent_id, parent_T_body)


def camera_fovy_from_intrinsics(camera_matrix: np.ndarray,
                                image_size: tuple[int, int] | list[int]) -> float:
    """Return MuJoCo's vertical pinhole FOV from an OpenCV camera matrix."""
    matrix = np.asarray(camera_matrix, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or matrix[1, 1] <= 0.0:
        raise ValueError("camera_matrix must be a finite 3x3 matrix with positive fy")
    if len(image_size) != 2:
        raise ValueError("image_size must contain width and height")
    width, height = (int(value) for value in image_size)
    if width <= 0 or height <= 0:
        raise ValueError("image_size dimensions must be positive")
    return float(np.degrees(2.0 * np.arctan(height / (2.0 * matrix[1, 1]))))


def set_camera_fovy_from_intrinsics(model: mujoco.MjModel, camera_name: str,
                                    camera_matrix: np.ndarray,
                                    image_size: tuple[int, int] | list[int]) -> float:
    """Apply an OpenCV intrinsic calibration to an existing fixed camera."""
    camera_id = model.camera(camera_name).id
    fovy = camera_fovy_from_intrinsics(camera_matrix, image_size)
    model.cam_fovy[camera_id] = fovy
    return fovy


def configure_external_camera_from_calibration(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    calibration_path: str | Path,
    *,
    camera_name: str = "external_rgb_camera",
    base_body: str = "base",
) -> dict[str, object]:
    """Place a fixed MuJoCo camera from a real eye-to-hand calibration.

    ``calibration_path`` must contain the project's validated
    ``base_T_external_camera`` OpenCV transform.  MuJoCo's render convention
    differs from OpenCV by ``OPENCV_T_MUJOCO_RENDER_CAMERA``.  The external
    camera must not reuse the legacy wrist-site conversion, which rolls its
    rendered image by 180 degrees.
    """
    path = Path(calibration_path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        extrinsics = payload["recommended_extrinsics"]
        transform_name = extrinsics["transform"]
        base_T_opencv = np.asarray(extrinsics["matrix"], dtype=np.float64)
        intrinsics = payload["intrinsics"]
        camera_matrix = np.asarray(intrinsics["camera_matrix"], dtype=np.float64)
        image_size = intrinsics["image_size"]
    except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid external camera calibration: {path}") from exc
    if transform_name != "base_T_external_camera":
        raise ValueError(
            "external replay camera requires base_T_external_camera, "
            f"got {transform_name!r}"
        )
    if base_T_opencv.shape != (4, 4) or not np.isfinite(base_T_opencv).all():
        raise ValueError("external camera transform must be a finite 4x4 matrix")

    # ``data.xpos/xmat`` gives the world pose of the menagerie base.  The
    # calibration, however, is expressed in RTDE's base_link frame.
    mujoco.mj_forward(model, data)
    base_id = model.body(base_body).id
    world_T_menagerie_base = np.eye(4)
    world_T_menagerie_base[:3, :3] = data.xmat[base_id].reshape(3, 3)
    world_T_menagerie_base[:3, 3] = data.xpos[base_id]
    world_T_opencv = (
        world_T_menagerie_base
        @ MENAGERIE_BASE_T_RTDE_BASE_LINK
        @ base_T_opencv
    )
    world_T_render_camera = world_T_opencv @ OPENCV_T_MUJOCO_RENDER_CAMERA

    camera_id = model.camera(camera_name).id
    model.cam_pos[camera_id] = world_T_render_camera[:3, 3]
    quaternion = np.empty(4)
    mujoco.mju_mat2Quat(quaternion, world_T_render_camera[:3, :3].reshape(-1))
    model.cam_quat[camera_id] = quaternion
    fovy = set_camera_fovy_from_intrinsics(
        model, camera_name, camera_matrix, image_size
    )
    mujoco.mj_forward(model, data)
    return {
        "calibration_path": str(path),
        "camera_name": camera_name,
        "method": extrinsics.get("method"),
        "fovy_deg": fovy,
        "image_size": [int(value) for value in image_size],
    }
