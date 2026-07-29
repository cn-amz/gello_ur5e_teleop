"""Shared calibrated wrist mounts for every MuJoCo simulation entry point."""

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

LEGACY_D435I_BODY_T_SITE = np.array([
    [1.0, 0.0, 0.0, 0.04],
    [0.0, -1.0, 0.0, 0.0],
    [0.0, 0.0, -1.0, 0.0],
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
