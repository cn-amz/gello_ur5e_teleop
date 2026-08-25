"""Physical AG95 contact-reference helpers for the fruit planning scene.

The XML keeps ``gripper_pinch`` for compatibility with existing planners and
SmolVLA tooling.  Unlike the previous static approximation, its value is
synchronised to the midpoint of the two moving vendor collision pads.
"""

from __future__ import annotations

import mujoco
import numpy as np


AG95_LEFT_PAD_GEOM = "ag95_left_pad_collision"
AG95_RIGHT_PAD_GEOM = "ag95_right_pad_collision"
AG95_BASE_BODY = "ag95_base_link"
AG95_REFERENCE_SITES = ("ag95_pinch", "gripper_pinch")


def contact_points(model: mujoco.MjModel, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
    """Return the world centres of the two vendor fingertip contact surfaces."""
    return (
        data.site("ag95_left_tip").xpos.copy(),
        data.site("ag95_right_tip").xpos.copy(),
    )


def pinch_position(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """Return the world midpoint between the two moving pad contact centres."""
    left, right = contact_points(model, data)
    return (left + right) * 0.5


def jaw_gap(model: mujoco.MjModel, data: mujoco.MjData) -> float:
    """Return pad-centre separation in metres (a reproducible aperture proxy)."""
    left, right = contact_points(model, data)
    return float(np.linalg.norm(left - right))


def tool_rotation(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """Return a right-handed tool frame based on the current physical pads.

    +X points from the right pad to the left pad (jaw opening), +Z points from
    the gripper base toward the pad midpoint (tool-forward), and +Y completes
    the frame.  This removes the former hard-coded AG95 axis assumption.
    """
    left, right = contact_points(model, data)
    midpoint = (left + right) * 0.5
    x_axis = left - right
    x_axis /= np.linalg.norm(x_axis)
    left_pad_z = data.body("ag95_left_finger_pad").xmat.reshape(3, 3)[:, 2]
    right_pad_z = data.body("ag95_right_finger_pad").xmat.reshape(3, 3)[:, 2]
    z_axis = left_pad_z + right_pad_z
    z_axis -= x_axis * np.dot(x_axis, z_axis)
    z_axis /= np.linalg.norm(z_axis)
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= np.linalg.norm(y_axis)
    z_axis = np.cross(x_axis, y_axis)
    return np.column_stack((x_axis, y_axis, z_axis))


def pad_midpoint_local(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """Express the current physical pad midpoint in the AG95 base frame."""
    midpoint = pinch_position(model, data)
    base = data.body(AG95_BASE_BODY)
    return base.xmat.reshape(3, 3).T @ (midpoint - base.xpos)


def tool_frame_in_base(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """Return the current physical pad-derived tool frame in AG95-base axes."""
    base = data.body(AG95_BASE_BODY)
    return base.xmat.reshape(3, 3).T @ tool_rotation(model, data)


def sync_reference_sites(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """Synchronise compatibility TCP sites to the physical pad midpoint.

    The two sites are parented to the rigid base in XML, so MuJoCo cannot
    express their midpoint with a static ``pos`` while the four-bar linkage
    moves.  Updating the base-local value is deterministic and affects only
    visual/TCP reference sites; it never moves a body, geom, or object.
    Call ``mj_forward`` afterwards if the updated site pose must be rendered
    immediately.  The physical midpoint returned by this function is already
    valid before that forward pass.
    """
    midpoint = pinch_position(model, data)
    local = pad_midpoint_local(model, data)
    for name in AG95_REFERENCE_SITES:
        model.site_pos[model.site(name).id] = local
    return midpoint
