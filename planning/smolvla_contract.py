"""The explicit 7-D joint-space contract shared with SmolVLA.

SmolVLA consumes ``[q0, q1, q2, q3, q4, q5, gripper_closedness]`` and
returns a 50-step chunk with that exact shape.  The planner and residual RL
therefore use the same representation at their boundary; they do not pass an
end-effector XYZ action to the model.
"""

import numpy as np


ARM_DOF = 6
STATE_DIM = 7
ACTION_DIM = 7
GRIPPER_INDEX = 6
MAX_JOINT_RESIDUAL_RAD = 0.08
MAX_GRIPPER_RESIDUAL = 0.25

STATE_NAMES = (
    "shoulder_pan", "shoulder_lift", "elbow",
    "wrist_1", "wrist_2", "wrist_3", "gripper_closedness",
)


def _six_finite(values, label):
    array = np.asarray(values, dtype=np.float32)
    if array.shape != (ARM_DOF,) or not np.all(np.isfinite(array)):
        raise ValueError(f"{label} must contain six finite joint values")
    return array


def _closedness(value, label):
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"{label} must be finite")
    return float(np.clip(value, 0.0, 1.0))


def ctrl_255_to_closedness(gripper_ctrl):
    """Convert the repository-wide 0=open, 255=closed convention to [0, 1]."""
    return _closedness(float(gripper_ctrl) / 255.0, "gripper_ctrl")


def closedness_to_ctrl_255(closedness):
    """Convert a SmolVLA gripper action to the simulator/RealBackend convention."""
    return 255.0 * _closedness(closedness, "gripper_closedness")


def make_state(joint_positions, gripper_closedness):
    """Create the exact float32 `(7,)` state accepted by deployed SmolVLA."""
    return np.concatenate((
        _six_finite(joint_positions, "joint_positions"),
        np.asarray([_closedness(gripper_closedness, "gripper_closedness")], dtype=np.float32),
    ))


def make_action(joint_targets, gripper_closedness):
    """Create one absolute joint-target action in the same `(7,)` layout."""
    return make_state(joint_targets, gripper_closedness)


def split_action(action):
    """Validate an absolute action and return `(joint_targets, closedness)`."""
    array = np.asarray(action, dtype=np.float32)
    if array.shape != (ACTION_DIM,) or not np.all(np.isfinite(array)):
        raise ValueError("SmolVLA action must have shape (7,) and finite values")
    return _six_finite(array[:ARM_DOF], "joint_targets"), _closedness(
        array[GRIPPER_INDEX], "gripper_closedness"
    )


def add_bounded_residual(reference_action, residual_action):
    """Turn a 7-D RL residual into a safe, absolute SmolVLA-format action.

    Residual entries 0..5 are radians and entry 6 is gripper closedness.  The
    small bounds are intentionally independent from the real-hardware
    ``SafetyFilter``; that filter remains mandatory at physical dispatch.
    """
    q_ref, g_ref = split_action(reference_action)
    residual = np.asarray(residual_action, dtype=np.float32)
    if residual.shape != (ACTION_DIM,) or not np.all(np.isfinite(residual)):
        raise ValueError("residual action must have shape (7,) and finite values")
    q = q_ref + np.clip(residual[:ARM_DOF], -MAX_JOINT_RESIDUAL_RAD,
                        MAX_JOINT_RESIDUAL_RAD)
    g = g_ref + float(np.clip(residual[GRIPPER_INDEX], -MAX_GRIPPER_RESIDUAL,
                              MAX_GRIPPER_RESIDUAL))
    return make_action(q, g)
