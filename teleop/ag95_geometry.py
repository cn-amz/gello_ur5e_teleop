"""Coordinate helpers for the AG95 geometry-only MuJoCo scene.

The transform is intentionally identity: it is a visual default, not a
measurement of the physical AG95 mounting bracket.
"""

import numpy as np


DEFAULT_FLANGE_T_AG95_BASE = np.eye(4)


def midpoint(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Return the midpoint between two points in the same coordinate frame."""
    return (np.asarray(left, dtype=float) + np.asarray(right, dtype=float)) / 2.0


def relative_translation(reference_rotation: np.ndarray,
                         reference_position: np.ndarray,
                         target_position: np.ndarray) -> np.ndarray:
    """Express ``target_position`` in the reference frame."""
    return np.asarray(reference_rotation, dtype=float).T @ (
        np.asarray(target_position, dtype=float) - np.asarray(reference_position, dtype=float)
    )
