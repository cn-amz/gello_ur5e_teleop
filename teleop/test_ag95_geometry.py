"""Regression tests for the isolated AG95 geometry inspection scene."""

import numpy as np


def test_default_mount_is_identity_and_pinch_is_tip_midpoint():
    from teleop.ag95_geometry import DEFAULT_FLANGE_T_AG95_BASE, midpoint

    assert np.allclose(DEFAULT_FLANGE_T_AG95_BASE, np.eye(4))
    assert np.allclose(
        midpoint(np.array([0.02, 0.0, 0.2]), np.array([-0.02, 0.0, 0.2])),
        np.array([0.0, 0.0, 0.2]),
    )
