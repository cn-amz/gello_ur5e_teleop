"""Regression tests for the isolated AG95 geometry inspection scene."""

import numpy as np
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def scene_path() -> Path:
    return PROJECT_ROOT / "scenes" / "scene_ur5e_ag95_d435i.xml"


def test_default_mount_is_identity_and_pinch_is_tip_midpoint():
    from teleop.ag95_geometry import DEFAULT_FLANGE_T_AG95_BASE, midpoint

    assert np.allclose(DEFAULT_FLANGE_T_AG95_BASE, np.eye(4))
    assert np.allclose(
        midpoint(np.array([0.02, 0.0, 0.2]), np.array([-0.02, 0.0, 0.2])),
        np.array([0.0, 0.0, 0.2]),
    )


def test_ag95_scene_loads_and_exposes_reference_sites():
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(scene_path()))
    assert model.body("ag95_base_link").id >= 0
    for name in ("attachment_site", "ag95_left_tip", "ag95_right_tip", "ag95_pinch"):
        assert model.site(name).id >= 0
