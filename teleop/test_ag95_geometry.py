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


def test_default_mount_reports_pinch_relative_to_flange():
    import mujoco
    from teleop.view_ag95_geometry import (
        configure_ag95_default_mount,
        describe_ag95_geometry,
        load_default_ag95_scene,
    )

    model, data = load_default_ag95_scene()
    configure_ag95_default_mount(model)
    mujoco.mj_forward(model, data)
    report = describe_ag95_geometry(model, data)
    assert "attachment_site_T_ag95_pinch" in report
    assert "distance=" in report
    flange_id = model.site("attachment_site").id
    pinch_id = model.site("ag95_pinch").id
    offset = data.site_xmat[flange_id].reshape(3, 3).T @ (
        data.site_xpos[pinch_id] - data.site_xpos[flange_id]
    )
    assert np.allclose(offset, [0.0, 0.0, 0.1841352038125])


def test_operation_guide_documents_ag95_viewer():
    guide = (PROJECT_ROOT / "docs" / "OPERATION.md").read_text(encoding="utf-8")
    assert "python teleop/view_ag95_geometry.py" in guide
    assert "单位变换" in guide


def test_legacy_d435i_optical_site_restores_original_simulation_pose():
    import mujoco
    from teleop.sim_mounts import (
        mount_ag95_at_flange,
        mount_legacy_d435i,
    )

    model = mujoco.MjModel.from_xml_path(str(scene_path()))
    data = mujoco.MjData(model)
    mount_ag95_at_flange(model)
    mount_legacy_d435i(model)
    mujoco.mj_forward(model, data)
    flange_id = model.site("attachment_site").id
    optical_id = model.site("d435i_optical_center").id
    rotation = data.site_xmat[flange_id].reshape(3, 3).T @ data.site_xmat[optical_id].reshape(3, 3)
    translation = data.site_xmat[flange_id].reshape(3, 3).T @ (
        data.site_xpos[optical_id] - data.site_xpos[flange_id]
    )
    measured = np.eye(4)
    measured[:3, :3] = rotation
    measured[:3, 3] = translation
    expected = np.array([
        [-1.0, 0.0, 0.0, -0.04],
        [0.0, 1.0, 0.0, -0.10],
        [0.0, 0.0, -1.0, 0.03],
        [0.0, 0.0, 0.0, 1.0],
    ])
    assert np.allclose(measured, expected, atol=2e-6)


def test_aligned_d435i_matches_park_after_legacy_axis_conversion():
    import mujoco
    from teleop.sim_mounts import (
        LEGACY_SITE_T_OPENCV,
        PARK_FLANGE_T_D435I_OPTICAL,
        mount_ag95_at_flange,
        mount_d435i_aligned_to_park,
    )

    model = mujoco.MjModel.from_xml_path(str(scene_path()))
    data = mujoco.MjData(model)
    mount_ag95_at_flange(model)
    mount_d435i_aligned_to_park(model)
    mujoco.mj_forward(model, data)
    flange_id = model.site("attachment_site").id
    optical_id = model.site("d435i_optical_center").id
    site_transform = np.eye(4)
    site_transform[:3, :3] = (
        data.site_xmat[flange_id].reshape(3, 3).T
        @ data.site_xmat[optical_id].reshape(3, 3)
    )
    site_transform[:3, 3] = data.site_xmat[flange_id].reshape(3, 3).T @ (
        data.site_xpos[optical_id] - data.site_xpos[flange_id]
    )
    assert np.allclose(site_transform @ LEGACY_SITE_T_OPENCV,
                       PARK_FLANGE_T_D435I_OPTICAL, atol=1e-9)


def test_external_camera_uses_recorded_eye_to_hand_calibration():
    import json
    import mujoco
    from teleop.sim_mounts import (
        MENAGERIE_BASE_T_RTDE_BASE_LINK,
        OPENCV_T_MUJOCO_RENDER_CAMERA,
        configure_external_camera_from_calibration,
    )

    calibration_path = PROJECT_ROOT / "calibration" / "external_20260729" / "calibration_result.json"
    payload = json.loads(calibration_path.read_text(encoding="utf-8"))
    base_T_opencv = np.asarray(
        payload["recommended_extrinsics"]["matrix"], dtype=np.float64
    )
    model = mujoco.MjModel.from_xml_path(
        str(PROJECT_ROOT / "scenes" / "scene_desktop_replay.xml")
    )
    model.body_pos[model.body("base").id] = [0.0, 0.0, 0.615]
    data = mujoco.MjData(model)
    report = configure_external_camera_from_calibration(model, data, calibration_path)
    camera_id = model.camera("external_rgb_camera").id
    base_id = model.body("base").id
    expected_world_T_render = np.eye(4)
    expected_world_T_render[:3, :3] = data.xmat[base_id].reshape(3, 3)
    expected_world_T_render[:3, 3] = data.xpos[base_id]
    expected_world_T_render = (
        expected_world_T_render
        @ MENAGERIE_BASE_T_RTDE_BASE_LINK
        @ base_T_opencv
        @ OPENCV_T_MUJOCO_RENDER_CAMERA
    )
    assert report["method"] == "park"
    assert np.allclose(data.cam_xpos[camera_id], expected_world_T_render[:3, 3])
    assert np.allclose(
        data.cam_xmat[camera_id].reshape(3, 3), expected_world_T_render[:3, :3]
    )
    expected_fovy = np.degrees(2.0 * np.arctan(480.0 / (2.0 * 590.3422956499193)))
    assert abs(model.cam_fovy[camera_id] - expected_fovy) < 1e-12


def test_ag95_exposes_existing_gripper_control_api():
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(scene_path()))
    assert model.actuator("gripper_fingers").id >= 0
    assert model.site("gripper_pinch").id >= 0


def test_default_scenes_use_ag95_and_legacy_scenes_keep_2f85():
    import mujoco

    for name in ("scene_ur5e_gripper.xml", "scene_desktop_pick_place.xml"):
        model = mujoco.MjModel.from_xml_path(str(PROJECT_ROOT / "scenes" / name))
        assert model.body("ag95_base_link").id >= 0
        assert model.actuator("gripper_fingers").id >= 0
    for name in ("scene_ur5e_2f85.xml", "scene_desktop_pick_place_2f85.xml"):
        model = mujoco.MjModel.from_xml_path(str(PROJECT_ROOT / "scenes" / name))
        assert model.body("gripper_base_mount").id >= 0
