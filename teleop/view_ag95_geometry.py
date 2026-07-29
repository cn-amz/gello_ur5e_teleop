"""Inspect a geometry-default AG95 mounted on the UR5e flange in MuJoCo.

This program is simulation-only.  It opens no RTDE, serial, camera, or GELLO
connection, and it does not alter the teach-pendant TCP.
"""

from pathlib import Path
import sys

import mujoco
import mujoco.viewer
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from teleop.ag95_geometry import (
    DEFAULT_FLANGE_T_AG95_BASE,
    relative_translation,
)
from teleop.gello_teleop import UR5E_HOME


SCENE_XML = PROJECT_ROOT / "scenes" / "scene_ur5e_ag95_d435i.xml"


def configure_ag95_default_mount(model: mujoco.MjModel) -> None:
    """Mount AG95 base at the flange reference with an identity transform."""
    ag95_id = model.body("ag95_base_link").id
    attachment_id = model.site("attachment_site").id
    # attachment_site is the project flange reference and is not colocated
    # with the wrist_3_link body origin.  Copying its local pose makes
    # attachment_site_T_ag95_base exactly DEFAULT_FLANGE_T_AG95_BASE.
    attachment_rotation_flat = np.empty(9)
    mujoco.mju_quat2Mat(attachment_rotation_flat, model.site_quat[attachment_id])
    attachment_rotation = attachment_rotation_flat.reshape(3, 3)
    default_quaternion = np.empty(4)
    mujoco.mju_mat2Quat(default_quaternion,
                         DEFAULT_FLANGE_T_AG95_BASE[:3, :3].reshape(-1))
    mounted_quaternion = np.empty(4)
    mujoco.mju_mulQuat(mounted_quaternion, model.site_quat[attachment_id],
                       default_quaternion)
    model.body_parentid[ag95_id] = model.site_bodyid[attachment_id]
    model.body_pos[ag95_id] = (
        model.site_pos[attachment_id]
        + attachment_rotation @ DEFAULT_FLANGE_T_AG95_BASE[:3, 3]
    )
    model.body_quat[ag95_id] = mounted_quaternion

    # Keep the D435i in the same nominal wrist pose used by the existing
    # 2F-85 teleop simulation.  It is visual context, not a calibration value.
    camera_id = model.body("d435i").id
    wrist_id = model.body("wrist_3_link").id
    model.body_parentid[camera_id] = wrist_id
    model.body_pos[camera_id] = [0.0, 0.13, 0.1]
    model.body_quat[camera_id] = [0.0, 0.0, 0.707107, 0.707107]


def load_default_ag95_scene() -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Load the scene at exactly the same UR5e joint home used by GELLO teleop."""
    model = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    data = mujoco.MjData(model)
    joint_names = (
        "shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
        "wrist_1_joint", "wrist_2_joint", "wrist_3_joint",
    )
    qpos_ids = [model.joint(name).qposadr[0] for name in joint_names]
    data.qpos[qpos_ids] = UR5E_HOME
    return model, data


def describe_ag95_geometry(model: mujoco.MjModel, data: mujoco.MjData) -> str:
    """Report the visual pinch point with translation expressed in flange axes."""
    flange_id = model.site("attachment_site").id
    pinch_id = model.site("ag95_pinch").id
    translation = relative_translation(
        data.site_xmat[flange_id].reshape(3, 3),
        data.site_xpos[flange_id],
        data.site_xpos[pinch_id],
    )
    return (
        "attachment_site_T_ag95_pinch translation "
        f"= [{translation[0] * 1000:.2f}, {translation[1] * 1000:.2f}, "
        f"{translation[2] * 1000:.2f}] mm; "
        f"distance={np.linalg.norm(translation) * 1000:.2f} mm"
    )


def main() -> None:
    model, data = load_default_ag95_scene()
    configure_ag95_default_mount(model)
    mujoco.mj_forward(model, data)
    model.vis.scale.framelength = 0.12
    model.vis.scale.framewidth = 0.006
    for name in ("attachment_site", "ag95_left_tip", "ag95_right_tip", "ag95_pinch"):
        model.site_size[model.site(name).id, 0] = 0.012

    print("[AG95] Simulation only; default pose equals teleop.gello_teleop.UR5E_HOME.")
    print("[AG95] flange_T_ag95_base = identity (geometry default, not hardware calibration).")
    print(f"[AG95] {describe_ag95_geometry(model, data)}")
    print("[AG95] Visible site frames: attachment_site, ag95_left_tip, ag95_right_tip, ag95_pinch.")
    with mujoco.viewer.launch_passive(model, data, show_left_ui=True,
                                      show_right_ui=True) as viewer:
        viewer.opt.frame = mujoco.mjtFrame.mjFRAME_SITE
        viewer.opt.sitegroup[:] = 1
        viewer.sync()
        while viewer.is_running():
            mujoco.mj_forward(model, data)
            viewer.sync()


if __name__ == "__main__":
    main()
