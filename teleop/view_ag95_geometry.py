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

from teleop.ag95_geometry import relative_translation
from teleop.sim_mounts import mount_ag95_at_flange, mount_d435i_aligned_to_park
from teleop.gello_teleop import UR5E_HOME


SCENE_XML = PROJECT_ROOT / "scenes" / "scene_ur5e_ag95_d435i.xml"


def configure_ag95_default_mount(model: mujoco.MjModel) -> None:
    """Apply the shared default AG95 and Park-aligned D435i wrist pose."""
    mount_ag95_at_flange(model)
    mount_d435i_aligned_to_park(model)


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
