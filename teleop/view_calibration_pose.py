"""Open the calibration scene at the same default UR5e pose as GELLO teleop.

This is simulation-only: it never opens GELLO, RTDE, cameras, or the gripper.
Use MuJoCo's built-in body/site frame visualisation to inspect the wrist flange,
gripper and D435i mounting geometry.
"""

import os
import sys

import mujoco
import mujoco.viewer
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from teleop.gello_teleop import GelloTeleop, UR5E_HOME


def main():
    # GelloTeleop owns the exact scene re-parenting/mount transforms used by
    # real and mirror teleoperation. target=sim performs no hardware connect.
    teleop = GelloTeleop(target="sim", use_gripper=False)
    teleop.data.qpos[teleop.joint_qpos_ids] = UR5E_HOME
    mujoco.mj_forward(teleop.model, teleop.data)
    # MuJoCo's default site-frame axes are too small for wrist inspection.
    teleop.model.vis.scale.framelength = 0.12
    teleop.model.vis.scale.framewidth = 0.006
    # Make the two reference origins visible even when their original
    # decorative site groups are disabled in a user's viewer preferences.
    for site_name in ("attachment_site", "d435i_optical_center"):
        site_id = teleop.model.site(site_name).id
        teleop.model.site_size[site_id, 0] = 0.012

    print("Simulation only. Default pose equals teleop.gello_teleop.UR5E_HOME.")
    print("Inspect site 'attachment_site' (flange reference), gripper_pinch, and d435i.")
    print("Site frames are enabled and enlarged to 12 cm by default.")
    with mujoco.viewer.launch_passive(teleop.model, teleop.data,
                                      show_left_ui=True, show_right_ui=True) as viewer:
        # Shows attachment_site (flange reference) and d435i_optical_center.
        viewer.opt.frame = mujoco.mjtFrame.mjFRAME_SITE
        viewer.opt.sitegroup[:] = 1
        viewer.sync()
        while viewer.is_running():
            mujoco.mj_forward(teleop.model, teleop.data)
            viewer.sync()


if __name__ == "__main__":
    main()
