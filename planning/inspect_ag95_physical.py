"""Visually inspect the physical AG95 used by the fruit planning scene.

This tool opens only a MuJoCo viewer.  It never imports or connects to RTDE,
GELLO, a camera, or a gripper serial device.
"""

from __future__ import annotations

import argparse
import time

import mujoco
import numpy as np

from planning.ag95_physical import jaw_gap
from planning.pick_place_env import PickPlaceEnv


def run(args: argparse.Namespace) -> None:
    if args.hold_seconds <= 0.0 or args.playback_rate <= 0.0:
        raise ValueError("--hold-seconds and --playback-rate must be positive")
    env = PickPlaceEnv(domain_randomization=False, control_mode="cartesian_delta")
    viewer = None
    try:
        env.reset(seed=args.seed)
        import mujoco.viewer

        viewer = mujoco.viewer.launch_passive(
            env.model, env.data, show_left_ui=False, show_right_ui=False
        )
        # This is a visual-model inspector, not a collision debugger.  Keep
        # only group 2 (the robot and AG95 render meshes) and marker sites.
        # In particular, collision group 3 must stay hidden: its coarser
        # meshes enclose the vendor meshes and hide them completely.
        viewer.opt.geomgroup[:] = 0
        viewer.opt.geomgroup[2] = 1
        viewer.opt.sitegroup[:] = 0
        viewer.opt.sitegroup[5] = 1
        # mjFRAME_SITE draws an axis at every site and visually overwhelms a
        # small gripper.  The coloured pad/pinch spheres remain visible.
        viewer.opt.frame = mujoco.mjtFrame.mjFRAME_NONE
        gripper_base = env.data.body("ag95_base_link").xpos.copy()
        viewer.cam.lookat[:] = gripper_base
        viewer.cam.distance = 0.38
        viewer.cam.azimuth = 135.0
        viewer.cam.elevation = -20.0
        print(
            "AG95 inspector: visual group=2, collision group=3 hidden; "
            f"camera lookat={np.round(gripper_base, 3)}"
        )
        for label, ctrl in (("OPEN", 0.0), ("HALF", 127.5), ("CLOSED", 255.0)):
            env.data.ctrl[env.gripper_actuator_id] = ctrl
            deadline = time.monotonic() + args.hold_seconds
            while time.monotonic() < deadline and viewer.is_running():
                mujoco.mj_step(env.model, env.data)
                env.sync_ag95_reference_sites()
                viewer.sync()
                time.sleep(env.model.opt.timestep / args.playback_rate)
            left = env.data.site("ag95_left_tip").xpos
            right = env.data.site("ag95_right_tip").xpos
            print(
                f"{label}: pad_gap={jaw_gap(env.model, env.data) * 1000:.1f} mm; "
                f"midpoint_error={np.linalg.norm(env.gripper_pinch_position() - (left + right) / 2) * 1000:.4f} mm"
            )
        while viewer.is_running():
            viewer.sync()
            time.sleep(0.02)
    finally:
        if viewer is not None:
            viewer.close()
        env.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hold-seconds", type=float, default=2.0)
    parser.add_argument("--playback-rate", type=float, default=0.5)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
