"""Visually inspect the AG95 assembly used by the fruit planning scene.

This tool opens only a MuJoCo viewer.  It never imports or connects to RTDE,
GELLO, a camera, or a gripper serial device.
"""

from __future__ import annotations

import argparse
import time

import mujoco
import numpy as np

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
        # Render geometry is group 2.  Keep collision group 3 hidden so the
        # inspection window stays focused on the AG95 exterior model.
        viewer.opt.geomgroup[:] = 0
        viewer.opt.geomgroup[2] = 1
        viewer.opt.sitegroup[:] = 0
        viewer.opt.sitegroup[5] = 1
        viewer.opt.frame = mujoco.mjtFrame.mjFRAME_NONE
        gripper_base = env.data.body("ag95_base_link").xpos.copy()
        viewer.cam.lookat[:] = gripper_base
        viewer.cam.distance = 0.38
        viewer.cam.azimuth = 135.0
        viewer.cam.elevation = -20.0
        print(
            "AG95 inspector: visual assembly, collision group=3 hidden; "
            f"camera lookat={np.round(gripper_base, 3)}"
        )
        for label, ctrl in (("OPEN", 0.0), ("HALF", 127.5), ("CLOSED", 255.0)):
            env.data.ctrl[env.gripper_actuator_id] = ctrl
            deadline = time.monotonic() + args.hold_seconds
            while time.monotonic() < deadline and viewer.is_running():
                mujoco.mj_step(env.model, env.data)
                viewer.sync()
                time.sleep(env.model.opt.timestep / args.playback_rate)
            master_joint = env.model.joint("ag95_right_knuckle")
            master_angle = env.data.qpos[master_joint.qposadr[0]]
            print(
                f"{label}: visual master-joint angle={np.degrees(master_angle):.1f} deg"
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
