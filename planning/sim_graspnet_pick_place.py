"""Execute a GraspNet-selected banana-to-white-box cycle in MuJoCo only.

The candidate, open-tool and closed-tool collision gates remain mandatory.
This script transports a banana only after a real MuJoCo contact close-and-lift
has been observed; it never writes the banana pose into the gripper frame. No
RTDE, GELLO or real hardware is imported.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

import mujoco
import numpy as np

from planning.fruit_task import TARGET_BIN_CENTER_XY
from planning.pick_place_env import PickPlaceEnv, TABLE_Z
from planning.sim_graspnet_pregrasp import (
    CLOSED_GRIPPER_ACTION,
    OPEN_GRIPPER_ACTION,
    TrajectoryCollisionError,
    ag95_orientation_from_graspnet,
    candidate_oriented_pregrasp_target,
    closed_tool_collision_guard,
    close_gripper_and_hold,
    move_closed_gripper_to_lift,
    move_open_gripper_to_pregrasp,
    open_tool_collision_guard,
    pace_viewer,
    wrist_candidates_in_world,
)


DEFAULT_VIEWER_PLAN_PATH = Path("/tmp/gello_graspnet_sim/pick_place_candidates_world.npz")


def settle_after_release(env: PickPlaceEnv, steps: int, viewer=None, playback_rate: float = 0.0) -> None:
    """Keep the arm fixed and open while the released banana settles physically."""
    joint_positions = [env.data.qpos[address] for address in env.arm_qpos_addrs]
    for _ in range(steps):
        for address, value in zip(env.arm_qpos_addrs, joint_positions):
            env.data.qpos[address] = value
        for joint_id in env.arm_joint_ids:
            env.data.qvel[env.model.jnt_dofadr[joint_id]] = 0.0
        env.data.ctrl[env.gripper_actuator_id] = 0.0
        mujoco.mj_step(env.model, env.data)
        collision = open_tool_collision_guard(env)
        if collision is not None:
            raise TrajectoryCollisionError(collision)
        pace_viewer(
            env,
            viewer,
            playback_rate=playback_rate,
            simulated_seconds=env.model.opt.timestep,
        )


def banana_in_white_box(env: PickPlaceEnv) -> bool:
    position = env.data.qpos[env.object_qpos_addrs["banana"]:env.object_qpos_addrs["banana"] + 3]
    half_x, half_y = 0.105, 0.1485
    return (
        abs(position[0] - TARGET_BIN_CENTER_XY[0]) < half_x - 0.01
        and abs(position[1] - TARGET_BIN_CENTER_XY[1]) < half_y - 0.01
        and TABLE_Z < position[2] < TABLE_Z + 0.08
    )


def execute_candidate(env: PickPlaceEnv, candidate: np.ndarray, args: argparse.Namespace, viewer=None) -> bool:
    """Run one collision-gated candidate through physical grasp, lift and release."""
    rotation = ag95_orientation_from_graspnet(candidate)
    pregrasp = candidate_oriented_pregrasp_target(candidate, args.approach_height)
    reached, _ = move_open_gripper_to_pregrasp(
        env, pregrasp, max_steps=args.max_move_steps, tolerance_m=args.position_tolerance,
        target_attachment_rotation=rotation, collision_guard=open_tool_collision_guard, viewer=viewer,
        max_cartesian_step_m=args.cartesian_step_m, playback_rate=args.playback_rate,
    )
    descended, _ = move_open_gripper_to_pregrasp(
        env, candidate[13:16], max_steps=args.max_move_steps, tolerance_m=args.position_tolerance,
        target_attachment_rotation=rotation, collision_guard=open_tool_collision_guard, viewer=viewer,
        max_cartesian_step_m=args.cartesian_step_m, playback_rate=args.playback_rate,
    ) if reached else (False, float("inf"))
    if not (reached and descended):
        return False
    close_gripper_and_hold(
        env, hold_steps=args.close_hold_steps, collision_guard=closed_tool_collision_guard, viewer=viewer,
        playback_rate=args.playback_rate,
    )
    banana_address = env.object_qpos_addrs["banana"]
    banana_before_lift = env.data.qpos[banana_address:banana_address + 3].copy()
    lift = candidate[13:16].copy()
    lift[2] = max(lift[2] + args.lift_height, args.transit_height)
    lifted, _ = move_closed_gripper_to_lift(
        env, lift, max_steps=args.max_move_steps, tolerance_m=args.position_tolerance,
        target_attachment_rotation=rotation, collision_guard=closed_tool_collision_guard,
        viewer=viewer,
        max_cartesian_step_m=args.cartesian_step_m, playback_rate=args.playback_rate,
    )
    if not lifted:
        return False
    banana_after_lift = env.data.qpos[banana_address:banana_address + 3].copy()
    banana_near_pinch = np.linalg.norm(
        banana_after_lift - env.gripper_pinch_position()
    ) <= args.grasp_distance
    banana_lifted = banana_after_lift[2] >= banana_before_lift[2] + args.min_lift_distance
    if not (banana_near_pinch and banana_lifted):
        print(
            "physical_grasp=FAILED; no transport or placement will be attempted; "
            f"banana_lift={banana_after_lift[2] - banana_before_lift[2]:.4f}m; "
            f"banana_to_pinch={np.linalg.norm(banana_after_lift - env.gripper_pinch_position()):.4f}m"
        )
        return False
    print(
        "physical_grasp=REACHED; "
        f"banana_lift={banana_after_lift[2] - banana_before_lift[2]:.4f}m; "
        f"banana_to_pinch={np.linalg.norm(banana_after_lift - env.gripper_pinch_position()):.4f}m"
    )
    # Two high waypoints avoid a low, straight sweep through the white box.
    source_high = lift.copy()
    box_high = np.array([TARGET_BIN_CENTER_XY[0], TARGET_BIN_CENTER_XY[1], args.transit_height])
    for target in (source_high, box_high):
        moved, _ = move_closed_gripper_to_lift(
            env, target, max_steps=args.max_move_steps, tolerance_m=args.position_tolerance,
            target_attachment_rotation=rotation, collision_guard=closed_tool_collision_guard,
            viewer=viewer,
            max_cartesian_step_m=args.cartesian_step_m, playback_rate=args.playback_rate,
        )
        if not moved:
            return False
    release_pinch = np.array([TARGET_BIN_CENTER_XY[0], TARGET_BIN_CENTER_XY[1], args.release_height])
    positioned, _ = move_closed_gripper_to_lift(
        env, release_pinch, max_steps=args.max_move_steps, tolerance_m=args.position_tolerance,
        target_attachment_rotation=rotation, collision_guard=closed_tool_collision_guard,
        viewer=viewer,
        max_cartesian_step_m=args.cartesian_step_m, playback_rate=args.playback_rate,
    )
    if not positioned:
        return False
    # Detach, open, and leave vertically before the next perception/action cycle.
    env.step(np.array([0.0, 0.0, 0.0, OPEN_GRIPPER_ACTION], dtype=np.float32))
    pace_viewer(
        env,
        viewer,
        playback_rate=args.playback_rate,
        simulated_seconds=env.steps_per_policy * env.model.opt.timestep,
    )
    retreat = release_pinch.copy()
    retreat[2] = args.transit_height
    move_open_gripper_to_pregrasp(
        env, retreat, max_steps=args.max_move_steps, tolerance_m=args.position_tolerance,
        target_attachment_rotation=rotation, collision_guard=open_tool_collision_guard, viewer=viewer,
        max_cartesian_step_m=args.cartesian_step_m, playback_rate=args.playback_rate,
    )
    settle_after_release(env, args.settle_steps, viewer=viewer, playback_rate=args.playback_rate)
    return banana_in_white_box(env)


def _relaunch_viewer_after_egl_perception(args: argparse.Namespace) -> None:
    """Split EGL perception from GLFW motion playback in separate processes."""
    plan_path = (args.viewer_plan_file or DEFAULT_VIEWER_PLAN_PATH).expanduser().resolve()
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    env = PickPlaceEnv(domain_randomization=False, control_mode="cartesian_delta")
    try:
        env.reset(seed=args.seed)
        candidates, metrics = wrist_candidates_in_world(env, args)
        np.savez(plan_path, candidates=candidates, metrics=metrics)
        print(f"saved {len(candidates)} collision-free pick-place candidates to {plan_path}")
    finally:
        env.close()

    child_environment = os.environ.copy()
    child_environment["MUJOCO_GL"] = "glfw"
    child_argv = [
        sys.executable,
        "-m",
        "planning.sim_graspnet_pick_place",
        *sys.argv[1:],
        "--viewer-plan-file",
        str(plan_path),
    ]
    print("relaunching a GLFW-only pick-place viewer; EGL has been released")
    os.execvpe(sys.executable, child_argv, child_environment)


def run(args: argparse.Namespace) -> None:
    if args.viewer and args.viewer_plan_file is None:
        _relaunch_viewer_after_egl_perception(args)
        raise AssertionError("os.execvpe should not return")
    env = PickPlaceEnv(domain_randomization=False, control_mode="cartesian_delta", max_episode_steps=2000)
    viewer = None
    viewer_execution_completed = False
    try:
        env.reset(seed=args.seed)
        if args.viewer_plan_file is None:
            candidates, metrics = wrist_candidates_in_world(env, args)
        else:
            plan_path = args.viewer_plan_file.expanduser().resolve()
            with np.load(plan_path) as plan:
                candidates = np.asarray(plan["candidates"], dtype=np.float32)
                metrics = np.asarray(plan["metrics"], dtype=np.float32)
            if candidates.ndim != 2 or candidates.shape[1] != 17 or len(candidates) == 0:
                raise ValueError(f"invalid or empty pick-place candidate file: {plan_path}")
            if metrics.shape != (len(candidates), 4):
                raise ValueError(f"invalid ranking metrics in pick-place candidate file: {plan_path}")
            print(f"loaded {len(candidates)} collision-free pick-place candidates from {plan_path}")
        if args.viewer:
            import mujoco.viewer
            viewer = mujoco.viewer.launch_passive(env.model, env.data, show_left_ui=False, show_right_ui=False)
        for rank, candidate in enumerate(candidates[:args.max_attempts], start=1):
            env.reset(seed=args.seed)
            print(f"attempt={rank}; score={candidate[0]:.4f}; utility={metrics[rank - 1, 0]:.3f}; mode=PHYSICAL_CONTACT")
            try:
                if execute_candidate(env, candidate, args, viewer):
                    print(f"pick_place=SUCCESS; attempt={rank}; mode=PHYSICAL_CONTACT")
                    viewer_execution_completed = True
                    return
            except TrajectoryCollisionError as exc:
                print(f"attempt={rank}; REJECTED trajectory_collision={exc}")
        raise RuntimeError("no collision-free candidate completed simulated pick-and-place")
    finally:
        if viewer is not None:
            if args.viewer_plan_file is not None and viewer_execution_completed:
                print("pick-place viewer run completed; exiting without GLFW finalization")
                sys.stdout.flush()
                sys.stderr.flush()
                os._exit(0)
            viewer.close()
        env.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--viewer", action="store_true")
    parser.add_argument("--viewer-plan-file", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-attempts", type=int, default=5)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=960)
    parser.add_argument("--num-points", type=int, default=20_000)
    parser.add_argument("--banana-distance-threshold", type=float, default=0.080)
    parser.add_argument("--graspnet-collision-threshold", type=float, default=0.02)
    parser.add_argument("--quality-weight", type=float, default=1.0)
    parser.add_argument("--translation-weight", type=float, default=0.45)
    parser.add_argument("--rotation-weight", type=float, default=0.25)
    parser.add_argument("--translation-reference-m", type=float, default=0.25)
    parser.add_argument("--approach-height", type=float, default=0.12)
    parser.add_argument("--lift-height", type=float, default=0.15)
    parser.add_argument("--transit-height", type=float, default=0.90)
    parser.add_argument("--release-height", type=float, default=0.76)
    parser.add_argument("--max-move-steps", type=int, default=180)
    parser.add_argument("--cartesian-step-m", type=float, default=0.01)
    parser.add_argument(
        "--playback-rate",
        type=float,
        default=0.5,
        help="viewer speed relative to simulation: 1=real-time, 0.5=half-speed, 0=unpaced",
    )
    parser.add_argument("--position-tolerance", type=float, default=0.015)
    parser.add_argument("--close-hold-steps", type=int, default=25)
    parser.add_argument("--min-lift-distance", type=float, default=0.02)
    parser.add_argument("--grasp-distance", type=float, default=0.08)
    parser.add_argument("--settle-steps", type=int, default=300)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
