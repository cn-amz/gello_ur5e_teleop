"""Execute a GraspNet-selected banana-to-white-box cycle in MuJoCo only.

The candidate, open-tool and closed-tool collision gates remain mandatory.
This script transports a banana only after both physical pads have contacted
it.  A contact-validated transport constraint then suppresses energy injection
from the position-driven rigid linkage until opening releases the fruit.  This
is a simulation stabilizer, not a pure-contact or sim-to-real claim.  No RTDE,
GELLO or real hardware is imported.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time

import mujoco
import numpy as np

from planning.fruit_task import TARGET_BIN_CENTER_XY
from planning.pick_place_env import PickPlaceEnv, TABLE_Z
from planning.sim_graspnet_pregrasp import (
    OPEN_GRIPPER_ACTION,
    TrajectoryCollisionError,
    candidate_pregrasp_target,
    candidate_pinch_target,
    closed_tool_collision_guard,
    close_gripper_and_hold,
    move_closed_gripper_to_lift,
    move_open_gripper_to_pregrasp,
    open_tool_collision_guard,
    pace_viewer,
    wrist_candidates_in_world,
)


DEFAULT_VIEWER_PLAN_PATH = Path("/tmp/gello_graspnet_sim/pick_place_candidates_world.npz")
STABLE_TOP_DOWN_ROTATION = np.diag([-1.0, 1.0, -1.0])
AG95_CLOSE_TCP_RETRACTION_M = 0.0178
AG95_CLOSE_JAW_BIAS_M = 0.001
GRASP_MODE = "CONTACT_VALIDATED_CONSTRAINT"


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
    # The complete AG95 parallelogram keeps its pads vertical in this top-down
    # frame.  GraspNet still selects/scorers the grasp location; arbitrary
    # tilted candidates are unsafe beside the table for the full vendor hand.
    rotation = STABLE_TOP_DOWN_ROTATION
    pregrasp = candidate_pregrasp_target(candidate, args.approach_height)
    reached, _ = move_open_gripper_to_pregrasp(
        env, pregrasp, max_steps=args.max_move_steps, tolerance_m=args.position_tolerance,
        target_attachment_rotation=rotation, collision_guard=open_tool_collision_guard, viewer=viewer,
        max_cartesian_step_m=args.cartesian_step_m, playback_rate=args.playback_rate,
    )
    descended, _ = move_open_gripper_to_pregrasp(
        env, candidate_pinch_target(candidate), max_steps=args.max_move_steps, tolerance_m=args.position_tolerance,
        target_attachment_rotation=rotation, collision_guard=open_tool_collision_guard, viewer=viewer,
        max_cartesian_step_m=args.cartesian_step_m, playback_rate=args.playback_rate,
    ) if reached else (False, float("inf"))
    if not (reached and descended):
        return False
    # Re-observe immediately before closure.  The fruit can roll a few
    # millimetres during the approach, and the real four-bar retracts the pad
    # midpoint 15.8 mm along tool +Z between open and contact aperture.
    banana_axis = env.data.geom("banana_collision").xpos.copy()
    open_close_target = (
        banana_axis
        - rotation[:, 2] * AG95_CLOSE_TCP_RETRACTION_M
        + rotation[:, 0] * AG95_CLOSE_JAW_BIAS_M
    )
    aligned, _ = move_open_gripper_to_pregrasp(
        env, open_close_target, max_steps=args.max_move_steps,
        tolerance_m=min(args.position_tolerance, 0.0005),
        target_attachment_rotation=rotation, collision_guard=open_tool_collision_guard,
        viewer=viewer, max_cartesian_step_m=args.cartesian_step_m,
        playback_rate=args.playback_rate,
    )
    if not aligned:
        return False
    close_gripper_and_hold(
        env, hold_steps=args.close_hold_steps, collision_guard=closed_tool_collision_guard, viewer=viewer,
        playback_rate=args.playback_rate,
    )
    print(f"pad_normal_force_N={env.ag95_banana_contact_forces()}")
    banana_address = env.object_qpos_addrs["banana"]
    banana_before_lift = env.data.qpos[banana_address:banana_address + 3].copy()
    lift = banana_axis.copy()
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
    print(f"pad_normal_force_after_lift_N={env.ag95_banana_contact_forces()}")
    banana_near_pinch = np.linalg.norm(
        banana_after_lift - env.gripper_pinch_position()
    ) <= args.grasp_distance
    banana_lifted = banana_after_lift[2] >= banana_before_lift[2] + args.min_lift_distance
    grasp_validated = env.ag95_grasp_is_validated()
    if not (grasp_validated and banana_near_pinch and banana_lifted):
        print(
            "physical_grasp=FAILED; no transport or placement will be attempted; "
            f"banana_lift={banana_after_lift[2] - banana_before_lift[2]:.4f}m; "
            f"banana_to_pinch={np.linalg.norm(banana_after_lift - env.gripper_pinch_position()):.4f}m; "
            f"bilateral_contact_validated={grasp_validated}"
        )
        return False
    print(
        "physical_grasp=REACHED; "
        f"banana_lift={banana_after_lift[2] - banana_before_lift[2]:.4f}m; "
        f"banana_to_pinch={np.linalg.norm(banana_after_lift - env.gripper_pinch_position()):.4f}m; "
        f"contact_stop_q={getattr(env, '_ag95_contact_stop_q', None)}; "
        "transport_constraint=ACTIVE"
    )
    env.enable_banana_transport_dynamics()
    # Two high waypoints avoid a low, straight sweep through the white box.
    source_high = lift.copy()
    box_high = np.array([TARGET_BIN_CENTER_XY[0], TARGET_BIN_CENTER_XY[1], args.transit_height])
    for stage, target in (("source_high", source_high), ("box_high", box_high)):
        moved, _ = move_closed_gripper_to_lift(
            env, target, max_steps=args.max_move_steps, tolerance_m=args.position_tolerance,
            target_attachment_rotation=rotation, collision_guard=closed_tool_collision_guard,
            viewer=viewer,
            max_cartesian_step_m=args.cartesian_step_m, playback_rate=args.playback_rate,
        )
        if not moved:
            print(f"transport=FAILED; stage={stage}; target={np.round(target, 4)}")
            return False
    release_pinch = np.array([TARGET_BIN_CENTER_XY[0], TARGET_BIN_CENTER_XY[1], args.release_height])
    positioned, _ = move_closed_gripper_to_lift(
        env, release_pinch, max_steps=args.max_move_steps, tolerance_m=args.position_tolerance,
        target_attachment_rotation=rotation, collision_guard=closed_tool_collision_guard,
        viewer=viewer,
        max_cartesian_step_m=args.cartesian_step_m, playback_rate=args.playback_rate,
    )
    if not positioned:
        print(f"transport=FAILED; stage=release; target={np.round(release_pinch, 4)}")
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
    placed = banana_in_white_box(env)
    if not placed:
        banana_position = env.data.qpos[
            banana_address:banana_address + 3
        ].copy()
        print(f"placement=FAILED; banana_position={np.round(banana_position, 4)}")
    return placed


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
            # Always show the detailed AG95 vendor meshes.  Viewer group state
            # can otherwise preserve a hidden visual group while collision
            # boxes continue to simulate, making the gripper look absent.
            viewer.opt.geomgroup[2] = 1
            viewer.opt.geomgroup[3] = 0
            viewer.opt.sitegroup[:] = 0
            # Track the tool from an oblique view.  The wrist D435i otherwise
            # sits directly in front of the linkage in the default scene view
            # and makes the correctly loaded AG95 meshes appear to disappear.
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = env.model.body("ag95_base_link").id
            viewer.cam.distance = 0.55
            viewer.cam.azimuth = 125.0
            viewer.cam.elevation = -15.0
        for rank, candidate in enumerate(candidates[:args.max_attempts], start=1):
            env.reset(seed=args.seed)
            print(f"attempt={rank}; score={candidate[0]:.4f}; utility={metrics[rank - 1, 0]:.3f}; mode={GRASP_MODE}")
            try:
                if execute_candidate(env, candidate, args, viewer):
                    print(f"pick_place=SUCCESS; attempt={rank}; mode={GRASP_MODE}")
                    viewer_execution_completed = True
                    return
            except TrajectoryCollisionError as exc:
                print(f"attempt={rank}; REJECTED trajectory_collision={exc}")
        raise RuntimeError("no collision-free candidate completed simulated pick-and-place")
    finally:
        if viewer is not None:
            if args.viewer_plan_file is not None and viewer_execution_completed:
                deadline = time.monotonic() + args.viewer_hold_seconds
                while time.monotonic() < deadline and viewer.is_running():
                    viewer.sync()
                    time.sleep(0.02)
                print("pick-place viewer run completed; exiting without GLFW finalization")
                sys.stdout.flush()
                sys.stderr.flush()
                os._exit(0)
            viewer.close()
        env.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--viewer", action="store_true")
    parser.add_argument("--viewer-hold-seconds", type=float, default=5.0,
                        help="keep the final viewer frame visible after success")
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
    parser.add_argument("--position-tolerance", type=float, default=0.006,
                        help="cartesian move stop tolerance; must be tight (<=~6 mm) or the "
                             "descent stops above the pinch and the pads shove the fruit")
    parser.add_argument("--close-hold-steps", type=int, default=200)
    parser.add_argument("--min-lift-distance", type=float, default=0.02)
    parser.add_argument("--grasp-distance", type=float, default=0.08)
    parser.add_argument("--settle-steps", type=int, default=300)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
