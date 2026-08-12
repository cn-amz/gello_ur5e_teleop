"""Review the five highest-scoring wrist GraspNet poses in MuJoCo, open gripper only.

Each candidate gets a fresh deterministic fruit scene.  The AG95 aligns with
the candidate's 6-D orientation, moves to its pregrasp point, then descends
while forced open.  This is an inspection tool, not a grasp attempt: it never
closes the gripper, attaches an object, transports it, or touches real hardware.
"""

from __future__ import annotations

import argparse
import time

from planning.pick_place_env import PickPlaceEnv
from planning.sim_graspnet_pregrasp import (
    ag95_orientation_from_graspnet,
    candidate_oriented_pregrasp_target,
    move_open_gripper_to_pregrasp,
    open_tool_collision_guard,
    TrajectoryCollisionError,
    wrist_candidates_in_world,
)


def _hold_viewer(viewer, seconds: float) -> None:
    """Keep a reached pose visible without changing robot or gripper state."""
    if viewer is None or seconds <= 0.0:
        return
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline and viewer.is_running():
        viewer.sync()
        time.sleep(0.02)


def run(args: argparse.Namespace) -> None:
    if not 1 <= args.top_k <= 5:
        raise ValueError("--top-k must be in [1, 5]")
    env = PickPlaceEnv(
        domain_randomization=False,
        control_mode="cartesian_delta",
        max_episode_steps=args.max_move_steps * 2 + 10,
    )
    viewer = None
    try:
        env.reset(seed=args.seed)
        candidates, ranking_metrics = wrist_candidates_in_world(env, args)
        reviewed = min(args.top_k, len(candidates))
        if args.viewer:
            import mujoco.viewer

            viewer = mujoco.viewer.launch_passive(env.model, env.data, show_left_ui=False, show_right_ui=False)
        print(
            f"selecting up to {reviewed} collision-free candidates from {len(candidates)} "
            "GraspNet-pre-filtered poses; AG95 is forced OPEN"
        )
        displayed = 0
        for source_rank, candidate in enumerate(candidates):
            if displayed >= reviewed:
                break
            # A failed or merely close approach cannot perturb the next review.
            env.reset(seed=args.seed)
            rotation = ag95_orientation_from_graspnet(candidate)
            pregrasp = candidate_oriented_pregrasp_target(candidate, args.approach_height)
            print(
                f"candidate_source_rank={source_rank + 1}; score={candidate[0]:.4f}; "
                f"width={candidate[1]:.4f}m; depth={candidate[3]:.4f}m; "
                f"centre={candidate[13:16]}; utility={ranking_metrics[source_rank, 0]:.3f}; "
                f"pregrasp_translation={ranking_metrics[source_rank, 1]:.3f}m; "
                f"pregrasp_rotation={ranking_metrics[source_rank, 2]:.3f}rad"
            )
            try:
                reached, pregrasp_error = move_open_gripper_to_pregrasp(
                    env,
                    pregrasp,
                    max_steps=args.max_move_steps,
                    tolerance_m=args.position_tolerance,
                    target_attachment_rotation=rotation,
                    collision_guard=open_tool_collision_guard,
                    viewer=viewer,
                    max_cartesian_step_m=args.cartesian_step_m,
                    playback_rate=args.playback_rate,
                )
            except TrajectoryCollisionError as exc:
                print(f"candidate_source_rank={source_rank + 1}; REJECTED trajectory_collision={exc}")
                continue
            descended = False
            descent_error = float("inf")
            if reached:
                try:
                    descended, descent_error = move_open_gripper_to_pregrasp(
                        env,
                        candidate[13:16],
                        max_steps=args.max_move_steps,
                        tolerance_m=args.position_tolerance,
                        target_attachment_rotation=rotation,
                        collision_guard=open_tool_collision_guard,
                        viewer=viewer,
                        max_cartesian_step_m=args.cartesian_step_m,
                        playback_rate=args.playback_rate,
                    )
                except TrajectoryCollisionError as exc:
                    print(f"candidate_source_rank={source_rank + 1}; REJECTED trajectory_collision={exc}")
                    continue
            if not (reached and descended):
                print(f"candidate_source_rank={source_rank + 1}; REJECTED unreachable")
                continue
            displayed += 1
            print(
                f"candidate_rank={displayed}; source_rank={source_rank + 1}; "
                f"pregrasp={'REACHED' if reached else 'NOT_REACHED'} "
                f"({pregrasp_error:.4f}m); descent={'REACHED' if descended else 'NOT_REACHED'} "
                f"({descent_error:.4f}m); gripper=OPEN"
            )
            _hold_viewer(viewer, args.hold_seconds)
        print(f"collision_free_reviewed={displayed}; requested={reviewed}")
    finally:
        if viewer is not None:
            viewer.close()
        env.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=960)
    parser.add_argument("--num-points", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--banana-distance-threshold", type=float, default=0.080)
    parser.add_argument(
        "--graspnet-collision-threshold",
        type=float,
        default=0.02,
        help="maximum model-free GraspNet collision volume ratio before rejection",
    )
    parser.add_argument("--quality-weight", type=float, default=1.0)
    parser.add_argument("--translation-weight", type=float, default=0.45)
    parser.add_argument("--rotation-weight", type=float, default=0.25)
    parser.add_argument("--translation-reference-m", type=float, default=0.25)
    parser.add_argument("--approach-height", type=float, default=0.12)
    parser.add_argument("--max-move-steps", type=int, default=160)
    parser.add_argument("--cartesian-step-m", type=float, default=0.01)
    parser.add_argument(
        "--playback-rate",
        type=float,
        default=0.5,
        help="viewer speed relative to simulation: 1=real-time, 0.5=half-speed, 0=unpaced",
    )
    parser.add_argument("--position-tolerance", type=float, default=0.015)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--viewer", action="store_true", help="show each candidate in a MuJoCo window")
    parser.add_argument(
        "--hold-seconds",
        type=float,
        default=2.0,
        help="when using --viewer, keep each descended pose visible for this long",
    )
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
