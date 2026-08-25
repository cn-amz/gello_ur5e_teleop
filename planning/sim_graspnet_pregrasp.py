"""Run a GraspNet pregrasp/descent and optional physics-only close-and-lift in MuJoCo.

This is the first execution gate after wrist RGB-D perception.  It deliberately
uses a vertical approach above the grasp centre. ``--descend`` adds a second,
vertical move to that centre, still with the AG95 forced open. ``--close-lift``
then performs the first simulated closure and lift using MuJoCo contact only;
it never kinematically attaches an object or uses any real-hardware backend.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time

import mujoco
import numpy as np

from planning.graspnet_runtime import (
    GraspNetRuntime,
    collision_free_grasp_candidates,
    nms_grasp_candidates,
    point_cloud_from_depth,
)
from planning.pick_place_env import PickPlaceEnv
from planning.sim_graspnet_perception import (
    banana_mask_from_rgb,
    camera_intrinsic_from_mujoco,
    filter_candidates_near_banana,
    transform_grasp_candidates,
    world_T_opencv_camera,
)
OPEN_GRIPPER_ACTION = -1.0  # Cartesian-delta action convention: -1=open.
CLOSED_GRIPPER_ACTION = 1.0
# Software-pipeline pinch-height feasibility band (fruit scene): the fingertip
# pads must clear the table during the open descent (lower bound) while still
# closing around the fruit body (upper bound).  The lower bound is keyed to the
# settled banana centreline (~0.632 m with TABLE_Z = 0.615): a top-down grasp
# pinches at the centreline, and the pads sit ~9-17 mm below the pinch site, so
# 0.625 gives ~8 mm of descent clearance while keeping the best candidate.
# These are planning-metric heuristics keyed to the current scene, not
# sim-to-real claims.
PINCH_Z_MIN_M = 0.625  # banana centreline, pads clear table during descent
PINCH_Z_MAX_M = 0.655  # TABLE_Z + 0.040
# GraspNet columns are [approach, finger-opening, height].  The MuJoCo AG95
# base frame is [x=jaw-closing, y=tool-forward, z=pointing]: the crank/pad
# bodies sit at +/-x and the gripper_pinch site at +z.  Columns of this matrix
# map AG95 axes into the GraspNet frame, so that R @ GRASPNET_R_AG95 places the
# AG95 jaws along the GraspNet finger-opening (R[:,1], the direction that
# straddles the fruit) and the pointing axis along the approach (R[:,0]):
#   col0 jaw-closing  -> (0,1,0) = finger-opening
#   col1 tool-forward -> (0,0,1) = height
#   col2 pointing     -> (1,0,0) = approach
# The pinch centre itself is obtained at runtime from the two physical pad
# collision centres, not from a fixed XML offset.
GRASPNET_R_AG95 = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
DEFAULT_VIEWER_CANDIDATE_PATH = Path("/tmp/gello_graspnet_sim/pregrasp_candidates_world.npy")


def physical_pinch_position(env: PickPlaceEnv) -> np.ndarray:
    """Return the physical AG95 pinch midpoint with a tiny test-double fallback."""
    getter = getattr(env, "gripper_pinch_position", None)
    if getter is not None:
        return np.asarray(getter(), dtype=np.float64)
    return np.asarray(env.data.site("gripper_pinch").xpos, dtype=np.float64)


def physical_tool_rotation(env: PickPlaceEnv) -> np.ndarray:
    """Return the current physical AG95 tool basis with a test-double fallback."""
    getter = getattr(env, "gripper_tool_rotation", None)
    if getter is not None:
        return np.asarray(getter(), dtype=np.float64)
    return np.asarray(env.data.site("attachment_site").xmat, dtype=np.float64).reshape(3, 3)


def physical_pinch_offset_in_attachment(env: PickPlaceEnv) -> np.ndarray:
    """Return current physical pinch offset in attachment axes for position IK."""
    getter = getattr(env, "gripper_pinch_offset_in_attachment", None)
    if getter is not None:
        return np.asarray(getter(), dtype=np.float64)
    attachment_position = env.data.site("attachment_site").xpos
    attachment_rotation = env.data.site("attachment_site").xmat.reshape(3, 3)
    return attachment_rotation.T @ (physical_pinch_position(env) - attachment_position)


def physical_tool_frame_in_attachment(env: PickPlaceEnv) -> np.ndarray:
    """Return the current physical tool basis expressed in attachment axes."""
    getter = getattr(env, "gripper_tool_frame_in_attachment", None)
    if getter is not None:
        return np.asarray(getter(), dtype=np.float64)
    attachment_rotation = env.data.site("attachment_site").xmat.reshape(3, 3)
    return attachment_rotation.T @ physical_tool_rotation(env)


def pace_viewer(env: PickPlaceEnv, viewer, *, playback_rate: float, simulated_seconds: float) -> None:
    """Refresh a viewer and optionally pace it against simulated time.

    ``playback_rate=1`` is real time, ``0.5`` is half-speed, and ``0`` keeps
    the old unpaced behaviour.  It is deliberately a viewer-only concern: a
    headless perception/training run never waits for wall-clock time.
    """
    if viewer is None:
        return
    if playback_rate < 0.0:
        raise ValueError("playback_rate must be non-negative")
    viewer.sync()
    if playback_rate > 0.0:
        time.sleep(simulated_seconds / playback_rate)


def candidate_pinch_target(candidate_world: np.ndarray) -> np.ndarray:
    """Return the AG95 pinch position for a world-frame GraspNet candidate.

    GraspNet stores the grasp-frame origin at the object's contact point; the
    fingertips/pinch plane sit ``depth`` (column 3) further along the approach
    axis (rotation column 0).  Positioning the pinch at ``translation`` would
    leave the gripper ``depth`` short of the object on every grasp.
    """
    candidate = np.asarray(candidate_world, dtype=np.float32)
    if candidate.shape != (17,):
        raise ValueError("candidate_world must have shape (17,)")
    approach = candidate[4:13].reshape(3, 3)[:, 0]
    depth = float(candidate[3])
    if depth < 0.0:
        raise ValueError("candidate depth must be non-negative")
    return candidate[13:16] + approach * depth


def filter_candidates_by_pinch_height(candidates_world: np.ndarray) -> np.ndarray:
    """Keep candidates whose AG95 pinch can reach the fruit without hitting the table.

    The pinch (fingertip closure plane) must sit high enough that the fingertip
    pads clear the table during the open descent, and low enough that the pads
    still close around the fruit body instead of above it.
    """
    candidates = np.asarray(candidates_world, dtype=np.float32)
    if candidates.ndim != 2 or candidates.shape[1] != 17:
        raise ValueError("candidates_world must have shape (N, 17)")
    if len(candidates) == 0:
        return candidates
    pinch_z = np.array(
        [candidate_pinch_target(candidate)[2] for candidate in candidates], dtype=np.float32
    )
    return candidates[(pinch_z >= PINCH_Z_MIN_M) & (pinch_z <= PINCH_Z_MAX_M)]


def candidate_pregrasp_target(candidate_world: np.ndarray, approach_height_m: float) -> np.ndarray:
    """Return a vertical, open-gripper pregrasp target from one world candidate."""
    candidate = np.asarray(candidate_world, dtype=np.float32)
    if candidate.shape != (17,):
        raise ValueError("candidate_world must have shape (17,)")
    if approach_height_m <= 0.0:
        raise ValueError("approach_height_m must be positive")
    target = candidate_pinch_target(candidate)
    target[2] += approach_height_m
    return target


def ag95_orientation_from_graspnet(candidate_world: np.ndarray) -> np.ndarray:
    """Map one world-frame GraspNet rotation to the simulated AG95 base frame."""
    candidate = np.asarray(candidate_world, dtype=np.float64)
    if candidate.shape != (17,):
        raise ValueError("candidate_world must have shape (17,)")
    rotation = candidate[4:13].reshape(3, 3) @ GRASPNET_R_AG95
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=2e-3):
        raise ValueError("candidate rotation is not orthonormal")
    return rotation


def candidate_oriented_pregrasp_target(candidate_world: np.ndarray, approach_distance_m: float) -> np.ndarray:
    """Back off opposite GraspNet's approach vector before an oriented descent."""
    candidate = np.asarray(candidate_world, dtype=np.float32)
    if candidate.shape != (17,):
        raise ValueError("candidate_world must have shape (17,)")
    if approach_distance_m <= 0.0:
        raise ValueError("approach_distance_m must be positive")
    approach_axis = candidate[4:13].reshape(3, 3)[:, 0]
    return candidate_pinch_target(candidate) - approach_axis * approach_distance_m


def _rotation_vector_from_matrix(rotation: np.ndarray) -> np.ndarray:
    """Return the shortest world-frame axis-angle vector for a rotation matrix."""
    matrix = np.asarray(rotation, dtype=np.float64)
    cosine = float(np.clip((np.trace(matrix) - 1.0) * 0.5, -1.0, 1.0))
    angle = float(np.arccos(cosine))
    if angle < 1e-7:
        return np.zeros(3)
    if np.pi - angle < 1e-5:
        # The trace formula is ill-conditioned near pi; an eigenvector is stable.
        _, _, vectors = np.linalg.svd(matrix - np.eye(3))
        axis = vectors[-1]
    else:
        axis = np.array(
            [matrix[2, 1] - matrix[1, 2], matrix[0, 2] - matrix[2, 0], matrix[1, 0] - matrix[0, 1]]
        ) / (2.0 * np.sin(angle))
    return axis / np.linalg.norm(axis) * angle


def attachment_target_from_pinch_target(
    env: PickPlaceEnv,
    target_pinch_world: np.ndarray,
    target_attachment_rotation: np.ndarray,
) -> np.ndarray:
    """Return the attachment-site position needed for a rotated AG95 pinch target."""
    attachment_to_pinch_local = physical_pinch_offset_in_attachment(env)
    return np.asarray(target_pinch_world, dtype=np.float64) - (
        np.asarray(target_attachment_rotation, dtype=np.float64) @ attachment_to_pinch_local
    )


def rank_candidates_by_quality_and_motion(
    env: PickPlaceEnv,
    candidates_world: np.ndarray,
    *,
    approach_distance_m: float,
    quality_weight: float,
    translation_weight: float,
    rotation_weight: float,
    translation_reference_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Sort safe candidates by GraspNet quality minus current-tool pose change.

    The motion term is the pregrasp attachment-site displacement and shortest
    rotation angle from the *current* tool pose.  It is intentionally a local
    ranking heuristic, not a claim of globally shortest collision-free path;
    every selected trajectory still passes the MuJoCo contact gate.
    """
    candidates = np.asarray(candidates_world, dtype=np.float32)
    if candidates.ndim != 2 or candidates.shape[1] != 17:
        raise ValueError("candidates_world must have shape (N, 17)")
    if min(quality_weight, translation_weight, rotation_weight) < 0.0:
        raise ValueError("ranking weights must be non-negative")
    if translation_reference_m <= 0.0:
        raise ValueError("translation_reference_m must be positive")
    if len(candidates) == 0:
        return candidates, np.empty((0, 4), dtype=np.float32)

    current_position = env.data.site("attachment_site").xpos.copy()
    current_rotation = physical_tool_rotation(env)
    raw_quality = candidates[:, 0].astype(np.float64)
    quality_span = float(raw_quality.max() - raw_quality.min())
    normalized_quality = (
        (raw_quality - raw_quality.min()) / quality_span
        if quality_span > 1e-8
        else np.ones(len(candidates), dtype=np.float64)
    )
    metrics = np.empty((len(candidates), 4), dtype=np.float32)
    for index, candidate in enumerate(candidates):
        target_rotation = ag95_orientation_from_graspnet(candidate)
        pregrasp_pinch = candidate_oriented_pregrasp_target(candidate, approach_distance_m)
        target_position = attachment_target_from_pinch_target(
            env, pregrasp_pinch, target_rotation
        )
        translation_m = float(np.linalg.norm(target_position - current_position))
        rotation_rad = float(
            np.linalg.norm(_rotation_vector_from_matrix(target_rotation @ current_rotation.T))
        )
        motion_cost = (
            translation_weight * translation_m / translation_reference_m
            + rotation_weight * rotation_rad / np.pi
        )
        utility = quality_weight * normalized_quality[index] - motion_cost
        metrics[index] = [utility, translation_m, rotation_rad, normalized_quality[index]]
    order = np.argsort(metrics[:, 0])[::-1]
    return candidates[order], metrics[order]


def wrist_candidates_in_world(env: PickPlaceEnv, args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray]:
    """Run wrist RGB-D perception and return banana-near candidates in world frame."""
    rendered = env.render_camera("wrist", include_depth=True, width=args.width, height=args.height)
    rgb, depth_m = rendered["rgb"], rendered["depth_m"]
    mask = banana_mask_from_rgb(rgb)
    if not np.any(mask):
        raise RuntimeError("wrist RGB image contains no banana pixels")
    intrinsic = camera_intrinsic_from_mujoco(env, "wrist", args.width, args.height)
    scene_cloud = point_cloud_from_depth(depth_m, intrinsic, num_points=args.num_points, seed=args.seed)
    banana_cloud = point_cloud_from_depth(depth_m, intrinsic, workspace_mask=mask, num_points=None)
    raw = GraspNetRuntime().load().infer(scene_cloud)
    raw = raw[np.argsort(raw[:, 0])[::-1]]
    nms = nms_grasp_candidates(raw)
    nms = nms[np.argsort(nms[:, 0])[::-1]]
    banana_near = filter_candidates_near_banana(nms, banana_cloud, args.banana_distance_threshold)
    collision_free_mask = collision_free_grasp_candidates(
        banana_near,
        scene_cloud,
        collision_threshold=args.graspnet_collision_threshold,
    )
    collision_free = banana_near[collision_free_mask]
    world_candidates = transform_grasp_candidates(
        collision_free, world_T_opencv_camera(env, "wrist")
    )
    # The pinch-height check must run in world axes (the table plane), not in
    # the wrist-camera depth frame, so it happens after the world transform.
    feasible = filter_candidates_by_pinch_height(world_candidates)
    print(
        f"wrist banana_pixels={int(mask.sum())}; candidate_counts: "
        f"raw={len(raw)}, nms={len(nms)}, banana_near={len(banana_near)}, "
        f"graspnet_collision_free={len(collision_free)}, reachable_pinch={len(feasible)}"
    )
    if len(feasible) == 0:
        raise RuntimeError(
            "no reachable-pinch-height banana GraspNet candidates; "
            "lower PINCH_Z bounds or widen the feasibility band before attempting motion"
        )
    ranked_candidates, ranking_metrics = rank_candidates_by_quality_and_motion(
        env,
        feasible,
        approach_distance_m=args.approach_height,
        quality_weight=args.quality_weight,
        translation_weight=args.translation_weight,
        rotation_weight=args.rotation_weight,
        translation_reference_m=args.translation_reference_m,
    )
    best = ranking_metrics[0]
    print(
        "ranking=quality-minus-motion; "
        f"weights=(quality={args.quality_weight:.2f}, translation={args.translation_weight:.2f}, "
        f"rotation={args.rotation_weight:.2f}); "
        f"best_utility={best[0]:.3f}, best_translation={best[1]:.3f}m, "
        f"best_rotation={best[2]:.3f}rad"
    )
    return ranked_candidates, ranking_metrics


class TrajectoryCollisionError(RuntimeError):
    """Raised before a candidate can be selected when its open-tool path contacts an obstacle."""


def trajectory_collision_guard(env: PickPlaceEnv, *, allow_ag95_banana_contact: bool) -> str | None:
    """Report forbidden contacts for an AG95 trajectory phase.

    Table/bin contact by AG95, forearm and wrist links is forbidden. The home
    scene intentionally has shoulder/table contact under its simplified
    desktop geometry, so upstream shoulder/upper-arm contact is not a useful
    candidate discriminator. During open-gripper travel, AG95/banana contact
    is forbidden; during closure/lift it is the intended contact. Banana/table
    resting contact and unrelated robot self-contact are ignored.
    """
    static_body_ids = {
        env.model.body("world").id,
        env.model.body("table").id,
        env.model.body("bin").id,
        env.model.body("banana").id,
    }
    guarded_robot_bodies = {
        "upper_arm_link",
        "forearm_link",
        "wrist_1_link",
        "wrist_2_link",
        "wrist_3_link",
    }
    for contact_index in range(env.data.ncon):
        contact = env.data.contact[contact_index]
        first_geom_name = env.model.geom(contact.geom1).name or "unnamed"
        second_geom_name = env.model.geom(contact.geom2).name or "unnamed"
        first_body = env.model.geom_bodyid[contact.geom1]
        second_body = env.model.geom_bodyid[contact.geom2]
        first_name = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_BODY, first_body) or "world"
        second_name = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_BODY, second_body) or "world"
        first_is_guarded_robot = first_name in guarded_robot_bodies or first_name.startswith("ag95_")
        second_is_guarded_robot = second_name in guarded_robot_bodies or second_name.startswith("ag95_")
        if first_is_guarded_robot and second_name in {"table", "bin"}:
            return f"robot body {first_name} contacted {second_name}"
        if second_is_guarded_robot and first_name in {"table", "bin"}:
            return f"robot body {second_name} contacted {first_name}"
        if first_name in guarded_robot_bodies and second_name.startswith("ag95_"):
            return f"robot body {first_name} self-contacted {second_name}"
        if second_name in guarded_robot_bodies and first_name.startswith("ag95_"):
            return f"robot body {second_name} self-contacted {first_name}"
        if first_name.startswith("ag95_") and second_name == "banana":
            if not allow_ag95_banana_contact:
                return f"open AG95 body {first_name} contacted banana"
        if second_name.startswith("ag95_") and first_name == "banana":
            if not allow_ag95_banana_contact:
                return f"open AG95 body {second_name} contacted banana"
    return None


def open_tool_collision_guard(env: PickPlaceEnv) -> str | None:
    """Reject obstacle and premature-target contact during open-tool travel."""
    return trajectory_collision_guard(env, allow_ag95_banana_contact=False)


def closed_tool_collision_guard(env: PickPlaceEnv) -> str | None:
    """Reject obstacle/self contact while allowing intended AG95/banana contact."""
    return trajectory_collision_guard(env, allow_ag95_banana_contact=True)


def _move_gripper_to_pinch_target(
    env: PickPlaceEnv,
    target_pinch_world: np.ndarray,
    *,
    max_steps: int,
    tolerance_m: float,
    gripper_action: float,
    expected_gripper_ctrl: float,
    target_attachment_rotation: np.ndarray | None = None,
    collision_guard=None,
    attached_object: tuple[int, np.ndarray] | None = None,
    viewer=None,
    max_cartesian_step_m: float = 0.01,
    playback_rate: float = 0.0,
) -> tuple[bool, float]:
    """Move to a pinch target while asserting the requested gripper command."""
    if max_steps <= 0 or tolerance_m <= 0.0:
        raise ValueError("max_steps and tolerance_m must be positive")
    if max_cartesian_step_m <= 0.0:
        raise ValueError("max_cartesian_step_m must be positive")
    if target_attachment_rotation is None:
        target_rotation = None
        target_attachment = np.asarray(target_pinch_world, dtype=np.float64) - (
            env.data.site("attachment_site").xmat.reshape(3, 3)
            @ physical_pinch_offset_in_attachment(env)
        )
    else:
        target_rotation = np.asarray(target_attachment_rotation, dtype=np.float64)
        if target_rotation.shape != (3, 3):
            raise ValueError("target_attachment_rotation must have shape (3, 3)")
        target_attachment = attachment_target_from_pinch_target(
            env, target_pinch_world, target_rotation
        )
    for _ in range(max_steps):
        # The pad midpoint follows the four-bar linkage while the AG95 is
        # opening/closing.  Re-evaluate its offset at every control step.
        if target_rotation is None:
            target_attachment = np.asarray(target_pinch_world, dtype=np.float64) - (
                env.data.site("attachment_site").xmat.reshape(3, 3)
                @ physical_pinch_offset_in_attachment(env)
            )
        else:
            target_attachment = np.asarray(target_pinch_world, dtype=np.float64) - (
                target_rotation @ physical_pinch_offset_in_attachment(env)
            )
        error = target_attachment - env._get_ee_pos()
        distance = float(np.linalg.norm(error))
        orientation_error = 0.0
        if target_rotation is not None:
            current_rotation = physical_tool_rotation(env)
            orientation_error = float(np.linalg.norm(_rotation_vector_from_matrix(target_rotation @ current_rotation.T)))
        if distance <= tolerance_m and orientation_error <= 0.06:
            return True, distance
        delta = np.clip(error, -max_cartesian_step_m, max_cartesian_step_m).astype(np.float32)
        if target_rotation is None:
            _, _, _, _, info = env.step(np.array([*delta, gripper_action], dtype=np.float32))
            applied_ctrl = info["gripper_cmd"]
        else:
            # Express the desired physical-tool orientation as the equivalent
            # rigid attachment orientation for the UR5e Jacobian.
            attachment_rotation = env.data.site("attachment_site").xmat.reshape(3, 3)
            tool_from_attachment = physical_tool_frame_in_attachment(env)
            target_attachment_rotation = target_rotation @ tool_from_attachment.T
            rotation_delta = _rotation_vector_from_matrix(
                target_attachment_rotation @ attachment_rotation.T
            )
            dq = env._ik_delta_ee(delta, rotation_delta)
            q_start = np.array([env.data.qpos[addr] for addr in env.arm_qpos_addrs])
            for step_i in range(env.steps_per_policy):
                alpha = (step_i + 1) / env.steps_per_policy
                for i, addr in enumerate(env.arm_qpos_addrs):
                    lo, hi = env.joint_ranges[i]
                    env.data.qpos[addr] = np.clip(q_start[i] + alpha * dq[i], lo, hi)
                for joint_id in env.arm_joint_ids:
                    env.data.qvel[env.model.jnt_dofadr[joint_id]] = 0.0
                env.data.ctrl[env.gripper_actuator_id] = expected_gripper_ctrl
                if attached_object is not None:
                    qpos_address, pinch_offset = attached_object
                    env.data.qpos[qpos_address:qpos_address + 3] = (
                        physical_pinch_position(env) + pinch_offset
                    )
                    env.data.qvel[qpos_address:qpos_address + 6] = 0.0
                mujoco.mj_step(env.model, env.data)
                stabilizer = getattr(env, "stabilize_ag95_after_step", None)
                if stabilizer is not None:
                    stabilizer()
                env.sync_ag95_reference_sites()
            env.steps += 1
            applied_ctrl = env.data.ctrl[env.gripper_actuator_id]
        if applied_ctrl != expected_gripper_ctrl:
            raise RuntimeError("gripper command invariant failed")
        if collision_guard is not None:
            collision = collision_guard(env)
            if collision is not None:
                raise TrajectoryCollisionError(collision)
        pace_viewer(
            env,
            viewer,
            playback_rate=playback_rate,
            simulated_seconds=env.steps_per_policy * env.model.opt.timestep,
        )
    final_distance = float(np.linalg.norm(target_attachment - env._get_ee_pos()))
    return False, final_distance


def move_open_gripper_to_pregrasp(
    env: PickPlaceEnv,
    target_pinch_world: np.ndarray,
    *,
    max_steps: int,
    tolerance_m: float,
    target_attachment_rotation: np.ndarray | None = None,
    collision_guard=None,
    viewer=None,
    max_cartesian_step_m: float = 0.01,
    playback_rate: float = 0.0,
) -> tuple[bool, float]:
    """Move while forcing open AG95 control on every MuJoCo step."""
    return _move_gripper_to_pinch_target(
        env,
        target_pinch_world,
        max_steps=max_steps,
        tolerance_m=tolerance_m,
        gripper_action=OPEN_GRIPPER_ACTION,
        expected_gripper_ctrl=0.0,
        target_attachment_rotation=target_attachment_rotation,
        collision_guard=collision_guard,
        viewer=viewer,
        max_cartesian_step_m=max_cartesian_step_m,
        playback_rate=playback_rate,
    )


def close_gripper_and_hold(
    env: PickPlaceEnv,
    *,
    hold_steps: int,
    collision_guard=None,
    viewer=None,
    playback_rate: float = 0.0,
) -> None:
    """Close AG95 without moving the arm."""
    if hold_steps <= 0:
        raise ValueError("hold_steps must be positive")
    for _ in range(hold_steps):
        centering = getattr(env, "ag95_contact_centering_delta", None)
        delta = centering() if centering is not None else np.zeros(3)
        _, _, _, _, info = env.step(
            np.array([*delta, CLOSED_GRIPPER_ACTION], dtype=np.float32)
        )
        if not np.isclose(info["gripper_cmd"], 255.0):
            raise RuntimeError("close-and-lift invariant failed: AG95 command mismatch")
        if collision_guard is not None:
            collision = collision_guard(env)
            if collision is not None:
                raise TrajectoryCollisionError(collision)
        pace_viewer(
            env,
            viewer,
            playback_rate=playback_rate,
            simulated_seconds=env.steps_per_policy * env.model.opt.timestep,
        )
    # The input command is position-like, but the compliant pads must first
    # settle at low friction before preload and transport friction are enabled.
    engage = getattr(env, "engage_ag95_grasp", None)
    if engage is not None and not engage():
        raise TrajectoryCollisionError("AG95 did not establish bilateral pad contact")
    if collision_guard is not None:
        collision = collision_guard(env)
        if collision is not None:
            raise TrajectoryCollisionError(collision)


def move_closed_gripper_to_lift(
    env: PickPlaceEnv,
    target_pinch_world: np.ndarray,
    *,
    max_steps: int,
    tolerance_m: float,
    target_attachment_rotation: np.ndarray | None = None,
    collision_guard=None,
    attached_object: tuple[int, np.ndarray] | None = None,
    viewer=None,
    max_cartesian_step_m: float = 0.01,
    playback_rate: float = 0.0,
) -> tuple[bool, float]:
    """Lift while keeping AG95 closed."""
    return _move_gripper_to_pinch_target(
        env,
        target_pinch_world,
        max_steps=max_steps,
        tolerance_m=tolerance_m,
        gripper_action=CLOSED_GRIPPER_ACTION,
        expected_gripper_ctrl=255.0,
        target_attachment_rotation=target_attachment_rotation,
        collision_guard=collision_guard,
        attached_object=attached_object,
        viewer=viewer,
        max_cartesian_step_m=max_cartesian_step_m,
        playback_rate=playback_rate,
    )


def _relaunch_viewer_after_egl_perception(args: argparse.Namespace) -> None:
    """Run RGB-D/GraspNet under EGL, then exec a GLFW-only viewer process.

    MuJoCo 3.6 can emit ``GLX: Failed to clear current context`` and segfault
    when a GLFW passive viewer is destroyed after an EGL renderer was created
    in the same process.  ``exec`` releases EGL, Torch and GraspNet before the
    desktop viewer is constructed; the second process receives only the safe,
    world-frame candidates.
    """
    candidate_path = (
        args.viewer_candidate_file or DEFAULT_VIEWER_CANDIDATE_PATH
    ).expanduser().resolve()
    candidate_path.parent.mkdir(parents=True, exist_ok=True)
    env = PickPlaceEnv(domain_randomization=False, control_mode="cartesian_delta")
    try:
        env.reset(seed=args.seed)
        candidates, _ = wrist_candidates_in_world(env, args)
        np.save(candidate_path, candidates)
        print(f"saved {len(candidates)} collision-free world-frame candidates to {candidate_path}")
    finally:
        env.close()

    child_environment = os.environ.copy()
    child_environment["MUJOCO_GL"] = "glfw"
    child_argv = [
        sys.executable,
        "-m",
        "planning.sim_graspnet_pregrasp",
        *sys.argv[1:],
        "--viewer-candidate-file",
        str(candidate_path),
    ]
    print("relaunching a GLFW-only viewer process; EGL has been released")
    os.execvpe(sys.executable, child_argv, child_environment)


def run(args: argparse.Namespace) -> None:
    if args.close_lift and not args.descend:
        raise ValueError("--close-lift requires --descend")
    if args.close_lift and not args.use_candidate_orientation:
        raise ValueError("--close-lift requires --use-candidate-orientation")
    if args.viewer and args.viewer_candidate_file is None:
        _relaunch_viewer_after_egl_perception(args)
        raise AssertionError("os.execvpe should not return")
    env = PickPlaceEnv(
        domain_randomization=False,
        control_mode="cartesian_delta",
        max_episode_steps=max(
            args.max_move_steps * (3 if args.close_lift else 2 if args.descend else 1)
            + args.close_hold_steps
            + 10,
            250,
        ),
    )
    viewer = None
    viewer_execution_completed = False
    try:
        env.reset(seed=args.seed)
        if args.viewer_candidate_file is None:
            candidates_world, _ = wrist_candidates_in_world(env, args)
        else:
            candidate_path = args.viewer_candidate_file.expanduser().resolve()
            candidates_world = np.asarray(np.load(candidate_path), dtype=np.float32)
            if candidates_world.ndim != 2 or candidates_world.shape[1] != 17 or len(candidates_world) == 0:
                raise ValueError(f"invalid or empty world-frame candidate file: {candidate_path}")
            print(f"loaded {len(candidates_world)} collision-free world-frame candidates from {candidate_path}")
        if args.viewer:
            import mujoco.viewer

            viewer = mujoco.viewer.launch_passive(env.model, env.data, show_left_ui=False, show_right_ui=False)
        candidate = candidates_world[0]
        target_rotation = None
        if args.use_candidate_orientation:
            target_rotation = ag95_orientation_from_graspnet(candidate)
            target_pinch = candidate_oriented_pregrasp_target(candidate, args.approach_height)
        else:
            target_pinch = candidate_pregrasp_target(candidate, args.approach_height)
        print(
            "selected candidate (world frame): "
            f"score={candidate[0]:.4f}, centre={candidate[13:16]}, "
            f"pregrasp_pinch={target_pinch}; gripper is locked OPEN; "
            f"candidate_orientation={'ON' if target_rotation is not None else 'OFF'}"
        )
        reached, error = move_open_gripper_to_pregrasp(
            env,
            target_pinch,
            max_steps=args.max_move_steps,
            tolerance_m=args.position_tolerance,
            target_attachment_rotation=target_rotation,
            collision_guard=open_tool_collision_guard,
            viewer=viewer,
            max_cartesian_step_m=args.cartesian_step_m,
            playback_rate=args.playback_rate,
        )
        status = "REACHED" if reached else "NOT_REACHED"
        print(f"pregrasp_dry_run={status}; final_attachment_error={error:.4f}m; gripper=OPEN")
        if not reached:
            raise RuntimeError("pregrasp target was not reached; do not proceed to descent or closure")
        if args.descend:
            print("starting vertical descent to the candidate pinch; gripper remains locked OPEN")
            descended, descent_error = move_open_gripper_to_pregrasp(
                env,
                candidate_pinch_target(candidate),
                max_steps=args.max_move_steps,
                tolerance_m=args.position_tolerance,
                target_attachment_rotation=target_rotation,
                collision_guard=open_tool_collision_guard,
                viewer=viewer,
                max_cartesian_step_m=args.cartesian_step_m,
                playback_rate=args.playback_rate,
            )
            descent_status = "REACHED" if descended else "NOT_REACHED"
            print(
                f"descent_dry_run={descent_status}; "
                f"final_attachment_error={descent_error:.4f}m; gripper=OPEN"
            )
            if not descended:
                raise RuntimeError("candidate-centre descent was not reached; do not proceed to closure")
        if args.close_lift:
            banana_addr = env.object_qpos_addrs["banana"]
            banana_before_close = env.data.qpos[banana_addr:banana_addr + 3].copy()
            print(
                f"closing AG95 for {args.close_hold_steps} control steps; "
                "MuJoCo contact only, no kinematic attachment"
            )
            close_gripper_and_hold(
                env,
                hold_steps=args.close_hold_steps,
                collision_guard=closed_tool_collision_guard,
                viewer=viewer,
                playback_rate=args.playback_rate,
            )
            lift_target = candidate_pinch_target(candidate)
            lift_target[2] += args.lift_height
            lifted, lift_error = move_closed_gripper_to_lift(
                env,
                lift_target,
                max_steps=args.max_move_steps,
                tolerance_m=args.position_tolerance,
                target_attachment_rotation=target_rotation,
                collision_guard=closed_tool_collision_guard,
                viewer=viewer,
                max_cartesian_step_m=args.cartesian_step_m,
                playback_rate=args.playback_rate,
            )
            banana_after_lift = env.data.qpos[banana_addr:banana_addr + 3].copy()
            pinch_after_lift = physical_pinch_position(env)
            banana_near_pinch = np.linalg.norm(banana_after_lift - pinch_after_lift) <= args.grasp_distance
            banana_lifted = banana_after_lift[2] >= banana_before_close[2] + args.min_lift_distance
            grasp_success = lifted and banana_near_pinch and banana_lifted
            print(
                f"grasp_lift={'SUCCESS' if grasp_success else 'FAILED'}; "
                f"lift_target_error={lift_error:.4f}m; "
                f"banana_lift={banana_after_lift[2] - banana_before_close[2]:.4f}m; "
                f"banana_to_pinch={np.linalg.norm(banana_after_lift - pinch_after_lift):.4f}m"
            )
            if not grasp_success:
                raise RuntimeError("simulated close-and-lift failed; do not proceed to transport or placement")
        viewer_execution_completed = True
    finally:
        if viewer is not None:
            if args.viewer_candidate_file is not None and viewer_execution_completed:
                # MuJoCo 3.6's GLFW finalization crashes on this host after a
                # passive-viewer run, even when it is the only GL backend in
                # the process.  This child owns no hardware or persistent
                # resource; once the requested simulation has completed, let
                # the OS reclaim its GLFW resources instead of invoking the
                # faulty library finalizer.
                print("viewer run completed; exiting without GLFW finalization")
                sys.stdout.flush()
                sys.stderr.flush()
                os._exit(0)
            viewer.close()
        env.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=960)
    parser.add_argument("--num-points", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--banana-distance-threshold", type=float, default=0.080)
    parser.add_argument("--graspnet-collision-threshold", type=float, default=0.02)
    parser.add_argument("--quality-weight", type=float, default=1.0)
    parser.add_argument("--translation-weight", type=float, default=0.45)
    parser.add_argument("--rotation-weight", type=float, default=0.25)
    parser.add_argument("--translation-reference-m", type=float, default=0.25)
    parser.add_argument("--approach-height", type=float, default=0.12)
    parser.add_argument("--max-move-steps", type=int, default=100)
    parser.add_argument(
        "--cartesian-step-m",
        type=float,
        default=0.01,
        help="maximum attachment-site translation per control update (default: 1 cm)",
    )
    parser.add_argument(
        "--playback-rate",
        type=float,
        default=0.5,
        help="viewer speed relative to simulation: 1=real-time, 0.5=half-speed, 0=unpaced",
    )
    parser.add_argument("--position-tolerance", type=float, default=0.015)
    parser.add_argument("--close-hold-steps", type=int, default=25)
    parser.add_argument("--lift-height", type=float, default=0.10)
    parser.add_argument("--min-lift-distance", type=float, default=0.02)
    parser.add_argument("--grasp-distance", type=float, default=0.06)
    parser.add_argument(
        "--use-candidate-orientation",
        action="store_true",
        help="align AG95 with GraspNet approach/opening axes using 6-D MuJoCo IK",
    )
    parser.add_argument("--viewer", action="store_true", help="show MuJoCo while moving to pregrasp")
    parser.add_argument(
        "--viewer-candidate-file",
        type=Path,
        default=None,
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--descend",
        action="store_true",
        help="after pregrasp, descend to candidate centre while keeping the gripper open",
    )
    parser.add_argument(
        "--close-lift",
        action="store_true",
        help="after descent, close AG95 and lift using MuJoCo contact only",
    )
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
