"""Lightweight tests for the non-ROS GraspNet bridge; no model load required."""

import numpy as np

from planning.graspnet_runtime import (
    DEFAULT_GRASPNET_ROOT,
    GraspNetConfig,
    collision_free_grasp_candidates,
    nms_grasp_candidates,
    point_cloud_from_depth,
    verify_graspnet_assets,
)


def test_existing_checkpoint_is_referenced_in_place():
    report = verify_graspnet_assets()
    assert report["root"] == DEFAULT_GRASPNET_ROOT
    assert report["checkpoint"] == DEFAULT_GRASPNET_ROOT / "checkpoint-rs.tar"
    assert report["checkpoint_bytes"] > 0
    assert report["copies_checkpoint"] is False


def test_point_cloud_backprojection_and_sampling():
    depth_m = np.array([[0.0, 1.0], [2.0, 3.0]], dtype=np.float32)
    intrinsic = np.array([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 1.0]])
    mask = np.array([[False, True], [True, True]])
    cloud = point_cloud_from_depth(depth_m, intrinsic, workspace_mask=mask, num_points=6, seed=1)
    assert cloud.shape == (6, 3)
    assert cloud.dtype == np.float32
    assert set(np.unique(cloud[:, 2])).issubset({1.0, 2.0, 3.0})


def test_point_cloud_rejects_empty_mask():
    depth_m = np.ones((2, 2), dtype=np.float32)
    intrinsic = np.eye(3, dtype=np.float32)
    try:
        point_cloud_from_depth(depth_m, intrinsic, workspace_mask=np.zeros((2, 2), dtype=bool))
    except ValueError as exc:
        assert "no valid depth points" in str(exc)
    else:
        raise AssertionError("an empty workspace mask must fail")


def test_point_cloud_can_retain_all_semantic_mask_points():
    depth_m = np.ones((2, 2), dtype=np.float32)
    intrinsic = np.eye(3, dtype=np.float32)
    mask = np.array([[True, False], [True, False]])
    cloud = point_cloud_from_depth(depth_m, intrinsic, workspace_mask=mask, num_points=None)
    assert cloud.shape == (2, 3)


def test_nms_rejects_invalid_candidate_shape_before_importing_extension():
    try:
        nms_grasp_candidates(np.zeros((4, 16), dtype=np.float32))
    except ValueError as exc:
        assert "shape (N, 17)" in str(exc)
    else:
        raise AssertionError("invalid GraspNet candidate shape must fail")


def test_model_free_collision_filter_rejects_finger_volume_but_keeps_opening():
    candidates = np.zeros((2, 17), dtype=np.float32)
    candidates[:, 1:4] = [0.04, 0.02, 0.02]
    candidates[:, 4:13] = np.eye(3, dtype=np.float32).reshape(-1)
    candidates[1, 13] = 1.0
    # First point lies in the left-finger volume. Second lies in the intended
    # open interior and must not be treated as a collision.
    safe = collision_free_grasp_candidates(
        candidates,
        np.array([[0.01, -0.03, 0.0], [1.01, 0.0, 0.0]], dtype=np.float32),
        voxel_size_m=0.005,
        collision_threshold=0.0,
    )
    assert safe.tolist() == [False, True]


if __name__ == "__main__":
    test_existing_checkpoint_is_referenced_in_place()
    test_point_cloud_backprojection_and_sampling()
    test_point_cloud_rejects_empty_mask()
    test_point_cloud_can_retain_all_semantic_mask_points()
    test_nms_rejects_invalid_candidate_shape_before_importing_extension()
    test_model_free_collision_filter_rejects_finger_volume_but_keeps_opening()
    print("GraspNet runtime tests passed")
