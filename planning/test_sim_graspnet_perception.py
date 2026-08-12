"""Pure-numpy checks for the simulation GraspNet perception entry point."""

import numpy as np

from planning.sim_graspnet_perception import (
    banana_mask_from_rgb,
    banana_principal_axis_endpoints,
    filter_candidates_near_banana,
    transform_grasp_candidates,
    world_T_opencv_from_mujoco_camera_pose,
)


class _FakeSite:
    def __init__(self, position, rotation):
        self.xpos = np.asarray(position, dtype=np.float64)
        self.xmat = np.asarray(rotation, dtype=np.float64).reshape(-1)


class _FakeData:
    def __init__(self):
        self._sites = {
            "attachment_site": _FakeSite([0.0, 0.0, 0.0], np.eye(3)),
            "gripper_pinch": _FakeSite([0.0, 0.0, 0.1841352], np.eye(3)),
        }

    def site(self, name):
        return self._sites[name]


class _FakeEnv:
    data = _FakeData()


def test_banana_yellow_is_selected_but_table_brown_is_rejected():
    rgb = np.array([[[237, 199, 20], [115, 77, 46], [255, 255, 255]]], dtype=np.uint8)
    mask = banana_mask_from_rgb(rgb)
    assert mask.tolist() == [[True, False, False]]


def test_candidates_are_filtered_by_banana_cloud_distance():
    candidates = np.zeros((2, 17), dtype=np.float32)
    candidates[:, 4:13] = np.eye(3, dtype=np.float32).reshape(-1)
    candidates[0, 13:16] = [0.01, 0.0, 0.0]
    candidates[1, 13:16] = [0.20, 0.0, 0.0]
    filtered = filter_candidates_near_banana(
        candidates, np.array([[0.0, 0.0, 0.0]], dtype=np.float32), 0.05
    )
    assert filtered.shape == (1, 17)
    assert np.allclose(filtered[0, 13:16], [0.01, 0.0, 0.0])


def test_banana_pca_endpoints_are_the_visible_long_axis_extrema():
    cloud = np.array(
        [[-2.0, 0.0, 0.0], [-1.0, 0.1, 0.0], [1.0, -0.1, 0.0], [2.0, 0.0, 0.0]],
        dtype=np.float32,
    )
    axis, endpoint_a, endpoint_b = banana_principal_axis_endpoints(cloud)
    assert abs(axis[0]) > 0.99
    assert np.allclose(endpoint_a, [-2.0, 0.0, 0.0])
    assert np.allclose(endpoint_b, [2.0, 0.0, 0.0])


def test_mujoco_camera_basis_is_converted_to_opencv_before_world_transform():
    transform = world_T_opencv_from_mujoco_camera_pose(
        np.array([1.0, 2.0, 3.0]), np.eye(3)
    )
    candidate = np.zeros((1, 17), dtype=np.float32)
    candidate[:, 4:13] = np.eye(3, dtype=np.float32).reshape(-1)
    candidate[0, 13:16] = [0.1, 0.2, 0.3]
    converted = transform_grasp_candidates(candidate, transform)
    # OpenCV forward is MuJoCo camera -Z; OpenCV down is MuJoCo camera -Y.
    assert np.allclose(converted[0, 13:16], [1.1, 1.8, 2.7])
    assert np.allclose(converted[0, 4:13].reshape(3, 3), np.diag([1.0, -1.0, -1.0]))


def test_motion_aware_ranking_prefers_shorter_pose_when_quality_is_equal():
    from planning.sim_graspnet_pregrasp import rank_candidates_by_quality_and_motion

    candidates = np.zeros((2, 17), dtype=np.float32)
    candidates[:, 0] = 0.5
    candidates[:, 4:13] = np.eye(3, dtype=np.float32).reshape(-1)
    # The pregrasp backs 50 mm along candidate X, while AG95's pinch offset
    # maps to +X under the candidate-to-AG95 conversion. Candidate 0 therefore
    # makes its attachment target exactly the fake current pose; candidate 1
    # needs an additional 300 mm translation.
    candidates[0, 13:16] = [0.2341352, 0.0, 0.0]
    candidates[1, 13:16] = [0.5341352, 0.0, 0.0]
    ranked, metrics = rank_candidates_by_quality_and_motion(
        _FakeEnv(),
        candidates,
        approach_distance_m=0.05,
        quality_weight=1.0,
        translation_weight=1.0,
        rotation_weight=0.0,
        translation_reference_m=0.25,
    )
    assert np.allclose(ranked[0, 13:16], candidates[0, 13:16])
    assert metrics[0, 1] < metrics[1, 1]


if __name__ == "__main__":
    test_banana_yellow_is_selected_but_table_brown_is_rejected()
    test_candidates_are_filtered_by_banana_cloud_distance()
    test_banana_pca_endpoints_are_the_visible_long_axis_extrema()
    test_mujoco_camera_basis_is_converted_to_opencv_before_world_transform()
    test_motion_aware_ranking_prefers_shorter_pose_when_quality_is_equal()
    print("Simulation GraspNet perception tests passed")
