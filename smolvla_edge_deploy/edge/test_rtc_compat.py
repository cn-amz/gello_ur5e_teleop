import numpy as np

from smolvla_edge_deploy.edge.rtc_compat import (
    build_prefix_mask,
    detect_rtc_support,
)


def test_legacy_model_is_not_reported_as_rtc():
    support = detect_rtc_support(["x_t", "timestep"], [])
    assert support["model_rtc"] is False


def test_rtc_requires_both_leftover_and_mask():
    support = detect_rtc_support(
        ["x_t", "timestep", "prev_chunk_left_over", "prev_chunk_mask"], []
    )
    assert support["model_rtc"] is True


def test_prefix_mask_has_expected_linear_schedule():
    mask = build_prefix_mask(23, inference_delay=5, execution_horizon=10, total=50)
    assert mask.shape == (50,)
    assert np.allclose(mask[:5], 1.0)
    assert np.all(mask[5:10] < 1.0)
    assert np.all(mask[10:] == 0.0)
    assert np.all(build_prefix_mask(0, 0, 10, 50) == 0.0)
