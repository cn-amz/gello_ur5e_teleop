"""Offline contracts for latency-compensated action chunks."""

from pathlib import Path
import sys

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from smolvla_edge_deploy.edge.autonomy_types import InferenceResult
from smolvla_edge_deploy.edge.scheduler import (
    ActionChunkScheduler,
    InvalidActionChunk,
    StaleActionChunk,
)


def assert_raises(expected_exception, callback, *args, **kwargs):
    """Assert a callback raises exactly the contract's exception type."""
    try:
        callback(*args, **kwargs)
    except expected_exception:
        return
    except Exception as exc:
        raise AssertionError(
            f"expected {expected_exception.__name__}, got {type(exc).__name__}"
        ) from exc
    raise AssertionError(f"expected {expected_exception.__name__} to be raised")


def result(observed_ns, finished_ns, chunk=None):
    if chunk is None:
        chunk = np.arange(50 * 7, dtype=np.float32).reshape(50, 7)
    return InferenceResult(
        chunk=chunk,
        observed_ns=observed_ns,
        started_ns=observed_ns + 1,
        finished_ns=finished_ns,
    )


def indexed_chunk():
    chunk = np.zeros((50, 7), dtype=np.float32)
    chunk[:, 0] = np.arange(50, dtype=np.float32)
    chunk[:, 6] = np.arange(50, dtype=np.float32) / 50.0
    return chunk


def test_new_block_blends_from_seed_and_samples_policy_time_continuously():
    scheduler = ActionChunkScheduler(control_dt_ns=20_000_000)
    scheduler.seed(np.zeros(6), at_ns=0)
    chunk = indexed_chunk()

    publication = scheduler.publish(result(0, 220_000_000, chunk), 220_000_000)
    first = scheduler.next_action_at(220_000_000)
    middle = scheduler.next_action_at(320_000_000)
    complete = scheduler.next_action_at(420_000_000)

    assert publication.first_action_index == 11
    assert first.blend_weight == 0.0
    assert first.action[0] == 0.0
    assert middle.incoming_joint_target[0] == 16.0
    assert middle.blend_weight == 0.5
    assert middle.action[0] == 8.0
    assert complete.blend_weight == 1.0
    assert complete.action[0] == 21.0
    assert middle.action[6] == chunk[16, 6]


def test_publish_skips_actions_expired_during_236ms_inference():
    scheduler = ActionChunkScheduler(control_dt_ns=20_000_000)
    scheduler.seed(np.zeros(6), at_ns=0)
    publication = scheduler.publish(result(0, 236_000_000), 236_000_000)
    assert publication.first_action_index == 12
    assert np.isclose(scheduler.next_action_at(436_000_000).action[0], 152.6)


def test_publish_rejects_result_with_no_unexpired_action():
    scheduler = ActionChunkScheduler(control_dt_ns=20_000_000)
    scheduler.seed(np.zeros(6), at_ns=0)
    assert_raises(
        StaleActionChunk,
        scheduler.publish,
        result(0, 1_000_000_000),
        1_000_000_000,
    )


def test_dispatch_fast_forwards_after_a_control_loop_stall():
    scheduler = ActionChunkScheduler(control_dt_ns=20_000_000)
    scheduler.seed(np.zeros(6), at_ns=0)
    scheduler.publish(result(0, 1), 1)
    # A stalled loop samples the action plan at the current global time.
    assert scheduler.next_action_at(300_000_000).action[0] == 105
    assert scheduler.next_action_at(400_000_000).action[0] == 140


def test_dispatch_rejects_a_chunk_that_expires_while_the_loop_is_stalled():
    scheduler = ActionChunkScheduler(control_dt_ns=20_000_000)
    scheduler.seed(np.zeros(6), at_ns=0)
    scheduler.publish(result(0, 1), 1)
    assert_raises(StaleActionChunk, scheduler.next_action_at, 1_000_000_000)


def test_publish_rejects_invalid_data_and_older_result():
    scheduler = ActionChunkScheduler(control_dt_ns=20_000_000)
    scheduler.seed(np.zeros(6), at_ns=0)
    assert_raises(
        InvalidActionChunk,
        scheduler.publish,
        result(0, 20_000_000, np.zeros((50, 6), np.float32)),
        0,
    )
    scheduler.publish(result(100, 20_000_100), 100)
    assert scheduler.publish(result(99, 20_000_099), 100) is None


def test_new_publish_during_blend_uses_the_current_composite_as_its_outgoing_path():
    scheduler = ActionChunkScheduler(control_dt_ns=20_000_000)
    scheduler.seed(np.zeros(6), at_ns=0)
    old = np.zeros((50, 7), np.float32); old[:, :6] = 10.0
    new = np.zeros((50, 7), np.float32); new[:, :6] = 30.0
    scheduler.publish(result(0, 220_000_000, old), 220_000_000)
    assert scheduler.next_action_at(320_000_000).action[0] == 5.0

    scheduler.publish(result(320_000_000, 320_000_000, new), 320_000_000)
    restart = scheduler.next_action_at(320_000_000)
    halfway = scheduler.next_action_at(420_000_000)
    assert restart.action[0] == 5.0
    assert halfway.action[0] == 20.0


def test_completed_blend_does_not_sample_an_expired_outgoing_block():
    scheduler = ActionChunkScheduler(control_dt_ns=20_000_000)
    scheduler.seed(np.zeros(6), at_ns=0)
    old = np.zeros((50, 7), np.float32); old[:, :6] = 10.0
    new = np.zeros((50, 7), np.float32); new[:, :6] = 30.0
    scheduler.publish(result(0, 0, old), 0)
    scheduler.publish(result(780_000_000, 780_000_000, new), 780_000_000)

    assert scheduler.next_action_at(1_000_000_000).action[0] == 30.0


def test_publish_rejects_a_blend_when_the_active_path_expires_before_it_ends():
    scheduler = ActionChunkScheduler(control_dt_ns=20_000_000)
    scheduler.seed(np.zeros(6), at_ns=0)
    old = np.zeros((50, 7), np.float32); old[:, :6] = 10.0
    new = np.zeros((50, 7), np.float32); new[:, :6] = 30.0
    scheduler.publish(result(0, 0, old), 0)

    assert_raises(
        StaleActionChunk,
        scheduler.publish,
        result(900_000_000, 900_000_000, new),
        900_000_000,
    )

    still_active = scheduler.next_action_at(900_000_000)
    assert still_active.block_id == 0
    assert still_active.action[0] == 10.0


def test_publish_rejects_finite_values_that_overflow_float32_actions():
    scheduler = ActionChunkScheduler(control_dt_ns=20_000_000)
    huge = np.full((50, 7), 1e100, dtype=np.float64)

    assert_raises(InvalidActionChunk, scheduler.publish, result(0, 0, huge), 0)


def test_seed_rejects_finite_values_that_overflow_float32_actions():
    scheduler = ActionChunkScheduler(control_dt_ns=20_000_000)

    assert_raises(
        InvalidActionChunk,
        scheduler.seed,
        np.full(6, 1e100, dtype=np.float64),
        at_ns=0,
    )


def test_scheduler_still_rejects_invalid_old_and_expired_chunks():
    scheduler = ActionChunkScheduler(control_dt_ns=20_000_000)
    scheduler.seed(np.zeros(6), at_ns=0)
    assert_raises(
        InvalidActionChunk,
        scheduler.publish,
        result(0, 0, np.zeros((50, 6), np.float32)),
        0,
    )
    scheduler.publish(result(100, 100, np.zeros((50, 7), np.float32)), 100)
    assert scheduler.publish(result(99, 99, np.zeros((50, 7), np.float32)), 100) is None
    assert_raises(StaleActionChunk, scheduler.next_action_at, 1_100_000_000)


if __name__ == "__main__":
    test_new_block_blends_from_seed_and_samples_policy_time_continuously()
    test_publish_skips_actions_expired_during_236ms_inference()
    test_publish_rejects_result_with_no_unexpired_action()
    test_dispatch_fast_forwards_after_a_control_loop_stall()
    test_dispatch_rejects_a_chunk_that_expires_while_the_loop_is_stalled()
    test_publish_rejects_invalid_data_and_older_result()
    test_new_publish_during_blend_uses_the_current_composite_as_its_outgoing_path()
    test_completed_blend_does_not_sample_an_expired_outgoing_block()
    test_publish_rejects_a_blend_when_the_active_path_expires_before_it_ends()
    test_publish_rejects_finite_values_that_overflow_float32_actions()
    test_seed_rejects_finite_values_that_overflow_float32_actions()
    test_scheduler_still_rejects_invalid_old_and_expired_chunks()
    print("PASS latency-compensated action scheduling")
