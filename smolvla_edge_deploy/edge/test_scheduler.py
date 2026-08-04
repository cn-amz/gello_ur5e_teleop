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


def result(observed_ns, finished_ns, chunk=None):
    if chunk is None:
        chunk = np.arange(50 * 7, dtype=np.float32).reshape(50, 7)
    return InferenceResult(
        chunk=chunk,
        observed_ns=observed_ns,
        started_ns=observed_ns + 1,
        finished_ns=finished_ns,
    )


def test_publish_skips_actions_expired_during_236ms_inference():
    scheduler = ActionChunkScheduler(control_dt_ns=20_000_000)
    assert scheduler.publish(result(0, 236_000_000)) == 12
    assert np.array_equal(scheduler.next_action(), np.arange(84, 91))
    assert scheduler.active_index == 13


def test_publish_rejects_result_with_no_unexpired_action():
    scheduler = ActionChunkScheduler(control_dt_ns=20_000_000)
    try:
        scheduler.publish(result(0, 1_000_000_000))
    except StaleActionChunk:
        pass
    else:
        raise AssertionError("fully expired chunk must be rejected")


def test_dispatch_fast_forwards_after_a_control_loop_stall():
    scheduler = ActionChunkScheduler(control_dt_ns=20_000_000)
    scheduler.publish(result(0, 1))
    assert scheduler.next_action_at(0)[0] == 7  # publish starts at row 1
    # A 100 ms stall makes rows 2-4 stale.  Row 5 is the first current row.
    assert scheduler.next_action_at(100_000_000)[0] == 35
    assert scheduler.next_action_at(120_000_000)[0] == 42


def test_dispatch_rejects_a_chunk_that_expires_while_the_loop_is_stalled():
    scheduler = ActionChunkScheduler(control_dt_ns=20_000_000)
    scheduler.publish(result(0, 1))
    try:
        scheduler.next_action_at(1_000_000_000)
    except StaleActionChunk:
        pass
    else:
        raise AssertionError("a stalled loop must not replay an expired chunk")


def test_publish_rejects_invalid_data_and_older_result():
    scheduler = ActionChunkScheduler(control_dt_ns=20_000_000)
    try:
        scheduler.publish(result(0, 20_000_000, np.zeros((50, 6), np.float32)))
    except InvalidActionChunk:
        pass
    else:
        raise AssertionError("wrong action shape must be rejected")
    scheduler.publish(result(100, 20_000_100))
    assert scheduler.publish(result(99, 20_000_099)) is None


if __name__ == "__main__":
    test_publish_skips_actions_expired_during_236ms_inference()
    test_publish_rejects_result_with_no_unexpired_action()
    test_dispatch_fast_forwards_after_a_control_loop_stall()
    test_dispatch_rejects_a_chunk_that_expires_while_the_loop_is_stalled()
    test_publish_rejects_invalid_data_and_older_result()
    print("PASS latency-compensated action scheduling")
