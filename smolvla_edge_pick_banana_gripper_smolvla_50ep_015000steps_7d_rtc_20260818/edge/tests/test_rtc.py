#!/usr/bin/env python3
"""RTC edge-layer tests (no GPU needed; driven by the deterministic FakeRuntime).

Covers the required scenarios:
  * inference_delay = 0 / 1 / 5 / 10
  * inference latency > one control tick
  * new chunk must not clobber the old chunk's unconsumed prefix (fallback mode)
  * dispatched action index stays continuous across chunk boundaries
  * with RTC fallback OFF the legacy self_test still passes (slow, opt-in)
  * cross-backend (PyTorch/ONNX/TensorRT) consistency harness (see
    verify_rtc_model.py)
"""
import os
import time

import numpy as np
import pytest

from edge.action_queue import ActionQueue, LatencyTracker
from edge.rtc_compat import RTCAdapter, build_prefix_mask
from edge.inference_worker import InferenceWorker
from edge.scheduler import RTCEdgeScheduler, smoothstep
from edge.tests.fake_model import FakeRuntime

CONTROL_DT = 0.02
IMG = np.zeros((1, 3, 480, 640), dtype=np.float32)
STATE = np.zeros((1, 7), dtype=np.float32)


def make_queue_worker(fake: FakeRuntime, requested="auto", **kw):
    adapter = RTCAdapter(fake, requested=requested)
    queue = ActionQueue(rtc_enabled=adapter.rtc_used)
    worker = InferenceWorker(adapter, queue, control_dt=CONTROL_DT, **kw)
    return adapter, queue, worker


def plain_chunk(fake: FakeRuntime):
    """Compute a fresh plain chunk from the fake (no RTC args)."""
    return fake.compute_action_chunk_full(IMG, IMG, STATE)


# ---------------------------------------------------------------------------
# 1) inference_delay replace semantics: 0 / 1 / 5 / 10
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("delay", [0, 1, 5, 10])
def test_delay_replace_drops_exactly_delay(delay):
    fake = FakeRuntime(rtc_capable=True)
    _, queue, _ = make_queue_worker(fake)
    norm, raw = plain_chunk(fake)   # ramp 0..49

    meta = queue.merge(norm, raw, delay, produced_at=0.0)

    assert queue.rtc_enabled is True
    assert meta["mode"] == "replace"
    assert meta["dropped_steps"] == delay
    assert queue.qsize() == 50 - delay
    # leftover (normalized prefix for the next chunk) is norm[delay:] — check first
    left = queue.get_left_over()
    assert left is not None and left.shape == (50 - delay, 32)
    assert left[0, 0] == pytest.approx(delay)
    # queue rows == normalized[d:][:,:7] with std=1/mean=0 -> row coord starts at `delay`
    assert queue.get()[0] == pytest.approx(delay)


def test_delay_clamped_to_chunk_length():
    fake = FakeRuntime(rtc_capable=True)
    _, queue, _ = make_queue_worker(fake)
    norm, raw = plain_chunk(fake)
    queue.merge(norm, raw, 500)   # latency way beyond the 50-step horizon
    assert queue.qsize() == 0      # nothing left to execute -> underrun territory
    assert queue.get_left_over().shape == (0, 32)


# ---------------------------------------------------------------------------
# 2) inference latency > one control tick -> delay accounting
# ---------------------------------------------------------------------------
def test_delay_from_latency_gt_control_tick():
    _, _, worker = make_queue_worker(FakeRuntime(rtc_capable=True))  # dt=0.02
    assert worker._delay_from_latency(0.045) == 3      # > 20 ms control tick
    assert worker._delay_from_latency(0.005) == 1      # ceil
    assert worker._delay_from_latency(0.0) == 0
    lat = LatencyTracker()
    lat.add(0.045)
    assert worker._delay_from_latency(lat.max()) == 3


def test_worker_measures_and_applies_delay():
    fake = FakeRuntime(rtc_capable=True, latency_s=0.045)
    _, queue, worker = make_queue_worker(fake)
    worker.notify_observation(IMG, IMG, STATE)

    assert worker.process_once() is True
    info = worker.last_info
    # measured latency ~45 ms -> delay = ceil(0.045/0.02) = 3 (indexes_diff also 0 here)
    assert info["inference_delay"] >= 2
    assert info["merge"]["mode"] == "replace"
    assert info["merge"]["dropped_steps"] >= 2
    assert queue.qsize() == 50 - info["merge"]["dropped_steps"]


# ---------------------------------------------------------------------------
# 3) old chunk prefix must not be clobbered (fallback append mode)
# ---------------------------------------------------------------------------
def test_fallback_append_preserves_old_prefix():
    fake = FakeRuntime(rtc_capable=False)          # model has no RTC
    adapter = RTCAdapter(fake, requested="auto")
    queue = ActionQueue(rtc_enabled=adapter.rtc_used)
    assert adapter.rtc_capable is False and adapter.rtc_used is False

    a_norm, a_raw = fake.compute_action_chunk_full(IMG, IMG, STATE)  # ramp 0..49
    queue.merge(a_norm, a_raw, 0)
    for _ in range(20):
        queue.get()                                 # consume 0..19 -> leftover [20..49]
    assert queue.qsize() == 30
    old_leftover = queue.get_processed_left_over()

    b_norm, b_raw = fake.compute_action_chunk_full(IMG, IMG, STATE)  # ramp 50..99
    queue.merge(b_norm, b_raw, 3)                   # delay ignored in append mode

    assert queue.qsize() == 30 + 50
    # The old unconsumed prefix [20..49] is intact at the head of the queue.
    head = queue.get_processed_left_over()[:30]
    assert np.array_equal(head, old_leftover)
    # and the new chunk follows right after it.
    tail = queue.get_processed_left_over()[30:]
    assert tail[0, 0] == pytest.approx(50.0)


def test_rtc_replace_drops_old_prefix_by_design():
    """In true RTC mode the old prefix is intentionally dropped: the model has
    already 'repaired' that overlap via guidance, so continuity comes from the
    model, not from concatenation."""
    fake = FakeRuntime(rtc_capable=True)
    adapter = RTCAdapter(fake, requested="auto")
    queue = ActionQueue(rtc_enabled=adapter.rtc_used)
    a_norm, a_raw = fake.compute_action_chunk_full(IMG, IMG, STATE)
    queue.merge(a_norm, a_raw, 0)
    for _ in range(20):
        queue.get()
    prev = queue.get_left_over()                   # [20..49] normalized

    b_norm, b_raw = fake.compute_action_chunk_full(
        IMG, IMG, STATE, prev_chunk_left_over=prev, inference_delay=0)
    queue.merge(b_norm, b_raw, 0)
    # Old prefix is gone; the queue now holds B (whose head was repaired == old
    # leftover), so continuity is preserved by the repaired content itself.
    assert queue.qsize() == 50
    assert queue.get()[0] == pytest.approx(20.0)   # continues where A left off


# ---------------------------------------------------------------------------
# 4) dispatched action index stays continuous across chunk boundaries
# ---------------------------------------------------------------------------
def test_index_continuity_end_to_end():
    """Real worker thread + control loop, latency > control tick.  The RTC
    merge must drop exactly the actions consumed during inference, so the
    dispatched first-coordinate advances by +1 every tick with no gaps."""
    fake = FakeRuntime(rtc_capable=True, latency_s=0.045)
    adapter, queue, worker = make_queue_worker(fake)
    sched = RTCEdgeScheduler(worker, queue, control_dt=CONTROL_DT, blend_enabled=False)

    # Prime the queue so the control loop never starts with an underrun.
    worker.notify_observation(IMG, IMG, STATE)
    assert worker.process_once() is True
    assert queue.qsize() == 50 - worker.last_info["merge"]["dropped_steps"]

    worker.start()
    dispatched = []
    t_end = time.perf_counter() + 4.0
    while time.perf_counter() < t_end:
        out = sched.step(IMG, IMG, STATE)
        dispatched.append(out["action"][0])
        time.sleep(CONTROL_DT)
    worker.stop()
    worker.join(timeout=2.0)

    assert worker.chunks_produced >= 3, "worker did not produce enough chunks"
    vals = np.array(dispatched)
    deltas = np.diff(vals)
    # no skipped actions: every step advances by exactly 0 (hold) or 1 (next).
    assert (deltas >= -1e-4).all() and (deltas <= 1.0 + 1e-4).all(), (
        f"index discontinuity: deltas {np.unique(deltas)}")
    # and the loop actually consumed several chunks' worth of actions.
    assert len(vals) > 50


def test_fallback_index_continuity_append():
    """Fallback (append) mode: dispatched index is contiguous by construction."""
    fake = FakeRuntime(rtc_capable=False, latency_s=0.0)
    adapter, queue, worker = make_queue_worker(fake)
    sched = RTCEdgeScheduler(worker, queue, control_dt=CONTROL_DT, blend_enabled=False)

    worker.notify_observation(IMG, IMG, STATE)
    worker.process_once()
    dispatched = []
    for _ in range(130):            # 130 ticks consumes across several chunks
        worker.process_once()       # keep the producer fed (fast model)
        out = sched.step(IMG, IMG, STATE)
        dispatched.append(out["action"][0])

    vals = np.array(dispatched)
    assert (np.diff(vals) == 1.0).all(), "append mode must dispatch contiguously"
    assert worker.chunks_produced >= 2


# ---------------------------------------------------------------------------
# 5) fallback OFF: legacy self_test still passes (real ONNX, opt-in/slow)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(
    not os.environ.get("SMOLVLA_RUN_SLOW_TESTS") == "1",
    reason="runs the real 1.2 GB ONNX on CPU (~1 min); set SMOLVLA_RUN_SLOW_TESTS=1",
)
def test_legacy_self_test_still_passes():
    from edge.runtime import SmolVLARuntime
    rt = SmolVLARuntime(
        os.path.join(os.path.dirname(__file__), "..", "..", "onnx"), provider="cpu")
    sup = rt.rtc_support()
    # self_test replays the server-validated PLAIN chunk (norm.npz ref_chunk was
    # recorded with guidance OFF).  Must pass whether or not the model exposes
    # RTC: an RTC model auto-feeds guidance-off inputs on the plain path.
    assert rt.self_test(tol=2e-2) is True
    # RTC-aware call with NO prev must yield the plain chunk for any model type
    # (no prev => mask zeroed => guidance off => identical to compute_action_chunk).
    norm, raw = rt.compute_action_chunk_full(
        rt.ref["img1_ref"], rt.ref["img2_ref"], rt.ref["state_ref"],
        noise=rt.ref["noise_ref"], inference_delay=7, prev_chunk_left_over=None)
    assert np.abs(raw - rt.compute_action_chunk(
        rt.ref["img1_ref"], rt.ref["img2_ref"], rt.ref["state_ref"],
        noise=rt.ref["noise_ref"])).max() < 1e-4


# ---------------------------------------------------------------------------
# 6) support detection + prefix mask + adapter routing
# ---------------------------------------------------------------------------
def test_rtc_support_detection():
    assert RTCAdapter(FakeRuntime(rtc_capable=True), "auto").rtc_used is True
    assert RTCAdapter(FakeRuntime(rtc_capable=False), "auto").rtc_used is False
    a = RTCAdapter(FakeRuntime(rtc_capable=False), "on")
    assert a.rtc_used is False and a.degraded is True


def test_build_prefix_mask():
    m = build_prefix_mask(50, inference_delay=3, execution_horizon=10, total=50)
    assert m.shape == (50,)
    assert (m[:3] == 1.0).all()                       # overlap fully forced
    assert m[3] < 1.0 and m[9] > 0.0 and m[9] < m[3]   # linear ramp down
    assert m[10] == 0.0                                # free region
    m2 = build_prefix_mask(50, 0, 10, 50)
    assert (m2[:0] == 1.0).all() and m2[0] < 1.0


def test_adapter_routes_args_only_when_capable():
    capable = RTCAdapter(FakeRuntime(rtc_capable=True), "auto")
    norm, raw, info = capable.compute_action_chunk_full(
        IMG, IMG, STATE, prev_chunk_left_over=np.zeros((10, 32), np.float32),
        inference_delay=2)
    assert info["rtc_used"] is True and info.get("rtc_args_ignored", False) is False
    assert norm[0, 0] == pytest.approx(0.0)            # prefix repaired

    plain = RTCAdapter(FakeRuntime(rtc_capable=False), "auto")
    norm, raw, info = plain.compute_action_chunk_full(
        IMG, IMG, STATE, prev_chunk_left_over=np.zeros((10, 32), np.float32),
        inference_delay=2)
    assert info["rtc_used"] is False and info["rtc_args_ignored"] is True


# ---------------------------------------------------------------------------
# 7) scheduler underrun + output blending (explicitly NOT RTC)
# ---------------------------------------------------------------------------
def test_scheduler_underrun_holds_last_action():
    fake = FakeRuntime(rtc_capable=True, latency_s=0.05)
    adapter, queue, worker = make_queue_worker(fake)
    sched = RTCEdgeScheduler(worker, queue, control_dt=CONTROL_DT)
    worker.notify_observation(IMG, IMG, STATE)
    worker.process_once()          # one chunk lands (delay 3 -> 47 actions)
    out = sched.step(IMG, IMG, STATE)
    assert out["underrun"] is False
    held = None
    for _ in range(60):            # drain the chunk without refilling -> underruns
        out = sched.step(IMG, IMG, STATE)
        if out["underrun"]:
            held = out["action"]
            assert out["action"] is not None
            assert np.array_equal(out["action"], sched.last_action)  # hold, never invent
    assert held is not None, "expected the queue to drain into underruns"
    assert np.array_equal(held, sched.last_action)


def test_smoothstep_blend_math():
    b = build_prefix_mask  # noqa: F841
    assert smoothstep(np.array([0.0]))[0] == 0.0
    assert smoothstep(np.array([1.0]))[0] == 1.0
    assert abs(smoothstep(np.array([0.5]))[0] - 0.5) < 1e-6
    # monotone
    x = np.linspace(0, 1, 11)
    assert (np.diff(smoothstep(x)) >= 0).all()


def test_rtc_mode_never_blends_output():
    """Output interpolation is the fallback's crutch; a true RTC pipeline must
    never smoothstep the dispatched action."""
    fake = FakeRuntime(rtc_capable=True, latency_s=0.0)
    adapter, queue, worker = make_queue_worker(fake)
    sched = RTCEdgeScheduler(worker, queue, control_dt=CONTROL_DT)  # blend default = not rtc -> off
    assert sched.blend_enabled is False
    worker.notify_observation(IMG, IMG, STATE)
    worker.process_once()
    for _ in range(20):
        out = sched.step(IMG, IMG, STATE)
        assert out.get("blend_started", False) is False
        assert out.get("blend_active", False) is False
