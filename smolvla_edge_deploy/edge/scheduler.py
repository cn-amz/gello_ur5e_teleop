"""Time-aligned composition of fixed-size joint action chunks."""

from dataclasses import dataclass
import math

import numpy as np

from .autonomy_types import InferenceResult


class InvalidActionChunk(ValueError):
    """A model result does not satisfy the fixed action contract."""


class StaleActionChunk(RuntimeError):
    """No trajectory target exists for a requested control instant."""


@dataclass(frozen=True)
class ActionPublication:
    """Audit data for a policy block installed at a control dispatch."""

    block_id: int
    first_action_index: int
    first_action_position: float


@dataclass(frozen=True)
class ScheduledAction:
    """A composite action and the targets used to compose its arm joints."""

    action: np.ndarray
    action_time_ns: int
    block_id: int
    outgoing_block_id: int | None
    blend_weight: float
    outgoing_joint_target: np.ndarray
    incoming_joint_target: np.ndarray


@dataclass(frozen=True)
class _TrajectorySample:
    joints: np.ndarray
    gripper: float
    block_id: int | None


@dataclass(frozen=True)
class _ConstantTrajectory:
    joints: np.ndarray

    def sample(self, at_ns):
        return _TrajectorySample(self.joints.copy(), 0.0, None)

    def covers(self, start_ns, end_ns):
        return True


@dataclass(frozen=True)
class _PolicyBlock:
    block_id: int
    chunk: np.ndarray
    observed_ns: int
    control_dt_ns: int

    def sample(self, at_ns):
        position = (int(at_ns) - self.observed_ns) / self.control_dt_ns
        if position < 0.0 or position > self.chunk.shape[0] - 1:
            raise StaleActionChunk("policy block cannot provide a target at dispatch")

        lower = math.floor(position)
        upper = math.ceil(position)
        fraction = position - lower
        joints = self.chunk[lower, :6] * (1.0 - fraction) + self.chunk[upper, :6] * fraction
        gripper = float(self.chunk[min(upper, self.chunk.shape[0] - 1), 6])
        return _TrajectorySample(joints.astype(np.float64, copy=True), gripper, self.block_id)

    def covers(self, start_ns, end_ns):
        first_ns = self.observed_ns
        last_ns = self.observed_ns + (self.chunk.shape[0] - 1) * self.control_dt_ns
        return first_ns <= int(start_ns) and int(end_ns) <= last_ns


@dataclass(frozen=True)
class _BlendTrajectory:
    outgoing: object
    incoming: _PolicyBlock
    started_ns: int
    ends_ns: int

    def sample(self, at_ns):
        if int(at_ns) >= self.ends_ns:
            return self.incoming.sample(at_ns)
        outgoing = self.outgoing.sample(at_ns)
        incoming = self.incoming.sample(at_ns)
        span_ns = self.ends_ns - self.started_ns
        progress = min(1.0, max(0.0, (int(at_ns) - self.started_ns) / span_ns))
        weight = 3.0 * progress * progress - 2.0 * progress * progress * progress
        joints = outgoing.joints * (1.0 - weight) + incoming.joints * weight
        return _TrajectorySample(joints, incoming.gripper, self.incoming.block_id)

    def covers(self, start_ns, end_ns):
        start_ns = int(start_ns)
        end_ns = int(end_ns)
        if start_ns >= self.ends_ns:
            return self.incoming.covers(start_ns, end_ns)
        before_completion_ns = min(end_ns, self.ends_ns)
        return (
            self.outgoing.covers(start_ns, before_completion_ns)
            and self.incoming.covers(start_ns, end_ns)
        )

    def scheduled_action(self, at_ns):
        if int(at_ns) >= self.ends_ns:
            incoming = self.incoming.sample(at_ns)
            action = np.empty(7, dtype=np.float32)
            action[:6] = incoming.joints
            action[6] = incoming.gripper
            return ScheduledAction(
                action=action.copy(),
                action_time_ns=int(at_ns),
                block_id=self.incoming.block_id,
                outgoing_block_id=None,
                blend_weight=1.0,
                outgoing_joint_target=incoming.joints.astype(np.float64, copy=True),
                incoming_joint_target=incoming.joints.astype(np.float64, copy=True),
            )
        outgoing = self.outgoing.sample(at_ns)
        incoming = self.incoming.sample(at_ns)
        span_ns = self.ends_ns - self.started_ns
        progress = min(1.0, max(0.0, (int(at_ns) - self.started_ns) / span_ns))
        weight = 3.0 * progress * progress - 2.0 * progress * progress * progress
        joints = outgoing.joints * (1.0 - weight) + incoming.joints * weight
        action = np.empty(7, dtype=np.float32)
        action[:6] = joints
        action[6] = incoming.gripper
        return ScheduledAction(
            action=action.copy(),
            action_time_ns=int(at_ns),
            block_id=self.incoming.block_id,
            outgoing_block_id=outgoing.block_id,
            blend_weight=weight,
            outgoing_joint_target=outgoing.joints.astype(np.float64, copy=True),
            incoming_joint_target=incoming.joints.astype(np.float64, copy=True),
        )


class ActionChunkScheduler:
    """Sample policy chunks by global time and blend replacement plans safely."""

    _BLEND_DURATION_NS = 200_000_000

    def __init__(self, control_dt_ns, chunk_size=50, action_dim=7):
        self.control_dt_ns = int(control_dt_ns)
        self.chunk_size = int(chunk_size)
        self.action_dim = int(action_dim)
        self._active = None
        self._latest_observed_ns = None
        self._next_block_id = 0

    def seed(self, joints, at_ns):
        """Begin a controller session with a constant, finite arm target."""
        joints = np.asarray(joints)
        if joints.shape != (6,):
            raise InvalidActionChunk("seed joints must have shape (6,)")
        if not np.all(np.isfinite(joints)):
            raise InvalidActionChunk("seed joints contain non-finite values")
        with np.errstate(over="ignore", invalid="ignore"):
            joints = np.asarray(joints, dtype=np.float32)
        if not np.all(np.isfinite(joints)):
            raise InvalidActionChunk("seed joints cannot be represented as finite float32")
        int(at_ns)
        self._active = _ConstantTrajectory(joints.astype(np.float64, copy=True))
        self._latest_observed_ns = None
        self._next_block_id = 0

    def publish(self, result: InferenceResult, dispatch_ns):
        """Blend a newer policy block into the trajectory at ``dispatch_ns``."""
        chunk = self._validate_result(result)
        if (
            self._latest_observed_ns is not None
            and result.observed_ns <= self._latest_observed_ns
        ):
            return None

        dispatch_ns = int(dispatch_ns)
        first_position = (dispatch_ns - result.observed_ns) / self.control_dt_ns
        first_index = math.ceil(first_position)
        block = _PolicyBlock(
            block_id=self._next_block_id,
            chunk=chunk,
            observed_ns=int(result.observed_ns),
            control_dt_ns=self.control_dt_ns,
        )
        outgoing = self._active
        blend_ends_ns = dispatch_ns + self._BLEND_DURATION_NS
        # A model with RTC guidance has already repaired the overlap in the
        # denoising graph.  Re-blending its output here would apply a second,
        # unrelated smoothing policy and can reintroduce jitter/lag.
        if getattr(result, "rtc_used", False):
            if not block.covers(dispatch_ns, dispatch_ns + self.control_dt_ns):
                raise StaleActionChunk("RTC action chunk is stale at dispatch")
            self._active = block
            self._latest_observed_ns = block.observed_ns
            self._next_block_id += 1
            return ActionPublication(block.block_id, first_index, first_position)
        if not block.covers(dispatch_ns, blend_ends_ns):
            raise StaleActionChunk(
                f"action chunk cannot cover 200 ms blend from index {first_index}"
            )
        if outgoing is not None and not outgoing.covers(dispatch_ns, blend_ends_ns):
            raise StaleActionChunk(
                "active trajectory cannot cover 200 ms blend at dispatch"
            )

        if outgoing is None:
            self._active = block
        else:
            self._active = _BlendTrajectory(
                outgoing=outgoing,
                incoming=block,
                started_ns=dispatch_ns,
                ends_ns=blend_ends_ns,
            )
        self._latest_observed_ns = block.observed_ns
        self._next_block_id += 1
        return ActionPublication(block.block_id, first_index, first_position)

    def next_action_at(self, dispatch_ns):
        """Return the finite composite action due at exactly ``dispatch_ns``."""
        if self._active is None:
            return None
        dispatch_ns = int(dispatch_ns)
        try:
            if isinstance(self._active, _BlendTrajectory):
                return self._active.scheduled_action(dispatch_ns)
            sample = self._active.sample(dispatch_ns)
        except StaleActionChunk:
            raise

        action = np.empty(7, dtype=np.float32)
        action[:6] = sample.joints
        action[6] = sample.gripper
        return ScheduledAction(
            action=action.copy(),
            action_time_ns=dispatch_ns,
            block_id=-1 if sample.block_id is None else sample.block_id,
            outgoing_block_id=None,
            blend_weight=1.0,
            outgoing_joint_target=sample.joints.astype(np.float64, copy=True),
            incoming_joint_target=sample.joints.astype(np.float64, copy=True),
        )

    def _validate_result(self, result):
        if not isinstance(result, InferenceResult):
            raise InvalidActionChunk("result must be an InferenceResult")
        chunk = np.asarray(result.chunk)
        if chunk.shape != (self.chunk_size, self.action_dim):
            raise InvalidActionChunk(
                f"action chunk must have shape ({self.chunk_size}, {self.action_dim})"
            )
        if not np.all(np.isfinite(chunk)):
            raise InvalidActionChunk("action chunk contains non-finite values")
        with np.errstate(over="ignore", invalid="ignore"):
            float32_chunk = np.asarray(chunk, dtype=np.float32)
        if not np.all(np.isfinite(float32_chunk)):
            raise InvalidActionChunk(
                "action chunk cannot be represented as finite float32"
            )
        if result.finished_ns < result.observed_ns:
            raise InvalidActionChunk("result timestamp precedes observation")
        return float32_chunk.copy()
