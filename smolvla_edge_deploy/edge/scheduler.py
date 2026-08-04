"""Latency-aware consumption of fixed-size joint action chunks."""

import math

import numpy as np

from .autonomy_types import InferenceResult


class InvalidActionChunk(ValueError):
    """A model result does not satisfy the fixed action contract."""


class StaleActionChunk(RuntimeError):
    """All actions in a result describe instants that already passed."""


class ActionChunkScheduler:
    """Keep one newest valid plan and yield one action per control tick."""

    def __init__(self, control_dt_ns, chunk_size=50, action_dim=7):
        self.control_dt_ns = int(control_dt_ns)
        self.chunk_size = int(chunk_size)
        self.action_dim = int(action_dim)
        self._chunk = None
        self._index = None
        self._observed_ns = None

    @property
    def active_index(self):
        return self._index

    def publish(self, result: InferenceResult):
        """Install a newer plan and return its first still-timely action index."""
        self._validate_result(result)
        if self._observed_ns is not None and result.observed_ns <= self._observed_ns:
            return None
        first_index = math.ceil(
            (result.finished_ns - result.observed_ns) / self.control_dt_ns
        )
        if first_index < 0 or first_index >= self.chunk_size:
            raise StaleActionChunk(
                f"action chunk expired at index {first_index} of {self.chunk_size}"
            )
        self._chunk = np.asarray(result.chunk, dtype=np.float32).copy()
        self._index = first_index
        self._observed_ns = result.observed_ns
        return first_index

    def next_action(self):
        """Return one independent action copy or None when no plan remains."""
        return self.next_action_at(None)

    def next_action_at(self, dispatch_ns):
        """Return an action timely at *dispatch_ns*, or fail if all expired.

        A control-loop stall must not make the robot replay the plan's old
        intermediate targets.  ``dispatch_ns`` fast-forwards to the first
        action whose scheduled instant has not passed.  ``None`` retains the
        simple sequential behavior useful to offline unit tests.
        """
        if self._chunk is None or self._index is None or self._index >= self.chunk_size:
            return None
        if dispatch_ns is not None:
            earliest_index = max(0, math.ceil(
                (int(dispatch_ns) - self._observed_ns) / self.control_dt_ns
            ))
            if earliest_index >= self.chunk_size:
                self._deactivate()
                raise StaleActionChunk(
                    f"action chunk expired before dispatch at index "
                    f"{earliest_index} of {self.chunk_size}"
                )
            self._index = max(self._index, earliest_index)
            if self._index >= self.chunk_size:
                self._deactivate()
                return None
        action = self._chunk[self._index].copy()
        self._index += 1
        if self._index >= self.chunk_size:
            self._deactivate()
        return action

    def _deactivate(self):
        """Drop a consumed plan but retain its timestamp against old results."""
        self._chunk = None
        self._index = None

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
        if result.finished_ns < result.observed_ns:
            raise InvalidActionChunk("result timestamp precedes observation")
