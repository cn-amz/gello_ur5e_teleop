"""No-GPU contracts for the MuJoCo autonomy adapters."""

from pathlib import Path
import sys

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from smolvla_edge_deploy.edge.simulation import SimCameraPair, SimulationBackend


class FakeEnvironment:
    def __init__(self):
        self.actions = []
        self.reset_seed = None
        self.closed = False

    def reset(self, seed=None):
        self.reset_seed = seed

    def get_smolvla_state(self):
        return np.arange(7, dtype=np.float32)

    def make_smolvla_action(self, joints, closedness):
        return np.concatenate((np.asarray(joints, dtype=np.float32), [closedness]))

    def step(self, action):
        self.actions.append(np.asarray(action, dtype=np.float32))
        return None, 0.0, False, False, {"source": "fake"}

    def render_camera(self, name, *, width, height):
        value = 1 if name == "wrist" else 2
        return np.full((height, width, 3), value, dtype=np.uint8)

    def close(self):
        self.closed = True


def test_simulation_backend_preserves_the_seven_dimensional_contract():
    env = FakeEnvironment()
    backend = SimulationBackend(env, seed=17)
    backend.connect()
    assert env.reset_seed == 17
    np.testing.assert_array_equal(backend.get_current_joints(), np.arange(6))
    outcome = backend.step(np.arange(6) + 0.5, 127.5)
    assert outcome.ok is True
    assert outcome.gripper_applied is True
    np.testing.assert_allclose(env.actions[-1], [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 0.5])
    backend.close()
    assert env.closed is True


def test_simulation_backend_supports_controller_disengage_lifecycle():
    env = FakeEnvironment()
    backend = SimulationBackend(env)
    backend.disengage()
    # Controller owns the subsequent close call; disengagement itself must be
    # a safe no-op for an actuator-only MuJoCo backend.
    assert env.closed is False


def test_simulated_camera_pair_timestamps_frames_when_rendering_completes():
    timestamps = iter((110, 120))
    observation = SimCameraPair(
        FakeEnvironment(), monotonic_ns=lambda: next(timestamps)
    ).snapshot(np.zeros(7), 100)
    assert observation.cam1.rgb.shape == (480, 640, 3)
    assert observation.cam1.rgb.dtype == np.uint8
    assert observation.cam1.captured_ns == 110
    assert observation.cam2.captured_ns == 120
    assert observation.observed_ns == 120
    assert int(observation.cam1.rgb[0, 0, 0]) == 1
    assert int(observation.cam2.rgb[0, 0, 0]) == 2


if __name__ == "__main__":
    test_simulation_backend_preserves_the_seven_dimensional_contract()
    test_simulation_backend_supports_controller_disengage_lifecycle()
    test_simulated_camera_pair_timestamps_frames_when_rendering_completes()
    print("Simulation adapters: PASS")
