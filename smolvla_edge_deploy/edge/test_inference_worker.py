"""Offline contracts for the spawned inference worker."""

from pathlib import Path
import os
import sys

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from smolvla_edge_deploy.edge.inference_worker import (
    create_latest_mailboxes,
    replace_latest,
    start_inference_worker,
    take_latest,
)
from smolvla_edge_deploy.edge import inference_worker as worker_module


def test_replace_latest_discards_stale_request():
    manager, queue, _results, _status = create_latest_mailboxes()
    try:
        replace_latest(queue, "old")
        replace_latest(queue, "new")
        assert take_latest(queue) == "new"
    finally:
        manager.shutdown()


def test_worker_handle_surfaces_child_startup_failure():
    handle = start_inference_worker(Path("missing-model-directory"))
    try:
        try:
            handle.raise_if_failed(timeout_s=5)
        except RuntimeError as exc:
            assert "inference worker" in str(exc)
        else:
            raise AssertionError("missing model directory must fail worker startup")
    finally:
        handle.close()


def test_worker_launch_inherits_cuda_libraries_before_spawn():
    """LD_LIBRARY_PATH must exist when Python's spawned loader starts."""
    observed = {}

    class FakeManager:
        def Queue(self, maxsize):
            return object()

    class FakeProcess:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def start(self):
            observed["ld_library_path_at_start"] = os.environ.get("LD_LIBRARY_PATH")

    class FakeContext:
        def Manager(self):
            return FakeManager()

        def Event(self):
            return object()

        def Process(self, **kwargs):
            return FakeProcess(**kwargs)

    original_context = worker_module.mp.get_context
    original_environment = worker_module.cuda_child_environment
    original_ld_library_path = os.environ.get("LD_LIBRARY_PATH")
    worker_module.mp.get_context = lambda _method: FakeContext()
    worker_module.cuda_child_environment = lambda _base: {
        "LD_LIBRARY_PATH": "/test/cublas:/test/cudnn"
    }
    try:
        worker_module.start_inference_worker(Path("models"))
    finally:
        worker_module.mp.get_context = original_context
        worker_module.cuda_child_environment = original_environment
    assert observed["ld_library_path_at_start"] == "/test/cublas:/test/cudnn"
    assert os.environ.get("LD_LIBRARY_PATH") == original_ld_library_path


if __name__ == "__main__":
    test_replace_latest_discards_stale_request()
    test_worker_handle_surfaces_child_startup_failure()
    test_worker_launch_inherits_cuda_libraries_before_spawn()
    print("PASS inference worker lifecycle")
