"""Offline contracts for the spawned inference worker."""

from pathlib import Path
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


if __name__ == "__main__":
    test_replace_latest_discards_stale_request()
    test_worker_handle_surfaces_child_startup_failure()
    print("PASS inference worker lifecycle")
