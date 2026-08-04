"""No-hardware contracts for the one-shot calibration-board gripper tool."""

from importlib.util import find_spec
import importlib
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def test_hold_board_tool_is_available():
    """Operators need a parameterized command instead of an ad-hoc REPL snippet."""
    assert find_spec("calibration.hold_calibration_board") is not None


def test_dry_run_exposes_board_holding_parameters():
    """A dry run must never open the serial port or move the fingers."""
    assert find_spec("calibration.hold_calibration_board") is not None
    tool = importlib.import_module("calibration.hold_calibration_board")
    args = tool.parse_args([
        "--dry-run", "--position", "120", "--force", "30", "--speed", "15",
    ])
    assert args.dry_run is True
    assert args.position == 120
    assert args.force == 30
    assert args.speed == 15
    assert tool.main(["--dry-run", "--position", "120"]) == 0


def test_open_switch_selects_the_fully_open_position():
    """Releasing a board must not require remembering the inverted DH scale."""
    tool = importlib.import_module("calibration.hold_calibration_board")
    assert getattr(tool, "OPEN_POSITION", None) == 1000
    assert tool.parse_args(["--dry-run", "--open"]).position == 1000


def test_wait_for_grip_status_reports_terminal_grip_state():
    """A single early feedback read must not be reported as the final result."""
    tool = importlib.import_module("calibration.hold_calibration_board")

    class FakeGripper:
        def __init__(self):
            self.statuses = iter([0, 0, 2])

        def get_grip_status(self):
            return next(self.statuses)

    wait = getattr(tool, "wait_for_terminal_grip_status", lambda *_args, **_kwargs: None)
    assert wait(FakeGripper(), timeout=1.0, interval=0.01, sleep=lambda _delay: None) == 2


def main():
    test_hold_board_tool_is_available()
    test_dry_run_exposes_board_holding_parameters()
    test_open_switch_selects_the_fully_open_position()
    test_wait_for_grip_status_reports_terminal_grip_state()
    print("PASS hold-calibration-board contracts")


if __name__ == "__main__":
    main()
