"""Write a calibration.yaml that lets the MOCK hand run a given config.

Without it, a mock Feetech hand reads every joint at its lower limit: ORCA's
built-in mock calibration puts the motor limits at [0, span], but Feetech motor
positions are always <= 0. This script writes limits of [-span, 0] instead.

The numbers are invented. NEVER use the file with the real hand: delete it
before the first real calibration.

Usage:
    uv run python team/make_mock_calibration.py team/models/bionic-hand/config.yaml
    uv run python team/make_mock_calibration.py path/to/config.yaml --output some/dir/calibration.yaml
"""

import argparse
import sys
from pathlib import Path

from orca_core.hand_config import OrcaHandConfig
from orca_core.hardware_hand import MOCK_JOINT_TO_MOTOR_RATIO
from orca_core.utils.utils import read_yaml, write_yaml_atomic


def build_mock_calibration(config: OrcaHandConfig) -> dict:
    """Calibration data for ``config`` with motor limits inside the Feetech frame."""
    limits, ratios = {}, {}
    for joint, motor_id in config.joint_to_motor_map.items():
        low, high = config.joint_roms_dict[joint]
        limits[motor_id] = [-float(high - low) * MOCK_JOINT_TO_MOTOR_RATIO, 0.0]
        ratios[motor_id] = MOCK_JOINT_TO_MOTOR_RATIO
    return {
        "motor_limits": limits,
        "joint_to_motor_ratios": ratios,
        "calibrated": True,
        "wrist_calibrated": True,
    }


def is_mock_calibration(path: "str | Path") -> bool:
    """Whether any motor in the file still has the invented mock ratio.

    A measured ratio never equals the mock constant exactly, so this also
    catches a file that was only partly replaced by a real calibration.
    """
    ratios = (read_yaml(str(path)) or {}).get("joint_to_motor_ratios") or {}
    return MOCK_JOINT_TO_MOTOR_RATIO in ratios.values()


def write_mock_calibration(config_path: "str | Path", output: "str | Path | None" = None) -> Path:
    """Write the mock calibration for ``config_path``; default: next to it.

    Refuses to replace a file that is not itself a mock calibration.
    """
    config = OrcaHandConfig.from_config_path(str(config_path))
    path = Path(output) if output else Path(config.config_path).with_name("calibration.yaml")
    if path.exists() and not is_mock_calibration(path):
        raise FileExistsError(f"{path} looks like a real calibration; not overwriting it.")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_yaml_atomic(str(path), build_mock_calibration(config))
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", help="path to a config.yaml")
    parser.add_argument("--output", help="where to write it (default: calibration.yaml beside the config)")
    args = parser.parse_args()
    try:
        path = write_mock_calibration(args.config, args.output)
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"Wrote {path}")
    print("MOCK USE ONLY: delete this file before calibrating or running the real hand.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
