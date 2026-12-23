"""Shared setup for tests that run the team's bionic-hand config on the mock hand."""

from pathlib import Path

from orca_core import load_hand
from team.make_mock_calibration import write_mock_calibration

BIONIC_CONFIG = Path(__file__).parents[1] / "team" / "models" / "bionic-hand" / "config.yaml"


def make_bionic_hand(tmp_path):
    """The bionic hand on mock STS motors, not connected; its calibration lives in ``tmp_path``."""
    calibration = write_mock_calibration(BIONIC_CONFIG, tmp_path / "calibration.yaml")
    return load_hand(
        config_path=str(BIONIC_CONFIG), calibration_path=str(calibration), mock=True
    )
