"""The team's 25-servo bionic-hand config, exercised on the mock hand."""

import pytest
import yaml

from orca_core.hand_config import OrcaHandConfig
from orca_core.hardware.mock_sts_client import MockStsClient
from team.make_mock_calibration import is_mock_calibration, write_mock_calibration
from tests._bionic_hand_helpers import BIONIC_CONFIG, make_bionic_hand

EXPECTED_ROMS = {
    **{
        f"{finger}_{joint}": rom
        for finger in ("index", "middle", "ring", "pinky")
        for joint, rom in {
            "mcp": [0, 90], "abd": [-20, 20], "pip": [0, 100], "dip": [0, 80],
        }.items()
    },
    "thumb_cmc": [-15, 50], "thumb_abd": [0, 60], "thumb_mcp": [0, 55], "thumb_ip": [-10, 80],
    "palm_arch_1": [0, 30], "palm_arch_2": [0, 30],
    "wrist_flexion": [-70, 80], "wrist_deviation": [-20, 30], "wrist_rotation": [-80, 80],
}
JOINTS = list(EXPECTED_ROMS)


@pytest.fixture
def hand(tmp_path):
    hand = make_bionic_hand(tmp_path)
    ok, message = hand.connect()
    assert ok, message
    hand.init_joints(move_to_neutral=False)
    yield hand
    hand.disconnect()


def _expected_motor_pos(hand, joint, angle):
    """Motor target from the calibration file's meaning, not from the hand's own math."""
    motor_id = hand.config.joint_to_motor_map[joint]
    low, high = EXPECTED_ROMS[joint]
    motor_low, motor_high = hand.motor_limits_dict[motor_id]
    return motor_low + (angle - low) / (high - low) * (motor_high - motor_low)


def test_config_validates_and_uses_sts_motors(hand):
    hand.config.validate_config()
    assert isinstance(hand.motor_client, MockStsClient)
    assert (hand.config.max_current, hand.config.calibration_current) == (1250, 500)


def test_all_25_joints_and_ids_are_present_and_unique():
    raw = yaml.safe_load(BIONIC_CONFIG.read_text(encoding="utf-8"))
    config = OrcaHandConfig.from_config_path(str(BIONIC_CONFIG))

    assert len(raw["joint_ids"]) == 25
    assert set(raw["joint_ids"]) == set(JOINTS)
    assert sorted(raw["motor_ids"]) == list(range(1, 26))
    # Signed values: also checks that no servo is marked reversed.
    assert sorted(raw["joint_to_motor_map"].values()) == list(range(1, 26))
    assert config.joint_roms_dict == EXPECTED_ROMS


def test_no_joint_triggers_orcas_multi_turn_wrist():
    assert "wrist" not in OrcaHandConfig.from_config_path(str(BIONIC_CONFIG)).joint_ids


def test_neutral_covers_every_joint_and_stays_in_range():
    config = OrcaHandConfig.from_config_path(str(BIONIC_CONFIG))
    assert set(config.neutral_position) == set(JOINTS)
    for joint, angle in config.neutral_position.items():
        low, high = EXPECTED_ROMS[joint]
        assert low <= angle <= high, joint


def test_calibration_drives_every_joint_both_ways_once():
    config = OrcaHandConfig.from_config_path(str(BIONIC_CONFIG))
    moves = [move for step in config.calibration_sequence for move in step["joints"].items()]
    assert sorted(moves) == sorted((j, d) for j in JOINTS for d in ("flex", "extend"))


@pytest.mark.parametrize("joint", JOINTS)
def test_command_moves_only_the_right_motor(hand, joint):
    client = hand.motor_client
    before = dict(client._pos)
    low, high = EXPECTED_ROMS[joint]
    angle = low + 0.25 * (high - low)

    hand.set_joint_positions({joint: angle})

    motor_id = hand.config.joint_to_motor_map[joint]
    changed = {mid for mid in before if client._pos[mid] != before[mid]}
    assert changed == {motor_id}
    assert client._pos[motor_id] == pytest.approx(_expected_motor_pos(hand, joint, angle))
    assert hand.get_joint_position().data[joint] == pytest.approx(angle)


@pytest.mark.parametrize("excess, end", [(-500, 0), (500, 1)])
def test_out_of_range_commands_are_clamped(hand, excess, end):
    hand.set_joint_positions({joint: rom[end] + excess for joint, rom in EXPECTED_ROMS.items()})

    for joint, rom in EXPECTED_ROMS.items():
        motor_id = hand.config.joint_to_motor_map[joint]
        assert hand.motor_client._pos[motor_id] == pytest.approx(
            _expected_motor_pos(hand, joint, rom[end]))


@pytest.mark.parametrize("fraction", [0, 1])
def test_pose_from_fractions_maps_to_range_ends(hand, fraction):
    pose = hand.pose_from_fractions({joint: fraction for joint in JOINTS}).as_dict()
    assert pose == {joint: rom[fraction] for joint, rom in EXPECTED_ROMS.items()}


def test_calibration_routine_runs_without_a_joint_named_wrist(hand):
    events = []
    hand.calibrate(progress_callback=events.append)
    assert events[-1]["event"] == "calibration_done"
    driven = {j for e in events if e["event"] == "step_started" for j in e["joints"]}
    assert driven == set(JOINTS)


def test_mock_calibration_never_overwrites_a_real_one(tmp_path):
    path = tmp_path / "calibration.yaml"
    write_mock_calibration(BIONIC_CONFIG, path)
    assert is_mock_calibration(path)
    write_mock_calibration(BIONIC_CONFIG, path)  # replacing a mock file is fine

    real = "joint_to_motor_ratios: {1: 0.0213}\n"
    path.write_text(real)
    with pytest.raises(FileExistsError):
        write_mock_calibration(BIONIC_CONFIG, path)
    assert path.read_text() == real
