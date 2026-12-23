"""Thermal watchdog: the pure policy, then the policy driving the mock STS hand."""

import logging

import numpy as np
import pytest
import yaml

from orca_core import HandConfigValidationError
from orca_core.hand_config import OrcaHandConfig
from orca_core.hardware.motor_faults import HOLD_OFF, REBOOT
from orca_core.hardware.motor_faults import RELEASE as FAULT_RELEASE
from orca_core.hardware.thermal_watchdog import (
    COOLED,
    DERATE,
    HOLD,
    RELEASE,
    RESTORE,
    SKIP,
    WARN,
    ThermalConfig,
    ThermalPolicy,
    ThermalWatchdog,
)
from tests._bionic_hand_helpers import BIONIC_CONFIG, make_bionic_hand

NORMAL_MA = 1250
OVERHEATED = 4  # the family's "overheating" status bit


def _run(policy, *temperatures):
    """Feed motor 1 a sequence; return (kind or None, force fraction) per reading."""
    out = []
    for temperature in temperatures:
        actions = policy.update({1: temperature})
        out.append((actions[0].kind if actions else None, policy.force_fraction(1)))
    return out


# ---------------------------------------------------------------- pure policy

@pytest.mark.parametrize("temperature, kind, fraction", [
    (54.9, None, 1.0),
    (55, WARN, 1.0),
    (58, WARN, 1.0),
    (60, DERATE, 0.825),
    (62, DERATE, 0.65),
    (66, DERATE, 0.3),
    (67.9, DERATE, 0.3),
    (68, HOLD, 0.0),
    (80, HOLD, 0.0),
])
def test_each_threshold_from_cold(temperature, kind, fraction):
    (got_kind, got_fraction), = _run(ThermalPolicy(), temperature)
    assert got_kind == kind
    assert got_fraction == pytest.approx(fraction)


def test_warning_is_given_once_and_clears_with_hysteresis():
    kinds = [kind for kind, _ in _run(ThermalPolicy(), 55, 56, 54, 55, 53, 52, 55)]
    assert kinds == [WARN, None, None, None, None, COOLED, WARN]


def test_reduced_force_does_not_flicker():
    # Wobbling around the threshold changes nothing after the first reduction.
    results = _run(ThermalPolicy(), 60, 59, 60, 57, 60, 56, 55.1)
    assert [kind for kind, _ in results] == [DERATE] + [None] * 6
    assert {round(fraction, 3) for _, fraction in results} == {0.825}


def test_force_is_restored_only_below_the_hysteresis_band():
    assert _run(ThermalPolicy(), 62, 56, 55)[-2:] == [
        (None, pytest.approx(0.65)), (RESTORE, 1.0)]


def test_hold_releases_to_reduced_force_not_full():
    results = _run(ThermalPolicy(), 68, 67, 65.1, 65, 56, 55)
    assert results == [
        (HOLD, 0.0), (None, 0.0), (None, 0.0),
        (RELEASE, pytest.approx(0.3)), (None, pytest.approx(0.3)), (RESTORE, 1.0)]


def test_full_heat_up_and_cool_down():
    policy = ThermalPolicy()
    heating = [fraction for _, fraction in _run(policy, *range(40, 72))]
    cooling = [fraction for _, fraction in _run(policy, *range(71, 39, -1))]

    assert heating[0] == 1.0 and heating[-1] == 0.0
    assert heating == sorted(heating, reverse=True)
    assert cooling[0] == 0.0 and cooling[-1] == 1.0
    assert cooling == sorted(cooling)
    # At the same temperature a cooling motor never gets more force than a heating one.
    assert all(c <= h for h, c in zip(heating, reversed(cooling)))


@pytest.mark.parametrize("missing", [None, float("nan"), 0.0])
def test_a_failed_read_changes_nothing(missing):
    # 0 is what the real client reports for a motor that did not answer.
    assert _run(ThermalPolicy(), missing, 68, missing, 65) == [
        (SKIP, 1.0), (HOLD, 0.0), (SKIP, 0.0), (RELEASE, pytest.approx(0.3))]


def test_motors_are_independent():
    policy = ThermalPolicy()
    actions = policy.update({1: 70, 2: 40, 3: None, 4: 62})
    assert {a.motor_id: a.kind for a in actions} == {1: HOLD, 3: SKIP, 4: DERATE}
    assert policy.force_fraction(2) == 1.0


# ---------------------------------------------------------------- configuration

@pytest.mark.parametrize("raw", [
    {"warn_c": 60}, {"derate_end_c": 58}, {"hold_c": 65}, {"min_force_fraction": 0},
    {"min_force_fraction": 30}, {"hysteresis_c": 0}, {"hold_c": "hot"}, {"hold": 68}, [55],
])
def test_bad_thresholds_are_rejected(raw):
    with pytest.raises(ValueError, match="thermal"):
        ThermalConfig.from_dict(raw)


def _config_with_thermal(tmp_path, block):
    raw = yaml.safe_load(BIONIC_CONFIG.read_text(encoding="utf-8"))
    raw.pop("thermal")
    if block is not None:
        raw["thermal"] = block
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    return OrcaHandConfig.from_config_path(str(path))


def test_thresholds_come_from_config_yaml(tmp_path):
    assert _config_with_thermal(tmp_path, None).thermal == ThermalConfig()
    assert _config_with_thermal(tmp_path, {"warn_c": 50}).thermal == ThermalConfig(warn_c=50)
    with pytest.raises(HandConfigValidationError, match="hold_c"):
        _config_with_thermal(tmp_path, {"hold_c": 60})


# ---------------------------------------------------------------- on the mock hand

class ThermalRig:
    """The mock hand with temperatures the test controls."""

    def __init__(self, hand):
        self.hand = hand
        self.client = hand.motor_client
        self.temperatures = {mid: 40.0 for mid in hand.config.motor_ids}
        self.client.read_temperature = lambda: np.array(
            [self.temperatures[mid] for mid in self.client.motor_ids])
        self.watchdog = ThermalWatchdog(hand)

    def step(self, **temperatures):
        for joint, value in temperatures.items():
            self.temperatures[self.motor(joint)] = value
        return self.watchdog.step()

    def motor(self, joint):
        return self.hand.config.joint_to_motor_map[joint]

    def limit(self, joint):
        """Force limit the motor would run at, in mA."""
        motor_id = self.motor(joint)
        return 0.0 if motor_id in self.client.held_off else self.client._cur[motor_id]


@pytest.fixture
def rig(tmp_path):
    hand = make_bionic_hand(tmp_path)
    assert hand.connect()[0]
    hand.init_joints(move_to_neutral=False)
    yield ThermalRig(hand)
    hand.disconnect()


def test_only_the_hot_motor_loses_force(rig):
    assert rig.step() == []
    rig.step(index_pip=62)
    assert rig.limit("index_pip") == pytest.approx(0.65 * NORMAL_MA, abs=2.5)
    others = set(rig.hand.config.joint_ids) - {"index_pip"}
    assert {rig.limit(joint) for joint in others} == {NORMAL_MA}


def test_hold_and_recovery_on_the_hand(rig):
    rig.step(thumb_ip=69)
    assert rig.limit("thumb_ip") == 0
    assert rig.client.held_off == {rig.motor("thumb_ip")}
    rig.step(thumb_ip=66)
    assert rig.limit("thumb_ip") == 0
    rig.step(thumb_ip=65)
    assert rig.limit("thumb_ip") == pytest.approx(0.3 * NORMAL_MA)
    rig.step(thumb_ip=55)
    assert rig.limit("thumb_ip") == NORMAL_MA


def test_release_never_passes_through_full_force(rig, monkeypatch):
    rig.step(thumb_ip=69)
    at_release = []
    release = rig.client.release_motor
    monkeypatch.setattr(rig.client, "release_motor", lambda mid: (
        at_release.append(rig.client._cur[mid]), release(mid))[1])
    rig.step(thumb_ip=65)
    assert at_release == [pytest.approx(0.3 * NORMAL_MA)]


def test_failed_hold_is_retried(rig, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(rig.client, "hold_motor_off", lambda motor_id: False)
        rig.step(index_mcp=69)
        assert rig.client.held_off == set()
    rig.step()
    assert rig.limit("index_mcp") == 0


def test_a_limit_reset_by_someone_else_is_put_back(rig):
    rig.step(index_mcp=66)
    rig.hand.set_max_current(NORMAL_MA)
    rig.step()
    assert rig.limit("index_mcp") == pytest.approx(0.3 * NORMAL_MA)


def test_failed_reads_keep_the_limits_and_do_not_crash(rig, caplog):
    rig.step(index_mcp=69, ring_pip=66)
    rig.step(index_mcp=0.0)  # one motor did not answer
    assert rig.limit("index_mcp") == 0
    assert "no temperature from motor 1 (index_mcp)" in caplog.text

    def broken():
        raise OSError("bus error")

    rig.client.read_temperature = broken
    assert {a.kind for a in rig.step()} == {SKIP}
    assert rig.limit("index_mcp") == 0
    assert rig.limit("ring_pip") == pytest.approx(0.3 * NORMAL_MA)
    assert "temperature read failed: bus error" in caplog.text


def test_log_names_motor_joint_temperature_and_action(rig, caplog):
    caplog.set_level(logging.INFO)
    rig.step(middle_dip=62)
    assert "motor 8 (middle_dip) at 62 degC: force limit lowered to 65 %" in caplog.text


# ---------------------------------------------------------------- living with poll_faults

def _latch_overheat(rig, joint):
    """``joint``'s motor overheats and stops; the fault policy holds the whole hand."""
    rig.client.latched_errors[rig.motor(joint)] = OVERHEATED
    rig.temperatures[rig.motor(joint)] = 80.0
    assert HOLD_OFF in {a.kind for a in rig.hand.poll_faults()}
    assert rig.client.held_off == set(rig.hand.config.motor_ids)


def _poll_until_recovered(rig, joint):
    rig.temperatures[rig.motor(joint)] = 50.0
    kinds = {a.kind for a in rig.hand.poll_faults()}
    assert {REBOOT, FAULT_RELEASE} <= kinds


def test_watchdog_never_powers_a_motor_the_fault_policy_holds(rig, monkeypatch):
    _latch_overheat(rig, "index_mcp")
    writes = []
    monkeypatch.setattr(rig.client, "write_desired_current", lambda ids, ma: writes.append(ids))
    rig.step(ring_pip=62)
    rig.step(ring_pip=69)
    rig.step(ring_pip=65)
    rig.step(ring_pip=50)
    assert writes == []
    assert rig.client.held_off == set(rig.hand.config.motor_ids)


def test_fault_recovery_keeps_the_watchdogs_limits(rig):
    _latch_overheat(rig, "index_mcp")
    rig.step(ring_pip=69, ring_dip=62)

    _poll_until_recovered(rig, "index_mcp")

    assert rig.limit("ring_pip") == 0
    assert rig.limit("ring_dip") == pytest.approx(0.65 * NORMAL_MA, abs=2.5)
    assert rig.limit("pinky_mcp") == NORMAL_MA


def test_full_force_returns_when_a_motor_cooled_during_a_fault_hold(rig):
    rig.step(ring_pip=62)
    _latch_overheat(rig, "index_mcp")
    rig.step(ring_pip=50)

    _poll_until_recovered(rig, "index_mcp")
    rig.step()

    assert rig.limit("ring_pip") == NORMAL_MA
    assert rig.hand._thermal_ceilings_ma == {}


@pytest.mark.parametrize("missing", [0.0, float("nan")])
def test_fault_policy_does_not_take_a_failed_read_for_a_cooled_motor(rig, missing):
    _latch_overheat(rig, "index_mcp")
    motor_id = rig.motor("index_mcp")

    rig.temperatures[motor_id] = missing
    assert rig.hand.poll_faults() == []
    assert rig.client.reboot_count == {}
    assert rig.client.held_off == set(rig.hand.config.motor_ids)

    _poll_until_recovered(rig, "index_mcp")
    assert rig.client.reboot_count == {motor_id: 1}
    assert rig.client.held_off == set()
