"""Teleoperation: the pure pipeline, the fake glove, and short runs on the mock hand."""

import math

import numpy as np
import pytest

from team import teleop
from team.glove import FakeGlove, GloveReading, GloveSource
from team.teleop import (
    TeleopPipeline,
    is_stale,
    limit_step,
    next_deadline,
    smooth,
    valid_fractions,
)
from orca_core.hardware.thermal_watchdog import ThermalWatchdog
from tests._bionic_hand_helpers import BIONIC_CONFIG, make_bionic_hand

DT = 0.02


class FakeClock:
    """Time that moves only when the code under test sleeps."""

    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds + 1e-9  # so a deadline is never missed by rounding


def _pipeline(start=0.0, **options):
    """Two joints whose range is 0..100 deg, no smoothing or useful speed limit by default."""
    options = {"smoothing_s": 0.0, "max_speed_deg_s": 1e9, **options}

    def to_angles(fractions):
        # Like pose_from_fractions: joints not asked for come back as neutral.
        return {"a": -1.0, "b": -1.0, **{j: 100.0 * f for j, f in fractions.items()}}

    return TeleopPipeline({"a": start, "b": start}, to_angles, **options)


# ---------------------------------------------------------------- pure helpers

def test_timeout():
    reading = GloveReading(10.0, {})
    assert is_stale(None, 10.0, 0.2)
    assert not is_stale(reading, 10.19, 0.2)
    assert is_stale(reading, 10.21, 0.2)


def test_validation_is_per_joint():
    values = {"a": 0.0, "b": 1.0, "c": -0.01, "d": 1.01, "e": math.nan, "f": math.inf,
              "g": None, "h": "0.5", "i": np.float32(0.5), "unknown": 0.5}
    good, ignored = valid_fractions(values, set("abcdefghi"))
    assert good == {"a": 0.0, "b": 1.0, "i": 0.5}
    assert ignored == ["c", "d", "e", "f", "g", "h", "unknown"]


def test_smoothing():
    assert smooth(0, 100, DT, 0) == 100
    assert smooth(0, 100, 0.05, 0.05) == pytest.approx(63.2, abs=0.1)
    # The result does not depend on the loop rate.
    two_steps = smooth(smooth(0, 100, 0.01, 0.05), 100, 0.01, 0.05)
    assert two_steps == pytest.approx(smooth(0, 100, 0.02, 0.05))


def test_rate_limit():
    assert limit_step(0, 100, 5) == 5
    assert limit_step(0, -100, 5) == -5
    assert limit_step(0, 3, 5) == 3


def test_a_late_cycle_drops_the_missed_ones():
    assert next_deadline(1.0, 0.02, now=1.001) == pytest.approx(1.02)
    assert next_deadline(1.0, 0.02, now=1.5) == pytest.approx(1.52)


# ---------------------------------------------------------------- pipeline

def test_dropped_signal_sends_nothing_then_resumes_without_a_jump():
    pipeline = _pipeline(max_speed_deg_s=100)
    last = GloveReading(0.0, {"a": 1.0, "b": 1.0})
    assert pipeline.step(last, 0.0, DT).pose == {"a": 2.0, "b": 2.0}
    assert pipeline.step(last, 0.3, DT).pose is None
    assert pipeline.step(None, 0.4, DT).pose is None

    back = pipeline.step(GloveReading(5.0, {"a": 1.0, "b": 0.0}), 5.0, DT)
    assert back.pose == pytest.approx({"a": 4.0, "b": 0.0})


@pytest.mark.parametrize("bad", [1.7, -0.5, math.nan])
def test_bad_value_holds_only_that_joint(bad):
    pipeline = _pipeline()
    pipeline.step(GloveReading(0.0, {"a": 0.4, "b": 0.4}), 0.0, DT)
    command = pipeline.step(GloveReading(0.02, {"a": bad, "b": 0.6}), 0.02, DT)
    assert command.pose == pytest.approx({"a": 40.0, "b": 60.0})
    assert command.ignored == ["a"]


def test_joints_the_glove_never_sends_stay_where_they_are():
    command = _pipeline(start=7.0).step(GloveReading(0.0, {"a": 0.5}), 0.0, DT)
    assert command.pose == {"a": 50.0, "b": 7.0}


def test_a_jump_is_limited_to_max_speed():
    pipeline = _pipeline(max_speed_deg_s=180, smoothing_s=0.05)
    previous, now = 0.0, 0.0
    for fraction in [0.0] * 5 + [1.0] * 5 + [0.0] * 20:
        pose = pipeline.step(GloveReading(now, {"a": fraction}), now, DT).pose
        assert abs(pose["a"] - previous) <= 180 * DT + 1e-9
        previous, now = pose["a"], now + DT
    assert previous == pytest.approx(0.0, abs=0.1)


# ---------------------------------------------------------------- fake glove

def _fake(mode):
    clock = FakeClock()
    glove = FakeGlove(["x", "y", "z", "w"], {"r": 0.5}, mode, clock=clock)
    assert glove.latest() is None
    glove.start()
    readings = []
    for _ in range(300):
        clock.now += DT
        readings.append((clock.now, glove.latest()))
    return readings


def test_fake_glove_normal_motion_is_smooth_and_complete():
    values = [reading.fractions["x"] for _, reading in _fake("normal")]
    assert min(values) < 0.01 and max(values) > 0.99
    assert max(abs(b - a) for a, b in zip(values, values[1:])) < 0.05
    assert all(reading.fractions["r"] == 0.5 for _, reading in _fake("normal"))


def test_fake_glove_fault_modes():
    assert any(is_stale(r, now, 0.2) for now, r in _fake("dropout"))
    assert not any(is_stale(r, now, 0.2) for now, r in _fake("normal"))

    ignored = {j for _, r in _fake("out-of-range") for j in valid_fractions(r.fractions, "xyzwr")[1]}
    assert ignored == {"x", "y", "z"}

    jumps = [r.fractions["x"] for _, r in _fake("jump")]
    assert max(abs(b - a) for a, b in zip(jumps, jumps[1:])) > 0.5


# ---------------------------------------------------------------- loop on the mock hand

class LoopRig:
    """The mock hand under run_loop, on fake time, recording every command."""

    def __init__(self, hand, mode="normal"):
        self.hand, self.clock = hand, FakeClock()
        self.commands, self.lines, self.watchdog_steps = [], [], 0
        self.on_send = lambda: None
        self.glove = teleop.make_fake_glove(hand.config, mode, clock=self.clock)
        self.glove.start()
        self.pipeline = TeleopPipeline(
            teleop.neutral_pose(hand.config), lambda f: hand.pose_from_fractions(f).as_dict())
        self.watchdog = ThermalWatchdog(hand)
        self._send, self._step = hand.set_joint_positions, self.watchdog.step
        hand.set_joint_positions, self.watchdog.step = self._record, self._count

    def _record(self, pose):
        self.commands.append((self.clock.now, dict(pose)))
        self._send(pose)
        self.on_send()

    def _count(self):
        self.watchdog_steps += 1
        return self._step()

    def run(self, seconds):
        teleop.run_loop(self.hand, self.glove, self.pipeline, self.watchdog, duration_s=seconds,
                        clock=self.clock, sleep=self.clock.sleep, show=self.lines.append)


@pytest.fixture
def hand(tmp_path):
    hand = make_bionic_hand(tmp_path)
    teleop.start_hand(hand, mock=True)
    yield hand
    hand.disconnect()


@pytest.mark.parametrize("mode", FakeGlove.MODES)
def test_every_glove_mode_keeps_speed_and_range_limits(hand, mode):
    rig = LoopRig(hand, mode)
    rig.run(6.0)

    previous = teleop.neutral_pose(hand.config)
    for _, pose in rig.commands:
        for joint, angle in pose.items():
            low, high = hand.config.joint_roms_dict[joint]
            assert low <= angle <= high
            assert abs(angle - previous[joint]) <= teleop.DEFAULT_MAX_SPEED_DEG_S * DT * 1.001
        previous = pose
    fists = [pose["index_mcp"] for _, pose in rig.commands]
    assert max(fists) > 80
    assert hand.get_joint_position().as_dict() == pytest.approx(previous)

    assert rig.watchdog_steps == pytest.approx(6, abs=1)
    assert len(rig.lines) == pytest.approx(12, abs=1)
    text = "\n".join(rig.lines)
    assert ("no glove data" in text) == (mode == "dropout")
    assert ("bad glove value" in text) == (mode == "out-of-range")
    # About two seconds of dropout in six seconds, less the 0.2 s timeout each time.
    expected = 300 - 80 if mode == "dropout" else 300
    assert len(rig.commands) == pytest.approx(expected, abs=5)


def test_a_stall_causes_no_burst_of_commands(hand):
    rig = LoopRig(hand)

    def stall_once():
        if len(rig.commands) == 20:
            rig.clock.now += 0.5

    rig.on_send = stall_once
    rig.run(2.0)

    times = [t for t, _ in rig.commands]
    gaps = [b - a for a, b in zip(times, times[1:])]
    assert max(gaps) >= 0.5
    # One cycle runs at once after the stall; the 25 missed ones are not made up.
    assert min(gaps) > 0.9 * DT
    before, after = rig.commands[19][1], rig.commands[20][1]
    limit = teleop.DEFAULT_MAX_SPEED_DEG_S * DT * teleop.MAX_DT_PERIODS
    assert max(abs(after[j] - before[j]) for j in after) <= limit * 1.001
    assert "late cycles" in "\n".join(rig.lines)


def test_hot_motor_shows_up_in_the_status_line(hand):
    rig = LoopRig(hand)
    hand.motor_client.read_temperature = lambda: np.array([62.0] + [40.0] * 24)
    rig.run(1.2)
    assert "hot, force limited: index_mcp 65%" in rig.lines[-1]


# ---------------------------------------------------------------- the program

@pytest.fixture
def loaded_hands(monkeypatch):
    """Hands main() creates, with every torque-off request recorded."""
    hands = []
    load = teleop.load_teleop_hand

    def load_and_keep(*args):
        hand = load(*args)
        hand.torque_off_calls = 0
        disable = hand.disable_torque

        def counted(*a, **k):
            hand.torque_off_calls += 1
            return disable(*a, **k)

        hand.disable_torque = counted
        hands.append(hand)
        return hand

    monkeypatch.setattr(teleop, "load_teleop_hand", load_and_keep)
    return hands


def _assert_safe(hand):
    assert hand.torque_off_calls >= 1
    assert not hand.is_connected()


def test_program_runs_end_to_end(loaded_hands, capsys):
    assert teleop.main(["--mock", "--glove", "fake", "--duration", "0.7"]) == 0
    out = capsys.readouterr().out
    assert "Hz | index_mcp" in out
    assert "Torque off, disconnected." in out
    _assert_safe(loaded_hands[0])


@pytest.mark.parametrize("error", [KeyboardInterrupt, RuntimeError])
@pytest.mark.parametrize("where", ["run_loop", "start_hand"])
def test_hand_is_always_made_safe(loaded_hands, monkeypatch, where, error):
    original = teleop.start_hand

    def fail(hand, *args, **kwargs):
        if where == "start_hand":
            original(hand, *args)
        raise error

    monkeypatch.setattr(teleop, where, fail)
    argv = ["--mock", "--glove", "fake"]
    if error is KeyboardInterrupt:
        assert teleop.main(argv) == 0
    else:
        with pytest.raises(RuntimeError):
            teleop.main(argv)
    _assert_safe(loaded_hands[0])


def test_shutdown_disconnects_even_if_torque_off_fails(hand, caplog):
    closed = []

    class Glove(GloveSource):
        def latest(self):
            return None

        def close(self):
            closed.append(True)

    def broken(*args):
        raise OSError("bus gone")

    hand.disable_torque = broken
    teleop.shut_down(hand, Glove())
    assert not hand.is_connected()
    assert closed == [True]
    assert "TORQUE MAY STILL BE ON" in caplog.text


def test_real_glove_placeholder_stops_before_the_hand_is_connected(loaded_hands, capsys):
    assert teleop.main(["--mock", "--glove", "serial"]) == 1
    assert "not supported yet" in capsys.readouterr().err
    assert loaded_hands[0].motor_client is None


def _copy_config(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_bytes(BIONIC_CONFIG.read_bytes())
    return config


def test_real_hand_is_refused_without_a_real_calibration(tmp_path):
    config = _copy_config(tmp_path)
    with pytest.raises(RuntimeError, match="not calibrated"):
        teleop.load_teleop_hand(str(config), mock=False, port=None)
    teleop.write_mock_calibration(config)
    with pytest.raises(RuntimeError, match="mock values"):
        teleop.load_teleop_hand(str(config), mock=False, port=None)
