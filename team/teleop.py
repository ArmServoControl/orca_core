"""Drive the bionic hand from a glove.

Each cycle: read glove -> validate -> joint angles -> smooth -> limit speed -> send.

Everything simulated, no hardware (stop with Ctrl+C):
    uv run python team/teleop.py --mock --glove fake
Simulated glove faults:
    uv run python team/teleop.py --mock --glove fake --fake-mode dropout
"""

import argparse
import dataclasses
import logging
import math
import sys
import tempfile
import time
from dataclasses import dataclass, field
from numbers import Real
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional

import numpy as np

from orca_core import load_hand
from orca_core.hardware.thermal_watchdog import ThermalWatchdog
from team.glove import FakeGlove, GloveReading, GloveSource, SerialGlove
from team.make_mock_calibration import is_mock_calibration, write_mock_calibration

logger = logging.getLogger("teleop")

DEFAULT_CONFIG = Path(__file__).parent / "models" / "bionic-hand" / "config.yaml"
DEFAULT_RATE_HZ = 50.0
GLOVE_TIMEOUT_S = 0.2
DEFAULT_SMOOTHING_S = 0.05
DEFAULT_MAX_SPEED_DEG_S = 180.0
DEFAULT_THERMAL_INTERVAL_S = 1.0
STATUS_INTERVAL_S = 0.5
# A late cycle may move a joint at most this many normal cycles' worth.
MAX_DT_PERIODS = 2.0
MOCK_TEMPERATURE_C = 40.0
BENDING_JOINTS = ("mcp", "pip", "dip", "ip")
STATUS_JOINTS = ("index_mcp", "index_pip", "thumb_mcp")


# ---------------------------------------------------------------- pure logic: no clock, no hand

def is_stale(reading: Optional[GloveReading], now: float, timeout_s: float) -> bool:
    """Whether there is no glove data recent enough to act on."""
    return reading is None or now - reading.timestamp > timeout_s


def valid_fractions(fractions: Mapping[str, float], joints) -> "tuple[Dict[str, float], List[str]]":
    """Split glove values into usable ones and the names of the ignored ones."""
    good, ignored = {}, []
    for joint, value in fractions.items():
        # NaN fails the comparison too.
        if joint in joints and isinstance(value, Real) and 0.0 <= value <= 1.0:
            good[joint] = float(value)
        else:
            ignored.append(joint)
    return good, ignored


def smooth(previous: float, target: float, dt: float, time_constant_s: float) -> float:
    """Exponential smoothing. After ``time_constant_s``, 63 % of a step is done; 0 disables it."""
    if time_constant_s <= 0:
        return target
    return previous + (1.0 - math.exp(-dt / time_constant_s)) * (target - previous)


def limit_step(previous: float, target: float, max_step: float) -> float:
    """``target``, but no further than ``max_step`` from ``previous``."""
    return previous + min(max(target - previous, -max_step), max_step)


def next_deadline(deadline: float, period: float, now: float) -> float:
    """When the next cycle is due. After a late cycle, missed ones are dropped, not caught up."""
    due = deadline + period
    return due if due > now else now + period


@dataclass
class Command:
    """Result of one pipeline cycle. ``pose`` is ``None`` when nothing must be sent."""

    pose: Optional[Dict[str, float]]
    ignored: List[str] = field(default_factory=list)


class TeleopPipeline:
    """Turns glove readings into safe joint angles in degrees.

    Args:
        start_pose: Angle of every joint when teleoperation begins.
        to_angles: Maps ``{joint: fraction}`` to ``{joint: degrees}``.
    """

    def __init__(
        self,
        start_pose: Mapping[str, float],
        to_angles: Callable[[Mapping[str, float]], Mapping[str, float]],
        smoothing_s: float = DEFAULT_SMOOTHING_S,
        max_speed_deg_s: float = DEFAULT_MAX_SPEED_DEG_S,
        timeout_s: float = GLOVE_TIMEOUT_S,
    ):
        self._to_angles = to_angles
        self._smoothing_s = smoothing_s
        self._max_speed = max_speed_deg_s
        self._timeout_s = timeout_s
        self._target = dict(start_pose)
        self._smoothed = dict(start_pose)
        self.pose = dict(start_pose)  # last commanded

    def step(self, reading: Optional[GloveReading], now: float, dt: float) -> Command:
        if is_stale(reading, now, self._timeout_s):
            return Command(pose=None)

        good, ignored = valid_fractions(reading.fractions, self._target)
        angles = self._to_angles(good)
        # Take only the joints we asked for: pose_from_fractions fills the others
        # with neutral, but an ignored joint must keep its last good target.
        for joint in good:
            self._target[joint] = angles[joint]
        for joint, target in self._target.items():
            self._smoothed[joint] = smooth(self._smoothed[joint], target, dt, self._smoothing_s)
            self.pose[joint] = limit_step(
                self.pose[joint], self._smoothed[joint], self._max_speed * dt)
        return Command(pose=dict(self.pose), ignored=ignored)


# ---------------------------------------------------------------- the loop

class StatusLine:
    """Counts what happened and formats one line per reporting interval."""

    def __init__(self, joints: List[str]):
        self._joints = joints
        self._reset()

    def _reset(self) -> None:
        self._cycles = self._held = self._late = 0
        self._ignored: set = set()

    def record(self, command: Command, late: bool) -> None:
        self._cycles += 1
        self._held += command.pose is None
        self._late += late
        self._ignored.update(command.ignored)

    def report(self, pose: Mapping[str, float], limited: Mapping[str, float], elapsed_s: float) -> str:
        """The line for the interval that just ended; starts the next one."""
        parts = [f"{self._cycles / elapsed_s:5.1f} Hz"]
        parts += [f"{joint} {pose[joint]:6.1f}" for joint in self._joints]
        if self._held:
            parts.append(f"WARNING no glove data, holding ({self._held} cycles)")
        if self._ignored:
            parts.append(f"WARNING bad glove value: {', '.join(sorted(self._ignored))}")
        if self._late:
            parts.append(f"WARNING {self._late} late cycles")
        if limited:
            hot = ", ".join(f"{joint} {share:.0%}" for joint, share in limited.items())
            parts.append(f"WARNING hot, force limited: {hot}")
        self._reset()
        return " | ".join(parts)


def run_loop(
    hand,
    glove: GloveSource,
    pipeline: TeleopPipeline,
    watchdog: ThermalWatchdog,
    rate_hz: float = DEFAULT_RATE_HZ,
    duration_s: Optional[float] = None,
    thermal_interval_s: float = DEFAULT_THERMAL_INTERVAL_S,
    clock: Callable[[], float] = time.perf_counter,
    sleep: Callable[[float], None] = time.sleep,
    show: Callable[[str], None] = print,
) -> None:
    """Run cycles at ``rate_hz`` until ``duration_s`` has passed (``None``: forever)."""
    period = 1.0 / rate_hz
    status = StatusLine([j for j in STATUS_JOINTS if j in pipeline.pose])
    start = deadline = last_status = clock()
    previous = start - period
    next_thermal = start

    while True:
        now = clock()
        if duration_s is not None and now - start >= duration_s:
            return
        if now < deadline:
            sleep(deadline - now)
            continue
        late = now > deadline + period
        dt = min(now - previous, MAX_DT_PERIODS * period)
        previous = now

        command = pipeline.step(glove.latest(), now, dt)
        if command.pose is not None:
            hand.set_joint_positions(command.pose)
        status.record(command, late)

        if now >= next_thermal:
            watchdog.step()
            next_thermal = now + thermal_interval_s
        if now - last_status >= STATUS_INTERVAL_S:
            limited = {
                joint: share for joint, motor_id in hand.config.joint_to_motor_map.items()
                if (share := watchdog.policy.force_fraction(motor_id)) < 1.0
            }
            show(status.report(pipeline.pose, limited, now - last_status))
            last_status = now
        deadline = next_deadline(deadline, period, now)


# ---------------------------------------------------------------- start-up and shutdown

def neutral_pose(config) -> Dict[str, float]:
    """The pose ``init_joints`` leaves the hand in."""
    missing = set(config.joint_ids) - set(config.neutral_position)
    if missing:
        raise ValueError(f"neutral_position in config.yaml lacks {sorted(missing)}")
    neutral = config.neutral_position
    return {joint: config._clamp_joint_value(joint, neutral[joint]) for joint in config.joint_ids}


def make_fake_glove(config, mode: str = "normal", **kwargs) -> FakeGlove:
    """A fake glove that bends the fingers and keeps every other joint at neutral."""
    rest = {}
    for joint, angle in neutral_pose(config).items():
        low, high = config.joint_roms_dict[joint]
        rest[joint] = (angle - low) / (high - low)
    moving = [j for j in config.joint_ids if j.rsplit("_", 1)[-1] in BENDING_JOINTS]
    return FakeGlove(moving, rest, mode, **kwargs)


def load_teleop_hand(config_path: str, mock: bool, port: Optional[str]):
    """Load the hand, refusing a real one that has no real calibration."""
    if mock:
        with tempfile.TemporaryDirectory() as folder:
            calibration = write_mock_calibration(config_path, Path(folder) / "calibration.yaml")
            return load_hand(config_path=config_path, calibration_path=str(calibration), mock=True)

    hand = load_hand(config_path=config_path)
    if is_mock_calibration(hand.config.calibration_path):
        raise RuntimeError(
            f"{hand.config.calibration_path} contains invented mock values. "
            "Delete it and calibrate the real hand first.")
    if not hand.calibrated:
        # init_joints() would otherwise start driving every joint onto its hard stops.
        raise RuntimeError("The hand is not calibrated. Run scripts/calibrate.py with this config first.")
    if port:
        hand.config = dataclasses.replace(hand.config, port=port)
    return hand


def start_hand(hand, mock: bool) -> None:
    """Connect, power up and move to neutral."""
    ok, message = hand.connect(interactive=False)
    if not ok:
        raise RuntimeError(message)
    print(message)
    if mock:
        # The stock mock reports random temperatures, which would trip the watchdog.
        count = len(hand.config.motor_ids)
        hand.motor_client.read_temperature = lambda: np.full(count, MOCK_TEMPERATURE_C)
    hand.init_joints(move_to_neutral=True)


def shut_down(hand, glove: GloveSource) -> None:
    """Torque off and disconnect. Every step runs even if an earlier one fails."""
    try:
        if hand.is_connected():
            failed = hand.disable_torque()
            if failed:
                logger.error("TORQUE MAY STILL BE ON for motors %s: cut the power.", failed)
    except Exception:
        logger.exception("TORQUE MAY STILL BE ON: could not disable it. Cut the power.")
    finally:
        try:
            ok, message = hand.disconnect()
            if not ok:
                logger.error("%s", message)
        finally:
            glove.close()


def _number(minimum: float, *, allow_minimum: bool = False):
    def parse(text: str) -> float:
        value = float(text)
        if not math.isfinite(value) or value < minimum or (value == minimum and not allow_minimum):
            raise argparse.ArgumentTypeError(f"must be {'at least' if allow_minimum else 'above'} {minimum:g}")
        return value
    return parse


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    positive, non_negative = _number(0), _number(0, allow_minimum=True)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="path to the hand's config.yaml")
    parser.add_argument("--mock", action="store_true", help="simulated hand, no hardware")
    parser.add_argument("--port", help="motor serial port, e.g. COM5 (default: find it)")
    parser.add_argument("--rate", type=positive, default=DEFAULT_RATE_HZ, help="cycles per second (default %(default)s)")
    parser.add_argument("--glove", choices=("fake", "serial"), required=True, help="where glove data comes from")
    parser.add_argument("--glove-port", help="serial port of the real glove (not supported yet)")
    parser.add_argument("--fake-mode", choices=FakeGlove.MODES, default="normal", help="fault the fake glove simulates")
    parser.add_argument("--smoothing", type=non_negative, default=DEFAULT_SMOOTHING_S,
                        help="smoothing time constant in seconds; larger = smoother but slower, 0 = off (default %(default)s)")
    parser.add_argument("--max-speed", type=positive, default=DEFAULT_MAX_SPEED_DEG_S,
                        help="fastest any joint may move, in degrees per second (default %(default)s)")
    parser.add_argument("--thermal-interval", type=positive, default=DEFAULT_THERMAL_INTERVAL_S,
                        help="seconds between temperature checks (default %(default)s)")
    parser.add_argument("--duration", type=positive, help="stop after this many seconds (default: run until Ctrl+C)")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    try:
        hand = load_teleop_hand(args.config, args.mock, args.port)
        glove = (make_fake_glove(hand.config, args.fake_mode) if args.glove == "fake"
                 else SerialGlove(args.glove_port))
    except (OSError, RuntimeError, ValueError) as exc:  # nothing is powered yet
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    try:
        glove.start()  # first, so a missing glove never powers the hand
        start_hand(hand, args.mock)
        pipeline = TeleopPipeline(
            neutral_pose(hand.config),
            lambda fractions: hand.pose_from_fractions(fractions).as_dict(),
            smoothing_s=args.smoothing,
            max_speed_deg_s=args.max_speed,
        )
        print("Running. Press Ctrl+C to stop.")
        run_loop(hand, glove, pipeline, ThermalWatchdog(hand), rate_hz=args.rate,
                 duration_s=args.duration, thermal_interval_s=args.thermal_interval)
    except KeyboardInterrupt:
        print("Stopping.")
    finally:
        shut_down(hand, glove)
    print("Torque off, disconnected.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
