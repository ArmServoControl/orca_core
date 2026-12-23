"""Glove input for teleoperation: the interface, a fake glove, and the real one's placeholder.

Proposed data format (not agreed with the glove team yet): one value per joint,
0 = at the open end of its range (straight), 1 = at the closed end (fully bent),
about 50 messages per second.
"""

import math
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable, Iterable, Mapping, Optional


@dataclass(frozen=True)
class GloveReading:
    """One glove message.

    ``timestamp`` is when it was RECEIVED, on the ``time.perf_counter()`` clock
    of this computer, not the glove's own clock.
    """

    timestamp: float
    fractions: Mapping[str, float]


class GloveSource(ABC):
    """Where glove readings come from. The teleop loop only uses these methods."""

    def start(self) -> None:
        """Open the connection. Called once, before the hand is powered."""

    @abstractmethod
    def latest(self) -> Optional[GloveReading]:
        """The newest reading, or ``None`` if none has arrived yet.

        Must return at once. When the glove goes silent, keep returning the last
        reading with its ORIGINAL timestamp: that is how the loop notices.
        """

    def close(self) -> None:
        """Close the connection. Must be safe to call at any time."""


class FakeGlove(GloveSource):
    """Smooth open/close motion, with optional faults for testing.

    Modes:
        normal        fingers open and close
        dropout       the signal stops for DROPOUT_S at the end of every cycle
        out-of-range  some joints send 1.7, -0.5 or NaN during part of every cycle
        jump          every moving joint flips to the opposite end for JUMP_S
    """

    MODES = ("normal", "dropout", "out-of-range", "jump")
    MESSAGE_RATE_HZ = 50.0
    FAULT_CYCLE_S = 3.0
    DROPOUT_S = 1.0
    BAD_VALUES_S = 1.0
    JUMP_S = 0.1

    def __init__(
        self,
        moving_joints: Iterable[str],
        rest: Optional[Mapping[str, float]] = None,
        mode: str = "normal",
        period_s: float = 4.0,
        clock: Callable[[], float] = time.perf_counter,
    ):
        if mode not in self.MODES:
            raise ValueError(f"unknown fake glove mode {mode!r}; expected one of {self.MODES}")
        self._moving = list(moving_joints)
        self._rest = dict(rest or {})
        self._mode = mode
        self._period_s = period_s
        self._clock = clock
        self._start: Optional[float] = None

    def start(self) -> None:
        self._start = self._clock()

    def latest(self) -> Optional[GloveReading]:
        if self._start is None:
            return None
        # The last message sent so far; between messages the reading does not change.
        elapsed = math.floor((self._clock() - self._start) * self.MESSAGE_RATE_HZ) / self.MESSAGE_RATE_HZ
        in_cycle = elapsed % self.FAULT_CYCLE_S

        if self._mode == "dropout" and in_cycle > self.FAULT_CYCLE_S - self.DROPOUT_S:
            elapsed += (self.FAULT_CYCLE_S - self.DROPOUT_S) - in_cycle

        bend = 0.5 - 0.5 * math.cos(2 * math.pi * elapsed / self._period_s)
        if self._mode == "jump" and in_cycle >= self.FAULT_CYCLE_S - self.JUMP_S:
            bend = 1.0 - round(bend)
        fractions = {**self._rest, **{joint: bend for joint in self._moving}}
        if self._mode == "out-of-range" and in_cycle >= self.FAULT_CYCLE_S - self.BAD_VALUES_S:
            fractions.update(zip(self._moving, (1.7, -0.5, math.nan)))
        return GloveReading(self._start + elapsed, fractions)


class SerialGlove(GloveSource):
    """!!! PLACEHOLDER for the real glove: NOT IMPLEMENTED !!!

    To fill in once the glove team has fixed its format:

    1. ``start``: open the serial port (``serial.Serial(port, baud, timeout=0.1)``)
       and start a background thread that reads messages.
    2. In that thread, turn each message into ``{joint name: 0..1}`` and store
       ``GloveReading(time.perf_counter(), fractions)``. Skip a message that
       does not parse; do not re-send the previous one with a new timestamp.
    3. ``latest``: return the stored reading. ``close``: stop the thread and
       close the port.

    To agree with the glove team: joint names and order, units (0..1 or raw
    sensor values that need a per-user calibration), message framing and
    checksum, baud rate, and what 0 and 1 mean for sideways joints
    (``*_abd``), the thumb base and the wrist.
    """

    def __init__(self, port: Optional[str]):
        raise NotImplementedError(
            "The real glove is not supported yet: its data format is not agreed. "
            "Fill in SerialGlove in team/glove.py, or use --glove fake.")

    def latest(self) -> Optional[GloveReading]:
        raise NotImplementedError
