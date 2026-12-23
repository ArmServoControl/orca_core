"""Lower a motor's force gradually as it heats up, before it shuts itself down.

Complements :mod:`.motor_faults`, which acts after a motor has overheated and
stopped. Two parts:

``ThermalPolicy``
    Pure logic: temperatures in, actions out. No bus, no clock.
``ThermalWatchdog``
    Reads the hand's temperatures, asks the policy, and applies the result.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, fields
from typing import Dict, List, Mapping, Optional

import numpy as np

logger = logging.getLogger(__name__)

# Action kinds.
WARN = "warn"          # hot, force unchanged
DERATE = "derate"      # force limit lowered
HOLD = "hold"          # motor held off, force limit 0
RELEASE = "release"    # no longer held off, force limit still reduced
RESTORE = "restore"    # full force limit again
COOLED = "cooled"      # below the warning level again
SKIP = "skip"          # no usable temperature this cycle, nothing changed


@dataclass(frozen=True)
class ThermalConfig:
    """Thresholds in degC; the ``thermal:`` block of config.yaml."""

    warn_c: float = 55.0
    derate_start_c: float = 58.0
    derate_end_c: float = 66.0
    # Share of the normal force limit left at derate_end_c.
    min_force_fraction: float = 0.3
    hold_c: float = 68.0
    # A threshold is undone only this far below itself, so force cannot flicker.
    hysteresis_c: float = 3.0

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"thermal.{field.name} must be a finite number, got {value!r}")
        if not 0 < self.warn_c <= self.derate_start_c < self.derate_end_c <= self.hold_c:
            raise ValueError(
                "thermal thresholds must satisfy 0 < warn_c <= derate_start_c < "
                f"derate_end_c <= hold_c, got {self.warn_c}, {self.derate_start_c}, "
                f"{self.derate_end_c}, {self.hold_c}")
        if not 0 < self.min_force_fraction < 1:
            raise ValueError(
                f"thermal.min_force_fraction must be between 0 and 1, got {self.min_force_fraction}")
        if not 0 < self.hysteresis_c < self.warn_c:
            raise ValueError(
                f"thermal.hysteresis_c must be positive and below warn_c, got {self.hysteresis_c}")

    @classmethod
    def from_dict(cls, raw: "Mapping | None") -> "ThermalConfig":
        """Build from the yaml block; keys left out keep their defaults."""
        if raw is None:
            return cls()
        if not isinstance(raw, Mapping):
            raise ValueError(f"thermal must be a mapping, got {raw!r}")
        unknown = set(raw) - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"unknown thermal key(s): {sorted(map(str, unknown))}")
        return cls(**raw)

    def force_fraction_at(self, temperature_c: float) -> float:
        """Share of the normal force limit for a motor heating through ``temperature_c``."""
        span = self.derate_end_c - self.derate_start_c
        progress = min(max((temperature_c - self.derate_start_c) / span, 0.0), 1.0)
        return 1.0 - progress * (1.0 - self.min_force_fraction)


@dataclass(frozen=True)
class ThermalAction:
    """One decision about one motor."""

    kind: str
    motor_id: int
    temperature_c: Optional[float]
    # Force limit now in force, as a share of normal; 0 means held off.
    force_fraction: float


@dataclass
class _MotorState:
    warned: bool = False
    held: bool = False
    # Only goes down while hot; returns to 1 in one step once cooled.
    fraction: float = 1.0

    @property
    def force_fraction(self) -> float:
        return 0.0 if self.held else self.fraction


class ThermalPolicy:
    """Decides each motor's force limit from its temperature. Pure logic."""

    def __init__(self, config: "ThermalConfig | None" = None):
        self.config = config or ThermalConfig()
        self._states: Dict[int, _MotorState] = {}

    def force_fraction(self, motor_id: int) -> float:
        """Force limit in force for one motor: 1 normal, 0 held off."""
        state = self._states.get(int(motor_id))
        return state.force_fraction if state else 1.0

    def update(self, temperatures: Mapping[int, Optional[float]]) -> List[ThermalAction]:
        """Fold in one round of readings; return only what changed or was skipped.

        ``None``, NaN and values <= 0 count as a failed read: the motor client
        reports 0 for a motor that did not answer, and treating that as "cold"
        would give a hot motor its full force back.
        """
        actions = []
        for motor_id, temperature in temperatures.items():
            motor_id = int(motor_id)
            state = self._states.setdefault(motor_id, _MotorState())
            if temperature is None or not math.isfinite(temperature) or temperature <= 0:
                actions.append(ThermalAction(SKIP, motor_id, None, state.force_fraction))
                continue
            kind = self._advance(state, float(temperature))
            if kind is not None:
                actions.append(
                    ThermalAction(kind, motor_id, float(temperature), state.force_fraction))
        return actions

    def _advance(self, state: _MotorState, temperature: float) -> Optional[str]:
        """Move one motor's state to ``temperature``; return the most important change."""
        config = self.config
        before = (state.held, state.fraction, state.warned)

        state.fraction = min(state.fraction, config.force_fraction_at(temperature))
        if temperature >= config.hold_c:
            state.held = True
        elif temperature <= config.hold_c - config.hysteresis_c:
            state.held = False
        if temperature <= config.derate_start_c - config.hysteresis_c:
            state.fraction = 1.0
        if temperature >= config.warn_c:
            state.warned = True
        elif temperature <= config.warn_c - config.hysteresis_c:
            state.warned = False

        was_held, old_fraction, was_warned = before
        if state.held:
            return None if was_held else HOLD
        if state.fraction < old_fraction:
            return RELEASE if was_held else DERATE
        if state.fraction > old_fraction:
            return RESTORE
        if was_held:
            return RELEASE
        if state.warned != was_warned:
            return WARN if state.warned else COOLED
        return None


class ThermalWatchdog:
    """Applies a :class:`ThermalPolicy` to a connected hand.

    Call :meth:`step` about once a second from the loop that drives the hand;
    it starts no thread of its own.

    The force limits in force are shared with the hand, so
    :meth:`OrcaHand.poll_faults` keeps them when it reboots or releases a
    motor. In turn, a motor the fault policy is holding off is never written
    to here, since any non-zero limit would switch it back on.
    """

    def __init__(self, hand, config: "ThermalConfig | None" = None):
        self._hand = hand
        self.policy = ThermalPolicy(config or hand.config.thermal)
        hand._thermal_ceilings_ma = {}

    def step(self) -> List[ThermalAction]:
        """Read temperatures once, act on them, and return what was decided."""
        motor_ids = self._hand.config.motor_ids
        try:
            temperatures = self._hand.get_motor_temp(as_dict=True)
        except Exception as exc:
            logger.warning("thermal: temperature read failed: %s", exc)
            temperatures = {}
        actions = self.policy.update({mid: temperatures.get(mid) for mid in motor_ids})
        self._log(actions)
        self._apply()
        return actions

    def _apply(self) -> None:
        """Bring every motor's force limit in line with the policy.

        Reduced limits are written again on every step: the write is not
        acknowledged, and anything else that sets limits would undo it.
        """
        hand = self._hand
        normal_ma = float(hand.config.max_current)
        with hand._motor_lock:
            client = hand.motor_client
            ceilings = hand._thermal_ceilings_ma
            fault_held = hand._fault_held_motors()
            limits, to_release = {}, []
            for motor_id in hand.config.motor_ids:
                fraction = self.policy.force_fraction(motor_id)
                previous = ceilings.get(motor_id)
                if fraction == 1.0 and previous is None:
                    continue
                if fraction == 1.0 and motor_id not in fault_held:
                    del ceilings[motor_id]
                else:
                    ceilings[motor_id] = normal_ma * fraction

                if fraction == 0.0:
                    if not client.hold_motor_off(motor_id):
                        logger.error("thermal: %s could not be held off; retrying next cycle",
                                     self._name(motor_id))
                elif motor_id not in fault_held:
                    limits[motor_id] = normal_ma * fraction
                    if previous == 0.0:
                        to_release.append(motor_id)
            if limits:
                client.write_desired_current(list(limits), np.array(list(limits.values())))
            # After the new limit is stored, so a release never passes through full force.
            for motor_id in to_release:
                if not client.release_motor(motor_id):
                    ceilings[motor_id] = 0.0  # release again next cycle

    def _name(self, motor_id: int) -> str:
        joint = self._hand.config.motor_to_joint_dict.get(motor_id, "unknown joint")
        return f"motor {motor_id} ({joint})"

    def _log(self, actions: List[ThermalAction]) -> None:
        skipped = [self._name(a.motor_id) for a in actions if a.kind == SKIP]
        if skipped:
            logger.warning("thermal: no temperature from %s; skipped this cycle",
                           ", ".join(skipped))
        messages = {
            WARN: (logging.WARNING, "hot, force not reduced yet"),
            DERATE: (logging.WARNING, "force limit lowered to {percent} %"),
            HOLD: (logging.ERROR, "too hot, holding the motor off (force limit 0)"),
            RELEASE: (logging.WARNING, "cooled, motor on again at {percent} % force"),
            RESTORE: (logging.INFO, "cooled, full force limit restored"),
            COOLED: (logging.INFO, "back below the warning level"),
        }
        for action in actions:
            if action.kind == SKIP:
                continue
            level, text = messages[action.kind]
            logger.log(level, "thermal: %s at %.0f degC: %s", self._name(action.motor_id),
                       action.temperature_c, text.format(percent=round(action.force_fraction * 100)))
