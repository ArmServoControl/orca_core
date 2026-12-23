"""Move ONE STS3215 servo a little and back, using our StsClient driver.

What it does, in order:
  1. connects and sets the servo to position mode
  2. limits its strength (default 20 %) BEFORE turning it on
  3. turns it on, moves +15 deg, back, -15 deg, back
  4. prints position, temperature and current after each move
  5. turns it off again, even if something goes wrong

Run with the servo NOT attached to the hand (free to turn), one servo first:
    uv run python team/sts_move_test.py COM5 --id 1
Dry run on a pretend servo, no hardware:
    uv run python team/sts_move_test.py mock --id 1 --mock
"""

import argparse
import logging
import time

import numpy as np

from orca_core.hardware.mock_sts_client import MockStsClient
from orca_core.hardware.sts_client import StsClient

SERVO_MODE = 5          # ORCA's "position mode with a strength limit"
FULL_STRENGTH_MA = StsClient.max_current_ma  # 2500 mA = 100 %


def report(client, motor_id, label):
    read = client.read_position_velocity_current()
    temp = client.read_temperature()
    deg = np.degrees(read.position[0])
    print(f"{label:<14} position {deg:8.1f} deg | current {read.current[0]:6.0f} mA"
          f" | temperature {temp[0]:4.0f} C")
    return read.position[0]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("port", help="e.g. COM5 (Windows) or /dev/ttyUSB0")
    parser.add_argument("--id", type=int, required=True, help="the ONE servo to move")
    parser.add_argument("--step-deg", type=float, default=15.0, help="how far to move each way")
    parser.add_argument("--strength", type=float, default=20.0, help="strength limit in percent")
    parser.add_argument("--mock", action="store_true", help="use a pretend servo")
    args = parser.parse_args()

    if not 0 < args.strength <= 50:
        print("Keep --strength between 1 and 50 percent for a first test.")
        return 1
    if not 0 < args.step_deg <= 45:
        print("Keep --step-deg between 1 and 45 for a first test.")
        return 1

    if not args.mock:
        answer = input(f"Servo {args.id} must be free to turn (not on the hand). Continue? [y/N] ")
        if answer.strip().lower() != "y":
            return 0

    logging.basicConfig(level=logging.WARNING)
    cls = MockStsClient if args.mock else StsClient
    client = cls([args.id], port=args.port)
    ids = [args.id]
    step = np.radians(args.step_deg)

    client.connect()
    try:
        client.set_operating_mode(ids, SERVO_MODE)
        client.write_desired_current(ids, np.array([FULL_STRENGTH_MA * args.strength / 100]))
        start = report(client, args.id, "start")

        lo, hi = client.position_range_rad or (-np.inf, np.inf)
        client.set_torque_enabled(ids, True)
        for label, target in (("+step", start + step), ("back", start),
                              ("-step", start - step), ("back again", start)):
            if not lo <= target <= hi:
                # The servo counts 0..4095 per turn; crossing that point would
                # make it spin the long way round. Skip rather than risk it.
                print(f"{label:<14} skipped: would cross the 0/4095 point")
                continue
            client.write_desired_pos(ids, np.array([target]))
            time.sleep(1.0)
            now = report(client, args.id, label)
            error = np.degrees(now - target)
            if abs(error) > 3:
                print(f"   note: {error:+.1f} deg away from the target")
    finally:
        try:
            client.set_torque_enabled(ids, False)
        finally:
            client.disconnect()
    print("Done; torque is off.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
