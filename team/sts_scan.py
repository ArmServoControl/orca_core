"""Scan a Feetech STS bus and print each servo's ID, position, voltage and temperature.

Read-only: it never enables torque or moves a servo.

Usage:
    uv run python team/sts_scan.py COM5
    uv run python team/sts_scan.py COM5 --max-id 30
"""

import argparse

from orca_core.hardware.feetech import COMM_SUCCESS, PortHandler, sms_sts

STS_PRESENT_POSITION = 56
STS_PRESENT_VOLTAGE = 62  # 0.1 V per unit
STS_PRESENT_TEMPERATURE = 63  # deg C
STEPS_PER_REV = 4096


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("port", help="serial port of the FE-URT board, e.g. COM5 or /dev/ttyUSB0")
    parser.add_argument("--baud", type=int, default=1_000_000)
    parser.add_argument("--max-id", type=int, default=30, help="highest ID to ping")
    args = parser.parse_args()

    port = PortHandler(args.port)
    try:
        opened = port.openPort()
    except Exception as exc:
        opened = False
        print(exc)
    if not opened:
        print(f"Could not open {args.port}. Check the port name and that FD is closed.")
        return 1
    if not port.setBaudRate(args.baud):
        print(f"Could not set baud rate {args.baud}.")
        port.closePort()
        return 1

    bus = sms_sts(port)
    found = []
    try:
        for servo_id in range(0, args.max_id + 1):
            model, result, _ = bus.ping(servo_id)
            if result != COMM_SUCCESS:
                continue

            position, result, _ = bus.read2ByteTxRx(servo_id, STS_PRESENT_POSITION)
            voltage, _, _ = bus.read1ByteTxRx(servo_id, STS_PRESENT_VOLTAGE)
            temperature, _, _ = bus.read1ByteTxRx(servo_id, STS_PRESENT_TEMPERATURE)

            angle = position * 360.0 / STEPS_PER_REV if result == COMM_SUCCESS else float("nan")
            found.append(servo_id)
            print(
                f"ID {servo_id:3d} | model {model:5d} | position {position:4d} ({angle:6.1f} deg)"
                f" | {voltage / 10:4.1f} V | {temperature:3d} C"
            )
    finally:
        port.closePort()

    print(f"\nFound {len(found)} servo(s): {found}")
    if len(found) != len(set(found)):
        print("Warning: duplicate IDs reported.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
