"""
imu_heading.py: check the BNO055 heading on its own (no Main.py, no drivetrain). Runs on the Pi.

    python bench/imu_heading.py              # 60 s, prints 5 times a second
    python bench/imu_heading.py --seconds 300

Prints the heading the robot would use (+ = CCW / left), relative to where it started, plus the
BNO055's calibration status. Steps are in tests/heading_check.md:
  1. Robot still for the first second (the gyro settles).
  2. Turn the robot (or just the Pi stack, if the IMU rides on it) 90 deg LEFT by hand: the
     reading must go to about +90. If it goes to -90, the board is mounted flipped: set
     HEADING_IMU_SIGN=1 (config/heading.py).
  3. Turn it back: about 0. Leave it still for 5 minutes: drift under ~1 deg/min is fine.
"""

import argparse
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import heading as hcfg  # noqa: E402
from Sensors.AccelPublisher import IMUDriver, heading_from_euler  # noqa: E402

REG_CALIB_STAT = 0x35


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seconds", type=float, default=60.0)
    args = ap.parse_args()

    imu = IMUDriver(None, Simulation=False)
    first = None
    t0 = time.monotonic()
    while time.monotonic() - t0 < args.seconds:
        r = imu._get_9dof()
        if r is None:
            print("read failed")
            time.sleep(0.2)
            continue
        h = heading_from_euler(r.euler_heading)
        if first is None:
            first = h
        rel = math.degrees(math.atan2(math.sin(h - first), math.cos(h - first)))
        try:
            cal = imu.bus.read_byte_data(hcfg.IMU_ADDR, REG_CALIB_STAT)
            cal_txt = f"calib sys {cal >> 6 & 3} gyro {cal >> 4 & 3} accel {cal >> 2 & 3}"
        except OSError:
            cal_txt = "calib ?"
        print(f"{time.monotonic() - t0:6.1f} s  heading {rel:+7.1f} deg  "
              f"(gyro z {r.gyro_z:+6.1f} deg/s)  {cal_txt}")
        time.sleep(0.2)


if __name__ == "__main__":
    main()
