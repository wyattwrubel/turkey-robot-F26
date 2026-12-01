"""
lidar_bench.py: first bring-up of the Hokuyo UTM-30LX, on its own (no Main.py, no drivetrain).
Runs on the Pi or a laptop with the sensor on USB and 12 V from a bench supply or the regulator.

    python bench/lidar_bench.py                    # 50 scans from /dev/ttyLidar
    python bench/lidar_bench.py --device /dev/ttyACM0 --scans 200 --csv ~/ME450/test-data/scan.csv

Prints the sensor's identity and parameters, the scan rate, how many readings were valid, and
what the robot would do with them: the nearest point and its bearing (+ = left), and the clear
distance ahead in the robot's path with the guard's verdict (clear / slow / stop).
Checks to do with it:
  1. Hold a box straight in front at ~1 m: bearing near 0, front clearance ~1 m minus the
     mount-to-front distance. If the box shows at a + bearing when it's on the RIGHT, the
     sensor is mounted flipped: set LIDAR_UPSIDE_DOWN=1 (config/lidar.py).
  2. Walk the box to the left: bearing goes positive.
  3. With nothing near, the robot's own wheels and body must not show as the nearest point. If
     they do, measure and set ROBOT_HALF_WIDTH_M / ROBOT_FRONT_X_M / MOUNT_X_M.
"""

import argparse
import csv
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import lidar as cfg  # noqa: E402
from Sensors.Hokuyo import Hokuyo  # noqa: E402
from Sensors import LidarProcessing as lp  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--device", default=cfg.DEVICE)
    ap.add_argument("--scans", type=int, default=50)
    ap.add_argument("--csv", default=None, help="save every scan's raw ranges (mm) here")
    args = ap.parse_args()

    hok = Hokuyo(args.device)
    try:
        info = hok.start()
        for k in ("PROD", "VEND", "FIRM", "SERI", "MODL", "DMIN", "DMAX", "AMIN", "AMAX", "AFRT",
                  "ARES", "SCAN"):
            if k in info:
                print(f"  {k}: {info[k]}")
        writer = None
        if args.csv:
            fh = open(Path(args.csv).expanduser(), "w", newline="")
            writer = csv.writer(fh)
        good = bad = 0
        t0 = time.monotonic()
        for i in range(args.scans):
            ranges = hok.read_scan()
            if ranges is None:
                bad += 1
                continue
            good += 1
            if writer:
                writer.writerow([f"{time.monotonic() - t0:.3f}"] + ranges)
            x, y = lp.to_points(ranges, hok.angles(len(ranges)))
            s = lp.summarize(x, y)
            f = lp.speed_factor(s["front_m"])
            verdict = "clear" if f == 1.0 else ("STOP" if f == 0.0 else f"slow x{f:.2f}")
            front = "clear" if math.isinf(s["front_m"]) else f"{s['front_m']:.2f} m"
            near = "-" if s["bearing_deg"] is None else f"{s['nearest_m']:.2f} m at {s['bearing_deg']:+.1f} deg"
            print(f"scan {i + 1:3d}: {len(ranges)} steps, {s['n']} valid · nearest {near} · "
                  f"ahead {front} -> {verdict}")
        dt = time.monotonic() - t0
        print(f"\n{good} good, {bad} bad scans in {dt:.1f} s ({good / dt:.1f} scans/s polled)")
    finally:
        hok.stop()


if __name__ == "__main__":
    main()
