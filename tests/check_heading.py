"""
check_heading.py: laptop checks for the robot's heading (W1). No robot needed: the BNO055 is a fake
I2C bus. Run from the repo root with the laptop venv:

    python tests/check_heading.py

  1. BNO055 euler heading (clockwise degrees) -> robot heading (+ = CCW), wrapped; sign flips for an
     upside-down board.
  2. IMUDriver: checks the chip ID (missing or wrong chip raises, so Main.py can fall back), sets
     IMUPLUS (gyro + accel, no compass) by default, NDOF only when asked.
  3. Drivetrain: IMU heading CHANGES turn theta (no fixed offset), across the +/-180 deg wrap.
  4. With no IMU, or the IMU quiet > 0.5 s, theta turns from the wheels: (v_r - v_l) / track.
  5. Switching IMU -> wheels -> IMU never jumps theta, even though the IMU's own zero is arbitrary.
  6. Theta starts at START_HEADING_DEG.
  7. Main.py: full defaults to --imu real; sim to sim; an IMU that doesn't answer falls back to the
     wheels instead of stopping the robot software.
Exit code 0 means every check passed. Not covered: the real BNO055 on the robot's I2C bus 3, its
mounting sense (IMU_SIGN), and the encoder track calibration (tests/heading_check.md).
"""

import math
import subprocess
import sys
from pathlib import Path
from unittest import mock

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from config import heading as hcfg  # noqa: E402
from Sensors import AccelPublisher as AP  # noqa: E402
from DriveTrain.DriveTrainDriver import MotorDriver  # noqa: E402

FAILS = 0


def check(name, ok, detail=""):
    global FAILS
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    FAILS += 0 if ok else 1


def deg(r):
    return math.degrees(r)


# 1. Euler -> robot heading ────────────────────────────────────────────────────
check("BNO055 90 deg clockwise -> -90 deg (a right turn is negative)",
      abs(deg(AP.heading_from_euler(90.0)) + 90) < 1e-9)
check("350 deg clockwise -> +10 deg (wrapped)", abs(deg(AP.heading_from_euler(350.0)) - 10) < 1e-9)
check("upside-down board (sign +1): 90 -> +90", abs(deg(AP.heading_from_euler(90.0, sign=1.0)) - 90) < 1e-9)


# 2. IMUDriver against a fake I2C bus ──────────────────────────────────────────
class FakeBus:
    def __init__(self, chip=0xA0, fail=False):
        self.chip, self.fail, self.writes = chip, fail, []

    def read_byte_data(self, addr, reg):
        if self.fail:
            raise OSError(121, "Remote I/O error")
        return self.chip

    def write_byte_data(self, addr, reg, val):
        self.writes.append((addr, reg, val))


with mock.patch.object(AP.time, "sleep"):
    bus = FakeBus()
    AP.IMUDriver(None, Simulation=False, bus=bus)
    check("default mode IMUPLUS (0x08): CONFIG then IMUPLUS written to OPR_MODE",
          [w[2] for w in bus.writes if w[1] == 0x3D] == [0x00, 0x08], str(bus.writes))
    with mock.patch.object(hcfg, "IMU_MODE", "ndof"):
        bus = FakeBus()
        AP.IMUDriver(None, Simulation=False, bus=bus)
        check("IMU_MODE=ndof still selectable (0x0C)", bus.writes[-1][2] == 0x0C)
    for label, b in (("no answer", FakeBus(fail=True)), ("wrong chip", FakeBus(chip=0x55))):
        try:
            AP.IMUDriver(None, Simulation=False, bus=b)
            check(f"IMU {label} raises (Main.py falls back)", False, "no exception")
        except RuntimeError as e:
            check(f"IMU {label} raises (Main.py falls back)", True, str(e)[:60])


# 3-6. Drivetrain heading ──────────────────────────────────────────────────────
def fresh_md():
    md = MotorDriver(None, None, Simulated=True)
    md._dr_state[2] = 0.0
    return md


md = fresh_md()
t = 100.0
md._apply_imu_heading(1.234, t)                  # first reading: the IMU's own zero is arbitrary
check("first IMU reading only sets the reference (theta stays 0)", md._dr_state[2] == 0.0)
md._apply_imu_heading(1.234 + 0.5, t + 0.01)
check("IMU turns +0.5 rad -> theta +0.5", abs(md._dr_state[2] - 0.5) < 1e-9)
md._apply_imu_heading(3.10, t + 0.02)
md._apply_imu_heading(-3.10, t + 0.03)           # crosses +/-180: really +0.083 rad
check("delta across the +/-180 wrap is the short way", abs(md._dr_state[2] - (0.5 + (3.10 - 1.734) + (2 * math.pi - 6.20))) < 1e-9,
      f"{deg(md._dr_state[2]):.2f} deg")

md = fresh_md()
md._encoder_heading(-0.6, 0.6, 1.0, now=200.0)
check("no IMU: wheels give omega = (v_r - v_l)/track = 1.0 rad/s",
      abs(md._dr_state[2] - 1.2 / hcfg.ENCODER_TRACK_M) < 1e-9 and md.heading_source == "encoder")
md = fresh_md()
md._apply_imu_heading(0.0, 300.0)
md._encoder_heading(-0.6, 0.6, 0.1, now=300.1)
check("fresh IMU: the wheels don't touch theta", md._dr_state[2] == 0.0 and md.heading_source == "imu")

md = fresh_md()
md._apply_imu_heading(0.7, 400.0)
md._apply_imu_heading(0.9, 400.1)                # +0.2 from the IMU
md._encoder_heading(0.6, -0.6, 0.5, now=401.0)   # IMU quiet 0.9 s: wheels turn -0.5 rad
before = md._dr_state[2]
md._apply_imu_heading(-2.5, 401.05)              # IMU comes back with some other absolute value
check("IMU -> wheels -> IMU: no jump when the IMU comes back", md._dr_state[2] == before,
      f"{deg(before):.1f} deg")
md._apply_imu_heading(-2.4, 401.06)
check("and its next change applies again (+0.1)", abs(md._dr_state[2] - (before + 0.1)) < 1e-9)
check("theta after: 0.2 - 0.5 + 0.1 = -0.2 rad", abs(md._dr_state[2] + 0.2) < 1e-9)

with mock.patch.object(hcfg, "START_HEADING_DEG", 90.0):
    check("theta starts at START_HEADING_DEG", abs(deg(MotorDriver(None, None, Simulated=True)._dr_state[2]) - 90) < 1e-9)


# 7. Main.py ──────────────────────────────────────────────────────────────────
import Main  # noqa: E402
check("full defaults to --imu real", Main.parse_args(["--profile", "full"]).imu == "real")
check("sim defaults to --imu sim", Main.parse_args(["--profile", "sim"]).imu == "sim")
src = (REPO / "Main.py").read_text()
check("Main.py catches an IMU that won't start and falls back to the wheels",
      "IMU not available" in src and 'args.imu = "off"' in src)
run = subprocess.run([sys.executable, "Main.py", "--profile", "sim", "--run-for", "6"], cwd=REPO,
                     capture_output=True, text=True, timeout=180)
check("Main.py --profile sim still runs and exits 0", run.returncode == 0,
      "" if run.returncode == 0 else (run.stdout + run.stderr)[-300:])

print("\nALL PASS" if FAILS == 0 else f"\n{FAILS} check(s) FAILED")
sys.exit(1 if FAILS else 0)
