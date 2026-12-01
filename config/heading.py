"""
Heading settings (W1). The robot's heading θ is in the zone map's frame, radians, + = CCW / left
(the same sense as the camera bearing, contract C2).

Where θ comes from on the real robot (DriveTrain/DriveTrainDriver.py):
  1. The BNO055 in IMUPLUS mode: gyro + accelerometer fusion, no magnetometer, so the drive
     motors' magnetic field can't pull it. The heading it gives is relative to where it started,
     so the drivetrain only uses its changes, added onto the robot's own θ.
  2. If the IMU is missing or quiet for IMU_STALE_S: the wheels. ω = (v_r - v_l) / ENCODER_TRACK_M.
     A skid-steer robot slips in turns, so its effective track is wider than the real one; 1.2 m
     is the value W26's simulation used (0.6 m wheel base / 0.5). CALIBRATE: spin the robot a few
     full turns in place, compare the logged θ with the real turns, scale ENCODER_TRACK_M.
The robot's θ at startup is START_HEADING_DEG: place it facing that way in the zone map before
starting (0 = facing the map's +x).
"""

import os


def _env(name, default, cast=float):
    v = os.environ.get(f"HEADING_{name}")
    return default if v is None else cast(v)


START_HEADING_DEG = _env("START_DEG", 0.0)

# BNO055
IMU_BUS    = _env("IMU_BUS", 3, int)            # the Pi's I2C bus 3 (W26 wiring)
IMU_ADDR   = 0x28
IMU_MODE   = _env("IMU_MODE", "imuplus", str)   # "imuplus" (gyro + accel) or "ndof" (adds the compass)
# The BNO055's euler heading grows clockwise seen from above; θ grows CCW, so -1. If the board is
# mounted upside down (chip facing the ground) the sense flips: set +1. CHECK on the bench.
IMU_SIGN   = _env("IMU_SIGN", -1.0)
IMU_STALE_S = _env("IMU_STALE_S", 0.5)          # no IMU heading for this long -> encoder heading

# Encoder fallback
ENCODER_TRACK_M = _env("ENCODER_TRACK_M", 1.2)  # CALIBRATE (see above)
