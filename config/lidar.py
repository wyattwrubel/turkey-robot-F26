"""
LiDAR settings (Hokuyo UTM-30LX on USB). One place for every number the LiDAR code uses.

Robot frame: x forward, y left, origin at the robot's centre, metres. Bearing + = left (same as
the camera, contract C2). The mounting and body numbers below are Wyatt's tape measurements
(12-07 and 12-12): they set where the robot's own body is (so the LiDAR doesn't see the wheels as
obstacles) and the body box the 1 m stop is measured from. Re-measure if the LiDAR or body changes.
"""

import os


def _env(name, default, cast=float):
    v = os.environ.get(f"LIDAR_{name}")
    return default if v is None else cast(v)


# ── Device ───────────────────────────────────────────────────────────────────
DEVICE   = _env("DEVICE", "/dev/ttyLidar", str)   # udev rule in system/udev/99-usb-serial.rules
RATE_HZ  = _env("RATE_HZ", 30.0)                  # scans used per second (the sensor does 40;
                                                  # 10 until 12-07, raised for a 30 fps UI view)

# ── Sensor (UTM-30LX spec; PP at startup overrides these if it answers) ──────
STEP_MIN   = 0        # first step (-135 deg)
STEP_MAX   = 1080     # last step (+135 deg)
STEP_FRONT = 540      # straight ahead of the sensor
STEPS_PER_REV = 1440  # 0.25 deg per step
MIN_RANGE_M = 0.10    # below this (and Hokuyo error codes < 20 mm) a reading is dropped

# ── Usable view (12-12, his call): the LiDAR sits against the front electronics box, which blocks
# both ends of its 270 deg sweep. 200 scans on the robot (~/ME450/test-data/lidar-self-2026-12-12.csv)
# returned nothing valid in every scan from -135 to -116.5 deg and from +114.75 to +135 deg (sensor
# frame, + = left). Everything outside VIEW_MIN_DEG..VIEW_MAX_DEG is dropped before the guard and the
# UI see it (2.5 deg margin past the blocked edges). Re-measure with bench/lidar_bench.py --csv if
# the LiDAR or the box moves.
VIEW_MIN_DEG = _env("VIEW_MIN_DEG", -114.0)
VIEW_MAX_DEG = _env("VIEW_MAX_DEG", 112.0)
MAX_RANGE_M = 30.0

# ── Mounting (his tape, 12-12) ───────────────────────────────────────────────
MOUNT_X_M     = _env("MOUNT_X_M", 0.454)    # sensor centre ahead of the robot centre: 19.375 - 1.5 =
                                            # 17.875 in (0.35 placeholder until 12-12)
MOUNT_Y_M     = _env("MOUNT_Y_M", 0.0)      # + = left of centre; on the centre line (no offset given)
MOUNT_YAW_DEG = _env("MOUNT_YAW_DEG", 0.0)  # sensor's 0 deg vs the robot's forward, + = left
UPSIDE_DOWN   = _env("UPSIDE_DOWN", 0, int) == 1   # mounted cable-up / flipped: mirrors left-right

# ── Robot body (his tape: front 12-07, rear and width 12-12) ─────────────────
ROBOT_FRONT_X_M    = _env("ROBOT_FRONT_X_M", 0.492)   # front-most point: 19.375 in, centre to front
                                                      # (his tape, 12-07; 0.40 placeholder until 12-12)
ROBOT_REAR_X_M     = _env("ROBOT_REAR_X_M", -0.492)   # back-most point: 19.375 in, centre to back
                                                      # (-0.40 placeholder until 12-12)
ROBOT_HALF_WIDTH_M = _env("ROBOT_HALF_WIDTH_M", 0.318) # centre to the widest side: 12.5 in
                                                      # (0.35 placeholder until 12-12)
SELF_MARGIN_M      = 0.05   # points this close outside the body box count as the robot itself

# ── Obstacle guard (S1: 0 collisions, >= 1 m clearance) ──────────────────────
CORRIDOR_MARGIN_M = _env("CORRIDOR_MARGIN_M", 0.15)  # added to the half width each side
# S1 (">= 1 m clearance"): anything the LiDAR sees within STOP_M of the robot's body, at ANY angle in
# its usable view (VIEW_MIN_DEG..VIEW_MAX_DEG), stops every wheel (forward, reverse and turning in place) until it is farther than
# STOP_M + RELEASE_M. Since 12-12 (his call: full angular coverage). Before that only a ~1 m wide lane
# straight ahead counted, and only forward motion stopped. STOP_M was 1.0 until 12-07, 0.5 until 12-12.
# Blind: the ~134 deg behind the sensor (the box blocks the ends of its sweep, the body the rest).
STOP_M  = _env("STOP_M", 1.0)
RELEASE_M = _env("RELEASE_M", 0.10)   # hysteresis: the stop lets go at STOP_M + this
SLOW_M  = _env("SLOW_M", 2.5)    # forward speed scales down linearly from SLOW_M to STOP_M
# The slow zone never scales a forward command below this (m/s, the faster wheel). The drive sends
# duty 0 when both sides are under 0.5 m/s (DCMotorDriver.ol_zero_threshold), so without a floor
# the slow-down became a stop: 12-08 the chase stopped 1.47 m from the decoy, short of its 1 m hold.
CRAWL_M_S = _env("CRAWL_M_S", 0.6)
STALE_S = _env("STALE_S", 0.5)   # no scan for this long while the LiDAR is on: no forward motion

# ── Dropouts (12-07: the Hokuyo fell off USB 6 times in 4 min and took Main.py down) ──────────
REOPEN_S   = _env("REOPEN_S", 0.5)                # after a dropout, try to reopen this often
# One line per dropout and per recovery, with the evidence for "power" vs "USB" (tools/lidar-watch)
EVENTS_LOG = os.environ.get("LIDAR_EVENTS_LOG", os.path.expanduser("~/ME450/lidar-events.log"))
# After a reconnect, the sensor's own clock within this of where it should be = it never lost
# power (the USB link dropped); far behind = it restarted (its 12 V dipped or cut out).
STAMP_SLACK_MS = 3000

# ── Simulation (--lidar sim) ─────────────────────────────────────────────────
# Round obstacles in zone coordinates (metres, the map's frame): [(x, y, radius), ...].
# Empty = an open lot. Tests put their own in.
SIM_OBSTACLES = []
