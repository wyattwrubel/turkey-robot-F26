"""
Turns one LiDAR scan into what the robot acts on. Pure numpy, no hardware, so it runs the same on
the robot, in --lidar sim, and in tests/check_lidar.py.

Robot frame: x forward, y left, origin at the robot centre (config/lidar.py). Bearing + = left.
"""

import math

import numpy as np

from config import lidar as cfg


def in_view(angles_rad):
    """True where a sensor-frame angle is inside the usable view (config VIEW_MIN_DEG..VIEW_MAX_DEG)."""
    deg = np.degrees(np.asarray(angles_rad, dtype=float))
    return (deg >= cfg.VIEW_MIN_DEG - 1e-9) & (deg <= cfg.VIEW_MAX_DEG + 1e-9)


def to_points(ranges_mm, angles_rad, *, mount_x=None, mount_y=None, mount_yaw_deg=None,
              upside_down=None):
    """
    Valid readings -> (x, y) in the robot frame, metres. Drops readings outside the usable view
    (VIEW_MIN_DEG..VIEW_MAX_DEG, the sensor's own angles, where the electronics box doesn't block it),
    Hokuyo error codes and anything outside [MIN_RANGE_M, MAX_RANGE_M], then anything inside the
    robot's own body box.
    """
    mount_x = cfg.MOUNT_X_M if mount_x is None else mount_x
    mount_y = cfg.MOUNT_Y_M if mount_y is None else mount_y
    yaw = math.radians(cfg.MOUNT_YAW_DEG if mount_yaw_deg is None else mount_yaw_deg)
    flip = cfg.UPSIDE_DOWN if upside_down is None else upside_down

    r = np.asarray(ranges_mm, dtype=float) / 1000.0
    a = np.asarray(angles_rad, dtype=float)
    ok = in_view(a)                       # sensor's own angles: the box sits on the sensor's sides
    if flip:
        a = -a
    ok &= (r >= cfg.MIN_RANGE_M) & (r <= cfg.MAX_RANGE_M)
    r, a = r[ok], a[ok] + yaw
    x = mount_x + r * np.cos(a)
    y = mount_y + r * np.sin(a)

    m = cfg.SELF_MARGIN_M
    body = ((x <= cfg.ROBOT_FRONT_X_M + m) & (x >= cfg.ROBOT_REAR_X_M - m)
            & (np.abs(y) <= cfg.ROBOT_HALF_WIDTH_M + m))
    return x[~body], y[~body]


def summarize(x, y):
    """
    The numbers the guard and the UI use:
      front_m     clear distance from the robot's front to the nearest point in the forward
                  corridor (robot width + margin each side); inf if the corridor is clear
      clear_m     distance from the robot's body box (front/rear/half width) to the nearest point,
                  any angle; inf if none. The all-around stop (S1) uses this.
      clear_bearing_deg  bearing of that point from the robot centre, + = left
      nearest_m   distance from the robot centre to the nearest point anywhere; inf if none
      bearing_deg bearing of that nearest point, + = left
      n           valid points after filtering
    """
    out = {"front_m": math.inf, "clear_m": math.inf, "clear_bearing_deg": None,
           "nearest_m": math.inf, "bearing_deg": None, "n": int(len(x))}
    if len(x) == 0:
        return out
    dx = np.maximum(0.0, np.maximum(x - cfg.ROBOT_FRONT_X_M, cfg.ROBOT_REAR_X_M - x))
    dy = np.maximum(0.0, np.abs(y) - cfg.ROBOT_HALF_WIDTH_M)
    c = np.hypot(dx, dy)
    j = int(np.argmin(c))
    out["clear_m"] = float(c[j])
    out["clear_bearing_deg"] = float(math.degrees(math.atan2(y[j], x[j])))
    half = cfg.ROBOT_HALF_WIDTH_M + cfg.CORRIDOR_MARGIN_M
    ahead = (x > cfg.ROBOT_FRONT_X_M) & (np.abs(y) <= half)
    if ahead.any():
        out["front_m"] = float(np.min(x[ahead]) - cfg.ROBOT_FRONT_X_M)
    d = np.hypot(x, y)
    i = int(np.argmin(d))
    out["nearest_m"] = float(d[i])
    out["bearing_deg"] = float(math.degrees(math.atan2(y[i], x[i])))
    return out


def range_at_bearing(x, y, bearing_deg, half_width_deg=1.5):
    """
    Distance (m, from the robot centre) to the nearest point within +/- half_width_deg of a
    bearing, or None. For pairing a camera bearing with a LiDAR range later (F5).
    """
    if len(x) == 0:
        return None
    b = np.degrees(np.arctan2(y, x))
    sel = np.abs(b - bearing_deg) <= half_width_deg
    return float(np.min(np.hypot(x[sel], y[sel]))) if sel.any() else None


def speed_factor(front_m) -> float:
    """1 = full forward speed allowed, 0 = none; linear between STOP_M and SLOW_M."""
    if front_m is None:
        return 0.0
    if front_m <= cfg.STOP_M:
        return 0.0
    if front_m >= cfg.SLOW_M:
        return 1.0
    return (front_m - cfg.STOP_M) / (cfg.SLOW_M - cfg.STOP_M)
