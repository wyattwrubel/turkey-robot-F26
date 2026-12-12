"""
LiDAR obstacle guard, applied by the drivetrain to every wheel command after the ramp, so it holds
no matter which module (planner, MPC) sent the command. MANUAL bypasses it (DriveTrainDriver, 12-07).

All-around stop (S1, since 12-12): anything the LiDAR sees within STOP_M of the robot's body, at any
angle in its usable view (~226 deg, Clear_m), stops every wheel, forward, reverse and turning in place. It
lets go once the nearest point is farther than STOP_M + RELEASE_M. A LiDAR that hasn't reported for
STALE_S stops every wheel too. Before 12-12 only a lane straight ahead counted and only forward
motion stopped.

Slow zone (forward only): when both wheels' average is forward, the command is scaled by
LidarProcessing.speed_factor(front clearance): full speed beyond SLOW_M, down to a CRAWL_M_S floor
as the corridor ahead closes to STOP_M.
Disabled (no LiDAR in this run) it passes everything through unchanged.
"""

import time

import numpy as np

from config import lidar as cfg
from Sensors.LidarProcessing import speed_factor


class ProximityGuard:
    def __init__(self, enabled: bool = False, clock=time.monotonic):
        self.enabled = enabled
        self.clock = clock
        self.front_m = None        # None = clear (inf) once a scan has arrived
        self.clear_m = None        # all-around clearance from the body box; None = nothing seen
        self.clear_bearing = None  # bearing of that nearest point, deg, + = left
        self.halted = False        # inside STOP_M all around, held until STOP_M + RELEASE_M
        self.t = None              # time of the last scan
        self.state = "off" if not enabled else "stale"

    def update(self, msg: dict) -> None:
        self.front_m = msg.get("Front_m")
        self.clear_m = msg.get("Clear_m")
        self.clear_bearing = msg.get("ClearBearing_deg")
        self.t = msg.get("t", self.clock())
        if self.clear_m is None or self.clear_m > cfg.STOP_M + cfg.RELEASE_M:
            self.halted = False
        elif self.clear_m <= cfg.STOP_M:
            self.halted = True

    def factor(self) -> float:
        if not self.enabled:
            return 1.0
        if self.t is None or self.clock() - self.t > cfg.STALE_S:
            return 0.0
        return 1.0 if self.front_m is None else speed_factor(self.front_m)

    def limit(self, speeds) -> np.ndarray:
        """[v_l, v_r] -> the command the wheels may get. Sets self.state for logging and the UI."""
        v = np.asarray(speeds, dtype=np.float64)
        if not self.enabled:
            self.state = "off"
            return v
        stale = self.t is None or self.clock() - self.t > cfg.STALE_S
        forward = (v[0] + v[1]) / 2.0 > 1e-6
        spinning = v[0] * v[1] < 0 and abs(v[0] + v[1]) < 0.25 * (abs(v[0]) + abs(v[1]))
        f = self.factor()
        if stale:
            self.state = "stale"
            return np.zeros_like(v)              # no scan, no idea what's around: nothing moves
        if self.halted:
            self.state = "stop"
            return np.zeros_like(v)              # something within STOP_M, any angle: nothing moves
        if f == 0.0:
            self.state = "stop"
        elif f < 1.0:
            self.state = "slow"
        else:
            self.state = "clear"
        if not forward or spinning:
            return v
        if 0.0 < f < 1.0:
            # Crawl floor (12-08): keep the faster wheel at CRAWL_M_S (if asked for at least that),
            # ratio kept so steering is unchanged, so the drive's 0.5 m/s dead zone can't stop it.
            top = float(np.max(np.abs(v)))
            if top > 0.0:
                f = min(1.0, max(f, min(cfg.CRAWL_M_S, top) / top))
        return v * f
