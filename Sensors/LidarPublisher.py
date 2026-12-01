"""
LiDAR module for Main.py (--lidar real | sim). Publishes one summary per scan, RATE_HZ times a
second, on the "Lidar" publisher:

    {"Id": "Lidar", "Mode": "real" | "sim", "Front_m": float | None, "Nearest_m": float | None,
     "Bearing_deg": float | None, "Points": int, "t": time.monotonic()}

Front_m None (JSON-safe stand-in for inf) means the corridor ahead is clear. A missed or bad scan
publishes nothing, so a subscriber that stops hearing from it can treat the LiDAR as stale.

real: the Hokuyo on cfg.DEVICE. Opening it or turning the laser on fails loudly at startup, so
      `--lidar real` never runs silently without its sensor. Scans are read in a worker thread so
      the serial wait never blocks the asyncio loop (which also feeds the RoboClaws' timeout).
sim:  FakeLidar ray-casts the robot's pose against round obstacles (cfg.SIM_OBSTACLES).
"""

import asyncio
import math
import time

import numpy as np

from config import lidar as cfg
from Sensors import LidarProcessing as lp


def _finite(v):
    return None if v is None or not math.isfinite(v) else round(float(v), 3)


class FakeLidar:
    """A 270 deg, 0.25 deg scanner in the zone frame (+Y points down, heading + = CCW / left)."""

    def __init__(self, obstacles=None):
        self.obstacles = list(cfg.SIM_OBSTACLES if obstacles is None else obstacles)
        n = cfg.STEP_MAX - cfg.STEP_MIN + 1
        k = 2 * math.pi / cfg.STEPS_PER_REV
        self.angles = (np.arange(n) + cfg.STEP_MIN - cfg.STEP_FRONT) * k

    def scan(self, pose):
        """Ranges in mm (0 = no return, which the processing drops) from pose [x, y, theta]."""
        rx, ry, th = float(pose[0]), float(pose[1]), float(pose[2])
        yaw = math.radians(cfg.MOUNT_YAW_DEG)
        # Sensor position in the zone frame. Robot forward = (cos th, -sin th), left = (-sin th, -cos th).
        fx, fy = math.cos(th), -math.sin(th)
        lx, ly = -math.sin(th), -math.cos(th)
        sx = rx + cfg.MOUNT_X_M * fx + cfg.MOUNT_Y_M * lx
        sy = ry + cfg.MOUNT_X_M * fy + cfg.MOUNT_Y_M * ly
        a = self.angles + yaw
        dx = np.cos(a) * fx + np.sin(a) * lx            # ray directions in the zone frame
        dy = np.cos(a) * fy + np.sin(a) * ly
        best = np.full(len(a), np.inf)
        for ox, oy, rad in self.obstacles:
            cx, cy = ox - sx, oy - sy
            t_c = cx * dx + cy * dy                     # along-ray distance to closest approach
            d2 = cx * cx + cy * cy - t_c * t_c
            hit = (t_c > 0) & (d2 <= rad * rad)
            t_hit = t_c - np.sqrt(np.maximum(rad * rad - d2, 0.0))
            best = np.where(hit & (t_hit > 0) & (t_hit < best), t_hit, best)
        mm = np.where(np.isfinite(best) & (best <= cfg.MAX_RANGE_M), best * 1000.0, 0.0)
        return mm.astype(int).tolist()


class LidarDriver:
    def __init__(self, publisher, mode="real", obstacles=None, hokuyo=None):
        if mode not in ("real", "sim"):
            raise ValueError(f"LiDAR mode must be real or sim, got {mode!r}")
        self.publisher = publisher
        self.mode = mode
        self.running = True
        self.pose = None
        self.last = None              # last published summary
        self._errors = 0
        if mode == "real":
            from Sensors.Hokuyo import Hokuyo
            self.hok = hokuyo or Hokuyo()
            info = self.hok.start()
            print(f"[LIDAR] Hokuyo on {cfg.DEVICE}: {info.get('PROD', '?')} "
                  f"serial {info.get('SERI', '?')}, steps {self.hok.step_min}-{self.hok.step_max}")
            self.angles = None
        else:
            self.fake = FakeLidar(obstacles)
            self.angles = self.fake.angles
            print(f"[LIDAR] Simulated, {len(self.fake.obstacles)} obstacle(s)")

    async def RobotPose_Receiver(self, data):
        self.pose = np.asarray(data, dtype=float)

    def process(self, ranges):
        if self.angles is None or len(self.angles) != len(ranges):
            self.angles = np.asarray(self.hok.angles(len(ranges)))
        x, y = lp.to_points(ranges, self.angles)
        s = lp.summarize(x, y)
        return {"Id": "Lidar", "Mode": self.mode, "Front_m": _finite(s["front_m"]),
                "Nearest_m": _finite(s["nearest_m"]),
                "Bearing_deg": None if s["bearing_deg"] is None else round(s["bearing_deg"], 1),
                "Points": s["n"], "t": time.monotonic()}

    async def read_once(self):
        """One scan -> summary, or None if the scan failed (nothing is published then)."""
        if self.mode == "real":
            ranges = await asyncio.to_thread(self.hok.read_scan)
        else:
            if self.pose is None:
                return None
            ranges = self.fake.scan(self.pose)
        if ranges is None:
            self._errors += 1
            if self._errors in (1, 10) or self._errors % 100 == 0:
                print(f"[LIDAR] bad or missed scan ({self._errors} so far)")
            return None
        return self.process(ranges)

    async def Runner(self):
        period = 1.0 / cfg.RATE_HZ
        while self.running:
            t0 = time.monotonic()
            msg = await self.read_once()
            if msg is not None:
                self.last = msg
                await self.publisher.publish(msg)
            await asyncio.sleep(max(0.0, period - (time.monotonic() - t0)))

    def stop(self):
        self.running = False
        if self.mode == "real":
            self.hok.stop()
