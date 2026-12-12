"""
LiDAR module for Main.py (--lidar real | sim). Publishes one summary per scan, RATE_HZ times a
second, on the "Lidar" publisher:

    {"Id": "Lidar", "Mode": "real" | "sim", "Front_m": float | None, "Clear_m": float | None,
     "ClearBearing_deg": float | None, "Nearest_m": float | None,
     "Bearing_deg": float | None, "NearestRaw_m": float | None,
     "NearestRawBearing_deg": float | None, "Points": int, "Scan": {...}, "t": time.monotonic()}

Nearest_m / Bearing_deg are robot-frame (from the robot centre, body filtered); NearestRaw_* are
straight from the sensor (raw_nearest), which is what the UI shows since 12-07.

Front_m None (JSON-safe stand-in for inf) means the corridor ahead is clear. A missed or bad scan
publishes nothing, so a subscriber that stops hearing from it can treat the LiDAR as stale.

real: the Hokuyo on cfg.DEVICE. Opening it or turning the laser on fails loudly at startup, so
      `--lidar real` never runs silently without its sensor. Scans are read in a worker thread so
      the serial wait never blocks the asyncio loop (which also feeds the RoboClaws' timeout).
      A dropout after startup (12-07) closes the port, publishes nothing (the guard goes stale:
      no forward motion), reopens every REOPEN_S, and logs LOST/BACK lines with a power-vs-USB
      verdict to cfg.EVENTS_LOG (watch it with tools/lidar-watch.sh).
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


# The UI's live view (12-05): 1 deg bins over the usable view only (12-12: was the full -135..+135).
SCAN_STEP_DEG = 1
SCAN_START_DEG = math.ceil(cfg.VIEW_MIN_DEG)
SCAN_BINS = math.floor(cfg.VIEW_MAX_DEG) - SCAN_START_DEG + 1


def scan_bins(ranges_mm, angles_rad):
    """The scan for the UI's live LiDAR view: the nearest valid return in each 1 degree bin across
    the usable view (VIEW_MIN_DEG right to VIEW_MAX_DEG left; was -135..+135 until 12-12), sensor
    frame, 0 = straight ahead, in cm; 0 = no return there. The page draws its field of view from
    start_deg and the bin count, so it follows the config.
    271 small ints instead of 1,081 floats, so the page can redraw it up to 30 times a second."""
    r = np.asarray(ranges_mm, dtype=np.float64) / 1000.0
    deg = np.degrees(np.asarray(angles_rad, dtype=np.float64))
    ok = np.isfinite(r) & (r >= cfg.MIN_RANGE_M) & (r <= cfg.MAX_RANGE_M) & lp.in_view(angles_rad)
    idx = np.floor((deg - SCAN_START_DEG) / SCAN_STEP_DEG + 0.5).astype(int)
    ok &= (idx >= 0) & (idx < SCAN_BINS)
    best = np.full(SCAN_BINS, np.inf)
    np.minimum.at(best, idx[ok], r[ok])
    cm = np.where(np.isfinite(best), np.round(best * 100.0), 0)
    return {"start_deg": SCAN_START_DEG, "step_deg": SCAN_STEP_DEG, "r_cm": cm.astype(int).tolist()}


def raw_nearest(ranges_mm, angles_rad):
    """
    The UI's "nearest" (12-07, his call): straight-line distance from the sensor itself to its
    closest valid return, and that return's bearing (sensor frame, + = left), with no robot-frame
    math: no mount offset, no body box. Only the Hokuyo's own limits apply (under MIN_RANGE_M or
    an error code is dropped). The guard keeps using Front_m in the robot frame. Note: a part of
    the robot inside the sensor's view would show up here. (None, None) if nothing valid.
    """
    r = np.asarray(ranges_mm, dtype=np.float64) / 1000.0
    a = np.asarray(angles_rad, dtype=np.float64)
    ok = np.isfinite(r) & (r >= cfg.MIN_RANGE_M) & (r <= cfg.MAX_RANGE_M) & lp.in_view(a)
    if not ok.any():
        return None, None
    i = int(np.argmin(np.where(ok, r, np.inf)))
    deg = math.degrees(a[i]) * (-1 if cfg.UPSIDE_DOWN else 1)
    return round(float(r[i]), 3), round(deg, 1)


def dropout_verdict(stamp_before, mono_before, stamp_after, mono_after,
                    wrap=1 << 24, slack=None):
    """
    Was a dropout the USB link or the sensor's power? The Hokuyo's clock (ms since power-up) keeps
    running through a USB drop and starts over when it loses power. Compare where it is after the
    reconnect with where it would be had it kept running. Returns (verdict, detail).
    """
    slack = cfg.STAMP_SLACK_MS if slack is None else slack
    if stamp_before is None or stamp_after is None:
        return "unknown", "no sensor clock reading on one side of the gap"
    expected = (stamp_before + (mono_after - mono_before) * 1000.0) % wrap
    off = (stamp_after - expected + wrap / 2) % wrap - wrap / 2     # signed, wrap-safe
    detail = f"sensor clock {stamp_after} ms, expected ~{expected:.0f} ({off:+.0f} ms)"
    if abs(off) <= slack:
        return "usb", detail + ": it kept running, so the USB link dropped (cable, plug, extension)"
    return "power", detail + ": it restarted, so it lost power (12 V feed: regulator, XT30, bus bars)"


class LidarDriver:
    def __init__(self, publisher, mode="real", obstacles=None, hokuyo=None, opener=None,
                 events_path=None):
        if mode not in ("real", "sim"):
            raise ValueError(f"LiDAR mode must be real or sim, got {mode!r}")
        self.publisher = publisher
        self.mode = mode
        self.running = True
        self.pose = None
        self.last = None              # last published summary
        self._errors = 0
        self.events_path = cfg.EVENTS_LOG if events_path is None else events_path
        self.dropouts = 0             # since start
        self._lost = None             # while down: {"mono", "wall", "stamp", "stamp_mono", "why", "tries"}
        self._last_try = 0.0
        self._stamp_mono = None       # monotonic time of the last good scan's sensor clock
        if mode == "real":
            from Sensors.Hokuyo import Hokuyo
            self._open = opener or (lambda: Hokuyo())
            self.hok = hokuyo or self._open()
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
        raw_m, raw_deg = raw_nearest(ranges, self.angles)
        return {"Id": "Lidar", "Mode": self.mode, "Front_m": _finite(s["front_m"]),
                "Clear_m": _finite(s["clear_m"]),
                "ClearBearing_deg": None if s["clear_bearing_deg"] is None
                else round(s["clear_bearing_deg"], 1),
                "Nearest_m": _finite(s["nearest_m"]),
                "Bearing_deg": None if s["bearing_deg"] is None else round(s["bearing_deg"], 1),
                "NearestRaw_m": raw_m, "NearestRawBearing_deg": raw_deg,
                "Points": s["n"], "Scan": scan_bins(ranges, self.angles), "t": time.monotonic()}

    # ── Dropouts: never take Main.py down (12-07) ─────────────────────────────────────────────
    def _event(self, text):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {text}"
        print(f"[LIDAR] {text}", flush=True)
        try:
            with open(self.events_path, "a") as f:
                f.write(line + "\n")
        except OSError:
            pass

    def _drop(self, err):
        """The port failed (unplugged, reset, power): close it, publish nothing (the guard goes
        stale and blocks forward motion), and let read_once reopen it."""
        self.dropouts += 1
        self._lost = {"mono": time.monotonic(), "stamp": getattr(self.hok, "last_stamp_ms", None),
                      "stamp_mono": self._stamp_mono, "why": f"{type(err).__name__}: {err}",
                      "tries": 0}
        try:
            self.hok.stop()
        except Exception:      # noqa: BLE001 -- the port is already gone
            pass
        self.hok = None
        self._event(f"LOST  #{self.dropouts}  {self._lost['why']}  (wheels: no forward motion until back)")

    async def _reopen(self):
        now = time.monotonic()
        if now - self._last_try < cfg.REOPEN_S:
            return None
        self._last_try = now
        self._lost["tries"] += 1
        hok = None
        try:
            hok = await asyncio.to_thread(self._open)
            await asyncio.to_thread(hok.start)
            ranges = await asyncio.to_thread(hok.read_scan)
        except Exception:      # noqa: BLE001 -- not back yet (no /dev/ttyLidar, still booting)
            if hok is not None:
                hok.stop()     # swallows its own errors
            return None
        self.hok, self.angles = hok, None
        lost, back = self._lost, time.monotonic()
        verdict, detail = dropout_verdict(lost["stamp"], lost["stamp_mono"],
                                          getattr(hok, "last_stamp_ms", None), back)
        self._event(f"BACK  #{self.dropouts}  down {back - lost['mono']:.1f} s, {lost['tries']} tries  "
                    f"[{verdict.upper()}] {detail}")
        self._lost = None
        if ranges is not None:
            self._stamp_mono = back
        return ranges

    async def read_once(self):
        """One scan -> summary, or None if the scan failed (nothing is published then)."""
        if self.mode == "real":
            if self.hok is None:
                ranges = await self._reopen()
                if ranges is None:
                    return None
            else:
                try:
                    ranges = await asyncio.to_thread(self.hok.read_scan)
                except asyncio.CancelledError:
                    raise
                except Exception as e:      # noqa: BLE001 -- SerialException, OSError, ...
                    self._drop(e)
                    return None
                if ranges is not None:
                    self._stamp_mono = time.monotonic()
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
        if self.mode == "real" and self.hok is not None:
            self.hok.stop()
