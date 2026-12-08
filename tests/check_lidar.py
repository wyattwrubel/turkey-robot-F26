"""
check_lidar.py: laptop checks for the LiDAR software (Hokuyo UTM-30LX). No sensor needed:
the Hokuyo is a fake serial port that answers SCIP 2.0 with real checksums.
Run from the repo root with the laptop venv:

    python tests/check_lidar.py

  1. SCIP 2.0: checksums, 3-char decoding, a full GD scan read back step for step, a corrupted
     line rejected, a laser that won't turn on refused at startup.
  2. Geometry: an obstacle straight ahead lands at bearing 0 and the right clearance; left is +;
     a flipped mount mirrors; error codes and the robot's own body are dropped.
  3. The guard: full speed when clear, linear slow-down 2.5 -> 1 m, no forward motion inside 1 m
     or with a stale LiDAR; reverse and spinning in place always allowed; off when disabled.
  4. The drivetrain applies it after the clamp, whatever sent the command.
  5. Simulation: FakeLidar sees an obstacle where it is, and a simulated robot driving at it at
     2 m/s stops with at least ~1 m to spare.
  6. Main.py: --lidar defaults (full off, sim sim), refused on profiles with no drivetrain, and a
     sim run with the LiDAR on exits cleanly.
Exit code 0 means every check passed. Not covered: the real sensor (bench/lidar_bench.py), its
mounting numbers (MEASURE in config/lidar.py), and the udev rule on the Pi.
"""

import asyncio
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from config import lidar as cfg  # noqa: E402
from Sensors import Hokuyo as H  # noqa: E402
from Sensors import LidarProcessing as lp  # noqa: E402
from Sensors.LidarPublisher import FakeLidar, LidarDriver  # noqa: E402
from DriveTrain.ProximityGuard import ProximityGuard  # noqa: E402
from DriveTrain.DriveTrainDriver import MotorDriver  # noqa: E402

FAILS = 0


def check(name, ok, detail=""):
    global FAILS
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    FAILS += 0 if ok else 1


# ── A fake UTM-30LX on a serial port ─────────────────────────────────────────

def enc3(v):
    return "".join(chr(((v >> s) & 0x3F) + 0x30) for s in (12, 6, 0))


def with_sum(body):
    return body + H.checksum(body)


def enc4(v):
    return "".join(chr(((v >> s) & 0x3F) + 0x30) for s in (18, 12, 6, 0))


class FakeUTM:
    def __init__(self, ranges, bm_status="00", corrupt=False, stamp=0):
        self.ranges = list(ranges)
        self.bm_status = bm_status
        self.corrupt = corrupt
        self.stamp = stamp            # the sensor's clock, ms since power-up
        self.dead = False             # True = it fell off USB: every read raises, like pyserial
        self.buf = b""

    def reset_input_buffer(self):
        self.buf = b""

    def close(self):
        pass

    def readline(self):
        if self.dead:
            raise OSError("device reports readiness to read but returned no data")
        i = self.buf.find(b"\n")
        if i < 0:
            out, self.buf = self.buf, b""
            return out
        out, self.buf = self.buf[:i + 1], self.buf[i + 1:]
        return out

    def _reply(self, lines):
        self.buf += ("\n".join(lines) + "\n\n").encode("ascii")

    def write(self, data):
        cmd = data.decode("ascii").strip()
        if cmd == "QT":
            self._reply(["QT", with_sum("00")])
        elif cmd == "VV":
            self._reply(["VV", with_sum("00"), with_sum("VEND:Hokuyo Automatic Co.,Ltd.;"),
                         with_sum("PROD:SOKUIKI Sensor TOP-URG UTM-30LX;"), with_sum("SERI:H0000000;")])
        elif cmd == "PP":
            self._reply(["PP", with_sum("00")] + [with_sum(f"{k}:{v};") for k, v in
                         (("MODL", "UTM-30LX"), ("DMIN", 23), ("DMAX", 60000), ("ARES", 1440),
                          ("AMIN", 0), ("AMAX", 1080), ("AFRT", 540), ("SCAN", 2400))])
        elif cmd == "BM":
            self._reply(["BM", with_sum(self.bm_status)])
        elif cmd.startswith("GD"):
            data = "".join(enc3(v) for v in self.ranges)
            lines = [cmd, with_sum("00"), with_sum(enc4(self.stamp))]
            lines += [with_sum(data[i:i + 64]) for i in range(0, len(data), 64)]
            if self.corrupt:
                bad = lines[5]
                lines[5] = bad[:3] + ("1" if bad[3] != "1" else "2") + bad[4:]
            self._reply(lines)
        return len(data)


def scan_with(points):
    """1081 zero ranges with {step: mm} filled in."""
    r = [0] * 1081
    for step, mm in points.items():
        r[step] = mm
    return r


def step_at(deg):
    return int(round(cfg.STEP_FRONT + deg * cfg.STEPS_PER_REV / 360.0))


# 1. SCIP 2.0 ─────────────────────────────────────────────────────────────────
check("checksum of '00' is 'P' (the manual's example)", H.checksum("00") == "P")
check("3-char decode round-trips", H.decode(enc3(12345) + enc3(7)) == [12345, 7])

truth = [int(1000 + 10 * i) for i in range(1081)]
hok = H.Hokuyo(port=FakeUTM(truth))
info = hok.start()
check("start reads PP: steps 0-1080, front 540, 1440/rev",
      (hok.step_min, hok.step_max, hok.step_front, hok.steps_per_rev) == (0, 1080, 540, 1440))
check("start reads the product name", "UTM-30LX" in info.get("PROD", ""), info.get("PROD"))
got = hok.read_scan()
check("GD scan: 1081 ranges, every step right", got == truth, f"{None if got is None else len(got)} ranges")
a = hok.angles(1081)
check("angles: step 540 = 0, step 0 = -135 deg, step 1080 = +135 deg",
      abs(a[540]) < 1e-12 and abs(math.degrees(a[0]) + 135) < 1e-9 and abs(math.degrees(a[1080]) - 135) < 1e-9)
check("a corrupted data line is rejected, not decoded",
      H.Hokuyo(port=FakeUTM(truth, corrupt=True)).read_scan() is None)
try:
    H.Hokuyo(port=FakeUTM(truth, bm_status="01")).start()
    check("a laser that won't turn on stops startup", False, "no exception")
except RuntimeError:
    check("a laser that won't turn on stops startup", True)

# 2. Geometry ─────────────────────────────────────────────────────────────────
ang = np.asarray(hok.angles(1081))
x, y = lp.to_points(scan_with({540: 1500}), ang)
s = lp.summarize(x, y)
want = cfg.MOUNT_X_M + 1.5 - cfg.ROBOT_FRONT_X_M
check("obstacle 1.5 m straight ahead: bearing 0, clearance = mount + 1.5 - front",
      abs(s["bearing_deg"]) < 1e-6 and abs(s["front_m"] - want) < 1e-6, f"{s['front_m']:.3f} m")
x, y = lp.to_points(scan_with({step_at(60): 2000}), ang)
s = lp.summarize(x, y)
check("obstacle to the left reads + bearing and stays out of the corridor",
      s["bearing_deg"] > 30 and math.isinf(s["front_m"]), f"{s['bearing_deg']:.1f} deg")
x, y = lp.to_points(scan_with({step_at(60): 2000}), ang, upside_down=True)
check("flipped mount mirrors it to the right", lp.summarize(x, y)["bearing_deg"] < -30)
x, y = lp.to_points(scan_with({540: 7, 541: 15, 542: 0}), ang)
check("Hokuyo error codes (< 20 mm) and no-returns are dropped", len(x) == 0)
x, y = lp.to_points(scan_with({step_at(90): 300}), ang)        # 0.30 m to the left of the sensor
check("a return from the robot's own body is dropped", len(x) == 0)
x, y = lp.to_points(scan_with({step_at(-20): 3000}), ang)
check("range_at_bearing finds it at -20 deg", abs(lp.range_at_bearing(x, y, -18.6, 2.0) - 3.33) < 0.05,
      f"{lp.range_at_bearing(x, y, -18.6, 2.0)}")

# 3. Guard ────────────────────────────────────────────────────────────────────
now = [100.0]
g = ProximityGuard(enabled=True, clock=lambda: now[0])
fwd, rev, spin = [2.0, 2.0], [-1.0, -1.0], [1.0, -1.0]
check("no scan yet: forward blocked", list(g.limit(fwd)) == [0.0, 0.0] and g.state == "stale")
g.update({"Front_m": None, "t": now[0]})
check("path clear: full speed", list(g.limit(fwd)) == fwd and g.state == "clear")
_half = (cfg.STOP_M + cfg.SLOW_M) / 2
g.update({"Front_m": _half, "t": now[0]})
check(f"{_half:.2f} m ahead: half speed (linear SLOW_M -> STOP_M)", np.allclose(g.limit(fwd), [1.0, 1.0]) and g.state == "slow")
_in = cfg.STOP_M * 0.8
g.update({"Front_m": _in, "t": now[0]})
check("inside STOP_M: no forward motion", list(g.limit(fwd)) == [0.0, 0.0] and g.state == "stop")
check("inside STOP_M: reverse still allowed", list(g.limit(rev)) == rev)
check("inside STOP_M: spin in place still allowed", list(g.limit(spin)) == spin)
g.update({"Front_m": None, "t": now[0]})
now[0] += cfg.STALE_S + 0.1
check("LiDAR quiet > 0.5 s: forward blocked", list(g.limit(fwd)) == [0.0, 0.0] and g.state == "stale")
check("disabled guard passes everything", list(ProximityGuard(enabled=False).limit(fwd)) == fwd)

# 4. Drivetrain applies it after the clamp ────────────────────────────────────
md = MotorDriver(None, None, Simulated=True)
md.Proximity.enabled = True
asyncio.run(md.LidarReceiver({"Front_m": 0.5, "t": time.monotonic()}))
md.MotorSpeeds = np.array([0.8, 0.8])
check("drivetrain: obstacle 0.5 m ahead -> forward command zeroed", list(md.command_tick(0.1)) == [0.0, 0.0])
asyncio.run(md.LidarReceiver({"Front_m": None, "t": time.monotonic()}))
md.MotorSpeeds = np.array([5.0, 5.0])
for _ in range(20):
    out = md.command_tick(0.1)
check("drivetrain: clear path, 5 m/s asked -> 2.5 m/s (clamp, then guard)", np.allclose(out, [2.5, 2.5]), str(out))

# 5. Simulation ───────────────────────────────────────────────────────────────
fl = FakeLidar([(14.0, 10.0, 0.3)])
xs, ys = lp.to_points(fl.scan([10.0, 10.0, 0.0]), fl.angles)
s = lp.summarize(xs, ys)
want = 14.0 - 0.3 - 10.0 - cfg.ROBOT_FRONT_X_M
check("FakeLidar: post 4 m ahead (facing +x) seen at the right clearance",
      abs(s["front_m"] - want) < 0.02 and abs(s["bearing_deg"]) < 1, f"{s['front_m']:.3f} vs {want:.3f}")
fl = FakeLidar([(10.0, 6.0, 0.3)])
s = lp.summarize(*lp.to_points(fl.scan([10.0, 10.0, math.pi / 2]), fl.angles))
check("FakeLidar: facing 90 deg (map up, -y), post at -4 y is ahead", abs(s["bearing_deg"]) < 1, f"{s['bearing_deg']}")
fl = FakeLidar([(10.0, 6.0, 0.3)])
s = lp.summarize(*lp.to_points(fl.scan([10.0, 10.0, 0.0]), fl.angles))
check("FakeLidar: same post with the robot facing +x is on the left", 80 < s["bearing_deg"] < 100, f"{s['bearing_deg']}")

drv = LidarDriver(None, mode="sim", obstacles=[(12.0, 40.0, 0.3)])
md = MotorDriver(None, None, Simulated=True)
md.Proximity.enabled = True
md._dr_state[:] = [5.0, 40.0, 0.0]
md.MotorSpeeds = np.array([2.0, 2.0])
asyncio.run(drv.RobotPose_Receiver(md._dr_state.copy()))
front_min, stopped_at = math.inf, None
for k in range(150):                                   # 15 s at 10 Hz
    msg = asyncio.run(drv.read_once())
    asyncio.run(md.LidarReceiver(msg))
    v = md.command_tick(0.1)
    md._dr_predict(v[0], v[1], 0.1)
    asyncio.run(drv.RobotPose_Receiver(md._dr_state.copy()))
    if msg["Front_m"] is not None:
        front_min = min(front_min, msg["Front_m"])
    # The real driver sends duty 0 (no drive) once both sides are under 0.5 m/s, so that's "stopped".
    if stopped_at is None and np.all(np.abs(v) < 0.5):
        stopped_at = k
check("sim: driving at a post at 2 m/s, the command drops under the 0.5 m/s duty-0 line",
      stopped_at is not None, f"tick {stopped_at}, robot at x={md._dr_state[0]:.2f}")
check("sim: and keeps >= 0.9 x STOP_M between its front and the post", front_min >= 0.9 * cfg.STOP_M, f"closest {front_min:.2f} m")
check("summary is JSON-safe for the UI", json.dumps(msg) is not None)

# 6. Main.py ──────────────────────────────────────────────────────────────────
import Main  # noqa: E402
check("full defaults to --lidar off (until it's wired)", Main.parse_args(["--profile", "full"]).lidar == "off")
check("sim defaults to --lidar sim", Main.parse_args(["--profile", "sim"]).lidar == "sim")
for argv in (["--profile", "vision", "--lidar", "sim"], ["--profile", "sim", "--lidar", "real"]):
    try:
        Main.parse_args(argv)
        ok = False
    except SystemExit:
        ok = True
    check(f"refused: {' '.join(argv)}", ok)
run = subprocess.run([sys.executable, "Main.py", "--profile", "sim", "--run-for", "8"], cwd=REPO,
                     capture_output=True, text=True, timeout=180)
out = run.stdout + run.stderr
check("Main.py --profile sim with the LiDAR runs 8 s and exits 0",
      run.returncode == 0 and "[LIDAR] Simulated" in out and "Traceback" not in out,
      f"exit {run.returncode}" + ("" if run.returncode == 0 else " · " + out[-300:]))

# 7. Live LiDAR view (12-05): binned scan for the UI, view-only LiDAR in deter
from Sensors import LidarPublisher as LPUB  # noqa: E402
ang = np.radians(np.arange(-135.0, 135.01, 0.25))
rng = np.full(len(ang), 5000.0)                          # 5 m everywhere
rng[np.abs(np.degrees(ang) - 30.0) < 0.6] = 1200.0         # an object at +30 deg (left), 1.2 m
rng[np.abs(np.degrees(ang) + 90.0) < 0.6] = 10.0           # an error code (< 20 mm) at -90 deg
b = LPUB.scan_bins(rng, ang)
r = b["r_cm"]
check("scan bins: 271 one-degree bins from -135, nearest return per bin in cm",
      len(r) == 271 and b["start_deg"] == -135 and r[0] == 500 and r[135 + 30] == 120 and r[135] == 500, f"{r[165]} {r[135]}")
check("scan bins: a reading under the minimum range is dropped (0 = no return)", r[135 - 90] == 0, str(r[45]))
check("scan bins are JSON-safe ints", json.dumps(b) is not None and all(isinstance(v, int) for v in r))
check("deter may run the real LiDAR (view only)", Main.parse_args(["--profile", "deter", "--lidar", "real"]).lidar == "real")
try:
    Main.parse_args(["--profile", "deter", "--lidar", "sim"]); ok = False
except SystemExit:
    ok = True
check("deter refuses --lidar sim (no drivetrain pose to simulate from)", ok)

# 7b. The UI's "nearest" is straight from the sensor (12-07): a hand 0.12 m in front reads 0.12
hand = np.full(len(ang), 5000.0)
hand[np.abs(np.degrees(ang)) < 0.3] = 120.0                 # 0.12 m straight ahead of the sensor
hand[np.abs(np.degrees(ang) - 60.0) < 0.3] = 50.0          # under the 0.10 m minimum: dropped
rm, rdeg = LPUB.raw_nearest(hand, ang)
s_hand = lp.summarize(*lp.to_points(hand, ang))
check("raw nearest: 0.12 m from the LiDAR at 0 deg, no mount offset or body box",
      rm == 0.12 and abs(rdeg) < 0.5, f"{rm} m at {rdeg} deg")
check("raw nearest: the robot-frame value still drops the hand (body box) for the guard",
      s_hand["nearest_m"] > 0.4, f"{s_hand['nearest_m']:.2f}")
check("raw nearest: nothing valid = (None, None)", LPUB.raw_nearest([0] * 10, ang[:10]) == (None, None))

# 8. Dropouts (12-07): the Hokuyo fell off USB 6 times in 4 min and its error killed Main.py.
import tempfile  # noqa: E402
check("sensor clock: GD timestamp line decodes (24-bit ms)",
      H.parse_stamp(["GD", with_sum("00"), with_sum(enc4(123456))]) == 123456)
v_usb, _ = LPUB.dropout_verdict(100_000, 10.0, 102_100, 12.0)
v_pwr, _ = LPUB.dropout_verdict(100_000, 10.0, 1_500, 12.0)
v_wrap, _ = LPUB.dropout_verdict((1 << 24) - 500, 10.0, 1_500, 12.0)
check("verdict: clock kept counting = USB; clock started over = power; wrap-safe",
      (v_usb, v_pwr, v_wrap) == ("usb", "power", "usb"), f"{v_usb} {v_pwr} {v_wrap}")
check("verdict: no clock reading = unknown, not a guess",
      LPUB.dropout_verdict(None, 0, 5, 1)[0] == "unknown")


class _Pub:
    def __init__(self):
        self.msgs = []

    async def publish(self, m):
        self.msgs.append(m)


for case, new_stamp, want in (("usb", 200_000, "USB"), ("power", 800, "POWER")):
    events = Path(tempfile.mkdtemp()) / "lidar-events.log"
    port = FakeUTM(truth, stamp=200_000)
    opens = []

    def opener(case=case, new_stamp=new_stamp):
        opens.append(1)
        if len(opens) == 1:
            raise FileNotFoundError("/dev/ttyLidar")       # still re-enumerating
        return H.Hokuyo(port=FakeUTM(truth, stamp=new_stamp))
    drv = LidarDriver(_Pub(), mode="real", hokuyo=H.Hokuyo(port=port), opener=opener,
                      events_path=str(events))
    first = asyncio.run(drv.read_once())
    port.dead = True
    try:
        lost = asyncio.run(drv.read_once())
        raised = False
    except Exception:      # noqa: BLE001
        raised = True
    check(f"dropout ({case}): a dead port returns no scan instead of raising (Main.py lives)",
          first is not None and not raised and lost is None and drv.hok is None)
    drv._last_try = 0.0
    still = asyncio.run(drv.read_once())                  # opener fails: still down, no raise
    drv._last_try = 0.0
    back = asyncio.run(drv.read_once())                   # opener works: scanning again
    log = events.read_text()
    check(f"dropout ({case}): reopens and scans again, LOST + BACK logged with the {want} verdict",
          still is None and back is not None and drv.hok is not None and "LOST  #1" in log
          and f"[{want}]" in log and "2 tries" in log, log.strip().replace("\n", " | "))

print("\nALL PASS" if FAILS == 0 else f"\n{FAILS} check(s) FAILED")
sys.exit(1 if FAILS else 0)
