"""
check_drive_safety.py: laptop checks for the drive safety gate (F26 plan task S2).
No robot needed: each RoboClaw is a fake serial port that speaks packet serial (CRC-checked).
Run from the repo root with the laptop venv:

    python tests/check_drive_safety.py

  1. Startup writes a 0.5 s serial timeout to all four units (cmd 14) and reads it back (cmd 15).
  2. Startup refuses to run (and stops every unit) if any unit doesn't confirm a timeout in (0, 1] s.
  3. No wheel is ever commanded faster than 2.5 m/s, at the RoboClaw packet or the ramp.
  4. Motor currents are read signed (a regenerating motor reads negative, not ~655 A).
  5. Over-current: one spike doesn't trip; 3 reads in a row over 40 A latch a fault, every unit gets
     duty 0, and later drive commands are ignored.
  6. A unit that stops answering current reads for 5 ticks latches a fault.
  7. close() sends duty 0 to every unit, and still stops the others if one port raises.
  8. The monitor runs inside DriveTrainDriver_Runner (so it's on whenever the drivetrain is).
Exit code 0 means every check passed. What this can't check: that the real RoboClaw Solo honors
cmd 14, and that the wheels stop within 1 s. That's the wheels-up test in tests/drive_safety_test.md.
"""

import asyncio
import inspect
import math
import sys
import numpy as np
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "DriveTrain"))

import DCMotorDriver  # noqa: E402
from DriveTrain import DriveTrainDriver as DTD  # noqa: E402

FAILS = 0


def check(name, ok, detail=""):
    global FAILS
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    FAILS += 0 if ok else 1


crc16 = DCMotorDriver.DC_Driver._crc16


class FakeRoboClaw:
    """One RoboClaw Solo on its own port: parses packets, checks CRC, answers like the firmware."""

    def __init__(self, port, baudrate=None, timeout=None, honors_timeout=True):
        self.port = port
        self.honors_timeout = honors_timeout
        self.timeout_value = 0          # cmd 14 value, 100 ms units
        self.current_counts = 120       # 1.20 A
        self.out = b""
        self.log = []                   # (cmd, payload bytes)
        self.raise_on_write = False

    def reset_input_buffer(self):
        self.out = b""

    def read(self, n):
        data, self.out = self.out[:n], self.out[n:]
        return data

    def write(self, pkt):
        if self.raise_on_write:
            raise OSError("device disconnected")
        assert pkt[0] == 0x80, "address"
        cmd = pkt[1]
        if cmd in (14, 32, 35):                       # writes: CRC over everything before it
            body, crc = pkt[:-2], int.from_bytes(pkt[-2:], "big")
            assert crc == crc16(body), f"bad CRC on cmd {cmd}"
            self.log.append((cmd, body[2:]))
            if cmd == 14 and self.honors_timeout:
                self.timeout_value = body[2]
            self.out += b"\xFF"
        elif cmd == 15:
            resp = bytes([self.timeout_value])
            c = crc16(pkt[:2] + resp)
            self.out += resp + bytes([c >> 8, c & 0xFF])
        elif cmd == 49:
            resp = self.current_counts.to_bytes(2, "big", signed=True) + b"\x00\x00"
            c = crc16(pkt[:2] + resp)
            self.out += resp + bytes([c >> 8, c & 0xFF])
        elif cmd == 18:
            resp = (0).to_bytes(4, "big", signed=True) + b"\x00"
            c = crc16(pkt[:2] + resp)
            self.out += resp + bytes([c >> 8, c & 0xFF])
        return len(pkt)


def make_driver(honors=(True, True, True, True)):
    """A real MotorDriver on four fake RoboClaws."""
    ports = {}
    flags = iter(honors)

    def factory(port, baudrate=None, timeout=None):
        ports[port] = FakeRoboClaw(port, honors_timeout=next(flags))
        return ports[port]

    with mock.patch.object(DCMotorDriver.serial, "Serial", side_effect=factory):
        md = DTD.MotorDriver(None, None, Simulated=False, EncoderLogging=False)
    return md, [ports[f"/dev/ttyMotor{i}"] for i in range(4)]


def last(fake, cmd):
    hits = [p for c, p in fake.log if c == cmd]
    return hits[-1] if hits else None


# 1. Startup timeout write + readback
md, fakes = make_driver()
sent = [last(f, 14) for f in fakes]
check("cmd 14 sent to all four units with value 5 (0.5 s)", all(s == bytes([5]) for s in sent), str(sent))
check("all four read back 0.5 s", all(f.timeout_value == 5 for f in fakes))
check("no fault at startup", md.fault is None)

# 2. Fail closed
try:
    make_driver(honors=(True, True, False, True))
    check("refuses to start when one unit doesn't take the timeout", False, "no exception")
except RuntimeError as e:
    check("refuses to start when one unit doesn't take the timeout", "rl" in str(e), str(e)[:80])

# 3. Clamp
md, fakes = make_driver()
md.DCDriver.UpdateMotorSpeeds([5.0, 5.0])
counts = int.from_bytes(last(fakes[1], 35), "big", signed=True)      # front-right, direction +1
want = int(2.5 / (2 * math.pi * 0.08) * 4096)
check("DC_Driver clamps a 5 m/s command to 2.5 m/s", counts == want, f"{counts} vs {want}")
counts_fl = int.from_bytes(last(fakes[0], 35), "big", signed=True)   # front-left, mirrored (-1)
check("mirrored side clamped too (sign flipped)", counts_fl == -want, f"{counts_fl}")
check("ramp clamp is 2.5 m/s", DTD.MotorDriver._MaxSpeedAllowed == 2.5)

# 4. Signed current
fakes[0].current_counts = -350
amps = md.DCDriver.ReadMotorCurrent()
check("negative current reads -3.5 A, not 651 A", amps[0] == -3.5, str(amps))

# 5. Over-current
md, fakes = make_driver()
md.MotorSpeeds[:] = [1.5, 1.5]
md.check_currents([45.0, 2.0, 2.0, 2.0])
md.check_currents([3.0, 2.0, 2.0, 2.0])
md.check_currents([45.0, 2.0, 2.0, 2.0])
check("short spikes don't trip", md.fault is None)
for _ in range(5):
    md.check_currents([2.0, 2.0, 2.0, 35.0])
check("35 A on a skid-steer turn doesn't trip (limit 40 A since 12-08)", md.fault is None and DTD.MotorDriver.OverCurrentLimitA == 40.0, str(md.fault))
for _ in range(3):
    md.check_currents([2.0, 2.0, 2.0, -41.0])
check("3 reads over 40 A latch a fault", md.fault is not None and "rear-right" in md.fault, str(md.fault))
check("fault zeroes the target", list(md.MotorSpeeds) == [0.0, 0.0])
check("fault sends duty 0 to every unit", all(last(f, 32) == (0).to_bytes(2, "big") for f in fakes))
asyncio.run(md.MotorCommandReceiver({"Id": "UI", "Cmd": [1.0, 1.0]}))
asyncio.run(md.MotorCommandReceiver({"Id": "System", "Cmd": [1.0, 1.0]}))
check("commands ignored after a fault", list(md.MotorSpeeds) == [0.0, 0.0])
# RESET DRIVE FAULT (12-09): the UI's button sends Id ResetFault; driving resumes, no restart
md._over_count = [0, 0, 0, 2]
asyncio.run(md.MotorCommandReceiver({"Id": "ResetFault"}))
check("ResetFault clears the latch and the over-current counters",
      md.fault is None and md._over_count == [0, 0, 0, 0] and list(md.MotorSpeeds) == [0.0, 0.0])
asyncio.run(md.MotorCommandReceiver({"Id": "System", "Cmd": [1.0, 1.0]}))
check("after the reset, the planner's next drive command is accepted", list(md.MotorSpeeds) == [1.0, 1.0],
      str(list(md.MotorSpeeds)))
for _ in range(3):
    md.check_currents([2.0, 2.0, 2.0, 41.0])
check("a fault that's still there trips again after 3 reads", md.fault is not None and list(md.MotorSpeeds) == [0.0, 0.0])
asyncio.run(md.MotorCommandReceiver({"Id": "ResetFault"}))
asyncio.run(md.MotorCommandReceiver({"Id": "ResetFault"}))
check("ResetFault with no fault latched does nothing", md.fault is None)

# 6. Comms loss
md, fakes = make_driver()
for _ in range(4):
    md.check_currents([2.0, None, 2.0, 2.0])
check("4 failed reads don't trip", md.fault is None)
md.check_currents([2.0, None, 2.0, 2.0])
check("5 failed reads in a row latch a fault", md.fault is not None and "front-right" in md.fault, str(md.fault))

# 7. close()
md, fakes = make_driver()
for f in fakes:
    f.log.clear()
fakes[2].raise_on_write = True
md.close()
stopped = [last(f, 32) == (0).to_bytes(2, "big") for f in fakes]
check("close() stops the units still connected when one raises", stopped == [True, True, False, True], str(stopped))

# 8. Monitor is part of the runner
src = inspect.getsource(DTD.MotorDriver.DriveTrainDriver_Runner)
check("CurrentMonitor runs inside DriveTrainDriver_Runner", "self.CurrentMonitor()" in src)

# Sim profile unaffected
sim = DTD.MotorDriver(None, None, Simulated=True)
sim.check_currents([50.0] * 4)
sim.close()
check("sim drivetrain builds and closes with no hardware", True)

# 9. Per-wheel test path (UI wheel sliders, 12-03): same ramp, clamp, guard, fault
def run_ticks(d, n, dt=0.05):
    out = None
    for _ in range(n):
        out = d.command_tick(dt)
    return out

w = DTD.MotorDriver(None, None, Simulated=True)
asyncio.run(w.MotorCommandReceiver({"Id": "UI", "Wheels": [0.5, 0.0, 0.0, -0.3]}))
first = w.command_tick(0.05)
check("wheel test: ramps (accel 5 m/s^2 -> 0.25 m/s after one 50 ms tick), one wheel at a time",
      len(first) == 4 and abs(first[0] - 0.25) < 1e-9 and first[1] == 0.0 and abs(first[3] + 0.25) < 1e-9,
      str(np.round(first, 3)))
out = run_ticks(w, 10)
check("wheel test: reaches [0.5, 0, 0, -0.3]", np.allclose(out, [0.5, 0.0, 0.0, -0.3]), str(out))
asyncio.run(w.MotorCommandReceiver({"Id": "UI", "Wheels": [9.0, -9.0, 0.0, 0.0]}))
out = run_ticks(w, 40)
check("wheel test: clamped to the 2.5 m/s drive limit", np.allclose(out, [2.5, -2.5, 0, 0]), str(out))
asyncio.run(w.MotorCommandReceiver({"Id": "UI", "Cmd": [0.0, 0.0]}))     # the E-stop's zero
out = run_ticks(w, 20)
check("E-stop's left/right zero stops a wheel test and hands back to left/right (stopped)",
      w.WheelTargets is None and len(out) == 2 and np.allclose(out, 0) and np.allclose(w._wheel_current, 0),
      f"{out} {w.WheelTargets}")
asyncio.run(w.MotorCommandReceiver({"Id": "System", "Wheels": [1, 1, 1, 1]}))
check("per-wheel commands are UI-only (planner can't send them)", w.WheelTargets is None)
asyncio.run(w.MotorCommandReceiver({"Id": "UI", "Wheels": [float("nan"), 0, 0, 0]}))
check("non-finite wheel speeds ignored", w.WheelTargets is None)
asyncio.run(w.MotorCommandReceiver({"Id": "UI", "Wheels": [0.8, 0.8, 0.8, 0.8]}))
run_ticks(w, 10)
w.trip("test fault")
out = w.command_tick(0.05)
check("a latched fault zeros a running wheel test at once",
      np.allclose(out, 0) and w.WheelTargets is None, f"{out}")
asyncio.run(w.MotorCommandReceiver({"Id": "UI", "Wheels": [0.5, 0, 0, 0]}))
check("wheel commands ignored while a fault is latched", w.WheelTargets is None)
w.close()

g = DTD.MotorDriver(None, None, Simulated=True)
g.Proximity = DTD.ProximityGuard(enabled=True)            # LiDAR on but no scan yet = stale = stop
asyncio.run(g.MotorCommandReceiver({"Id": "UI", "Wheels": [1.0, 1.0, -0.5, -0.5]}))
out = run_ticks(g, 20)
check("MANUAL (12-07): the LiDAR guard (stale scan) does NOT hold the operator's wheels",
      np.allclose(out, [1.0, 1.0, -0.5, -0.5]), str(out))
g.close()

g = DTD.MotorDriver(None, None, Simulated=True)
g.Proximity = DTD.ProximityGuard(enabled=True)            # stale = stop forward
asyncio.run(g.MotorCommandReceiver({"Id": "UnlockUI"}))
asyncio.run(g.MotorCommandReceiver({"Id": "System", "Cmd": [1.0, 1.0]}))
out = run_ticks(g, 20)
check("AUTO: the LiDAR guard (stale scan) still stops forward motion", np.allclose(out, 0), str(out))
g.close()

md, fakes = make_driver()
md.DCDriver.UpdateWheelSpeeds([0.6, 0.0, 0.0, 0.0])
check("hardware: only front-left gets a velocity command (35); the rest get duty 0 (32)",
      [f.log[-1][0] for f in fakes] == [35, 32, 32, 32], str([f.log[-1][0] for f in fakes]))
md.close()

# Turning in place (12-07): a 1.0 m/s pivot tripped the 30 A latch on the floor; pivots cap at 0.5 m/s.
from Navigation import MovementExecutor as ME  # noqa: E402
_src = inspect.getsource(ME)
check("pivot (turn in place) top speed is 0.5 m/s and the P output is capped by it",
      ME.PIVOT_MAX_SPEED == 0.5 and ME.PIVOT_MIN_SPEED < ME.PIVOT_MAX_SPEED
      and "spd      = min(max(raw_spd, PIVOT_MIN_SPEED), PIVOT_MAX_SPEED)" in _src)

print("\nALL PASS" if FAILS == 0 else f"\n{FAILS} check(s) FAILED")
sys.exit(1 if FAILS else 0)
