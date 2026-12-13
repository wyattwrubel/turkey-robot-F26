"""
check_ui.py: checks for the operator and presentation UIs and the heartbeat watchdog.
No robot needed. Run from the repo root with the laptop venv:

    python tests/check_ui.py            # all checks (starts --profile sim on port 8000, ~25 s)
    python tests/check_ui.py --no-sim   # static checks only

  1. Every MacroState Id the planner publishes is one the UI accepts (no "Invalid Data"),
     found by scanning StatePlanner/*.py, so a new planner state without a UI entry fails here.
  2. Deter and DeterIdle reach the page's state message as macrostate.
  4. Servo limits: the UI sliders' ranges equal the servo driver's command limits, the driver
     clamps an out-of-range leg command (Rear Right at -135 stalled the rail on 11-17), and every
     W26 pose stays inside the limits.
  3. The watchdog with a real server (--profile sim):
     a. heartbeats sent only in reply to the 10 Hz 'state' messages (what a hidden browser tab
        still does) keep AUTO alive for 8 s: no E-stop;
     b. a timer slowed to one beat per 1.2 s (what a hidden tab did before) trips the E-stop,
        so the watchdog still catches a page that stops answering.
     c. --ui ops serves the operator UI and --ui present the presentation copy, on port 8000.
  5. Both page copies (UserInterface/Website, WebsitePresent) exist; only the presentation copy
     drops the zone map; both keep the servo limits (check 4).
  6. The GPS / IMU / drivetrain dots come from the run profile and data arrival, not hard-coded
     green (the drivetrain dot said 'on' with the drivetrain powered off, 11-17).
  7. --ui present hides the grey candidate boxes and serves the stripped page; both pages treat
     the detector's updates as proof the camera is live.
Exit code 0 means every check passed.
"""

import argparse
import asyncio
import contextlib
import io
import json
import re
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "UserInterface"))   # Diagnostics.py imports "from Robot import Robot"

FAILS = 0


def check(name, ok, detail=""):
    global FAILS
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    FAILS += 0 if ok else 1


# ── 1 + 2. Planner states the UI accepts ─────────────────────────────────────
PUBLISH = re.compile(r'MacroState_Publisher\.publish\(\{\s*"Id"\s*:\s*"([A-Za-z]+)"')


def planner_state_ids():
    ids = set()
    for p in (REPO / "StatePlanner").glob("*.py"):
        if p.name.startswith("sim_"):
            continue
        ids |= set(PUBLISH.findall(p.read_text()))
    return ids


def check_states():
    from Diagnostics import PanelDiagnostics
    from Robot import Robot

    ids = planner_state_ids()
    check("planner publishes Deter and DeterIdle (scan found them)", {"Deter", "DeterIdle"} <= ids,
          f"{len(ids)} ids")

    rejected = []
    for sid in sorted(ids):
        robot = Robot()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            asyncio.run(PanelDiagnostics(robot).MacroState_Receiver({"Id": sid}))
        if "Invalid Data" in out.getvalue():
            rejected.append(sid)
    check("UI accepts every planner MacroState", not rejected, f"rejected: {rejected}" if rejected else "")

    for sid in ("Deter", "DeterIdle"):
        robot = Robot()
        asyncio.run(PanelDiagnostics(robot).MacroState_Receiver({"Id": sid}))
        got = robot.to_state_msg()["macrostate"]
        check(f"{sid} reaches the page as macrostate", got == sid, f"got {got!r}")


# ── 5. The two page copies: operator UI and presentation UI ──────────────────
SITES = ("Website", "WebsitePresent")     # Main.py --ui ops / --ui present


def check_sites():
    for site in SITES:
        missing = [f for f in ("index.html", "script.js", "styles.css")
                   if not (REPO / "UserInterface" / site / f).exists()]
        check(f"{site} has index.html, script.js, styles.css", not missing, f"missing {missing}")
    ops = (REPO / "UserInterface" / "Website" / "index.html").read_text()
    pres = (REPO / "UserInterface" / "WebsitePresent" / "index.html").read_text()
    check("operator UI keeps the zone map", 'id="map-canvas"' in ops)
    check("presentation UI has no zone map", 'id="map-canvas"' not in pres and "Zone Map" not in pres)
    check("presentation UI keeps camera, Planner State and E-stop",
          all(k in pres for k in ('id="cam-ph"', 'id="planner-state"', 'id="estop-btn"')))


# ── 6. Header status dots reflect real sources ───────────────────────────────
def check_sources():
    from Robot import Robot
    r = Robot()
    msg = r.to_state_msg()["sources"]
    check("dots default to 'off' (nothing assumed running)",
          all(v["mode"] == "off" and v["age"] is None and v["present"] is None for v in msg.values()), str(msg))
    r.set_sources({"gps": "off", "imu": "off", "drivetrain": "off"})      # what --profile deter passes
    check("deter profile: drivetrain reported off, not 'nominal'",
          r.to_state_msg()["sources"]["drivetrain"]["mode"] == "off" and r.drivetrain_status == 0)
    r.set_sources({"drivetrain": "real"})
    r.mark_seen("drivetrain")
    d = r.to_state_msg()["sources"]["drivetrain"]
    check("a source's age resets when its data arrives", d["mode"] == "real" and d["age"] is not None
          and d["age"] < 0.5, str(d))
    # Hardware probe (12-03): sources the profile doesn't run still show if they're connected
    import HardwareProbe as HP

    class FakeBus:
        chips = {(3, 0x28, 0x00): 0xA0, (1, 0x40, 0x00): 0x11}
        def __init__(self, n): self.n = n
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read_byte_data(self, addr, reg):
            if (self.n, addr, reg) not in self.chips:
                raise OSError(121, "Remote I/O error")
            return self.chips[(self.n, addr, reg)]
    fake_smbus = type("M", (), {"SMBus": FakeBus})
    devs = {"/dev/ttyLidar", "/dev/ttyMotor0", "/dev/ttyMotor1"}
    got = HP.probe_all(["gps", "imu", "lidar", "drivetrain", "servos"], exists=devs.__contains__, smbus=fake_smbus)
    check("probe: IMU (chip ID 0xa0) and servo board found, LiDAR found by its udev name",
          got["imu"][0] is True and got["servos"][0] is True and got["lidar"][0] is True, str(got))
    check("probe: no GPS device = not connected; 2 of 4 RoboClaws = not connected, says how many",
          got["gps"][0] is False and got["drivetrain"] == (False, "2 of 4 RoboClaws on USB"), str(got))
    FakeBus.chips = {(3, 0x28, 0x00): 0x00}
    got = HP.probe_all(["imu", "servos"], exists=lambda d: False, smbus=fake_smbus)
    check("probe: wrong chip ID or no answer = not connected", got["imu"][0] is False and got["servos"][0] is False, str(got))
    r2 = Robot()
    r2.set_sources({"gps": "off", "imu": "off", "drivetrain": "off", "lidar": "off", "servos": "real"})
    check("probe only checks sources the profile doesn't run",
          set(r2.unused_sources()) == {"gps", "imu", "drivetrain", "lidar"})
    r2.set_present({"imu": (True, "BNO055 answering on bus 3"), "servos": (True, "x")})
    m = r2.to_state_msg()["sources"]
    check("state message: unused IMU reports present + detail; an in-use source doesn't",
          m["imu"]["present"] is True and "BNO055" in m["imu"]["detail"] and m["servos"]["present"] is None, str(m["imu"]))
    # 12-07: the GPS runs simulated in full mode, but the puck's light shows it plugged in + talking
    class FakePuck:
        def __init__(self, lines): self.lines = list(lines); self.written = False
        def readline(self): return (self.lines.pop(0) if self.lines else "").encode()
        def write(self, b): self.written = True
        def close(self): pass
    t = [0.0]

    def tick():
        t[0] += 0.1
        return t[0]
    puck = FakePuck(["$GPRMC,,V,,,,,,,,,,N*53\r\n", "$GPGGA,,,,,,0,00,,,M,,M,,*66\r\n"])
    talk = HP.nmea_status(opener=lambda: puck, clock=tick)
    silent = HP.nmea_status(opener=lambda: FakePuck([]), clock=tick)
    fixed = HP.nmea_status(opener=lambda: FakePuck(["$GPGGA,1,4217.6,N,08342.7,W,1,08,1.0,250,M,,M,,*00"]),
                           clock=tick)
    check("GPS probe: puck sending NMEA = talking (no fix indoors), never written to",
          talk == (True, "puck sending NMEA, no fix yet (indoors?)") and not puck.written, str(talk))
    check("GPS probe: silent puck = not talking; a fix reports its satellites",
          silent[0] is False and fixed == (True, "puck sending NMEA, fix, 8 satellites"), f"{silent} {fixed}")
    r3 = Robot()
    r3.set_sources({"gps": "sim", "imu": "real", "drivetrain": "real", "lidar": "real", "servos": "real"})
    check("probe: a simulated GPS with no data of its own gets probed (full mode on the robot)",
          r3.unused_sources() == ["gps"])
    r3.set_present({"gps": (True, "puck sending NMEA")})
    gm = r3.to_state_msg()["sources"]["gps"]
    js_p = (REPO / "UserInterface" / "WebsitePresent" / "script.js").read_text()
    check("GPS light: sim mode + puck talking reaches the page as present, which draws it green",
          gm["mode"] == "sim" and gm["present"] is True and gm["detail"] == "puck sending NMEA"
          and "s.mode === 'sim' && !fresh && s.present === true" in js_p, str(gm))
    for site in SITES:
        js = (REPO / "UserInterface" / site / "script.js").read_text()
        css = (REPO / "UserInterface" / site / "styles.css").read_text()
        check(f"{site}: page shows 'connected, not used' (hollow green) and 'not connected'",
              "s.present === true" in js and "'dot idle'" in js and "not connected" in js and ".dot.idle" in css)
    r.set_sources({"servos": "missing"})
    check("servo board fallback is reported as 'missing' (shown red), not 'sim'",
          r.to_state_msg()["sources"]["servos"]["mode"] == "missing")
    # 12-08: the SERVOS light follows the board link live (ServoDriver reconnects mid-run)
    from Diagnostics import PanelDiagnostics
    rl = Robot()
    rl.set_sources({"servos": "real"})
    dg = PanelDiagnostics(rl)
    modes = []
    for link in (False, True, None):
        asyncio.run(dg.CanineAngle_Receiver({"Name": "Head", "Angle": 0.0, "Link": link}))
        modes.append(rl.sources["servos"])
    check("SERVOS light follows the board link: lost -> red ('missing'), back -> green ('real')",
          modes == ["missing", "real", "real"], str(modes))
    for site in SITES:
        page = (REPO / "UserInterface" / site / "index.html").read_text()
        js = (REPO / "UserInterface" / site / "script.js").read_text()
        check(f"{site}: GPS / IMU / drivetrain / LiDAR / servo dots have ids the page updates",
              all(f'id="{i}"' in page for i in ("gps-dot", "imu-dot", "dt-dot", "lidar-dot", "servo-dot"))
              and "servos: ['servo-dot'" in js and "s.mode === 'missing'" in js
              and "applySources(m.sources)" in js and ">UWB<" not in page)


# ── 8. E-stop: silences the dog, stops the planner, RESET resumes only when nothing drives ──
class _Rec:
    def __init__(self):
        self.msgs = []

    async def publish(self, data):
        self.msgs.append(data)


def check_estop_resume():
    from Robot import Robot
    from Controls import PanelControls

    async def scenario(resume_allowed, start_auto):
        r = Robot()
        drive, canine, macro, nav = _Rec(), _Rec(), _Rec(), _Rec()
        c = PanelControls(r, drive, canine, macro, nav, resume_auto_after_estop=resume_allowed)
        if start_auto:
            await c.handle_ui_message({"type": "toggle_mode"})
        macro.msgs.clear(); canine.msgs.clear()
        await c.handle_ui_message({"type": "estop"})
        after_estop = (r.to_state_msg()["is_estopped"], list(macro.msgs), list(canine.msgs))
        macro.msgs.clear()
        await c.handle_ui_message({"type": "estop_reset"})
        return after_estop, r.to_state_msg()["is_manual"], list(macro.msgs)

    (est, mac, can), manual, mac2 = asyncio.run(scenario(True, True))
    check("E-stop: planner told Stop and the dog's audio stopped directly",
          est and {"Id": "Stop"} in mac and {"Id": "UI", "Type": "Audio", "Data": "Stop"} in can, f"{mac} {can}")
    check("RESET after E-stop in AUTO, no-drivetrain profile: back to AUTO (planner re-armed)",
          not manual and {"Id": "UnlockUI"} in mac2, f"manual={manual} {mac2}")
    _, manual, mac2 = asyncio.run(scenario(False, True))
    check("RESET in a driving profile: stays MANUAL, nothing re-armed",
          manual and {"Id": "UnlockUI"} not in mac2, f"manual={manual} {mac2}")
    _, manual, mac2 = asyncio.run(scenario(True, False))
    check("RESET after E-stop in MANUAL: stays MANUAL", manual and not mac2, f"manual={manual} {mac2}")
    main_py = (REPO / "Main.py").read_text()
    check("Main.py allows RESET-to-AUTO only without a drivetrain",
          'resume_auto_after_estop=(p["drivetrain"] is None)' in main_py)
    pjs = (REPO / "UserInterface" / "WebsitePresent" / ("script" + ".js")).read_text()
    check("presentation page: Planner State reads ESTOP while E-stopped",
          "if      (m.is_estopped)       { text = 'ESTOP'" in pjs)
    for site in SITES:
        js = (REPO / "UserInterface" / site / ("script" + ".js")).read_text()
        check(f"{site}: E-stop fires on press, and its button is only rewritten when the state changes",
              "b.onpointerdown    = emergencyStop" in js and "estopped === _estopShown" in js)
        check(f"{site}: RESET ignores the release of the press that stopped it",
              "if (Date.now() - _estopPressedAt < 800) return" in js)
        check(f"{site}: mode button only rewritten when MANUAL/AUTO changes",
              "m.is_manual !== undefined && m.is_manual !== isManual" in js)


# ── 7. Presentation extras: no candidate boxes, stripped page, CAM light ─────
def check_presentation_extras():
    import Vision.config as vcfg
    check("candidate boxes on by default (operator UI)", vcfg.SHOW_CANDIDATES is True)
    vis = (REPO / "Vision" / "Vision.py").read_text()
    main_py = (REPO / "Main.py").read_text()
    check("Vision draws candidates only when config.SHOW_CANDIDATES",
          "if vcfg.SHOW_CANDIDATES:" in vis)
    check("--ui present turns candidate boxes off",
          'if args.ui == "present":' in main_py and "vcfg.SHOW_CANDIDATES = False" in main_py)
    pres = (REPO / "UserInterface" / "WebsitePresent" / "index.html").read_text()
    check("presentation page: big planner state and head angle, fluff hidden",
          'id="head-angle"' in pres and pres.count("present-hide") >= 7
          and 'id="servo-list"' in pres and 'id="audio-grid"' in pres and 'id="estop-btn"' in pres)
    pjs = (REPO / "UserInterface" / "WebsitePresent" / ("script" + ".js")).read_text()
    check("presentation page: Turkey Angle (detected) sits between Planner State and Head Angle",
          0 < pres.find('id="planner-state"') < pres.find('id="turkey-angle"') < pres.find('id="head-angle"'))
    check("presentation page: turkey angle follows the vision feed (most confident turkey, degrees)",
          "applyTurkeyAngle(m.turkeys, m.meta)" in pjs and "turkeys[i][2] * 180 / Math.PI" in pjs)
    for site in SITES:
        js = (REPO / "UserInterface" / site / ("script" + ".js")).read_text()
        check(f"{site}: CAM light counts detector updates as live (Chrome loads MJPEG once)",
              "_lastVisionMs = Date.now()" in js and "Math.max(lastLoad, _lastVisionMs)" in js)


def fetch(path):
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}{path}", timeout=5) as r:
        return r.status, r.read().decode()


# ── 4. Servo limits: UI sliders, driver clamp, poses ─────────────────────────
SLIDER = re.compile(r"\{\s*id:\s*'(\w+)'.*?min:\s*(-?\d+),\s*max:\s*(-?\d+)")
POSE_CMD = re.compile(r'self\.servos\["(\w+)"\]\.servo_control_receiver\(\s*"(\w+)"\s*,\s*'
                      r'(-?\d+(?:\.\d+)?)(?:\s*,\s*(-?\d+(?:\.\d+)?))?')


def check_servo_limits():
    from Canine.ServoDriver import Servo

    def limits(servo_id):
        if servo_id == "Head":
            return Servo.Min_Head_Command, Servo.Max_Head_Command
        return Servo.Leg_Command_Limits.get(servo_id, (Servo.Min_Leg_Command, Servo.Max_Leg_Command))

    for site in SITES:
        js = (REPO / "UserInterface" / site / "script.js").read_text()
        block = js[js.index("\nconst SERVO_DEFS"):]
        block = block[:block.index("]")]
        sliders = {sid: (int(lo), int(hi)) for sid, lo, hi in SLIDER.findall(block)}
        check(f"{site}: a slider for all five servos", set(sliders) ==
              {"FrontLeft", "FrontRight", "RearLeft", "RearRight", "Head"}, str(sorted(sliders)))
        wrong = {s: r for s, r in sliders.items() if r != limits(s)}
        check(f"{site}: slider ranges equal the driver's command limits", not wrong,
              f"mismatch: {wrong}" if wrong else str(sliders))

    leg = Servo("RearRight", "Leg", 0, -18, False, Simulated=True)
    leg.SetAngle(-135)
    head = Servo("Head", "Head", 1, -6, True, Simulated=True)
    head.SetAngle(90)
    check("driver clamps a -135 leg command to that leg's limit", leg.Current_Angle == limits("RearRight")[0],
          f"got {leg.Current_Angle}")
    check("driver clamps a 90 head command to the head limit", head.Current_Angle == Servo.Max_Head_Command,
          f"got {head.Current_Angle}")

    # 12-08: the per-leg limits are narrower than some W26 poses; SetAngle clamps those (the board
    # test below proves nothing past a limit is written). Poses still may not exceed the +-38 envelope.
    poses = (REPO / "Canine" / "PoseDriver.py").read_text()
    over = []
    n = 0
    for sid, _kind, a, b in POSE_CMD.findall(poses):
        lo, hi = ((Servo.Min_Head_Command, Servo.Max_Head_Command) if sid == "Head"
                  else (Servo.Min_Leg_Command, Servo.Max_Leg_Command))
        for v in (a, b):
            if v:
                n += 1
                if not lo <= float(v) <= hi:
                    over.append(f"{sid} {v}")
    check("every W26 pose angle is inside the +-38 leg / +-60 head envelope", n > 20 and not over,
          f"{n} angles checked" + (f"; over: {over}" if over else ""))


# ── 3. Watchdog against a real server ────────────────────────────────────────
PORT = 8000


# ── 4b. Servo limits on the real write path: every angle that reaches the board ─────────────
def check_servo_board_writes():
    """12-03, his ask: no command from anywhere may push a servo past its limit (a stalled leg
    killed the servo pack on 11-17). Drive the REAL (non-simulated) driver against a fake board
    and check every angle actually written, from UI messages (including junk), the planner's
    System messages and every W26 pose, oscillating ones included."""
    import math, types
    import Main  # noqa: F401  (puts Canine/ on the path, as on the robot)
    from Canine.CanineDriver import CanineDriver
    SD = sys.modules["ServoDriver"]
    PD = sys.modules["PoseDriver"].PoseDriver

    writes = {}
    class FakeServo:
        def __init__(self, ch):
            self.ch = ch
        def set_pulse_width_range(self, lo, hi):
            pass
        @property
        def angle(self):
            return None
        @angle.setter
        def angle(self, v):
            writes.setdefault(self.ch, []).append(v)
    class FakeKit:
        def __init__(self, channels, i2c):
            self.servo = [FakeServo(c) for c in range(channels)]
            self._pca = types.SimpleNamespace(mode1_reg=0x20, prescale_reg=0x79)   # 12-08 link check
    fakes = {"board": types.SimpleNamespace(SCL=3, SDA=2),
             "busio": types.SimpleNamespace(I2C=lambda scl, sda: object()),
             "adafruit_servokit": types.SimpleNamespace(ServoKit=FakeKit)}
    saved = {k: sys.modules.get(k) for k in fakes}
    saved_kit = (SD._kit, SD._servos, SD._lost, SD._bus)
    sys.modules.update(fakes)
    SD._kit, SD._servos, SD._lost, SD._bus = None, [], None, None

    class Pub:
        async def publish(self, *_a, **_k):
            pass

    junk = [-1e9, -200, -135, -46, -45, -38.5, -38, 0, 38, 38.5, 45, 46, 135, 200, 1e9,
            float("nan"), float("inf"), float("-inf"), "abc", None, "90"]
    poses = ["IdlePose", "AlertPose", "AggressivePose", "WalkGait", "ExcitedGait", "AlertStep", "HeadScan"]
    out = io.StringIO()

    async def drive(dog):
        for name in ("FrontLeft", "FrontRight", "RearLeft", "RearRight", "Head"):
            for v in junk:
                await dog.CanineDriver_Receiver({"Id": "UI", "Type": "Servo", "Name": name, "Data": v})
                await asyncio.sleep(0.002)
        await dog.CanineDriver_Receiver({"Id": "UnlockUI"})
        for v in (-500, 500):   # the deter planner's path
            await dog.CanineDriver_Receiver({"Id": "System", "Type": "Servo", "Name": "Head", "Data": v})
            await asyncio.sleep(0.002)
        for pose in poses:      # let oscillating/random poses run through full cycles
            await dog.CanineDriver_Receiver({"Id": "System", "Type": "Pose", "Data": pose})
            await asyncio.sleep(1.2)
        for sc in dog.PoseDriver.servos.values():
            if sc._task:
                sc._task.cancel()
        await asyncio.sleep(0.01)

    try:
        with contextlib.redirect_stdout(out):
            dog = CanineDriver(Pub(), Pub(), Simulated=False)
            asyncio.run(drive(dog))
    finally:
        SD._kit, SD._servos, SD._lost, SD._bus = saved_kit
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v

    L = SD.Servo.Leg_Command_Limits
    leg = lambda n: L.get(n, (SD.Servo.Min_Leg_Command, SD.Servo.Max_Leg_Command))
    spec = {  # channel: (name, offset, flipped, motor min, (command min, command max))
        PD.Front_Left_Pin:  ("FrontLeft",  PD.Front_Left_Offset,  True,  SD.Servo.Leg_Motor_Min_Angle,  leg("FrontLeft")),
        PD.Front_Right_Pin: ("FrontRight", PD.Front_Right_Offset, False, SD.Servo.Leg_Motor_Min_Angle,  leg("FrontRight")),
        PD.Rear_Left_Pin:   ("RearLeft",   PD.Rear_Left_Offset,   True,  SD.Servo.Leg_Motor_Min_Angle,  leg("RearLeft")),
        PD.Rear_Right_Pin:  ("RearRight",  PD.Rear_Right_Offset,  False, SD.Servo.Leg_Motor_Min_Angle,  leg("RearRight")),
        PD.Head_Pin:        ("Head",       PD.Head_Offset,        True,  SD.Servo.Head_Motor_Min_Angle,
                             (SD.Servo.Min_Head_Command, SD.Servo.Max_Head_Command)),
    }
    cmds = {}
    total, bad = 0, []
    off_names = SD.Servo.Disabled_Servos
    for ch, (name, off, flip, mmin, (lo, hi)) in spec.items():
        if name in off_names:   # 12-08: switched off, so only "no pulses" (None) may be written
            for w in writes.get(ch, []):
                total += 1
                if w is not None:
                    bad.append(f"{name} (off) wrote {w}")
            continue
        for w in writes.get(ch, []):
            total += 1
            if w is None or not math.isfinite(w):
                bad.append(f"{name} wrote {w}")
                continue
            cmd = (w + mmin - off) * (-1 if flip else 1)   # undo kit offset, calibration offset, flip
            cmds.setdefault(name, []).append(cmd)
            if not lo - 1e-9 <= cmd <= hi + 1e-9:
                bad.append(f"{name} {cmd:.1f}")
    check("servo board: every angle written stays inside that servo's command limits "
          + str({n: r for n, _o, _f, _m, r in spec.values()}),
          total > 300 and not bad, f"{total} writes" + (f"; over: {bad[:6]}" if bad else ""))
    check("servo board: every servo got written (all 5 channels exercised)",
          all(writes.get(ch) for ch in spec), str({spec[c][0]: len(writes.get(c, [])) for c in spec}))
    hit = {n: (round(min(cmds.get(n, [0])), 3), round(max(cmds.get(n, [0])), 3)) for n, *_ in spec.values()}
    check("servo board: out-of-range commands are clamped to the limits, not dropped",
          all(hit[n] == r for n, _o, _f, _m, r in spec.values() if n not in off_names), str(hit))
    check(f"servo board: switched-off servos {sorted(off_names)} never get a pulse, only off",
          all(writes.get(c) and all(w is None for w in writes[c]) for c in spec if spec[c][0] in off_names),
          str({n: len(writes.get(c, [])) for c in spec for n in [spec[c][0]] if n in off_names}))
    check("servo board: NaN / inf / text / None are ignored, never written",
          "ignored non-finite angle" in out.getvalue() and "ignored non-numeric angle" in out.getvalue())


# ── Camera stream keepalive: a full frame, never an empty part (12-03) ───────
def check_lidar_view():
    """12-05: the presentation page draws the live LiDAR scan; Diagnostics forwards it."""
    from Robot import Robot
    from Diagnostics import PanelDiagnostics
    sent = []

    async def bc(m):
        sent.append(m)
    d = PanelDiagnostics(Robot())
    scan = {"start_deg": -135, "step_deg": 1, "r_cm": [100] * 271}
    asyncio.run(d.Lidar_Receiver({"Id": "Lidar", "Mode": "real", "Front_m": None, "Nearest_m": 1.0,
                                  "Bearing_deg": 0.0, "Points": 1081, "Scan": scan}, bc))
    check("LiDAR view: the UI forwards the binned scan and the mode to the page",
          sent and sent[-1].get("scan") == scan and sent[-1].get("mode") == "real", str(sent[-1].keys() if sent else None))
    page = (REPO / "UserInterface" / "WebsitePresent" / "index.html").read_text()
    js = (REPO / "UserInterface" / "WebsitePresent" / "script.js").read_text()
    check("presentation page: LiDAR box (canvas) beside the status cards, drawn from 'lidar' messages",
          'id="lidar-canvas"' in page and 'class="status-split"' in page and "function drawLidar()" in js
          and "_initLidarView()" in js and "LIDAR_STALE_MS" in js)

    # 12-07 (his asks): the page gets scans at up to 30 Hz, and draws no return dots.
    import time as _t
    d2, got = PanelDiagnostics(Robot()), []

    async def bc2(m):
        got.append(m)
    msg = {"Id": "Lidar", "Mode": "real", "Nearest_m": 1.0, "Scan": scan}
    real_mono = _t.monotonic
    clock = [1000.0]
    _t.monotonic = lambda: clock[0]
    try:
        for dt in (0.0, 0.034, 0.010, 0.024):          # 30 Hz scans pass, a 10 ms repeat doesn't
            clock[0] += dt
            asyncio.run(d2.Lidar_Receiver(msg, bc2))
    finally:
        _t.monotonic = real_mono
    check("LiDAR view: forwarded at up to 30 Hz (33 ms apart passes, 10 ms apart is dropped)",
          len(got) == 3 and PanelDiagnostics.LIDAR_UI_HZ >= 30, f"{len(got)} forwarded")
    from config import lidar as lcfg
    check("LiDAR: the publisher runs at >= 30 Hz so the view can (sensor max 40)",
          30 <= lcfg.RATE_HZ <= 40, str(lcfg.RATE_HZ))
    body = js[js.index("function drawLidar()"):js.index("function _initLidarView()")]
    check("presentation page: the LiDAR view draws no return dots (12-07)",
          "fillRect" not in body and "#00d4ff" not in body)

    # 12-07: "nearest" on the page is the raw sensor distance; Turkey Distance card from vision.
    got.clear()
    d3 = PanelDiagnostics(Robot())
    asyncio.run(d3.Lidar_Receiver({"Id": "Lidar", "Mode": "real", "Nearest_m": 0.47, "Bearing_deg": 1.0,
                                   "NearestRaw_m": 0.12, "NearestRawBearing_deg": 0.0, "Scan": scan}, bc2))
    check("LiDAR readout: the page gets the raw distance from the sensor, not the robot-centre one",
          got and got[-1]["nearest"] == 0.12 and got[-1]["bearing"] == 0.0, str(got[-1] if got else None))
    vis = (REPO / "Vision" / "Vision.py").read_text()
    check("Turkey Distance card under Head Angle, filled from vision's per-turkey range_m",
          page.index('id="head-angle"') < page.index('id="turkey-dist"')
          and "meta?.range_m" in js and '"range_m": ranges' in vis)
    # end to end through the UI server (the 12-07 miss: Diagnostics dropped range_m on the way)
    got.clear()
    asyncio.run(d3.VisionObject_Receiver(
        {"Id": "DynamicObjects", "Turkeys": [[1.0, 4.0, -0.05]], "Humans": [], "Ghosts": [],
         "Meta": {"backend": "hailo", "fps": 28.0, "confidence": [0.38], "range_m": [4.2]}}, bc2))
    vmsg = next((m for m in got if m.get("type") == "vision"), {})
    check("Turkey Distance: the UI forwards range_m to the page with the turkey",
          vmsg.get("meta", {}).get("range_m") == [4.2], str(vmsg.get("meta")))

    # ui-enable (12-07, his call): always full mode with v3 + LiDAR. Options: --model, and --decoy
    # since 12-12. The typed "drive" confirmation was removed 12-12 (his call).
    sh = (REPO / "tools" / "ui-enable.sh").read_text()
    opts = sh[sh.index('for arg in "$@"; do'):sh.index("done\n", sh.index('for arg in "$@"; do'))]
    check("ui-enable: always full, v3.3 gated by default (12-08), LiDAR always on",
          'PROFILE="full"' in sh and 'PROFILE="deter"' not in sh and '[ -z "$MODEL" ] && MODEL="v33g"' in sh
          and "WANT_LIDAR=1\n" in sh)
    check("ui-enable: --model and --decoy (and --help) are the only options; full is built in, no --full",
          all(f not in opts for f in ("--full", "--link", "--lidar", "--no-lidar", "--yes", "--ops"))
          and "--model)" in opts and "--decoy)" in opts)
    # The "model file on the Pi?" check must look for the real file name (v32 -> f26_turkey_v3_2.hef),
    # not f26_turkey_<model>.hef, which made every v31/v32 start refuse.
    check("ui-enable: model-file check uses each model's real HEF name",
          'HEF_NAME="f26_turkey_v3_2.hef"' in sh and 'HEF_NAME="f26_turkey_v3_1.hef"' in sh
          and 'HEF_NAME="f26_turkey_v3_3.hef"' in sh and "v3_3.hef VISION_MODEL_CLASSES=v32" in sh
          and 'HEF_NAME="f26_turkey_v3_3_gated.hef"' in sh and "v3_3_gated.hef VISION_MODEL_CLASSES=v32" in sh
          and "f26_turkey_'\"$MODEL\"'.hef" not in sh and "Sandbox/hef/'\"$HEF_NAME\"'" in sh)
    check("ui-enable: no typed 'drive' prompt (12-12); --decoy sets the decoy's range height",
          'Type "drive"' not in sh and "read -r" not in sh
          and 'MODEL_ENV="$MODEL_ENV VISION_TURKEY_HEIGHT_M=0.349"' in sh)


def check_camera_keepalive():
    from Camera import PanelCamera
    cam = PanelCamera()
    cam._current_frame = b"\xff\xd8fakejpeg\xff\xd9"

    async def two_parts():
        gen = cam._mjpeg_generator()
        first = await gen.__anext__()
        second = await asyncio.wait_for(gen.__anext__(), timeout=7)     # no new frame: keepalive
        await gen.aclose()
        return first, second
    first, second = asyncio.run(two_parts())
    check("camera stream keepalive resends the last frame (an empty part broke the <img>)",
          b"image/jpeg" in second and cam._current_frame in second, repr(second[:40]))


# ── Wheel test sliders (12-03): server enforces the speed cap, E-stop and MANUAL ─────
def check_wheel_sliders():
    from Robot import Robot
    from Controls import PanelControls

    async def run():
        r = Robot()
        drive, canine, macro, nav = _Rec(), _Rec(), _Rec(), _Rec()
        c = PanelControls(r, drive, canine, macro, nav)
        res = {}
        await c.handle_ui_message({"type": "speed_limit", "speed": 0.8})
        await c.handle_ui_message({"type": "wheel_speeds", "wheels": [2.0, -2.0, 0.3, 0]})
        res["capped"] = drive.msgs[-1]
        await c.handle_ui_message({"type": "speed_limit", "speed": 5.0})
        await c.handle_ui_message({"type": "wheel_speeds", "wheels": [4.0, 0, 0, 0]})
        res["hard"] = drive.msgs[-1]
        await c.handle_ui_message({"type": "estop"})
        n = len(drive.msgs)
        await c.handle_ui_message({"type": "wheel_speeds", "wheels": [0.5, 0, 0, 0]})
        res["estop_blocked"] = len(drive.msgs) == n
        await c.handle_ui_message({"type": "wheel_speeds", "wheels": [0, 0, 0, 0]})
        res["zero_ok"] = drive.msgs[-1] == {"Id": "UI", "Wheels": [0.0, 0.0, 0.0, 0.0]}
        await c.handle_ui_message({"type": "estop_reset"})
        await c.handle_ui_message({"type": "toggle_mode"})                     # MANUAL -> AUTO
        res["auto_zero"] = {"Id": "UI", "Wheels": [0.0, 0.0, 0.0, 0.0]} in drive.msgs[-3:]
        n = len(drive.msgs)
        await c.handle_ui_message({"type": "wheel_speeds", "wheels": [0.5, 0, 0, 0]})
        res["auto_blocked"] = len(drive.msgs) == n
        await c.handle_ui_message({"type": "wheel_speeds", "wheels": ["x", 0, 0]})
        res["junk_ignored"] = len(drive.msgs) == n
        return res
    r = asyncio.run(run())
    check("wheel sliders: each wheel clamped to the speed cap (0.8 m/s)",
          r["capped"] == {"Id": "UI", "Wheels": [0.8, -0.8, 0.3, 0.0]}, str(r["capped"]))
    check("wheel sliders: never above the drivetrain's 2.5 m/s, whatever the cap says",
          r["hard"]["Wheels"][0] == 2.5, str(r["hard"]))
    check("wheel sliders: refused while E-stopped, zeros still go through",
          r["estop_blocked"] and r["zero_ok"])
    check("wheel sliders: switching to AUTO stops the wheels, and non-zero is refused in AUTO",
          r["auto_zero"] and r["auto_blocked"] and r["junk_ignored"])
    for site in SITES:
        page = (REPO / "UserInterface" / site / "index.html").read_text()
        js = (REPO / "UserInterface" / site / "script.js").read_text()
        check(f"{site}: four wheel sliders that spring back to 0 on release, range = speed cap",
              'id="wheel-list"' in page and "buildWheels()" in js and "'pointerup'" in js
              and "updateWheelRange()" in js and "WHEEL_HARD_CAP = 2.5" in js)
    page = (REPO / "UserInterface" / "WebsitePresent" / "index.html").read_text()
    css = (REPO / "UserInterface" / "WebsitePresent" / "styles.css").read_text()
    col = page[:page.index('id="wheel-list"')]
    col = col[col.rindex('<div class="ctrl-col'):]
    check("presentation page (the only UI, 12-03): speed limit + wheel sliders visible, joystick hidden, "
          "E-STOP pinned",
          "present-hide" not in col.split(">")[0] and 'max="2.5"' in col
          and 'class="drive-g present-hide"' in page and 'class="wasd-wrap"' in page
          and "#pctrl .ctrl-bot { position:sticky" in css)
    # WASD back (12-07): straight + arcs over wheel_speeds, never the old spin-in-place key_command.
    pjs = (REPO / "UserInterface" / "WebsitePresent" / "script.js").read_text()
    wasd = pjs[pjs.index("// ── WASD (12-07)"):pjs.index("// E-STOP")]
    check("presentation WASD: arcs (ARC_RADIUS_M 3.0), both sides same sign, wheel_speeds, stops on blur",
          "const ARC_RADIUS_M = 3.0" in wasd and "key_command" not in wasd
          and "type: 'wheel_speeds'" in wasd and "addEventListener('blur', wasdReleaseAll)" in wasd
          and "return [l, r, l, r]" in wasd)


def port_open():
    with socket.socket() as s:
        s.settimeout(0.3)
        return s.connect_ex(("127.0.0.1", PORT)) == 0


async def watchdog_session():
    import websockets

    async with websockets.connect(f"ws://127.0.0.1:{PORT}/ws", open_timeout=10) as ws:
        state = {}

        async def drain(seconds, reply):
            """Read state for `seconds`. reply='state' answers each state message (rate-limited
            to 200 ms like script.js _beat); reply=<float> sends one beat every that many s."""
            end = time.monotonic() + seconds
            last_beat = 0.0
            estops = 0
            auto_seen = False
            while time.monotonic() < end:
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=0.2)
                except asyncio.TimeoutError:
                    raw = None
                now = time.monotonic()
                if raw is not None:
                    m = json.loads(raw)
                    if m.get("type") == "state":
                        state.update(m)
                        auto_seen |= m.get("is_manual") is False
                        estops += bool(m.get("is_estopped"))
                        if reply == "state" and now - last_beat >= 0.2:
                            last_beat = now
                            await ws.send(json.dumps({"type": "heartbeat"}))
                if isinstance(reply, float) and now - last_beat >= reply:
                    last_beat = now
                    await ws.send(json.dumps({"type": "heartbeat"}))
            return auto_seen, estops

        await ws.send(json.dumps({"type": "heartbeat"}))
        await ws.send(json.dumps({"type": "toggle_mode"}))        # MANUAL -> AUTO arms the watchdog
        auto_seen, estops = await drain(8.0, reply="state")
        src = state.get("sources", {})
        check("sim profile: dots get gps/imu/drivetrain/lidar/servos as 'sim', drivetrain data fresh",
              {k: v.get("mode") for k, v in src.items()}
              == {"gps": "sim", "imu": "sim", "drivetrain": "sim", "lidar": "sim", "servos": "sim"}
              and src.get("drivetrain", {}).get("age") is not None
              and src["drivetrain"]["age"] <= 2.0, str(src))
        check("sim profile: the SERVOS dot gets the dog's angle echoes (fresh)",
              src.get("servos", {}).get("age") is not None and src["servos"]["age"] <= 2.0, str(src.get("servos")))
        check("hidden-tab pattern (beat on each state message) keeps AUTO for 8 s, no E-stop",
              auto_seen and estops == 0, f"auto seen {auto_seen}, E-stop frames {estops}")

        auto_seen, estops = await drain(4.0, reply=1.2)
        check("old hidden-tab pattern (1 beat per 1.2 s) trips the E-stop",
              estops > 0, f"E-stop frames {estops}")


@contextlib.contextmanager
def sim_server(ui):
    """Main.py --profile sim --ui <ui> on port 8000; yields once the port answers, or None."""
    log = REPO / "tests" / f".check_ui_sim_{ui}.log"
    with open(log, "w") as f:
        proc = subprocess.Popen([sys.executable, "Main.py", "--profile", "sim", "--ui", ui,
                                 "--run-for", "40"], cwd=REPO, stdout=f, stderr=subprocess.STDOUT)
    try:
        t0 = time.monotonic()
        while not port_open() and time.monotonic() - t0 < 30 and proc.poll() is None:
            time.sleep(0.3)
        ok = port_open()
        if not ok:
            check(f"sim server (--ui {ui}) came up on port 8000", False, f"see {log.relative_to(REPO)}")
        yield proc if ok else None
    finally:
        proc.terminate()
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=10)
        if proc.poll() is None:
            proc.kill()
        while port_open():          # let the port free up before the next server
            time.sleep(0.2)
    log.unlink(missing_ok=True)


def check_watchdog():
    if port_open():
        check("port 8000 free for the sim server", False, "something is already listening")
        return
    with sim_server("ops") as srv:
        if srv:
            status, page = fetch("/")
            check("--ui ops (default) serves the operator UI with the zone map",
                  status == 200 and 'id="map-canvas"' in page)
            asyncio.run(watchdog_session())
    with sim_server("present") as srv:
        if srv:
            status, page = fetch("/")
            js_status, _ = fetch("/script.js")
            check("--ui present serves the presentation UI on the same port, no zone map",
                  status == 200 and js_status == 200 and 'id="map-canvas"' not in page
                  and 'id="planner-state"' in page)


def check_speed_slider_sticks():
    """12-08 (his call): the Speed Limit slider only moves when the operator moves it."""
    from Robot import Robot
    from Controls import PanelControls
    import Zonemap  # noqa: F401  (import check)

    async def run():
        r = Robot()
        drive, canine, macro, nav = _Rec(), _Rec(), _Rec(), _Rec()
        c = PanelControls(r, drive, canine, macro, nav)
        await c.handle_ui_message({"type": "speed_limit", "speed": 1.2})
        r.set_planner_cap(0.0)       # Alert / E-stop
        r.set_planner_cap(2.0)       # chase rush
        await c.handle_ui_message({"type": "estop"})
        return r.speed_limit
    kept = asyncio.run(run())
    check("speed slider: planner caps and E-stop don't change the operator's speed limit", kept == 1.2, str(kept))
    ui = REPO / "UserInterface"
    zm, dg = (ui / "Zonemap.py").read_text(), (ui / "Diagnostics.py").read_text()
    js = (ui / "WebsitePresent" / "script.js").read_text()
    check("speed slider: SpeedCap messages go to planner_cap, never set_speed",
          "set_planner_cap" in zm and "set_planner_cap" in dg
          and "self._robot.set_speed(" not in zm and "self._robot.set_speed(" not in dg)
    check("speed slider: the page never copies speed_ms into the slider; it saves and re-sends its own",
          "sl.value = m.speed_ms" not in js and "_resendSpeed()" in js and "localStorage.setItem" in js)


def check_drive_fault_reset():
    """12-09 (his ask): RESET DRIVE FAULT button above E-STOP, shown only while a fault is latched."""
    from Robot import Robot
    from Controls import PanelControls

    async def run():
        r = Robot()
        drive, canine, macro, nav = _Rec(), _Rec(), _Rec(), _Rec()
        c = PanelControls(r, drive, canine, macro, nav)
        await c.handle_ui_message({"type": "reset_drive_fault"})
        return drive.msgs
    msgs = asyncio.run(run())
    check("RESET DRIVE FAULT: the page's message publishes Id ResetFault to the drivetrain",
          msgs == [{"Id": "ResetFault"}], str(msgs))
    ui = REPO / "UserInterface"
    page = (ui / "WebsitePresent" / "index.html").read_text()
    js = (ui / "WebsitePresent" / "script.js").read_text()
    app = (ui / "App.py").read_text()
    main_py = (REPO / "Main.py").read_text()
    i_fault, i_estop = page.find('id="fault-btn"'), page.find('id="estop-btn"')
    check("RESET DRIVE FAULT button sits above E-STOP and starts hidden",
          0 < i_fault < i_estop and "hidden" in page[i_fault:page.find(">", i_fault)])
    check("RESET DRIVE FAULT: page shows it from drive_fault and sends reset_drive_fault",
          "m.drive_fault" in js and "_applyDriveFault" in js and "type: 'reset_drive_fault'" in js)
    check("RESET DRIVE FAULT: the server sends the drivetrain's latch every state tick",
          'msg["drive_fault"] = self._drive_fault()' in app and "drive_fault=" in main_py)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-sim", action="store_true", help="skip the live watchdog checks")
    args = ap.parse_args()
    check_states()
    check_servo_limits()
    check_servo_board_writes()
    check_camera_keepalive()
    check_lidar_view()
    check_wheel_sliders()
    check_speed_slider_sticks()
    check_drive_fault_reset()
    check_sites()
    check_sources()
    check_presentation_extras()
    check_estop_resume()
    if not args.no_sim:
        check_watchdog()
    print("\nALL PASS" if FAILS == 0 else f"\n{FAILS} check(s) FAILED")
    sys.exit(0 if FAILS == 0 else 1)


if __name__ == "__main__":
    main()
