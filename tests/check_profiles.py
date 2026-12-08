"""
check_profiles.py: checks for the run profiles and repo paths (DR2 plan W0, contracts C0 and C1).
No robot needed. Run from the repo root with the laptop venv:

    python tests/check_profiles.py              # all checks, sim run 60 s
    python tests/check_profiles.py --sim 10     # shorter sim run

  1. No absolute robot-home paths left in the repo's Python (C0).
  2. Each profile builds exactly its modules with the right flags (C1), using stand-ins
     for the hardware classes, so full / vision / deter are checked on a laptop too.
     deter must pass deter_mode=True (C8). The MPC loop is not started a second time.
  3. --profile sim runs for real for N seconds: exit 0 and no errors in the output.
Exit code 0 means every check passed.
"""

import argparse
import asyncio
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

FAILS = 0


def check(name, ok, detail=""):
    global FAILS
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    FAILS += 0 if ok else 1


# ── 1. Paths ─────────────────────────────────────────────────────────────────
ROBOT_HOME = "/home/" + "turkeysquad"     # split so this file doesn't match itself


def check_paths():
    hits = [f"{p.relative_to(REPO)}:{i}" for p in REPO.rglob("*.py")
            if "casadi" not in p.relative_to(REPO).parts[:1] and ".venv" not in str(p)
            for i, line in enumerate(p.read_text(errors="ignore").splitlines(), 1)
            if ROBOT_HOME in line]
    check("no robot-home absolute paths in the repo's Python", not hits, ", ".join(hits[:5]))


# ── 2. Profiles with stand-in modules ────────────────────────────────────────
class Stub:
    """Stands in for any module: every attribute is another Stub, every call returns one,
    and awaiting a Stub sleeps, like a runner that never ends."""

    def __init__(self, name="stub"):
        self._name = name

    def __getattr__(self, attr):
        return Stub(f"{self._name}.{attr}")

    def __call__(self, *a, **k):
        return Stub(f"{self._name}()")

    def __await__(self):
        return asyncio.sleep(3600).__await__()


def recorder(label, built):
    def make(*args, **kwargs):
        built[label] = kwargs
        return Stub(label)
    return make


EXPECTED = {   # module -> flags it must be built with; absent = must not be built
    "full":   {"VisionObject": {"Simulated": False}, "CanineDriver": {"Simulated": False},
               "MotorDriver": {"Simulated": False}, "TrajectoryTracker": {},
               "StatePlannerReceiver": {"gps_real": False}, "PositioningDriver": {"Simulation": True},
               # W1: full defaults to the real IMU (gyro-only); Main.py falls back to wheels if absent
               # 12-08: no Geofence with --gps sim on the real robot (indoor odometry tripped it)
               "IMUDriver": {"Simulation": False}, "CDSControlServer": {}},
    "vision": {"VisionObject": {"Simulated": False}, "CDSControlServer": {}},
    "deter":  {"VisionObject": {"Simulated": False}, "CanineDriver": {"Simulated": False},
               "StatePlannerReceiver": {"deter_mode": True}, "CDSControlServer": {}},
    "sim":    {"FakeVision": {}, "CanineDriver": {"Simulated": True},
               "MotorDriver": {"Simulated": True}, "TrajectoryTracker": {},
               "StatePlannerReceiver": {"gps_real": False}, "PositioningDriver": {"Simulation": True},
               "IMUDriver": {"Simulation": True}, "Geofence": {"fix": "sim"}, "CDSControlServer": {}},
}
CLASSES = ["VisionObject", "FakeVision", "CanineDriver", "MotorDriver", "TrajectoryTracker",
           "StatePlannerReceiver", "PositioningDriver", "IMUDriver", "Geofence", "CDSControlServer"]


def check_profiles():
    import Main
    real = {c: getattr(Main, c) for c in CLASSES}
    try:
        for profile, want in EXPECTED.items():
            built = {}
            for c in CLASSES:
                setattr(Main, c, recorder(c, built))
            asyncio.run(Main.main(Main.parse_args(["--profile", profile, "--run-for", "0.05"])))
            check(f"{profile}: builds only {sorted(want)}", set(built) == set(want),
                  f"built {sorted(built)}")
            if "Geofence" in want:
                check(f"{profile}: planner gets the geofence (C4)",
                      built.get("StatePlannerReceiver", {}).get("geofence") is not None)
            for c, flags in want.items():
                got = {k: built.get(c, {}).get(k) for k in flags}
                check(f"{profile}: {c} flags {flags}", got == flags, f"got {got}")
    finally:
        for c, v in real.items():
            setattr(Main, c, v)
    code = [l for l in (REPO / "Main.py").read_text().splitlines() if not l.strip().startswith("#")]
    check("MPC loop not started a second time", not any("DriveTrain_Sender(" in l for l in code))
    try:
        Main.parse_args(["--profile", "sim", "--gps", "real"])
        check("--gps real refused outside full", False)
    except SystemExit:
        check("--gps real refused outside full", True)


# ── 3. A real sim run ────────────────────────────────────────────────────────
ERROR_RE = re.compile(r"Traceback|Subscriber error|\bError\b|Exception")


def check_sim(seconds):
    out = subprocess.run([sys.executable, "Main.py", "--profile", "sim", "--run-for", str(seconds)],
                         cwd=REPO, capture_output=True, text=True, timeout=seconds + 120)
    text = out.stdout + out.stderr
    bad = [l for l in text.splitlines() if ERROR_RE.search(l)]
    check(f"sim runs {seconds:g} s: exit 0", out.returncode == 0, f"exit {out.returncode}")
    check(f"sim runs {seconds:g} s: no errors in output", not bad, " | ".join(bad[:3]))
    check("sim reached the timed stop", "--run-for" in text and "stopped" in text)


# ── 4. Servo board missing: Main.py keeps going with simulated servos ────────
def check_canine_fallback():
    """11-17: a loose SCL wire made the servo board miss its I2C read and Main.py crash at startup."""
    import contextlib, io
    import Main
    SD = sys.modules["ServoDriver"]          # Canine/ imports its modules top-level ("import ServoDriver")

    class Pub:
        async def publish(self, *_a, **_k):
            pass

    def no_board():
        raise BlockingIOError(11, "Resource temporarily unavailable")

    orig = (SD._get_kit, SD._kit, SD._servos, SD._lost)
    SD._get_kit, SD._kit, SD._servos, SD._lost = no_board, None, [], None
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            dog = Main.make_canine(Pub(), Pub(), "real")
    except Exception as e:
        dog = None
        out.write(f"raised {type(e).__name__}: {e}")
    finally:
        SD._get_kit, SD._kit = orig[0], orig[1]
    text = out.getvalue()
    sims = [sc.servo.Simulated for sc in dog.PoseDriver.servos.values()] if dog else []
    # 12-08: no more simulated-for-the-whole-run; the servos stay real and wait for the board
    check("servo board not answering at startup: no crash, servos stay real and wait for it",
          dog is not None and len(sims) == 5 and not any(sims) and "Servo board not answering" in text,
          text.strip()[:90])
    check("board missing at startup is reported once, not once per servo",
          text.count("Servo board not answering") == 1, f"{text.count('Servo board not answering')}x")
    check("the waiting dog keeps the audio driver (the bark doesn't need the board)",
          dog is not None and hasattr(dog, "Audio") and "BarkShort" in dog.Audio.sounds)
    check("SERVOS dot while the board is missing: 'missing' (red), not a calm 'sim'",
          dog is not None and Main.servo_mode(dog, "real") == "missing")
    sim_dog = Main.make_canine(Pub(), Pub(), "sim")
    check("SERVOS dot: 'sim' for the sim profile, 'off' with no dog",
          Main.servo_mode(sim_dog, "sim") == "sim" and Main.servo_mode(None, None) == "off")
    sim_dog.PoseDriver.servos["Head"].servo.Simulated = False     # stand-in for a board that answered
    SD._kit = object()
    check("SERVOS dot: 'real' when the board drives the servos", Main.servo_mode(sim_dog, "real") == "real")
    SD._kit, SD._servos, SD._lost = orig[1], orig[2], orig[3]


# ── 5. Servo I2C retries: a transfer that fails after the bus idles is repeated ──
def check_servo_retry():
    """12-03: the first transfers to the servo board after an idle bus fail (lost arbitration),
    so ServoKit's probe failed on every start and Main.py ran with simulated servos."""
    import contextlib, io, types
    import Main  # noqa: F401  (puts Canine/ on the path the way Main.py does)
    SD = sys.modules["ServoDriver"]
    orig = (SD.I2C_RETRY_S, SD._kit, SD._get_kit)
    SD.I2C_RETRY_S = 0
    SD._servos, SD._lost, SD._bus = [], None, None
    try:
        calls = []
        def flaky(n_fail, exc=OSError):
            def f():
                calls.append(1)
                if len(calls) <= n_fail:
                    raise exc(121, "Remote I/O error") if exc is OSError else exc("No I2C device at address: 0x40")
                return "ok"
            return f

        calls.clear()
        check("retry: 3 failed transfers then success returns on try 4",
              SD._i2c_retry(flaky(3)) == ("ok", 4))
        calls.clear()
        try:
            SD._i2c_retry(flaky(99)); gave_up = False
        except OSError:
            gave_up = True
        check(f"retry: gives up and re-raises after {SD.I2C_ATTEMPTS} tries",
              gave_up and len(calls) == SD.I2C_ATTEMPTS, f"{len(calls)} tries")
        calls.clear()
        try:
            SD._i2c_retry(flaky(1, ValueError)); raised_first = False
        except ValueError:
            raised_first = True
        check("retry: a ValueError (e.g. angle out of range) is not retried at runtime",
              raised_first and len(calls) == 1)

        # _get_kit: ServoKit's probe raises ValueError twice (the idle-bus failure), then works
        class FakeServo:
            def __init__(self):
                self.writes, self.fail_next = [], 0
            def set_pulse_width_range(self, lo, hi):
                pass
            @property
            def angle(self):
                return self.writes[-1] if self.writes else None
            @angle.setter
            def angle(self, v):
                if self.fail_next:
                    self.fail_next -= 1
                    raise OSError(121, "Remote I/O error")
                self.writes.append(v)

        kit_tries = []
        class FakeKit:
            def __init__(self, channels, i2c):
                kit_tries.append(1)
                if len(kit_tries) <= 2:
                    raise ValueError("No I2C device at address: 0x40")
                self.servo = [FakeServo() for _ in range(channels)]
                self._pca = types.SimpleNamespace(mode1_reg=0x20, prescale_reg=0x79)

        fakes = {"board": types.SimpleNamespace(SCL=3, SDA=2),
                 "busio": types.SimpleNamespace(I2C=lambda scl, sda: object()),
                 "adafruit_servokit": types.SimpleNamespace(ServoKit=FakeKit)}
        saved = {k: sys.modules.get(k) for k in fakes}
        sys.modules.update(fakes)
        SD._kit, SD._get_kit = None, orig[2]
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                kit = SD._get_kit()
                s = SD.Servo("RearRight", "Leg", 3, -18, False, Simulated=False)
                kit.servo[3].fail_next = 2          # a slider move after a pause
                s.SetAngle(10)
                s.close()
        finally:
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v
        check("servo board probe failing twice: kit still built (no fallback to simulated)",
              len(kit_tries) == 3 and "answered on try 3" in out.getvalue(), out.getvalue().strip()[:80])
        w = kit.servo[3].writes
        check("a slider move whose first 2 transfers fail still reaches the servo",
              len(w) >= 2 and w[1] == 10 + -18 + 135, f"writes {w}")
        check("close() releases the servo (angle None), not kit angle 0 (= -135 deg end stop)",
              w[-1] is None, f"writes {w}")
    finally:
        SD.I2C_RETRY_S, SD._kit, SD._get_kit = orig
        SD._servos, SD._lost, SD._bus = [], None, None


# ── 5b. Servo board drops mid-run: it reconnects and the servos go back (12-08) ──
def check_servo_reconnect():
    """12-08 (his ask): the board dropped off I2C four times when a header jumper shifted, and the
    servos stayed dead until Main.py restarted. Now link_watch reconnects it mid-run."""
    import contextlib, io, types
    import Main  # noqa: F401  (puts Canine/ on the path the way Main.py does)
    SD = sys.modules["ServoDriver"]
    import ServoController as SC
    orig = (SD.I2C_RETRY_S, SD._kit, SD._get_kit, SD._servos, SD._lost, SD._bus, SD._prescale)
    SD.I2C_RETRY_S = 0
    SD._kit, SD._servos, SD._lost, SD._bus = None, [], None, None
    board = {"present": False, "mode1": 0x20, "prescale": 0x79, "builds": 0}

    def io_err():
        return OSError(121, "Remote I/O error")

    class FakePCA:
        @property
        def mode1_reg(self):
            if not board["present"]:
                raise io_err()
            return board["mode1"]
        @property
        def prescale_reg(self):
            if not board["present"]:
                raise io_err()
            return board["prescale"]

    class FakeServo:
        def __init__(self):
            self.writes = []
        def set_pulse_width_range(self, lo, hi):
            if not board["present"]:
                raise io_err()
        @property
        def angle(self):
            return self.writes[-1] if self.writes else None
        @angle.setter
        def angle(self, v):
            if not board["present"]:
                raise io_err()
            self.writes.append(v)

    kits = []
    class FakeKit:
        def __init__(self, channels, i2c):
            if not board["present"]:
                raise ValueError("No I2C device at address: 0x40")
            board["builds"] += 1
            board["mode1"], board["prescale"] = 0x20, 0x79      # ServoKit resets and sets 50 Hz
            self.servo = [FakeServo() for _ in range(channels)]
            self._pca = FakePCA()
            kits.append(self)

    fakes = {"board": types.SimpleNamespace(SCL=3, SDA=2),
             "busio": types.SimpleNamespace(I2C=lambda scl, sda: object()),
             "adafruit_servokit": types.SimpleNamespace(ServoKit=FakeKit)}
    saved = {k: sys.modules.get(k) for k in fakes}
    sys.modules.update(fakes)
    SD._get_kit = orig[2]
    kit_angle = lambda a: a + -18 + 135        # RearRight: offset -18, not flipped, leg min -135
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            # 1. board missing at startup: servos stay real, waiting
            rr = SD.Servo("RearRight", "Leg", 3, -18, False, Simulated=False)
            hd = SD.Servo("Head", "Head", 4, -6, True, Simulated=False)
            start_ok = not SD.link_up() and not rr.Simulated
            rr.SetAngle(10)                                         # a command while it's missing
            SD.check_link()                                         # still missing: no new print
            n_lost_1 = out.getvalue().count("not answering")
            # 2. board plugged in: the next tick connects it and sends the last angle
            board["present"] = True
            SD.check_link()
            up_1 = SD.link_up() and kits[-1].servo[3].writes[-1:] == [kit_angle(10)]
            # 3. drop mid-run: a write fails, nothing raises, the target is kept
            board["present"] = False
            raised = False
            try:
                rr.SetAngle(20)
            except Exception:                                       # noqa: BLE001
                raised = True
            down = not SD.link_up() and rr.Current_Angle == 20
            SD.check_link()
            n_lost_2 = out.getvalue().count("not answering")
            # 4. back: reconnect sends 20, not the stale 10
            board["present"] = True
            SD.check_link()
            up_2 = SD.link_up() and kits[-1].servo[3].writes[-1:] == [kit_angle(20)]
            head_back = kits[-1].servo[4].writes != []
            # 5. board lost power for a moment: answers, but asleep with the default prescale
            builds = board["builds"]
            board["mode1"], board["prescale"] = 0x11, 0x1E
            SD.check_link()
            revived = board["builds"] == builds + 1 and board["mode1"] == 0x20 and SD.link_up() \
                and kits[-1].servo[3].writes[-1:] == [kit_angle(20)]
            # 6. a healthy tick changes nothing
            builds = board["builds"]
            SD.check_link()
            quiet = board["builds"] == builds
            # 7. an Oscillate task survives a drop (before 12-08 the first failed write killed it)
            async def osc():
                sc = SC.ServoController.__new__(SC.ServoController)
                sc.servo, sc.Verbose, sc._task = rr, False, None
                await sc.servo_control_receiver("Oscillate", -10, 10, 0.4)
                await asyncio.sleep(0.15)
                board["present"] = False
                await asyncio.sleep(0.15)
                alive = not sc._task.done()
                sc._task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await sc._task
                return alive
            osc_alive = asyncio.run(osc())
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
        (SD.I2C_RETRY_S, SD._kit, SD._get_kit, SD._servos, SD._lost, SD._bus, SD._prescale) = orig
    text = out.getvalue()
    check("reconnect: board missing at startup leaves the servos real and waiting", start_ok)
    check("reconnect: a missing board is reported once, not every retry", n_lost_1 == 1, f"{n_lost_1}x")
    check("reconnect: board plugged in mid-run connects on the next tick, last angle sent",
          up_1, text.strip()[-80:])
    check("reconnect: a drop mid-run raises nothing and keeps the new target", not raised and down)
    check("reconnect: the drop is reported once", n_lost_2 == 2, f"{n_lost_2}x total")
    check("reconnect: board back, every servo resent its LATEST angle (20, not 10)",
          up_2 and head_back and "Servo board back: 2 servos" in text)
    check("reconnect: a board that reset itself (asleep, default prescale) is set up again",
          revived and "reset itself" in text)
    check("reconnect: a healthy check doesn't rebuild the board", quiet)
    check("reconnect: an Oscillate task keeps running through a drop", osc_alive)


# ── 6. Camera drops off USB: the camera loop reopens it and frames resume ─────
def check_camera_reopen():
    """12-03: the webcam re-enumerated 41 s into a run and the UI video went dark for good."""
    import contextlib, io, threading
    import numpy as np
    import Vision.Vision as V
    import Vision.UsbCamera as U
    st = {"opens": 0, "reads": 0, "out": 0}

    class FakeCam:
        def open(self):
            st["opens"] += 1
            if st["opens"] == 2:                      # first reopen: not back on USB yet
                raise RuntimeError("Failed to open camera at /dev/video_camera")
        def print_actual_settings(self):
            pass
        def release(self):
            pass
        def read(self):
            st["reads"] += 1
            dead = st["opens"] < 3 and st["reads"] > 20    # unplugged after 20 frames
            return (False, None) if dead else (True, np.zeros((48, 64, 3), np.uint8))

    orig = (U.USBCamera, V.CAMERA_REOPEN_S)
    U.USBCamera, V.CAMERA_REOPEN_S = FakeCam, 0.3
    o = V.VisionObject.__new__(V.VisionObject)
    o.InProcess, o._video_pub, o._latest_detections, o._latest_raw_frame = False, None, [], None
    o._detections_lock, o._raw_frame_lock = threading.Lock(), threading.Lock()
    o._close_detector = lambda: None

    async def count(_jpeg):
        st["out"] += 1
    o._broadcast_video = count

    async def run():
        t = asyncio.create_task(o._camera_loop())
        await asyncio.sleep(4)
        t.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await t
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            asyncio.run(run())
    finally:
        U.USBCamera, V.CAMERA_REOPEN_S = orig
    check("camera drops off USB: loop reopens it (retrying) and frames resume",
          st["opens"] == 3 and st["out"] > 40 and "camera back after 2 tries" in out.getvalue(),
          f"opens {st['opens']}, frames {st['out']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", type=float, default=60.0, metavar="SECONDS")
    a = ap.parse_args()
    check_paths()
    check_profiles()
    check_canine_fallback()
    check_servo_retry()
    check_servo_reconnect()
    check_camera_reopen()
    check_sim(a.sim)
    print(f"\n{'ALL PASS' if not FAILS else f'{FAILS} FAILED'}")
    sys.exit(1 if FAILS else 0)
