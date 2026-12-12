"""
Main.py: starts the robot software in one of four run profiles (DR2 plan, contract C1).

    python Main.py --profile full     everything (W26's setup); needs the drivetrain battery
    python Main.py --profile vision   camera + detector + UI; drivetrain may be unpowered
    python Main.py --profile deter    vision + the dog (head + bark); wheels never commanded
    python Main.py --profile sim      laptop, no hardware: fake turkey, simulated drive and dog

Options:
    --ui ops|present which page port 8000 serves: the full operator UI (default) or the
                     presentation copy with no zone map (UserInterface/WebsitePresent);
                     present also hides the grey "candidate" boxes in the video
    --gps sim|real|rtk  GPS (full only; default sim). real = W26's BU-353 puck (~3 m);
                     rtk = the u-blox F9P with NTRIP corrections (config/gps.py). With real or rtk
                     the geofence stops the robot on any fix worse than RTK float.
    --imu sim|real   the BNO055 heading (full only; full defaults to real). It runs gyro-only
                     (IMUPLUS, config/heading.py), so the motors can't corrupt it. If it doesn't
                     answer, or with sim on the robot, the drivetrain turns its heading from the
                     wheel speeds instead (W1). Keep the robot still for ~1 s at startup.
    --lidar real|sim|off  the Hokuyo LiDAR: obstacle guard + the UI's live LiDAR view.
                     full: the guard drives the wheels' limits, and real refuses to start if the
                     sensor doesn't answer. deter (real only, 12-05): view only, no drivetrain to
                     guard, and a LiDAR that doesn't answer just leaves the view empty.
                     Defaults: full off (pass --lidar real), deter off, sim sim.
    --run-for N      stop after N seconds (used by tests/check_profiles.py)

A profile builds only the modules it lists, and every subscription below skips a module the
profile left out, so nothing assumes another module exists.
"""

import argparse
import asyncio
import contextlib
import logging
import operator
import os
import signal
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from UserInterface.App import CDSControlServer
from Navigation.NavigationDriver  import TrajectoryTracker
from Navigation.Geofence import Geofence
from Canine.CanineDriver import CanineDriver
from DriveTrain.DriveTrainDriver import MotorDriver
from Sensors.AccelPublisher import IMUDriver
from Sensors.PositioningPublisher import PositioningDriver
from Sensors.LidarPublisher import LidarDriver
from Sensors.RtkGps import RtkGps
from StatePlanner.StatePlannerReceiver import StatePlannerReceiver

from Vision.Vision import VisionObject
from Vision.SimpleVision import FakeVision

# What each profile builds (contract C1). None = module left out.
#   vision: "camera" = the robot's camera (VisionObject), "fake" = FakeVision's fixed turkey
#   canine / drivetrain: "real" hardware or "sim"
#   sensors: GPS + IMU drivers (real or simulated per --gps / --imu)
#   The robot geofence (Navigation/Geofence.py, C4) runs whenever a drivetrain gives a pose.
PROFILES = {
    "full":   dict(vision="camera", canine="real", drivetrain="real", navigation=True,  planner="normal", sensors=True),
    "vision": dict(vision="camera", canine=None,   drivetrain=None,   navigation=False, planner=None,     sensors=False),
    "deter":  dict(vision="camera", canine="real", drivetrain=None,   navigation=False, planner="deter",  sensors=False),
    "sim":    dict(vision="fake",   canine="sim",  drivetrain="sim",  navigation=True,  planner="normal", sensors=True),
}


class AsyncPublisher:
    def __init__(self, name: str = ""):
        self._name        = name
        self._subscribers = []

    def subscribe(self, callback):
        self._subscribers.append(callback)

    async def publish(self, data):
        for cb in self._subscribers:
            try:
                await cb(data)
            except Exception as e:
                print(f"[{self._name}] Subscriber error: {e}")


def rx(module, name):
    """A module's receiver method, or None when the profile left the module out."""
    return None if module is None else operator.attrgetter(name)(module)


def link(publisher, *receivers):
    for receiver in receivers:
        if receiver is not None:
            publisher.subscribe(receiver)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Start the turkey robot software.")
    ap.add_argument("--profile", choices=PROFILES, default="full")
    ap.add_argument("--ui", choices=("ops", "present"), default="present",
                    help="page served on port 8000: the presentation UI (default; the only one in use "
                         "since 2026-12-03) or the retired operator UI")
    ap.add_argument("--gps", choices=("sim", "real", "rtk"), default="sim")
    ap.add_argument("--imu", choices=("sim", "real"), default=None)
    ap.add_argument("--lidar", choices=("real", "sim", "off"), default=None)
    ap.add_argument("--run-for", type=float, default=None, metavar="SECONDS")
    args = ap.parse_args(argv)
    if args.imu is None:
        args.imu = "real" if args.profile == "full" else "sim"
    if args.profile != "full" and ("real" in (args.gps, args.imu) or args.gps == "rtk"):
        ap.error("--gps real|rtk and --imu real only apply to --profile full")
    if args.lidar is None:
        args.lidar = {"full": "off", "sim": "sim"}.get(args.profile, "off")
    if args.lidar == "sim" and not PROFILES[args.profile]["drivetrain"]:
        ap.error("--lidar sim needs a drivetrain to give it a pose (full, sim)")
    if args.lidar == "real" and args.profile not in ("full", "deter"):
        ap.error("--lidar real only applies to --profile full or deter")
    return args


def servo_mode(canine, wanted):
    """The SERVOS header dot: "real" when the board drives the servos, "sim" when the profile asked
    for simulated ones, "missing" when it asked for the board and fell back (make_canine), "off" when
    the profile has no dog. 12-03: a fallback ran unnoticed because the sliders echo either way."""
    if canine is None:
        return "off"
    try:
        servos = list(canine.PoseDriver.servos.values())
    except (AttributeError, TypeError):      # a stand-in dog (tests): trust the profile
        return wanted if wanted in ("real", "sim") else "off"
    if any(not sc.servo.Simulated for sc in servos):
        # 12-08: real servos wait for a missing board (reconnect), so "missing" until it answers
        return "real" if canine.PoseDriver.ServoLink() else "missing"
    return "missing" if wanted == "real" else "sim"


def make_canine(servo_pub, canine_pub, mode):
    """
    The dog driver (servos + audio). mode "real": if the servo board (PCA9685) doesn't answer at
    startup (a loose SCL/SDA wire, the board unpowered), the servos stay real and wait for it;
    ServoDriver.link_watch connects them the moment it answers, and reconnects after any drop
    mid-run (12-08). Before 12-08 a missing board meant simulated servos for the whole run.
    The fallback below is only for a failure outside the board itself (11-17: a loose SCL wire
    made Main.py --profile deter crash at startup). Audio never needs the board.
    """
    if mode == "real":
        try:
            return CanineDriver(servo_pub, canine_pub, Simulated=False, Verbose=False)
        except Exception as e:
            print(f"[MAIN] !!! Servo board not answering on I2C ({type(e).__name__}: {e}). "
                  "Running with simulated servos: no servo motion; audio, detection and the UI still work.")
    return CanineDriver(servo_pub, canine_pub, Simulated=True, Verbose=False)


async def main(args):
    p = PROFILES[args.profile]
    if args.ui == "present":
        # No grey "candidate" boxes in the video for an audience; confirmed turkeys still drawn.
        from Vision import config as vcfg
        vcfg.SHOW_CANDIDATES = False
    print(f"[MAIN] Profile '{args.profile}': " + ", ".join(f"{k}={v}" for k, v in p.items())
          + f", gps={args.gps if p['sensors'] else None}, imu={args.imu if p['sensors'] else None}"
          + f", lidar={args.lidar}")

    # ─────────────────────────────────────────────────────────────────────────
    # ASYNC PUBLISHERS
    # ─────────────────────────────────────────────────────────────────────────

    VisionObject_Vision_pub = AsyncPublisher("VideoObject")
    VideoFeed_Vision_pub = AsyncPublisher("VideoFeed")

    Canine_UI_pub = AsyncPublisher("UI_Canine")
    Canine_StatePlanner_pub = AsyncPublisher("StatePlanner_Canine")
    Canine_Canine_pub = AsyncPublisher("Canine_Canine")

    ServoFeedback_Canine_pub = AsyncPublisher("CanineServoAngles")

    DriveCommand_Navigation_pub = AsyncPublisher("Nav_DriveCommand")
    DriveCommand_UI_pub  = AsyncPublisher("UI_DriveCommand")

    SlipFeedback_Drivetrain_pub = AsyncPublisher("DrivetrainSlip")

    RobotPose_Drivetrain_pub = AsyncPublisher("RobotPose")

    MacroState_StatePlanner = AsyncPublisher("StatePlanner_MacroState")
    MacroState_UI_pub = AsyncPublisher("UI_MacroState")

    MotionCommand_Navigation_pub = AsyncPublisher("Nav_MotionCommand")
    MotionCommand_StatePlanner_pub = AsyncPublisher("StatePlanner_MotionCommand")
    MotionCommand_UI_pub = AsyncPublisher("UI_MotionCommand")

    MPCFeedback_Navigation_pub = AsyncPublisher("Nav_MPC")

    GPS_GPSPublisher_pub = AsyncPublisher("GPS")

    Accelerometer_AccelPublisher_pub = AsyncPublisher("IMU")

    Geofence_pub = AsyncPublisher("Geofence")
    Lidar_pub = AsyncPublisher("Lidar")

    # ─────────────────────────────────────────────────────────────────────────
    # SOFTWARE MODULES (only the ones this profile lists)
    # ─────────────────────────────────────────────────────────────────────────

    if p["vision"] == "camera":
        Vision = VisionObject(VideoFeed_Vision_pub, VisionObject_Vision_pub, Simulated=False)
    else:
        Vision = FakeVision(VideoFeed_Vision_pub, VisionObject_Vision_pub)

    Canine = None
    if p["canine"]:
        Canine = make_canine(ServoFeedback_Canine_pub, Canine_Canine_pub, p["canine"])

    Drivetrain = None
    if p["drivetrain"]:
        simulated = p["drivetrain"] == "sim"
        Drivetrain = MotorDriver(RobotPose_Drivetrain_pub, SlipFeedback_Drivetrain_pub,
                                 Simulated=simulated, EncoderLogging=not simulated)

    # TrajectoryTracker starts the MPC drive loop itself (NavigationDriver.py). W26 also
    # started it from the gather below, so the loop ran twice (found by Xinyuan).
    Navigation = None
    if p["navigation"]:
        Navigation = TrajectoryTracker(DriveCommand_Navigation_pub, MotionCommand_Navigation_pub,
                                       MPCFeedback_Navigation_pub, Verbose=False)

    # Fix type until the F9P reports its own (fix / carrSoln): "sim" or the old puck's "gps".
    Fence = None
    # 12-08 (his call): no geofence on the real robot with simulated GPS. Indoors the position is
    # wheel odometry on the outdoor lot map, so the fence stopped real chases after ~4 m and
    # refused AUTO. The LiDAR guard and E-stop still apply. --gps real|rtk keeps it; so does the
    # laptop sim profile (its position is the sim's own).
    # FOR FUTURE TEAMS (12-12): no GPS is wired to the Pi. The RTK receiver (u-blox F9P) was delivered,
    # but F26 didn't install it; the reader, NTRIP corrections and fix-gated fence are written
    # (Sensors/RtkGps.py, Sensors/Ntrip.py, --gps rtk) and never run with the receiver.
    fence_off = args.profile == "full" and args.gps == "sim"
    if fence_off and Drivetrain:
        print("[MAIN] Geofence OFF: GPS is simulated (indoors); use --gps real|rtk to enforce it")
    if Drivetrain and not fence_off:
        Fence = Geofence(Geofence_pub, fix={"real": "gps", "rtk": "none"}.get(args.gps, "sim")
                         if p["sensors"] else "sim")
        if Navigation:
            n = Navigation.Map.ApplyFence(Fence)   # A* plans inside the fence only
            print(f"[MAIN] Geofence closed {n} map cells to A*")

    # The planner gates every motion command on the fence (C4): near_edge caps speed,
    # outside / unknown latch STOP, and with --gps real a fix worse than rtk_float stops too.
    StatePlanner = None
    if p["planner"] == "normal":
        StatePlanner = StatePlannerReceiver(MacroState_StatePlanner, Canine_StatePlanner_pub,
                                            MotionCommand_StatePlanner_pub, Verbose=False,
                                            geofence=Fence, gps_real=(p["sensors"] and args.gps in ("real", "rtk")))
    elif p["planner"] == "deter":
        # No fence in deter: the wheels are never built (C8).
        StatePlanner = StatePlannerReceiver(MacroState_StatePlanner, Canine_StatePlanner_pub,
                                            MotionCommand_StatePlanner_pub, Verbose=False,
                                            deter_mode=True)

    # LiDAR + the drivetrain's obstacle guard. real fails here, before anything moves, if the
    # Hokuyo doesn't answer.
    Lidar = None
    if args.lidar != "off" and Drivetrain:
        Lidar = LidarDriver(Lidar_pub, mode=args.lidar)
        Drivetrain.Proximity.enabled = True
    elif args.lidar == "real":
        # deter: no drivetrain, so the LiDAR only feeds the UI's live view. Don't fail the run.
        try:
            Lidar = LidarDriver(Lidar_pub, mode="real")
        except Exception as e:                                # noqa: BLE001
            print(f"[MAIN] !!! LiDAR not answering ({type(e).__name__}: {e}). "
                  "Running without it: the LiDAR view stays empty.")

    PositionDriver = Accelerometer = None
    if p["sensors"]:
        if args.gps == "rtk":
            # The F9P must answer, or the robot software stops here (asked for RTK, so no silent puck).
            PositionDriver = RtkGps(GPS_GPSPublisher_pub, on_fix=Fence.set_fix if Fence else None)
        else:
            PositionDriver = PositioningDriver(GPS_GPSPublisher_pub, Simulation=(args.gps == "sim"), Verbose=True)
        try:
            Accelerometer = IMUDriver(Accelerometer_AccelPublisher_pub, Simulation=(args.imu == "sim"),
                                      Log=(args.imu == "real"))
        except Exception as e:
            # No IMU: keep going. The real drivetrain turns its heading from the wheels (W1).
            print(f"[MAIN] !!! IMU not available ({type(e).__name__}: {e}). "
                  "Heading comes from the wheel encoders (less accurate in turns).")
            args.imu = "off"
            Accelerometer = IMUDriver(Accelerometer_AccelPublisher_pub, Simulation=True)

    # What each header status dot should expect: real hardware, simulated, or not running at all.
    sources = {
        "gps":        ({"rtk": "real"}.get(args.gps, args.gps) if p["sensors"] else "off"),
        "imu":        (args.imu if p["sensors"] else "off"),
        "drivetrain": (p["drivetrain"] or "off"),
        "lidar":      (args.lidar if Lidar else "off"),
        "servos":     servo_mode(Canine, p["canine"]),
    }
    UI = CDSControlServer(DriveCommand_UI_pub, Canine_UI_pub, MacroState_UI_pub, MotionCommand_UI_pub,
                          site=args.ui, sources=sources,
                          # RESET may go back to AUTO only when nothing can drive
                          resume_auto_after_estop=(p["drivetrain"] is None),
                          # the RESET DRIVE FAULT button reads the drivetrain's latch (12-09)
                          drive_fault=(lambda: getattr(Drivetrain, "fault", None)) if Drivetrain else None)

    # ─────────────────────────────────────────────────────────────────────────
    # SUBSCRIPTION PATHS (a receiver on a missing module is skipped)
    # ─────────────────────────────────────────────────────────────────────────

    """VisionObject"""
    link(VisionObject_Vision_pub,
         rx(UI, "VisionObject_Receiver"),
         rx(Navigation, "VisionObject_Receiver"),
         rx(StatePlanner, "VisionObject_Receiver"))

    """VideoFeed"""
    link(VideoFeed_Vision_pub, rx(UI, "VideoFeed_Receiver"))

    """Canine"""
    link(Canine_UI_pub, rx(Canine, "CanineDriver_Receiver"))
    link(Canine_StatePlanner_pub, rx(Canine, "CanineDriver_Receiver"),
         rx(UI, "diagnostics.CaninePose_Receiver"))
    link(Canine_Canine_pub, rx(UI, "diagnostics.CaninePose_Receiver"))

    """ServoFeedback"""
    link(ServoFeedback_Canine_pub, rx(UI, "diagnostics.CanineAngle_Receiver"))

    """DriveCommand"""
    link(DriveCommand_Navigation_pub, rx(Drivetrain, "MotorCommandReceiver"),
         rx(UI, "diagnostics.DriveCommand_Receiver"))
    link(DriveCommand_UI_pub, rx(Drivetrain, "MotorCommandReceiver"))

    """SlipFeedback"""
    link(SlipFeedback_Drivetrain_pub, rx(UI, "diagnostics.Slip_Receiver"))

    """RobotPose"""
    link(RobotPose_Drivetrain_pub,
         rx(Navigation, "RobotPose_Receiver"),
         rx(UI, "diagnostics.RobotPose_Receiver"),
         rx(Vision, "RobotPose_Receiver") if p["vision"] == "camera" else None,
         rx(StatePlanner, "RobotPose_Receiver"),
         rx(Fence, "RobotPose_Receiver"),
         rx(Lidar, "RobotPose_Receiver"))

    """LiDAR (obstacle guard + UI)"""
    link(Lidar_pub, rx(Drivetrain, "LidarReceiver"), rx(UI, "Lidar_Receiver"))

    """MacroState"""
    link(MacroState_StatePlanner, rx(UI, "diagnostics.MacroState_Receiver"))
    link(MacroState_UI_pub, rx(StatePlanner, "MacroState_Receiver"))

    """MotionCommand"""
    link(MotionCommand_UI_pub, rx(Navigation, "TrajectoryCMD_Receiver"))
    link(MotionCommand_Navigation_pub, rx(UI, "diagnostics.MotionCommand_Receiver"))
    link(MotionCommand_StatePlanner_pub, rx(Navigation, "TrajectoryCMD_Receiver"))

    """MPCFeedback"""
    link(MPCFeedback_Navigation_pub, rx(UI, "diagnostics.TrajectoryTracker_Receiver"))

    """GPS X,Y Values"""
    link(GPS_GPSPublisher_pub, rx(Drivetrain, "Drivetrain_UWBReceiver"),
         rx(UI, "diagnostics.UWB_Sensors_Receiver"))

    """Geofence (C4)"""
    link(Geofence_pub, rx(StatePlanner, "Geofence_Receiver"), rx(UI, "Geofence_Receiver"))

    """Accelerometer Theta Values"""
    link(Accelerometer_AccelPublisher_pub, rx(Drivetrain, "Drivetrain_AccelReceiver"),
         rx(UI, "diagnostics.Accelerometer_Receiver"))

    # ─────────────────────────────────────────────────────────────────────────
    # RUN
    # ─────────────────────────────────────────────────────────────────────────

    tasks = [UI.serve()]
    if Drivetrain:
        tasks.append(Drivetrain.DriveTrainDriver_Runner())
    if Canine:
        tasks += [Canine.PoseDriver.MotorPositions_Runner(), Canine.Audio._monitor(),
                  Canine.PoseDriver.Link_Runner()]   # 12-08: servo board reconnects mid-run
    if p["vision"] == "fake":
        tasks.append(Vision.VisionRunner())
    if p["sensors"]:
        tasks += [Accelerometer.Runner(), PositionDriver.Runner()]
    if Fence:
        tasks.append(Fence.Runner())
    if Lidar:
        tasks.append(Lidar.Runner())

    print("[MAIN] CDS Control Server Starting")
    running = asyncio.gather(*tasks)
    try:
        if args.run_for is None:
            await running
            return
        await asyncio.wait({running}, timeout=args.run_for)
        if running.done():
            running.result()                      # a module crashed early: raise it
        # Timed stop. Cancelling uvicorn logs a CancelledError traceback that isn't a failure.
        logging.getLogger("uvicorn.error").setLevel(logging.CRITICAL)
        running.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await running
        print(f"[MAIN] --run-for {args.run_for:g} s reached, stopped.")
    finally:
        # Every exit (timed stop, Ctrl-C, a crash): release the camera and the Hailo
        # before Python exits, or HailoRT aborts the process (exit 134).
        stop = getattr(Vision, "stop", None)
        if stop is not None:
            stop()
        # Duty 0 on every RoboClaw before exiting (drive safety gate, S2). The RoboClaws'
        # own serial timeout covers the exits that never reach this line (kill -9, power loss).
        if Drivetrain is not None:
            Drivetrain.close()
        if Lidar is not None:
            Lidar.stop()
        if isinstance(PositionDriver, RtkGps):
            PositionDriver.stop()


def _restore_ctrl_c():
    """ui-enable starts Main.py in the background with nohup/setsid, and a background job from a
    non-interactive shell starts with SIGINT ignored; Python keeps it ignored. So ui-disable's
    SIGINT did nothing, it waited 15 s and fell back to SIGTERM, and the clean shutdown below
    (camera + Hailo released, RoboClaws to duty 0) never ran (2026-12-03). Put Ctrl-C back.
    (SIGTERM is left alone: uvicorn captures and re-raises it, and ui-disable only uses it as a
    last resort.)"""
    signal.signal(signal.SIGINT, signal.default_int_handler)


if __name__ == "__main__":
    _restore_ctrl_c()
    try:
        asyncio.run(main(parse_args()))
    except KeyboardInterrupt:
        print("\n[MAIN] Shutting down.")
