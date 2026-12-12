import sys
import os
sys.path.append(os.path.dirname(__file__))
import DCMotorDriver
import numpy as np
import asyncio
import time
import csv
from datetime import datetime

from config.paths import ENCODER_LOG_DIR
from DriveTrain.ProximityGuard import ProximityGuard
import TestLog
from config import heading as hcfg


class MotorDriver:
    """
    Drivetrain manager for a 4-wheel skid-steer robot.

    Localization strategy:
        - Dead-reckoning only: [x, y, theta] integrated from encoder odometry.
        - Encoder predict step fires ONLY when driving straight
          (|v_l - v_r| / avg_speed < _straight_threshold).
          During turns, encoder slip is too high to trust -- heading comes
          exclusively from the accelerometer.
        - Heading (W1, config/heading.py): the IMU's heading CHANGES are added onto theta
          (the BNO055 runs gyro-only, so its heading is relative to where it started). If the
          IMU is missing or quiet for IMU_STALE_S, theta integrates from the wheels instead:
          omega = (v_r - v_l) / ENCODER_TRACK_M. Switching between the two never jumps theta.
          Theta starts at START_HEADING_DEG. (W26 set theta to the magnetometer heading
          directly; the motors corrupt it, and with no IMU theta never changed at all.)
        - GPS (via Drivetrain_GPSReceiver, same interface as old UWB callback):
            * First fix ever: hard-sets x, y as the true origin.
            * Subsequent fixes: soft nudge -- pulls DR position toward GPS
              by a small alpha weight (_gps_alpha). GPS is inaccurate so
              alpha is kept small to avoid jerky corrections.

    No UKF, no covariance matrix, no uncertainty accumulation.

    Drive safety gate (F26 plan task S2):
        - At startup every RoboClaw gets a serial timeout (DC_Driver, 0.5 s)
          and must read it back in (0, 1] s, or the drivetrain refuses to
          start. That stops the wheels if Main.py dies or a cable is pulled.
        - Every command is clamped to _MaxSpeedAllowed (2.5 m/s).
        - CurrentMonitor reads all four motor currents every 0.1 s. Any wheel
          above OverCurrentLimitA for OverCurrentSamples reads in a row, or
          CurrentReadFailLimit failed reads in a row, latches a drive fault:
          duty 0 on every unit and every later command ignored until Main.py
          restarts. The limit is a first guess; set it from the current log
          (current_log_*.csv) after the first wheels-down drive.
        - close() sends duty 0 to every unit; Main.py calls it on every exit.

    LiDAR obstacle guard (DriveTrain/ProximityGuard.py): when Main.py runs with a LiDAR it
    enables self.Proximity and links LidarReceiver. Every command, after the ramp and the clamp,
    then loses forward speed as an obstacle in the corridor gets closer (none inside 1 m), and
    forward motion stops if the LiDAR goes quiet. Reverse and spinning in place are never limited.

    Speed ramping:
        All motor commands pass through a ramp filter in UpdateMotorSpeeds.
        _current_speeds tracks what is actually being commanded to the hardware;
        MotorSpeeds is the target reference set by MotorCommandReceiver.

        Each tick, _current_speeds steps toward MotorSpeeds at a rate
        determined by the active ramp mode:

          - Normal accel  : ramp_rate_accel  (m/s2) -- default, gradual spin-up
          - Deceleration  : ramp_rate_decel  (m/s2) -- more aggressive, faster stop
          - Point turn    : ramp_rate_turn   (m/s2) -- slowest, protects traction
                            during in-place spins (v_l and v_r opposite signs,
                            both above point_turn_threshold)

        Both sides are stepped as a proportional unit each tick: the side
        requiring the largest step determines the rate, and the other side
        is scaled by the same factor. This preserves the left/right ratio
        throughout the ramp so the robot tracks the reference heading.

        Snap zone (both sides < snap_threshold = 1.0 m/s):
            Target is applied instantly with no ramp, except when both sides
            are also below DC_Driver.ol_zero_threshold (0.5 m/s), in which
            case DC_Driver sends an open-loop duty 0 command instead.

        Ramp mode selection per tick (priority order):
          1. Both sides below snap_threshold          -> instant snap
          2. Both target speeds zero                  -> decel rate
          3. v_l and v_r opposite signs, both above
             point_turn_threshold                     -> turn rate
          4. _current_speeds moving away from zero    -> accel rate
          5. Otherwise                                -> decel rate
    """

    # -- Localization parameters ---------------------------------------
    _straight_threshold = 0.15
    _gps_alpha          = 0.05

    # -- Timing periods (seconds) --------------------------------------
    PosePeriod          = 0.01
    ReadMotorDataPeriod = 0.05
    UpdateMotorPeriod   = 0.1
    ReadCurrentPeriod   = 0.1
    BatteryLogPeriod    = 5.0    # s between drivetrain battery reads for the D1 test log (12-12)
    SlipPublishPeriod   = 1.0   # kept for external compatibility; no-op

    # -- Safety limits -------------------------------------------------
    _MaxSpeedAllowed = 2.5   # m/s -- S2 clamp (was 8.7, the hardware max); chase is 2.0

    # -- Over-current / comms watch (S2) ----------------------------------
    # A per wheel. 30 until 12-08; 40 since (his call): skid-steer turns on the tile floor pull
    # 25-34 A on the rear right (current_log_*.csv, 12-07 and 12-08), which matches T18's own
    # turn-in-place math at the robot's real 72 lb. T18's limits (final report pp. 34, 47-48):
    # 50 A per motor design limit, 50 A fuse per driver, RoboClaw Solo 60 A. DRIVE_OVERCURRENT_A
    # overrides it, so the wheels-up test can trip it on purpose (tests/drive_safety_test.md, test D).
    OverCurrentLimitA    = float(os.environ.get("DRIVE_OVERCURRENT_A", 40.0))
    OverCurrentSamples   = 3     # consecutive reads over the limit (0.3 s at 10 Hz)
    CurrentReadFailLimit = 5     # consecutive failed reads on any unit (0.5 s)

    # -- Speed ramp parameters ----------------------------------------
    #
    # All rates are in m/s per second (m/s2).
    # The ramp runs every UpdateMotorPeriod seconds, so per-tick step:
    #   step = rate * UpdateMotorPeriod
    #
    # ramp_rate_accel : spin-up rate for normal forward/reverse driving
    # ramp_rate_decel : speed reduction / stopping (more aggressive)
    # ramp_rate_turn  : in-place spin (opposite-sign wheels, slowest)
    # point_turn_threshold : min |v| on each side to enter turn mode
    #
    # snap_threshold:
    #   If BOTH target speeds are below this, ramp is bypassed and the
    #   target is applied instantly. Matches DC_Driver.snap_threshold.
    #   Below DC_Driver.ol_zero_threshold (0.5), DC_Driver sends OL duty 0.
    #
    ramp_rate_accel      = 5.0   # m/s2
    ramp_rate_decel      = 10.0   # m/s2
    ramp_rate_turn       = 1.0   # m/s2
    point_turn_threshold = 0.1   # m/s
    snap_threshold       = 1.0   # m/s -- must match DC_Driver.snap_threshold

    # -- Wheel geometry ------------------------------------------------
    WheelBase = 0.6   # metres between left and right contact patches

    # -- Simulation parameters ----------------------------------------
    _sim_omega_scale = 0.5

    def __init__(self, PosePublisher, SlipPublisher, Simulated=False, Verbose=False, EncoderLogging=False):
        self.PosePublisher  = PosePublisher
        self.SlipPublisher  = SlipPublisher   # kept for API compatibility; unused internally
        self.SimulatedData  = Simulated
        self.Verbose        = Verbose
        self.EncoderLogging = EncoderLogging

        # -- Dead-reckoning state -------------------------------------
        self._dr_state    = np.array([15.0, 75.0, np.radians(hcfg.START_HEADING_DEG)], dtype=np.float64)
        self._imu_last    = None      # last IMU heading (rad), for deltas
        self._imu_t       = None      # when it arrived (time.monotonic)
        self.heading_source = "none"  # "imu" | "encoder" | "none" (sim drivetrain integrates itself)
        self._gps_initialised = False

        # -- Runtime state --------------------------------------------
        self.MotorSpeeds     = np.array([0.0, 0.0], dtype=np.float64)  # target reference
        self._current_speeds = np.array([0.0, 0.0], dtype=np.float64)  # ramped command
        # Per-wheel test mode (UI wheel sliders, 12-03): targets [fl, fr, rl, rr] in m/s, or None
        # when the normal left/right path is in charge. Same ramp, clamp, LiDAR guard and fault.
        self.WheelTargets    = None
        self._wheel_current  = np.zeros(4, dtype=np.float64)
        self.running         = True
        self.UI_lock         = False
        self.fault           = None    # reason string once a drive fault latches (S2)
        self.Proximity       = ProximityGuard(enabled=False)   # Main.py enables it with a LiDAR
        self._lidar_log      = TestLog.get("lidar", [
            "clear_m", "clear_bearing_deg", "front_m", "raw_nearest_m", "raw_bearing_deg", "guard",
            "mode", "cmd_v_l", "cmd_v_r"])
        self._guard_state    = None
        self._over_count     = [0, 0, 0, 0]
        self._fail_count     = [0, 0, 0, 0]
        self._current_log    = None
        self._current_writer = None
        self._state_lock     = asyncio.Lock()

        # -- Encoder logger setup -------------------------------------
        self._log_file   = None
        self._log_writer = None
        if self.EncoderLogging and not self.SimulatedData:
            log_filename = datetime.now().strftime(
                str(ENCODER_LOG_DIR / "encoder_log_%Y%m%d_%H%M%S.csv")
            )
            self._log_file   = open(log_filename, "w", newline="")
            self._log_writer = csv.writer(self._log_file)
            self._log_writer.writerow([
                "timestamp",
                "v_l_ms", "v_r_ms", "v_avg_ms",
                "is_straight",
                "dr_x", "dr_y", "dr_theta_deg",
            ])
            self._log_file.flush()
            print(f"[LOG  ] Encoder logging enabled -> {log_filename}")

        if not Simulated:
            self.DCDriver = DCMotorDriver.DC_Driver()
            self._require_serial_timeout()
            if self.EncoderLogging:
                name = datetime.now().strftime(
                    str(ENCODER_LOG_DIR / "current_log_%Y%m%d_%H%M%S.csv"))
                self._current_log    = open(name, "w", newline="")
                self._current_writer = csv.writer(self._current_log)
                self._current_writer.writerow(["t_s", "fl_A", "fr_A", "rl_A", "rr_A"])
                print(f"[LOG  ] Motor current logging -> {name}")

    # ------------------------------------------------------------------
    # Drive safety gate (S2)
    # ------------------------------------------------------------------
    def _require_serial_timeout(self) -> None:
        """Set the RoboClaw serial timeouts and refuse to run unless all four confirm."""
        got = self.DCDriver.ConfigureSerialTimeout()
        limit = self.DCDriver.serial_timeout_max_s
        bad = {k: v for k, v in got.items() if v is None or not (0 < v <= limit)}
        if bad:
            self.DCDriver.StopAll()
            raise RuntimeError(
                f"[SAFETY] RoboClaw serial timeout not confirmed on {bad} (need 0 < t <= {limit} s). "
                "Drivetrain refused to start. Set Serial Timeout in Motion Studio if a unit "
                "won't take it over packet serial.")
        print(f"[SAFETY] RoboClaw serial timeouts confirmed: {got}")

    def trip(self, reason: str) -> None:
        """Latch a drive fault: zero every command and stop all four units."""
        if self.fault is None:
            self.fault = reason
            print(f"[SAFETY] DRIVE FAULT: {reason}. Wheels stopped; RESET DRIVE FAULT on the UI "
                  f"(or restart Main.py) to clear.")
        self.MotorSpeeds     = np.array([0.0, 0.0], dtype=np.float64)
        self._current_speeds = np.array([0.0, 0.0], dtype=np.float64)
        self.WheelTargets    = None
        self._wheel_current  = np.zeros(4, dtype=np.float64)
        if not self.SimulatedData:
            self.DCDriver.StopAll()

    def clear_fault(self) -> None:
        """Clear a latched drive fault (12-09, his ask: the UI's RESET DRIVE FAULT button, so a trip
        no longer needs a Main.py restart). The wheels stay at zero until the next drive command,
        so AUTO or MANUAL carries on from whatever it sends next. The counters start over, so a
        fault that's still there trips again after OverCurrentSamples reads (0.3 s)."""
        if self.fault is None:
            return
        print(f"[SAFETY] Drive fault cleared from the UI (was: {self.fault})")
        self.fault = None
        self._over_count = [0, 0, 0, 0]
        self._fail_count = [0, 0, 0, 0]
        self.MotorSpeeds = np.array([0.0, 0.0], dtype=np.float64)
        self._current_speeds = np.array([0.0, 0.0], dtype=np.float64)

    def check_currents(self, currents) -> None:
        """One monitor tick: [fl, fr, rl, rr] in A, None for a failed read."""
        names = ("front-left", "front-right", "rear-left", "rear-right")
        for i, amps in enumerate(currents):
            if amps is None:
                self._fail_count[i] += 1
                self._over_count[i] = 0
                if self._fail_count[i] >= self.CurrentReadFailLimit:
                    self.trip(f"{names[i]} RoboClaw not answering ({self._fail_count[i]} reads)")
                continue
            self._fail_count[i] = 0
            if abs(amps) > self.OverCurrentLimitA:
                self._over_count[i] += 1
                if self._over_count[i] >= self.OverCurrentSamples:
                    self.trip(f"{names[i]} over-current {amps:.1f} A "
                              f"(limit {self.OverCurrentLimitA:g} A)")
            else:
                self._over_count[i] = 0

    async def CurrentMonitor(self):
        if self.SimulatedData:
            return
        t0 = time.time()
        t_batt = 0.0
        batt_log = TestLog.get("battery", ["fl_V", "fr_V", "rl_V", "rr_V"])
        while self.running:
            if time.time() - t_batt >= self.BatteryLogPeriod:      # D1 test log (12-12)
                t_batt = time.time()
                try:
                    volts = self.DCDriver.ReadBatteryVoltage()
                    batt_log.row(*["" if v is None else f"{v:.1f}" for v in volts])
                except Exception as e:                        # noqa: BLE001 -- a log must never stop the drive
                    print(f"[LOG  ] battery read failed: {e}")
            currents = self.DCDriver.ReadMotorCurrent()
            if self._current_writer is not None:
                self._current_writer.writerow(
                    [f"{time.time() - t0:.2f}"] + ["" if a is None else f"{a:.2f}" for a in currents])
            self.check_currents(currents)
            await asyncio.sleep(self.ReadCurrentPeriod)

    # ------------------------------------------------------------------
    # Angle utility
    # ------------------------------------------------------------------
    @staticmethod
    def _wrap(a: float) -> float:
        """Wrap angle to (-pi, pi]."""
        return float(np.arctan2(np.sin(a), np.cos(a)))

    def _log_row(self, v_l: float, v_r: float, going_straight: bool, state: np.ndarray) -> None:
        if not self.EncoderLogging or self._log_writer is None:
            return
        now   = datetime.now()
        ts    = now.strftime("%d %H:%M:%S.") + f"{now.microsecond // 1000:03d}"
        v_avg = (abs(v_l) + abs(v_r)) / 2.0
        self._log_writer.writerow([
            ts,
            f"{v_l:.4f}", f"{v_r:.4f}", f"{v_avg:.4f}",
            going_straight,
            f"{state[0]:.4f}", f"{state[1]:.4f}", f"{np.degrees(state[2]):.2f}",
        ])
        self._log_file.flush()

    def close(self) -> None:
        self.running = False
        if not self.SimulatedData and hasattr(self, "DCDriver"):
            failed = self.DCDriver.StopAll()
            print("[SAFETY] Drivetrain stopped on exit" + (f" (no answer: {failed})" if failed else ""))
        if self._current_log is not None:
            self._current_log.close()
            self._current_log = self._current_writer = None
        if self._log_file is not None:
            self._log_file.flush()
            self._log_file.close()
            self._log_file   = None
            self._log_writer = None
            print("[LOG  ] Encoder log closed.")

    # ------------------------------------------------------------------
    # Dead-reckoning integrator
    # ------------------------------------------------------------------
    def _dr_predict(self, v_l: float, v_r: float, dt: float) -> None:
        x, y, th = self._dr_state
        v = (v_l + v_r) / 2.0
        self._dr_state[0] = x + v * np.cos(th) * dt
        self._dr_state[1] = y - v * np.sin(th) * dt
        if self.SimulatedData:
            omega = (v_r - v_l) / self.WheelBase
            self._dr_state[2] = self._wrap(th + omega * self._sim_omega_scale * dt)

    @staticmethod
    def _is_driving_straight(v_l: float, v_r: float, threshold: float) -> bool:
        avg = (abs(v_l) + abs(v_r)) / 2.0
        if avg < 1e-4:
            return True
        return abs(v_l - v_r) / avg < threshold

    # ------------------------------------------------------------------
    # Speed ramp helper
    # ------------------------------------------------------------------
    def _ramp_speeds(self, current: np.ndarray, target: np.ndarray, dt: float) -> np.ndarray:
        """
        Step _current_speeds toward target by one ramp tick.

        Snap zone (checked first):
            If both target speeds are below snap_threshold in magnitude,
            bypass the ramp entirely and apply the target instantly.
            This covers:
              - Both < ol_zero_threshold (0.5): DC_Driver will send OL duty 0
              - Both < snap_threshold (1.0):    DC_Driver sends CL cmd 35 instantly

        Ramp mode selection:
            1. Both targets zero or decelerating  -> decel rate
            2. Point turn (opposite signs, both   -> turn rate
               above point_turn_threshold)
            3. Any side accelerating              -> accel rate
            4. Otherwise                          -> decel rate

        Proportional stepping:
            Both sides scaled by the same factor each tick so the
            left/right ratio is always preserved during ramp.
        """
        t_l, t_r = target[0], target[1]
        c_l, c_r = current[0], current[1]

        # -- Snap zone -------------------------------------------------
        if abs(t_l) < self.snap_threshold and abs(t_r) < self.snap_threshold:
            return target.copy()

        # -- Select ramp rate ------------------------------------------
        both_zero    = (t_l == 0.0 and t_r == 0.0)
        point_turn   = (
            t_l * t_r < 0
            and abs(t_l) >= self.point_turn_threshold
            and abs(t_r) >= self.point_turn_threshold
        )
        accelerating = (
            abs(c_l) < abs(t_l) - 1e-6
            or abs(c_r) < abs(t_r) - 1e-6
        )

        if both_zero or not accelerating:
            rate = self.ramp_rate_decel
        elif point_turn:
            rate = self.ramp_rate_turn
        else:
            rate = self.ramp_rate_accel

        max_step = rate * dt

        # -- Proportional step -----------------------------------------
        delta         = target - current
        max_delta_mag = np.max(np.abs(delta))

        if max_delta_mag < 1e-9:
            return target.copy()

        if max_delta_mag <= max_step:
            return target.copy()
        else:
            scale = max_step / max_delta_mag
            return current + delta * scale

    # ------------------------------------------------------------------
    # Robot State Publisher
    # ------------------------------------------------------------------
    async def RobotPosePublisher(self):
        while self.running:
            async with self._state_lock:
                state = self._dr_state.copy()
            await self.PosePublisher.publish(state)
            if self.Verbose:
                print(f"[DR  ] state: x={state[0]:.3f}  y={state[1]:.3f}  "
                      f"th={np.degrees(state[2]):.1f}deg")
            await asyncio.sleep(self.PosePeriod)

    # ------------------------------------------------------------------
    # Receiver Functions
    # ------------------------------------------------------------------
    async def Drivetrain_GPSReceiver(self, data):
        """[x, y] (old puck: alpha _gps_alpha) or [x, y, alpha] (RTK: alpha by fix, config/gps.py)."""
        gps = np.array(data, dtype=np.float64)
        gps_x, gps_y = gps[0], gps[1]
        alpha = float(gps[2]) if gps.size > 2 else self._gps_alpha

        async with self._state_lock:
            if not self._gps_initialised:
                self._dr_state[0] = gps_x
                self._dr_state[1] = gps_y
                self._gps_initialised = True
                if self.Verbose:
                    print(f"[GPS ] First fix -- origin set: x={gps_x:.3f}  y={gps_y:.3f}")
            else:
                self._dr_state[0] += alpha * (gps_x - self._dr_state[0])
                self._dr_state[1] += alpha * (gps_y - self._dr_state[1])
                if self.Verbose:
                    print(f"[GPS ] Nudge: gps=({gps_x:.3f}, {gps_y:.3f})  "
                          f"dr=({self._dr_state[0]:.3f}, {self._dr_state[1]:.3f})")

    async def Drivetrain_UWBReceiver(self, data):
        """Alias for Drivetrain_GPSReceiver -- routes old UWB callback to GPS logic."""
        await self.Drivetrain_GPSReceiver(data)

    async def Drivetrain_AccelReceiver(self, data):
        """IMU heading (rad, + = CCW). Its change since the last reading turns theta (W1)."""
        theta_imu = float(np.squeeze(data))
        async with self._state_lock:
            self._apply_imu_heading(theta_imu, time.monotonic())
        if self.Verbose:
            print(f"[IMU ] heading {np.degrees(theta_imu):.1f}deg -> "
                  f"theta {np.degrees(self._dr_state[2]):.1f}deg")

    def _apply_imu_heading(self, theta_imu: float, now: float) -> None:
        if self._imu_last is not None and self._imu_t is not None and now - self._imu_t <= hcfg.IMU_STALE_S:
            self._dr_state[2] = self._wrap(self._dr_state[2] + self._wrap(theta_imu - self._imu_last))
        self._imu_last, self._imu_t = theta_imu, now
        self._set_heading_source("imu")

    def imu_fresh(self, now: float) -> bool:
        return self._imu_t is not None and now - self._imu_t <= hcfg.IMU_STALE_S

    def _encoder_heading(self, v_l: float, v_r: float, dt: float, now: float) -> None:
        """While the IMU is missing or quiet, turn theta from the wheel speed difference."""
        if self.imu_fresh(now):
            return
        omega = (v_r - v_l) / hcfg.ENCODER_TRACK_M
        self._dr_state[2] = self._wrap(self._dr_state[2] + omega * dt)
        self._set_heading_source("encoder")

    def _set_heading_source(self, src: str) -> None:
        if src != self.heading_source:
            if not self.SimulatedData:
                print(f"[HEADING] source: {src}"
                      + (" (IMU missing or quiet; wheels give heading)" if src == "encoder" else ""))
            self.heading_source = src

    async def ReadMotorPosition(self):
        if self.SimulatedData:
            return

        last_time = time.time()
        while self.running:
            now       = time.time()
            dt        = now - last_time
            last_time = now

            v_l, v_r = self.DCDriver.AverageLinearSpeed()
            if v_l is None or v_r is None:
                await asyncio.sleep(self.ReadMotorDataPeriod)
                continue

            going_straight = self._is_driving_straight(v_l, v_r, self._straight_threshold)

            async with self._state_lock:
                self._encoder_heading(v_l, v_r, dt, time.monotonic())
                if going_straight:
                    self._dr_predict(v_l, v_r, dt)
                state = self._dr_state.copy()

            self._log_row(v_l, v_r, going_straight, state)

            if self.Verbose:
                tag = "STRAIGHT" if going_straight else "TURNING "
                print(f"[ENC ] {tag} -- v_l={v_l:.3f}  v_r={v_r:.3f}  dt={dt*1e3:.1f}ms")

            await asyncio.sleep(self.ReadMotorDataPeriod)

    # ------------------------------------------------------------------
    # Motor Speed Updates
    # ------------------------------------------------------------------
    def _wheel_command(self, cmd_id, wheels) -> None:
        """UI wheel sliders: {"Id": "UI", "Wheels": [fl, fr, rl, rr]} in m/s. UI only."""
        if cmd_id != "UI":
            print(f"DriveTrainDriver: per-wheel commands are UI-only (got Id '{cmd_id}')")
            return
        try:
            w = np.asarray(wheels, dtype=np.float64).reshape(4)
        except (TypeError, ValueError):
            print(f"DriveTrainDriver: bad Wheels {wheels!r}")
            return
        if not np.all(np.isfinite(w)):
            print(f"DriveTrainDriver: non-finite Wheels {wheels!r} ignored")
            return
        if self.fault is not None:
            if np.any(w != 0.0):
                print(f"[SAFETY] Wheel command ignored, fault latched: {self.fault}")
            return
        self.UI_lock = True
        if self.WheelTargets is None:
            if not np.any(w != 0.0):
                return
            # take over from the left/right path at the speeds the wheels have right now
            l, r = self._current_speeds
            self._wheel_current = np.array([l, r, l, r], dtype=np.float64)
            self.MotorSpeeds = np.array([0.0, 0.0], dtype=np.float64)
        self.WheelTargets = np.clip(w, -self._MaxSpeedAllowed, self._MaxSpeedAllowed)

    def _wheel_tick(self, dt: float) -> np.ndarray:
        """Per-wheel ramp (accel / decel rates as the left/right path), clamp, LiDAR guard per axle."""
        cur, tgt = self._wheel_current, self.WheelTargets
        for i in range(4):
            slowing = abs(tgt[i]) < abs(cur[i]) or tgt[i] * cur[i] < 0
            step = (self.ramp_rate_decel if slowing else self.ramp_rate_accel) * dt
            d = tgt[i] - cur[i]
            cur[i] = tgt[i] if abs(d) <= step else cur[i] + step * np.sign(d)
        safe = np.clip(cur, -self._MaxSpeedAllowed, self._MaxSpeedAllowed)
        if self.UI_lock:
            # MANUAL (12-07, his call: full control in manual): the LiDAR guard doesn't hold the
            # operator's wheels. E-stop, the 2.5 m/s clamp and the over-current trip still apply.
            out = safe.copy()
        else:
            front = self.Proximity.limit(safe[[0, 1]])
            rear = self.Proximity.limit(safe[[2, 3]])
            out = np.array([front[0], front[1], rear[0], rear[1]], dtype=np.float64)
        if not np.allclose(out, safe):
            self._wheel_current = out.copy()
        if not np.any(tgt != 0.0) and np.all(np.abs(self._wheel_current) < 1e-3):
            self.WheelTargets = None                   # back to the left/right path, stopped
            self._wheel_current = np.zeros(4, dtype=np.float64)
            self._current_speeds = np.array([0.0, 0.0], dtype=np.float64)
        return out

    def command_tick(self, dt: float) -> np.ndarray:
        """
        One control tick: fault -> zero; ramp toward MotorSpeeds; clamp to _MaxSpeedAllowed;
        then the LiDAR guard. Returns the [v_l, v_r] the wheels get this tick.
        """
        if self.fault is not None:
            target = np.array([0.0, 0.0], dtype=np.float64)
            self.MotorSpeeds = target.copy()
            self._current_speeds = target.copy()
            self.WheelTargets = None
            self._wheel_current = np.zeros(4, dtype=np.float64)
        elif self.WheelTargets is not None:
            return self._wheel_tick(dt)              # [fl, fr, rl, rr]
        else:
            target = self.MotorSpeeds.copy()

        self._current_speeds = self._ramp_speeds(self._current_speeds, target, dt)

        safe_speeds = np.clip(
            self._current_speeds,
            -self._MaxSpeedAllowed,
            self._MaxSpeedAllowed,
        )

        # MANUAL (UI_lock): no LiDAR guard on the operator's commands (12-07); AUTO keeps it.
        guarded = safe_speeds if self.UI_lock else self.Proximity.limit(safe_speeds)
        if not np.allclose(guarded, safe_speeds):
            self._current_speeds = guarded.copy()       # ramp back up from what was really sent
        if self.Proximity.state != self._guard_state:
            if self.Proximity.enabled:
                f, c, b = self.Proximity.front_m, self.Proximity.clear_m, self.Proximity.clear_bearing
                print(f"[LIDAR GUARD] {self.Proximity.state}"
                      + ("" if c is None else f" (nearest {c:.2f} m from the body"
                         + ("" if b is None else f" at {b:+.0f} deg") + ")")
                      + ("" if f is None else f" (front clearance {f:.2f} m)"))
            self._guard_state = self.Proximity.state
        return guarded

    async def LidarReceiver(self, data):
        """LiDAR summaries (Sensors/LidarPublisher.py) feed the obstacle guard."""
        self.Proximity.update(data)
        # S1/F6 test log (12-12): one row per scan. clear_m = nearest point to the body box, any
        # angle (the 1 m stop); front_m = nearest in the lane ahead; raw = straight from the sensor.
        # guard = the guard's state at the last drive tick; cmd_v_* = what the wheels were last sent
        # (measured wheel speeds are in the encoder log).
        self._lidar_log.row(data.get("Clear_m"), data.get("ClearBearing_deg"), data.get("Front_m"),
                            data.get("NearestRaw_m"), data.get("NearestRawBearing_deg"),
                            self.Proximity.state, "manual" if self.UI_lock else "auto",
                            f"{self._current_speeds[0]:.3f}", f"{self._current_speeds[1]:.3f}")

    async def UpdateMotorSpeeds(self):
        """
        Ramp _current_speeds toward MotorSpeeds and send to hardware each tick.

        _ramp_speeds handles snap (< snap_threshold instant) and ramp selection.
        DC_Driver.UpdateMotorSpeeds handles the OL duty 0 zone (< ol_zero_threshold).
        """
        last_time = time.time()
        while self.running:
            now       = time.time()
            dt        = now - last_time
            last_time = now

            safe_speeds = self.command_tick(dt)

            if len(safe_speeds) == 4:                      # wheel test: [fl, fr, rl, rr]
                side = [(safe_speeds[0] + safe_speeds[2]) / 2.0, (safe_speeds[1] + safe_speeds[3]) / 2.0]
            else:
                side = safe_speeds
            if self.SimulatedData:
                async with self._state_lock:
                    self._dr_predict(side[0], side[1], self.UpdateMotorPeriod)
            elif len(safe_speeds) == 4:
                self.DCDriver.UpdateWheelSpeeds(safe_speeds)
            else:
                self.DCDriver.UpdateMotorSpeeds(safe_speeds)

            if self.Verbose:
                tgt = self.MotorSpeeds
                cur = self._current_speeds
                print(f"[RAMP] target=({tgt[0]:.3f}, {tgt[1]:.3f})  "
                      f"cmd=({cur[0]:.3f}, {cur[1]:.3f})")

            await asyncio.sleep(self.UpdateMotorPeriod)

    # ------------------------------------------------------------------
    # Main runner
    # ------------------------------------------------------------------
    async def DriveTrainDriver_Runner(self):
        await asyncio.gather(
            self.RobotPosePublisher(),
            self.ReadMotorPosition(),
            self.UpdateMotorSpeeds(),
            self.CurrentMonitor(),
            self.SlipPublisherBroadcast(),
        )

    async def SlipPublisherBroadcast(self):
        """
        No-op stub kept for external API compatibility.
        Slip detection and stall monitoring handled by RoboClaw firmware.
        """
        while self.running:
            await asyncio.sleep(self.SlipPublishPeriod)

    # ------------------------------------------------------------------
    # Motor Command Receiver
    # ------------------------------------------------------------------
    async def MotorCommandReceiver(self, data):
        try:
            cmd_id = data["Id"]
        except KeyError:
            print(f"DriveTrainDriver: 'Id' key missing in {data}")
            return
        if cmd_id == "UnlockUI":
            self.UI_lock = False
            return
        if cmd_id == "ResetFault":                   # the UI's RESET DRIVE FAULT button (12-09)
            self.clear_fault()
            return
        if "Wheels" in data:
            self._wheel_command(cmd_id, data["Wheels"])
            return
        try:
            cmd_data = data["Cmd"]
        except KeyError:
            print(f"DriveTrainDriver: 'Cmd' key missing in {data}")
            return
        if self.fault is not None and cmd_id in ("UI", "System"):
            if np.any(np.asarray(cmd_data, dtype=np.float64) != 0.0):
                print(f"[SAFETY] Drive command ignored, fault latched: {self.fault}")
            return
        if self.WheelTargets is not None:
            # A wheel test is running: any left/right command (the E-stop's zero included) stops
            # the wheels; a non-zero one isn't applied until the wheels are back at zero.
            self.WheelTargets = np.zeros(4, dtype=np.float64)
            self.MotorSpeeds = np.array([0.0, 0.0], dtype=np.float64)
            if cmd_id == "UI":
                self.UI_lock = True
            return
        if cmd_id == "UI":
            self.UI_lock = True
            self.MotorSpeeds = np.array(cmd_data, dtype=np.float64)
        elif cmd_id == "System":
            if not self.UI_lock:
                self.MotorSpeeds = np.array(cmd_data, dtype=np.float64)
        else:
            print(f"DriveTrainDriver: Invalid cmd_id '{cmd_id}' in {data}")