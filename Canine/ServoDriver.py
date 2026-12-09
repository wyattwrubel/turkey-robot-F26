import asyncio
import math
import time

# ── The servo board link (12-08, his ask: "make the servos reconnect mid-UI if they drop out") ──
# One PCA9685 drives all five servos, so the link lives here, shared. The board has dropped off
# I2C four times (12-03, 12-05, 12-07, 12-08), each time from a jumper on the header shifting.
# Before this, a board missing at startup meant simulated servos for the whole run, and a board
# lost mid-run made every write raise (killing an Oscillate/Random task for good).
# Now: a lost board just means _kit is None. Commands still update each servo's target angle.
# link_watch() checks the board every LINK_CHECK_S: while it's lost it tries to reconnect; once
# it's back it sets the board up again and sends every servo to its last commanded angle.
# It also catches a board that lost power for a moment and came back reset (asleep, default
# prescale), which answers I2C but drives nothing.
_kit = None          # ServoKit while the board answers; None while it's lost
_bus = None          # the I2C bus object, made once
_servos = []         # every real (not simulated) Servo, so a reconnect can restore them
_prescale = None     # the board's prescale (50 Hz) as read right after a (re)connect
_lost = None         # why the link is down (None = up, or never tried); printed once per drop

# I2C retries (2026-12-03). On the robot, the first few transfers to the servo board after the
# bus has been idle fail (kernel: "i2c_designware ... lost arbitration"), then work once the bus
# is busy; transfers to the UPS HAT (E) at 0x2D on the same bus never fail. Without retries,
# ServoKit's very first transfer (its probe) failed on every start, so Main.py fell back to
# simulated servos, and the first slider move after a pause would be dropped. A failed transfer
# lost arbitration before the board acknowledged, so repeating it is safe.
I2C_ATTEMPTS = 10
I2C_RETRY_S = 0.02
LINK_CHECK_S = 1.0          # link_watch period
RECONNECT_ATTEMPTS = 5      # per reconnect try while the board is lost: <= ~0.1 s of blocking a second
MODE1_SLEEP = 0x10          # PCA9685 MODE1 bit: oscillator off, outputs dead (its power-on state)


def _i2c_retry(action, errors=(OSError,), attempts=None):
    """Run action(); on an I2C error, wait I2C_RETRY_S and try again, up to `attempts` times
    (default I2C_ATTEMPTS). Returns (result, attempts used). Re-raises the last error."""
    attempts = attempts or I2C_ATTEMPTS
    for attempt in range(1, attempts + 1):
        try:
            return action(), attempt
        except errors:
            if attempt == attempts:
                raise
            time.sleep(I2C_RETRY_S)


def _get_kit(attempts=None):
    global _kit, _bus, _prescale
    if _kit is None:
        import board
        import busio
        from adafruit_servokit import ServoKit
        if _bus is None:
            _bus = busio.I2C(board.SCL, board.SDA)
        bus = _bus
        # ServoKit's probe raises ValueError("No I2C device at address") when its transfer fails.
        # Its constructor resets the board and sets 50 Hz, so it also revives a board that reset.
        kit, tries = _i2c_retry(lambda: ServoKit(channels=16, i2c=bus), errors=(OSError, ValueError),
                                attempts=attempts)
        _prescale, _ = _i2c_retry(lambda: kit._pca.prescale_reg, attempts=attempts)
        _kit = kit
        print(f"[SERVO] Servo board (PCA9685) answered" + (f" on try {tries}" if tries > 1 else ""))
    return _kit


def link_up():
    """True while the servo board answers (only meaningful when real servos exist)."""
    return _kit is not None


def _lose(err):
    """Mark the board lost. Prints once per drop, not on every failed retry."""
    global _kit, _lost
    if _lost is None:
        print(f"[SERVO] !!! Servo board not answering ({type(err).__name__}: {err}). Servos move "
              f"nothing until it's back; reconnecting every {LINK_CHECK_S:g} s.")
    _kit = None
    _lost = f"{type(err).__name__}: {err}"


def reconnect(attempts=RECONNECT_ATTEMPTS):
    """Try to bring the board back: set it up, then send every servo to its last commanded angle.
    Returns True when the board is up."""
    global _kit, _lost
    _kit = None
    try:
        _get_kit(attempts=attempts)
        for s in _servos:
            s._setup()
            s._write()
    except Exception as e:                  # noqa: BLE001 -- any failure just means "still lost"
        _lose(e)
        return False
    if _lost is not None:
        print(f"[SERVO] Servo board back: {len(_servos)} servos sent to their last angles")
    _lost = None
    return True


def check_link():
    """One link_watch tick. Lost: try to reconnect. Up: read MODE1 and the prescale; a board that
    lost power and came back is asleep with the default prescale, so set it up again."""
    if not _servos:
        return
    if _kit is None:
        reconnect()
        return
    kit = _kit
    try:
        mode1, _ = _i2c_retry(lambda: kit._pca.mode1_reg)
        prescale, _ = _i2c_retry(lambda: kit._pca.prescale_reg)
    except Exception as e:                  # noqa: BLE001
        _lose(e)
        return
    if mode1 & MODE1_SLEEP or prescale != _prescale:
        global _lost
        print(f"[SERVO] !!! Servo board reset itself (MODE1 0x{mode1:02x}, prescale 0x{prescale:02x}, "
              f"expected 0x{_prescale:02x}); setting it up again")
        _lost = "board reset"
        reconnect(attempts=I2C_ATTEMPTS)


async def link_watch():
    """Runs for the whole session when real servos exist (PoseDriver.Link_Runner)."""
    while True:
        await asyncio.sleep(LINK_CHECK_S)
        check_link()


class Servo:

    # ------------------------------------------------------------------
    # Leg Specifications
    # ------------------------------------------------------------------
    Leg_Motor_Max_Angle = 135
    Leg_Motor_Min_Angle = -135
    Leg_Motor_Max_Pulse = 2500
    Leg_Motor_Min_Pulse = 500

    # Command limits = the safe envelope every source is clamped to (UI sliders, poses, planner).
    # Legs were +-180 here, so a UI slider could send a leg to the motor's end stop (+-135) and
    # past the leg's mechanical range: on 11-17 Rear Right at -135 stalled and the servo rail
    # sagged until no servo responded. W26's poses never go past +-40 (PoseDriver), and W26's
    # original slider range was +-45. Narrowed to +-38 on 2026-12-03 at Wyatt's call, for margin
    # after the 11-17 stall killed the servo pack. Widen only after measuring each leg's real
    # mechanical range on the robot. UI sliders mirror these (script.js SERVO_DEFS);
    # tests/check_ui.py fails if the two drift apart or a pose exceeds them.
    Max_Leg_Command = 38
    Min_Leg_Command = -38
    # Per-leg (min, max) in slider degrees, measured by eye on the robot by Wyatt on 2026-12-08:
    # past these the legs slow down, i.e. they start to load the servo pack. Any leg missing here
    # gets the +-38 above. Poses that ask for more are clamped (SetAngle).
    Leg_Command_Limits = {
        "FrontRight": (-30, 25),
        "RearLeft": (0, 38),
        "RearRight": (-10, 20),
    }
    # Switched off for the Expo, his call 2026-12-08 (its wiring is unreliable): the channel gets no
    # pulses at all (servo limp) and every command to it is ignored. Its UI slider stays, inert.
    Disabled_Servos = {"FrontLeft"}

    # ------------------------------------------------------------------
    # Head Specifications
    # ------------------------------------------------------------------
    Head_Motor_Max_Angle = 74
    Head_Motor_Min_Angle = -74
    Head_Motor_Max_Pulse = 2350
    Head_Motor_Min_Pulse = 850
    Max_Head_Command = 60
    Min_Head_Command = -60

    Name = None
    Current_Angle = None
    Channel_Pin = None
    Verbose = False

    def __init__(self, Name, ServoType, Channel_Pin, Offset, IsFlipped, Simulated, Verbose=False):
        self.Name = Name
        self.Channel_Pin = Channel_Pin
        self.Current_Angle = 0
        self.Verbose = Verbose
        self.IsFlipped = IsFlipped
        self.Offset = Offset
        self.Simulated = Simulated
        self.Disabled = Name in self.Disabled_Servos

        if ServoType == "Leg":
            self.Motor_Max_Angle = self.Leg_Motor_Max_Angle
            self.Motor_Min_Angle = self.Leg_Motor_Min_Angle
            self.Motor_Max_Pulse = self.Leg_Motor_Max_Pulse
            self.Motor_Min_Pulse = self.Leg_Motor_Min_Pulse
            self.Min_Command_Angle, self.Max_Command_Angle = self.Leg_Command_Limits.get(
                Name, (self.Min_Leg_Command, self.Max_Leg_Command))
        elif ServoType == "Head":
            self.Motor_Max_Angle = self.Head_Motor_Max_Angle
            self.Motor_Min_Angle = self.Head_Motor_Min_Angle
            self.Motor_Max_Pulse = self.Head_Motor_Max_Pulse
            self.Motor_Min_Pulse = self.Head_Motor_Min_Pulse
            self.Max_Command_Angle = self.Max_Head_Command
            self.Min_Command_Angle = self.Min_Head_Command
        else:
            print("ServoDriver: Invalid 'ServoType' Received", ServoType)
            return

        if not self.Simulated:
            # 12-08: a board missing at startup no longer raises (which meant simulated servos for
            # the whole run). The servo stays real and link_watch connects it when the board answers.
            _servos.append(self)
            if _lost is None:
                try:
                    _get_kit()
                    self._setup()
                except Exception as e:      # noqa: BLE001 -- any failure: board lost, retry later
                    _lose(e)

        self.SetAngle(0)

    def _setup(self):
        """Pulse range and travel for this channel. Needed again after every (re)connect, because a
        new ServoKit makes new channel objects. The first access reads the board's frequency."""
        kit = _kit
        _i2c_retry(lambda: kit.servo[self.Channel_Pin].set_pulse_width_range(
            self.Motor_Min_Pulse, self.Motor_Max_Pulse))
        kit.servo[self.Channel_Pin].actuation_range = self.Motor_Max_Angle - self.Motor_Min_Angle

    def _write(self):
        """Send Current_Angle to the board (raises on I2C failure; callers decide)."""
        if self.Disabled:   # no pulses: off, not held at an angle
            kit = _kit
            _i2c_retry(lambda: setattr(kit.servo[self.Channel_Pin], "angle", None))
            return
        angle = -self.Current_Angle if self.IsFlipped else self.Current_Angle
        effective_angle = max(self.Motor_Min_Angle, min(self.Motor_Max_Angle, angle + self.Offset))
        kit_angle = effective_angle - self.Motor_Min_Angle
        kit = _kit
        _i2c_retry(lambda: setattr(kit.servo[self.Channel_Pin], "angle", kit_angle))

    def SetAngle(self, Angle):
        # Every servo command in the code (UI sliders, poses, oscillate/random, the deter planner)
        # ends here, and this is the only place that writes an angle to the board. Reject anything
        # that isn't a finite number: NaN used to slip through min/max and land on +limit.
        try:
            Angle = float(Angle)
        except (TypeError, ValueError):
            print(f"ServoDriver: {self.Name}: ignored non-numeric angle {Angle!r}")
            return
        if not math.isfinite(Angle):
            print(f"ServoDriver: {self.Name}: ignored non-finite angle {Angle!r}")
            return
        clamped_angle = 0 if self.Disabled else max(self.Min_Command_Angle, min(self.Max_Command_Angle, Angle))
        self.Current_Angle = clamped_angle

        if self.Simulated:
            if self.Verbose:
                print(f"[SIM] {self.Name}: angle set to {clamped_angle:.1f}°")
            return

        # Board lost: keep the target (Current_Angle); reconnect() sends it when the board is back.
        if _kit is None:
            return
        try:
            self._write()
        except Exception as e:              # noqa: BLE001 -- never let a drop kill the caller's task
            _lose(e)

    def close(self):
        if self.Simulated:
            if self.Verbose:
                print(f"[SIM] {self.Name}: close called")
            return
        # Release the servo (no pulses, it goes limp). This set .angle = 0 until 2026-12-03, which
        # is kit angle 0 = the motor's minimum (-135 deg on a leg, the 11-17 stall); nothing calls
        # close() today, so it never ran.
        kit = _kit
        if kit is None:
            return
        _i2c_retry(lambda: setattr(kit.servo[self.Channel_Pin], "angle", None))