import math
import time
from datetime import datetime

# Only import and initialize the kit if not in simulation mode
_kit = None

# I2C retries (2026-12-03). On the robot, the first few transfers to the servo board after the
# bus has been idle fail (kernel: "i2c_designware ... lost arbitration"), then work once the bus
# is busy; transfers to the UPS HAT (E) at 0x2D on the same bus never fail. Without retries,
# ServoKit's very first transfer (its probe) failed on every start, so Main.py fell back to
# simulated servos, and the first slider move after a pause would be dropped. A failed transfer
# lost arbitration before the board acknowledged, so repeating it is safe.
I2C_ATTEMPTS = 10
I2C_RETRY_S = 0.02


def _i2c_retry(action, errors=(OSError,)):
    """Run action(); on an I2C error, wait I2C_RETRY_S and try again, up to I2C_ATTEMPTS times.
    Returns (result, attempts used). Re-raises the last error if every attempt fails."""
    for attempt in range(1, I2C_ATTEMPTS + 1):
        try:
            return action(), attempt
        except errors:
            if attempt == I2C_ATTEMPTS:
                raise
            time.sleep(I2C_RETRY_S)


def _get_kit():
    global _kit
    if _kit is None:
        import board
        import busio
        from adafruit_servokit import ServoKit
        bus = busio.I2C(board.SCL, board.SDA)
        # ServoKit's probe raises ValueError("No I2C device at address") when its transfer fails
        _kit, tries = _i2c_retry(lambda: ServoKit(channels=16, i2c=bus), errors=(OSError, ValueError))
        print(f"[SERVO] Servo board (PCA9685) answered" + (f" on try {tries}" if tries > 1 else ""))
    return _kit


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

        if ServoType == "Leg":
            self.Motor_Max_Angle = self.Leg_Motor_Max_Angle
            self.Motor_Min_Angle = self.Leg_Motor_Min_Angle
            self.Motor_Max_Pulse = self.Leg_Motor_Max_Pulse
            self.Motor_Min_Pulse = self.Leg_Motor_Min_Pulse
            self.Max_Command_Angle = self.Max_Leg_Command
            self.Min_Command_Angle = self.Min_Leg_Command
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
            kit = _get_kit()
            # first access to kit.servo[n] reads the board's frequency over I2C
            _i2c_retry(lambda: kit.servo[self.Channel_Pin].set_pulse_width_range(
                self.Motor_Min_Pulse, self.Motor_Max_Pulse))
            kit.servo[self.Channel_Pin].actuation_range = self.Motor_Max_Angle - self.Motor_Min_Angle

        self.SetAngle(0)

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
        clamped_angle = max(self.Min_Command_Angle, min(self.Max_Command_Angle, Angle))
        self.Current_Angle = clamped_angle

        if self.Simulated:
            if self.Verbose:
                print(f"[SIM] {self.Name}: angle set to {clamped_angle:.1f}°")
            return

        if self.IsFlipped:
            clamped_angle = -clamped_angle

        effective_angle = clamped_angle + self.Offset
        effective_angle = max(self.Motor_Min_Angle, min(self.Motor_Max_Angle, effective_angle))

        kit_angle = effective_angle - self.Motor_Min_Angle
        _i2c_retry(lambda: setattr(_get_kit().servo[self.Channel_Pin], "angle", kit_angle))

    def close(self):
        if self.Simulated:
            if self.Verbose:
                print(f"[SIM] {self.Name}: close called")
            return
        # Release the servo (no pulses, it goes limp). This set .angle = 0 until 2026-12-03, which
        # is kit angle 0 = the motor's minimum (-135 deg on a leg, the 11-17 stall); nothing calls
        # close() today, so it never ran.
        _i2c_retry(lambda: setattr(_get_kit().servo[self.Channel_Pin], "angle", None))