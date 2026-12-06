"""
HardwareProbe: is each sensor / board physically connected, even when this run profile doesn't use it?

The header dots used to show grey ("not running in this profile") for anything the profile left
out, so a freshly wired IMU looked the same as a missing one (12-03). Wyatt wants every light to
show the robot's real state. For sources the profile isn't running, App.py calls probe_all() every
PROBE_PERIOD_S and the page shows hollow green (connected, not in use) or grey (not connected).

Read-only by design: USB devices are checked by their udev names only (never opened, so nothing
on a serial line is commanded), and I2C chips by reading one ID register. A source the profile IS
running is never probed here; its own data stream decides its light, so the probe can't contend
with a driver for a port or a bus.
"""

import os

PROBE_PERIOD_S = 2.0

GPS_DEVICES   = ("/dev/ttyGPS", "/dev/ttyRTK")        # W26 puck, u-blox F9P (system/udev)
LIDAR_DEVICE  = "/dev/ttyLidar"
MOTOR_DEVICES = tuple(f"/dev/ttyMotor{i}" for i in range(4))   # RoboClaws; appear when the battery is on
IMU_BUS, IMU_ADDR, IMU_CHIP_REG, IMU_CHIP_ID = 3, 0x28, 0x00, 0xA0     # BNO055 (config/heading.py)
SERVO_BUS, SERVO_ADDR, SERVO_MODE1 = 1, 0x40, 0x00                     # PCA9685 (Canine/ServoDriver.py)


def _i2c_read(bus_num, addr, reg, smbus=None):
    """One byte, or None if the chip didn't answer (or there's no I2C here, e.g. a laptop)."""
    try:
        if smbus is None:
            import smbus2 as smbus
        with smbus.SMBus(bus_num) as bus:
            return bus.read_byte_data(addr, reg)
    except Exception:          # noqa: BLE001 -- missing bus, NACK, no smbus2: all mean "not seen"
        return None


def _no_i2c(smbus):
    """True when this machine has no I2C buses (a laptop): report 'unknown', not 'not connected'."""
    return smbus is None and not os.path.exists(f"/dev/i2c-{IMU_BUS}") and not os.path.exists("/dev/i2c-1")


def probe_all(names, exists=os.path.exists, smbus=None):
    """{name: (present, detail)} for the given source names. present is True / False, or None when
    this machine can't tell (no /dev/i2c-* at all)."""
    out = {}
    for name in names:
        if name == "gps":
            found = [d for d in GPS_DEVICES if exists(d)]
            out[name] = (bool(found), ", ".join(os.path.basename(d) for d in found) or "no GPS on USB")
        elif name == "lidar":
            ok = exists(LIDAR_DEVICE)
            out[name] = (ok, "Hokuyo on USB" if ok else "no LiDAR on USB")
        elif name == "drivetrain":
            n = sum(1 for d in MOTOR_DEVICES if exists(d))
            out[name] = (n == 4, f"{n} of 4 RoboClaws on USB" + ("" if n else " (drivetrain battery off, or RoboClaw USB unplugged?)"))
        elif name == "imu":
            if _no_i2c(smbus):
                out[name] = (None, "no I2C on this machine")
                continue
            chip = _i2c_read(IMU_BUS, IMU_ADDR, IMU_CHIP_REG, smbus)
            out[name] = (chip == IMU_CHIP_ID, "BNO055 answering on bus 3" if chip == IMU_CHIP_ID
                         else "no BNO055 on bus 3")
        elif name == "servos":
            if _no_i2c(smbus):
                out[name] = (None, "no I2C on this machine")
                continue
            ok = _i2c_read(SERVO_BUS, SERVO_ADDR, SERVO_MODE1, smbus) is not None
            out[name] = (ok, "servo board answering on bus 1" if ok else "no servo board on bus 1")
    return out
