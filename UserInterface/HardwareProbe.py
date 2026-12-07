"""
HardwareProbe: is each sensor / board physically connected, even when this run profile doesn't use it?

The header dots used to show grey ("not running in this profile") for anything the profile left
out, so a freshly wired IMU looked the same as a missing one (12-03). Wyatt wants every light to
show the robot's real state. For sources the profile isn't running, App.py calls probe_all() every
PROBE_PERIOD_S and the page shows hollow green (connected, not in use) or grey (not connected).

Read-only by design: USB devices are checked by their udev names, and I2C chips by reading one ID
register. The one port that is opened is the GPS puck's (12-07, his ask: the GPS light should
show the puck talking while the robot runs GPS simulated, since the RTK board won't arrive before
the Expo): it is only listened to for NMEA, never written. A source the profile is running with
real data is never probed here; its own data stream decides its light, so the probe can't contend
with a driver for a port or a bus (a simulated GPS never opens the puck).
"""

import os
import time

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


GPS_PUCK, GPS_BAUD, GPS_LISTEN_S = "/dev/ttyGPS", 4800, 1.2    # BU-353N5: NMEA once a second


def nmea_status(dev=GPS_PUCK, baud=GPS_BAUD, listen_s=GPS_LISTEN_S, opener=None, clock=time.monotonic):
    """
    Listen to the puck for up to listen_s (never writes). Returns (talking, detail): talking =
    at least one NMEA sentence arrived; detail says whether it has a fix (GGA quality > 0).
    """
    try:
        if opener is None:
            import serial
            opener = lambda: serial.Serial(dev, baud, timeout=0.3)   # noqa: E731
        port = opener()
    except Exception:          # noqa: BLE001 -- busy, unplugged, no pyserial
        return False, "puck port won't open"
    talking, fix, sats = False, None, None
    try:
        end = clock() + listen_s
        while clock() < end:
            line = port.readline().decode("ascii", errors="replace").strip()
            if not line.startswith("$"):
                continue
            talking = True
            f = line.split(",")
            if f[0][3:6] == "GGA" and len(f) > 7:
                fix = f[6] not in ("", "0")
                sats = f[7].lstrip("0") or "0"
                break
    except Exception:          # noqa: BLE001 -- unplugged mid-read
        pass
    finally:
        try:
            port.close()
        except Exception:      # noqa: BLE001
            pass
    if not talking:
        return False, "puck plugged in but silent"
    if fix is None:
        return True, "puck sending NMEA"
    return True, (f"puck sending NMEA, fix, {sats} satellites" if fix
                  else "puck sending NMEA, no fix yet (indoors?)")


def _no_i2c(smbus):
    """True when this machine has no I2C buses (a laptop): report 'unknown', not 'not connected'."""
    return smbus is None and not os.path.exists(f"/dev/i2c-{IMU_BUS}") and not os.path.exists("/dev/i2c-1")


def probe_all(names, exists=os.path.exists, smbus=None, nmea=None):
    """{name: (present, detail)} for the given source names. present is True / False, or None when
    this machine can't tell (no /dev/i2c-* at all). For the GPS puck, present = plugged in AND
    sending NMEA (nmea: a stand-in for nmea_status in tests)."""
    out = {}
    for name in names:
        if name == "gps":
            if exists(GPS_PUCK):
                out[name] = (nmea or nmea_status)()
            else:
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
