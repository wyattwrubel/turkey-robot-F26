"""
Hokuyo UTM-30LX driver: SCIP 2.0 over USB serial (the sensor shows up as a CDC-ACM port; baud
rate is ignored). No ROS, no extra packages: pyserial only.

Protocol used (SCIP 2.0, as the UTM-30LX speaks it):
  QT        laser off / stop any stream           -> "QT", "00P", ""
  VV / PP   version / sensor parameters            -> "VV", "00P", "KEY:value;c", ..., ""
  BM        laser on                               -> "BM", "00P" (or "02R" already on), ""
  GDsssseeeecc  one scan, steps ssss..eeee, cluster cc (3-char encoding)
            -> "GD...", "00P", timestamp line, data lines (<= 64 chars + checksum char), ""
Every line after the echo ends in one checksum character: (sum of the line's other bytes) & 0x3F,
+ 0x30. Each 3-character group decodes to an 18-bit range in mm (each char - 0x30 = 6 bits).
Ranges below 20 mm are the sensor's error codes, not distances.

The decode functions are pure so tests can feed them a synthetic response.
"""

import math
import time

try:
    import serial
except ImportError:          # laptop without pyserial: only the pure functions are usable
    serial = None

from config import lidar as cfg


# ── Pure helpers ─────────────────────────────────────────────────────────────

def checksum(body: str) -> str:
    return chr((sum(body.encode("ascii")) & 0x3F) + 0x30)


def line_ok(line: str) -> bool:
    """A SCIP line whose last char is its checksum."""
    return len(line) >= 2 and checksum(line[:-1]) == line[-1]


def decode(chars: str) -> list:
    """SCIP 3-character encoding: groups of 3 chars, 6 bits each, big-endian."""
    out = []
    for i in range(0, len(chars) - len(chars) % 3, 3):
        v = 0
        for c in chars[i:i + 3]:
            v = (v << 6) | ((ord(c) - 0x30) & 0x3F)
        out.append(v)
    return out


def parse_gd(lines: list) -> list:
    """
    Ranges (mm, one per step) from a GD response, or None if it's malformed or a checksum fails.
    lines: the response split on LF, starting with the echo, ending before the blank line.
    """
    if len(lines) < 4 or not lines[0].startswith("GD"):
        return None
    status = lines[1]
    if not line_ok(status) or status[:2] != "00":
        return None
    if not line_ok(lines[2]):              # timestamp
        return None
    data = []
    for ln in lines[3:]:
        if not line_ok(ln):
            return None
        data.append(ln[:-1])
    return decode("".join(data))


STAMP_WRAP_MS = 1 << 24          # the sensor's clock: 4 chars x 6 bits = 24-bit ms, wraps ~4.66 h


def parse_stamp(lines: list):
    """The sensor's own clock (ms since it powered up) from a GD response's timestamp line, or
    None. It keeps counting through a USB drop and starts over when the sensor loses power, which
    is how a dropout gets told apart (Sensors/LidarPublisher.py, 12-07)."""
    if not lines or len(lines) < 3 or not line_ok(lines[2]) or len(lines[2]) != 5:
        return None
    v = 0
    for c in lines[2][:4]:                 # 4-char encoding (decode() is for 3-char ranges)
        v = (v << 6) | ((ord(c) - 0x30) & 0x3F)
    return v


def parse_params(lines: list) -> dict:
    """PP / VV body lines 'KEY:value;c' -> {KEY: value}."""
    out = {}
    for ln in lines[2:]:
        if ":" in ln and ";" in ln:
            k, rest = ln.split(":", 1)
            out[k] = rest.rsplit(";", 1)[0]
    return out


# ── Driver ───────────────────────────────────────────────────────────────────

class Hokuyo:
    def __init__(self, device: str = None, timeout: float = 0.5, port=None):
        """port: an already-open serial-like object (tests); otherwise opens `device`."""
        if port is not None:
            self.ser = port
        else:
            if serial is None:
                raise RuntimeError("pyserial is not installed")
            self.ser = serial.Serial(device or cfg.DEVICE, 115200, timeout=timeout)
        self.step_min, self.step_max = cfg.STEP_MIN, cfg.STEP_MAX
        self.step_front, self.steps_per_rev = cfg.STEP_FRONT, cfg.STEPS_PER_REV
        self.info = {}
        self.last_stamp_ms = None     # sensor clock of the last good scan (parse_stamp)

    # Low level ------------------------------------------------------------
    def _command(self, cmd: str, max_lines: int = 200) -> list:
        """Send one command, read its lines up to the blank line that ends a response."""
        self.ser.write((cmd + "\n").encode("ascii"))
        lines = []
        while len(lines) < max_lines:
            raw = self.ser.readline()
            if not raw:                       # timeout
                return None
            ln = raw.decode("ascii", errors="replace").rstrip("\n")
            if ln == "":
                if lines:
                    return lines
                continue                      # stray blank before the echo
            lines.append(ln)
        return None

    # Public ---------------------------------------------------------------
    def start(self) -> dict:
        """Stop any stream, read version + parameters, turn the laser on. Returns sensor info."""
        self.ser.write(b"QT\n")
        time.sleep(0.05)
        if hasattr(self.ser, "reset_input_buffer"):
            self.ser.reset_input_buffer()
        vv = self._command("VV") or []
        pp = self._command("PP") or []
        self.info = {**parse_params(vv), **parse_params(pp)}
        for key, attr in (("AMIN", "step_min"), ("AMAX", "step_max"),
                          ("AFRT", "step_front"), ("ARES", "steps_per_rev")):
            if self.info.get(key, "").isdigit():
                setattr(self, attr, int(self.info[key]))
        bm = self._command("BM")
        if not bm or len(bm) < 2 or bm[1][:2] not in ("00", "02"):
            raise RuntimeError(f"Hokuyo didn't turn its laser on (BM reply {bm})")
        return self.info

    def read_scan(self) -> list:
        """One scan: ranges in mm from step_min to step_max, or None on a bad/missed reply."""
        cmd = f"GD{self.step_min:04d}{self.step_max:04d}00"
        lines = self._command(cmd)
        ranges = None if lines is None else parse_gd(lines)
        if ranges is not None:
            self.last_stamp_ms = parse_stamp(lines)
        return ranges

    def angles(self, n: int) -> list:
        """Sensor-frame angle (rad, + = counterclockwise from above) of each of n readings."""
        k = 2 * math.pi / self.steps_per_rev
        return [(self.step_min + i - self.step_front) * k for i in range(n)]

    def stop(self) -> None:
        try:
            self.ser.write(b"QT\n")
            self.ser.close()
        except Exception:      # noqa: BLE001 -- shutting down anyway
            pass
