"""
NMEA + UBX helpers for the u-blox ZED-F9P (W3). Pure functions, so tests can feed them strings.

GGA is the one sentence the robot needs: position, fix quality, satellites, HDOP, correction age.
GGA quality -> the geofence's Fix (contract C4):
    0 no fix -> "none"   1 GPS, 2 DGPS, 6 dead reckoning -> "gps"   5 RTK float -> "rtk_float"
    4 RTK fixed -> "rtk_fixed"
"""

QUALITY_TO_FIX = {0: "none", 1: "gps", 2: "gps", 4: "rtk_fixed", 5: "rtk_float", 6: "gps"}


def nmea_checksum(body: str) -> str:
    """XOR of the characters between '$' and '*', as two hex digits."""
    c = 0
    for ch in body:
        c ^= ord(ch)
    return f"{c:02X}"


def nmea_ok(line: str) -> bool:
    line = line.strip()
    if not line.startswith("$") or "*" not in line:
        return False
    body, _, cs = line[1:].partition("*")
    return cs[:2].upper() == nmea_checksum(body)


def _deg(value: str, hemi: str, width: int):
    """ddmm.mmmm / dddmm.mmmm -> signed decimal degrees."""
    if not value:
        return None
    d = int(value[:width])
    m = float(value[width:])
    out = d + m / 60.0
    return -out if hemi in ("S", "W") else out


def parse_gga(line: str):
    """
    A $xxGGA sentence -> dict(lat, lon, quality, fix, sats, hdop, alt_m, age_s), or None if it isn't
    GGA, the checksum fails, or there's no position.
    """
    line = line.strip()
    if not nmea_ok(line):
        return None
    f = line[1:].split("*")[0].split(",")
    if len(f) < 14 or not f[0].endswith("GGA"):
        return None
    quality = int(f[6]) if f[6].isdigit() else 0
    lat, lon = _deg(f[2], f[3], 2), _deg(f[4], f[5], 3)
    if quality == 0 or lat is None or lon is None:
        return {"lat": None, "lon": None, "quality": 0, "fix": "none",
                "sats": int(f[7] or 0), "hdop": None, "alt_m": None, "age_s": None}
    return {"lat": lat, "lon": lon, "quality": quality, "fix": QUALITY_TO_FIX.get(quality, "gps"),
            "sats": int(f[7] or 0), "hdop": float(f[8]) if f[8] else None,
            "alt_m": float(f[9]) if f[9] else None, "age_s": float(f[13]) if f[13] else None}


# ── UBX (configuration) ───────────────────────────────────────────────────────

def ubx_checksum(payload_with_header: bytes) -> bytes:
    """8-bit Fletcher over class, id, length and payload."""
    a = b = 0
    for byte in payload_with_header:
        a = (a + byte) & 0xFF
        b = (b + a) & 0xFF
    return bytes([a, b])


def ubx(cls: int, msg_id: int, payload: bytes) -> bytes:
    body = bytes([cls, msg_id]) + len(payload).to_bytes(2, "little") + payload
    return b"\xB5\x62" + body + ubx_checksum(body)


# UBX-CFG-VALSET keys. Written to RAM only (layer bit 0), so nothing on the receiver changes
# permanently; a power cycle restores its own settings. Every key ID and size below was checked
# 2026-12-03 against two independent sources that agree line for line: pyubx2
# (src/pyubx2/ubxtypes_configdb.py) and SparkFun_u-blox_GNSS_v3 (src/u-blox_config_keys.h).
# Until then they were from memory. (The F9P itself still has to ACK them; see parse_ubx_acks.)
KEY_RATE_MEAS_MS = 0x30210001        # CFG-RATE-MEAS, U2, measurement period in ms
KEY_MSGOUT_GGA_USB = 0x209100BD      # CFG-MSGOUT-NMEA_ID_GGA_USB, U1, output every N epochs
KEY_USBINPROT_RTCM3X = 0x10770004    # CFG-USBINPROT-RTCM3X, L: accept RTCM3 corrections on USB
KEY_USBOUTPROT_NMEA = 0x10780002     # CFG-USBOUTPROT-NMEA, L: send NMEA on USB
# Both protocol flags are on by default; setting them anyway covers a board whose saved
# configuration turned one off (then corrections or positions would silently never flow).

RATE_MIN_MS = 50                     # 20 Hz, the ZED-F9P's top RTK rate; we run 5 Hz


def cfg_valset_ram(items) -> bytes:
    """items: [(key, size_bytes, value)] -> one UBX-CFG-VALSET (class 0x06, id 0x8A) to RAM."""
    payload = bytes([0x00, 0x01, 0x00, 0x00])       # version 0, layers = RAM, reserved
    for key, size, value in items:
        payload += key.to_bytes(4, "little") + int(value).to_bytes(size, "little")
    return ubx(0x06, 0x8A, payload)


def startup_config(rate_hz: float) -> bytes:
    ms = max(RATE_MIN_MS, int(round(1000.0 / rate_hz)))
    return cfg_valset_ram([(KEY_RATE_MEAS_MS, 2, ms), (KEY_MSGOUT_GGA_USB, 1, 1),
                           (KEY_USBINPROT_RTCM3X, 1, 1), (KEY_USBOUTPROT_NMEA, 1, 1)])


ACK_ACK = b"\xB5\x62\x05\x01\x02\x00"   # UBX-ACK-ACK, 2-byte payload = class, id acknowledged
ACK_NAK = b"\xB5\x62\x05\x00\x02\x00"   # UBX-ACK-NAK


def parse_ubx_acks(raw: bytes):
    """Find ACK-ACK / ACK-NAK packets in raw serial bytes.
    Returns (acks, rest): acks = [("ACK" | "NAK", cls, id)], rest = raw with those packets removed,
    so a UBX reply glued to the front of an NMEA line doesn't hide that line."""
    acks, out, i = [], bytearray(), 0
    while i < len(raw):
        head = raw[i:i + 6]
        if head in (ACK_ACK, ACK_NAK) and i + 10 <= len(raw):
            pkt = raw[i:i + 10]
            if pkt[8:10] == ubx_checksum(pkt[2:8]):
                acks.append(("ACK" if head == ACK_ACK else "NAK", pkt[6], pkt[7]))
                i += 10
                continue
        out.append(raw[i])
        i += 1
    return acks, bytes(out)
