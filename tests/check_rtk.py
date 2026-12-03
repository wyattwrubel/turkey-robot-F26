"""
check_rtk.py: laptop checks for the RTK path (W3): F9P NMEA, UBX config, NTRIP, the driver, and its
hookup to the drivetrain, geofence and Main.py. No receiver or internet needed: the F9P is a fake
serial port and the caster is a local asyncio server. Run from the repo root:

    python tests/check_rtk.py

  1. GGA: checksum, lat/lon (N/S/E/W), quality -> fix (4 rtk_fixed, 5 rtk_float, 1 gps, 0 none),
     a corrupted sentence refused.
  2. Zone frame: 1 m north is y -1, 1 m east is x +1, and it round-trips.
  3. UBX-CFG-VALSET: header, length, Fletcher checksum, RAM layer, rate 200 ms + GGA on USB.
  4. NTRIP against a local caster: v2 chunked and v1 ICY both deliver every RTCM byte, the request
     carries Basic auth and the GGA, our GGA is uploaded again, and a refused login is retried.
  5. RtkGps: GGA -> [x, y, alpha] with alpha by fix, the fix reported on change, stale -> "none",
     RTCM written to the receiver, the startup config sent first.
  6. Drivetrain: an RTK fix pulls dead reckoning by its alpha, the old puck still by 0.05.
  7. Geofence: a "latlon" fence file lands in zone metres with config/gps.py's origin.
  8. Main.py: --gps rtk only on full.
Exit code 0 means every check passed. Not covered: the real F9P (whether it ACKs the VALSET keys),
the MDOT caster and its mountpoint, and the lot survey (bench/rtk_survey.py).
"""

import asyncio
import base64
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from unittest import mock

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from config import gps as gcfg  # noqa: E402
from Sensors import Nmea  # noqa: E402
from Sensors.Ntrip import NtripClient  # noqa: E402
from Sensors.RtkGps import RtkGps  # noqa: E402

FAILS = 0


def check(name, ok, detail=""):
    global FAILS
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    FAILS += 0 if ok else 1


def gga(lat, lon, quality, sats=18, hdop=0.6, age=1.0):
    def dm(v, width):
        a = abs(v)
        d = int(a)
        return f"{d:0{width}d}{(a - d) * 60:010.7f}"
    body = (f"GNGGA,123519.00,{dm(lat, 2)},{'N' if lat >= 0 else 'S'},{dm(lon, 3)},"
            f"{'E' if lon >= 0 else 'W'},{quality},{sats:02d},{hdop},265.3,M,-34.1,M,"
            f"{'' if age is None else age},0000")
    return f"${body}*{Nmea.nmea_checksum(body)}"


# 1. GGA ──────────────────────────────────────────────────────────────────────
s = gga(42.29475, -83.71263, 4)
g = Nmea.parse_gga(s)
check("GGA lat/lon decoded (N, W)", abs(g["lat"] - 42.29475) < 1e-7 and abs(g["lon"] + 83.71263) < 1e-7,
      f"{g['lat']:.7f}, {g['lon']:.7f}")
check("quality 4 -> rtk_fixed, 5 -> rtk_float, 1 -> gps, 0 -> none",
      [Nmea.parse_gga(gga(42.3, -83.7, q))["fix"] for q in (4, 5, 1, 0)] == ["rtk_fixed", "rtk_float", "gps", "none"])
check("sats, HDOP, correction age read", (g["sats"], g["hdop"], g["age_s"]) == (18, 0.6, 1.0))
bad = s[:20] + ("9" if s[20] != "9" else "8") + s[21:]
check("a corrupted sentence is refused", Nmea.parse_gga(bad) is None)
check("southern/eastern hemispheres sign correctly", Nmea.parse_gga(gga(-33.5, 151.2, 1))["lat"] < 0
      and Nmea.parse_gga(gga(-33.5, 151.2, 1))["lon"] > 0)

# 2. Zone frame ───────────────────────────────────────────────────────────────
o_lat, o_lon = 42.3, -83.7
dlat = math.degrees(1.0 / gcfg.EARTH_R_M)
dlon = math.degrees(1.0 / (gcfg.EARTH_R_M * math.cos(math.radians(o_lat))))
x, y = gcfg.latlon_to_zone(o_lat + dlat, o_lon + dlon, o_lat, o_lon)
check("1 m north -> y -1, 1 m east -> x +1", abs(x - 1) < 1e-6 and abs(y + 1) < 1e-6, f"({x:.4f}, {y:.4f})")
lat, lon = gcfg.zone_to_latlon(12.3, 45.6, o_lat, o_lon)
check("zone <-> lat/lon round-trips", np.allclose(gcfg.latlon_to_zone(lat, lon, o_lat, o_lon), (12.3, 45.6)))

# 3. UBX ──────────────────────────────────────────────────────────────────────
pkt = Nmea.startup_config(5.0)
body = pkt[2:-2]
check("UBX sync + CFG-VALSET class/id", pkt[:4] == b"\xB5\x62\x06\x8A")
check("UBX length field matches payload", int.from_bytes(pkt[4:6], "little") == len(pkt) - 8)
check("UBX Fletcher checksum", pkt[-2:] == Nmea.ubx_checksum(body))
payload = pkt[6:-2]
check("RAM layer only (nothing saved on the receiver)", payload[1] == 0x01)
check("rate 200 ms (5 Hz) and GGA on USB every epoch",
      payload[4:8] == (0x30210001).to_bytes(4, "little") and int.from_bytes(payload[8:10], "little") == 200
      and payload[10:14] == (0x209100BD).to_bytes(4, "little") and payload[14] == 1)

# Golden bytes (2026-12-03): keys checked against pyubx2 ubxtypes_configdb.py and SparkFun
# u-blox_config_keys.h; CFG-VALSET = class 0x06 id 0x8A, payload version 0, layers 0x01 (RAM),
# 2 reserved, then key (U4 LE) + value. Checksum recomputed here with a separate Fletcher loop.
GOLDEN_5HZ = bytes.fromhex("b5 62 06 8a 19 00 00 01 00 00 01 00 21 30 c8 00 bd 00 91 20 01"
                           " 04 00 77 10 01 02 00 78 10 01 4a 95")
check("startup VALSET at 5 Hz is byte-for-byte the hand-checked message", pkt == GOLDEN_5HZ, pkt.hex(" "))
ca = cb = 0
for byte_ in GOLDEN_5HZ[2:-2]:
    ca = (ca + byte_) % 256
    cb = (cb + ca) % 256
check("golden message's checksum is right (independent Fletcher)", GOLDEN_5HZ[-2:] == bytes([ca, cb]))
check("also enables RTCM3 input and NMEA output on USB (both 1)",
      payload[15:19] == (0x10770004).to_bytes(4, "little") and payload[19] == 1
      and payload[20:24] == (0x10780002).to_bytes(4, "little") and payload[24] == 1)
too_fast = Nmea.startup_config(1000.0)[6:-2]
check("a silly rate is floored at 50 ms (20 Hz)", int.from_bytes(too_fast[8:10], "little") == 50)

def ack_pkt(kind, cls=0x06, mid=0x8A):
    body = bytes([0x05, 0x01 if kind == "ACK" else 0x00, 0x02, 0x00, cls, mid])
    return b"\xB5\x62" + body + Nmea.ubx_checksum(body)
gga_line = b"$GNGGA,120000.00,4217.6852,N,08342.7579,W,4,12,0.6,270.0,M,-34.0,M,1.0,0000*00\r\n"
acks, rest = Nmea.parse_ubx_acks(ack_pkt("ACK") + gga_line)
check("ACK-ACK for CFG-VALSET found and stripped from a glued NMEA line",
      acks == [("ACK", 0x06, 0x8A)] and rest == gga_line, f"{acks} {rest[:12]!r}")
acks, _ = Nmea.parse_ubx_acks(b"junk" + ack_pkt("NAK"))
check("ACK-NAK recognised", acks == [("NAK", 0x06, 0x8A)])
bad = bytearray(ack_pkt("ACK")); bad[-1] ^= 0xFF
acks, rest = Nmea.parse_ubx_acks(bytes(bad))
check("an ACK with a bad checksum is not trusted", acks == [] and rest == bytes(bad))


# 4. NTRIP against a local caster ────────────────────────────────────────────
RTCM = bytes(range(256)) * 20          # 5120 bytes of "corrections"


async def caster_test(version, refuse_first=False):
    seen = {"requests": [], "uploads": [], "refused": 0}

    async def handle(reader, writer):
        head = b""
        while not head.endswith(b"\r\n\r\n"):
            head += await reader.read(1)
        seen["requests"].append(head.decode())
        if refuse_first and seen["refused"] == 0:
            seen["refused"] += 1
            writer.write(b"HTTP/1.1 401 Unauthorized\r\n\r\n")
            await writer.drain()
            writer.close()
            return
        if version == 2:
            writer.write(b"HTTP/1.1 200 OK\r\nNtrip-Version: Ntrip/2.0\r\nTransfer-Encoding: chunked\r\n\r\n")
            for i in range(0, len(RTCM), 700):
                part = RTCM[i:i + 700]
                writer.write(f"{len(part):X}\r\n".encode() + part + b"\r\n")
        else:
            writer.write(b"ICY 200 OK\r\n")
            writer.write(RTCM)
        await writer.drain()
        try:
            line = await asyncio.wait_for(reader.readline(), timeout=3)
            if line:
                seen["uploads"].append(line.decode().strip())
        except asyncio.TimeoutError:
            pass
        writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    got = bytearray()
    the_gga = gga(42.3, -83.7, 1)
    settings = {"host": "127.0.0.1", "port": port, "mount": "MI_RTCM3", "user": "robot",
                "password": "pw", "version": version}
    client = NtripClient(settings, got.extend, lambda: the_gga, log=lambda *a: None)
    with mock.patch.object(gcfg, "GGA_UPLOAD_S", 0.2), mock.patch.object(gcfg, "RECONNECT_S", (0.1,)):
        task = asyncio.create_task(client.run())
        t0 = time.monotonic()
        while len(got) < len(RTCM) * (1 if not refuse_first else 1) and time.monotonic() - t0 < 8:
            await asyncio.sleep(0.05)
        await asyncio.sleep(0.5)
        client.running = False
        task.cancel()
    server.close()
    return bytes(got), seen, the_gga


got, seen, the_gga = asyncio.run(caster_test(2))
req = seen["requests"][0]
check("NTRIP 2 (chunked): every RTCM byte delivered in order", got[:len(RTCM)] == RTCM, f"{len(got)} bytes")
check("request: mountpoint, Ntrip-Version 2, Basic auth",
      "GET /MI_RTCM3 HTTP/1.1" in req and "Ntrip/2.0" in req
      and f"Basic {base64.b64encode(b'robot:pw').decode()}" in req)
check("request carries our GGA (Ntrip-GGA)", f"Ntrip-GGA: {the_gga}" in req)
check("our GGA is uploaded again on the open stream", the_gga in seen["uploads"], str(seen["uploads"])[:60])
got1, seen1, _ = asyncio.run(caster_test(1))
check("NTRIP 1 (ICY 200 OK): every RTCM byte delivered", got1[:len(RTCM)] == RTCM, f"{len(got1)} bytes")
check("NTRIP 1 request is HTTP/1.0", seen1["requests"][0].startswith("GET /MI_RTCM3 HTTP/1.0"))
got_r, seen_r, _ = asyncio.run(caster_test(2, refuse_first=True))
check("a refused login is retried, then corrections flow", seen_r["refused"] == 1 and got_r[:len(RTCM)] == RTCM,
      f"{len(seen_r['requests'])} requests")


# 5. RtkGps ───────────────────────────────────────────────────────────────────
class FakeF9P:
    def __init__(self):
        self.written = []
        self.lines = []

    def write(self, b):
        self.written.append(bytes(b))

    def readline(self):
        return self.lines.pop(0).encode() + b"\r\n" if self.lines else b""

    def close(self):
        pass


class Pub:
    def __init__(self):
        self.got = []

    async def publish(self, d):
        self.got.append(np.asarray(d))


fixes = []
port, pub = FakeF9P(), Pub()
rtk = RtkGps(pub, on_fix=fixes.append, port=port, ntrip=False, log=lambda *a: None)
check("startup sends the UBX config first", port.written and port.written[0] == Nmea.startup_config(gcfg.RTK_RATE_HZ))

class RawPort(FakeF9P):
    def __init__(self, raw_lines):
        super().__init__()
        self.raw = list(raw_lines)
    def readline(self):
        return self.raw.pop(0) if self.raw else b""

for kind in ("ACK", "NAK"):
    logged = []
    rp = RawPort([ack_pkt(kind) + gga_line])
    r2 = RtkGps(None, port=rp, ntrip=False, log=logged.append)
    line = r2._readline()
    check(f"RtkGps logs the F9P's {kind} and keeps the GGA glued after it",
          r2.config_ack == kind and line.startswith("$GNGGA")
          and any(("accepted" if kind == "ACK" else "REJECTED") in m for m in logged), f"{logged[-1:]}")
lat, lon = gcfg.zone_to_latlon(20.0, 60.0)
asyncio.run(rtk.handle_line(gga(lat, lon, 4)))
p = pub.got[-1]
check("rtk_fixed GGA -> zone [20, 60] with alpha 0.3", np.allclose(p[:2], [20.0, 60.0], atol=0.01) and p[2] == 0.3,
      f"{np.round(p, 3)}")
asyncio.run(rtk.handle_line(gga(lat, lon, 5)))
check("rtk_float -> alpha 0.1, fix reported", pub.got[-1][2] == 0.1 and fixes[-1] == "rtk_float")
asyncio.run(rtk.handle_line(gga(lat, lon, 0)))
check("no-fix GGA publishes no position and reports 'none'", len(pub.got) == 2 and fixes[-1] == "none")
rtk._write_rtcm(b"\xd3\x00\x13rtcm")
check("RTCM bytes go straight to the receiver", port.written[-1] == b"\xd3\x00\x13rtcm")
rtk.last_pos_t = time.monotonic() - 5


async def stale_once():
    task = asyncio.create_task(rtk._stale_watch())
    await asyncio.sleep(0.7)
    rtk.running = False
    task.cancel()
asyncio.run(rtk.handle_line(gga(lat, lon, 4)))
rtk.last_pos_t = time.monotonic() - 5
asyncio.run(stale_once())
check("no position for > 2 s -> fix 'none'", rtk.fix == "none")

# 6. Drivetrain ───────────────────────────────────────────────────────────────
from DriveTrain.DriveTrainDriver import MotorDriver  # noqa: E402
md = MotorDriver(None, None, Simulated=True)
md._dr_state[:2] = [10.0, 10.0]
md._gps_initialised = True
asyncio.run(md.Drivetrain_GPSReceiver(np.array([20.0, 10.0, 0.3])))
check("RTK fix pulls dead reckoning by its alpha (0.3 of 10 m = 3 m)", abs(md._dr_state[0] - 13.0) < 1e-9)
asyncio.run(md.Drivetrain_GPSReceiver(np.array([23.0, 10.0])))
check("old puck [x, y] still pulls by 0.05", abs(md._dr_state[0] - 13.5) < 1e-9)

# 7. Geofence from a lat/lon survey ───────────────────────────────────────────
from Navigation.Geofence import Geofence  # noqa: E402
corners_zone = [(5.0, 25.0), (35.0, 25.0), (35.0, 5.0), (5.0, 5.0)]
corners = [list(gcfg.zone_to_latlon(x, y)) for x, y in corners_zone]
with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
    json.dump({"frame": "latlon", "polygon": corners, "buffer_m": 1.4}, f)
fence = Geofence(path=f.name)
check("latlon fence lands in zone metres", np.allclose(fence.poly, corners_zone, atol=1e-6))
check("and its edges work: (20, 15) is 10 m inside", abs(fence.signed_dist(20.0, 15.0) - 10.0) < 1e-6)

# 8. Main.py ──────────────────────────────────────────────────────────────────
import Main  # noqa: E402
check("--gps rtk accepted on full", Main.parse_args(["--profile", "full", "--gps", "rtk"]).gps == "rtk")
try:
    Main.parse_args(["--profile", "sim", "--gps", "rtk"])
    check("--gps rtk refused on sim", False)
except SystemExit:
    check("--gps rtk refused on sim", True)

print("\nALL PASS" if FAILS == 0 else f"\n{FAILS} check(s) FAILED")
sys.exit(1 if FAILS else 0)
