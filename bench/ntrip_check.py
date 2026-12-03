"""
ntrip_check.py: log in to the NTRIP caster (MDOT CORS) and confirm RTCM corrections arrive.
No F9P needed and nothing on the robot moves. Runs on the Pi (or a laptop) with internet.

    python bench/ntrip_check.py                   # 20 s, settings from ~/.config/turkeybot/ntrip.env
    python bench/ntrip_check.py --seconds 60
    python bench/ntrip_check.py --version 1       # try NTRIP 1 if the caster refuses NTRIP 2

Sends a GGA at the zone origin (config/gps.py, North Campus) unless --lat/--lon are given:
MDOT's network and nearest-site mountpoints pick corrections from that position and need a GGA
at least every 30 s. Prints each RTCM message type and how many arrived, plus the reference
station's ID from message 1005/1006. Never prints the password.

What good looks like for MDOT's MSM4 product: 1074 (GPS), 1084 (GLONASS), 1094 (Galileo),
1124 (BeiDou), plus 1005/1006 (station position) and usually 1033/1230.
"""

import argparse
import asyncio
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import gps as gcfg          # noqa: E402
from Sensors.Nmea import nmea_checksum  # noqa: E402
from Sensors.Ntrip import NtripClient   # noqa: E402


def make_gga(lat, lon, alt=270.0):
    """A plausible GGA (fix quality 1, 10 satellites) at lat/lon for the caster."""
    def dm(v, width):
        a = abs(v)
        d = int(a)
        return f"{d:0{width}d}{(a - d) * 60:07.4f}"
    body = (f"GPGGA,120000.00,{dm(lat, 2)},{'N' if lat >= 0 else 'S'},{dm(lon, 3)},"
            f"{'E' if lon >= 0 else 'W'},1,10,1.0,{alt:.1f},M,-34.0,M,,")
    return f"${body}*{nmea_checksum(body)}"


class RtcmCounter:
    """Splits the byte stream into RTCM3 frames (0xD3, 10-bit length, payload, CRC-24)."""
    def __init__(self):
        self.buf = bytearray()
        self.types = Counter()
        self.station = None

    def feed(self, data: bytes):
        self.buf += data
        while True:
            i = self.buf.find(b"\xd3")
            if i < 0:
                self.buf.clear()
                return
            del self.buf[:i]
            if len(self.buf) < 6:
                return
            n = ((self.buf[1] & 0x03) << 8) | self.buf[2]
            if len(self.buf) < 3 + n + 3:
                return
            payload = bytes(self.buf[3:3 + n])
            del self.buf[:3 + n + 3]
            if n < 2:
                continue
            mtype = (payload[0] << 4) | (payload[1] >> 4)
            self.types[mtype] += 1
            if mtype in (1005, 1006) and n >= 4:
                self.station = ((payload[1] & 0x0F) << 8) | payload[2]


async def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--lat", type=float, default=gcfg.ORIGIN_LAT)
    ap.add_argument("--lon", type=float, default=gcfg.ORIGIN_LON)
    ap.add_argument("--version", type=int, choices=(1, 2), help="override NTRIP_VERSION")
    args = ap.parse_args()

    s = gcfg.ntrip_settings()
    if not s:
        sys.exit(f"No NTRIP_HOST in {gcfg.NTRIP_ENV_FILE}. Create it first (see config/gps.py).")
    if args.version:
        s["version"] = args.version
    print(f"Caster {s['host']}:{s['port']}  mount {s['mount']}  user {s['user'] or '(none)'}  "
          f"password {'set' if s['password'] else 'MISSING'}  NTRIP {s['version']}")

    gga = make_gga(args.lat, args.lon)
    print(f"GGA sent: {gga}")
    counter = RtcmCounter()
    logs = []
    client = NtripClient(s, counter.feed, get_gga=lambda: gga, log=lambda m: (logs.append(m), print(m)))
    task = asyncio.create_task(client.run())
    await asyncio.sleep(args.seconds)
    client.running = False
    task.cancel()
    try:
        await task
    except (asyncio.CancelledError, Exception):
        pass

    print(f"\n{client.bytes_rx} bytes in {args.seconds:g} s; RTCM messages by type:")
    for t, c in sorted(counter.types.items()):
        print(f"  {t}: {c}")
    if counter.station is not None:
        print(f"Reference station ID (1005/1006): {counter.station}")
    if counter.types:
        print("OK: corrections are arriving.")
        return 0
    refused = [m for m in logs if "refused" in m]
    if refused:
        print("FAILED: the caster refused the login or mountpoint. Check user/password (case "
              "sensitive), port and mountpoint; try --version 1.")
    else:
        print("FAILED: no RTCM. Check the Pi's internet and the caster host/port.")
    return 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
