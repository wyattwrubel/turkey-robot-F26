"""
rtk_survey.py: survey the test lot with the F9P (W3). Runs on the Pi (or a laptop with the F9P on
USB), with NTRIP configured in ~/.config/turkeybot/ntrip.env and internet (phone hotspot).

    python bench/rtk_survey.py                       # live fix readout only
    python bench/rtk_survey.py --fence Navigation/geofence_lot.json

Carry the antenna to each corner of the area the robot may drive in, wait for "rtk_fixed", and
press Enter to record it (type 'u' + Enter to undo the last one, 'q' + Enter to finish). Corners go
in order around the area (either direction). On finish it writes the fence as
    {"frame": "latlon", "polygon": [[lat, lon], ...], "buffer_m": 1.4}
and prints the GPS_ORIGIN_LAT / GPS_ORIGIN_LON to use: a point 5 m north-west of the fence, so the
whole lot is at positive zone x and y. Navigation/Geofence.py converts it to zone metres on load.
Points recorded without an RTK fixed solution are refused.
"""

import argparse
import asyncio
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import gps as gcfg  # noqa: E402
from Navigation.Geofence import _checked_convex  # noqa: E402
from Sensors.RtkGps import RtkGps  # noqa: E402


async def main(args):
    rtk = RtkGps(None)
    runner = asyncio.create_task(rtk.Runner())
    corners = []

    async def show():
        while True:
            g = rtk.last
            if g and g["lat"] is not None:
                age = "" if g["age_s"] is None else f", corr age {g['age_s']:.0f} s"
                print(f"\r{g['fix']:9s} {g['lat']:.8f} {g['lon']:.8f}  sats {g['sats']}"
                      f"{age}  corners {len(corners)}   ", end="", flush=True)
            await asyncio.sleep(0.5)

    shower = asyncio.create_task(show())
    if not args.fence:
        await asyncio.sleep(args.seconds)
    else:
        print("Enter = record corner, u = undo, q = finish")
        while True:
            cmd = (await asyncio.to_thread(sys.stdin.readline)).strip().lower()
            if cmd == "q":
                break
            if cmd == "u":
                if corners:
                    corners.pop()
                continue
            g = rtk.last
            if not g or g["fix"] != "rtk_fixed":
                print(f"\nNot recorded: fix is {g['fix'] if g else 'none'}, need rtk_fixed")
                continue
            corners.append([round(g["lat"], 9), round(g["lon"], 9)])
            print(f"\nCorner {len(corners)}: {corners[-1]}")
    shower.cancel()
    runner.cancel()
    rtk.stop()

    if args.fence:
        if len(corners) < 3:
            print("\nNeed at least 3 corners; nothing written.")
            return
        o_lat = max(c[0] for c in corners) + math.degrees(5.0 / gcfg.EARTH_R_M)
        o_lon = min(c[1] for c in corners) - math.degrees(5.0 / (gcfg.EARTH_R_M * math.cos(math.radians(o_lat))))
        zone = [gcfg.latlon_to_zone(a, b, o_lat, o_lon) for a, b in corners]
        _checked_convex(__import__("numpy").asarray(zone))      # refuse a non-convex fence now
        out = {"_comment": "Surveyed with bench/rtk_survey.py. Corners in order; Geofence.py converts "
                           "to zone metres with config/gps.py's origin.",
               "frame": "latlon", "polygon": corners, "buffer_m": 1.4,
               "origin_suggested": [round(o_lat, 9), round(o_lon, 9)]}
        Path(args.fence).write_text(json.dumps(out, indent=2) + "\n")
        w = max(z[0] for z in zone) - min(z[0] for z in zone)
        h = max(z[1] for z in zone) - min(z[1] for z in zone)
        print(f"\nWrote {args.fence}: {len(corners)} corners, about {w:.1f} x {h:.1f} m.")
        print(f"Set the origin before running with it:\n  export GPS_ORIGIN_LAT={o_lat:.9f}\n"
              f"  export GPS_ORIGIN_LON={o_lon:.9f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--fence", default=None, help="record corners and write this geofence file")
    ap.add_argument("--seconds", type=float, default=60.0, help="readout length without --fence")
    asyncio.run(main(ap.parse_args()))
