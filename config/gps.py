"""
GPS / RTK settings (W3). One place for the map origin, the F9P, and the NTRIP corrections.

Zone frame: metres, x = east (right), y = south (down the grid), origin (0, 0) = the zone map's
top-left (NW) corner at ORIGIN_LAT / ORIGIN_LON. Every GPS position becomes zone metres with
latlon_to_zone(); a geofence surveyed in lat/lon goes through the same function.

NTRIP credentials never go in the repo. Put them in ~/.config/turkeybot/ntrip.env on the Pi:
    NTRIP_HOST=...        NTRIP_PORT=2101
    NTRIP_MOUNT=...       NTRIP_USER=...      NTRIP_PASSWORD=...
(environment variables of the same names override the file). With no NTRIP_HOST the F9P still
runs, just without corrections: it reports a plain "gps" fix, which the geofence treats as not
good enough to drive on.
"""

import math
import os
from pathlib import Path


def _env(name, default, cast=float):
    v = os.environ.get(f"GPS_{name}")
    return default if v is None else cast(v)


# ── Map origin (zone (0, 0)) ─────────────────────────────────────────────────
# Default: W26's North Campus zone, derived from their fix (42.294042, -83.712617) ≈ zone (1, 79).
# For the parking lot: survey with bench/rtk_survey.py and set GPS_ORIGIN_LAT / GPS_ORIGIN_LON.
ORIGIN_LAT = _env("ORIGIN_LAT", 42.29475348)
ORIGIN_LON = _env("ORIGIN_LON", -83.71263234)

EARTH_R_M = 6_371_000.0


def latlon_to_zone(lat, lon, origin_lat=None, origin_lon=None):
    """Flat-earth (fine over a few hundred metres): lat/lon -> zone metres (x east, y south)."""
    o_lat = ORIGIN_LAT if origin_lat is None else origin_lat
    o_lon = ORIGIN_LON if origin_lon is None else origin_lon
    x = math.radians(lon - o_lon) * EARTH_R_M * math.cos(math.radians(o_lat))
    y = -math.radians(lat - o_lat) * EARTH_R_M
    return x, y


def zone_to_latlon(x, y, origin_lat=None, origin_lon=None):
    o_lat = ORIGIN_LAT if origin_lat is None else origin_lat
    o_lon = ORIGIN_LON if origin_lon is None else origin_lon
    lat = o_lat - math.degrees(y / EARTH_R_M)
    lon = o_lon + math.degrees(x / (EARTH_R_M * math.cos(math.radians(o_lat))))
    return lat, lon


# ── F9P (SparkFun GPS-RTK-SMA, ZED-F9P, USB) ─────────────────────────────────
RTK_DEVICE   = _env("RTK_DEVICE", "/dev/ttyRTK", str)   # udev rule: 1546:01a9
RTK_RATE_HZ  = _env("RTK_RATE_HZ", 5.0)                 # navigation rate set at startup (RAM only)
FIX_STALE_S  = _env("FIX_STALE_S", 2.0)                 # no position this long -> fix "none"

# How hard each fix pulls the dead-reckoned position toward GPS (per update; drivetrain).
# W26 used 0.05 for every fix with a ~3 m puck. RTK fixed is ~2 cm, so it can pull much harder.
GPS_ALPHA = {"rtk_fixed": _env("ALPHA_RTK_FIXED", 0.3),
             "rtk_float": _env("ALPHA_RTK_FLOAT", 0.1),
             "gps":       _env("ALPHA_GPS", 0.05)}

# ── NTRIP corrections (MDOT's free CORS network, via the phone hotspot) ──────
NTRIP_ENV_FILE = Path(os.environ.get("NTRIP_ENV_FILE", "~/.config/turkeybot/ntrip.env")).expanduser()
GGA_UPLOAD_S   = 10.0     # send our position to the caster this often (network/VRS mounts need it)
RECONNECT_S    = (1, 2, 5, 10, 30)   # back-off between reconnect attempts


def ntrip_settings():
    """{host, port, mount, user, password, version} or None if no caster is configured."""
    vals = {}
    if NTRIP_ENV_FILE.exists():
        for line in NTRIP_ENV_FILE.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                vals[k.strip()] = v.strip().strip('"').strip("'")
    for k in ("NTRIP_HOST", "NTRIP_PORT", "NTRIP_MOUNT", "NTRIP_USER", "NTRIP_PASSWORD", "NTRIP_VERSION"):
        if k in os.environ:
            vals[k] = os.environ[k]
    if not vals.get("NTRIP_HOST"):
        return None
    return {"host": vals["NTRIP_HOST"], "port": int(vals.get("NTRIP_PORT", 2101)),
            "mount": vals.get("NTRIP_MOUNT", ""), "user": vals.get("NTRIP_USER", ""),
            "password": vals.get("NTRIP_PASSWORD", ""), "version": int(vals.get("NTRIP_VERSION", 2))}
