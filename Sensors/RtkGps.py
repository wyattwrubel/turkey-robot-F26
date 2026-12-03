"""
RtkGps (W3): the u-blox ZED-F9P on USB, for Main.py --gps rtk.

- At startup: opens cfg.RTK_DEVICE, sets the navigation rate and GGA output in RAM (UBX-CFG-VALSET;
  nothing saved to the receiver), and starts the NTRIP client if a caster is configured.
- Reads NMEA in a worker thread (the serial wait never blocks the asyncio loop). Each GGA with a
  position publishes [x, y, alpha] in zone metres on the GPS publisher (the drivetrain pulls its
  dead reckoning toward it by alpha, which depends on the fix), and reports the fix type.
- on_fix(fix) is called with "rtk_fixed" | "rtk_float" | "gps" | "none" whenever it changes, and
  with "none" if no position arrives for FIX_STALE_S. Main.py points it at Geofence.set_fix, so the
  planner's gate (gps_real) stops the robot on anything worse than rtk_float.
- RTCM from the caster is written straight to the same port.
"""

import asyncio
import time

import numpy as np

from config import gps as gcfg
from Sensors import Nmea
from Sensors.Ntrip import NtripClient


class RtkGps:
    def __init__(self, publisher, on_fix=None, port=None, ntrip=None, log=print):
        """port: an open serial-like object (tests). ntrip: settings dict, False = none, None = from config."""
        self.publisher = publisher
        self.on_fix = on_fix or (lambda fix: None)
        self.log = log
        self.running = True
        self.fix = "none"
        self.last = None               # last parsed GGA dict
        self.last_gga_line = None
        self.last_pos_t = None
        self.n_fixes = 0
        self.config_ack = None         # "ACK" / "NAK" once the F9P answers the startup VALSET
        if port is None:
            import serial
            port = serial.Serial(gcfg.RTK_DEVICE, 115200, timeout=1.0)
        self.ser = port
        self.ser.write(Nmea.startup_config(gcfg.RTK_RATE_HZ))
        settings = gcfg.ntrip_settings() if ntrip is None else (ntrip or None)
        self.ntrip = NtripClient(settings, self._write_rtcm, lambda: self.last_gga_line, log) if settings else None
        self.log(f"[RTK] F9P on {gcfg.RTK_DEVICE}, {gcfg.RTK_RATE_HZ:g} Hz, origin "
                 f"({gcfg.ORIGIN_LAT:.7f}, {gcfg.ORIGIN_LON:.7f}), corrections: "
                 + (f"{settings['host']}/{settings['mount']}" if settings else
                    "NONE (no NTRIP configured: fix stays 'gps', not drivable)"))

    def _write_rtcm(self, data: bytes):
        self.ser.write(data)

    def _set_fix(self, fix):
        if fix != self.fix:
            self.log(f"[RTK] fix: {self.fix} -> {fix}")
            self.fix = fix
        self.on_fix(fix)

    async def handle_line(self, line: str):
        """One NMEA line from the receiver."""
        if "GGA" not in line[:7]:
            return
        g = Nmea.parse_gga(line)
        if g is None:
            return
        self.last_gga_line = line.strip()
        self.last = g
        if g["lat"] is None:
            self._set_fix("none")
            return
        x, y = gcfg.latlon_to_zone(g["lat"], g["lon"])
        self.n_fixes += 1
        self.last_pos_t = time.monotonic()
        self._set_fix(g["fix"])
        alpha = gcfg.GPS_ALPHA.get(g["fix"], gcfg.GPS_ALPHA["gps"])
        if self.publisher is not None:
            await self.publisher.publish(np.array([x, y, alpha]))

    def _readline(self):
        raw = self.ser.readline()
        if raw and b"\xB5\x62" in raw:
            acks, raw = Nmea.parse_ubx_acks(raw)
            for kind, cls, msg_id in acks:
                if (cls, msg_id) == (0x06, 0x8A):
                    self.config_ack = kind
                    self.log("[RTK] F9P accepted the startup settings (ACK)" if kind == "ACK" else
                             "[RTK] !!! F9P REJECTED the startup settings (NAK): rate/GGA/RTCM input "
                             "are the receiver's own defaults")
        return raw.decode("ascii", errors="replace") if raw else ""

    async def _reader(self):
        while self.running:
            line = await asyncio.to_thread(self._readline)
            if line:
                await self.handle_line(line)

    async def _stale_watch(self):
        while self.running:
            await asyncio.sleep(0.5)
            if self.last_pos_t is None or time.monotonic() - self.last_pos_t > gcfg.FIX_STALE_S:
                self._set_fix("none")

    async def Runner(self):
        tasks = [self._reader(), self._stale_watch()]
        if self.ntrip is not None:
            tasks.append(self.ntrip.run())
        await asyncio.gather(*tasks)

    def stop(self):
        self.running = False
        if self.ntrip is not None:
            self.ntrip.running = False
        try:
            self.ser.close()
        except Exception:      # noqa: BLE001
            pass
