"""
NTRIP client (W3): pulls RTCM corrections from a caster (MDOT's CORS network, over the phone
hotspot) and hands the bytes to the F9P. asyncio only, no extra packages.

    client = NtripClient(settings, on_rtcm=write_to_f9p, get_gga=latest_gga_line)
    await client.run()          # reconnects on its own, forever

NTRIP 1 (HTTP/1.0, caster answers "ICY 200 OK") and NTRIP 2 (HTTP/1.1, may be chunked) both work.
The client sends our latest GGA every GGA_UPLOAD_S: network/VRS mountpoints need a position to
compute corrections for. Credentials come from config/gps.ntrip_settings(), never the repo.
"""

import asyncio
import base64
import time

from config import gps as gcfg


class NtripClient:
    def __init__(self, settings: dict, on_rtcm, get_gga=lambda: None, log=print):
        self.s = settings
        self.on_rtcm = on_rtcm
        self.get_gga = get_gga
        self.log = log
        self.running = True
        self.bytes_rx = 0
        self.last_rx = None          # time.monotonic() of the last RTCM bytes
        self.connected = False

    # Request ---------------------------------------------------------------------
    def request(self) -> bytes:
        s = self.s
        auth = base64.b64encode(f"{s['user']}:{s['password']}".encode()).decode()
        if s.get("version", 2) == 2:
            lines = [f"GET /{s['mount']} HTTP/1.1", f"Host: {s['host']}:{s['port']}",
                     "Ntrip-Version: Ntrip/2.0"]
        else:
            lines = [f"GET /{s['mount']} HTTP/1.0"]
        lines += ["User-Agent: NTRIP turkeybot/1.0", f"Authorization: Basic {auth}", "Connection: close"]
        gga = self.get_gga()
        if gga and s.get("version", 2) == 2:
            lines.append(f"Ntrip-GGA: {gga.strip()}")
        return ("\r\n".join(lines) + "\r\n\r\n").encode("ascii")

    # One session -----------------------------------------------------------------
    async def session(self):
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(self.s["host"], self.s["port"]), timeout=10)
        try:
            writer.write(self.request())
            await writer.drain()
            status = (await asyncio.wait_for(reader.readline(), timeout=10)).decode("latin-1").strip()
            if not (status.startswith("ICY 200") or status.startswith("HTTP/1.1 200")
                    or status.startswith("HTTP/1.0 200")):
                raise ConnectionError(f"caster refused: {status!r}")
            chunked = False
            if not status.startswith("ICY"):
                while True:                                   # headers
                    h = (await asyncio.wait_for(reader.readline(), timeout=10)).decode("latin-1").strip()
                    if not h:
                        break
                    if h.lower().startswith("transfer-encoding:") and "chunked" in h.lower():
                        chunked = True
            self.connected = True
            self.log(f"[NTRIP] connected to {self.s['host']}:{self.s['port']}/{self.s['mount']}"
                     + (" (chunked)" if chunked else ""))
            gga_task = asyncio.create_task(self._gga_loop(writer))
            try:
                if chunked:
                    await self._read_chunked(reader)
                else:
                    await self._read_raw(reader)
            finally:
                gga_task.cancel()
        finally:
            self.connected = False
            writer.close()

    async def _deliver(self, data: bytes):
        if data:
            self.bytes_rx += len(data)
            self.last_rx = time.monotonic()
            self.on_rtcm(data)

    async def _read_raw(self, reader):
        while self.running:
            data = await asyncio.wait_for(reader.read(4096), timeout=30)
            if not data:
                raise ConnectionError("caster closed the stream")
            await self._deliver(data)

    async def _read_chunked(self, reader):
        while self.running:
            size_line = (await asyncio.wait_for(reader.readline(), timeout=30)).strip()
            if not size_line:
                raise ConnectionError("caster closed the stream")
            size = int(size_line.split(b";")[0], 16)
            if size == 0:
                raise ConnectionError("caster ended the stream")
            data = await asyncio.wait_for(reader.readexactly(size), timeout=30)
            await reader.readexactly(2)                        # CRLF after each chunk
            await self._deliver(data)

    async def _gga_loop(self, writer):
        while True:
            await asyncio.sleep(gcfg.GGA_UPLOAD_S)
            gga = self.get_gga()
            if gga:
                writer.write((gga.strip() + "\r\n").encode("ascii"))
                await writer.drain()

    # Forever ---------------------------------------------------------------------
    async def run(self):
        attempt = 0
        while self.running:
            try:
                await self.session()
                attempt = 0
            except asyncio.CancelledError:
                raise
            except Exception as e:                            # noqa: BLE001 -- log and retry
                wait = gcfg.RECONNECT_S[min(attempt, len(gcfg.RECONNECT_S) - 1)]
                self.log(f"[NTRIP] {type(e).__name__}: {e}; retrying in {wait} s")
                attempt += 1
                await asyncio.sleep(wait)
