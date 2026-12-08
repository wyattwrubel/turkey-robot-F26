"""
snap_photos.py: a tiny camera page for collecting background photos (12-08: the Expo atrium, for
Karthik's fine-tune). Standalone: it opens the robot camera itself and touches nothing else, so it
can't drive, bark or move a servo.

The camera only serves one program, so stop the robot UI first:
    ui-disable
    ssh turkeybot "cd ~/ME450 && MainDesign/UserInterface/.venv/bin/python snap_photos.py"
    open http://<robot>:8001        (Ethernet 192.168.10.2, hotspot 10.42.0.1)
    Ctrl-C when done, then ui-enable

Page: live preview, Snap (or the space bar), delete per photo, Download all (.zip).
Photos are clean camera frames (no boxes), 640x480 like the detector sees, saved to
~/ME450/atrium_photos/atrium_001.jpg, 002, ... Deleting never reuses a number.
Test on a laptop with no camera: python snap_photos.py --fake --dir /some/tmp/dir
"""

import argparse
import io
import json
import re
import threading
import time
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

NAME_RE = re.compile(r"^atrium_(\d{3})\.jpg$")

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=8001)
ap.add_argument("--dir", default=str(Path.home() / "ME450" / "atrium_photos"))
ap.add_argument("--device", default="/dev/video_camera")
ap.add_argument("--width", type=int, default=640)      # same as Vision/config.py CAMERA_WIDTH/HEIGHT
ap.add_argument("--height", type=int, default=480)
ap.add_argument("--target", type=int, default=25)      # only shown on the page as "N / 25"
ap.add_argument("--fake", action="store_true", help="moving test pattern instead of a camera")
args = ap.parse_args()

PHOTO_DIR = Path(args.dir).expanduser()
PHOTO_DIR.mkdir(parents=True, exist_ok=True)

_lock = threading.Lock()
_frame = None            # latest BGR frame
_preview = None          # latest preview JPEG
_running = True


def camera_loop():
    global _frame, _preview
    cam = None
    if not args.fake:
        cam = cv2.VideoCapture(args.device, cv2.CAP_V4L2)
        cam.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cam.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cam.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        if not cam.isOpened():
            print(f"!!! can't open {args.device}. Is the robot UI still running? Run ui-disable first.")
    t = 0
    while _running:
        if args.fake:
            f = np.full((args.height, args.width, 3), 60, np.uint8)
            cv2.circle(f, (int(args.width / 2 + 200 * np.sin(t / 15)), args.height // 2), 40, (0, 200, 255), -1)
            t += 1
            time.sleep(1 / 15)
            ok = True
        else:
            ok, f = cam.read()
        if not ok:
            time.sleep(0.2)
            continue
        ok, buf = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 70])
        with _lock:
            _frame, _preview = f, buf.tobytes() if ok else _preview
    if cam is not None:
        cam.release()


def photos():
    return sorted(p.name for p in PHOTO_DIR.iterdir() if NAME_RE.match(p.name))


def snap():
    with _lock:
        f = None if _frame is None else _frame.copy()
    if f is None:
        raise RuntimeError("no camera frame yet")
    used = [int(NAME_RE.match(n).group(1)) for n in photos()]
    marker = PHOTO_DIR / ".last_number"            # so a deleted number is never reused
    last = int(marker.read_text()) if marker.exists() else 0
    n = max(used + [last]) + 1
    name = f"atrium_{n:03d}.jpg"
    cv2.imwrite(str(PHOTO_DIR / name), f, [cv2.IMWRITE_JPEG_QUALITY, 95])
    marker.write_text(str(n))
    print(f"snapped {name}")
    return name


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Atrium photos</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
 body{font-family:system-ui,sans-serif;margin:16px;background:#111;color:#eee}
 h1{font-size:20px;margin:0 0 4px} .sub{color:#aaa;font-size:14px;margin-bottom:12px}
 .top{display:flex;gap:16px;flex-wrap:wrap;align-items:flex-start}
 #live{width:640px;max-width:100%;border-radius:8px;background:#000}
 .side{display:flex;flex-direction:column;gap:10px;min-width:200px}
 button,a.btn{font-size:16px;padding:10px 14px;border:0;border-radius:8px;cursor:pointer;
   text-decoration:none;text-align:center;color:#fff;background:#444}
 #snap{font-size:22px;padding:18px;background:#1f7a3a} #snap:active{background:#2fa34f}
 #count{font-size:28px;font-weight:600} #msg{color:#f6c343;min-height:20px}
 .grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(160px,1fr));gap:10px;margin-top:16px}
 .card{position:relative} .card img{width:100%;border-radius:6px;display:block;cursor:zoom-in}
 .card span{font-size:12px;color:#aaa}
 .del{position:absolute;top:4px;right:4px;padding:2px 8px;font-size:14px;background:#a33}
 #flash{position:fixed;inset:0;background:#fff;opacity:0;pointer-events:none;transition:opacity .25s}
</style></head><body>
<h1>Atrium background photos</h1>
<div class="sub">No turkeys or decoys in frame. Vary the spot, angle, lighting and people.
Space bar = Snap.</div>
<div class="top">
 <img id="live" src="/stream" alt="live camera">
 <div class="side">
  <div><span id="count">0</span> / TARGET photos</div>
  <button id="snap">Snap</button>
  <a class="btn" id="dl" href="/download">Download all (.zip)</a>
  <button id="clear">Delete all</button>
  <div id="msg"></div>
 </div>
</div>
<div class="grid" id="grid"></div>
<div id="flash"></div>
<script>
const $ = s => document.querySelector(s);
function msg(t){ $('#msg').textContent = t; if (t) setTimeout(() => $('#msg').textContent = '', 4000); }
function render(list){
  $('#count').textContent = list.length;
  $('#grid').innerHTML = list.slice().reverse().map(n =>
    `<div class="card"><img src="/photo/${n}?t=${Date.now()}" onclick="window.open('/photo/${n}')">
     <button class="del" onclick="del('${n}')">✕</button><span>${n}</span></div>`).join('');
}
async function call(url, opts){
  const r = await fetch(url, opts); const j = await r.json();
  if (!r.ok) { msg(j.error || 'error'); return; } render(j.photos); return j;
}
async function snap(){
  $('#flash').style.opacity = .6; setTimeout(() => $('#flash').style.opacity = 0, 120);
  const j = await call('/snap', {method: 'POST'}); if (j) msg('Saved ' + j.saved);
}
async function del(n){ if (confirm('Delete ' + n + '?')) call('/delete/' + n, {method: 'POST'}); }
$('#snap').onclick = snap;
$('#clear').onclick = () => { if (confirm('Delete ALL photos? This cannot be undone.')) call('/delete_all', {method: 'POST'}); };
document.addEventListener('keydown', e => { if (e.code === 'Space') { e.preventDefault(); snap(); } });
call('/photos');
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _bytes(self, body, ctype, extra=None):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        p = self.path.split("?")[0]
        if p == "/":
            return self._bytes(PAGE.replace("TARGET", str(args.target)).encode(), "text/html; charset=utf-8")
        if p == "/photos":
            return self._json({"photos": photos()})
        if p.startswith("/photo/"):
            name = p[len("/photo/"):]
            if not NAME_RE.match(name) or not (PHOTO_DIR / name).exists():
                return self._json({"error": "no such photo"}, 404)
            return self._bytes((PHOTO_DIR / name).read_bytes(), "image/jpeg")
        if p == "/download":
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
                for n in photos():
                    z.write(PHOTO_DIR / n, n)
            fname = f"atrium_photos_{time.strftime('%Y-%m-%d')}.zip"
            return self._bytes(buf.getvalue(), "application/zip",
                               {"Content-Disposition": f'attachment; filename="{fname}"'})
        if p == "/stream":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                while _running:
                    with _lock:
                        jpg = _preview
                    if jpg:
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
                    time.sleep(1 / 15)
            except (BrokenPipeError, ConnectionResetError):
                pass
            return
        self._json({"error": "not found"}, 404)

    def do_POST(self):
        p = self.path.split("?")[0]
        if p == "/snap":
            try:
                name = snap()
            except RuntimeError as e:
                return self._json({"error": str(e)}, 503)
            return self._json({"saved": name, "photos": photos()})
        if p.startswith("/delete/"):
            name = p[len("/delete/"):]
            if not NAME_RE.match(name):
                return self._json({"error": "bad name"}, 400)
            (PHOTO_DIR / name).unlink(missing_ok=True)
            print(f"deleted {name}")
            return self._json({"photos": photos()})
        if p == "/delete_all":
            for n in photos():
                (PHOTO_DIR / n).unlink()
            print("deleted all photos")
            return self._json({"photos": photos()})
        self._json({"error": "not found"}, 404)


if __name__ == "__main__":
    threading.Thread(target=camera_loop, daemon=True).start()
    srv = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
    srv.daemon_threads = True
    print(f"Atrium photo page on port {args.port}; photos in {PHOTO_DIR}. Ctrl-C to stop.")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        _running = False
        srv.server_close()
        print(f"Stopped. {len(photos())} photos in {PHOTO_DIR}")
