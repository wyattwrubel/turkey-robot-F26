"""
Vision/Vision.py

Drop-in replacement for the original VisionObject.
Hosts two WebSocket servers that the laptop connects to:

    ws://0.0.0.0:8765   /video      — Pi streams raw frames out to all clients (ONLY with the laptop
                                      backend since 12-13; closed when detection runs on the robot);
                                      laptop sends bounding-box detection JSON back
                                      on the same socket. Pi draws boxes on every
                                      outgoing frame using the last known detections,
                                      clearing only when the laptop explicitly sends
                                      an empty list. No flashing between updates.

    ws://0.0.0.0:8766   /detections — laptop sends camera-local DynamicObjects JSON;
                                      Pi applies world-frame transform using current
                                      RobotPose and publishes to VisionObject_Vision_pub.
                                      Unchanged from original.

No image data travels laptop → Pi. The laptop returns only lightweight JSON:

    Port 8765 payload (BBoxes):
    {
        "Id": "BBoxes",
        "detections": [
            {"class_id": 0, "class_name": "turkey", "confidence": 0.91,
             "bbox": [x1, y1, x2, y2]},
            ...
        ]
    }

    An empty "detections" list means no objects in frame — Pi clears overlays.
    The laptop sends this payload on every processed frame, including empty ones.

    Port 8766 payload: unchanged DynamicObjects format.

Persistent overlay
------------------
_latest_detections holds the last bbox list received from the laptop. The
camera loop annotates every outgoing frame with these detections, so boxes
stay fixed between laptop updates. When the laptop sends an empty list,
_latest_detections is cleared and the clean frame is published.

If the laptop disconnects, _latest_detections is cleared immediately so stale
boxes don't persist on screen indefinitely.

Annotation style
----------------
Each class has a distinct BGR color. Bounding boxes have a semi-transparent
filled overlay (25% opacity) inside, a solid border, and a label with a filled
background rect and black outline pass for legibility at low JPEG quality.

Simulated=True  → no camera opened; laptop_client.py drives everything via WASD sim.
Simulated=False → camera opens immediately and starts streaming.

Constructor signature is unchanged from the original:
    VisionObject(VideoFeed_Vision_pub, VisionObject_Vision_pub,
                 Simulated=False, Verbose=False, ...)

Cross-loop fix
--------------
VisionObject runs its WebSocket servers on its own private event loop (loop B)
spawned on a dedicated thread. The pub/sub subscribers (e.g. UserInterface) live
on uvicorn's event loop (loop A, the one running main()).

Fix: capture loop A at construction time. Then use asyncio.run_coroutine_threadsafe()
to hand publish calls from loop B across to loop A.
"""

import asyncio
import atexit
import contextlib
import json
import math
import threading
import time

import cv2
import numpy as np
import websockets
from websockets.server import WebSocketServerProtocol

# ── Settings ─────────────────────────────────────────────────────────────────
# Camera, model and confirmation settings live in Vision/config.py (contract C9).
from Vision import config as vcfg
import TestLog

VIDEO_PORT   = 8765
CAMERA_REOPEN_S = 1.0   # failed reads for this long -> release and reopen the camera
DETECT_PORT  = 8766
CAMERA_FPS   = vcfg.CAMERA_FPS
JPEG_QUALITY = vcfg.JPEG_QUALITY

# Per-class colors in BGR
CLASS_COLORS = {
    "turkey":  (0,   165, 255),   # amber/orange
    "person":  (255, 100,   0),   # blue
    "vehicle": (0,     0, 220),   # red
    "bird":    (0,   220, 220),   # yellow: v3 non-turkey bird (published only if TRIGGER_CLASSES has bird)
    "candidate": (160, 160, 160), # grey: seen, not yet confirmed
}
DEFAULT_COLOR = (0, 255, 0)       # green fallback for unknown classes

BBOX_THICKNESS  = 2
FILL_ALPHA      = 0.25            # opacity of the filled box interior

FONT            = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE      = 0.65
FONT_THICKNESS  = 2               # foreground text stroke
OUTLINE_OFFSETS = [(-1,-1),(1,-1),(-1,1),(1,1)]  # 4-direction black outline
LABEL_PAD       = 4               # pixels of padding inside the label background rect
# ─────────────────────────────────────────────────────────────────────────────


class VisionObject:
    """
    Hosts camera feed and coordinates with laptop for CV processing.
    Applies RobotPose world-frame transform before publishing detections.
    """

    def __init__(
        self,
        VideoFeed_Vision_pub,
        VisionObject_Vision_pub,
        Simulated: bool = False,
        Verbose:   bool = False,
        debug_draw:  bool = False,
        debug_print: bool = False,
        Backend:     str | None = None,
    ):
        self._video_pub   = VideoFeed_Vision_pub
        self._detect_pub  = VisionObject_Vision_pub
        self.Verbose      = Verbose
        self.debug_draw   = debug_draw
        self.debug_print  = debug_print
        self.Simulated    = Simulated

        # In-process detection (no laptop): "hailo" on the robot, "pt" for laptop dev.
        # "laptop" keeps W26's path (boxes arrive on ports 8765/8766).
        self.Backend      = Backend or vcfg.BACKEND
        self.InProcess    = self.Backend in ("hailo", "pt")
        self._detector    = None
        self._confirmer   = None
        self._camera_model = None
        self._det_executor = None
        self.stats        = {"fps": 0.0, "infer_ms": 0.0, "frames": 0, "confirmed": 0}
        # F4 test log (TestLog.py): t_unix = after the model and confirmer ran on the frame,
        # frame_t_unix = when the frame came off the camera, turkey_boxes = this frame's raw turkey
        # boxes, confirmed = confirmed turkeys after this frame
        # frame_change = how many pixels changed a lot since the last frame (of 19,200 in a 160x120
        # grayscale copy, each by more than 25 of 255): the F4 start signal. Pulling the board off
        # the decoy makes it spike, independent of the model; camera noise and small auto-exposure
        # shifts stay near 0. A whole-frame average was tried first and was too weak: a board at 7 m
        # covers only a small patch of the picture (12-12).
        self._frame_log = TestLog.get("vision_frames", [
            "frame_t_unix", "frame", "turkey_boxes", "max_turkey_conf", "confirmed", "persons",
            "infer_ms", "frame_change"])
        self._prev_small = None
        # F5 / Perception Test 3 / F1 pixel-size log (12-12): one row per object per frame.
        # kind: turkey_box (raw model box, before confirming), turkey_confirmed, person.
        # bearing from the robot's straight-ahead (+ = left); range from the lens and from the
        # front bumper, by box height vs TURKEY_HEIGHT_M (blank for people: that math assumes a bird).
        self._object_log = TestLog.get("vision_objects", [
            "frame", "kind", "bearing_deg", "range_lens_m", "range_front_m", "conf", "box_h_px",
            "box_cx_px"])

        self._robot_pose      = np.array([0.0, 0.0, 0.0])
        self._robot_pose_lock = threading.Lock()

        self._latest_raw_frame: bytes | None = None
        self._raw_frame_lock = threading.Lock()

        self._latest_detections: list = []
        self._detections_lock = threading.Lock()

        self._video_clients: set = set()
        self._video_lock = None

        self._main_loop: asyncio.AbstractEventLoop = asyncio.get_event_loop()

        self._loop = asyncio.new_event_loop()
        self._loop_thread = threading.Thread(
            target=self._run_loop, daemon=True, name="VisionLoop"
        )
        self._loop_thread.start()
        self._stopped = False
        # Safety net for scripts that never call stop(): Python runs atexit handlers
        # before it tears down threads, so the Hailo is released cleanly either way.
        atexit.register(self.stop)

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------

    def stop(self, timeout: float = 5.0) -> None:
        """Stop the camera loop and both WebSocket servers, close the detector on its own
        thread, release the camera, and join the vision thread. Safe to call twice.

        Without this, the vision thread was still holding the Hailo streams when Python
        exited, and HailoRT's C++ threads aborted the process ("terminate called without
        an active exception", exit 134) on every --run-for stop and Ctrl-C."""
        if self._stopped:
            return
        self._stopped = True
        if self._loop_thread.is_alive() and not self._loop.is_closed():
            def _cancel_all():
                for t in asyncio.all_tasks(self._loop):
                    t.cancel()
            self._loop.call_soon_threadsafe(_cancel_all)
            self._loop_thread.join(timeout)
            if self._loop_thread.is_alive():
                print(f"[Vision] !!! vision thread still running after {timeout:g} s")
        self._close_detector()
        print("[Vision] Stopped.")

    def _close_detector(self) -> None:
        det, self._detector = self._detector, None
        ex = getattr(self, "_det_executor", None)
        self._det_executor = None
        if ex is None:
            return
        if det is not None:
            try:
                # the Hailo pipeline must be closed on the thread that created it
                ex.submit(det.close).result(timeout=5)
            except Exception as e:
                print(f"[Vision] detector close failed: {type(e).__name__}: {e}")
        ex.shutdown(wait=True)

    # ------------------------------------------------------------------
    # Cross-loop publish helper
    # ------------------------------------------------------------------

    def _publish_to_main(self, coro, label: str = "publish") -> None:
        future = asyncio.run_coroutine_threadsafe(coro, self._main_loop)
        try:
            future.result(timeout=1.0)
        except TimeoutError:
            print(f"[Vision] {label} timed out — data dropped")
        except Exception as e:
            print(f"[Vision] {label} error: {e}")

    # ------------------------------------------------------------------
    # RobotPose receiver
    # ------------------------------------------------------------------

    async def RobotPose_Receiver(self, pose_array):
        try:
            pose = np.asarray(pose_array, dtype=float).flatten()
            if pose.shape[0] != 3:
                print(f"[Vision] RobotPose bad shape: {pose.shape}")
                return
            with self._robot_pose_lock:
                self._robot_pose = pose
        except Exception as e:
            print(f"[Vision] RobotPose_Receiver error: {e}")

    # ------------------------------------------------------------------
    # World-frame transform
    # ------------------------------------------------------------------

    def _to_world(self, x_cam: float, y_cam: float):
        with self._robot_pose_lock:
            rx, ry, rtheta = self._robot_pose

        t     = rtheta + (math.pi / 2.0)
        cos_t = math.cos(t)
        sin_t = math.sin(t)

        world_x = rx + cos_t * x_cam + sin_t * y_cam
        world_y = ry - sin_t * x_cam + cos_t * y_cam
        return float(world_x), float(world_y)

    # ------------------------------------------------------------------
    # Pi-side annotation
    # ------------------------------------------------------------------

    def _annotate(self, frame: np.ndarray, detections: list) -> np.ndarray:
        """
        Draw per-class colored bounding boxes with:
          - Semi-transparent filled interior (FILL_ALPHA)
          - Solid border
          - Label on a filled background rect
          - Black outline pass on text for legibility at low JPEG quality
        """
        for det in detections:
            try:
                x1, y1, x2, y2 = map(int, det["bbox"])
                class_name      = det["class_name"]
                confidence      = det["confidence"]
                color           = CLASS_COLORS.get(class_name, DEFAULT_COLOR)
                label           = f"{class_name} {confidence:.2f}"

                # ── Semi-transparent fill ──────────────────────────────
                overlay = frame.copy()
                cv2.rectangle(overlay, (x1, y1), (x2, y2), color, cv2.FILLED)
                cv2.addWeighted(overlay, FILL_ALPHA, frame, 1 - FILL_ALPHA, 0, frame)

                # ── Solid border ───────────────────────────────────────
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, BBOX_THICKNESS)

                # ── Label background rect ──────────────────────────────
                (tw, th), baseline = cv2.getTextSize(
                    label, FONT, FONT_SCALE, FONT_THICKNESS
                )
                label_y  = max(y1 - 1, th + LABEL_PAD * 2)
                label_x1 = x1
                label_x2 = x1 + tw + LABEL_PAD * 2
                label_y1 = label_y - th - LABEL_PAD * 2
                label_y2 = label_y + baseline

                cv2.rectangle(
                    frame,
                    (label_x1, label_y1),
                    (label_x2, label_y2),
                    color, cv2.FILLED,
                )

                # ── Text: black outline pass then colored foreground ───
                text_x = x1 + LABEL_PAD
                text_y = label_y - LABEL_PAD

                for dx, dy in OUTLINE_OFFSETS:
                    cv2.putText(
                        frame, label,
                        (text_x + dx, text_y + dy),
                        FONT, FONT_SCALE, (0, 0, 0), FONT_THICKNESS + 1,
                        cv2.LINE_AA,
                    )

                cv2.putText(
                    frame, label,
                    (text_x, text_y),
                    FONT, FONT_SCALE, (255, 255, 255), FONT_THICKNESS,
                    cv2.LINE_AA,
                )

            except (KeyError, TypeError, ValueError) as e:
                print(f"[Vision] Annotation error for det={det}: {e}")

        return frame

    # ------------------------------------------------------------------
    # Event loop (loop B)
    # ------------------------------------------------------------------

    def _run_loop(self):
        asyncio.set_event_loop(self._loop)
        try:
            with contextlib.suppress(asyncio.CancelledError):
                self._loop.run_until_complete(self._async_main())
        finally:
            self._loop.close()

    async def _async_main(self):
        self._video_lock = asyncio.Lock()

        tasks = [self._start_detection_server()]
        # W26's frame stream (port 8765) only feeds the laptop-side detector. With detection on the
        # robot it stays closed, so the UI's own /camera view is the only way frames leave the robot
        # (12-13, his call, after the S4 privacy check). A fallback to the laptop path opens it then.
        if not self.InProcess:
            tasks.append(self._start_video_server())
        if not self.Simulated:
            tasks.append(self._camera_loop())

        await asyncio.gather(*tasks)

    # ------------------------------------------------------------------
    # Camera loop
    # ------------------------------------------------------------------

    async def _camera_loop(self):
        from Vision.UsbCamera import USBCamera
        cam = USBCamera()
        cam.open()
        cam.print_actual_settings()

        if self.InProcess:
            try:
                self._start_detector()
            except Exception as e:
                # e.g. hailo_platform missing in this Python (the UI venv on the Pi lacks it),
                # no HEF file, or the Hailo busy. Fall back to the laptop path, loudly.
                print(f"[Vision] !!! In-process detector failed ({type(e).__name__}: {e}). "
                      f"Falling back to laptop detections on port {DETECT_PORT}.")
                if vcfg.REQUIRE_DETECTOR:
                    # v3 (ui-enable --model v3): no laptop runs, so a fallback would mean a robot
                    # with no vision that looks fine in the UI. Stop vision instead (legacy audit 12-05).
                    cam.release()
                    raise RuntimeError("VISION_REQUIRE_DETECTOR=1 and the in-process detector "
                                       f"failed to load: {type(e).__name__}: {e}") from e
                self.InProcess = False
                asyncio.ensure_future(self._start_video_server())   # the laptop detector needs frames

        period = 1.0 / CAMERA_FPS
        loop   = asyncio.get_event_loop()
        print(f"[Vision] Camera loop running at {CAMERA_FPS} FPS")
        fail_since = None          # loop time of the first failed read in a row

        try:
            while True:
                t0 = loop.time()

                ret, frame = await loop.run_in_executor(None, cam.read)
                if not ret or frame is None:
                    # 12-03: the webcam dropped off USB and re-enumerated 41 s into a run; this loop
                    # kept reading the dead handle forever and the UI's video went dark. After
                    # CAMERA_REOPEN_S of failed reads, reopen /dev/video_camera (the udev name
                    # follows the camera to whichever port it comes back on), retrying each second.
                    if fail_since is None:
                        fail_since = loop.time()
                    elif loop.time() - fail_since >= CAMERA_REOPEN_S:
                        print(f"[Camera] no frames for {loop.time() - fail_since:.1f} s "
                              "(USB disconnect?) - reopening the camera")
                        cam.release()
                        tries = 0
                        while True:
                            tries += 1
                            try:
                                await loop.run_in_executor(None, cam.open)
                                print(f"[Camera] camera back after {tries} "
                                      f"tr{'y' if tries == 1 else 'ies'}")
                                break
                            except Exception as e:      # noqa: BLE001 -- not back yet
                                cam.release()
                                if tries == 1 or tries % 10 == 0:
                                    print(f"[Camera] reopen failed ({e}); retrying every 1 s")
                                await asyncio.sleep(1.0)
                        fail_since = None
                        continue
                    await asyncio.sleep(0.1)
                    continue
                fail_since = None

                if self.InProcess:
                    await self._detect_and_publish(frame, loop)

                with self._detections_lock:
                    detections = list(self._latest_detections)

                if detections:
                    frame = self._annotate(frame, detections)

                ok, buf = cv2.imencode(
                    ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]
                )
                if not ok:
                    continue

                jpeg = buf.tobytes()

                with self._raw_frame_lock:
                    self._latest_raw_frame = jpeg

                await self._broadcast_video(jpeg)

                if self._video_pub is not None:
                    await loop.run_in_executor(
                        None,
                        self._publish_to_main,
                        self._video_pub.publish(jpeg),
                        "VideoFeed publish",
                    )

                elapsed = loop.time() - t0
                await asyncio.sleep(max(0.0, period - elapsed))
        finally:
            cam.release()
            self._close_detector()

    # ------------------------------------------------------------------
    # In-process detection (replaces the laptop round trip)
    # ------------------------------------------------------------------

    def _start_detector(self):
        """Create the detector inside its own single worker thread. The Hailo pipeline
        must be created and used from the same thread, so every call goes through it."""
        from concurrent.futures import ThreadPoolExecutor
        from Vision.Confirm import Confirmer
        from Vision.Geometry import CameraModel
        from Vision.Detector import Detector

        self._det_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="Detector")
        self._detector = self._det_executor.submit(Detector, self.Backend).result()
        self._confirmer = Confirmer()
        self._camera_model = CameraModel()
        model = vcfg.HEF_PATH.name if self.Backend == "hailo" else vcfg.PT_PATH.name
        if self.Backend == "hailo" and vcfg.HEF_PATH == vcfg.HEF_OURS_V1 and not vcfg.HEF_OURS.exists():
            print(f"[Vision] !!! {vcfg.HEF_OURS.name} isn't in {vcfg.MODEL_DIR}; running {vcfg.HEF_OURS_V1.name}, "
                  "which reads people and other birds as turkeys")
        if self.Backend == "hailo" and vcfg.HEF_PATH == vcfg.HEF_W26 and not vcfg.HEF_OURS.exists():
            print(f"[Vision] !!! our model {vcfg.HEF_OURS.name} isn't in {vcfg.MODEL_DIR}; "
                  f"running W26's {vcfg.HEF_W26.name} instead")
        print(f"[Vision] In-process detector: backend={self.Backend}, model={model}, "
              f"bearing from {self._camera_model.source}, camera yaw {vcfg.CAMERA_YAW_DEG:+.1f} deg, "
              f"confirm {self._confirmer.k}-of-{self._confirmer.n}")

    async def _detect_and_publish(self, frame, loop):
        """Run the model on one frame, confirm, and publish DynamicObjects (contract C2).
        Publishes every frame, empty lists included, so the planner's lost-visual timer works.
        The frame never leaves memory (S4)."""
        t_capture = loop.time()
        t_frame = time.time()                 # wall clock, for the F4 test log (TestLog.py)
        small = cv2.cvtColor(cv2.resize(frame, (160, 120), interpolation=cv2.INTER_AREA),
                             cv2.COLOR_BGR2GRAY).astype(np.int16)
        change = 0 if self._prev_small is None else int(np.count_nonzero(
            np.abs(small - self._prev_small) > 25))
        self._prev_small = small
        dets, info = await loop.run_in_executor(self._det_executor, self._detector, frame)
        h, w = frame.shape[:2]

        # v3: VISION_TRIGGER_CLASSES=turkey,bird also sends merged bird detections to the planner
        turkeys = [d for d in dets if d.name in vcfg.TRIGGER_CLASSES]
        humans  = [d for d in dets if d.name == "person"]
        self._confirmer.update(turkeys, w, persons=humans)
        confirmed = self._confirmer.confirmed_tracks()
        # F4 verification log (12-12): one row per frame, numbers only (S4)
        self._frame_log.row(f"{t_frame:.3f}", self.stats["frames"] + 1, len(turkeys),
                            f"{max((d.conf for d in turkeys), default=0.0):.3f}",
                            len(confirmed), len(humans), f"{info['infer_ms']:.1f}",
                            change)
        frame_no = self.stats["frames"] + 1
        for kind, objs in (("turkey_box", turkeys), ("turkey_confirmed", confirmed), ("person", humans)):
            for o in objs:
                x1, y1, x2, y2 = o.box
                _, _, b, r = self._camera_model.locate(o.box)
                ranged = kind != "person"
                self._object_log.row(frame_no, kind, f"{math.degrees(b):.2f}",
                                     f"{r:.3f}" if ranged else "",
                                     f"{max(r - vcfg.CAMERA_SETBACK_M, 0.0):.3f}" if ranged else "",
                                     f"{o.conf:.3f}", f"{y2 - y1:.1f}", f"{(x1 + x2) / 2:.1f}")

        cam = self._camera_model
        turkey_local, confidence, ranges, overlay = [], [], [], []
        for tr in confirmed:
            x_cam, y_cam, bearing, range_m = cam.locate(tr.box)
            turkey_local.append([x_cam, y_cam, bearing])
            confidence.append(round(tr.conf, 3))
            # UI "Turkey Distance" card: from the robot's FRONT (12-08), not the lens
            ranges.append(round(max(float(range_m) - vcfg.CAMERA_SETBACK_M, 0.0), 2))
            overlay.append({"class_name": "turkey", "confidence": tr.conf, "bbox": list(tr.box)})
        human_local = []
        for d in humans:
            x_cam, y_cam, bearing, _ = cam.locate(d.box)
            human_local.append([x_cam, y_cam, bearing])
            overlay.append({"class_name": "person", "confidence": d.conf, "bbox": list(d.box)})
        # unconfirmed turkey candidates are drawn too, so the operator sees what the model sees
        # (off for an audience: config.SHOW_CANDIDATES, set by Main.py --ui present)
        if vcfg.SHOW_CANDIDATES:
            confirmed_ids = {id(t) for t in confirmed}
            for tr in self._confirmer.tracks:
                if id(tr) not in confirmed_ids and tr.hits and tr.hits[-1] == 1:
                    overlay.append({"class_name": "candidate", "confidence": tr.conf, "bbox": list(tr.box)})

        with self._detections_lock:
            self._latest_detections = overlay

        self.stats.update(fps=round(info["fps"], 1), infer_ms=round(info["infer_ms"], 1),
                          frames=self.stats["frames"] + 1,
                          confirmed=self.stats["confirmed"] + len(confirmed))

        await self._handle_detection_payload({
            "Turkeys": turkey_local,
            "Humans": human_local,
            "Ghosts": [],
            "Meta": {
                "t_capture": t_capture,
                "fps": self.stats["fps"],
                "confidence": confidence,
                # camera-only range per confirmed turkey: box height vs TURKEY_HEIGHT_M (Geometry)
                "range_m": ranges,
                "range_source": ["camera"] * len(turkey_local),
                "backend": self.Backend,
            },
        })

    # ------------------------------------------------------------------
    # Video WebSocket server  (port 8765)
    # ------------------------------------------------------------------

    async def _start_video_server(self):
        print(f"[Vision] Video WS → ws://0.0.0.0:{VIDEO_PORT}")
        async with websockets.serve(self._video_handler, "0.0.0.0", VIDEO_PORT):
            await asyncio.Future()

    async def _video_handler(self, ws: WebSocketServerProtocol, path: str = ""):
        async with self._video_lock:
            self._video_clients.add(ws)

        with self._raw_frame_lock:
            latest = self._latest_raw_frame
        if latest:
            try:
                await ws.send(latest)
            except Exception:
                pass

        print(f"[Vision] Video client connected: {ws.remote_address}")
        try:
            async for message in ws:
                raw = message if isinstance(message, str) else message.decode("utf-8")
                try:
                    payload = json.loads(raw)
                except (json.JSONDecodeError, UnicodeDecodeError) as e:
                    print(f"[Vision] BBoxes parse error: {e}")
                    continue

                if payload.get("Id") != "BBoxes":
                    print(f"[Vision] Unexpected payload Id on port {VIDEO_PORT}: {payload.get('Id')}")
                    continue

                with self._detections_lock:
                    self._latest_detections = payload.get("detections", [])

        except websockets.ConnectionClosed:
            pass
        finally:
            async with self._video_lock:
                self._video_clients.discard(ws)
            with self._detections_lock:
                self._latest_detections = []
            print(f"[Vision] Video client disconnected: {ws.remote_address}")

    async def _broadcast_video(self, jpeg: bytes):
        async with self._video_lock:
            clients = list(self._video_clients)
        if not clients:
            return

        async def _send(ws):
            try:
                await asyncio.wait_for(ws.send(jpeg), timeout=0.3)
            except (asyncio.TimeoutError, websockets.ConnectionClosed):
                pass
            except Exception as e:
                print(f"[Vision] Broadcast error: {e}")

        await asyncio.gather(*[_send(ws) for ws in clients])

    # ------------------------------------------------------------------
    # Detection WebSocket server  (port 8766) — unchanged
    # ------------------------------------------------------------------

    async def _start_detection_server(self):
        print(f"[Vision] Detection WS → ws://0.0.0.0:{DETECT_PORT}")
        async with websockets.serve(self._detection_handler, "0.0.0.0", DETECT_PORT):
            await asyncio.Future()

    async def _detection_handler(self, ws: WebSocketServerProtocol, path: str = ""):
        print(f"[Vision] Detection client connected: {ws.remote_address}")
        try:
            async for message in ws:
                raw = message if isinstance(message, str) else message.decode()
                try:
                    payload = json.loads(raw)
                    await self._handle_detection_payload(payload)
                except Exception as e:
                    print(f"[Vision] Detection parse error: {e}")
        except websockets.ConnectionClosed:
            pass
        finally:
            print(f"[Vision] Detection client disconnected: {ws.remote_address}")

    async def _handle_detection_payload(self, payload: dict):
        """
        Receives camera-local DynamicObjects payload from laptop on port 8766.
        Applies world-frame transform, publishes to VisionObject_Vision_pub.
        Unchanged from original.
        """
        turkeys_local = payload.get("Turkeys", [])
        humans_local  = payload.get("Humans",  [])
        ghosts_local  = payload.get("Ghosts",  [])

        def _transform(entries):
            out = []
            for entry in entries:
                if len(entry) < 3:
                    continue
                x_cam, y_cam, angle_rad = entry[0], entry[1], entry[2]
                wx, wy = self._to_world(x_cam, y_cam)
                out.append([round(wx, 4), round(wy, 4), round(angle_rad, 6)])
            return out

        world_payload = {
            "Id":      "DynamicObjects",
            "Turkeys": _transform(turkeys_local),
            "Humans":  _transform(humans_local),
            "Ghosts":  _transform(ghosts_local),
        }
        if "Meta" in payload:
            world_payload["Meta"] = payload["Meta"]

        if self.Verbose:
            print(
                f"[Vision] Publishing — "
                f"Turkeys={len(world_payload['Turkeys'])} "
                f"Humans={len(world_payload['Humans'])}"
            )

        if self._detect_pub is not None:
            loop_b = asyncio.get_event_loop()
            await loop_b.run_in_executor(
                None,
                self._publish_to_main,
                self._detect_pub.publish(world_payload),
                "Detection publish",
            )