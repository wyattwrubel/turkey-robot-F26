"""
Vision/config.py: one place for every perception setting (DR2 plan, contract C9).

Other modules read from here instead of keeping their own copies. The zig-zag
planner reads HFOV_DEG from this file.

Any value can be overridden with an environment variable of the same name,
prefixed VISION_ (for example VISION_BACKEND=pt), so laptop dev and the robot
use the same code without edits.
"""

import os
from pathlib import Path


def _env(name, default, cast=str):
    v = os.environ.get(f"VISION_{name}")
    return default if v is None else cast(v)


# ── Camera ────────────────────────────────────────────────────────────────────
CAMERA_DEVICE = _env("CAMERA_DEVICE", "/dev/video_camera")
CAMERA_WIDTH  = _env("CAMERA_WIDTH", 640, int)
CAMERA_HEIGHT = _env("CAMERA_HEIGHT", 480, int)
CAMERA_FPS    = _env("CAMERA_FPS", 30, int)      # the camera does MJPG 30 fps at every size (measured 11-13)
CAMERA_FOURCC = "MJPG"
JPEG_QUALITY  = 80                                # UI stream only; frames are never written to disk (C10)

# Horizontal field of view, fitted from the bearing DoE (70 runs, 2026-11-18; see
# tests/bearing_doe/summary.txt): 66.2 deg. It replaced the 60 deg placeholder; W26 assumed
# 102 deg and never measured it. Override with VISION_HFOV_DEG.
HFOV_DEG = _env("HFOV_DEG", 66.2, float)

# How far the camera is turned from the robot's straight-ahead, deg, + = aimed LEFT (12-07: a
# teammate mounted it turned a little). Added to every bearing, so turkey/person bearings and the
# head's aim are relative to the robot, not the lens. Measure it with bench/bearing_doe.py
# --frame robot (its analyze step prints the value to set). Override with VISION_CAMERA_YAW_DEG.
# Measured 12-07 ~23:59 (decoy straight ahead at 1.5 m and 3 m from the lens read +7 deg at both):
# the camera is aimed ~7 deg RIGHT. UI rounds to whole degrees, so +-0.5.
CAMERA_YAW_DEG = _env("CAMERA_YAW_DEG", -7.0, float)

# Checkerboard calibration (fx, fy, cx, cy, dist) written by bench/camera_char.py.
# If the file doesn't exist, geometry falls back to a pinhole model from HFOV_DEG.
CALIB_DIR  = Path(__file__).resolve().parent / "calib"
CALIB_PATH = CALIB_DIR / f"camera_{CAMERA_WIDTH}x{CAMERA_HEIGHT}.json"

# ── Detector ──────────────────────────────────────────────────────────────────
# "hailo": in-process on the Hailo-8L (robot, system Python with hailo_platform)
# "pt":    in-process with Ultralytics (laptop dev, recorded video; slow on the Pi CPU)
# "laptop": W26's path, boxes arrive from a laptop on ports 8765/8766 (fallback)
BACKEND = _env("BACKEND", "hailo")
# 1 = a detector that fails to load stops vision instead of falling back to the laptop path
# (which nothing serves on the robot). Default 0, today's behavior; ui-enable --model v3 sets 1.
REQUIRE_DETECTOR = bool(_env("REQUIRE_DETECTOR", 0, int))

MODEL_DIR = Path(_env("MODEL_DIR", str(Path.home() / "ME450" / "Sandbox" / "hef")))
# W26's turkey_640_v4.hef = turkey_640.pt compiled with split heads (box + class per stride).
# Checked on the robot 11-13 against turkey_640.pt: 100% of boxes matched, IoU 0.956, conf +0.003
# (3 images). The single-output HEFs (turkey_640.hef, best640_hailo8l.hef) lose every class score
# to uint8 quantization and detect nothing; don't use them.
# Two models, named by team and semester (F26 = us, W26 = last spring's ME 450 teams):
# f26_turkey_v1.hef = OUR fine-tune (ENA24 + Open Images) of W26's turkey_640.pt, compiled 11-16 with
# Vision/training/hailo_kit.py + hailo_compile_split.ipynb (Colab CPU, DFC 3.34; loads on HailoRT 4.23).
# On the robot's Hailo, 67 held-out Open Images photos (94 turkeys): AP50 0.893 vs W26's 0.562,
# recall@0.25 0.830 vs 0.436, precision 0.876 vs 0.932; live on the camera both ~28 fps, 0 false
# turkeys in 1,277 lab frames. Its lower precision is mostly real turkeys Open Images didn't label
# (8 of its 11 'false' boxes; 3 real mistakes: a pebble, a hen, a fence object).
# f26_turkey_v2.hef (default since 11-17) = v1's data plus Open Images people, other birds (Open Images
# and ENA24) as negatives, camera-degraded copies and small distant turkeys; built by
# Vision/training/v2_build.py + train_v2.py, compiled at optimization level 1. v1 read people and other
# birds as turkeys. On the robot's Hailo, same 562 held-out photos, turkey threshold 0.30: people photos
# with a turkey box 0.7% (v1 24.7%, W26 2.0%), bird photos 4.4% (v1 60.0%, W26 31.1%); turkey AP50
# 0.871 (v1 0.929, W26 0.554), recall 0.79 / precision 0.95 (v1 0.86 / 0.92). Same speed (~39 ms/image).
# Model files aren't in git: use v2 if it's on this machine, else v1, else W26's turkey_640_v4.hef.
HEF_OURS    = MODEL_DIR / "f26_turkey_v2.hef"
HEF_OURS_V1 = MODEL_DIR / "f26_turkey_v1.hef"
HEF_W26     = MODEL_DIR / "turkey_640_v4.hef"
HEF_PATH  = Path(_env("HEF_PATH", str(next((h for h in (HEF_OURS, HEF_OURS_V1) if h.exists()), HEF_W26))))
PT_PATH   = Path(_env("PT_PATH", str(MODEL_DIR / "turkey_1280.pt")))          # W26 baseline weights
PT_IMGSZ  = _env("PT_IMGSZ", 640, int)                                         # baseline runs 1280 weights at 640

# v3 (f26_turkey_v3.hef, model S2d, YOLOv8s): 4 classes, 0 turkey, 1 person, 2 vehicle, 3 bird.
# Trained hierarchically (a turkey also scores as bird), compiled with 16-bit class-score outputs;
# decoded by yolo_decode.decode_split_dfl (picked automatically from the 64-channel box heads).
# On the 8-bit emulation at 0.25 (CV/greatlakes/RUNLOG.md 12-05): T1 AP50 0.903, birds called
# turkey 1.3%, people called turkey 0.67%, 16 px turkeys found 0.58. Not the default until it
# passes the Pi gates (CV/V3-NOW.md): ui-enable --model v3 selects it.
HEF_V3 = MODEL_DIR / "f26_turkey_v3.hef"

# Which model class ids mean "turkey", "person" and "bird". W26's models: 0 turkey,
# 1 person, 2 vehicle. COCO models (dev only): 14 bird, 0 person.
# "auto" (default) picks v3 for a HEF whose name contains "v3", else w26.
# A class set's "conf" entries override CONF_THRESH for that model, unless the
# matching VISION_CONF_* variable is set.
MODEL_CLASSES = _env("MODEL_CLASSES", "auto")
CLASS_SETS = {
    "w26":  {"names": {0: "turkey", 1: "person", 2: "vehicle"}, "turkey": {0}, "person": {1}},
    "coco": {"names": {14: "turkey", 0: "person"}, "turkey": {14}, "person": {0}},
    # v3 was gated at 0.25 (V3-DESIGN 15.5). Turkey runs at 0.15 on the robot (12-06): on the 8-bit
    # test sets people with a turkey box stay at 0.7% while 16 px turkeys found go 0.72 -> 0.81, and
    # the Pi's chip scores above the emulation. Bird stays 0.25 and is not a trigger: making bird a
    # trigger raises people-triggered photos to 5 to 9% (CV/greatlakes/RUNLOG.md 12-06).
    # Person 0.50 on v3 and v3.1 (12-07; Wyatt saw people missed at W26's 0.80 and tried 0.70): on
    # 8-bit predictions over 954 labeled people, recall 0.01 at 0.80, 0.09 at 0.70 (v3.1 0.11),
    # 0.13 at 0.65, 0.29 at 0.50 (v3.1 0.28), with a person box on 0 (v3) / 1 (v3.1) of 631
    # person-free images at 0.50. Persons only feed the nav map and the overlay.
    # Turkey stays 0.15 (Wyatt's 0.10 was a test; 0.10 is below the measured points).
    "v3":   {"names": {0: "turkey", 1: "person", 2: "vehicle", 3: "bird"},
             "turkey": {0}, "person": {1}, "bird": {3},
             "conf": {"turkey": 0.15, "bird": 0.25, "person": 0.50}},
    # v3.2 (f26_turkey_v3_2.hef, 12-07): v3 plus a 5th class "decoy" trained on robot-camera decoy photos. A decoy
    # box counts as a turkey (DECOY_AS_TURKEY); a turkey box and a decoy box on one object merge into one.
    # Decoy threshold must stay >= turkey's, or merge_turkey_bird would demote a merged decoy to bird.
    # Decoy 0.30 (12-07, Karthik): on v3.2's 8-bit predictions people photos with a turkey or decoy box go 6/150
    # at 0.15 -> 3/150 at 0.30, while decoy hits on the robot-camera test set stay 12/15 (real hits score 0.7-0.94).
    "v32":  {"names": {0: "turkey", 1: "person", 2: "vehicle", 3: "bird", 4: "decoy"},
             "turkey": {0}, "person": {1}, "bird": {3}, "decoy": {4},
             "conf": {"turkey": 0.15, "bird": 0.25, "person": 0.50, "decoy": 0.30}},
}
# 1 = a decoy detection is published as a turkey (expo). 0 = decoy boxes are dropped (real turkeys only).
DECOY_AS_TURKEY = bool(_env("DECOY_AS_TURKEY", 1, int))
# A turkey box overlapping a person box earns no evidence in Confirm (12-07 audit: no veto existed).
PERSON_VETO = bool(_env("PERSON_VETO", 1, int))
PERSON_VETO_IOU = 0.3


def class_set_for(hef_path=None, classes=None):
    """Class set name for a model: an explicit name wins, then MODEL_CLASSES, else auto."""
    name = classes or MODEL_CLASSES
    if name != "auto":
        return name
    stem = Path(hef_path).stem if hef_path is not None else ""
    if "v3_2" in stem or "v3_3" in stem:   # checked first: "v3" would match too and drop the decoy class
        return "v32"
    return "v3" if "v3" in stem else "w26"

# Per-class confidence thresholds. W26 deployed turkey 0.30, person 0.80, vehicle 0.95.
CONF_THRESH = {
    "turkey": _env("CONF_TURKEY", 0.30, float),
    "person": _env("CONF_PERSON", 0.80, float),
    "vehicle": 0.95,
    "bird": _env("CONF_BIRD", 0.25, float),
    "decoy": _env("CONF_DECOY", 0.30, float),     # v3.2 decoy class; keep >= turkey
}
DECODE_CONF = min(CONF_THRESH.values())     # floor used inside the decoder before per-class filtering

# v3 turkey-bird merge (V3-DESIGN 11.3): a turkey box and a bird box on the same animal (IoU over
# this) become one detection, named turkey if its turkey score passes CONF_THRESH["turkey"], else bird.
MERGE_IOU = 0.7
# Which classes go into the published Turkeys list: "turkey" (default, today's behavior) or "turkey,bird".
TRIGGER_CLASSES = set(_env("TRIGGER_CLASSES", "turkey").split(","))

# ── Confirmation (replaces W26's pass-through filter) ────────────────────────
# A track is confirmed when it was seen in at least CONFIRM_K of its last
# CONFIRM_N processed frames. Size these to the measured onboard fps so a
# confirm lands well inside 1 s (F4) and the planner's 1.5 s lost-bird window.
CONFIRM_K = _env("CONFIRM_K", 3, int)
CONFIRM_N = _env("CONFIRM_N", 5, int)
TRACK_GATE = 0.15        # max centroid jump between frames, as a fraction of image width
TRACK_DROP_MISSES = 5    # forget a track after this many frames without a match

# Draw unconfirmed turkey candidates (grey boxes) into the video. On by default, so the operator
# sees what the model sees; Main.py --ui present turns it off for an audience, where a grey box on a
# person reads as a detection. Read on every frame, so it can be changed at runtime.
SHOW_CANDIDATES = bool(_env("SHOW_CANDIDATES", 1, int))

# ── Camera-only range (fallback until the LiDAR gives range along the bearing) ─
# Height the range math assumes for every confirmed "turkey": distance = focal length x this / box
# height in pixels, from the LENS (0.146 m behind the robot's front). Default since 12-12 (his call):
# a real wild turkey, 0.75 m (W26's assumed bird height). This was 0.36 (the decoy) from 12-07 to 12-12.
#
# ── TESTING ON THE DECOY: use 0.349 (ui-enable --decoy sets it) ────────────────────────────────────
# The team's turkey decoy is 1 ft (0.305 m) floor to top of head (Wyatt's tape, 12-07). The box isn't
# exactly floor to head, so the height to use is an effective one, fitted from measurements.
# History: 0.37 from the 12-07 shots at 1.5 and 3.0 m; 0.36 from a 3-point check on 12-08 (0.375,
# 0.363, 0.352). On 12-13 the F4 test put the decoy at 7.0 m and it read 5.76 m (-18%): the model's
# boxes run a few pixels taller than the decoy, which matters once the decoy is only ~25 px tall.
# Fit on all four measurements (1.50, 1.62, 3.00, 7.00 m from the lens; box 122.7, 106.8, 59.4,
# 30.7 px), model box_h = fy * H / d + BOX_PAD_PX: H = 0.349 m, BOX_PAD_PX = 4.5. Errors went from
# -4.0/+2.4/-0.8/-17.8% to -3.5/+3.5/+4.0/-6.6%. Only the 7 m point pins down the far end, so
# re-fit with more distances before trusting it past ~7 m. For decoy tests use
# `ui-enable --decoy`, or start Main.py with VISION_TURKEY_HEIGHT_M=0.349.
TURKEY_HEIGHT_M = _env("TURKEY_HEIGHT_M", 0.75, float)
# Pixels the model's boxes run taller than the object (12-13 fit above). Applies to every box; it
# was fitted on the decoy only, so for a real turkey it is an assumption, not a measurement.
BOX_PAD_PX = _env("BOX_PAD_PX", 4.5, float)
# Camera lens to the robot's front bumper (his tape, 12-07: 5.75 in). The UI distance subtracts it.
CAMERA_SETBACK_M = _env("CAMERA_SETBACK_M", 0.146, float)
