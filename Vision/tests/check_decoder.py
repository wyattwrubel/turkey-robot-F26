"""Checks for cv/v8-decoder (v3, YOLOv8s DFL split heads). No hardware needed. From the repo root:
   python Vision/tests/check_decoder.py [decoder_fixture.npz]

1. synthetic DFL heads: a known box comes back at the right place and class
2. multi-label: one cell over threshold for turkey and bird gives both, class-aware NMS keeps both
3. layout detection: 64-channel box heads pick the DFL path; YOLO26 4-channel heads keep the old path
4. turkey-bird merge (V3-DESIGN 11.3) and the v3 class set / thresholds
5. optional: raw 8-bit-emulated outputs of the real S2d HEF (made on Great Lakes from the compiled
   HAR) decoded here vs the compile gate's reference decoder: same boxes, IoU >= 0.99, score within 0.01
"""
import os, sys

import numpy as np

sys.path.insert(0, os.getcwd())
from Vision import config
from Vision.yolo_decode import REG_MAX, box_iou, decode_split, decode_split_dfl, is_dfl

fails = 0


def check(name, ok, detail=""):
    global fails
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
    fails += 0 if ok else 1


def logit(p):
    return np.log(p / (1 - p))


def heads(nc=4, net=640, cells=()):
    """Empty DFL heads for strides 8/16/32 (80, 40, 20 cells). cells: (stride, i, j, ltrb, {cls: p})."""
    outs = {}
    for s in (8, 16, 32):
        n = net // s
        box = np.zeros((n, n, 4 * REG_MAX), np.float32)
        cls = np.full((n, n, nc), logit(0.001), np.float32)
        outs[s] = [box, cls]
    for s, i, j, ltrb, probs in cells:
        box, cls = outs[s]
        for side, d in enumerate(ltrb):           # one-hot bin at integer distance d (in cells)
            v = np.full(REG_MAX, -20.0, np.float32); v[int(d)] = 20.0
            box[i, j, side * REG_MAX:(side + 1) * REG_MAX] = v
        for k, p in probs.items():
            cls[i, j, k] = logit(p)
    flat = []
    for s in (32, 8, 16):                          # any order
        flat += outs[s][::-1]
    return flat


# 1. synthetic box: stride 16, cell (i=10, j=20), distances l=2 t=3 r=4 b=5 cells
outs = heads(cells=[(16, 10, 20, (2, 3, 4, 5), {0: 0.9})])
b, s, c = decode_split_dfl(outs, (640, 640), 0.25)
exp = np.array([(20.5 - 2) * 16, (10.5 - 3) * 16, (20.5 + 4) * 16, (10.5 + 5) * 16])
check("one box decoded", len(b) == 1, str(len(b)))
check("box position (DFL expectation)", len(b) == 1 and np.abs(b[0] - exp).max() < 0.01, f"{b[0] if len(b) else None} vs {exp}")
check("class and score", len(b) == 1 and c[0] == 0 and abs(s[0] - 0.9) < 1e-4)
check("below threshold gives nothing", len(decode_split_dfl(heads(), (640, 640), 0.25)[0]) == 0)

# 2. multi-label: turkey 0.8 and bird 0.7 on one cell -> two boxes; same class duplicate suppressed
outs = heads(cells=[(8, 40, 40, (3, 3, 3, 3), {0: 0.8, 3: 0.7}),
                    (8, 40, 41, (3, 3, 3, 3), {0: 0.6})])
b, s, c = decode_split_dfl(outs, (640, 640), 0.25)
check("multi-label keeps turkey and bird", sorted(c.tolist()) == [0, 3], str(c.tolist()))
check("sorted by score", list(s) == sorted(s, reverse=True))

# 3. layout detection
check("is_dfl on v3 heads", is_dfl(heads()))
yolo26 = [np.zeros((80, 80, 4), np.float32), np.full((80, 80, 3), -9, np.float32)]
check("YOLO26 heads are not DFL", not is_dfl(yolo26))
check("old decode_split still runs", len(decode_split(yolo26, (640, 640), 0.25)[0]) == 0)

# 4. merge and class set
from Vision.Detector import Detection, merge_turkey_bird
t = Detection(0, "turkey", 0.6, (100, 100, 140, 160), {"turkey": 0.6})
bd = Detection(3, "bird", 0.8, (101, 99, 141, 161), {"bird": 0.8})
other = Detection(3, "bird", 0.5, (400, 100, 420, 120), {"bird": 0.5})
m = merge_turkey_bird([t, bd, other], 0.25)
check("merge: one turkey + the far bird", sorted(d.name for d in m) == ["bird", "turkey"], str([d.name for d in m]))
check("merge keeps both scores", any(d.name == "turkey" and d.scores.get("bird") == 0.8 for d in m))
check("v3 class set auto from HEF name", config.class_set_for("/x/f26_turkey_v3.hef") == "v3"
      and config.class_set_for("/x/f26_turkey_v2.hef") == "w26")
cs = config.CLASS_SETS["v3"]
check("v3: bird id 3, turkey 0.15", cs["bird"] == {3} and cs["conf"]["turkey"] == 0.15)
check("bird threshold exists", "bird" in config.CONF_THRESH)

# 6. v3.2 (12-07): decoy class set, decoy -> turkey merge, person veto
check("v3.2 HEF name -> class set v32 (not v3)", config.class_set_for("/x/f26_turkey_v3_2.hef") == "v32"
      and config.class_set_for("/x/f26_turkey_v3_3.hef") == "v32"
      and config.class_set_for("/x/f26_turkey_v3_3_gated.hef") == "v32"
      and config.class_set_for("/x/f26_turkey_v3_1.hef") == "v3")
c32 = config.CLASS_SETS["v32"]
check("v32: 5 names, decoy 4, decoy threshold >= turkey", len(c32["names"]) == 5 and c32["decoy"] == {4}
      and c32["conf"]["decoy"] >= c32["conf"]["turkey"])
from Vision.Detector import Detection, merge_turkey_decoy
t = Detection(0, "turkey", 0.30, (100, 100, 200, 200), {"turkey": 0.30})
d = Detection(4, "decoy", 0.60, (102, 101, 201, 199), {"decoy": 0.60})
lone = Detection(4, "decoy", 0.40, (400, 300, 450, 340), {"decoy": 0.40})
m = merge_turkey_decoy([t, d, lone])
check("decoy on a turkey box merges into one turkey (higher score kept)", sum(x.name == "turkey" for x in m) == 2
      and not any(x.name == "decoy" for x in m) and max(x.conf for x in m) == 0.60)
from Vision.Confirm import Confirmer
cf = Confirmer(k=1, n=1)
p = Detection(1, "person", 0.9, (90, 50, 220, 260), {})
cf.update([Detection(0, "turkey", 0.5, (120, 120, 180, 180), {})], 640, now=0.0, persons=[p])
check("person veto: a turkey box on a person earns no evidence", len(cf.tracks) == 0)
cf.update([Detection(0, "turkey", 0.5, (400, 300, 450, 340), {})], 640, now=0.1, persons=[p])
check("person veto leaves a turkey away from people alone", len(cf.tracks) == 1)
check("v3: person 0.50 (12-07), w26 models keep CONF_THRESH's 0.80",
      cs["conf"].get("person") == 0.50 and "conf" not in config.CLASS_SETS["w26"])

import math  # noqa: E402
from Vision.Geometry import CameraModel  # noqa: E402
_cm0 = CameraModel(640, 480, hfov_deg=66.2, calib_path="/nonexistent", yaw_deg=0.0)
_cm3 = CameraModel(640, 480, hfov_deg=66.2, calib_path="/nonexistent", yaw_deg=3.0)
check("camera yaw: -7 by default (measured 12-07); image centre = 0 deg; a camera aimed 3 deg left adds +3 deg",
      config.CAMERA_YAW_DEG == -7.0 and abs(_cm0.bearing(320)) < 1e-12
      and abs(math.degrees(_cm3.bearing(320)) - 3.0) < 1e-9
      and abs(math.degrees(_cm3.bearing(100) - _cm0.bearing(100)) - 3.0) < 1e-9)
check("camera yaw: locate() puts the turkey's side offset in the robot frame",
      _cm3.locate((300, 200, 340, 280))[2] > _cm0.locate((300, 200, 340, 280))[2])

# 5. real HEF outputs (8-bit emulation) vs the compile gate's reference decoder
if len(sys.argv) > 1:
    z = np.load(sys.argv[1])
    outs = [z[k] for k in sorted(k for k in z.files if k.startswith("out"))]
    n, worst_iou, worst_s, count_ok = len(z["files"]), 1.0, 0.0, 0
    for j in range(n):
        b, s, c = decode_split_dfl([o[j] for o in outs], (640, 640), 0.25)
        ref = z[f"ref{j}"]                       # rows: cls, score, x1, y1, x2, y2 (letterboxed px)
        count_ok += len(b) == len(ref)
        for row in ref:
            cand = [k for k in range(len(b)) if c[k] == int(row[0])]
            best = max(cand, key=lambda k: box_iou(b[k], row[2:6]), default=None)
            if best is None:
                worst_iou = 0.0; continue
            worst_iou = min(worst_iou, box_iou(b[best], row[2:6]))
            worst_s = max(worst_s, abs(s[best] - row[1]))
    check("real HEF: box count matches reference", count_ok == n, f"{count_ok}/{n} images")
    check("real HEF: worst IoU >= 0.99", worst_iou >= 0.99, f"{worst_iou:.4f}")
    check("real HEF: score within 0.01", worst_s <= 0.01, f"{worst_s:.4f}")
else:
    print("[SKIP] real HEF comparison (pass decoder_fixture.npz)")

print("ALL PASS" if fails == 0 else f"{fails} FAILED")
sys.exit(1 if fails else 0)
