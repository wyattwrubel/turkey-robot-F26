"""
Vision/Detector.py: run the detection model on the robot (no laptop).

    det = Detector()                 # backend from Vision/config.py
    detections, info = det(frame)    # frame: BGR uint8 numpy array, kept in memory only
    det.close()

Backends:
  "hailo": the Hailo-8L. Needs the system Python on the Pi (/usr/bin/python3),
           which has hailo_platform 4.23. Opens the device once per process.
  "pt":    Ultralytics on CPU. For laptop dev on recorded video, and for scoring
           W26's baseline (turkey_1280.pt at 640) offline.

Threading: the Hailo pipeline must be created and used from the same thread.
VisionObject creates the Detector inside its single detection worker thread
and only calls it from there.
"""

import contextlib
import time
import os
from dataclasses import dataclass, field

import cv2
import numpy as np

from Vision import config
from Vision.yolo_decode import (box_iou, decode, decode_split, decode_split_dfl, guess_layout, is_dfl,
                                letterbox, unletterbox)


@dataclass
class Detection:
    cls: int              # model class id
    name: str             # "turkey" | "person" | "bird" (v3) | other
    conf: float
    box: tuple            # x1, y1, x2, y2 in image pixels
    scores: dict = field(default_factory=dict)   # v3 merge keeps both: {"turkey": s, "bird": s}


class _HailoBackend:
    def __init__(self, hef_path, conf):
        from hailo_platform import (HEF, VDevice, HailoStreamInterface, ConfigureParams,
                                    InputVStreamParams, OutputVStreamParams, FormatType,
                                    InferVStreams)
        self.conf = conf
        self.hef = HEF(str(hef_path))
        self._stack = contextlib.ExitStack()
        self.device = self._stack.enter_context(VDevice())
        cfg = ConfigureParams.create_from_hef(hef=self.hef, interface=HailoStreamInterface.PCIe)
        self.ng = self.device.configure(self.hef, cfg)[0]
        inp = self.hef.get_input_vstream_infos()[0]
        self.input_name = inp.name
        self.in_h, self.in_w = inp.shape[0], inp.shape[1]
        outs = self.hef.get_output_vstream_infos()
        self.output_names = [o.name for o in outs]
        # several outputs = split heads (box + class per stride); one output = raw/e2e/nms
        self.split = len(outs) > 1
        ip = InputVStreamParams.make(self.ng, format_type=FormatType.UINT8)
        op = OutputVStreamParams.make(self.ng, format_type=FormatType.FLOAT32)
        self._stack.enter_context(self.ng.activate(self.ng.create_params()))
        self.pipe = self._stack.enter_context(InferVStreams(self.ng, ip, op))
        self.layout = None

    def __call__(self, bgr):
        lb, r, pad = letterbox(bgr, (self.in_h, self.in_w))
        rgb = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB)
        res = self.pipe.infer({self.input_name: rgb[np.newaxis]})
        if self.split:
            outs = list(res.values())
            if self.layout is None:
                self.layout = "split_dfl" if is_dfl(outs) else "split"
            dec = decode_split_dfl if self.layout == "split_dfl" else decode_split
            boxes, scores, classes = dec(outs, (self.in_w, self.in_h), self.conf)
        else:
            out = res[self.output_names[0]]
            if self.layout is None:
                self.layout = guess_layout(out)
            boxes, scores, classes = decode(out, self.layout, (self.in_w, self.in_h), self.conf)
        boxes = unletterbox(boxes, r, pad, (bgr.shape[1], bgr.shape[0]))
        return boxes, scores, classes

    def close(self):
        self._stack.close()


class _PtBackend:
    def __init__(self, pt_path, imgsz, conf):
        from ultralytics import YOLO
        self.model, self.imgsz, self.conf = YOLO(str(pt_path)), imgsz, conf

    def __call__(self, bgr):
        r = self.model.predict(bgr, imgsz=self.imgsz, conf=self.conf, verbose=False)[0]
        b = r.boxes
        return b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(int)

    def close(self):
        pass


def merge_turkey_decoy(dets, iou=None):
    """v3.2: a decoy box becomes a turkey box (the robot counts the decoy as a turkey). A decoy box on the same
    object as a turkey box (IoU over config.MERGE_IOU) merges into it: one object, one track, higher score kept."""
    iou = config.MERGE_IOU if iou is None else iou
    turkeys = [d for d in dets if d.name == "turkey"]
    keep = [d for d in dets if d.name != "decoy"]
    for dc in (d for d in dets if d.name == "decoy"):
        best, bt = 0.0, None
        for t in turkeys:
            v = box_iou(t.box, dc.box)
            if v > best:
                best, bt = v, t
        if bt is not None and best > iou:
            bt.scores["decoy"] = dc.conf
            if dc.conf > bt.conf:
                bt.conf, bt.box = dc.conf, dc.box
        else:
            dc.name = "turkey"; dc.scores = {"decoy": dc.conf}
            keep.append(dc); turkeys.append(dc)
    return keep


def merge_turkey_bird(dets, turkey_thresh, iou=None):
    """V3-DESIGN 11.3: a turkey box and a bird box on the same animal (IoU over config.MERGE_IOU)
    become one detection, turkey if its turkey score passes turkey_thresh, else bird; both scores
    are kept. The hierarchical model scores a turkey as bird too, so without this one animal would
    publish twice."""
    iou = config.MERGE_IOU if iou is None else iou
    turkeys = [d for d in dets if d.name == "turkey"]
    birds = [d for d in dets if d.name == "bird"]
    used = set()
    for t in turkeys:
        best, bi = 0.0, None
        for i, b in enumerate(birds):
            if i in used:
                continue
            v = box_iou(t.box, b.box)
            if v > best:
                best, bi = v, i
        if bi is not None and best > iou:
            used.add(bi)
            t.scores["bird"] = birds[bi].scores.get("bird", birds[bi].conf)
            if t.conf < turkey_thresh:          # can't happen after per-class filtering; kept for clarity
                t.name, t.conf = "bird", birds[bi].conf
    return [d for d in dets if d.name != "bird"] + [b for i, b in enumerate(birds) if i not in used]


class Detector:
    def __init__(self, backend=None, hef_path=None, pt_path=None, classes=None):
        self.backend_name = backend or config.BACKEND
        hef = hef_path or config.HEF_PATH
        self.class_set = config.class_set_for(hef if self.backend_name == "hailo" else None, classes)
        cs = config.CLASS_SETS[self.class_set]
        self.names, self.turkey_ids, self.person_ids = cs["names"], cs["turkey"], cs["person"]
        self.bird_ids = cs.get("bird", set())
        self.decoy_ids = cs.get("decoy", set()) if config.DECOY_AS_TURKEY else set()
        self._all_ids = set(self.names)
        # per-model thresholds: the class set's "conf" wins unless VISION_CONF_<NAME> is set
        self.thresh = dict(config.CONF_THRESH)
        for k, v in cs.get("conf", {}).items():
            if f"VISION_CONF_{k.upper()}" not in os.environ:
                self.thresh[k] = v
        decode_conf = min(self.thresh[k] for k in ("turkey", "person", "bird", "decoy") if k in self.thresh)
        if self.backend_name == "hailo":
            self._b = _HailoBackend(hef, decode_conf)
        elif self.backend_name == "pt":
            self._b = _PtBackend(pt_path or config.PT_PATH, config.PT_IMGSZ, decode_conf)
        else:
            raise ValueError(f"Detector backend must be 'hailo' or 'pt', got {self.backend_name!r}")
        if self.backend_name == "hailo":
            # 12-07 audit: a class set with fewer names than the model's classes drops the extra classes silently
            # (a 5-class v3.2 HEF read as "v3" would never show a decoy). Fail loudly instead.
            ch = [o.shape[-1] for o in self._b.hef.get_output_vstream_infos()]
            if 64 in ch:
                ncs = {c for c in ch if c != 64}
                if ncs and max(ncs) != len(self.names):
                    self.close()
                    raise ValueError(f"model has {max(ncs)} classes but class set '{self.class_set}' names "
                                     f"{len(self.names)}: set VISION_MODEL_CLASSES (v3 = 4, v32 = 5)")
        self._t_last = None
        self.fps = 0.0

    def close(self):
        """Release the backend (on the Hailo: deactivate the network and free the device).
        Call it from the thread that created the detector."""
        b, self._b = getattr(self, "_b", None), None
        if b is not None:
            b.close()

    def __call__(self, bgr):
        """Returns (list[Detection], {"infer_ms", "fps", "backend"}). Keeps only turkey and
        person classes that pass their per-class threshold."""
        t0 = time.perf_counter()
        boxes, scores, classes = self._b(bgr)
        infer_ms = (time.perf_counter() - t0) * 1000.0

        out = []
        for box, s, c in zip(boxes, scores, classes):
            c = int(c)
            if c in self.turkey_ids:
                name = "turkey"
            elif c in self.person_ids:
                name = "person"
            elif c in self.bird_ids:
                name = "bird"
            elif c in self.decoy_ids:
                name = "decoy"
            else:
                continue
            if s < self.thresh[name]:
                continue
            out.append(Detection(c, name, float(s), tuple(float(v) for v in box), {name: float(s)}))
        if self.decoy_ids:
            out = merge_turkey_decoy(out)       # before the bird merge, so a decoy pairs with its bird box as a turkey
        if self.bird_ids:
            out = merge_turkey_bird(out, self.thresh["turkey"])

        now = time.perf_counter()
        if self._t_last is not None:
            inst = 1.0 / max(now - self._t_last, 1e-6)
            self.fps = inst if self.fps == 0.0 else 0.9 * self.fps + 0.1 * inst
        self._t_last = now
        return out, {"infer_ms": infer_ms, "fps": self.fps, "backend": self.backend_name}

    def close(self):
        self._b.close()
