"""
TestLog.py: CSV logs for the verification tests (added 2026-12-12, his ask). Always on; no camera
frames, only numbers (S4). One file per run per log, in test-logs/ at the repo root (git ignores it):

  vision_frames_<date>_<time>.csv   F4 (detect-to-confirm time): one row per processed camera frame
  estop_<date>_<time>.csv           S3 (stop time): one row per E-STOP press, heartbeat timeout, reset
  vision_objects_<date>_<time>.csv  F5 (distance + bearing error), Perception Test 3 (was a person
                                    called a turkey), F1 pixel size: one row per object per frame
                                    (raw turkey boxes, confirmed turkeys, people), joined to
                                    vision_frames by the frame column
  lidar_<date>_<time>.csv           S1/F6 (clearance, speed vs obstacle distance): one row per scan.
                                    Its mode column is the DRIVETRAIN's view: "auto" = the LiDAR guard
                                    applies, "manual" = an operator command is bypassing it. It reads
                                    "auto" from startup until the first manual drive command, even
                                    while the UI shows MANUAL (the guard is on then; nothing drives).
  battery_<date>_<time>.csv         D1 (60 min on one charge): drivetrain battery volts every 5 s

Every row starts with two clocks:
  t_unix   seconds since 1970 (time.time()), for math between files
  wall     "DD HH:MM:SS.mmm", the same format as DriveTrain/Encoder/encoder_log_*.csv's timestamp
           column, so an E-stop row lines up by eye with the wheel speeds in the encoder log
Both come from the Pi's clock, which keeps time on its RTC battery since 12-12.

How each test uses them:
  F4  procedure: board over the decoy, everyone still for ~2 s, one quick pull, wait for the
      confirmed turkey, cover again. start = the first frame of the frame_change burst that follows
      >= 1 s of quiet (counts near 0) and leads into the decoy's first sighting: the pull
      (frame_t_unix of that frame). Moving while the decoy is hidden, or after the pull, doesn't
      matter; end = t_unix of the first row after it with
      confirmed > 0. frame_change comes from the picture itself, not the model, so missed frames
      after the decoy appears are counted. The board starts moving a beat before the decoy is fully
      visible, so this reads slightly slow (the safe direction). turkey_boxes shows when the model
      first saw it, which splits the time into "model noticing" and "confirming".
  S3  an estop row's t_unix (button: when the robot received the press; heartbeat timeout: the
      last_heartbeat_unix column, when the page last checked in) to the first encoder-log row after
      it where v_l_ms and v_r_ms are both ~0.
"""

import csv
import os
import threading
import time
from datetime import datetime

from config.paths import TEST_LOG_DIR


def wall(t: float | None = None) -> str:
    """Encoder-log time format: day of month, then HH:MM:SS.mmm."""
    d = datetime.fromtimestamp(time.time() if t is None else t)
    return d.strftime("%d %H:%M:%S.") + f"{d.microsecond // 1000:03d}"


class TestLog:
    """Opens its file on the first row, so a run that never uses a log leaves no empty file."""

    def __init__(self, name: str, columns: list[str]):
        self.name = name
        self.columns = ["t_unix", "wall"] + list(columns)
        self._f = None
        self._w = None
        self._lock = threading.Lock()   # vision and the UI write from different threads
        self.path = None
        self.failed = False

    def row(self, *values) -> None:
        if self.failed:
            return
        t = time.time()
        with self._lock:
            try:
                if self._f is None:
                    TEST_LOG_DIR.mkdir(parents=True, exist_ok=True)
                    self.path = TEST_LOG_DIR / f"{self.name}_{datetime.now():%Y%m%d_%H%M%S}.csv"
                    self._f = open(self.path, "w", newline="", buffering=1)   # line-buffered
                    self._w = csv.writer(self._f)
                    self._w.writerow(self.columns)
                    print(f"[TESTLOG] {self.name} -> {self.path}")
                self._w.writerow([f"{t:.3f}", wall(t)] + list(values))
            except OSError as e:          # a full or read-only disk must never stop the robot
                self.failed = True
                print(f"[TESTLOG] {self.name} logging off: {e}")

    def close(self) -> None:
        with self._lock:
            if self._f is not None:
                self._f.close()
                self._f = None


_logs: dict[str, TestLog] = {}


def get(name: str, columns: list[str]) -> TestLog:
    """One shared TestLog per name for the whole run."""
    if name not in _logs:
        _logs[name] = TestLog(name, columns)
    return _logs[name]
