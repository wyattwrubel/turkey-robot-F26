"""
vv_summarize.py: turn the robot's own logs into the numbers for the remaining verification tests (12-13).

Runs anywhere with Python 3 (no extra packages). Point it at log files copied off the robot (see
docs/VERIFICATION_REMAINING.md, "Saving the data") and give each run's start and end clock time
(HH:MM:SS, the robot's clock, as written on the data sheet).

  speed      ENCODER_LOG  --start T --end T      S2: top wheel speed during a chase (spec <= 2 m/s)
  clearance  LIDAR_LOG    --start T --end T      S1: closest the robot's body came to anything (spec >= 1 m)
  battery    BATTERY_LOG  [--start T --end T]    D1: run length, voltage at start and end, restarts
  lowlight   OBJECTS_LOG  --frames FRAMES_LOG --start T --end T --person-bearing DEG
                                                 F2/F3: was the decoy confirmed, was the person called a turkey

Files: ENCODER_LOG = DriveTrain/Encoder/encoder_log_*.csv, LIDAR_LOG = test-logs/lidar_*.csv,
BATTERY_LOG = test-logs/battery_*.csv, OBJECTS_LOG / FRAMES_LOG = test-logs/vision_objects_*.csv /
vision_frames_*.csv. Every one has a "DD HH:MM:SS.mmm" time column; only HH:MM:SS is used, so a run
can't cross midnight.

  python3 bench/vv_summarize.py speed ~/robot-logs/encoder_log_20261214_101500.csv --start 10:20:05 --end 10:20:40
"""
import argparse, csv, math, statistics, sys


def secs(hms):
    """'HH:MM:SS' or 'HH:MM:SS.mmm' -> seconds after midnight."""
    h, m, s = hms.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def rows(path, time_col, start=None, end=None):
    """CSV rows whose time falls inside [start, end] (both optional), with r['_t'] in seconds."""
    lo = secs(start) if start else -1
    hi = secs(end) if end else 1e9
    out = []
    with open(path, newline="", errors="ignore") as f:
        for r in csv.DictReader(line.replace("\0", "") for line in f):
            try:
                t = secs(r[time_col].split(" ")[-1])
            except (KeyError, ValueError, AttributeError, IndexError):
                continue
            if lo <= t <= hi:
                r["_t"] = t
                out.append(r)
    if not out:
        sys.exit(f"no rows in {path} between {start or 'start'} and {end or 'end'} "
                 "(check the times: they are the robot's clock, HH:MM:SS)")
    return out


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def cmd_speed(a):
    R = rows(a.log, "timestamp", a.start, a.end)
    v = [max(abs(f(r["v_l_ms"]) or 0), abs(f(r["v_r_ms"]) or 0)) for r in R]
    top = max(v)
    print(f"{len(R)} samples, {R[-1]['_t'] - R[0]['_t']:.1f} s")
    print(f"top wheel speed {top:.2f} m/s, 95th percentile {sorted(v)[int(0.95 * (len(v) - 1))]:.2f} m/s")
    print(f"S2 (<= 2.0 m/s, with 0.05 m/s allowed for encoder noise): {'PASS' if top <= 2.05 else 'FAIL'}")


def cmd_clearance(a):
    """S1 is about the robot driving itself toward things, so the verdict uses only AUTO scans taken
    while the wheels were being commanded to move. A person standing next to a parked robot (the
    tester resetting it) is not a clearance failure; the session-wide minimum is printed for context."""
    R = rows(a.log, "wall", a.start, a.end)
    c = [(f(r["clear_m"]), r) for r in R if f(r["clear_m"]) is not None]
    if not c:
        sys.exit("no clearance readings in that window (nothing within the LiDAR's range?)")
    drive = [(x, r) for x, r in c if r.get("mode") == "auto"
             and (abs(f(r["cmd_v_l"]) or 0) > 0.05 or abs(f(r["cmd_v_r"]) or 0) > 0.05)]
    m, r = min(c, key=lambda x: x[0])
    print(f"{len(R)} scans, {R[-1]['_t'] - R[0]['_t']:.1f} s; {len(drive)} of them in AUTO with the wheels driven")
    print(f"closest anything came at any time (context only): {m:.2f} m at {r['wall'].split(' ')[-1]}, "
          f"bearing {r['clear_bearing_deg']} deg")
    if not drive:
        print("S1: no AUTO driving in this window, so nothing to judge (check the times and that AUTO was on)")
        return
    dm, dr = min(drive, key=lambda x: x[0])
    print(f"closest while driving itself in AUTO: {dm:.2f} m at {dr['wall'].split(' ')[-1]}, bearing {dr['clear_bearing_deg']} deg")
    print(f"S1 (>= 1 m clearance while driving): {'PASS' if dm >= 0.95 else 'FAIL'}  "
          "(0.05 m allowed: the guard stops the wheels at 1.0 m and the scan in flight can read just under)")


def cmd_battery(a):
    R = rows(a.log, "wall", a.start, a.end)
    def volts(r):
        v = [f(r[k]) for k in ("fl_V", "fr_V", "rl_V", "rr_V") if f(r.get(k)) is not None]
        return max(v) if v else None              # the highest controller reading: least wiring drop
    V = [(r["_t"], volts(r)) for r in R if volts(r) is not None]
    gaps = [(V[i][0] - V[i - 1][0], V[i - 1][0]) for i in range(1, len(V)) if V[i][0] - V[i - 1][0] > 30]
    dur = (V[-1][0] - V[0][0]) / 60
    print(f"{len(V)} readings over {dur:.1f} min ({R[0]['wall'].split(' ')[-1]} to {R[-1]['wall'].split(' ')[-1]})")
    print(f"voltage: start {V[0][1]:.1f} V, end {V[-1][1]:.1f} V, lowest {min(v for _, v in V):.1f} V")
    if gaps:
        for g, t in gaps:
            print(f"  gap of {g:.0f} s after {int(t // 3600):02d}:{int(t % 3600 // 60):02d}:{int(t % 60):02d} "
                  "(a restart or a crash? check ~/ME450/ui-enable.log)")
    else:
        print("no gaps over 30 s: the program ran the whole time")
    print(f"D1 (>= 60 min on one charge, no restarts): {'PASS' if dur >= 60 and not gaps else 'FAIL / not long enough'}")


def cmd_lowlight(a):
    O = rows(a.log, "wall", a.start, a.end)
    F = rows(a.frames, "wall", a.start, a.end)
    frames = len({r["frame"] for r in F})
    near = lambda r, b: f(r["bearing_deg"]) is not None and abs(f(r["bearing_deg"]) - b) <= a.tol
    dec = {r["frame"] for r in O if r["kind"] == "turkey_confirmed" and near(r, a.decoy_bearing)}
    per = {r["frame"] for r in O if r["kind"] == "turkey_confirmed" and near(r, a.person_bearing)}
    per_raw = {r["frame"] for r in O if r["kind"] == "turkey_box" and near(r, a.person_bearing)}
    seen_p = {r["frame"] for r in O if r["kind"] == "person"}
    print(f"{frames} camera frames in the window")
    print(f"decoy confirmed as a turkey in {len(dec)} frames ({len(dec) / max(frames, 1):.0%})")
    print(f"person seen as a person in {len(seen_p)} frames ({len(seen_p) / max(frames, 1):.0%})")
    print(f"person CONFIRMED as a turkey in {len(per)} frames; raw (unconfirmed) turkey boxes on the person: {len(per_raw)}")
    print(f"F3 decoy detected: {'YES' if len(dec) >= 0.5 * frames else 'NO'} (counted as detected if confirmed in at least half the frames)")
    print(f"F2 person called a turkey: {'YES (fail)' if per else 'NO (pass)'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("speed", cmd_speed), ("clearance", cmd_clearance), ("battery", cmd_battery), ("lowlight", cmd_lowlight)):
        p = sub.add_parser(name); p.add_argument("log"); p.set_defaults(fn=fn)
        p.add_argument("--start", required=(name != "battery")); p.add_argument("--end", required=(name != "battery"))
        if name == "lowlight":
            p.add_argument("--frames", required=True, help="the vision_frames log from the same run")
            p.add_argument("--person-bearing", type=float, required=True,
                           help="deg, + = robot's left: atan(side / (out + 0.146)); 2 m left at 5 m out = +21")
            p.add_argument("--decoy-bearing", type=float, default=0.0)
            p.add_argument("--tol", type=float, default=8.0, help="deg either side that counts as 'at' the decoy or person")
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
