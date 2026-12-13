"""
lidar_detect_doe.py: the S1/F6 LiDAR detection test (12-13), run like bench/f5_range_doe.py.

Runs on the laptop. It only LISTENS to the robot's UI websocket (ws://<pi>:8000/ws) for the "lidar"
messages Main.py already broadcasts (the binned scan: nearest return per 1 deg, sensor frame). It
sends nothing and moves nothing. Start the robot with `ui-enable` (the LiDAR must be on) and leave it
in MANUAL.

  run      walk the trial order: put the object (a box or a person) on the named spot, its FRONT
           FACE (the side facing the robot; a person's toes) on the tape mark, then press Enter.
           With --delay N it waits N s first, so one person can press Enter and walk to the spot.
           It looks along the line from the LiDAR to that spot for 1 s (~30 scans) and records how
           often something was there at the right distance, and how far it read. Resumable.
  analyze  detection rate per spot and overall vs F6, distance error; writes results_scored.csv
           and summary.csv.

  ../.venv-mac/bin/python bench/lidar_detect_doe.py run [--object box|person] [--delay 5] [--sides CL]
  ../.venv-mac/bin/python bench/lidar_detect_doe.py analyze

F6 (revised V&V plan): senses >= 95% of people (small children included) and person-sized obstacles
within 10 m. Spots are the F5 tape marks (1/3/5/7 m out from the front bumper x L/C/R, side offsets
0.42 / 1.15 / 1.87 / 2.60 m), 2 reps each, shuffled (24). The LiDAR sits on the centre line 0.038 m
behind the front bumper (config/lidar.py: mount 0.454 m, front 0.492 m from the robot centre), so a
spot d m out and s m to the side is at sensor bearing atan2(s, d + 0.038) and range hypot(d + 0.038, s).
A scan counts as a hit if its nearest return within the object's angular width of that bearing is
within TOL_M of that range; a trial counts as detected if >= 80% of its scans hit.
"""
import argparse, asyncio, csv, json, math, random, statistics, sys, time
from collections import deque
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO.parent / "verification" / "S1-F6-lidar-detection"   # ~/Projects/turkey-robot/verification/...
SENSOR_BEHIND_FRONT_M = 0.492 - 0.454
SIDE_OFFSETS = {1: 0.42, 3: 1.15, 5: 1.87, 7: 2.60}          # the F5 tape marks
TOL_M = 0.30            # a return this close to the expected range counts (a person or box is ~0.3 m deep)
HALF_WIDTH_M = 0.15     # half the object's width, for how many 1-deg bins to look across
SAMPLE_S, HIT_SHARE = 1.0, 0.80
FIELDS = ["trial", "spot", "object", "out_m", "side_m", "expected_bearing_deg", "expected_range_m",
          "scans", "hits", "hit_rate", "detected", "median_range_m", "range_err_m", "clock"]


def expected(out_m, side_m):
    x = out_m + SENSOR_BEHIND_FRONT_M
    return math.degrees(math.atan2(side_m, x)), math.hypot(x, side_m)


def write_order(out, reps, seed):
    spots = [(d, s) for d in (1, 3, 5, 7) for s in "LCR"] * reps
    random.Random(seed).shuffle(spots)
    with (out / "trial_order.csv").open("w", newline="") as f:
        w = csv.writer(f); w.writerow(["trial", "spot", "out_m", "side_m (+ = robot left)"])
        for i, (d, s) in enumerate(spots, 1):
            off = {"L": SIDE_OFFSETS[d], "C": 0.0, "R": -SIDE_OFFSETS[d]}[s]
            w.writerow([i, f"{d}{s}", d, off])


class Feed:
    """Latest binned LiDAR scan from the UI websocket."""
    def __init__(self):
        self.scan, self.t, self.n = None, 0.0, 0

    async def listen(self, url):
        import websockets
        while True:
            try:
                async with websockets.connect(url, max_size=None) as ws:
                    print(f"[feed] connected to {url}")
                    async for raw in ws:
                        if isinstance(raw, bytes):
                            continue
                        try:
                            m = json.loads(raw)
                        except ValueError:
                            continue
                        if m.get("type") == "lidar" and m.get("scan"):
                            self.scan, self.t, self.n = m["scan"], time.monotonic(), self.n + 1
            except Exception as e:                        # robot restart, cable blip
                print(f"[feed] {type(e).__name__}: {e}; retrying in 1 s")
                await asyncio.sleep(1)


def look(scan, bearing_deg, rng_m):
    """Nearest return (m) within the object's angular width of bearing_deg, or None."""
    half = max(1.0, math.degrees(math.atan2(HALF_WIDTH_M, max(rng_m, 0.3))))
    start, step, r = scan["start_deg"], scan["step_deg"], scan["r_cm"]
    best = None
    for i, cm in enumerate(r):
        if cm and abs(start + i * step - bearing_deg) <= half:
            best = cm / 100.0 if best is None else min(best, cm / 100.0)
    return best


async def ainput(prompt):
    try:
        return await asyncio.get_running_loop().run_in_executor(None, input, prompt)
    except EOFError:
        return "q"


async def cmd_run_async(a):
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "trial_order.csv").exists():
        write_order(out, a.reps, a.seed); print(f"wrote {out / 'trial_order.csv'}")
    order = list(csv.DictReader((out / "trial_order.csv").open()))
    results = out / "results.csv"
    done = {r["trial"] for r in csv.DictReader(results.open())} if results.exists() else set()
    feed = Feed()
    asyncio.create_task(feed.listen(f"ws://{a.host}:{a.port}/ws"))
    print("waiting for the robot's LiDAR feed (is Main.py running with the LiDAR?) ...")
    while feed.t == 0.0:
        await asyncio.sleep(0.1)
    sides = set(a.sides.upper())
    todo = deque(r for r in order if r["trial"] not in done and r["spot"][-1] in sides)
    print(f"{len(done)} trials done, {len(todo)} to go (object: {a.object}). Enter = go, s = skip, q = quit.")
    new = not results.exists()
    with results.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        while todo:
            r = todo.popleft()
            d, off = float(r["out_m"]), float(r["side_m (+ = robot left)"])
            eb, er = expected(d, off)
            where = "on the centre line" if off == 0 else f"{abs(off):.2f} m {'LEFT' if off > 0 else 'RIGHT'}"
            print(f"\nTrial {r['trial']}/{len(order)}  spot {r['spot']}: {d:g} m out from the front, {where}"
                  f"  (LiDAR should see it at {er:.2f} m, {eb:+.1f} deg)")
            k = (await ainput(f"  {a.object} front face on the mark? Enter > ")).strip().lower()
            if k == "q":
                break
            if k == "s":
                todo.append(r); print("  moved to the end"); continue
            for left in range(int(a.delay), 0, -1):
                print(f"  measuring in {left} s ...", end="\r"); await asyncio.sleep(1)
            n0, hits, rngs, scans, t1 = feed.n, 0, [], 0, time.monotonic()
            last = -1
            while time.monotonic() - t1 < SAMPLE_S:
                if feed.n != last and feed.scan and time.monotonic() - feed.t < 0.5:
                    last = feed.n; scans += 1
                    got = look(feed.scan, eb, er)
                    if got is not None and abs(got - er) <= TOL_M:
                        hits += 1; rngs.append(got)
                await asyncio.sleep(0.01)
            rate = hits / scans if scans else 0.0
            med = statistics.median(rngs) if rngs else None
            row = dict(trial=r["trial"], spot=r["spot"], object=a.object, out_m=d, side_m=off,
                       expected_bearing_deg=round(eb, 2), expected_range_m=round(er, 3), scans=scans,
                       hits=hits, hit_rate=round(rate, 3), detected=int(rate >= HIT_SHARE),
                       median_range_m=round(med, 3) if med is not None else "",
                       range_err_m=round(med - er, 3) if med is not None else "", clock=time.strftime("%H:%M:%S"))
            if scans == 0:
                print("  no LiDAR scans arrived in that second (feed stalled?). r = redo.")
            else:
                print(f"  {'DETECTED' if row['detected'] else 'MISSED'}: {hits}/{scans} scans"
                      + (f", reads {med:.2f} m (expected {er:.2f}, {med - er:+.2f})" if med is not None else ""))
            k = (await ainput("  keep? [Enter = yes, r = redo later, q = keep and quit] > ")).strip().lower()
            if k == "r":
                todo.append(r); print(f"  will redo at the end ({len(todo)} left)"); continue
            w.writerow(row); f.flush()
            if k == "q":
                break
    print(f"\nresults in {results}")


def cmd_analyze(a):
    out = Path(a.out).expanduser()
    if not (out / "results.csv").exists():
        sys.exit(f"no results yet in {out}: run `run` first")
    rows = list(csv.DictReader((out / "results.csv").open()))
    print(f"{len(rows)} trials\n\n{'spot':5} {'n':>2} {'detected':>8} {'hit rate':>8} {'expected m':>10} {'reads m':>8} {'err m':>7}")
    summary = []
    for s in sorted({r["spot"] for r in rows}, key=lambda s: (int(s[:-1]), "LCR".index(s[-1]))):
        g = [r for r in rows if r["spot"] == s]
        det = sum(int(r["detected"]) for r in g)
        hr = statistics.mean(float(r["hit_rate"]) for r in g)
        errs = [float(r["range_err_m"]) for r in g if r["range_err_m"] != ""]
        me = statistics.mean(errs) if errs else None
        print(f"{s:5} {len(g):>2} {det:>5}/{len(g):<2} {hr:>8.0%} {float(g[0]['expected_range_m']):>10.2f} "
              + (f"{float(g[0]['expected_range_m']) + me:>8.2f} {me:>+7.3f}" if me is not None else f"{'-':>8} {'-':>7}"))
        summary.append(dict(spot=s, n=len(g), detected_n=det, mean_hit_rate=round(hr, 3),
                            expected_range_m=g[0]["expected_range_m"], mean_range_err_m=round(me, 3) if me is not None else ""))
    det = sum(int(r["detected"]) for r in rows)
    errs = [abs(float(r["range_err_m"])) for r in rows if r["range_err_m"] != ""]
    print(f"\ndetected {det}/{len(rows)} = {det / len(rows):.0%} (F6: >= 95%)"
          + (f" | range error mean {statistics.mean(errs):.3f} m, max {max(errs):.3f} m" if errs else ""))
    with (out / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
    print(f"per trial: {out / 'results.csv'}\nper spot:  {out / 'summary.csv'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--host", default="192.168.10.2"); r.add_argument("--port", type=int, default=8000)
    r.add_argument("--object", default="box", help="what's on the spot: box or person (logged per trial)")
    r.add_argument("--delay", type=float, default=0, help="seconds to wait after Enter (walk to the spot)")
    r.add_argument("--sides", default="LCR", help="only these spot sides this session, e.g. CL")
    r.add_argument("--reps", type=int, default=2, help="reps per spot when the order is first written")
    r.add_argument("--seed", type=int, default=1214)
    sub.add_parser("analyze")
    a = ap.parse_args()
    asyncio.run(cmd_run_async(a)) if a.cmd == "run" else cmd_analyze(a)


if __name__ == "__main__":
    main()
