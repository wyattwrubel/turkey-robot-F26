"""
f5_range_doe.py: the F5 distance + bearing test (12-13), run the same way as bench/bearing_doe.py.

Runs on the laptop. It only LISTENS to the robot's UI websocket (ws://<pi>:8000/ws) for the "vision"
messages Main.py already broadcasts: each confirmed turkey's bearing and its camera distance from the
robot's FRONT bumper (meta.range_m). It sends nothing and moves nothing. Start the robot first with
`ui-enable --decoy` (the decoy's range height, fitted 12-13) and leave it in MANUAL.

  run      walk the trial order: place the decoy on the named spot, step out of the camera's view,
           press Enter. It waits up to 3 s for a confirmed turkey, then takes the median distance and
           bearing over 1 s, shows the error against F5, and asks keep / redo. Resumable: run it again
           and it picks up where it stopped.
  analyze  per-spot and overall distance error (m and %) and bearing error vs F5, plus summary.csv.

  ../.venv-mac/bin/python bench/f5_range_doe.py run [--host 192.168.10.2] [--sides CL]
  ../.venv-mac/bin/python bench/f5_range_doe.py analyze

F5 (revised V&V plan): distance error <= 0.5 m or 10% of the distance, whichever is larger; bearing
error <= 2.5 deg. All distances are from the robot's FRONT bumper (his rule, 12-13). Spots: 1/3/5/7 m
straight out from the front x -20/0/+20 deg, side offset = (front distance + 0.146 m lens setback) x
tan(angle) from the robot's centre line (+ = robot's left), 3 reps each, shuffled (36). The order lives
in trial_order.csv in the test folder (default: ~/Projects/turkey-robot/verification/F5-distance-bearing).
"""
import argparse, asyncio, csv, json, math, statistics, sys, time
from collections import deque
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO.parent / "verification" / "F5-distance-bearing"   # ~/Projects/turkey-robot/verification/...
SETTLE_S, SAMPLE_S = 3.0, 1.0
FIELDS = ["trial", "spot", "true_dist_front_m", "true_bearing_deg", "detected", "reported_dist_front_m",
          "dist_err_m", "dist_err_pct", "dist_pass", "reported_bearing_deg", "bearing_err_deg",
          "bearing_pass", "dist_sd_m", "bearing_sd_deg", "n_samples", "frames_not_one", "conf", "clock"]


def allowed_m(d):
    return max(0.5, 0.10 * d)


def truth_m(out_m, side_m):
    """Straight-line distance from the front-centre of the bumper to the decoy. The robot reports a
    straight-line distance (box height), so an off-centre spot "7 m out" is 7.47 m away, not 7. Scoring
    against the forward distance alone (as this tool did until 12-13) made every L/R spot read ~6% long."""
    return math.hypot(out_m, side_m)


class Feed:
    """Latest confirmed turkeys from the UI websocket: bearing (deg), front distance (m), confidence."""
    def __init__(self):
        self.items, self.t = [], 0.0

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
                        if m.get("type") == "vision":
                            meta = m.get("meta") or {}
                            tk, rng, cf = m.get("turkeys") or [], meta.get("range_m") or [], meta.get("confidence") or []
                            self.items = [(math.degrees(t[2]), rng[i] if i < len(rng) else None,
                                           cf[i] if i < len(cf) else 0.0) for i, t in enumerate(tk)]
                            self.t = time.monotonic()
            except Exception as e:                        # robot restart, cable blip
                print(f"[feed] {type(e).__name__}: {e}; retrying in 1 s")
                await asyncio.sleep(1)

    def best(self):
        if not self.items or time.monotonic() - self.t > 0.5:
            return None
        return max(self.items, key=lambda x: x[2])


async def ainput(prompt):
    try:
        return await asyncio.get_running_loop().run_in_executor(None, input, prompt)
    except EOFError:
        return "q"


async def measure(feed):
    t0 = time.monotonic()
    while time.monotonic() - t0 < SETTLE_S and not feed.best():
        await asyncio.sleep(0.01)
    if not feed.best():
        return None
    b, r, c, not_one, t1 = [], [], [], 0, time.monotonic()
    while time.monotonic() - t1 < SAMPLE_S:
        x = feed.best()
        if x and x[1] is not None:
            b.append(x[0]); r.append(x[1]); c.append(x[2])
        if len(feed.items) != 1:
            not_one += 1
        await asyncio.sleep(1 / 30)
    if not r:
        return None
    return dict(dist=statistics.median(r), bear=statistics.median(b), dist_sd=statistics.pstdev(r),
                bear_sd=statistics.pstdev(b), n=len(r), not_one=not_one, conf=statistics.median(c))


async def cmd_run_async(a):
    out = Path(a.out).expanduser()
    order = list(csv.DictReader((out / "trial_order.csv").open()))
    results = out / "results.csv"
    done = {r["trial"] for r in csv.DictReader(results.open())} if results.exists() else set()
    feed = Feed()
    asyncio.create_task(feed.listen(f"ws://{a.host}:{a.port}/ws"))
    print("waiting for the robot's vision feed (is Main.py running with --decoy?) ...")
    while feed.t == 0.0:
        await asyncio.sleep(0.1)
    sides = set(a.sides.upper())
    todo = deque(r for r in order if r["trial"] not in done and r["spot"][-1] in sides)
    later = sum(1 for r in order if r["trial"] not in done and r["spot"][-1] not in sides)
    print(f"{len(done)} trials done, {len(todo)} to go this session (sides {''.join(sorted(sides))})"
          + (f", {later} left for later on the other sides" if later else "")
          + ". At each prompt: Enter = go, s = skip to the end, q = quit.")
    new = not results.exists()
    with results.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        while todo:
            r = todo.popleft()
            d, ang, off = float(r["dist_front_m"]), float(r["angle_deg"]), float(r["side_offset_m (+ = robot left)"])
            where = "on the centre line" if off == 0 else f"{abs(off):.2f} m {'LEFT' if off > 0 else 'RIGHT'} of the centre line"
            print(f"\nTrial {r['trial']}/{len(order)}  spot {r['spot']}: {d:g} m out from the front, {where}")
            k = (await ainput("  decoy placed side-on, you're out of view? Enter > ")).strip().lower()
            if k == "q":
                break
            if k == "s":
                todo.append(r); print("  moved to the end"); continue
            m = await measure(feed)
            row = dict(trial=r["trial"], spot=r["spot"], true_dist_front_m=d, true_bearing_deg=ang,
                       clock=time.strftime("%H:%M:%S"))
            if m is None:
                print(f"  NOT confirmed within {SETTLE_S:.0f} s. Enter keeps it as a real miss; r = redo if the setup was off.")
                row.update(detected=0)
            else:
                tl = truth_m(d, off)
                de, be = m["dist"] - tl, m["bear"] - ang
                dp, bp = abs(de) <= allowed_m(tl), abs(be) <= 2.5
                row.update(detected=1, reported_dist_front_m=round(m["dist"], 3), dist_err_m=round(de, 3),
                           dist_err_pct=round(de / tl * 100, 1), dist_pass=int(dp),
                           reported_bearing_deg=round(m["bear"], 2), bearing_err_deg=round(be, 2),
                           bearing_pass=int(bp), dist_sd_m=round(m["dist_sd"], 3),
                           bearing_sd_deg=round(m["bear_sd"], 2), n_samples=m["n"],
                           frames_not_one=m["not_one"], conf=round(m["conf"], 3))
                print(f"  distance {m['dist']:.2f} m (true {tl:.2f} straight-line, {de:+.2f} m = {de / tl * 100:+.0f}%) "
                      f"{'PASS' if dp else 'FAIL'} | bearing {m['bear']:+.1f} deg (true {ang:+.0f}, {be:+.1f}) "
                      f"{'PASS' if bp else 'FAIL'} | conf {m['conf']:.2f}")
                if m["not_one"]:
                    print(f"  WARNING: {m['not_one']} frames had 0 or 2+ turkeys (someone in view?). Consider r = redo.")
                if abs(be) > 15:
                    print("  !!! bearing is way off: wrong spot, or it's seeing something else. Check, then r = redo.")
            k = (await ainput("  keep? [Enter = yes, r = redo later, q = keep and quit] > ")).strip().lower()
            if k == "r":
                todo.append(r); print(f"  will redo at the end ({len(todo)} left)"); continue
            w.writerow(row); f.flush()
            if k == "q":
                break
    print(f"\nresults in {results}")


def cmd_analyze(a):
    """Rescores every trial from its reported distance and its spot (straight-line truth), so rows
    logged before 12-13's scoring fix come out right too. Writes results_scored.csv and summary.csv."""
    out = Path(a.out).expanduser()
    if not (out / "results.csv").exists():
        sys.exit(f"no results yet in {out}: run `run` first")
    order = {r["trial"]: r for r in csv.DictReader((out / "trial_order.csv").open())}
    rows = list(csv.DictReader((out / "results.csv").open()))
    scored = []
    for r in rows:
        o = order[r["trial"]]
        d, off, ang = float(o["dist_front_m"]), float(o["side_offset_m (+ = robot left)"]), float(o["angle_deg"])
        tl = truth_m(d, off)
        x = dict(trial=r["trial"], spot=r["spot"], out_m=d, side_m=off, true_dist_m=round(tl, 3),
                 true_bearing_deg=ang, detected=r["detected"])
        if r["detected"] == "1":
            rep, bear = float(r["reported_dist_front_m"]), float(r["reported_bearing_deg"])
            x.update(reported_dist_m=rep, dist_err_m=round(rep - tl, 3), dist_err_pct=round((rep - tl) / tl * 100, 1),
                     allowed_m=round(allowed_m(tl), 3), dist_pass=int(abs(rep - tl) <= allowed_m(tl)),
                     reported_bearing_deg=bear, bearing_err_deg=round(bear - ang, 2),
                     bearing_pass=int(abs(bear - ang) <= 2.5), dist_sd_m=r["dist_sd_m"], clock=r["clock"])
        scored.append(x)
    cols = ["trial", "spot", "out_m", "side_m", "true_dist_m", "true_bearing_deg", "detected", "reported_dist_m",
            "dist_err_m", "dist_err_pct", "allowed_m", "dist_pass", "reported_bearing_deg", "bearing_err_deg",
            "bearing_pass", "dist_sd_m", "clock"]
    with (out / "results_scored.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(scored)
    hit = [x for x in scored if x["detected"] == "1"]
    print(f"{len(scored)} trials, {len(hit)} confirmed, {len(scored) - len(hit)} missed\n")
    print(f"{'spot':5} {'n':>2} {'true m':>6} {'mean m':>7} {'err m':>7} {'err %':>6} {'allowed':>7} {'dist':>5} "
          f"{'bear err':>8} {'bear':>5}")
    summary = []
    for s in sorted({x["spot"] for x in scored}, key=lambda s: (int(s[:-1]), "LCR".index(s[-1]))):
        g = [x for x in hit if x["spot"] == s]
        if not g:
            print(f"{s:5}  0  (no confirmed trials)"); continue
        tl = g[0]["true_dist_m"]; me = statistics.mean(x["dist_err_m"] for x in g)
        be = statistics.mean(x["bearing_err_deg"] for x in g)
        dp, bp = sum(x["dist_pass"] for x in g), sum(x["bearing_pass"] for x in g)
        print(f"{s:5} {len(g):>2} {tl:>6.2f} {tl + me:>7.2f} {me:>+7.2f} {me / tl * 100:>+6.1f} {allowed_m(tl):>7.2f} "
              f"{dp}/{len(g):<3} {be:>+8.2f} {bp}/{len(g)}")
        summary.append(dict(spot=s, n=len(g), true_dist_m=tl, mean_reported_m=round(tl + me, 3),
                            mean_err_m=round(me, 3), mean_err_pct=round(me / tl * 100, 1),
                            sd_err_m=round(statistics.pstdev([x["dist_err_m"] for x in g]), 3),
                            allowed_m=round(allowed_m(tl), 3), dist_pass_n=dp,
                            mean_bearing_err_deg=round(be, 2), bearing_pass_n=bp))
    if hit:
        dpass = sum(x["dist_pass"] for x in hit); bpass = sum(x["bearing_pass"] for x in hit)
        abe = [abs(x["bearing_err_deg"]) for x in hit]; ape = [abs(x["dist_err_pct"]) for x in hit]
        print(f"\ndistance: {dpass}/{len(hit)} trials within F5 (mean |err| {statistics.mean(ape):.1f}%, max {max(ape):.1f}%)"
              f" | bearing: {bpass}/{len(hit)} within 2.5 deg (mean |err| {statistics.mean(abe):.2f}, max {max(abe):.2f})")
    with (out / "summary.csv").open("w", newline="") as f:
        if summary:
            w = csv.DictWriter(f, fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
    print(f"per trial: {out / 'results_scored.csv'}\nper spot:  {out / 'summary.csv'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("--host", default="192.168.10.2")
    r.add_argument("--port", type=int, default=8000)
    r.add_argument("--sides", default="LCR", help="only these spot sides this session, e.g. CL (12-13: "
                   "no room for R); the rest stay in the order for a later run")
    sub.add_parser("analyze")
    a = ap.parse_args()
    if a.cmd == "run":
        asyncio.run(cmd_run_async(a))
    else:
        cmd_analyze(a)


if __name__ == "__main__":
    main()
