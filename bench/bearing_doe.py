"""
bearing_doe.py: the DR2 bearing-accuracy DoE (F5 bearing error, F4 time to confirm).

Runs on the laptop. It only LISTENS to the robot's UI websocket (ws://<pi>:8000/ws) for the
"vision" messages Main.py already broadcasts (confirmed turkeys as [x, y, bearing_rad]); it sends
nothing and moves nothing. Main.py must be running on the robot (any profile with vision).

  sheet    write the randomized run sheet (5 angles x 2 distances x 7 reps = 70, seeded)
  run      walk the sheet with two people: the placer sets the decoy on the mark and steps out of
           frame, then the laptop person presses Enter; it records the reported bearing (median
           over 1 s), its spread, and frames with 0 or 2+ turkeys. Resumable.
  run --f4 time-to-confirm runs: cover the lens with a card, press Enter as you uncover it.
  analyze  fit the real HFOV (and camera yaw), errors before/after calibration, distance effect,
           time to confirm; writes two plots.

  ../.venv-mac/bin/python bench/bearing_doe.py sheet
  ../.venv-mac/bin/python bench/bearing_doe.py run  [--host 192.168.10.2]
  ../.venv-mac/bin/python bench/bearing_doe.py analyze

Camera-yaw test (12-07: the camera was remounted turned a little; measure how much):
  ../.venv-mac/bin/python bench/bearing_doe.py --out tests/camera_yaw_1207 sheet --frame robot --reps 3
  ../.venv-mac/bin/python bench/bearing_doe.py --out tests/camera_yaw_1207 run [--host 10.42.0.1]
  ../.venv-mac/bin/python bench/bearing_doe.py --out tests/camera_yaw_1207 analyze
  --out keeps each test in its own folder (default tests/bearing_doe = the DR2 70 runs; `run`
  appends, so never point a new test there). analyze prints the CAMERA_YAW_DEG to set.

Bearing sign follows Vision/Geometry.py: + = LEFT (as seen from behind the robot, looking out).
Ground truth (--frame, chosen at `sheet`, saved in setup.json):
  lens   (DR2): tape a line straight out from under the lens along the CAMERA's axis.
  robot  (yaw test): tape a line straight out from under the lens PARALLEL to the ROBOT's
         straight-ahead (its centre line), so the camera's own turn shows up as an offset.
The target sits at distance d along that line and d*tan(angle) to the side; distances from the lens.
"""
import argparse, asyncio, csv, json, math, os, random, statistics, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DEFAULT_OUT = REPO / "tests" / "bearing_doe"   # the DR2 runs; set_out() points elsewhere for new tests
ANGLES = [-20, -10, 0, 10, 20]
DISTANCES = [1.5, 3.0]
REPS = 7
SEED = 450
ASSUMED_HFOV = 60.0           # the robot's HFOV during the DR2 runs (setup.json overrides it)


def set_out(path):
    """Every file this tool reads or writes lives in one test folder (12-07)."""
    global OUT, SHEET, RESULTS, RESULTS_F4, SETUP
    OUT = Path(path) if Path(path).is_absolute() else REPO / path
    SHEET, RESULTS, RESULTS_F4 = OUT / "run_sheet.csv", OUT / "results.csv", OUT / "results_f4.csv"
    SETUP = OUT / "setup.json"


set_out(DEFAULT_OUT)


def load_setup():
    """What the test was set up as. The DR2 folder predates setup.json: lens frame, 60 deg, yaw 0."""
    if SETUP.exists():
        return json.loads(SETUP.read_text())
    return {"frame": "lens", "hfov_deg": ASSUMED_HFOV, "camera_yaw_deg": 0.0}
CONFIRM_TIMEOUT_S = 10.0     # F4 mode: max wait from uncovering the lens to a confirmed turkey
SETTLE_S = 3.0               # bearing mode: max wait for a confirmed turkey after Enter
SAMPLE_S = 1.0
FIELDS = ["run", "distance_m", "true_deg", "side_offset_m", "mode", "detected", "t_confirm_s",
          "reported_deg", "bearing_sd", "n_samples", "frames_not_one", "conf", "clock"]


def side(deg):
    return "center" if deg == 0 else (f"{abs(deg)} deg LEFT" if deg > 0 else f"{abs(deg)} deg RIGHT")


def cmd_sheet(a):
    OUT.mkdir(parents=True, exist_ok=True)
    if SHEET.exists() and not a.force:
        sys.exit(f"{SHEET} exists; --force to overwrite (results.csv is keyed to it)")
    if RESULTS.exists():
        sys.exit(f"{RESULTS} already has runs: use a new --out folder for a new test")
    # The robot settings the runs are taken under, so analyze knows what it's correcting.
    sys.path.insert(0, str(REPO))
    from Vision import config as vcfg
    setup = {"frame": a.frame, "hfov_deg": vcfg.HFOV_DEG, "camera_yaw_deg": vcfg.CAMERA_YAW_DEG,
             "created": time.strftime("%Y-%m-%d %H:%M")}
    SETUP.write_text(json.dumps(setup, indent=2) + "\n")
    print(f"setup: {setup}  (the robot must run these same values: check its [Vision] startup line)")
    runs = [(d, ang) for d in a.distances for ang in ANGLES for _ in range(a.reps)]
    random.Random(a.seed).shuffle(runs)
    with SHEET.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "distance_m", "true_deg", "side_offset_m", "where"])
        for i, (d, ang) in enumerate(runs, 1):
            off = d * math.tan(math.radians(ang))
            w.writerow([i, d, ang, round(off, 3), side(ang)])
    print(f"wrote {SHEET}: {len(runs)} runs, seed {a.seed}")
    if a.frame == "robot":
        print("Lay the line from the ROBOT: start under the lens and run it straight ahead, parallel to the\n"
              "robot's centre line (e.g. measure equal distances from the two front wheels at two points).\n"
              "Do NOT aim it down the camera: the camera's turn is what this test measures.")
    print("Tape marks (side offset from that line, + = left):")
    for d in a.distances:
        print(f"  {d} m: " + "  ".join(f"{ang:+d} deg -> {d*math.tan(math.radians(ang)):+.3f} m" for ang in ANGLES))


def load_sheet():
    if not SHEET.exists():
        sys.exit("no run sheet yet: run `sheet` first")
    with SHEET.open() as f:
        return list(csv.DictReader(f))


def done_runs(path):
    if not path.exists():
        return set()
    with path.open() as f:
        return {int(r["run"]) for r in csv.DictReader(f)}


class Feed:
    """Latest confirmed turkeys from the UI websocket."""
    def __init__(self):
        self.turkeys, self.conf, self.t = [], [], 0.0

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
                            self.turkeys = m.get("turkeys") or []
                            self.conf = (m.get("meta") or {}).get("confidence") or []
                            self.t = time.monotonic()
            except Exception as e:                       # robot restart, cable blip
                print(f"[feed] {type(e).__name__}: {e}; retrying in 1 s")
                await asyncio.sleep(1)

    def best(self):
        """(bearing_deg, conf) of the most confident confirmed turkey, or None."""
        if not self.turkeys or time.monotonic() - self.t > 0.5:
            return None
        i = max(range(len(self.turkeys)), key=lambda k: self.conf[k] if k < len(self.conf) else 0)
        c = self.conf[i] if i < len(self.conf) else float("nan")
        return math.degrees(self.turkeys[i][2]), c


async def ainput(prompt):
    return await asyncio.get_running_loop().run_in_executor(None, input, prompt)


async def run_one(feed, f4):
    """Bearing mode (default): the decoy is already placed and the placer is out of frame; wait up to
    SETTLE_S for a confirmed turkey, then sample SAMPLE_S. F4 mode: Enter is pressed as the lens is
    uncovered, and the wait itself is the time to confirm."""
    t0 = time.monotonic()
    limit = CONFIRM_TIMEOUT_S if f4 else SETTLE_S
    while time.monotonic() - t0 < limit:
        if feed.best():
            break
        await asyncio.sleep(0.01)
    else:
        return dict(detected=0, t_confirm_s="", reported_deg="", bearing_sd="", n_samples=0,
                    frames_not_one=0, conf="")
    t_conf = time.monotonic() - t0
    bear, confs, not_one, t1 = [], [], 0, time.monotonic()
    while time.monotonic() - t1 < SAMPLE_S:
        b = feed.best()
        if b:
            bear.append(b[0]); confs.append(b[1])
        if len(feed.turkeys) != 1:
            not_one += 1
        await asyncio.sleep(1 / 30)
    if not bear:
        return dict(detected=0, t_confirm_s="", reported_deg="", bearing_sd="", n_samples=0,
                    frames_not_one=not_one, conf="")
    return dict(detected=1, t_confirm_s=round(t_conf, 3) if f4 else "",
                reported_deg=round(statistics.median(bear), 3),
                bearing_sd=round(statistics.pstdev(bear), 3), n_samples=len(bear),
                frames_not_one=not_one, conf=round(statistics.median(confs), 3))


async def cmd_run_async(a):
    feed = Feed()
    asyncio.create_task(feed.listen(f"ws://{a.host}:8000/ws"))
    print("waiting for the robot's vision feed (is Main.py running?) ...")
    while feed.t == 0.0:                                 # no run starts before real data arrives
        await asyncio.sleep(0.1)
    results = RESULTS_F4 if a.f4 else RESULTS
    sheet, done = load_sheet(), done_runs(results)
    todo = [r for r in sheet if int(r["run"]) not in done]
    mode = "f4" if a.f4 else "bearing"
    print(f"{len(done)} runs done, {len(todo)} to go. Mode: {mode}. s = skip, q = quit.")
    if a.f4:
        print("F4 mode: cover the camera lens with a card, place the decoy, press Enter, THEN pull the card right away.\n"
              "Times include your hand delay, so they're an upper bound. Quit with q, not Ctrl-C.")
    else:
        print("Placer: put the decoy on the mark, then step fully out of the camera's view.\n"
              "Laptop: press Enter only once the placer is out of frame (v1 can call a person a turkey).")
    new_file = not results.exists()
    with results.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        from collections import deque
        queue = deque(todo)                               # skipped / redo runs go to the back, same session
        while queue:
            r = queue.popleft()
            off = float(r["side_offset_m"])
            print(f"\nRun {r['run']}/{len(sheet)}: {float(r['distance_m']) / 0.3048:.0f} ft line, {r['where']} "
                  f"(tape: {abs(off) / 0.0254:.1f} in {'left' if off > 0 else 'right' if off < 0 else 'on center'}"
                  f" = {off:+.3f} m).")
            if a.f4:
                while feed.best():                       # the lens must be covered before the clock starts
                    print("  still seeing a turkey: cover the lens fully", end="\r")
                    await asyncio.sleep(0.2)
            k = (await ainput("  Enter = " + ("then pull the card" if a.f4 else "placed, placer out of frame")
                              + " > ")).strip().lower()
            if k == "q":
                break
            if k == "s":
                queue.append(r); print(f"  skipped: moved to the end ({len(queue)} left)")
                continue
            if a.f4 and feed.best():
                print("  A turkey was already confirmed when Enter was pressed (lens uncovered too early). "
                      "Not logged; moved to the end of the list. Press Enter AS the card comes off.")
                queue.append(r)
                continue
            res = await run_one(feed, a.f4)
            row = dict(run=r["run"], distance_m=r["distance_m"], true_deg=r["true_deg"],
                       side_offset_m=r["side_offset_m"], mode=mode, clock=time.strftime("%H:%M:%S"), **res)
            if res["detected"]:
                extra = f"confirmed in {res['t_confirm_s']:.2f} s, " if a.f4 else ""
                print(f"  {extra}reported {res['reported_deg']:+.1f} deg (true {int(r['true_deg']):+d}), "
                      f"spread {res['bearing_sd']:.2f} deg over {res['n_samples']} frames, conf {res['conf']}")
                if res["frames_not_one"]:
                    print(f"  WARNING: {res['frames_not_one']} frames had 0 or 2+ turkeys "
                          "(someone in frame? decoy flickering?). Consider r = redo.")
                if res["n_samples"] < 15:
                    print(f"  WARNING: only {res['n_samples']} of ~30 frames had a confirmed turkey (flickering). "
                          "Consider r = redo.")
                true, rep = int(r["true_deg"]), res["reported_deg"]
                if true and rep * true < 0 and abs(rep) > 3:
                    print("  !!! SIGN MISMATCH: the robot says the opposite side. Either the decoy is on the wrong "
                          "side's mark, or the camera image is mirrored. STOP and check before more runs.")
                elif abs(rep - true) > 15:
                    print(f"  !!! {rep - true:+.0f} deg from the mark: probably the wrong object (the placer?) or "
                          "the wrong mark. Check, then r = redo.")
            else:
                print(f"  NOT confirmed within {CONFIRM_TIMEOUT_S if a.f4 else SETTLE_S:.0f} s. "
                      "Enter keeps it as a real miss; r = redo if the setup was off.")
            k = (await ainput("  keep this run? [Enter = yes, r = redo later, q = keep and quit] > ")).strip().lower()
            if k == "r":
                queue.append(r); print(f"  will redo at the end ({len(queue)} left)")
                continue
            w.writerow(row); f.flush()
            if k == "q":
                break
    print(f"\nresults in {results}")


def tan_model(true_deg, k, yaw):
    """Reported bearing under the robot's assumed HFOV when the real HFOV gives scale k and the
    camera is yawed by `yaw` deg (+ = aimed left): tan(rep) = k * tan(true - yaw)."""
    import numpy as np
    return np.degrees(np.arctan(k * np.tan(np.radians(true_deg - yaw))))


def cmd_analyze(a):
    """Runs the analysis and also saves everything it prints to tests/bearing_doe/summary.txt."""
    import contextlib, io
    buf = io.StringIO()

    class Tee(io.TextIOBase):
        def write(self, s):
            sys.__stdout__.write(s); buf.write(s); return len(s)

    try:
        with contextlib.redirect_stdout(Tee()):
            _analyze(a)
    finally:
        (OUT / "summary.txt").write_text(buf.getvalue())
        print(f"summary saved to {OUT / 'summary.txt'}")


def _analyze(a):
    import numpy as np
    from scipy import optimize, stats
    setup = load_setup()
    assumed_hfov = float(setup["hfov_deg"])
    robot_yaw = float(setup.get("camera_yaw_deg", 0.0))
    print(f"test folder {OUT.relative_to(REPO) if OUT.is_relative_to(REPO) else OUT}: frame {setup['frame']}, "
          f"robot ran HFOV {assumed_hfov:g} deg, CAMERA_YAW_DEG {robot_yaw:+g}")
    rows = list(csv.DictReader(RESULTS.open())) if RESULTS.exists() else []
    f4rows = list(csv.DictReader(RESULTS_F4.open())) if RESULTS_F4.exists() else []
    det = [r for r in rows if r["detected"] == "1"]
    print(f"{len(rows)} runs logged, {len(det)} confirmed, {len(rows) - len(det)} misses")
    dists = sorted({float(r["distance_m"]) for r in rows})
    for d in dists:
        for ang in ANGLES:
            cell = [r for r in rows if float(r["distance_m"]) == d and int(r["true_deg"]) == ang]
            hit = sum(r["detected"] == "1" for r in cell)
            if cell and hit < len(cell):
                print(f"  misses at {d} m {ang:+d} deg: {len(cell) - hit} of {len(cell)}")
    if len(det) < 3:
        sys.exit("not enough confirmed runs to fit")
    t = np.array([float(r["true_deg"]) for r in det])
    rep = np.array([float(r["reported_deg"]) for r in det])
    dist = np.array([float(r["distance_m"]) for r in det])
    tc = np.array([float(r["t_confirm_s"]) for r in f4rows if r.get("t_confirm_s")])
    # The robot already added its CAMERA_YAW_DEG; take it back out so the fit sees the lens alone.
    rep_lens = rep - robot_yaw
    (k, yaw), _ = optimize.curve_fit(tan_model, t, rep_lens, p0=[1.0, 0.0])
    hfov = 2 * math.degrees(math.atan(math.tan(math.radians(assumed_hfov / 2)) / k))
    corrected = np.degrees(np.arctan(np.tan(np.radians(rep_lens)) / k)) + yaw
    err_b, err_a = rep - t, corrected - t
    print(f"\nFitted HFOV = {hfov:.1f} deg (robot assumes {assumed_hfov:g}); camera yaw offset {yaw:+.2f} deg "
          f"(+ = aimed left)")
    err_h = np.degrees(np.arctan(np.tan(np.radians(rep_lens)) / k)) - t   # HFOV fixed, yaw not set
    err_y = rep_lens + yaw - t                                              # yaw set, HFOV unchanged
    for name, e in (("before", err_b), ("after, HFOV + aim", err_a), ("after, HFOV only (robot setting)", err_h),
                    ("after, CAMERA_YAW_DEG only", err_y)):
        print(f"error {name}: mean {e.mean():+.2f} deg, SD {e.std(ddof=1):.2f}, "
              f"mean |err| {np.abs(e).mean():.2f}, max |err| {np.abs(e).max():.2f}, "
              f"within 2.5 deg: {np.mean(np.abs(e) <= 2.5)*100:.0f}%")
    g = [err_a[dist == d] for d in dists if (dist == d).sum() >= 2]
    if len(g) == 2 and len(dists) == 2:
        tt = stats.ttest_ind(g[0], g[1], equal_var=False)
        print(f"distance effect (after cal, Welch t): {dists[0]} m mean {g[0].mean():+.2f} vs "
              f"{dists[1]} m mean {g[1].mean():+.2f}, p = {tt.pvalue:.3f}")
    print("\nPer position (deg; mean ± SD across reps):")
    for d in dists:
        for ang in ANGLES:
            m = (dist == d) & (t == ang)
            n = int(m.sum())
            if not n:
                continue
            sd = lambda x: x.std(ddof=1) if n > 1 else 0.0
            print(f"  {d / 0.3048:.0f} ft {ang:+3d}: n={n}  reported {rep[m].mean():+6.2f} ± {sd(rep[m]):.2f}  "
                  f"error before {err_b[m].mean():+5.2f} ± {sd(err_b[m]):.2f}  after {err_a[m].mean():+5.2f} ± {sd(err_a[m]):.2f}")
    if setup["frame"] == "robot":
        print(f"\nTo apply: set CAMERA_YAW_DEG = {yaw:+.1f} in Vision/config.py (the camera's turn from the "
              f"robot's straight-ahead; it replaces the {robot_yaw:+g} the robot ran with)."
              + (f" HFOV also fits {hfov:.1f} vs {assumed_hfov:g}: change HFOV_DEG only if 'HFOV + aim' "
                 "beats 'CAMERA_YAW_DEG only' by a lot." if abs(hfov - assumed_hfov) > 1.0 else "")
              + " Then re-run a few positions (a new --out folder) to check.")
    else:
        print(f"\nTo apply the fix on the robot: start Main.py with VISION_HFOV_DEG={hfov:.1f} (or set HFOV_DEG in "
              "Vision/config.py), then re-run a few positions to check. In this lens frame the yaw is the camera "
              "against its own taped axis, not the robot's: measure the mount with --frame robot. If the 'after' "
              "errors still bend at +/-20 deg, the lens needs the checkerboard calibration, not just a field of view.")
    if len(tc) >= 2:
        print(f"time to confirm (F4 runs, n={len(tc)}): mean {tc.mean():.2f} s, SD {tc.std(ddof=1):.2f}, "
              f"max {tc.max():.2f} (F4 target 1 s; includes the operator's Enter-press lag)")
    else:
        print("time to confirm: no F4 runs logged (run with --f4)")
    print("NOTE: the 'after' errors use the HFOV fitted from these same runs, so they are an "
          "in-sample estimate; confirm on fresh runs before claiming F5 passes.")

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plots = OUT
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(6, 5))
    for d, mk in zip(dists, ("o", "s", "^")):
        m = dist == d
        ax.scatter(t[m] + rng.uniform(-0.6, 0.6, m.sum()), rep[m], marker=mk, alpha=0.7, label=f"{d / 0.3048:.0f} ft")
    xs = np.linspace(min(ANGLES) - 2, max(ANGLES) + 2, 50)
    ax.plot(xs, xs, "k--", lw=1, label="y = x (perfect)")
    ax.plot(xs, tan_model(xs, k, yaw) + robot_yaw, "C3", lw=1.5,
            label=f"fit: HFOV {hfov:.0f} deg, yaw {yaw:+.1f} deg")
    ax.set_xlabel("True bearing (deg, + = left)"); ax.set_ylabel("Reported bearing (deg)")
    ax.set_title("Reported vs. true bearing"); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(plots / "bearing_reported_vs_true.png", dpi=200)
    fig, ax = plt.subplots(figsize=(6, 5))
    after = ((err_y, f"after (CAMERA_YAW_DEG = {yaw:+.1f})") if setup["frame"] == "robot"
             else (err_h, f"after (HFOV set to {hfov:.0f} deg)"))
    for e, lab, off in ((err_b, f"before (robot as run: HFOV {assumed_hfov:g}, yaw {robot_yaw:+g})", -0.8),
                        (after[0], after[1], 0.8)):
        ax.scatter(t + off + rng.uniform(-0.3, 0.3, len(t)), e, alpha=0.7, label=lab)
    ax.axhspan(-2.5, 2.5, color="C2", alpha=0.12, label="F5: within 2.5 deg")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("True bearing (deg, + = left)"); ax.set_ylabel("Bearing error (deg)")
    ax.set_title("Bearing error by angle"); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(plots / "bearing_error_by_angle.png", dpi=200)
    print(f"plots in {plots}/")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DEFAULT_OUT.relative_to(REPO)),
                    help="test folder (default tests/bearing_doe = the DR2 runs; use a new one per test)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sheet")
    s.add_argument("--frame", choices=("lens", "robot"), default="lens",
                   help="ground truth: the camera's own axis (DR2) or the robot's straight-ahead (yaw test)")
    s.add_argument("--reps", type=int, default=REPS)
    s.add_argument("--distances", type=float, nargs="+", default=DISTANCES)
    s.add_argument("--seed", type=int, default=SEED)
    s.add_argument("--force", action="store_true")
    r = sub.add_parser("run")
    r.add_argument("--host", default="192.168.10.2")
    r.add_argument("--f4", action="store_true", help="time-to-confirm runs: cover the lens, Enter as you uncover")
    sub.add_parser("analyze")
    a = ap.parse_args()
    set_out(a.out)
    if a.cmd == "sheet":
        cmd_sheet(a)
    elif a.cmd == "run":
        asyncio.run(cmd_run_async(a))
    else:
        cmd_analyze(a)


if __name__ == "__main__":
    main()
