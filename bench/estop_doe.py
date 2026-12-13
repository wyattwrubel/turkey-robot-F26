"""
estop_doe.py: the S3 E-stop test (12-13), run like bench/f5_range_doe.py.

Runs on the laptop. During `run` it only LISTENS to the robot's UI websocket (the "state" messages:
is_estopped and the Speed Limit slider) to confirm each trial; it sends nothing and moves nothing.
You drive from the UI page in MANUAL as usual. The stop time itself comes from the robot's own logs:
`analyze` copies the Pi's test-logs/estop_*.csv and DriveTrain/Encoder/encoder_log_*.csv over ssh
(alias turkeybot) and times each stop.

  run      walk the 18-trial order (3 speeds x 2 methods x 3, shuffled). Per trial: set the Speed
           Limit slider, press Enter here, then in the browser hold W, and once at speed either click
           E-STOP (button) or close the tab (close_tab, the 1 s heartbeat stop). Wait for the wheels
           to stop, come back, press Enter: it says whether it saw the E-stop and the slider value.
           Then reopen the page if you closed it, and press RESET. Resumable.
  analyze  fetch the robot logs, match each E-stop to its trial window, and time it.

Starting over (12-13): move trials.csv out of the test folder (and old estop logs on the Pi into a
subfolder of test-logs/); the next `run` starts again at trial 1 of the same order.

  ../.venv-mac/bin/python bench/estop_doe.py run [--wheels down|up]
  ../.venv-mac/bin/python bench/estop_doe.py analyze

S3 (revised V&V plan): stops within <= 2 s of an emergency stop command from the remote interface,
or of losing the interface connection. Start of the clock: button = when the robot received the
E-STOP (estop log t_unix); close_tab = the page's last heartbeat (estop log last_heartbeat_unix), as
the plan defines it. Stop = the first encoder-log sample after that with both wheels under 0.05 m/s.
Laptop-to-Pi network delay is not in the button numbers. Both clocks come from the robot.
"""
import argparse, asyncio, csv, json, math, statistics, subprocess, sys, time
from collections import deque
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO.parent / "verification" / "S3-estop"     # ~/Projects/turkey-robot/verification/S3-estop
PI_DIR = "/home/turkeysquad/ME450/MainDesign"
STOPPED_MS = 0.05
FIELDS = ["trial", "speed_m_s", "method", "wheels", "t_start_unix", "t_end_unix", "estop_seen",
          "slider_m_s", "clock"]


class Feed:
    def __init__(self):
        self.estopped, self.speed, self.t, self.estop_at = None, None, 0.0, None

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
                        if m.get("type") == "state":
                            e = bool(m.get("is_estopped"))
                            if e and not self.estopped:
                                self.estop_at = time.time()
                            self.estopped, self.speed, self.t = e, m.get("speed_ms"), time.monotonic()
            except Exception as e:
                print(f"[feed] {type(e).__name__}: {e}; retrying in 1 s")
                await asyncio.sleep(1)


async def ainput(prompt):
    try:
        return await asyncio.get_running_loop().run_in_executor(None, input, prompt)
    except EOFError:
        return "q"


async def cmd_run_async(a):
    out = Path(a.out).expanduser()
    order = list(csv.DictReader((out / "trial_order.csv").open()))
    results = out / "trials.csv"
    done = {r["trial"] for r in csv.DictReader(results.open())} if results.exists() else set()
    feed = Feed()
    asyncio.create_task(feed.listen(f"ws://{a.host}:{a.port}/ws"))
    print("waiting for the robot's state feed (is Main.py running?) ...")
    while feed.t == 0.0:
        await asyncio.sleep(0.1)
    todo = deque(r for r in order if r["trial"] not in done)
    print(f"{len(done)} trials done, {len(todo)} to go (wheels {a.wheels}). Enter = go, s = skip, q = quit.")
    new = not results.exists()
    with results.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        while todo:
            r = todo.popleft()
            how = "click E-STOP" if r["method"] == "button" else "CLOSE THE TAB (Cmd+W) while holding W"
            print(f"\nTrial {r['trial']}/{len(order)}: {r['speed_m_s']} m/s, then {how}")
            if feed.estopped:
                print("  the robot is still E-stopped: press RESET on the page first")
            k = (await ainput(f"  slider at {r['speed_m_s']}, robot reset and ready? Enter, then go drive > ")).strip().lower()
            if k == "q":
                break
            if k == "s":
                todo.append(r); print("  moved to the end"); continue
            t0, feed.estop_at = time.time(), None
            await ainput("  ... drive, stop it, wait for the wheels to stop, then Enter > ")
            t1 = time.time()
            seen = feed.estop_at is not None
            sl = feed.speed
            print(f"  E-stop {'SEEN at ' + datetime.fromtimestamp(feed.estop_at).strftime('%H:%M:%S') if seen else 'NOT seen'}"
                  f" | slider was {sl} m/s" + ("" if sl is None or abs(float(sl) - float(r['speed_m_s'])) < 0.05
                                               else f"  (!! trial wants {r['speed_m_s']})"))
            k = (await ainput("  keep? [Enter = yes, r = redo later, q = keep and quit] > ")).strip().lower()
            if k == "r":
                todo.append(r); print(f"  will redo at the end ({len(todo)} left)"); continue
            w.writerow(dict(trial=r["trial"], speed_m_s=r["speed_m_s"], method=r["method"], wheels=a.wheels,
                            t_start_unix=f"{t0:.3f}", t_end_unix=f"{t1:.3f}", estop_seen=int(seen),
                            slider_m_s=sl, clock=time.strftime("%H:%M:%S")))
            f.flush()
            if k == "q":
                break
            print("  now: reopen the page if you closed it, press RESET, drive back to the start")
    print(f"\ntrials in {results}")


def fetch(out):
    """Fresh copies every time: raw/ is emptied first, then the Pi's estop logs (test-logs/ top level only;
    older runs are moved into subfolders there) and its 3 newest encoder logs are copied in."""
    raw = out / "raw"; raw.mkdir(exist_ok=True)
    for old in raw.glob("*.csv"):
        old.unlink()
    newest = subprocess.run(["ssh", "turkeybot", f"ls -t {PI_DIR}/DriveTrain/Encoder/encoder_log_*.csv | head -3"],
                            capture_output=True, text=True).stdout.split()
    for src in [f"{PI_DIR}/test-logs/estop_*.csv"] + newest:
        subprocess.run(["scp", "-q", f"turkeybot:{src}", str(raw)], check=False)
    return raw


def enc_rows(raw, day):
    """(unix time, v_l, v_r) from every encoder log; its timestamp is 'DD HH:MM:SS.mmm' on the Pi clock."""
    rows = []
    for p in sorted(raw.glob("encoder_log_*.csv")):
        for r in csv.DictReader(p.open()):
            try:
                dd, hms = r["timestamp"].split(" ")
                t = datetime.strptime(f"{day.year}-{day.month:02d}-{int(dd):02d} {hms}", "%Y-%m-%d %H:%M:%S.%f").timestamp()
                rows.append((t, float(r["v_l_ms"]), float(r["v_r_ms"])))
            except (ValueError, KeyError):
                continue
    return sorted(rows)


def cmd_analyze(a):
    out = Path(a.out).expanduser()
    trials = list(csv.DictReader((out / "trials.csv").open()))
    raw = out / "raw" if a.no_fetch else fetch(out)
    events = []
    for p in sorted(raw.glob("estop_*.csv")):
        for r in csv.DictReader(p.open()):
            if r["event"] in ("estop_button", "heartbeat_timeout"):
                t = float(r["last_heartbeat_unix"]) if r["event"] == "heartbeat_timeout" and r["last_heartbeat_unix"] else float(r["t_unix"])
                events.append((float(r["t_unix"]), r["event"], t))
    day = datetime.fromtimestamp(float(trials[0]["t_start_unix"]))
    enc = enc_rows(raw, day)
    rows = []
    for tr in trials:
        ts, te = float(tr["t_start_unix"]) - 5, float(tr["t_end_unix"]) + 5          # clocks agree to ~3 s
        want = "estop_button" if tr["method"] == "button" else "heartbeat_timeout"
        ev = [e for e in events if ts <= e[0] <= te and e[1] == want]
        x = dict(trial=tr["trial"], speed_m_s=tr["speed_m_s"], method=tr["method"], wheels=tr["wheels"])
        if not ev:
            x.update(note=f"no {want} in the robot's log for this trial"); rows.append(x); continue
        t0 = ev[0][2]
        before = [abs(v) for t, vl, vr in enc if t0 - 0.6 <= t <= t0 for v in (vl, vr)]
        after = [(t, vl, vr) for t, vl, vr in enc if t >= t0]
        stop = next((t for t, vl, vr in after if abs(vl) < STOPPED_MS and abs(vr) < STOPPED_MS), None)
        x.update(start_unix=f"{t0:.3f}", speed_before_m_s=round(statistics.median(before), 2) if before else "",
                 stop_s=round(stop - t0, 3) if stop is not None else "", within_2s=int(stop is not None and stop - t0 <= 2.0))
        rows.append(x)
    cols = ["trial", "speed_m_s", "method", "wheels", "speed_before_m_s", "stop_s", "within_2s", "start_unix", "note"]
    with (out / "results_scored.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
    print(f"{'trial':>5} {'speed':>5} {'method':>9} {'at stop':>7} {'stop s':>6}  ok")
    for x in rows:
        print(f"{x['trial']:>5} {x['speed_m_s']:>5} {x['method']:>9} {str(x.get('speed_before_m_s', '')):>7} "
              f"{str(x.get('stop_s', '')):>6}  {'PASS' if x.get('within_2s') else 'FAIL'} {x.get('note', '')}")
    print("\nper speed x method (stop time, s):")
    for v in ("0.5", "1.0", "2.0"):
        for m in ("button", "close_tab"):
            g = [float(x["stop_s"]) for x in rows if x["speed_m_s"] == v and x["method"] == m and x.get("stop_s") not in ("", None)]
            if g:
                print(f"  {v} m/s {m:9}: n={len(g)} mean {statistics.mean(g):.2f}  max {max(g):.2f}")
    ok = sum(int(x.get("within_2s", 0)) for x in rows)
    print(f"\nwithin 2 s: {ok}/{len(rows)}   per trial: {out / 'results_scored.csv'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--host", default="192.168.10.2"); r.add_argument("--port", type=int, default=8000)
    r.add_argument("--wheels", choices=("down", "up"), default="down", help="wheels on the floor or on blocks")
    an = sub.add_parser("analyze"); an.add_argument("--no-fetch", action="store_true", help="use logs already in raw/")
    a = ap.parse_args()
    asyncio.run(cmd_run_async(a)) if a.cmd == "run" else cmd_analyze(a)


if __name__ == "__main__":
    main()
