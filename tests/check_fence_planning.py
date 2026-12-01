"""
check_fence_planning.py: A* plans inside the geofence, and the scan doesn't stall at a waypoint the
fence pulled inside. Laptop only (needs the venv's casadi + scipy). Run from the repo root:

    python tests/check_fence_planning.py            # ~1-2 min
    python tests/check_fence_planning.py --control  # also runs the old arrival check, which stalls

  1. Map.ApplyFence closes exactly the free cells whose centre is outside the fence; walls keep
     their value; cells inside stay free.
  2. A detour that only exists outside the fence: without the fence A* takes it, with the fence it
     doesn't (it stops at the closest reachable inside cell instead of crossing).
  3. Real Zone.csv + geofence.json: routes from the sim start to every scan waypoint (three of
     them outside the fence) stay inside, every cell centre >= 0 m from the edge.
  4. Closed loop on Zone.csv (planner + A* + MPC + simulated drivetrain + the real Geofence): the
     scan's first waypoint is outside the fence. The robot reaches the clipped point, finishes its
     360 deg look, and moves on to the next waypoint, never leaving the fence or latching STOP.
     (Before the fix it held at the edge forever: --control shows it.)
Exit code 0 means every check passed.
"""

import argparse
import asyncio
import contextlib
import io
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from Navigation import MapUpdater, PathGenerator  # noqa: E402
from Navigation.Geofence import Geofence  # noqa: E402

FAILS = 0


def check(name, ok, detail=""):
    global FAILS
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    FAILS += 0 if ok else 1


class GridMap:
    """A MapUpdater.Map stand-in on a hand-made grid."""
    def __init__(self, grid):
        self.Zone_Map = np.array(grid, dtype=int)

    ApplyFence = MapUpdater.Map.ApplyFence


def plan(m, start, goal):
    PathGenerator._static_hash = None          # the EDT cache keys on the static layer
    return PathGenerator.GenerateTrajectory(m, np.array(start, float), np.array(goal, float))


# 1. ApplyFence ────────────────────────────────────────────────────────────────
fence = Geofence()                                   # Navigation/geofence.json
m = MapUpdater.Map()
before = m.Zone_Map.copy()
n = m.ApplyFence(fence)
h, w = before.shape
want = {(x, y) for y in range(h) for x in range(w)
        if before[y, x] not in (1, -1) and fence.signed_dist(x, y) < 0}
got = {(x, y) for y in range(h) for x in range(w) if before[y, x] != -1 and m.Zone_Map[y, x] == -1}
check("ApplyFence closes exactly the free cells outside the fence", got == want and n == len(want), f"{n} cells")
check("walls keep their value", np.all(m.Zone_Map[before == 1] == 1))
inside_free = [(x, y) for y in range(h) for x in range(w)
               if before[y, x] == 0 and fence.signed_dist(x, y) >= 0]
check("free cells inside stay free", all(m.Zone_Map[y, x] == 0 for x, y in inside_free), f"{len(inside_free)} cells")

# 2. A detour only outside the fence ───────────────────────────────────────────
grid = np.zeros((30, 30), dtype=int)
grid[:, 15] = 1          # a wall down the middle...
grid[2, 15] = 0          # ...with one gap near the top
box = Geofence(polygon=[[2.0, 27.0], [28.0, 27.0], [28.0, 8.0], [2.0, 8.0]])   # excludes the gap
g = GridMap(grid)
p_open = plan(g, (5, 20), (25, 20))
check("no fence: A* goes through the gap at the top", any(y <= 3 for _, y in p_open), f"{len(p_open)} cells")
g.ApplyFence(box)
p_fenced = plan(g, (5, 20), (25, 20))
check("fenced: A* never leaves the fence", all(box.signed_dist(x, y) >= 0 for x, y in p_fenced),
      f"ends at {p_fenced[-1]}")

# 3. Real map routes ───────────────────────────────────────────────────────────
wps = [(15.0, 74.0), (31.0, 70.0), (41.0, 51.0), (30.0, 27.0), (38.0, 15.0), (32.0, 42.0)]
worst = np.inf
for wx, wy in wps:
    goal = fence.clip_target(wx, wy)
    path = plan(m, (15.0, 75.0), goal)
    worst = min(worst, min(fence.signed_dist(x, y) for x, y in path))
check("Zone.csv: routes to all 6 scan waypoints stay inside the fence", worst >= 0.0,
      f"closest cell centre {worst:.2f} m inside")


# 4. Closed loop: the scan moves past a clipped waypoint ─────────────────────
class Pub:
    def __init__(self):
        self.subs = []

    def subscribe(self, cb):
        self.subs.append(cb)

    async def publish(self, data):
        for cb in self.subs:
            await cb(data)


async def scan_run(old_arrival=False, timeout_s=150.0):
    import StatePlanner.StatePlannerReceiver as spr
    from DriveTrain.DriveTrainDriver import MotorDriver
    from Navigation.NavigationDriver import TrajectoryTracker

    outside, inside = np.array([30.0, 27.0]), np.array([40.0, 70.0])
    spr.StatePlannerReceiver._load_waypoints = lambda self, path: [outside.copy(), inside.copy()]
    fence = Geofence()
    pubs = {k: Pub() for k in ("drive", "slip", "pose", "nav_motion", "mpc", "sp_motion", "macro",
                               "canine", "fence")}
    dt = MotorDriver(pubs["pose"], pubs["slip"], Simulated=True)
    dt._dr_state[:] = [15.0, 75.0, 0.0]
    with contextlib.redirect_stdout(io.StringIO()):
        nav = TrajectoryTracker(pubs["drive"], pubs["nav_motion"], pubs["mpc"], Verbose=False)
    nav.Map.ApplyFence(fence)
    planner = spr.StatePlannerReceiver(pubs["macro"], pubs["canine"], pubs["sp_motion"], geofence=fence)
    if old_arrival:                                    # what the code did before the fix
        planner._scan_goal = lambda: (np.asarray(planner._scan_target[:2], float), False)
    pose = {"p": dt._dr_state.copy()}
    track = []

    async def on_pose(d):
        pose["p"] = np.asarray(d, float)[:3].copy()

    async def fence_loop():
        while True:
            await pubs["fence"].publish(fence.message(*pose["p"][:2]))
            track.append(fence.signed_dist(*pose["p"][:2]))
            await asyncio.sleep(0.1)

    pubs["drive"].subscribe(dt.MotorCommandReceiver)
    for cb in (nav.RobotPose_Receiver, planner.RobotPose_Receiver, on_pose):
        pubs["pose"].subscribe(cb)
    pubs["sp_motion"].subscribe(nav.TrajectoryCMD_Receiver)
    pubs["fence"].subscribe(planner.Geofence_Receiver)

    loop = asyncio.get_event_loop()
    with contextlib.redirect_stdout(io.StringIO()):
        tasks = [loop.create_task(c) for c in (dt.DriveTrainDriver_Runner(), fence_loop())]
        await asyncio.sleep(0.5)
        await planner.MacroState_Receiver({"Id": "UnlockUI"})
        t0 = loop.time()
        while loop.time() - t0 < timeout_s and planner._scan_idx < 1:
            await asyncio.sleep(0.5)
        for t in tasks:
            t.cancel()
        planner._cancel_current_task()
        nav.shutdown() if hasattr(nav, "shutdown") else None
    return {"idx": planner._scan_idx, "t": loop.time() - t0, "min_d": min(track) if track else None,
            "latched": planner._geofence_gate.latched, "pose": pose["p"]}


ap = argparse.ArgumentParser()
ap.add_argument("--control", action="store_true", help="also run the old arrival check (stalls, ~2.5 min)")
args = ap.parse_args()

r = asyncio.run(scan_run())
check("scan: reaches the clipped waypoint and moves on to the next one", r["idx"] >= 1,
      f"idx {r['idx']} after {r['t']:.0f} s, robot at ({r['pose'][0]:.1f}, {r['pose'][1]:.1f})")
check("scan: never outside the fence", r["min_d"] is not None and r["min_d"] >= 0.0,
      f"closest {r['min_d']:.2f} m inside the edge")
check("scan: no STOP latch needed", not r["latched"])
if args.control:
    c = asyncio.run(scan_run(old_arrival=True))
    print(f"[INFO] control (old arrival check): idx {c['idx']} after {c['t']:.0f} s"
          f" -> {'stalled at the edge, as before the fix' if c['idx'] < 1 else 'did NOT stall'}")

print("\nALL PASS" if FAILS == 0 else f"\n{FAILS} check(s) FAILED")
sys.exit(1 if FAILS else 0)
