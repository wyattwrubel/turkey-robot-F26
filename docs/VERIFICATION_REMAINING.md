# Finishing the verification tests

Written Sun 12/13 for the team. I'm off campus after today, so this is everything needed to run the
remaining tests, save the data, and score them without me. You already have the status table. This
covers the tests marked **To do** on it.

Everything here is in the robot repo (`git pull` on `main`). The robot's Pi already has the same code.

## What's already done

| Spec | Result |
|---|---|
| F4 detection time | 9/9 pass, mean 0.20 s, max 0.26 s (spec ≤ 1 s) |
| F5 distance + bearing | Distance 32/36, bearing 28/36 (misses explained in the status table) |
| F6 LiDAR detection | 24/24 (spec ≥ 95%) |
| S3 E-stop, button + closing the tab | 18/18 within 2 s, after fixing a bug the test found |
| S4 no camera frames saved | Code check done; nothing saved, the live view is the only feed off the robot |

I have the raw data and analysis for these. You don't need to redo them.

## What's left

| # | Test | Spec | Time | Needs |
|---|---|---|---|---|
| 1 | E-stop stops head and barking, plus sound level | S3, S4 | 10 min | charged servo battery, dB meter app |
| 2 | Low light + person in view | F2, F3 | 20 min | lux meter app, one extra person, a room you can dim |
| 3 | Chase: clearance and speed | S1, S2 | 20 min | open floor about 10 m long, a box |
| 4 | 60-minute run | D1 | 70 min | every battery fully charged |

Karthik owns F1 to F3 offline (the image evaluation). That isn't on the robot.

## Before you start

**Bring:** the decoy, a tape measure, painter's tape, a box at least knee high (a backpack on a chair
works), a phone with a free lux meter app and a free sound meter (dB) app, and the data sheet at the
bottom of this doc.

**Batteries:** charge the drivetrain battery (12 V, 18 Ah) until it reads about 12.7 V at rest, and the
servo battery (6 V pack). The Pi has its own battery hat; plug it in between sessions.

**Connecting:** join the robot's Wi-Fi **TurkeySquad** (ask me for the password). Then:
- UI page: `http://10.42.0.1:8000`
- Log in to the Pi: `ssh turkeysquad@10.42.0.1` (team Pi password)

Over the Ethernet cable it's `192.168.10.2` instead of `10.42.0.1`, but the cable drops for a few seconds
now and then, so use Wi-Fi.

**Starting the robot program** (after logging in to the Pi; drivetrain battery and master switch on):

```bash
bash ~/ME450/MainDesign/tools/pi-start.sh
```

That starts it with the decoy distance setting, which every test below wants. Wait about 30 s, then
open the UI page. It refuses to start if a motor controller or the LiDAR isn't plugged in, and says
which.

**Stopping it:**

```bash
bash ~/ME450/MainDesign/tools/pi-stop.sh
```

Every start makes a fresh set of log files, so stopping and restarting between tests is fine.

## Safety

- The robot weighs 72 lb. In AUTO it drives itself toward the decoy, about 1 m/s. One person stays at the
  **master switch** for every driving test.
- **E-STOP** is bottom left on the UI. Closing the UI tab also stops it, within about 1.7 s.
- The LiDAR stops the robot when anything is within 1 m of it, **in AUTO only**. In MANUAL nothing stops
  you but you. The LiDAR can't see behind the robot.
- The camera can mistake a person for a turkey. During AUTO runs, nobody stands in front of the robot
  near the decoy. Stand behind the robot or well off to the sides.
- If it stops on its own and the UI shows a red drive fault (a motor pulled too much current), press
  **RESET DRIVE FAULT**.

## Clock times

Every log on the robot is stamped with the robot's clock, which matches a phone to within a few seconds.
For each trial or run, write down the **start and end time from your phone** (to the second), and leave
at least 10 s between runs. That's how the logs get matched to your trials later.

All distances are measured **from the front bumper** of the robot.

---

## Test 1: E-stop stops the head and barking, and sound level (S3, S4)

1. Servo switch on, servo battery charged. Start the robot program.
2. Decoy about **0.8 m** straight in front of the bumper. That's inside the 1 m stop, so the wheels stay put.
3. Press **AUTO**. It barks and moves its head. Before you stop it, hold the dB app **1 m from the
   robot's speaker** through a couple of barks and write down the **peak dB**.
4. Press **E-STOP**. Write down: did the head stop (yes/no), did the barking stop (yes/no), did the
   wheels move at all (yes/no).
5. Press **RESET**. Do **3 trials**.

**Pass:** S3, head and barking stop every time. S4, peak sound ≤ 80 dB at 1 m. Note the room's
background dB with the robot quiet too. The E-STOP presses are logged on the robot automatically.

## Test 2: Low light + person in view (F2, F3)

Robot parked in **MANUAL** the whole time (it won't drive).

**Setup:**
- Decoy **5 m** straight out from the bumper, side-on.
- A person standing **5 m out and 2 m to the robot's left** (tape both spots). That puts the person
  21° left of the decoy as the robot sees it.
- Three light levels, measured with the lux app **at the decoy, phone facing the robot**:
  room lights, dim (some lights off), near dark.

**Each trial (about 10 s):**
1. Write down the start time and the lux.
2. Person and decoy in place, everyone else out of the camera's view. Wait 10 s.
3. Write down the end time.

Do **5 trials at each light level** (15 total), mixing up the order of the levels.

**Score each trial** (after copying the logs off, see "Saving the data"):

```bash
python3 bench/vv_summarize.py lowlight vision_objects_<file>.csv --frames vision_frames_<file>.csv \
  --start HH:MM:SS --end HH:MM:SS --person-bearing 21
```

It reports whether the decoy was confirmed as a turkey and whether the person was ever confirmed as a turkey.
If the person stands on the robot's right instead, use `--person-bearing -21`.

**Pass:** F3, the decoy is detected in at least 70% of trials at each light level. F2, the person is
never confirmed as a turkey.

## Test 3: Chase clearance, speed and sound (S1, S2, S4)

**Setup:**
- Open floor about 10 m long. Decoy **6 m** straight out from the bumper.
- A box (at least knee high) about **1 m to the side of the straight line** to the decoy, around **3 m**
  out. The robot weaves on its way in, so it passes close to the box.
- Set the UI's **Speed Limit** slider to **2.0** before AUTO, and write the slider value on the sheet.
- Everyone behind the robot or more than 2 m off to the sides. One person at the master switch.

**Each run:**
1. Write down the start time. Press **AUTO**.
2. It drives in toward the decoy and holds about 1 m from it.
3. If it stops beside the box and won't go on, that's the 1 m stop doing its job. Write it down; that
   still counts as a run.
4. Press **E-STOP**, write down the end time, press **RESET**, and carry it back to the start.

Do **5 runs**. Also write down anything odd (it stopped early, it touched the box, a drive fault).

**Score:** copy the logs off, then for each run:

```bash
python3 bench/vv_summarize.py speed     encoder_log_<file>.csv --start HH:MM:SS --end HH:MM:SS
python3 bench/vv_summarize.py clearance lidar_<file>.csv       --start HH:MM:SS --end HH:MM:SS
```

`speed` gives the top wheel speed. `clearance` gives the closest the robot got to anything **while
driving itself in AUTO**; people standing next to it while it's parked don't count.

**Pass:** S2, top speed ≤ 2.0 m/s. S1, clearance ≥ 1 m while driving and no contact.

## Test 4: 60-minute run (D1)

**Setup:** every battery fully charged (drivetrain about 12.7 V at rest, servo pack, Pi hat). An open
area. Start the robot program and write down the start time.

1. Press **AUTO**. With no turkey in view it waits and barks now and then.
2. Every **10 minutes**, put the decoy about 5 m in front of it. Let it chase and hold, then take the
   decoy away. Write down each time.
3. Don't restart anything. Write down every time someone had to step in (E-STOP, RESET, fixing a cable).
4. Stop at **60 minutes** and write down the end time.

The servo pack is small (1300 mAh) and may run out before 60 minutes. If the head and legs stop
moving, write down when, and keep going.

**Score:**

```bash
python3 bench/vv_summarize.py battery battery_<file>.csv
```

It reports how long the program ran, the drivetrain battery voltage at start and end, and any gaps
(restarts or crashes).

**Pass:** 60 minutes with no crash or restart and no step-ins. Report the servo pack time separately.

---

## Saving the data

After each session, **before** turning the robot off, copy the logs to your laptop. From your laptop,
on the robot's Wi-Fi:

```bash
mkdir -p ~/robot-logs-$(date +%m%d)
scp -r turkeysquad@10.42.0.1:~/ME450/MainDesign/test-logs ~/robot-logs-$(date +%m%d)/
scp turkeysquad@10.42.0.1:"~/ME450/MainDesign/DriveTrain/Encoder/encoder_log_$(date +%Y%m%d)_*.csv" ~/robot-logs-$(date +%m%d)/
scp turkeysquad@10.42.0.1:~/ME450/ui-enable.log ~/robot-logs-$(date +%m%d)/
```

That copies the whole `test-logs` folder, today's wheel-speed logs, and the program's console log.
Then put that folder, plus a photo or copy of your filled-in data sheet, in the team Drive folder
for verification data. **Don't delete anything on the Pi.**

The log files are named by when the program started (`<name>_YYYYMMDD_HHMMSS.csv`). Use the set
whose start time comes just before your test.

You need the robot repo on your laptop to run `vv_summarize.py`. It runs on plain Python 3, no installs:
`cd` into the repo's `MainDesign` folder and run the commands above.

## Known quirks

- "IMU not available" at startup is expected. The IMU is broken; heading comes from the wheels.
- The front-left leg servo is switched off on purpose. The head servo has a loose contact on its
  channel and sometimes doesn't move.
- If the UI shows "servos SIMULATED", the servo board didn't answer at startup. Check its wires, then
  stop and start the program.
- The rear-right wheel sometimes trips the current limit on hard turns. Press RESET DRIVE FAULT.
- The camera's distance to the decoy is good to about ±10% out to 7 m. Fine for these tests.
- The program stops if the UI tab is closed for more than 1 s (that's the E-stop working). Keep the tab open.

---

## Data sheet

Copy this into a doc or notes app, one row per trial or run.

| Test | Trial/run | Start (HH:MM:SS) | End (HH:MM:SS) | Lux | Peak dB | Head stopped | Bark stopped | Slider m/s | Notes |
|---|---|---|---|---|---|---|---|---|---|
| | | | | | | | | | |
