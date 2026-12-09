# Drive safety gate: wheels-up test (S2)

The gate has to pass this before any wheels-down driving or `--profile full` outside the lab.
Laptop checks first: `python tests/check_drive_safety.py` must say ALL PASS.

**Pass criterion (plan task S2):** the wheels stop within 1 s every time, by every method below.

## What the gate does

| Layer | Where | Covers |
|---|---|---|
| RoboClaw serial timeout, 0.5 s, set and read back at startup | each RoboClaw's firmware | Main.py killed or hung, Pi crash or power loss, a USB cable pulled |
| Startup refuses to run unless all four confirm a timeout in (0, 1] s | `MotorDriver._require_serial_timeout` | a unit that ignores the timeout |
| Speed clamp 2.5 m/s, at the ramp and at every RoboClaw packet | `DriveTrainDriver`, `DC_Driver` | a bad command from any module |
| Over-current watch, 10 Hz: > 40 A on any wheel (30 A until 2026-12-12) for 3 reads, or 5 failed reads, latches a fault | `MotorDriver.CurrentMonitor` | stall, wheel jammed, a controller dropping off |
| Duty 0 to every unit on exit | `Main.py` `finally` → `MotorDriver.close()` | Ctrl-C, a crash inside Main.py |
| UI E-STOP and the 1 s heartbeat watchdog | `UserInterface/` (unchanged) | operator stop, laptop or Wi-Fi loss |

A latched drive fault stays until Main.py restarts. The 30 A limit is a first guess: set it from
`DriveTrain/Encoder/current_log_*.csv` (written every `full` run, next to the encoder log) after the first wheels-down drive.

## Physical setup (all of it, every time)

- Robot on blocks, **all four wheels clear of the ground and of anything they can grab.**
- Someone's hand on the master switch for the whole test. Servo switch off (the dog isn't needed).
- Battery charged, drivetrain fuse in (it has to be, for the wheels to spin).
- Nobody's hands, cables or clothing near the wheels or the chain/gears.
- A phone filming the wheels at 240 fps (slow-mo) with the laptop screen in frame, for the stop times.

## Start

```bash
cd ~/ME450/MainDesign && UserInterface/.venv/bin/python Main.py --profile full
```

Startup must print `[SAFETY] RoboClaw serial timeouts confirmed: {'fl': 0.5, ...}`.
If it prints `Drivetrain refused to start` instead: a unit didn't take cmd 14 over packet serial.
Set **Serial Timeout = 0.5 s** on that unit in BasicMicro Motion Studio, then start again (the
startup readback will see it).

Drive with the UI joystick in MANUAL at **1.0 m/s** (above the 0.5 m/s line where the driver
switches to duty 0, so the wheels are really under closed-loop speed control).

## Tests (7 repeats each, randomized order; log every run)

| Test | How | Expect |
|---|---|---|
| A. Process killed | `pkill -9 -f Main.py` from a second SSH session (skips Python's `finally`) | all four stop within 1 s (RoboClaw timeout, ~0.5 s) |
| B. Ctrl-C | Ctrl-C in the Main.py terminal | stop at once (`[SAFETY] Drivetrain stopped on exit`) |
| C. USB pulled | pull one RoboClaw's USB cable at the hub | that wheel stops within 1 s; Main.py exits and stops the other three |
| D. Over-current | start with `DRIVE_OVERCURRENT_A=2`, spin up (if a free-spinning wheel stays under 2 A, check the current log and use a value just under it) | `[SAFETY] DRIVE FAULT ... over-current`, all four stop, joystick does nothing after |
| E. UI E-STOP | press E-STOP in the UI | stop within 1 s |
| F. Heartbeat loss | close the UI tab (or turn the laptop's Wi-Fi off) | watchdog E-stop within ~1 s |
| G. Clamp | joystick full forward | `v_l_ms` / `v_r_ms` in `DriveTrain/Encoder/encoder_log_*.csv` never above 2.5 m/s |

Stop time = frames from the trigger to the last wheel stopped, / 240. Report mean ± SD per test.

## Log it

One row per test in `tests/log.md`: date, who, battery voltage, results (mean ± SD, max), video
location, pass/fail against 1 s. Copy the `current_log_*.csv` files somewhere persistent
(`~/ME450/test-data/`), not `/tmp`.
