# Bearing DoE, run Wed 11-18 00:17-00:46

- Tool: `bench/bearing_doe.py` (sheet, run, analyze). Robot: `Main.py --profile vision`, v1 model, bearing from a 60 deg pinhole (no calibration file).
- Design: 5 angles (-20, -10, 0, +10, +20; + = left) x 2 distances (4 ft, 9 ft) x 7 reps = 70 runs, randomized (seed 450, `run_sheet.csv`). Team decoy, side-on, beak-to-tail midpoint on the mark.
- `results.csv`: the 70 bearing runs. All confirmed, no warnings kept.
- `summary.txt` and the two PNGs: `analyze` output. Fitted HFOV 66.2 deg, camera aim -0.49 deg. With 60 deg, 73% of runs within F5's 2.5 deg; with 66.2 deg, 100% (worst 1.93 deg). The fit is in-sample.
- Distance effect: 9 ft reads about 0.6 deg further left than 4 ft (p < 0.001), mostly the 9 ft left marks. Tape there checked to about 1/2 in. Cause open.
- `results_f4.csv`: **do not use.** Card-pull timing runs where the clock started at Enter, so the times mostly measure the operator's hand. The camera was also nudged during these runs, so their bearings don't match the 70. The time-to-confirm line in `summary.txt` comes from this file.
