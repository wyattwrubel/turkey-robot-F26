# Heading check (W1): on the robot

Laptop checks first: `python tests/check_heading.py` must say ALL PASS.

How heading works now (`config/heading.py`): the BNO055 runs **IMUPLUS** (gyro + accelerometer, no
compass), so the drive motors can't corrupt it. The drivetrain adds the IMU's heading *changes* to
its own θ. If the IMU is missing or quiet for 0.5 s, θ turns from the wheel speeds instead
(`ω = (v_r − v_l) / ENCODER_TRACK_M`). θ starts at `START_HEADING_DEG` (0 = facing the zone map's +x).
`Main.py --profile full` uses the real IMU by default and falls back to the wheels if it doesn't answer.

## 1. Is the IMU there? (Pi only, nothing moves)

```bash
/usr/sbin/i2cdetect -y 3
```
`28` must show up. If the grid is empty (Karthik saw that on 11-17): reseat the BNO055's SDA/SCL
and power leads. Bus 3 is `dtoverlay=i2c3-pi5,pins_14_15` (`system/config.txt`): GPIO 14/15,
**header pins 8 and 10** (the pins the UART normally uses). The UPS HAT's pogo pins press on the
header's underside near pin 1, so check none of them touches pins 8 or 10.

## 2. Sign and drift (Pi only, nothing moves)

```bash
cd ~/ME450/MainDesign && UserInterface/.venv/bin/python bench/imu_heading.py --seconds 400
```
- Hold still 1 s, then turn the robot (or the board) **90° left by hand: about +90**. If −90, set
  `HEADING_IMU_SIGN=1`.
- Back to start: about 0. Then 5 minutes still: drift under ~1°/min passes.

## 3. Wheel heading calibration (wheels down, slow, after the S2 wheels-up test passes)

Someone on the master switch. `Main.py --profile full --imu sim` forces wheel heading. Mark the
floor, spin in place with the joystick exactly 2 full turns (720°), read θ from the UI, then
`ENCODER_TRACK_M = 1.2 × (θ reported / 720°)`. Repeat 3 times and average. Then the same spin with
the IMU on: θ should read ~720° ± 10°.

Log each step in `tests/log.md`.
