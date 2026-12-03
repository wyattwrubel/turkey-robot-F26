"""
servo_channel_id.py: find which servo-board column is which PCA9685 channel with a multimeter.
Nothing moves, because no servo is plugged in. Runs on the Pi.

The robot's servo board is an unnumbered clone, so the code's channel map (Canine/PoseDriver.py:
0 front-left, 1 front-right, 2 rear-left, 3 rear-right, 4 head) can't be read off the board.
This puts a different steady voltage on each of channels 0-4 so a meter tells them apart.

BEFORE RUNNING (both, every time):
  1. Servo battery switch OFF (red cover down).
  2. All five servo signal wires pulled off the board (photo their spots first).
     A servo left plugged in would see a 1 kHz signal it can't read and could slam to an end stop.

    python bench/servo_channel_id.py --servos-unplugged            # holds 180 s
    python bench/servo_channel_id.py --servos-unplugged --seconds 300

Meter on DC volts, black probe on any black (GND) servo pin, red probe on each yellow (PWM) pin.
With the board's VCC on the Pi's 3.3 V:
    channel 0 ~0.66 V, 1 ~1.3 V, 2 ~2.0 V, 3 ~2.6 V, 4 ~3.3 V, every other yellow pin 0 V.
Ctrl-C ends early. Every channel is switched off on the way out.
"""

import argparse
import sys
import time

CHANNELS = 5          # 0-4: FL, FR, RL, RR, head
VCC = 3.3             # board VCC on Pi header pin 1
FREQ_HZ = 1000        # no servo attached, so a fast PWM that a meter averages cleanly
ADDRESS = 0x40


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--servos-unplugged", action="store_true",
                    help="required: confirms the servo battery is off and no servo is on the board")
    ap.add_argument("--seconds", type=float, default=180, help="how long to hold the voltages")
    args = ap.parse_args()
    if not args.servos_unplugged:
        sys.exit("Refusing to run: switch the servo battery off, pull all servo wires off the board, "
                 "then pass --servos-unplugged.")

    import board
    import busio
    from adafruit_pca9685 import PCA9685

    pca = PCA9685(busio.I2C(board.SCL, board.SDA), address=ADDRESS)
    try:
        for ch in range(16):
            pca.channels[ch].duty_cycle = 0
        pca.frequency = FREQ_HZ
        for ch in range(CHANNELS):
            frac = (ch + 1) / CHANNELS
            pca.channels[ch].duty_cycle = 0xFFFF if frac >= 1 else int(frac * 0xFFFF)
            print(f"channel {ch}: {frac * 100:3.0f} % duty -> expect ~{frac * VCC:.2f} V")
        print(f"Holding {args.seconds:.0f} s. Every other yellow pin should read 0 V. Ctrl-C to stop.")
        time.sleep(args.seconds)
    except KeyboardInterrupt:
        pass
    finally:
        for ch in range(16):
            pca.channels[ch].duty_cycle = 0
        print("All channels off.")


if __name__ == "__main__":
    main()
