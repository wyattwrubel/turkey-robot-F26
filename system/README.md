# Pi system configuration (copied off the robot 2026-11-05)

These files live outside this repo on the robot's Pi. They're copied here so they're versioned
next to the code that depends on them. Changing a copy here changes nothing on the Pi; installing
one is a deliberate step.

| File here | Lives on the Pi at | Why it matters |
|---|---|---|
| `udev/99-motor-drivers.rules` | `/etc/udev/rules.d/` | Names the RoboClaws (03eb:2404) `ttyMotor0`–`3` by **which port of the USB hub** they're in: hub port 1 = front-left … 4 = rear-right. **The hub can go in any of the Pi's four ports** (since 2026-12-03; before that only Pi port `3-1`). Swapping two RoboClaw cables on the hub swaps which wheel gets which command, so label them. A RoboClaw plugged straight into the Pi gets no name and the drivetrain refuses to start. Hidden from ModemManager. |
| `udev/99-usb-serial.rules` | `/etc/udev/rules.d/` | `/dev/ttyGPS` = the Prolific PL2303 GPS puck (067b:23a3, serial `A;AUb144J08`); `/dev/ttyLidar` = the Hokuyo UTM-30LX (15d1:0000) (installed 2026-12-01); `/dev/ttyRTK` = the u-blox ZED-F9P (1546:01a9), **not yet installed**. LiDAR and F9P are hidden from ModemManager. Install: copy the file, then `sudo udevadm control --reload && sudo udevadm trigger` |
| `udev/99-usb-devices.rules` | `/etc/udev/rules.d/` | `/dev/video_camera` = the webcam (0c45:6366), **in any Pi USB port** (since 2026-12-03; before that only port `3-2`) |
| `udev/99-hailo.rules` | `/etc/udev/rules.d/` | Keeps the Hailo AI Hat's PCIe link powered |
| `udev/99-rpi-keyboard.rules` | `/etc/udev/rules.d/` | Stock Raspberry Pi OS file |
| `config.txt` | `/boot/firmware/` | I2C bus 1 on (PCA9685 servo driver, 0x40) and a second I2C bus on GPIO 14/15 (`i2c3`, BNO055 IMU, 0x28); PCIe Gen 2 for the AI Hat |
| `gpsd` | `/etc/default/` | `USBAUTO="false"` in the repo (the Pi still has `true` until it's copied): gpsd must not grab the F9P, which `Main.py --gps rtk` reads directly. Also stop ModemManager before F9P bring-up: `sudo systemctl disable --now ModemManager` |
| `bashrc` | `~/.bashrc` | Starts a virtual display (`Xvfb :99`) on SSH logins |
| `pip-freeze-pi.txt` | (from `UserInterface/.venv`) | Exact Python packages on the Pi, Python 3.13.5. Includes ~20 `nvidia-*` CUDA packages that do nothing on a Pi |

Pi facts: Raspberry Pi 5 Model B Rev 1.1, Debian 13 (trixie), kernel 6.12.75, hostname
`ME450TurkeySquad`, user `turkeysquad`, Ethernet 192.168.10.2.
