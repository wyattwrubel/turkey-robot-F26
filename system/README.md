# Pi system configuration (copied off the robot 2026-11-05, rechecked 2026-12-13)

These files live outside this repo on the robot's Pi. They're copied here so they're versioned
next to the code that depends on them. Changing a copy here changes nothing on the Pi; installing
one is a deliberate step. On 2026-12-13 every file here matched the Pi.

| File here | Lives on the Pi at | Why it matters |
|---|---|---|
| `udev/99-motor-drivers.rules` | `/etc/udev/rules.d/` | Names the RoboClaws (03eb:2404) `ttyMotor0`–`3` by **which port of the USB hub** they're in: hub port 1 = front-left … 4 = rear-right. **The hub can go in any of the Pi's four ports** (since 2026-12-03; before that only Pi port `3-1`). Swapping two RoboClaw cables on the hub swaps which wheel gets which command, so label them. A RoboClaw plugged straight into the Pi gets no name and the drivetrain refuses to start. Hidden from ModemManager. |
| `udev/99-usb-serial.rules` | `/etc/udev/rules.d/` | `/dev/ttyGPS` = the Prolific PL2303 GPS puck (067b:23a3, serial `A;AUb144J08`); `/dev/ttyLidar` = the Hokuyo UTM-30LX (15d1:0000) (installed 2026-12-01); `/dev/ttyRTK` = the u-blox ZED-F9P (1546:01a9), **never installed on the robot**. LiDAR and F9P are hidden from ModemManager. Install: copy the file, then `sudo udevadm control --reload && sudo udevadm trigger` |
| `udev/99-usb-devices.rules` | `/etc/udev/rules.d/` | `/dev/video_camera` = the webcam (0c45:6366), **in any Pi USB port** (since 2026-12-03; before that only port `3-2`) |
| `udev/99-hailo.rules` | `/etc/udev/rules.d/` | Keeps the Hailo AI Hat's PCIe link powered |
| `udev/99-rpi-keyboard.rules` | `/etc/udev/rules.d/` | Stock Raspberry Pi OS file |
| `config.txt` | `/boot/firmware/` | I2C bus 1 on (PCA9685 servo driver, 0x40; UPS HAT MCU, 0x2D) and a second I2C bus on GPIO 14/15 (`i2c3`, BNO055 IMU, 0x28); **PCIe Gen 3** for the AI Hat. Gen 3 was set on the Pi outside git before 2026-12-07 (this copy said Gen 2 until 2026-12-13); the Expo and every December test ran on Gen 3. If the Hailo drops off the PCIe bus, reseat its ribbon first, then try Gen 2. |
| `gpsd` | `/etc/default/` | `USBAUTO="false"` (installed on the Pi 2026-12-03): gpsd must not grab the F9P, which `Main.py --gps rtk` reads directly. Also stop ModemManager before F9P bring-up: `sudo systemctl disable --now ModemManager` |
| `bashrc` | `~/.bashrc` | Starts a virtual display (`Xvfb :99`) on SSH logins (W26's) |
| `pip-freeze-pi.txt` | (from `UserInterface/.venv`) | Exact Python packages on the Pi, Python 3.13.5. Includes ~20 `nvidia-*` CUDA packages that do nothing on a Pi. HailoRT 4.23.0 comes from the system packages (`hailo-all` 5.1.1), not pip |

Pi facts (2026-12-13): Raspberry Pi 5 Model B Rev 1.1 (8 GB), 64 GB microSD, Debian 13.4 (trixie),
kernel 6.12.75, bootloader EEPROM 2025-12-08 with `PSU_MAX_CURRENT=5000`, hostname
`ME450TurkeySquad` (`ME450TurkeySquad.local` over mDNS), user `turkeysquad` (passwordless sudo).
Hailo-8L on PCIe, firmware and HailoRT 4.23.0.

Network as left (NetworkManager): the Pi runs its own Wi-Fi access point `TurkeySquad` (5 GHz,
channel 36, WPA2) at 10.42.0.1/24 and hands out addresses to whoever joins; Ethernet is static
192.168.10.2/24 with the laptop as gateway 192.168.10.1. The Wi-Fi password is in the team's
operating guide, not in this public repo. The robot has no internet in normal use, so there's no
network time: the Pi keeps time with its RTC battery (added 2026-12-12).

I2C as left: bus 1 has the UPS HAT (E) MCU at 0x2D and the PCA9685 at 0x40 (0x70 is its
all-call address). Bus 3 is empty: the BNO055 stopped answering by 2026-12-12, so heading comes from
the wheel encoders.

Nothing starts the robot program at boot. Start it with `tools/pi-start.sh` on the Pi, or
`tools/ui-enable.sh` from a laptop; stop it with `tools/pi-stop.sh` or `tools/ui-disable.sh`.
