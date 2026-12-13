#!/usr/bin/env bash
# pi-start.sh: start the robot program ON THE PI, the same way `ui-enable --decoy` does from a laptop
# (12-13, for teammates without the laptop SSH key). Run it after logging in to the Pi:
#   ssh turkeysquad@10.42.0.1          (robot Wi-Fi "TurkeySquad"; or 192.168.10.2 over the cable)
#   bash ~/ME450/MainDesign/tools/pi-start.sh            decoy distance setting (for decoy tests)
#   bash ~/ME450/MainDesign/tools/pi-start.sh --turkey   real-turkey distance setting
# Then open http://10.42.0.1:8000 (Wi-Fi) or http://192.168.10.2:8000 (cable). Full mode: the wheels
# can move. Stop it with tools/pi-stop.sh. Log: ~/ME450/ui-enable.log
set -u
cd ~/ME450/MainDesign || exit 1
if pgrep -f "^[^ ]*python[0-9.]* .*Main\.py" >/dev/null; then echo "Already running. Stop it first: bash tools/pi-stop.sh"; exit 1; fi
N=0; for i in 0 1 2 3; do [ -e /dev/ttyMotor$i ] && N=$((N+1)); done
[ "$N" = 4 ] || { echo "Only $N of 4 motor controllers on USB: drivetrain battery on? master switch on? Not started."; exit 1; }
[ -e /dev/ttyLidar ] || { echo "No LiDAR on USB (it gets power from the drivetrain battery + master switch). Not started."; exit 1; }
HEF=~/ME450/Sandbox/hef/f26_turkey_v3_3_gated.hef
[ -f "$HEF" ] || { echo "Model file missing: $HEF"; exit 1; }
RANGE="VISION_TURKEY_HEIGHT_M=0.349"; NAME="DECOY"
[ "${1:-}" = "--turkey" ] && { RANGE=""; NAME="real turkey"; }
env VISION_HEF_PATH="$HEF" VISION_MODEL_CLASSES=v32 VISION_REQUIRE_DETECTOR=1 $RANGE \
  nohup setsid UserInterface/.venv/bin/python -u Main.py --profile full --ui present --lidar real \
  > ~/ME450/ui-enable.log 2>&1 < /dev/null &
echo $! > ~/ME450/ui-enable.pid
echo "Started (pid $!), distance setting: $NAME. Give it ~30 s, then open the UI page."
