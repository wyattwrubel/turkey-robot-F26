#!/usr/bin/env bash
# lidar-watch: watch why the LiDAR drops out, from your laptop. Read-only: it only reads logs.
#
#   lidar-watch            live: every LiDAR dropout as it happens (Ctrl-C to stop)
#   lidar-watch --summary  dropouts so far, power vs USB, and the last few events
#
# Two sources, side by side:
#   KERNEL  the Pi's USB events (a device unplugging / re-plugging, under-voltage, over-current).
#           Shows ALL USB devices, so if the RoboClaws or the webcam drop at the same moment as
#           the LiDAR, the cause is shared (Pi power, the hub), not the LiDAR's own wiring.
#   LIDAR   Main.py's own lines (~/ME450/lidar-events.log): LOST when a read fails, BACK when it
#           reopens, with a verdict from the sensor's internal clock:
#             [USB]   the clock kept counting: the sensor stayed powered, the USB link dropped
#                     -> the USB cable, its plugs, the extension
#             [POWER] the clock started over: the sensor rebooted, it lost its 12 V
#                     -> the regulator, the XT30, the bus-bar runs, the fuse lead
# LIDAR lines only appear while Main.py runs (ui-enable, which always starts the LiDAR).
# Wiggle test: run this, then wiggle one connection at a time and watch which one makes it drop.
#
# Which robot: $ROBOT_SSH if set, else the first of: turkeybot, turkeybot-ap (the robot's own
# "TurkeySquad" Wi-Fi), turkeybot-wifi, turkeysquad@192.168.10.2, turkeysquad@10.42.0.1,
# turkeysquad@ME450TurkeySquad.local
set -u

SSH_OPTS=(-o ConnectTimeout=4 -o BatchMode=yes)
CANDIDATES=(${ROBOT_SSH:-} turkeybot turkeybot-ap turkeybot-wifi turkeysquad@192.168.10.2 turkeysquad@10.42.0.1 turkeysquad@ME450TurkeySquad.local)

MODE="live"
case "${1:-}" in
  "") ;;
  --summary) MODE="summary" ;;
  -h|--help) sed -n '2,22p' "$0"; exit 0 ;;
  *) echo "lidar-watch: unknown option '$1' (try --help)" >&2; exit 2 ;;
esac

TARGET=""
for c in "${CANDIDATES[@]}"; do
  [ -z "$c" ] && continue
  if ssh "${SSH_OPTS[@]}" "$c" true 2>/dev/null; then TARGET="$c"; break; fi
done
if [ -z "$TARGET" ]; then
  echo "lidar-watch: can't reach the Pi over SSH (tried: ${CANDIDATES[*]})." >&2
  exit 1
fi

USB_RE='usb [0-9]+-[0-9.]+: (USB disconnect|new (full|high|super)-speed)|URG-Series|Roboclaw|Webcam|under-voltage|over-current'

if [ "$MODE" = "summary" ]; then
  ssh "${SSH_OPTS[@]}" "$TARGET" '
    EV=~/ME450/lidar-events.log
    echo "Pi up since: $(uptime -s)    throttled now: $(vcgencmd get_throttled | cut -d= -f2) (0x0 = power fine)"
    N=$(dmesg | grep -c "Product: URG-Series")
    echo "Kernel: the LiDAR plugged in $N time(s) since boot, so $(( N > 0 ? N - 1 : 0 )) drop(s)."
    if [ -f "$EV" ]; then
      echo "Main.py events ($EV): $(grep -c " LOST " "$EV") dropout(s); verdicts: USB $(grep -c "\[USB\]" "$EV"), POWER $(grep -c "\[POWER\]" "$EV"), unknown $(grep -c "\[UNKNOWN\]" "$EV")"
      echo "Last events:"
      tail -n 8 "$EV" | sed "s/^/  /"
    else
      echo "No Main.py events yet (none logged since the dropout code went in, or Main.py never ran with the LiDAR)."
    fi'
  exit $?
fi

echo "Watching the LiDAR on $TARGET. Ctrl-C to stop. Wiggle one connection at a time."
ssh -t "${SSH_OPTS[@]}" "$TARGET" '
  EV=~/ME450/lidar-events.log; touch "$EV"
  tail -n 0 -F "$EV" 2>/dev/null | sed -u "s/^/LIDAR   /" &
  TAILPID=$!
  trap "kill $TAILPID 2>/dev/null" EXIT INT TERM
  if [ -e /dev/ttyLidar ]; then echo "now     /dev/ttyLidar is present"; else echo "now     /dev/ttyLidar is MISSING"; fi
  dmesg -WT 2>/dev/null | grep --line-buffered -E "'"$USB_RE"'" | sed -u "s/^/KERNEL  /"'
