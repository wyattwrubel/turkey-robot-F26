#!/usr/bin/env bash
# pi-shutdown: shut the robot's Pi down properly from your laptop.
#
#   pi-shutdown          stop Main.py cleanly if it's running, then shut the Pi down and wait
#                        until it's off
#
# Why not just pull the power or press the UPS button: the Pi writes to its SD card all the time,
# and cutting power mid-write can corrupt it. Stopping Main.py first also runs its clean shutdown
# (camera and Hailo released; in full mode every RoboClaw gets duty 0) instead of having the OS
# kill it.
#
# After it says the Pi is off: the Pi's red LED stays on (the UPS HAT still feeds it), the green
# one stays dark. Press the UPS HAT's power button to cut power fully. The master switch, servo
# switch and drivetrain battery are separate: the LiDAR keeps drawing from the drivetrain battery
# until the master switch is off.
#
# Which robot: $ROBOT_SSH if set, else the first of: turkeybot, turkeybot-ap (the robot's own
# "TurkeySquad" Wi-Fi), turkeybot-wifi, turkeysquad@192.168.10.2, turkeysquad@10.42.0.1,
# turkeysquad@ME450TurkeySquad.local
set -u

SSH_OPTS=(-o ConnectTimeout=4 -o BatchMode=yes)
CANDIDATES=(${ROBOT_SSH:-} turkeybot turkeybot-ap turkeybot-wifi turkeysquad@192.168.10.2 turkeysquad@10.42.0.1 turkeysquad@ME450TurkeySquad.local)

TARGET=""
for c in "${CANDIDATES[@]}"; do
  [ -z "$c" ] && continue
  if ssh "${SSH_OPTS[@]}" "$c" true 2>/dev/null; then TARGET="$c"; break; fi
done
if [ -z "$TARGET" ]; then
  echo "pi-shutdown: can't reach the Pi over SSH (tried: ${CANDIDATES[*]})." >&2
  echo "  It may already be off. If its green LED is still blinking, check the Ethernet cable." >&2
  exit 1
fi
HOST=$(ssh -G "$TARGET" 2>/dev/null | awk '/^hostname /{print $2; exit}')
[ -z "$HOST" ] && HOST="${TARGET#*@}"
echo "Pi: $TARGET ($HOST)"

# 1. Stop Main.py cleanly (same as ui-disable): SIGINT, wait up to 15 s, then SIGTERM.
ssh "${SSH_OPTS[@]}" "$TARGET" '
MATCH="^[^ ]*python[0-9.]* .*Main\.py"   # python processes only, not this shell
PIDS=$(pgrep -f "$MATCH")
if [ -z "$PIDS" ]; then echo "Main.py is not running."; exit 0; fi
echo "Stopping Main.py (pid $PIDS)..."
kill -INT $PIDS
for i in $(seq 1 15); do
  pgrep -f "$MATCH" >/dev/null || { echo "Main.py stopped cleanly."; rm -f ~/ME450/ui-enable.pid; exit 0; }
  sleep 1
done
echo "Still running after 15 s; sending SIGTERM."
kill -TERM $PIDS
sleep 2
'

# 2. Shut down. The robot user has password-free sudo; if that ever changes, ask for the password.
echo "Shutting the Pi down..."
if ! ssh "${SSH_OPTS[@]}" "$TARGET" 'sudo -n shutdown -h now' 2>/dev/null; then
  # The connection often drops as shutdown starts, which also lands here: only prompt if the Pi
  # is clearly still up and sudo wanted a password.
  if ssh "${SSH_OPTS[@]}" "$TARGET" 'sudo -n true' 2>/dev/null; then
    :   # sudo works: the non-zero exit was just the connection closing
  elif ssh "${SSH_OPTS[@]}" "$TARGET" true 2>/dev/null; then
    echo "sudo needs the Pi's password:"
    ssh -t "$TARGET" 'sudo shutdown -h now'
  fi
fi

# 3. Wait until it's actually off: SSH refused first, then no reply to ping.
# A shutdown takes 1-2 minutes on this Pi (Sat 2026-12-05: still answering ping at 60 s, off soon
# after), most likely one service waiting out systemd's 90 s stop timeout. Wait up to 3 minutes.
WAIT_S=180
START=$(date +%s)
SSH_GONE=0
printf "Waiting for it to power off"
while [ $(( $(date +%s) - START )) -lt "$WAIT_S" ]; do
  if ! ping -c 1 -t 1 "$HOST" >/dev/null 2>&1 && ! ping -c 1 -W 1 "$HOST" >/dev/null 2>&1; then
    echo
    echo "The Pi is off ($(( $(date +%s) - START )) s)."
    echo "  Red LED on, green dark = safe. Press the UPS HAT's power button to cut power fully."
    echo "  Master switch off too if you're done (the LiDAR draws from the drivetrain battery)."
    exit 0
  fi
  if [ "$SSH_GONE" = 0 ] && ! ssh "${SSH_OPTS[@]}" -o ConnectTimeout=2 "$TARGET" true 2>/dev/null; then
    SSH_GONE=1
    printf " (logins closed, finishing up)"
  fi
  printf "."
  sleep 3
done
echo
echo "pi-shutdown: the Pi still answers after $WAIT_S s. Wait for the green LED to stop blinking," >&2
echo "  then check again; don't cut power while it's blinking." >&2
exit 1
