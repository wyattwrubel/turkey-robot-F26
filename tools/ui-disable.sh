#!/usr/bin/env bash
# ui-disable: stop the Main.py that ui-enable started (or any Main.py running on the Pi).
# Sends Ctrl-C's signal (SIGINT) first so Main.py's shutdown runs: the camera and the Hailo are
# released and, in full mode, every RoboClaw gets duty 0. Falls back to SIGTERM after 15 s.
# Run on your laptop. Same robot lookup as ui-enable ($ROBOT_SSH, then the usual names).
set -u

SSH_OPTS=(-o ConnectTimeout=4 -o BatchMode=yes)
CANDIDATES=(${ROBOT_SSH:-} turkeybot turkeybot-ap turkeybot-wifi turkeysquad@192.168.10.2 turkeysquad@10.42.0.1 turkeysquad@ME450TurkeySquad.local)

TARGET=""
for c in "${CANDIDATES[@]}"; do
  [ -z "$c" ] && continue
  if ssh "${SSH_OPTS[@]}" "$c" true 2>/dev/null; then TARGET="$c"; break; fi
done
if [ -z "$TARGET" ]; then
  echo "ui-disable: can't reach the robot over SSH (tried: ${CANDIDATES[*]})." >&2
  exit 1
fi

ssh "${SSH_OPTS[@]}" "$TARGET" '
MATCH="^[^ ]*python[0-9.]* .*Main\.py"   # python processes only, not this shell
PIDS=$(pgrep -f "$MATCH")
if [ -z "$PIDS" ]; then echo "Main.py is not running."; rm -f ~/ME450/ui-enable.pid; exit 0; fi
echo "Stopping Main.py (pid $PIDS)..."
kill -INT $PIDS
for i in $(seq 1 15); do
  pgrep -f "$MATCH" >/dev/null || { echo "Stopped cleanly."; rm -f ~/ME450/ui-enable.pid; exit 0; }
  sleep 1
done
echo "Still running after 15 s; sending SIGTERM."
kill -TERM $PIDS
sleep 2
pgrep -f "$MATCH" >/dev/null && echo "Still running: check it by hand." || { echo "Stopped."; rm -f ~/ME450/ui-enable.pid; }
'
