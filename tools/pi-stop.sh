#!/usr/bin/env bash
# pi-stop.sh: stop the robot program ON THE PI (same as ui-disable from a laptop). Sends Ctrl-C so the
# program shuts down cleanly (motors to duty 0, camera and Hailo released), then forces it after 15 s.
PIDS=$(pgrep -f "^[^ ]*python[0-9.]* .*Main\.py")
[ -z "$PIDS" ] && { echo "Not running."; exit 0; }
kill -INT $PIDS
for _ in $(seq 1 15); do sleep 1; pgrep -f "^[^ ]*python[0-9.]* .*Main\.py" >/dev/null || { echo "Stopped cleanly."; exit 0; }; done
kill -TERM $PIDS; echo "Forced stop after 15 s."
