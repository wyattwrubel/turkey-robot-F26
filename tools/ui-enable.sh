#!/usr/bin/env bash
# ui-enable: start the robot UI in deter mode and open it in your browser. Run on your laptop.
#
#   ui-enable              deter mode (camera + detector + dog head/bark, no wheels), serving the
#                          presentation page (UserInterface/WebsitePresent: no zone map, no
#                          candidate boxes, fps and turkey status over the camera)
#   ui-enable --ops        same, serving the full operator page instead
#   ui-enable --link       print the link only, don't open a browser
#   ui-enable --model v1   detection model: v1 = f26_turkey_v1 (best on the decoy, DR2's model),
#                          v2 = f26_turkey_v2 (adds people + other birds). No --model = Vision's own
#                          default (v2 if it's on the Pi). Combine freely: ui-enable --ops --model v1
#   ui-disable             stop it
#
# What it does: finds the robot over the Ethernet cable or the hotspot, starts
# `Main.py --profile deter` on the Pi in the background (it keeps running after this exits),
# waits for port 8000, then opens http://<robot>:8000. If Main.py is already running, it just
# opens the page and says which mode is running.
#
# Deter mode never commands the wheels. It does move the dog's head servo and plays the bark
# when it confirms a turkey, so flip the servo switch off if nobody should be near the head.
# Log on the Pi: ~/ME450/ui-enable.log (overwritten each start).
#
# Which robot: $ROBOT_SSH if set, else the first of these that answers:
#   turkeybot, turkeybot-wifi (SSH aliases), turkeysquad@192.168.10.2, turkeysquad@ME450TurkeySquad.local
set -u

UI_PAGE="present"
OPEN_BROWSER=1
MODEL=""
EXPECT_MODEL=0
for arg in "$@"; do
  if [ "$EXPECT_MODEL" = 1 ]; then MODEL="$arg"; EXPECT_MODEL=0; continue; fi
  case "$arg" in
    --ops) UI_PAGE="ops" ;;
    --present) UI_PAGE="present" ;;
    --link) OPEN_BROWSER=0 ;;
    --model) EXPECT_MODEL=1; continue ;;
    --model=*) MODEL="${arg#--model=}" ;;
    -h|--help) sed -n '2,25p' "$0"; exit 0 ;;
    *) echo "ui-enable: unknown option '$arg' (try --help)" >&2; exit 2 ;;
  esac
done
[ "$EXPECT_MODEL" = 1 ] && { echo "ui-enable: --model needs v1 or v2" >&2; exit 2; }
case "$MODEL" in
  "") MODEL_ENV="" ;;
  v1|v2) MODEL_ENV="VISION_HEF_PATH=\$HOME/ME450/Sandbox/hef/f26_turkey_$MODEL.hef" ;;
  *) echo "ui-enable: unknown model '$MODEL' (use v1 or v2)" >&2; exit 2 ;;
esac

SSH_OPTS=(-o ConnectTimeout=4 -o BatchMode=yes)
CANDIDATES=(${ROBOT_SSH:-} turkeybot turkeybot-wifi turkeysquad@192.168.10.2 turkeysquad@ME450TurkeySquad.local)

TARGET=""
for c in "${CANDIDATES[@]}"; do
  [ -z "$c" ] && continue
  if ssh "${SSH_OPTS[@]}" "$c" true 2>/dev/null; then TARGET="$c"; break; fi
done
if [ -z "$TARGET" ]; then
  echo "ui-enable: can't reach the robot over SSH (tried: ${CANDIDATES[*]})." >&2
  echo "  Is the Pi on, and is the Ethernet cable in (or your laptop on the robot's hotspot)?" >&2
  exit 1
fi

# The address the browser uses: the host part of the SSH target, resolved through ~/.ssh/config.
HOST=$(ssh -G "$TARGET" 2>/dev/null | awk '/^hostname /{print $2; exit}')
[ -z "$HOST" ] && HOST="${TARGET#*@}"
URL="http://$HOST:8000"
echo "Robot: $TARGET ($HOST)"

up() { [ "$(curl -s -o /dev/null -w '%{http_code}' --max-time 2 "$URL/")" = "200" ]; }

# Start Main.py unless it's already running. Everything below runs on the Pi.
REMOTE='
cd ~/ME450/MainDesign || exit 3
RUNNING=$(pgrep -af "^[^ ]*python[0-9.]* .*Main\.py" | head -1)   # python processes only, not this shell
if [ -n "$RUNNING" ]; then
  echo "ALREADY $RUNNING"
  exit 0
fi
if [ -n "'"$MODEL"'" ] && [ ! -f ~/ME450/Sandbox/hef/f26_turkey_'"$MODEL"'.hef ]; then
  echo "NOMODEL ~/ME450/Sandbox/hef/f26_turkey_'"$MODEL"'.hef"
  exit 0
fi
'"$MODEL_ENV"' nohup setsid UserInterface/.venv/bin/python -u Main.py --profile deter --ui '"$UI_PAGE"' \
  > ~/ME450/ui-enable.log 2>&1 < /dev/null &
echo $! > ~/ME450/ui-enable.pid
echo "STARTED pid $!"
'
OUT=$(ssh "${SSH_OPTS[@]}" "$TARGET" "$REMOTE") || { echo "ui-enable: starting Main.py failed: $OUT" >&2; exit 1; }

case "$OUT" in
  NOMODEL*)
    echo "ui-enable: model file not on the Pi: ${OUT#NOMODEL }" >&2
    exit 1 ;;
  ALREADY*)
    echo "Main.py is already running on the robot:"
    echo "  ${OUT#ALREADY }"
    echo "  (not restarted; run ui-disable first to change mode or model)" ;;
  STARTED*)
    echo "Started deter mode (${OUT#STARTED }), page: $UI_PAGE, model: ${MODEL:-default}. Waiting for the UI..." ;;
esac

for _ in $(seq 1 45); do
  up && break
  if [ "${OUT%% *}" = "STARTED" ] && ! ssh "${SSH_OPTS[@]}" "$TARGET" 'kill -0 "$(cat ~/ME450/ui-enable.pid)" 2>/dev/null'; then
    echo "ui-enable: Main.py exited during startup. Last lines of ~/ME450/ui-enable.log:" >&2
    ssh "${SSH_OPTS[@]}" "$TARGET" 'tail -n 20 ~/ME450/ui-enable.log' >&2
    exit 1
  fi
  sleep 2
done

if ! up; then
  echo "ui-enable: the UI didn't answer on $URL after 90 s. Check ~/ME450/ui-enable.log on the Pi." >&2
  exit 1
fi

echo "UI is up: $URL"
# Which model Vision actually loaded (from its startup line in the log)
LOADED=$(ssh "${SSH_OPTS[@]}" "$TARGET" 'grep -o "model=[^,]*" ~/ME450/ui-enable.log | head -1' 2>/dev/null)
[ -n "$LOADED" ] && echo "Detection ${LOADED/=/: }"
# The UI sliders echo commanded angles even when the servos are simulated, so say it here.
if ssh "${SSH_OPTS[@]}" "$TARGET" 'grep -q "Servo board not answering" ~/ME450/ui-enable.log' 2>/dev/null; then
  echo "WARNING: the servo board didn't answer at startup, so the servos are SIMULATED (sliders move nothing)."
  echo "  Check the servo board's 4 wires, then ui-disable and ui-enable again."
fi
echo "Keep this tab in the foreground: a hidden or closed tab trips the 1 s heartbeat E-stop."
if [ "$OPEN_BROWSER" = 1 ]; then
  if command -v open >/dev/null; then open "$URL"
  elif command -v xdg-open >/dev/null; then xdg-open "$URL" >/dev/null 2>&1
  fi
fi
