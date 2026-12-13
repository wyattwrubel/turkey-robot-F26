#!/usr/bin/env bash
# ui-enable: start the robot in FULL mode and open its UI in your browser. Run on your laptop.
# (Full is the only mode in use since 2026-12-07, his call; deter/--full/--link/--lidar flags gone.)
#
#   ui-enable              FULL mode: camera + v3 detector, dog head/bark, LiDAR (obstacle guard
#                          armed: 1 m all-around stop in AUTO), and the DRIVETRAIN (the wheels
#                          can move: speed limit + wheel sliders, AUTO chase). Serves the
#                          presentation page (UserInterface/WebsitePresent). Refuses unless all
#                          four RoboClaws and the LiDAR are on USB. Starts right away: the typed
#                          "drive" confirmation was removed 12-12 (his call), so have someone at
#                          the robot and the E-STOP ready before you run it.
#   ui-enable --decoy      testing on the team's 1 ft turkey decoy: range math assumes the decoy's
#                          height (VISION_TURKEY_HEIGHT_M=0.349, fitted 12-13; Vision/config.py) instead
#                          of a real turkey's 0.75 m (the default since 12-12). Combines with --model.
#   ui-enable --model v2   detection model: v1 = f26_turkey_v1 (best on the decoy, DR2's model),
#                          v2 = f26_turkey_v2 (adds people + other birds), v3 = f26_turkey_v3
#                          (YOLOv8s, 4 classes with bird), v31 = f26_turkey_v3_1 (v3
#                          fine-tuned on indoor decoy photos 12-07; same classes and decoder), v32 =
#                          f26_turkey_v3_2 (v3 + a decoy class trained on robot-camera photos; decoy
#                          counts as turkey; default 12-07 to 12-08), v33 = f26_turkey_v3_3
#                          (Karthik's v3.2 follow-up, same 5 classes), v33g = f26_turkey_v3_3_gated
#                          (Karthik's 12-08 19:54 model, same 5 classes; THE DEFAULT since 12-08).
#   ui-disable             stop it
#
# What it does: finds the robot over the Ethernet cable or the hotspot, starts
# `Main.py --profile full` on the Pi in the background (it keeps running after this exits),
# waits for port 8000, then opens http://<robot>:8000. If Main.py is already running, it just
# opens the page and says which mode is running.
# Log on the Pi: ~/ME450/ui-enable.log (overwritten each start).
#
# Which robot: $ROBOT_SSH if set, else the first of these that answers:
#   turkeybot, turkeybot-ap, turkeybot-wifi (SSH aliases), turkeysquad@192.168.10.2,
#   turkeysquad@10.42.0.1, turkeysquad@ME450TurkeySquad.local
# Wireless (the Expo): join the robot's own Wi-Fi "TurkeySquad" (password in the team operating guide);
#   the Pi is 10.42.0.1 there, and the UI is http://10.42.0.1:8000.
set -u

UI_PAGE="present"
OPEN_BROWSER=1
MODEL=""
EXPECT_MODEL=0
PROFILE="full"                       # the only mode (2026-12-07)
DECOY=0
WANT_LIDAR=1
for arg in "$@"; do
  if [ "$EXPECT_MODEL" = 1 ]; then MODEL="$arg"; EXPECT_MODEL=0; continue; fi
  case "$arg" in
    --model) EXPECT_MODEL=1; continue ;;
    --model=*) MODEL="${arg#--model=}" ;;
    --decoy) DECOY=1 ;;
    -h|--help) sed -n '2,34p' "$0"; exit 0 ;;
    *) echo "ui-enable: unknown option '$arg' (options: --model v1|v2|v3|v31|v32|v33|v33g, --decoy)" >&2; exit 2 ;;
  esac
done
[ "$EXPECT_MODEL" = 1 ] && { echo "ui-enable: --model needs v1, v2, v3, v31, v32, v33 or v33g" >&2; exit 2; }
[ -z "$MODEL" ] && MODEL="v33g"     # v3.3 gated for the Expo, 12-08 (his call; v3.3 19:45-21:34, v3.2 from 12-07)
HEF_NAME=""
case "$MODEL" in
  "") MODEL_ENV="" ;;
  v1|v2) HEF_NAME="f26_turkey_$MODEL.hef"; MODEL_ENV="VISION_HEF_PATH=\$HOME/ME450/Sandbox/hef/f26_turkey_$MODEL.hef" ;;
  v3) HEF_NAME="f26_turkey_v3.hef"; MODEL_ENV="VISION_HEF_PATH=\$HOME/ME450/Sandbox/hef/f26_turkey_v3.hef VISION_MODEL_CLASSES=v3 VISION_REQUIRE_DETECTOR=1" ;;
  v31) HEF_NAME="f26_turkey_v3_1.hef"; MODEL_ENV="VISION_HEF_PATH=\$HOME/ME450/Sandbox/hef/f26_turkey_v3_1.hef VISION_MODEL_CLASSES=v3 VISION_REQUIRE_DETECTOR=1" ;;
  v32) HEF_NAME="f26_turkey_v3_2.hef"; MODEL_ENV="VISION_HEF_PATH=\$HOME/ME450/Sandbox/hef/f26_turkey_v3_2.hef VISION_MODEL_CLASSES=v32 VISION_REQUIRE_DETECTOR=1" ;;
  v33) HEF_NAME="f26_turkey_v3_3.hef"; MODEL_ENV="VISION_HEF_PATH=\$HOME/ME450/Sandbox/hef/f26_turkey_v3_3.hef VISION_MODEL_CLASSES=v32 VISION_REQUIRE_DETECTOR=1" ;;
  v33g) HEF_NAME="f26_turkey_v3_3_gated.hef"; MODEL_ENV="VISION_HEF_PATH=\$HOME/ME450/Sandbox/hef/f26_turkey_v3_3_gated.hef VISION_MODEL_CLASSES=v32 VISION_REQUIRE_DETECTOR=1" ;;
  *) echo "ui-enable: unknown model '$MODEL' (use v1, v2, v3, v31, v32, v33 or v33g)" >&2; exit 2 ;;
esac

# Decoy tests (12-12, his ask): the camera's distance math uses the decoy's height, not a turkey's.
RANGE_NAME="real turkey (0.75 m)"
if [ "$DECOY" = 1 ]; then
  MODEL_ENV="$MODEL_ENV VISION_TURKEY_HEIGHT_M=0.349"
  RANGE_NAME="DECOY (0.349 m, box pad 4.5 px)"
fi

# No typed confirmation since 12-12 (his call); just the reminder.
[ "$PROFILE" = "full" ] && echo "FULL MODE: the wheels can move. Someone at the robot, E-STOP ready."

SSH_OPTS=(-o ConnectTimeout=4 -o BatchMode=yes)
CANDIDATES=(${ROBOT_SSH:-} turkeybot turkeybot-ap turkeybot-wifi turkeysquad@192.168.10.2 turkeysquad@10.42.0.1 turkeysquad@ME450TurkeySquad.local)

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
if [ -n "'"$HEF_NAME"'" ] && [ ! -f ~/ME450/Sandbox/hef/'"$HEF_NAME"' ]; then
  echo "NOMODEL ~/ME450/Sandbox/hef/'"$HEF_NAME"'"
  exit 0
fi
if [ "'"$PROFILE"'" = "full" ]; then
  N=0; for i in 0 1 2 3; do [ -e /dev/ttyMotor$i ] && N=$((N+1)); done
  [ "$N" = 4 ] || { echo "NOMOTORS $N"; exit 0; }
fi
LIDAR_ARG=""
if [ "'"$WANT_LIDAR"'" = 1 ] || [ "'"$PROFILE"'" = "deter" ]; then
  if [ -e /dev/ttyLidar ]; then LIDAR_ARG="--lidar real"
  elif [ "'"$WANT_LIDAR"'" = 1 ]; then echo "NOLIDAR"; exit 0
  fi
fi
'"$MODEL_ENV"' nohup setsid UserInterface/.venv/bin/python -u Main.py --profile '"$PROFILE"' --ui '"$UI_PAGE"' $LIDAR_ARG \
  > ~/ME450/ui-enable.log 2>&1 < /dev/null &
echo $! > ~/ME450/ui-enable.pid
echo "STARTED pid $!"
'
OUT=$(ssh "${SSH_OPTS[@]}" "$TARGET" "$REMOTE") || { echo "ui-enable: starting Main.py failed: $OUT" >&2; exit 1; }

case "$OUT" in
  NOMODEL*)
    echo "ui-enable: model file not on the Pi: ${OUT#NOMODEL }" >&2
    exit 1 ;;
  NOLIDAR*)
    echo "ui-enable: /dev/ttyLidar isn't on the Pi" >&2
    echo "  (LiDAR USB unplugged, or no 12 V: master switch / fuse / regulator). Not started." >&2
    echo "  Full mode arms the obstacle guard on the LiDAR, so it won't start without it." >&2
    exit 1 ;;
  NOMOTORS*)
    echo "ui-enable: full mode needs all four RoboClaws on USB; found ${OUT#NOMOTORS } of 4." >&2
    echo "  Is the drivetrain battery on and the USB hub plugged into the Pi? Not started." >&2
    exit 1 ;;
  ALREADY*)
    echo "Main.py is already running on the robot:"
    echo "  ${OUT#ALREADY }"
    echo "  (not restarted; run ui-disable first to change mode, model or --decoy)" ;;
  STARTED*)
    echo "Started $PROFILE mode (${OUT#STARTED }), page: $UI_PAGE, model: ${MODEL:-default}, range math: $RANGE_NAME. Waiting for the UI..." ;;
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
if [ "$PROFILE" = "full" ]; then
  # The drive safety gate's startup lines (S2) and which heading source came up.
  ssh "${SSH_OPTS[@]}" "$TARGET" 'grep -iE "^\[(SAFETY|HEADING|LIDAR)\]|IMU" ~/ME450/ui-enable.log | head -6' 2>/dev/null \
    | sed 's/^/  /'
  echo "FULL MODE: the wheels can move. Speed limit + wheel sliders are under Manual Controls; E-STOP is bottom left."
fi
echo "Keep this tab in the foreground: a hidden or closed tab trips the 1 s heartbeat E-stop."
if [ "$OPEN_BROWSER" = 1 ]; then
  if command -v open >/dev/null; then open "$URL"
  elif command -v xdg-open >/dev/null; then xdg-open "$URL" >/dev/null 2>&1
  fi
fi
