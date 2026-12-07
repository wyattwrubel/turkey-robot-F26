#!/usr/bin/env bash
# pi-battery: the Pi's battery (Waveshare UPS HAT (E), 4 x 21700) from your laptop. Read-only.
#
#   pi-battery           percent, pack voltage, current, time left / to full, charger, cells
#
# Reads the UPS HAT's chip (I2C bus 1, address 0x2D) over SSH with i2cget. It only ever READS
# registers; never write register 0x01 on this chip (0x55 there powers the board off).
# Registers (little-endian 16-bit words): 0x24 percent, 0x20 pack mV, 0x22 current mA (signed,
# negative = discharging), 0x28 minutes to empty, 0x2A minutes to full, 0x10 charger (VBUS) mV,
# 0x30-0x36 cell 1-4 mV.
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
  echo "pi-battery: can't reach the Pi over SSH (tried: ${CANDIDATES[*]})." >&2
  exit 1
fi

# Up to 3 tries per register: on this robot the first transfer on I2C bus 1 after a few seconds
# of quiet sometimes fails ("lost arbitration" in the kernel log, 2026-12-03); the retry is a read.
RAW=$(ssh "${SSH_OPTS[@]}" "$TARGET" \
  'for r in 0x24 0x20 0x22 0x28 0x2a 0x10 0x30 0x32 0x34 0x36; do
     v=ERR; for t in 1 2 3; do v=$(/usr/sbin/i2cget -y 1 0x2d $r w 2>/dev/null) && break; v=ERR; done
     echo $v
   done')
read -r -a V <<< "$(echo $RAW)"
if [ "${#V[@]}" -ne 10 ] || [[ " ${V[*]} " == *" ERR "* ]]; then
  echo "pi-battery: the UPS HAT didn't answer on I2C (got: ${V[*]:-nothing})." >&2
  exit 1
fi

u16() { echo $(( $1 )); }
s16() { local v=$(( $1 )); [ "$v" -ge 32768 ] && v=$(( v - 65536 )); echo "$v"; }
volts() { printf "%d.%02d" $(( $1 / 1000 )) $(( ($1 % 1000) / 10 )); }
hm() { printf "%dh %02dm" $(( $1 / 60 )) $(( $1 % 60 )); }

PCT=$(u16 "${V[0]}"); PACK=$(u16 "${V[1]}"); CUR=$(s16 "${V[2]}")
TO_EMPTY=$(u16 "${V[3]}"); TO_FULL=$(u16 "${V[4]}"); VBUS=$(u16 "${V[5]}")
C1=$(u16 "${V[6]}"); C2=$(u16 "${V[7]}"); C3=$(u16 "${V[8]}"); C4=$(u16 "${V[9]}")

LOW=$C1; HIGH=$C1
for c in $C2 $C3 $C4; do [ "$c" -lt "$LOW" ] && LOW=$c; [ "$c" -gt "$HIGH" ] && HIGH=$c; done

echo "Pi battery: ${PCT}%   ($(volts "$PACK") V pack, $TARGET)"
if [ "$VBUS" -gt 1000 ]; then
  if [ "$CUR" -gt 0 ]; then
    if [ "$TO_FULL" -lt 65535 ]; then FULL=", full in about $(hm "$TO_FULL")"; else FULL=""; fi
    echo "  Charging at ${CUR} mA (charger $(volts "$VBUS") V)${FULL}"
  else
    echo "  Charger plugged in ($(volts "$VBUS") V), not charging (full, or input too weak)"
  fi
else
  if [ "$TO_EMPTY" -lt 65535 ]; then LEFT=", about $(hm "$TO_EMPTY") left at this draw"; else LEFT=""; fi
  echo "  On battery, drawing $(( -CUR )) mA${LEFT}"
fi
echo "  Cells: $(volts "$C1") / $(volts "$C2") / $(volts "$C3") / $(volts "$C4") V (spread $(( HIGH - LOW )) mV)"
[ "$PCT" -le 20 ] && echo "  LOW: plug in the charger soon."
exit 0
