#!/bin/sh
# Cycles the guest wifi when a client gets stuck in an association loop.
#
# The window for counting events is the log itself: every cycle writes a
# tagged marker line, and only events logged after the last marker count.
# That makes the counter self-clearing, survives a reboot of the script,
# and needs no state file that could drift out of sync with the log.

IFACES="wl0.1"
LOG="/tmp/syslog.log"
LOCK="/tmp/iotwatch.lock"
MARKER="iotwatch: cycling"
PATTERN="wlceventd.*wl0\.1.*(Auth|Assoc|Deauth|Disassoc)"
COLDSTART=20
THRESHOLD=20
DOWNTIME=300

if [ -e "$LOCK" ]; then
    oldpid=$(cat "$LOCK" 2>/dev/null)
    # Overlapping with a sleeping run is routine, not worth a log line
    if [ -n "$oldpid" ] && [ -d "/proc/$oldpid" ]; then
        exit 0
    fi
    # A stale lock means the previous run was killed, possibly mid-cycle
    # with the radios still down, so restore them before continuing
    logger -t iotwatch "clearing stale lock from pid ${oldpid:-unknown}"
    for i in $IFACES; do wl -i "$i" bss up; done
    rm -f "$LOCK"
fi

echo $$ > "$LOCK"
trap 'rm -f "$LOCK"' EXIT

[ -r "$LOG" ] || { logger -t iotwatch "cannot read $LOG"; exit 1; }

total=$(wc -l < "$LOG")
start=$(grep -n "$MARKER" "$LOG" 2>/dev/null | tail -1 | cut -d: -f1)

# No marker yet, or the log rotated and took it with it: fall back to a
# short tail. A whole-file count would compare today's traffic against
# zero and fire on the first run.
if [ -z "$start" ] || [ "$start" -gt "$total" ]; then
    start=$((total - COLDSTART))
    [ "$start" -lt 0 ] && start=0
fi

delta=$(tail -n +$((start + 1)) "$LOG" | grep -cE "$PATTERN")

[ "$delta" -lt "$THRESHOLD" ] && exit 0

# From here the interfaces go down, so every exit path must bring them back
trap 'for i in $IFACES; do wl -i "$i" bss up; done; rm -f "$LOCK"' EXIT

# Written before the radios drop, so it lands ahead of any deauth events
# the cycle itself produces and they fall outside the next window
logger -t iotwatch "cycling after $delta events since last cycle"
for i in $IFACES; do wl -i "$i" bss down; done
sleep "$DOWNTIME"
for i in $IFACES; do wl -i "$i" bss up; done
logger -t iotwatch "guest wifi restored after ${DOWNTIME}s"
