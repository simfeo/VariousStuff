#!/bin/sh
# Cycles the guest wifi when a client gets stuck in an association loop.
#
# The window for counting events is the log itself: every cycle writes a
# tagged marker line, and only events logged after the last marker count.
# That makes the counter self-clearing, survives a reboot of the script,
# and needs no state file that could drift out of sync with the log.
#
# The marker is the line that closes a cycle, not the one that opens it, so
# that the burst the cycle itself produces - deauths on the way down, then
# every client re-associating on the way back - stays outside the window.
# Counting from the opening line instead left about fifteen of those twenty
# events in the next window, which fired the next cycle nearly on its own.

IFACES="wl0.1"
LOG="/tmp/syslog.log"
LOCK="/tmp/iotwatch.lock"
MARKER="iotwatch: counting from here"
PATTERN="wlceventd.*wl0\.1.*(Auth|Assoc|Deauth|Disassoc)"
COLDSTART=20
THRESHOLD=20
DOWNTIME=300
SETTLE=45
SCHEDULE="*/10 * * * *"

# Cron is rebuilt on every boot, and stock firmware has no hook to repopulate
# it, so one manual run after a reboot is enough to restore the schedule.
# Harmless when cron is the caller: the entry is already there.
self=$0
case $self in /*) ;; *) self="$PWD/$self" ;; esac
cru l | grep -q "#iotwatch#" || cru a iotwatch "$SCHEDULE $self"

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

# Informational only, and deliberately worded so it does not match MARKER
logger -t iotwatch "cycling after $delta events since last cycle"
for i in $IFACES; do wl -i "$i" bss down; done
sleep "$DOWNTIME"
for i in $IFACES; do wl -i "$i" bss up; done

# SETTLE covers the reconnect storm that follows bss up: the marker has to
# land after it, or those Auth/Assoc pairs count as fresh misbehaviour.
# Killed before this line, the run leaves no marker and the next one falls
# back to the COLDSTART tail, which is the safe direction to fail in.
sleep "$SETTLE"
logger -t iotwatch "counting from here, guest wifi restored after ${DOWNTIME}s"
