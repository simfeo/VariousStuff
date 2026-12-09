# Asus IoT guest wifi watchdog

Cycles the guest wifi on an Asus router (Asuswrt / Merlin, Broadcom `wl`) when a
client gets stuck in an association loop. Written for a robot vacuum that
re-associates endlessly instead of reconnecting, which spams `wlceventd` in the
syslog and leaves the device unreachable until the network drops.

## How it decides

The counting window is the log itself. Every cycle writes a marker line
(`iotwatch: cycling`) through `logger`, and only `wlceventd` Auth/Assoc/Deauth/
Disassoc events logged after the last marker are counted. The counter is
therefore self-clearing, survives a restart of the script, and needs no state
file that could drift out of sync with the log. With no marker in the log (first
run, or the log rotated and took the marker with it) it falls back to the last
20 lines, so a whole-file count can never fire on the first run.

Over the threshold it takes the interface down, waits, brings it back up. Traps
make sure the radios come back on any exit path, including a stale lock left by
a run that was killed mid-cycle.

## Settings

| Variable | Default | Meaning |
| --- | --- | --- |
| `IFACES` | `wl0.1` | interfaces to cycle, space separated (`wl0.1` is the 2.4 GHz guest network 1) |
| `LOG` | `/tmp/syslog.log` | syslog file to read |
| `PATTERN` | `wlceventd.*wl0\.1.*(Auth\|Assoc\|Deauth\|Disassoc)` | events that count |
| `COLDSTART` | `20` | tail length used when no marker is found |
| `THRESHOLD` | `20` | events since the last cycle that trigger a new one |
| `DOWNTIME` | `300` | seconds the interface stays down |

## Install

Needs a writable `/jffs` with custom scripts enabled
(Administration -> System -> Enable JFFS custom scripts and configs).

```sh
cp iotwatch.sh /jffs/scripts/iotwatch.sh
chmod +x /jffs/scripts/iotwatch.sh
```

Run it every 5 minutes from `/jffs/scripts/services-start`, so it is restored
after a reboot:

```sh
cru a iotwatch "*/5 * * * * /jffs/scripts/iotwatch.sh"
```

Check what it has been doing:

```sh
logread | grep iotwatch
```

Note that `/jffs` is not part of the router's `.CFG` settings backup, so keep
this copy.
