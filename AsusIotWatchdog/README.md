# Asus IoT guest wifi watchdog

Cycles the guest wifi on an Asus router (Asuswrt / Merlin, Broadcom `wl`) when a
client gets stuck in an association loop. Written for a robot vacuum that
re-associates endlessly instead of reconnecting, which spams `wlceventd` in the
syslog and leaves the device unreachable until the network drops.

## How it decides

The counting window is the log itself. Every cycle writes a marker line
(`iotwatch: counting from here`) through `logger`, and only `wlceventd`
Auth/Assoc/Deauth/Disassoc events logged after the last marker are counted. The
counter is therefore self-clearing, survives a restart of the script, and needs
no state file that could drift out of sync with the log. With no marker in the
log (first run, or the log rotated and took the marker with it) it falls back to
the last 20 lines, so a whole-file count can never fire on the first run.

The marker closes a cycle rather than opening it, and is written `SETTLE`
seconds after the interface comes back up. That keeps the cycle's own burst out
of the next window: the deauths it sends on the way down, and the Auth/Assoc
pair every client produces on the way back. Marking the start of a cycle
instead left roughly fifteen of the twenty events in the next window, so the
following cycle fired on its own echo.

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
| `SETTLE` | `45` | seconds to wait after restoring before writing the marker |
| `SCHEDULE` | `*/10 * * * *` | cron schedule the script registers for itself |

## Install

Copy it onto the router and make it executable. Stock firmware has no `scp`
and dropbear has no sftp server, so push it through `cat`:

```sh
ssh -p <port> <user>@<router> 'cat > /jffs/scripts/iotwatch.sh' < iotwatch.sh
ssh -p <port> <user>@<router> 'chmod +x /jffs/scripts/iotwatch.sh'
```

The first run registers the cron entry itself, so this is enough to start it:

```sh
/jffs/scripts/iotwatch.sh
cru l
```

### Surviving a reboot

Cron is rebuilt from scratch on every boot, so something has to run the script
once after startup; it then puts its own `cru` entry back. On Asuswrt-Merlin
that is `/jffs/scripts/services-start`.

Stock firmware has no boot hook at all. The ones the forums suggest do not
exist on an RT-AX88U Pro running stock 3004.388 - every nvram name the firmware
knows is in its `rc` binary, and that list is short:

```sh
grep -o 'jffs2[a-z0-9_]*' /sbin/rc | sort -u   # jffs2, jffs2_clean_fs, jffs2_on
grep -o 'script_[a-z0-9_]*' /sbin/rc | sort -u # script_, script_url
```

No `jffs2_exec`, no `script_usbmount`, no `services-start`. Setting those
variables writes to nvram and nothing reads them. Run the same check before
trusting any boot-hook advice for a given model and build.

So on stock the schedule is lost on every reboot and the script has to be
started by hand once afterwards. The script itself is in `/jffs` and survives.

Check what it has been doing:

```sh
logread | grep iotwatch
```

Note that `/jffs` is not part of the router's `.CFG` settings backup, so keep
this copy.
