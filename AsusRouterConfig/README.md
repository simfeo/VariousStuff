# Asus router config decoder

Decodes an Asus router settings backup (`Settings_<model>.CFG`, the file the web
interface produces) into the plain `key=value` nvram dump it is made of. Useful
for diffing two backups, for reading settings the web interface does not show,
and for finding out what a restore is about to change.

```sh
python3 asus_cfg_decode.py Settings_RT-AX88U-Pro.CFG -o decoded.txt
```

Stdlib only, no arguments beyond the file and `-o`. Verified on an
RT-AX88U Pro backup from stock 3004.388: 93 KB of input, 4376 `key=value`
lines out.

## The format

The file is a tiny header followed by one obfuscated blob. There is no
encryption and no key derived from the password; the whole thing is reversible
from the file alone.

| Offset | Meaning |
| --- | --- |
| 0-3 | ASCII `HDR2` |
| 4-6 | payload length, 3-byte little-endian, must equal file size minus 8 |
| 7 | `rand`, the single key byte |
| 8.. | payload |

Each payload byte `c` decodes as:

- `c <= 252`: data, `0xFF + rand - c`, clamped to `0xFF`.
- `c > 252`: a record separator, which becomes `0x00` and is printed as a line
  break. A run of them collapses into one.

Two details worth knowing before trusting a decode. The clamp is lossy: when
`rand > c` the result does not fit in a byte, and every such byte comes out as
`0xFF`. And the separator check looks at the *raw* previous byte, not the
decoded one. Both are reproduced here deliberately, so the output matches the
original tool.

## Credit

Format and byte transformation come from
[VladDBA/Asus-Router-Config-Decoder](https://github.com/VladDBA/Asus-Router-Config-Decoder)
(MIT), a PowerShell script. This is an independent Python implementation of the
same algorithm.

## A backup is a plaintext secret

The decoded dump contains the web interface login and password, every Wi-Fi
passphrase, the AiMesh `cfg_key`, and any VPN or PPPoE credentials, all in
clear text. Anyone holding the `.CFG` holds all of it.

So do not commit `.CFG` files or decoded output anywhere, this repository
included; the local `.gitignore` is there to make that mistake harder. Treat a
backup the way you would treat the password itself.
