#!/usr/bin/env python3
"""Decode an Asus router .CFG settings backup into plain nvram text.

The HDR2 format and the byte transformation below are taken from
VladDBA/Asus-Router-Config-Decoder (MIT), reimplemented here in Python so the
backups can be read without PowerShell.
"""

import argparse
import sys

HEADER = b"HDR2"

# Encoded bytes above this are not data: each stands for a record separator,
# which decodes to a 0x00 and is printed as a line break.
MAX_DATA_BYTE = 252


def decode(blob, skip_header_check=False):
    if len(blob) < 9:
        raise ValueError("too short to be an HDR2 backup")

    if not skip_header_check and blob[:4] != HEADER:
        raise ValueError("no HDR2 header; pass --skip-header-check to decode anyway")

    declared = blob[4] | (blob[5] << 8) | (blob[6] << 16)
    if declared != len(blob) - 8:
        raise ValueError(
            "length check failed: header claims %d bytes, file carries %d"
            % (declared, len(blob) - 8)
        )

    rand = blob[7]
    out = bytearray()

    for i in range(8, len(blob)):
        c = blob[i]
        if c > MAX_DATA_BYTE:
            # A run of separators collapses into one. The test looks at the
            # raw previous byte rather than the decoded one, which is what the
            # original script does; decoding it first would not give 0x00.
            if i > 8 and blob[i - 1] != 0x00:
                out.append(0x00)
        else:
            b = 0xFF + rand - c
            # Lossy, and in the original too: with rand > c the result does not
            # fit a byte, and every such byte decodes to the same 0xFF.
            out.append(0xFF if b > 0xFF else b)

    return bytes(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("cfg", help="the .CFG backup to read")
    parser.add_argument(
        "-o", "--output", help="write here instead of stdout")
    parser.add_argument(
        "--skip-header-check", action="store_true",
        help="decode even without an HDR2 magic (the length check still runs)")
    args = parser.parse_args()

    with open(args.cfg, "rb") as f:
        blob = f.read()

    try:
        decoded = decode(blob, args.skip_header_check)
    except ValueError as e:
        sys.exit("%s: %s" % (args.cfg, e))

    text = decoded.replace(b"\x00", b"\n").decode("latin-1")

    if args.output:
        with open(args.output, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
