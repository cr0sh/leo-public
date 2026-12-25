#!/usr/bin/env python3
"""Refuse ordinary A/B comparisons unless both runs used the same fixed throttle."""

import argparse
import json
from pathlib import Path
import re
import sys


def fixed(value):
    if value == "none":
        return True
    return isinstance(value, str) and bool(re.fullmatch(r"[1-9][0-9]{0,3}", value)) and int(value) <= 2000


def throttle(directory):
    path = directory / "status.json"
    try:
        value = json.loads(path.read_text())["throttle"]
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise ValueError(f"cannot read throttle in {path}: {e}") from e
    return value


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--expect", metavar="WATTS|none", help="validate a single intentionally fixed calibration run")
    ap.add_argument("dirs", nargs="+", type=Path, metavar="RUN_DIR")
    args = ap.parse_args()
    if len(args.dirs) != (1 if args.expect is not None else 2):
        ap.error("provide two run dirs for A/B, or one with --expect")
    try:
        a = throttle(args.dirs[0])
        if args.expect is not None:
            if not fixed(a) or a != args.expect:
                raise ValueError(f"{args.dirs[0]} throttle={a!r}; expected fixed throttle={args.expect!r}")
        else:
            b = throttle(args.dirs[1])
            if not fixed(a) or not fixed(b) or a != b:
                raise ValueError(f"refusing A/B: {args.dirs[0]} throttle={a!r}, {args.dirs[1]} throttle={b!r}; "
                                 "comparison requires identical fixed throttle")
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
