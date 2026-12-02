"""Download the historical S&P 500 membership file that src/membership.py reads.

Source: github.com/fja05680/sp500 (MIT licence), "S&P 500 Historical Components & Changes (Updated).csv".
The file is pinned to the commit that matches the copy used for the results (5,530,907 bytes,
snapshots 1996-01-02..2026-08-18; see DECISIONS.md), so a fresh clone gets the same membership.
"""
import hashlib
import os
import sys
from urllib.parse import quote

import requests

import config

COMMIT = "a2430f2af0c79ddf0748e91de11bdeb1616ab5a7"   # fja05680/sp500, 2026-09-07
NAME = "S&P 500 Historical Components & Changes (Updated).csv"
URL = f"https://raw.githubusercontent.com/fja05680/sp500/{COMMIT}/{quote(NAME)}"
WANT_SIZE = 5530907
WANT_SHA = "36326709d46d6cd25834de5df457b16f5f96fad3a06b9beac28f7b88aa0b0d54"
DEST = config.RAW / "sp500_hist" / "hist_components_updated.csv"


def main():
    os.makedirs(DEST.parent, exist_ok=True)
    r = requests.get(URL, timeout=60)
    r.raise_for_status()
    data = r.content
    if len(data) != WANT_SIZE:
        sys.exit(f"SIZE MISMATCH: {len(data)} != {WANT_SIZE}")
    got_sha = hashlib.sha256(data).hexdigest()
    if got_sha != WANT_SHA:
        sys.exit(f"SHA256 MISMATCH: {got_sha} != {WANT_SHA}")
    tmp = DEST.with_name(DEST.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, DEST)
    print(f"wrote {DEST} ({len(data)} bytes), VERIFIED size+sha256 OK", flush=True)


if __name__ == "__main__":
    main()
