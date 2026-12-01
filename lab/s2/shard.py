"""Section 2 · stage 5b · how parcels are split across worker processes.  YOU EDIT THIS FILE.

Each worker process receives the FULL list of parcel ids and keeps only the ones where
shard_of(shard_key(parcel), n) == its rank. Run `python run.py s2 shard` and read the report:
every parcel must be processed exactly once, and no worker should carry most of the load.

Fixes:
  1. key: the depot prefix has only 11 values and is skewed (HCM ~45 %), so sharding by
     depot puts most parcels on one worker. The full parcel id is unique -> spreads evenly.
  2. hash: built-in hash() of str is salted per process (PYTHONHASHSEED), so separate
     processes disagree on the owner -> parcels lost or duplicated. crc32 is stable.
"""
from __future__ import annotations

import zlib


def shard_key(parcel_id: str) -> str:
    # parcel ids look like "HCM-0042-0000137": depot - route - sequence
    return parcel_id


def shard_of(key: str, n: int) -> int:
    return zlib.crc32(key.encode("utf-8")) % n
