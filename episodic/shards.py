"""Append-only files of JSON lines: the source of truth of the memory.

After `wtmsg/dataset/shards.py`, copied because that library is private and tied to
messages. A line cut short by a crash is skipped when read, never repaired in place.
"""

import json
import logging
from pathlib import Path

log = logging.getLogger(__name__)


def append_shard(path, record):
    """Add one JSON object to the end of a shard."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # A torn last line has no newline: start a new line, or the record would be lost with it.
    torn = path.is_file() and path.stat().st_size > 0 and path.read_bytes()[-1:] != b"\n"
    with open(path, "a", encoding="utf-8") as shard:
        shard.write(("\n" if torn else "") + json.dumps(record, ensure_ascii=False) + "\n")


def read_ljson(path):
    """The records of a shard, in order; none if it does not exist."""
    path, records, bad = Path(path), [], 0
    if not path.is_file():
        return records
    # errors="replace": a torn write can cut a character of several bytes in half.
    with open(path, encoding="utf-8", errors="replace") as shard:
        for line in shard:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except ValueError:
                record = None
            if isinstance(record, dict):
                records.append(record)
            else:
                bad += 1
    if bad:
        log.warning("skipped %d unreadable line(s) in %s", bad, path)
    return records


def latest(records, key="id"):
    """One record per key, the last one written, in the order of first appearance."""
    found = {}
    for record in records:
        found[record[key]] = record
    return list(found.values())
