"""The index of the episodes: SQLite, with text search on the summaries.

It is built from the shards and can be deleted: `reindex_all` makes it again. The journal
mode is SQLite's default, because write-ahead logging fails on network filesystems.
"""

import re
import sqlite3
from pathlib import Path

from episodic.shards import latest, read_ljson

COLUMNS = ["id", "subject", "scene", "level", "clip", "run_id", "task_idx", "repetition",
           "time", "outcome", "death_kind", "n_decisions", "n_hints", "summary", "shard",
           "basis_version"]


def connect(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    columns = ", ".join(f"{name} PRIMARY KEY" if name == "id" else name for name in COLUMNS)
    connection.execute(f"CREATE TABLE IF NOT EXISTS episodes ({columns})")
    connection.execute("CREATE VIRTUAL TABLE IF NOT EXISTS summaries USING fts5(id UNINDEXED, "
                       "summary, tokenize='porter')")
    return connection


def index_episodes(connection, episodes, shard, basis_versions):
    """Add episodes, or replace them. `shard` is their file, `basis_versions` by episode id."""
    with connection:
        for episode in episodes:
            row = {**{name: episode.get(name) for name in COLUMNS},
                   "n_decisions": len(episode["decisions"]), "n_hints": len(episode["hints"]),
                   "shard": str(shard), "basis_version": basis_versions.get(episode["id"])}
            connection.execute(
                f"INSERT OR REPLACE INTO episodes VALUES ({', '.join('?' * len(COLUMNS))})",
                [row[name] for name in COLUMNS])
            connection.execute("DELETE FROM summaries WHERE id = ?", [episode["id"]])
            connection.execute("INSERT INTO summaries VALUES (?, ?)",
                               [episode["id"], episode["summary"] or ""])


def set_basis_versions(connection, basis_versions):
    with connection:
        connection.executemany("UPDATE episodes SET basis_version = ? WHERE id = ?",
                               [(version, key) for key, version in basis_versions.items()])


def reindex_all(path, root, basis_versions):
    """Delete the index and build it again from every shard of the memory at `root`."""
    Path(path).unlink(missing_ok=True)
    connection = connect(path)
    for shard in sorted(Path(root).glob("episodes/*/*.ljson")):
        index_episodes(connection, latest(read_ljson(shard)), shard.relative_to(root),
                       basis_versions)
    return connection


def _match(text):
    """Free words as a query: any of them, so that a long question still finds something."""
    return " OR ".join(f'"{word}"' for word in re.findall(r"\w+", text))


def search(connection, before_task, text=None, limit=10, **equal):
    """Rows of the episodes of tasks before `before_task`: best match first, or latest first.

    `equal` holds conditions on columns (`scene`, `level`, `outcome`...); None is no condition.
    """
    unknown = set(equal) - set(COLUMNS)
    if unknown:
        raise ValueError(f"unknown column(s): {sorted(unknown)}")
    equal = {name: value for name, value in equal.items() if value is not None}
    where = ["e.task_idx < ?", *(f"e.{name} = ?" for name in equal)]
    values = [before_task, *equal.values()]
    source, order = "episodes e", "e.task_idx DESC, e.time DESC, e.id"
    if text and _match(text):
        source = "episodes e JOIN summaries ON summaries.id = e.id"
        where.append("summaries MATCH ?")
        values.append(_match(text))
        order = "bm25(summaries), e.id"
    rows = connection.execute(
        f"SELECT e.* FROM {source} WHERE {' AND '.join(where)} ORDER BY {order} LIMIT ?",
        [*values, int(limit)])
    return [dict(row) for row in rows]
