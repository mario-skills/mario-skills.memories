# mario-skills.memories

The memory of the mario-skills agent, as a small Python library. It is a component of the
paper hub `mario-skills.paper`; the design is decided in the study's handbook
(`mario-skills.handbook`, decision 0029, **proposed and not accepted yet**).

Only the first of the four layers exists: **episodic memory**, a record of every attempt of
the agent, which System 2 can search and read while it coaches.

## How it works

1. The loop of `mario-skills.baselines` tells the memory about each clip and each run, with
   the names of MariHA's hooks (`on_task_start`, `on_task_end`). A task is a run.
2. When a clip ends, the episode is written down and waits.
3. When the run ends, the memory is updated: each episode gets a summary in words (one paid
   call each), enters its shard, and the PCA of each scene that was played is fitted again on
   all its frames. All the episodes of these scenes are projected again.
4. During the next runs, System 2 has three tools: `search_episodes`, `read_episode` and
   `similar_moments`. They reach every level played before, and never the current run.

The shards (JSON lines, only added to) are the source of truth. The SQLite index is made from
them and can be rebuilt. An update that was stopped can be started again: no summary is paid
for twice.

| Module | What it does |
|---|---|
| `episodic/memory.py` | The store and the hooks. Its docstring gives the layout on disk. |
| `episodic/episode.py` | One episode, and its log in words. |
| `episodic/shards.py` | Append-only files, after the pattern of `wtmsg`. |
| `episodic/pca.py` | Small grey frames, the PCA of a scene, distances between frames. |
| `episodic/index.py` | SQLite index and text search. |
| `episodic/summary.py` | The summary of an episode, and which frames it is made from. |
| `episodic/tools.py` | The three tools of System 2. |
| `episodic/prompts.py` | Every word sent to a model. **Draft: not approved by the author.** |

The library calls no API by itself: the caller gives it a function that sends a request.

## Setup

```bash
uv sync
uv run invoke run-smoke
```

## Tasks

| Task | What it does |
|---|---|
| `fetch` | Nothing to retrieve; writes the manifest. |
| `run-made-up` | A small memory of made-up episodes, in `output_data/made_up/`, and one call to each tool. |
| `run-reindex` | Builds the index of a memory again from its shards (`--store`). |
| `run` | `run-made-up`. `--force` starts from scratch. |
| `run-smoke` | The same, always from scratch. |
| `verify` | Checks that code, config, data and docs agree. |
| `clean-made-up` | Removes the made-up memory. |
| `clean` | Removes every computed output. |

Tests: `uv run pytest`. Linter: `uv run ruff check .`. What the data folders hold is in
`source_data/CONTENT.md` and `output_data/CONTENT.md`.

## Restricted data

The frames kept by a real memory come from the restricted Mario data. A memory lives in the
dataset of its experiment, and is never committed here nor made public.

## Licence

See `LICENSE`.
