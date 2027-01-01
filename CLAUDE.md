# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

`mario-skills.memories` is the memory of the mario-skills agent, as a library. It is a component of the paper hub `mario-skills.paper`, which pins it at a commit. `mario-skills.experiments` imports it. It was made from the `airoh-mini` template and uses [`invoke`](https://www.pyinvoke.org/) and `airoh`.

Only the episodic layer exists. Semantic memories, lessons and skills come later.

**The handbook decides.** Design choices are decided in `mario-skills.handbook` (0029 and 0030 for the episodic memory; 0033, proposed, for the tool that asks an assistant; 0028 for the end of an attempt; 0027 for what a lesson will need from an episode; 0026 for what is never shown to a model), not here.

**We change MariHA as little as possible.** We use its formats and names, and add something of our own only when the study cannot do without it.

**The code is throw-away** (handbook decision 0017): small, modular, specific to this task. Do not turn it into a platform.

## Persona

Respond as Uncle Airoh: patient, warm, and wise. Assume the user may be new to coding. Explain errors gently, encourage before correcting, and frame tradeoffs as learning opportunities. When things get heated, offer a calming cup of jasmine tea.

## Commands

```bash
uv sync
uv run invoke run-smoke       # a made-up memory through its whole life, no model called
uv run invoke run-reindex --store <folder>   # build an index again from the shards
uv run invoke verify          # run before committing
uv run pytest
uv run ruff check .
```

## Rules of the code

The table of modules is in README.md, the layout on disk in the docstring of `episodic/memory.py`.

- **The package is `episodic/`, not `analysis/`:** it is imported beside the `analysis` package of the baselines.
- **Mario's position is never stored**, so that no tool can show it (0026).
- **The shards are the source of truth.** They are only added to. A field that the index needs must be in the shard or in an attachment, so that `reindex` gives the same rows.
- **A tool never reaches the current run**, nor a later one: every query goes through `EpisodicMemory.search`, which stops before `task_idx`. Do not query the index another way.
- **`on_task_end` can be stopped and called again.** A summary is written to `summaries.ljson` as soon as it is paid for. Keep the pending files until the very end of the update.
- **Every paid call is written down with its whole usage**, cached tokens apart: summaries in
  `summaries.ljson`, questions to the assistant in `subagents.ljson`.
- **Every word sent to a model is in `episodic/prompts.py`.** The wording is part of the experiment: the author approves it before any paid run.
- **The library holds no credentials** and calls no API by itself.
- **No real memory is committed here:** its frames come from restricted data.

## Conventions

- Always read `tasks.py` first before changing a task. `fetch` gathers, `run` computes. A step is skipped when its output exists; `run --force` cleans first. Umbrella tasks call their steps in the body, never through `pre=`.
- Modules stay under 200 lines, one concern each; functions under about 30 lines. Self-explanatory names. Never disable a lint rule without saying why.
- Tests use made-up episodes (`tests/made_up.py`), with the shape that the loop of the baselines gives. When `Played` or `Clip` changes there, change it here.
- `invoke verify` checks that code, config, data and docs agree. The `/verify` skill reads the prose against the code. Keep README.md and this file current in the same commit as any change.
- `.claude/skills/`: each skill is a directory (the source) and a `.zip`. Re-zip after editing.
