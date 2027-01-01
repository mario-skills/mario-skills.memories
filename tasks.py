from pathlib import Path

from invoke import task


# --------------------------------------------------------------------------- #
# Fetch
# --------------------------------------------------------------------------- #
@task
def fetch(c):
    """
    Nothing to retrieve: the library needs no data. Records that in source_data/MANIFEST.json.
    """
    from airoh.provenance import record_sources

    print("🫧 No source data: the library is tested on made-up episodes.")
    record_sources(c)


# --------------------------------------------------------------------------- #
# Steps
# --------------------------------------------------------------------------- #
@task
def run_made_up(c):
    """
    A small memory of made-up episodes, through its whole life: two runs, an update after
    each, and one call to each tool. No model is called. Skipped when it exists.
    """
    from episodic.summary import Summary
    from episodic.tools import PARAMETERS, Toolbox
    from tests.made_up import attempt, clip, memory_at, play

    root = Path(c.config.get("output_data_dir")) / "made_up"
    if root.exists():
        print(f"🫧 Skipping made-up memory ({root} exists)")
        return
    memory = memory_at(root)
    for run, scene in enumerate(["w1l1s0", "w1l2s3"]):
        memory.on_task_start(run, f"ses-001_run-0{run + 1}")
        play(memory, clip("a", scene, run), attempt(run, 40, "died", "pit", [(0, "Run.")]))
        play(memory, clip("b", scene, run), attempt(run, 30))
        memory.on_task_end(run)
    memory.on_task_start(2, "ses-001_run-03")

    def assistant(text, images, question):
        return Summary(f"Made-up answer, from {len(images)} images.", stop_reason="stub")

    assistant.name = "stub"
    tools = Toolbox(memory, assistant)
    first = memory.search(limit=1)[0]["id"]
    for name in PARAMETERS:
        arguments = {"search_episodes": {}, "read_episode": {"id": first},
                     "ask_episode": {"id": first, "question": "How did it end?"}}[name]
        print(f"🔎 {name}\n{tools.run(name, arguments).text}\n")
    memory.close()
    print(f"✅ {root}")


@task(help={"store": "Folder of a memory, the one that holds `episodes/`."})
def run_reindex(c, store):
    """
    Delete the index of a memory and build it again from its shards. Calls no model.

    Not part of `run`: it works on a memory that lives in the dataset of an experiment.
    """
    from episodic.memory import EpisodicMemory

    if not (Path(store) / "episodes").is_dir():
        raise FileNotFoundError(f"no memory in {store}: it has no `episodes/` folder.")
    memory = EpisodicMemory(store, None, None)
    memory.reindex()
    found = memory.index.execute("SELECT count(*) FROM episodes").fetchone()[0]
    memory.close()
    print(f"✅ {found} episode(s) indexed in {store}")


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
@task(help={"force": "Delete every computed output first, then run from scratch."})
def run(c, force=False):
    """
    Full pipeline: the made-up memory. The real ones are written by mario-skills.experiments.
    """
    from airoh.provenance import record_run

    if force:
        print("💥 --force: removing every computed output before running")
        clean(c)
    run_made_up(c)
    record_run(c, tasks="run-made-up")


@task
def run_smoke(c):
    """
    Smoke test: the made-up memory, from scratch.
    """
    fetch(c)
    clean_made_up(c)
    run_made_up(c)
    print("✅ Smoke test complete.")


@task(help={
    "skip": "Comma-separated check names to skip.",
    "strict": "Treat warnings as failures.",
})
def verify(c, skip=None, strict=False):
    """
    Check that the code, config, data and docs still agree.

    Run this before committing. It is deliberately NOT part of `run`:
    reproducing results should never depend on documentation hygiene. See
    CLAUDE.md, "Verification", for what each check covers.
    """
    from airoh.verify import verify as airoh_verify
    airoh_verify(c, skip=skip, strict=strict)

# --------------------------------------------------------------------------- #
# Clean
# --------------------------------------------------------------------------- #
@task
def clean_made_up(c):
    """
    Remove the made-up memory.
    """
    import shutil

    shutil.rmtree(Path(c.config.get("output_data_dir")) / "made_up", ignore_errors=True)


@task
def clean(c):
    """
    Remove all computed outputs.
    """
    clean_made_up(c)
