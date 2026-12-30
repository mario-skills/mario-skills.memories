"""Made-up clips and attempts, with the shape that mario-skills.baselines gives them."""

from types import SimpleNamespace

import numpy as np

from episodic.memory import EpisodicMemory
from episodic.summary import StubSummariser

ACTIONS = ["NOOP", "RIGHT", "RIGHT+A"]


def clip(code, scene="w1l1s0", run=0):
    return SimpleNamespace(clip_code=code, scene_id=scene, subject="sub-toy",
                           run_id=f"ses-001_run-0{run + 1}", run_index=run)


def picture(seed, position):
    """A background that belongs to the scene, and a bright square that moves right."""
    rng = np.random.default_rng(seed)
    frame = np.repeat(rng.integers(0, 120, (224, 240, 1), dtype=np.uint8), 3, axis=2)
    frame[160:200, position:position + 40] = 255
    return frame


def attempt(seed=0, n_steps=20, outcome="completed", death_kind="", hints=(), start=0):
    """An attempt that runs right, then jumps from step 10. `hints` are (step, text)."""
    rows = [{"step": step, "action": 2 if step >= 10 else 1, "confidence": 0.5, "hint_id": 0,
             "trigger": "", "x_pos": 1234, "outcome": outcome} for step in range(n_steps)]
    return SimpleNamespace(
        rows=rows, frames=4 * n_steps, death_kind=death_kind,
        hints=[{"hint_id": number + 1, "step": step, "trigger": "start", "hint": text,
                "tool_calls": ""} for number, (step, text) in enumerate(hints)],
        seen=[picture(seed, start + 4 * step) for step in range(n_steps + 1)])


def memory_at(root, summarise=None):
    return EpisodicMemory(root, summarise or StubSummariser(), ACTIONS)


def play(memory, played_clip, played):
    memory.on_episode_start(played_clip)
    memory.on_episode_end(played_clip, played)
