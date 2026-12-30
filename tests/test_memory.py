"""The life of a memory: episodes wait, a run ends, the store is updated and rebuilt."""

import json

import numpy as np
import pytest

from episodic import pca
from episodic.shards import append_shard, read_ljson
from episodic.summary import StubSummariser
from tests.made_up import attempt, clip, memory_at, play


class CountingSummariser(StubSummariser):
    def __init__(self):
        self.calls, self.fail_at = [], None

    def __call__(self, episode, frames):
        if len(self.calls) == self.fail_at:
            raise ConnectionError("made-up failure")
        self.calls.append((episode["id"], len(frames)))
        return super().__call__(episode, frames)


def two_runs(root, summarise=None):
    memory = memory_at(root, summarise)
    memory.on_task_start(0, "ses-001_run-01")
    play(memory, clip("a"), attempt(1))
    play(memory, clip("b"), attempt(1, 15, "died", "pit", start=8))
    memory.on_task_end(0)
    memory.on_task_start(1, "ses-001_run-02")
    return memory


def rows(memory):
    return [tuple(row) for row in memory.index.execute("SELECT * FROM episodes ORDER BY id")]


def test_an_episode_is_out_of_reach_until_its_run_ends(tmp_path):
    memory = memory_at(tmp_path)
    play(memory, clip("a"), attempt(1))
    assert memory.search() == [] and memory.nearest(attempt(1).seen[3], 3) == []
    memory.on_task_end(0)
    assert memory.search() == []  # still the same run
    memory.on_task_start(1, "ses-001_run-02")
    assert [row["clip"] for row in memory.search()] == ["a"]


def test_a_run_played_again_never_sees_later_runs(tmp_path):
    memory = two_runs(tmp_path)
    memory.on_episode_start(clip("a"))
    assert memory.search() == []
    assert memory.read("ses-001_run-01_w1l1s0_clip-a") is None


def test_the_position_is_never_stored(tmp_path):
    memory = two_runs(tmp_path)
    shard = tmp_path / "episodes" / "sub-toy" / "ses-001_run-01.ljson"
    assert "x_pos" not in shard.read_text() and "1234" not in shard.read_text()
    assert [record["repetition"] for record in read_ljson(shard)] == [0, 1]
    assert memory.search(outcome="died")[0]["death_kind"] == "pit"


def test_the_end_of_a_run_told_twice_changes_nothing(tmp_path):
    summarise = CountingSummariser()
    memory = two_runs(tmp_path, summarise)
    before = rows(memory)
    memory.on_task_end(0)
    assert rows(memory) == before and len(summarise.calls) == 2
    assert list((tmp_path / "pending").iterdir()) == []


def test_a_summary_is_paid_for_once_when_the_update_is_stopped(tmp_path):
    summarise = CountingSummariser()
    memory = memory_at(tmp_path, summarise)
    play(memory, clip("a"), attempt(1))
    play(memory, clip("b"), attempt(1))
    summarise.fail_at = 1
    with pytest.raises(ConnectionError):
        memory.on_task_end(0)
    memory.close()
    summarise.fail_at = None
    memory = memory_at(tmp_path, summarise)  # the program is started again
    memory.on_task_end(0)
    assert len(summarise.calls) == 2 == len(rows(memory))
    assert len(read_ljson(tmp_path / "episodes/sub-toy/ses-001_run-01.ljson")) == 2


def test_a_clip_played_again_before_the_end_counts_once(tmp_path):
    memory = memory_at(tmp_path)
    play(memory, clip("a"), attempt(1, outcome="timeout"))
    play(memory, clip("a"), attempt(1, outcome="completed"))
    memory.on_task_end(0)
    memory.on_task_start(1, "")
    assert [(row["outcome"], row["repetition"]) for row in memory.search()] == [("completed", 0)]


def test_the_index_is_rebuilt_the_same_from_the_shards(tmp_path):
    memory = two_runs(tmp_path)
    play(memory, clip("c", run=1), attempt(1))
    memory.on_task_end(1)
    before = rows(memory)
    memory.reindex()
    assert rows(memory) == before and len(before) == 3
    memory.on_task_start(2, "")
    assert len(memory.search(text="pit")) == 1  # the text search too


def test_old_episodes_are_projected_again_when_their_scene_comes_back(tmp_path):
    memory = two_runs(tmp_path)
    assert {row["basis_version"] for row in memory.search()} == {0}
    play(memory, clip("c", run=1), attempt(1, start=60))
    play(memory, clip("d", "w1l2s0", run=1), attempt(2))
    memory.on_task_end(1)
    memory.on_task_start(2, "")
    assert {row["basis_version"] for row in memory.search()} == {1}
    basis = pca.load_basis(tmp_path / "pca" / "scene-w1l1s0.npz")
    for path in (tmp_path / "attachments" / "scene-w1l1s0").glob("*_pca.npz"):
        with np.load(path) as stored:
            assert stored["weights"].shape[1] == len(basis["components"])
            assert int(stored["version"]) == basis["version"] == 1


def test_checkpoint_brings_the_memory_back(tmp_path):
    memory = two_runs(tmp_path / "store")
    before = rows(memory)
    memory.save_checkpoint(tmp_path / "saved")
    play(memory, clip("c", run=1), attempt(1))
    memory.on_task_end(1)
    assert rows(memory) != before
    memory.load_checkpoint(tmp_path / "saved")
    assert rows(memory) == before
    with pytest.raises(FileNotFoundError):
        memory.load_checkpoint(tmp_path / "nothing")
    assert rows(memory) == before


def test_a_torn_line_is_skipped_and_the_next_record_is_kept(tmp_path):
    shard = tmp_path / "s.ljson"
    append_shard(shard, {"id": 1})
    with open(shard, "a") as file:
        file.write(json.dumps({"id": 2})[:5])  # a crash in the middle of a write
    append_shard(shard, {"id": 3})
    assert [record["id"] for record in read_ljson(shard)] == [1, 3]
