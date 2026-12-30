"""The PCA, the frames of a summary, and the three tools."""

from types import SimpleNamespace

import numpy as np
import pytest

from episodic import pca, prompts
from episodic.episode import action_log, make_episode
from episodic.summary import ClaudeSummariser, pick_frames
from episodic.tools import Toolbox, definitions
from tests.made_up import ACTIONS, attempt, clip, memory_at, play


def small(played):
    return np.stack([pca.small_frame(frame) for frame in played.seen])


def test_small_frames_are_60_by_56():
    assert pca.small_frame(np.full((224, 240, 3), 200, np.uint8)).shape == (56, 60)
    assert (pca.small_frame(np.full((224, 240, 3), 200, np.uint8)) == 200).all()


def test_the_basis_keeps_95_percent_of_the_variance():
    frames = small(attempt(1, 30))
    basis = pca.fit(frames, version=4)
    flat = frames.reshape(len(frames), -1).astype(float)
    lost = ((pca.reconstruct(pca.project(frames, basis), basis) - flat) ** 2).sum()
    assert lost <= 0.0501 * ((flat - flat.mean(axis=0)) ** 2).sum()
    assert 0 < len(basis["components"]) < len(frames)


def test_frames_all_alike_have_an_empty_basis():
    frames = small(attempt(1, 3))[:1].repeat(4, axis=0)
    basis = pca.fit(frames, 0)
    assert pca.distances(frames[0], pca.project(frames, basis), basis) == pytest.approx([0] * 4)


def test_the_distance_counts_what_the_basis_cannot_represent():
    own, other = small(attempt(1, 30)), small(attempt(2, 30))
    basis = pca.fit(own, 0)
    weights = pca.project(own, basis)
    # Exactly the distance to what the basis kept of each stored frame, although `other`
    # belongs to another scene, which this basis has never seen.
    kept = pca.reconstruct(weights, basis).astype(float)
    true = np.sqrt(((kept - other[5].ravel()) ** 2).mean(axis=1))
    assert pca.distances(other[5], weights, basis) == pytest.approx(true, rel=0.01)


@pytest.mark.parametrize("n_frames", [1, 2, 3, 4, 40, 200, 3000])
def test_frames_of_a_summary(n_frames):
    picked = pick_frames(n_frames)
    assert picked == sorted(set(picked)) and len(picked) <= 12
    assert picked[-min(3, n_frames):] == list(range(max(0, n_frames - 3), n_frames))


def remembering(root):
    """Two runs in memory, two levels; the third run is being played."""
    memory = memory_at(root)
    play(memory, clip("a"), attempt(1, 40, "died", "pit", hints=[(0, "Run."), (12, "Jump!")]))
    memory.on_task_end(0)
    play(memory, clip("b", "w1l2s3", run=1), attempt(2, 20))
    memory.on_task_end(1)
    memory.on_task_start(2, "ses-001_run-03")
    return memory, Toolbox(memory)


def test_the_log_in_words(tmp_path):
    episode = make_episode(clip("a"), attempt(1, 20, hints=[(0, "Run."), (12, "Jump!")]),
                           ACTIONS, 0, "")
    assert action_log(episode).splitlines() == [
        '0.0s: coach says "Run."', "0.0s to 0.7s: RIGHT", "0.7s to 0.8s: RIGHT+A",
        '0.8s: coach says "Jump!"', "0.8s to 1.3s: RIGHT+A"]


def test_search_reaches_every_earlier_level(tmp_path):
    _, tools = remembering(tmp_path)
    both = tools.run("search_episodes", {}, None)
    assert both.index("w1l2s3") < both.index("w1l1s0")  # the latest first
    assert "w1l1s0" in tools.run("search_episodes", {"text": "Pits, falling?"}, None)
    assert "w1l2s3" not in tools.run("search_episodes", {"death_kind": "pit"}, None)
    assert tools.run("search_episodes", {"level": "w8l1"}, None) == prompts.EMPTY
    assert tools.run("search_episodes", {"text": '"; DROP TABLE'}, None) == prompts.EMPTY


def test_read_one_episode(tmp_path):
    memory, tools = remembering(tmp_path)
    key = memory.search(level="w1l1")[0]["id"]
    text = tools.run("read_episode", {"id": key}, None)
    assert 'coach says "Jump!"' in text and "fell into a pit" in text
    assert tools.run("read_episode", {"id": "nothing"}, None) == prompts.EMPTY


def test_a_similar_moment_is_found_in_the_right_place(tmp_path):
    memory, tools = remembering(tmp_path)
    (distance, key, step), far = memory.nearest(attempt(1).seen[9], 2)
    assert "w1l1s0" in key and abs(step - 9) <= 1 and distance < far[0]
    text = tools.run("similar_moments", {"k": 1}, attempt(1).seen[9])
    assert text.count("stretch") == 1 and "w1l1s0" in text and 'coach says "Jump!"' in text


def test_a_wrong_call_is_answered_and_not_raised(tmp_path):
    _, tools = remembering(tmp_path)
    assert "Unknown tool" in tools.run("forget", {}, None)
    assert "Missing: ['id']" in tools.run("read_episode", {}, None)
    assert "Unknown: ['x_pos']" in tools.run("search_episodes", {"x_pos": 3}, None)
    assert "Wrong arguments" in tools.run("search_episodes", {"limit": "many"}, None)


def test_definitions_describe_every_parameter():
    for tool in definitions():
        assert tool["description"]
        assert all(p["description"] for p in tool["input_schema"]["properties"].values())


def test_the_request_of_a_summary():
    sent = {}

    def create(**request):
        sent.update(request)
        return SimpleNamespace(
            stop_reason="end_turn", content=[SimpleNamespace(type="text", text=" A pit. ")],
            usage=SimpleNamespace(input_tokens=10, output_tokens=2))

    episode = make_episode(clip("a"), attempt(1, 20, "died", "pit"), ACTIONS, 0, "")
    summary = ClaudeSummariser(create, "a-model", "low", 500)(episode, attempt(1, 2).seen)
    assert (summary.text, summary.input_tokens, summary.output_tokens) == ("A pit.", 10, 2)
    content = sent["messages"][0]["content"]
    assert [part["type"] for part in content] == ["image"] * 3 + ["text"]
    assert "fell into a pit" in content[-1]["text"] and sent["system"] == prompts.SUMMARY_SYSTEM
