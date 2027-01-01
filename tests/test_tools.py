"""The frames of a summary, and the tools."""

import base64
import io
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from episodic import prompts
from episodic.episode import action_log, make_episode
from episodic.shards import read_ljson
from episodic.summary import ClaudeAsker, ClaudeSummariser, pick_frames
from episodic.tools import Toolbox, definitions, level_stats
from tests.made_up import ACTIONS, attempt, clip, memory_at, play


@pytest.mark.parametrize("n_frames", [1, 2, 3, 4, 40, 200, 3000])
def test_frames_of_a_summary(n_frames):
    picked = pick_frames(n_frames)
    assert picked == sorted(set(picked)) and len(picked) <= 12
    assert picked[-min(3, n_frames):] == list(range(max(0, n_frames - 3), n_frames))


USAGE = SimpleNamespace(input_tokens=10, output_tokens=2, cache_read_input_tokens=None,
                        cache_creation_input_tokens=3)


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
    both = tools.run("search_episodes", {}).text
    assert both.index("w1l2s3") < both.index("w1l1s0")  # the latest first
    assert "w1l1s0" in tools.run("search_episodes", {"text": "Pits, falling?"}).text
    assert "w1l2s3" not in tools.run("search_episodes", {"death_kind": "pit"}).text
    assert tools.run("search_episodes", {"level": "w8l1"}).text == prompts.EMPTY
    assert tools.run("search_episodes", {"text": '"; DROP TABLE'}).text == prompts.EMPTY


def test_read_one_episode(tmp_path):
    memory, tools = remembering(tmp_path)
    key = memory.search(level="w1l1")[0]["id"]
    answer = tools.run("read_episode", {"id": key})
    text = answer.text
    assert [part["type"] for part in answer.content] == ["text"] + ["image"] * len(answer.images)
    assert len(answer.images) == len(pick_frames(41))  # 40 decisions, and the last frame
    sent = Image.open(io.BytesIO(base64.b64decode(answer.images[-1]["source"]["data"])))
    assert (np.asarray(sent) == attempt(1, 40).seen[-1]).all()  # in colour, the end last
    assert 'coach says "Jump!"' in text and "fell into a pit" in text
    assert tools.run("read_episode", {"id": "nothing"}).text == prompts.EMPTY


def test_a_wrong_call_is_answered_and_not_raised(tmp_path):
    _, tools = remembering(tmp_path)
    assert "Unknown tool" in tools.run("forget", {}).text
    assert "Missing: ['id']" in tools.run("read_episode", {}).text
    assert "Unknown: ['x_pos']" in tools.run("search_episodes", {"x_pos": 3}).text
    assert "Wrong arguments" in tools.run("search_episodes", {"limit": "many"}).text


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
            usage=USAGE)

    episode = make_episode(clip("a"), attempt(1, 20, "died", "pit"), ACTIONS, 0, "")
    summary = ClaudeSummariser(create, "a-model", "low", 500)(episode, attempt(1, 2).seen)
    assert (summary.text, summary.input_tokens, summary.output_tokens) == ("A pit.", 10, 2)
    content = sent["messages"][0]["content"]
    assert [part["type"] for part in content] == ["image"] * 3 + ["text"]
    assert "fell into a pit" in content[-1]["text"] and sent["system"] == prompts.SUMMARY_SYSTEM


def asker(stop_reason="end_turn"):
    sent = []

    def create(**request):
        sent.append(request)
        return SimpleNamespace(stop_reason=stop_reason, usage=USAGE,
                               content=[SimpleNamespace(type="text", text=" He jumped late. ")])

    return ClaudeAsker(create, "a-model", "low", 500), sent


def test_a_question_is_answered_in_words_and_written_down(tmp_path):
    memory, tools = remembering(tmp_path)
    memory.on_episode_start(clip("c", run=2))
    tools.ask, sent = asker()
    key = memory.search(level="w1l1")[0]["id"]
    answer = tools.run("ask_episode", {"id": key, "question": "Why did he fall?"})
    assert answer.text == "He jumped late." and answer.images == []
    (request,) = sent
    read = tools.run("read_episode", {"id": key})
    *images, words = request["messages"][0]["content"]
    assert images == read.images and read.text in words["text"]
    assert words["text"].endswith("Why did he fall?") and request["system"] == prompts.ASK_SYSTEM
    (kept,) = read_ljson(tmp_path / "subagents.ljson")
    assert (kept["id"], kept["answer"]) == (key, "He jumped late.")
    assert kept["asked_in"] == "ses-001_run-03_w1l1s0_clip-c" and kept["model"] == "a-model"
    assert [kept[name] for name in ("input_tokens", "output_tokens", "cache_read_tokens",
                                    "cache_written_tokens")] == [10, 2, 0, 3]


def test_nobody_is_asked_about_an_unknown_episode(tmp_path):
    memory, tools = remembering(tmp_path)
    tools.ask, sent = asker()
    play(memory, clip("c", run=2), attempt(3))  # the current run is out of reach too
    for key in ("nothing", "ses-001_run-03_w1l1s0_clip-c"):
        assert tools.run("ask_episode", {"id": key, "question": "Why?"}).text == prompts.EMPTY
    known = memory.search(limit=1)[0]["id"]
    assert "Missing: ['question']" in tools.run("ask_episode", {"id": known}).text
    assert "empty" in tools.run("ask_episode", {"id": known, "question": " "}).text
    assert sent == [] and not (tmp_path / "subagents.ljson").exists()


def test_an_unfinished_answer_is_said_and_never_empty(tmp_path):
    memory, tools = remembering(tmp_path)
    tools.ask, _ = asker("max_tokens")
    key = memory.search(limit=1)[0]["id"]
    asked = tools.run("ask_episode", {"id": key, "question": "Why?"})
    assert asked.text == prompts.ASK_NO_ANSWER


def test_the_third_tool_is_offered_only_with_an_assistant(tmp_path):
    _, tools = remembering(tmp_path)
    assert [tool["name"] for tool in tools.definitions()] == ["search_episodes", "read_episode"]
    assert "Unknown tool" in tools.run("ask_episode", {"id": "x", "question": "Why?"}).text
    tools.ask, _ = asker()
    assert [tool["name"] for tool in tools.definitions()][-1] == "ask_episode"


def test_statistics_by_level_and_by_stretch(tmp_path):
    memory, plain = remembering(tmp_path)
    assert level_stats(memory).splitlines() == [
        "Level w1l1: 1 attempt at 1 stretch: 1 died (pit).",
        "Level w1l2: 1 attempt at 1 stretch: 1 completed."]
    tools, line = Toolbox(memory, stats=True), "All attempts at this stretch: 1 died (pit)."
    found = tools.run("search_episodes", {"level": "w1l1"}).text
    assert found.count(line) == 1
    read = {"id": found[1:found.index("]")]}
    assert line in tools.run("read_episode", read).text
    for name, arguments in ("search_episodes", {}), ("read_episode", read):
        assert "All attempts" not in plain.run(name, arguments).text


def test_statistics_leave_the_current_run_out(tmp_path):
    memory, _ = remembering(tmp_path)
    memory.on_task_start(1, "ses-001_run-02")
    assert "w1l2" not in level_stats(memory)


def test_the_assistant_does_not_get_the_statistics(tmp_path):
    memory, _ = remembering(tmp_path)
    seen = []

    def ask(text, images, question):
        seen.append(text)
        return SimpleNamespace(text="Yes.", usage={}, stop_reason="end_turn")
    ask.name = "made-up"
    tools = Toolbox(memory, ask, stats=True)
    found = tools.run("search_episodes", {"limit": 1}).text
    tools.run("ask_episode", {"id": found[1:found.index("]")], "question": "Why?"})
    assert len(seen) == 1 and "All attempts" not in seen[0]
