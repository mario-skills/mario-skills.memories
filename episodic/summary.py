"""The calls to a model about one episode: its summary, and the answer to a question on it."""

import base64
import io
from dataclasses import dataclass

import numpy as np

from episodic import prompts
from episodic.episode import DECISIONS_PER_SECOND, action_log, ending

MAX_FRAMES = 12
LAST_FRAMES = 3  # the end explains the outcome: these are always sent


def pick_frames(n_frames, every=DECISIONS_PER_SECOND, most=MAX_FRAMES, last=LAST_FRAMES):
    """Which frames are sent: about one per second, spread if too many, and the last ones."""
    ending_ones = list(range(max(0, n_frames - last), n_frames))
    earlier = np.arange(0, max(0, n_frames - last), every)
    room = most - len(ending_ones)
    if len(earlier) > room:
        earlier = earlier[np.linspace(0, len(earlier) - 1, room).round().astype(int)]
    return [*map(int, earlier), *ending_ones]


@dataclass
class Summary:
    """A text of a model, and the whole usage of its call: cached tokens are counted apart."""

    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    stop_reason: str = ""
    cache_read_tokens: int = 0
    cache_written_tokens: int = 0

    @property
    def usage(self):
        return {name: getattr(self, name) for name in TOKENS}


TOKENS = ("input_tokens", "output_tokens", "cache_read_tokens", "cache_written_tokens")


def usage_of(response):
    """The tokens of a response, with the names used in every log of the study."""
    usage = response.usage
    return {"input_tokens": usage.input_tokens, "output_tokens": usage.output_tokens,
            "cache_read_tokens": usage.cache_read_input_tokens or 0,
            "cache_written_tokens": usage.cache_creation_input_tokens or 0}


def text_of(response):
    """The words of an answer; none when the model did not finish it."""
    if response.stop_reason != "end_turn":
        return ""
    return " ".join(b.text for b in response.content if b.type == "text").strip()


def summary_of(response):
    return Summary(text_of(response), stop_reason=response.stop_reason, **usage_of(response))


class StubSummariser:
    """No model: the end of the attempt, in words. For tests of the plumbing."""

    name = "stub"

    def __call__(self, episode, frames):
        return Summary(f"{episode['level']}: {ending(episode)}", stop_reason="stub")


def image_block(frame):
    """A frame as the Messages API wants it, in a message or in the answer of a tool."""
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(np.asarray(frame)).save(buffer, format="PNG")
    data = base64.standard_b64encode(buffer.getvalue()).decode("ascii")
    return {"type": "image", "source": {
        "type": "base64", "media_type": "image/png", "data": data}}


class ClaudeSummariser:
    """A Claude model. `create` sends a request and returns the response.

    It is given by the caller (`client.messages.create`, with the caller's own retries), so
    that this library holds no credentials and no policy on errors.
    """

    def __init__(self, create, model, effort, max_tokens):
        self.name = model
        self._create, self._effort, self._max_tokens = create, effort, max_tokens

    def request(self, episode, frames):
        content = [image_block(frame) for frame in frames]
        content.append({"type": "text", "text": (
            f"{prompts.SUMMARY_LOG}\n{action_log(episode)}\n\n"
            f"{prompts.SUMMARY_ENDING} {ending(episode)}")})
        return {"model": self.name, "system": prompts.SUMMARY_SYSTEM,
                "max_tokens": self._max_tokens, "output_config": {"effort": self._effort},
                "messages": [{"role": "user", "content": content}]}

    def __call__(self, episode, frames):
        return summary_of(self._create(**self.request(episode, frames)))


class ClaudeAsker:
    """The assistant behind `ask_episode`: one question on one episode, answered in words.

    It gets what `read_episode` gives, so that System 2 does not have to carry it. `create` as
    for the summaries.
    """

    def __init__(self, create, model, effort, max_tokens):
        self.name = model
        self._create, self._effort, self._max_tokens = create, effort, max_tokens

    def __call__(self, text, images, question):
        words = (f"{prompts.ASK_ATTEMPT}\n{text}\n\n{prompts.ASK_QUESTION} {question}")
        return summary_of(self._create(
            model=self.name, system=prompts.ASK_SYSTEM, max_tokens=self._max_tokens,
            output_config={"effort": self._effort},
            messages=[{"role": "user", "content": [*images, {"type": "text", "text": words}]}]))
