"""The tools of System 2: search the summaries by keywords, read one episode, ask about one.

`Toolbox.definitions` is what the Messages API wants; `Toolbox.run` answers a call with a text,
and with images when an episode is read. `ask_episode` hands the episode and a question to an
assistant, another call to a model, and only its short answer comes back. It is offered only to
a toolbox that was given an assistant.
A call that makes no sense is answered with the reason, so that the model can try again.
"""

from dataclasses import dataclass, field

from episodic import prompts
from episodic.episode import action_log, ending
from episodic.summary import image_block

OUTCOMES = ["completed", "died", "timeout"]
DEATHS = ["pit", "enemy"]
MOST = 10  # episodes in one answer

_TEXT, _NUMBER = {"type": "string"}, {"type": "integer", "minimum": 1, "maximum": MOST}
PARAMETERS = {
    "search_episodes": {"scene": _TEXT, "level": _TEXT,
                        "outcome": {**_TEXT, "enum": OUTCOMES},
                        "death_kind": {**_TEXT, "enum": DEATHS},
                        "text": _TEXT, "limit": _NUMBER},
    "read_episode": {"id": _TEXT},
    "ask_episode": {"id": _TEXT, "question": _TEXT},
}
REQUIRED = {"read_episode": ["id"], "ask_episode": ["id", "question"]}


def definitions(names=tuple(PARAMETERS)):
    """The tools, as given to the API."""
    return [{
        "name": name, "description": prompts.TOOL_DESCRIPTIONS[name],
        "input_schema": {
            "type": "object", "additionalProperties": False,
            "required": REQUIRED.get(name, []),
            "properties": {key: {**schema, "description": prompts.PARAMETER_DESCRIPTIONS[key]}
                           for key, schema in parameters.items()}},
    } for name, parameters in PARAMETERS.items() if name in names]


def _ending(outcome, death_kind):
    return f"{outcome} ({death_kind})" if death_kind else outcome


def _headline(row):
    return (f"[{row['id']}] stretch {row['scene']}, "
            f"{_ending(row['outcome'], row['death_kind'])}")


def _endings(row):
    return ", ".join(f"{number} {_ending(outcome, kind)}" for outcome, kind, number
                     in row["endings"])


def _some(number, one, more):
    return f"{number} {one if number == 1 else more}"


def level_stats(memory):
    """One line for each level in the memory: how much was played, and how it ended."""
    return "\n".join(prompts.LEVEL_STATS.format(
        name=row["name"], attempts=_some(row["attempts"], "attempt", "attempts"),
        scenes=_some(row["scenes"], "stretch", "stretches"), endings=_endings(row))
        for row in memory.tally("level"))


def _count(value, default):
    return min(max(int(value), 1), MOST) if value is not None else default


@dataclass
class Answer:
    text: str
    images: list = field(default_factory=list)  # blocks of the API, oldest first

    @property
    def content(self):
        """The content of a tool result."""
        return [{"type": "text", "text": self.text}, *self.images]


class Toolbox:
    """Answers the calls of System 2. `ask(text, images, question)` is the assistant, if any.

    With `stats`, each attempt shown comes with how all the attempts at its stretch ended.
    """

    def __init__(self, memory, ask=None, stats=False):
        self._memory, self.ask, self._stats = memory, ask, stats

    @property
    def names(self):
        return [name for name in PARAMETERS if name != "ask_episode" or self.ask is not None]

    def definitions(self):
        return definitions(self.names)

    def run(self, name, arguments):
        if name not in self.names:
            return Answer(f"Unknown tool: {name}.")
        unknown = set(arguments) - set(PARAMETERS[name])
        missing = set(REQUIRED.get(name, [])) - set(arguments)
        if unknown or missing:
            return Answer(f"Wrong arguments. Unknown: {sorted(unknown)}. "
                          f"Missing: {sorted(missing)}.")
        try:
            if name == "search_episodes":
                return self._search(**arguments)
            return (self._read if name == "read_episode" else self._ask)(**arguments)
        except (TypeError, ValueError) as error:
            return Answer(f"Wrong arguments: {error}")

    def _search(self, limit=None, **conditions):
        rows = self._memory.search(limit=_count(limit, 5), **conditions)
        found = ["\n".join([_headline(row), *self._scene_stats(row), row["summary"] or ""])
                 for row in rows]
        return Answer("\n\n".join(found) or prompts.EMPTY)

    def _scene_stats(self, row):
        if not self._stats:
            return []
        return [prompts.SCENE_STATS.format(endings=_endings(scene))
                for scene in self._memory.tally("scene", scene=row["scene"])]

    def _read(self, id, stats=True):
        episode = self._memory.read(id)
        if episode is None:
            return Answer(prompts.EMPTY)
        text = "\n".join([_headline(episode), *(self._scene_stats(episode) if stats else []),
                          episode["summary"] or "", action_log(episode), ending(episode)])
        return Answer(text, [image_block(frame) for frame in self._memory.shown(episode)])

    def _ask(self, id, question):
        episode = self._memory.read(id)
        if episode is None:
            return Answer(prompts.EMPTY)  # nothing to read: nobody is asked, nothing is paid
        if not str(question).strip():
            return Answer("Wrong arguments: the question is empty.")
        whole = self._read(id, stats=False)  # the assistant judges this attempt alone
        answer = self.ask(whole.text, whole.images, question)
        self._memory.keep_question(episode, question, answer, self.ask.name)
        return Answer(answer.text or prompts.ASK_NO_ANSWER)
