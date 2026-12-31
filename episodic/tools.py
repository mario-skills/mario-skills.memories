"""The two tools of System 2: search the summaries by keywords, and read one episode.

`definitions()` is what the Messages API wants; `Toolbox.run` answers a call with a text, and
with images when an episode is read.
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
}
REQUIRED = {"read_episode": ["id"]}


def definitions():
    """The tools, as given to the API."""
    return [{
        "name": name, "description": prompts.TOOL_DESCRIPTIONS[name],
        "input_schema": {
            "type": "object", "additionalProperties": False,
            "required": REQUIRED.get(name, []),
            "properties": {key: {**schema, "description": prompts.PARAMETER_DESCRIPTIONS[key]}
                           for key, schema in parameters.items()}},
    } for name, parameters in PARAMETERS.items()]


def _headline(row):
    kind = f" ({row['death_kind']})" if row["death_kind"] else ""
    return f"[{row['id']}] stretch {row['scene']}, {row['outcome']}{kind}"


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
    """Answers the calls of System 2."""

    def __init__(self, memory):
        self._memory = memory

    def run(self, name, arguments):
        if name not in PARAMETERS:
            return Answer(f"Unknown tool: {name}.")
        unknown = set(arguments) - set(PARAMETERS[name])
        missing = set(REQUIRED.get(name, [])) - set(arguments)
        if unknown or missing:
            return Answer(f"Wrong arguments. Unknown: {sorted(unknown)}. "
                          f"Missing: {sorted(missing)}.")
        try:
            if name == "search_episodes":
                return self._search(**arguments)
            return self._read(**arguments)
        except (TypeError, ValueError) as error:
            return Answer(f"Wrong arguments: {error}")

    def _search(self, limit=None, **conditions):
        rows = self._memory.search(limit=_count(limit, 5), **conditions)
        return Answer("\n\n".join(f"{_headline(row)}\n{row['summary']}" for row in rows)
                      or prompts.EMPTY)

    def _read(self, id):
        episode = self._memory.read(id)
        if episode is None:
            return Answer(prompts.EMPTY)
        text = "\n".join([_headline(episode), episode["summary"] or "", action_log(episode),
                          ending(episode)])
        return Answer(text, [image_block(frame) for frame in self._memory.shown(episode)])
