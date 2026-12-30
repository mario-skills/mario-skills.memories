"""The three tools of System 2: search, read, and find similar moments.

`definitions()` is what the Messages API wants; `Toolbox.run` answers a call with a text.
A call that makes no sense is answered with the reason, so that the model can try again.
"""

from episodic import prompts
from episodic.episode import DECISIONS_PER_SECOND, action_log, ending, seconds

OUTCOMES = ["completed", "died", "timeout"]
DEATHS = ["pit", "enemy"]
MOST = 10                                # episodes or moments in one answer
FOLLOWED = 2 * DECISIONS_PER_SECOND      # what is told after a similar moment: 2 seconds

_TEXT, _NUMBER = {"type": "string"}, {"type": "integer", "minimum": 1, "maximum": MOST}
PARAMETERS = {
    "search_episodes": {"scene": _TEXT, "level": _TEXT,
                        "outcome": {**_TEXT, "enum": OUTCOMES},
                        "death_kind": {**_TEXT, "enum": DEATHS},
                        "text": _TEXT, "limit": _NUMBER},
    "read_episode": {"id": _TEXT},
    "similar_moments": {"k": _NUMBER},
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


class Toolbox:
    """Answers the calls of System 2 about one moment: `frame` is the current colour frame."""

    def __init__(self, memory):
        self._memory = memory

    def run(self, name, arguments, frame):
        if name not in PARAMETERS:
            return f"Unknown tool: {name}."
        unknown = set(arguments) - set(PARAMETERS[name])
        missing = set(REQUIRED.get(name, [])) - set(arguments)
        if unknown or missing:
            return f"Wrong arguments. Unknown: {sorted(unknown)}. Missing: {sorted(missing)}."
        try:
            if name == "search_episodes":
                return self._search(**arguments)
            if name == "read_episode":
                return self._read(**arguments)
            return self._similar(frame, **arguments)
        except (TypeError, ValueError) as error:
            return f"Wrong arguments: {error}"

    def _search(self, limit=None, **conditions):
        rows = self._memory.search(limit=_count(limit, 5), **conditions)
        return "\n\n".join(f"{_headline(row)}\n{row['summary']}" for row in rows) or prompts.EMPTY

    def _read(self, id):
        episode = self._memory.read(id)
        if episode is None:
            return prompts.EMPTY
        return "\n".join([_headline(episode), episode["summary"] or "", action_log(episode),
                          ending(episode)])

    def _similar(self, frame, k=None):
        answers = []
        for distance, episode_id, step in self._memory.nearest(frame, _count(k, 3)):
            episode = self._memory.read(episode_id)
            left = seconds(len(episode["decisions"]) - step)
            answers.append(
                f"{_headline(episode)}, at {seconds(step)}s, distance {distance:.0f}, "
                f"{left}s before the end\n{action_log(episode, step, step + FOLLOWED)}\n"
                f"{ending(episode)}")
        return "\n\n".join(answers) or prompts.EMPTY
