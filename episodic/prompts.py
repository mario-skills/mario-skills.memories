"""Every word sent to a model by the memory, in one place.

DRAFT: the descriptions of the tools changed on 2026-12-31 and wait for the author. The rest
was approved on 2026-12-30. No paid call before the approval.
"""

SUMMARY_SYSTEM = (
    "You write the memory of a coach who watches a player of Super Mario Bros on the NES. "
    "The player controls Mario in one short stretch of a level, and tries to reach its end, "
    "to the right, without dying and before a time limit.\n\n"
    "You get frames of one attempt, oldest first, the log of the buttons the player held and "
    "of what the coach said, and how the attempt ended. Write a summary that will help the "
    "coach later, in this stretch or in another one that looks like it. Say:\n"
    "- what is in the stretch: enemies, gaps, pipes, platforms, in the order Mario met them;\n"
    "- what the player did at each, and what came of it;\n"
    "- if Mario died or ran out of time, where and why.\n\n"
    "Report only what the frames and the log show. When the cause is unclear, say so. Give no "
    "advice. At most 80 words, plain sentences."
)

SUMMARY_LOG = "Buttons held, and what the coach said:"
SUMMARY_ENDING = "How it ended:"

TOOL_DESCRIPTIONS = {
    "search_episodes": (
        "Search the summaries of past attempts by keywords, in every level played before. "
        "Returns for each one its id, stretch, outcome and summary. Without words, the latest "
        "come first."),
    "read_episode": (
        "Read one past attempt in full: its summary, the buttons held, what you advised, how "
        "it ended, and images of it, oldest first."),
}
PARAMETER_DESCRIPTIONS = {
    "scene": "One stretch only, such as w1l3s2 (world 1, level 3, stretch 2).",
    "level": "One level only, such as w1l3.",
    "outcome": "How the attempt ended.",
    "death_kind": "For a death: a fall into a pit, or anything else.",
    "text": "Words to look for in the summaries, such as 'gap turtle'.",
    "limit": "At most this many attempts.",
    "id": "The id of the attempt, as given by the other tools.",
}
EMPTY = "Nothing found in memory."
