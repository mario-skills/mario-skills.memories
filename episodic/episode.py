"""One episode: one attempt at one clip, as a plain dictionary.

It is built from what the loop of mario-skills.baselines hands to a memory: the clip, and
the clip once played (`Clip` in its analysis/env.py, `Played` in its analysis/loop.py).

Mario's position is left out on purpose: no model may be shown it (handbook decision 0026),
and what is not stored cannot leak.
"""

DECISIONS_PER_SECOND = 15  # one decision is 4 game frames, at 60 frames per second


def episode_id(clip):
    return f"{clip.run_id}_{clip.scene_id}_clip-{clip.clip_code}"


def level_of(scene_id):
    """`w1l3` for `w1l3s6`."""
    return scene_id.rsplit("s", 1)[0]


def make_episode(clip, played, action_names, repetition, time):
    """The record of an attempt, without its summary, which is written later.

    `repetition` counts the earlier episodes of the scene; `time` is an ISO time stamp, UTC.
    """
    outcome = played.rows[-1]["outcome"]
    return {
        "id": episode_id(clip), "subject": clip.subject, "scene": clip.scene_id,
        "level": level_of(clip.scene_id), "clip": clip.clip_code, "run_id": clip.run_id,
        "task_idx": int(clip.run_index), "repetition": int(repetition), "time": time,
        "outcome": outcome, "death_kind": played.death_kind or None,
        "death_step": int(played.rows[-1]["step"]) if outcome == "died" else None,
        "decisions": [
            {"step": int(row["step"]), "action": action_names[row["action"]],
             "confidence": round(float(row["confidence"]), 3), "hint_id": int(row["hint_id"]),
             "trigger": row["trigger"]}
            for row in played.rows],
        "hints": [
            {"hint_id": int(hint["hint_id"]), "step": int(hint["step"]),
             "trigger": hint["trigger"], "hint": hint["hint"],
             "tool_calls": hint["tool_calls"]}
            for hint in played.hints],
        "summary": None,
    }


def seconds(step):
    return round(step / DECISIONS_PER_SECOND, 1)


def action_log(episode, first=0, last=None):
    """What happened between two steps, in words: held actions, and hints as they came."""
    hints = {hint["step"]: hint for hint in episode["hints"]}
    lines, held, since = [], None, None
    decisions = [d for d in episode["decisions"]
                 if d["step"] >= first and (last is None or d["step"] <= last)]

    def close(until):
        if held is not None:
            lines.append(f"{seconds(since)}s to {seconds(until)}s: {held}")

    for decision in decisions:
        step = decision["step"]
        hint = hints.get(step)
        if hint is not None or decision["action"] != held:
            close(step)
            held, since = decision["action"], step
        if hint is not None and hint["hint"]:
            lines.append(f"{seconds(step)}s: coach says \"{hint['hint']}\"")
    if decisions:
        close(decisions[-1]["step"] + 1)
    return "\n".join(lines)


def ending(episode):
    """How the attempt ended, in words."""
    length = seconds(len(episode["decisions"]))
    if episode["outcome"] == "died":
        cause = {"pit": "fell into a pit", "enemy": "was killed, not by a fall"}.get(
            episode["death_kind"], "died")
        return f"Mario {cause} after {length} seconds."
    if episode["outcome"] == "completed":
        return f"Mario reached the end of the stretch after {length} seconds."
    return f"Mario ran out of time after {length} seconds."
