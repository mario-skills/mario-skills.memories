"""The episodic memory of one participant's experiment, on disk.

It is told what happens by the loop of mario-skills.baselines, with the names of MariHA's
hooks. A run of the participant is a task, and the memory is updated when a task ends:
until then an episode waits in `pending/`, out of reach of the tools.

    episodes/<subject>/<run_id>.ljson            the shards, source of truth
    attachments/scene-<id>/<episode>_shown.npz   colour frames of its summary, shown on reading
    summaries.ljson                              each summary, with its tokens
    subagents.ljson                              each question to the assistant: its answer, its
                                                 tokens, and the clip being played (`asked_in`)
    pending/                                     the episodes of the run being played
    index.sqlite                                 made from the shards

Every step can be stopped and done again: a paid summary is written down as soon as it
comes back, an episode enters its shard once, and the end of a task told twice does nothing.
"""

import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from episodic import index
from episodic.episode import episode_id, make_episode
from episodic.shards import append_shard, latest, read_ljson
from episodic.summary import pick_frames


class EpisodicMemory:
    def __init__(self, root, summarise, action_names):
        self.root = Path(root)
        self.summarise, self._action_names = summarise, action_names
        self.clip, self.task_idx = None, 0
        self.index = index.connect(self.root / "index.sqlite")

    # ---- where things are

    def shard(self, episode):
        return self.root / "episodes" / episode["subject"] / f"{episode['run_id']}.ljson"

    def _shown_path(self, scene, episode_id):
        return self.root / "attachments" / f"scene-{scene}" / f"{episode_id}_shown.npz"

    @property
    def _pending(self):
        return self.root / "pending" / "episodes.ljson"

    # ---- what the loop tells

    def on_task_start(self, task_idx, run_id):
        self.task_idx = task_idx

    def on_episode_start(self, clip):
        self.clip, self.task_idx = clip, clip.run_index

    def on_episode_end(self, clip, played):
        """Write the episode down. Nothing is paid for here."""
        waiting = latest(read_ljson(self._pending))
        earlier = self.index.execute("SELECT id FROM episodes WHERE scene = ?", [clip.scene_id])
        ids = {row["id"] for row in earlier} | {
            episode["id"] for episode in waiting if episode["scene"] == clip.scene_id}
        episode = make_episode(clip, played, self._action_names, 0,
                               datetime.now(timezone.utc).isoformat(timespec="seconds"))
        episode["repetition"] = len(ids - {episode["id"]})
        picked = pick_frames(len(played.seen))
        self._pending.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self._pending.with_name(f"{episode['id']}.npz"),
                            frames=np.stack([played.seen[number] for number in picked]))
        append_shard(self._pending, episode)

    def on_task_end(self, task_idx):
        """The update: summaries, shard, index."""
        waiting = latest(read_ljson(self._pending))
        ended = [episode for episode in waiting if episode["task_idx"] == task_idx]
        if not ended:
            return
        for episode in ended:
            episode["summary"] = self._summary_of(episode)
            shard = self.shard(episode)
            stored = {(e["id"], e["time"]) for e in read_ljson(shard)}
            if (episode["id"], episode["time"]) not in stored:
                append_shard(shard, episode)
        for episode in ended:
            index.index_episodes(self.index, [episode],
                                 self.shard(episode).relative_to(self.root))
        self._close_pending(waiting, ended)

    def _summary_of(self, episode):
        """The summary of an episode, paid for once."""
        path = self.root / "summaries.ljson"
        for known in read_ljson(path):
            if (known["id"], known["time"]) == (episode["id"], episode["time"]):
                return known["summary"]
        with np.load(self._pending.with_name(f"{episode['id']}.npz")) as stored:
            summary = self.summarise(episode, stored["frames"])
        append_shard(path, {
            "id": episode["id"], "time": episode["time"], "summary": summary.text,
            "model": self.summarise.name, **summary.usage, "stop_reason": summary.stop_reason})
        return summary.text

    def _close_pending(self, waiting, ended):
        """Drop the ended episodes from the pending ones, once their images are put away."""
        for episode in ended:
            frames = self._pending.with_name(f"{episode['id']}.npz")
            if frames.exists():
                path = self._shown_path(episode["scene"], episode["id"])
                path.parent.mkdir(parents=True, exist_ok=True)
                frames.replace(path)
        ids = {episode["id"] for episode in ended}
        left = [episode for episode in waiting if episode["id"] not in ids]
        self._pending.unlink()
        for episode in left:
            append_shard(self._pending, episode)

    # ---- what the tools read: earlier tasks only

    def search(self, **conditions):
        return index.search(self.index, self.task_idx, **conditions)

    def tally(self, by, **conditions):
        """How the attempts ended, for each `level` or `scene`."""
        return index.tally(self.index, self.task_idx, by, **conditions)

    def read(self, episode_id):
        """The whole episode, or None when it is unknown or of the current run."""
        rows = self.search(id=episode_id, limit=1)
        if not rows:
            return None
        records = latest(read_ljson(self.root / rows[0]["shard"]))
        return next(record for record in records if record["id"] == episode_id)

    def shown(self, episode):
        """The colour frames kept of an episode returned by `read`: those of its summary."""
        path = self._shown_path(episode["scene"], episode["id"])
        if not path.is_file():
            return []
        with np.load(path) as stored:
            return list(stored["frames"])

    def keep_question(self, episode, question, answer, model):
        """Write down one call to the assistant, as soon as it is paid."""
        append_shard(self.root / "subagents.ljson", {
            "asked_in": episode_id(self.clip) if self.clip else None,
            "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "id": episode["id"], "question": question, "answer": answer.text, "model": model,
            **answer.usage, "stop_reason": answer.stop_reason})

    # ---- the whole store

    def reindex(self):
        """Delete the index and build it again from the shards."""
        self.index.close()
        self.index = index.reindex_all(self.root / "index.sqlite", self.root)

    def save_checkpoint(self, directory):
        """Copy the memory to a folder, which must not hold one already."""
        shutil.copytree(self.root, directory)

    def load_checkpoint(self, directory):
        """Replace this memory by the one saved in a folder."""
        if not (Path(directory) / "index.sqlite").is_file():
            raise FileNotFoundError(f"no memory saved in {directory}")
        self.index.close()
        shutil.rmtree(self.root)
        shutil.copytree(directory, self.root)
        self.index = index.connect(self.root / "index.sqlite")

    def close(self):
        self.index.close()
