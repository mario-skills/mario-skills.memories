"""The episodic memory of one participant's experiment, on disk.

It is told what happens by the loop of mario-skills.baselines, with the names of MariHA's
hooks. A run of the participant is a task, and the memory is updated when a task ends:
until then an episode waits in `pending/`, out of reach of the tools.

    episodes/<subject>/<run_id>.ljson            the shards, source of truth
    attachments/scene-<id>/<episode>_frames.npz  small grey frames, one per decision
    attachments/scene-<id>/<episode>_pca.npz     their weights, and the version of the basis
    pca/scene-<id>.npz                           the basis of the scene
    summaries.ljson                              each summary, with its tokens
    pending/                                     the episodes of the run being played
    index.sqlite                                 made from the shards

Every step can be stopped and done again: a paid summary is written down as soon as it
comes back, an episode enters its shard once, and the end of a task told twice does nothing.
"""

import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from episodic import index, pca
from episodic.episode import make_episode
from episodic.shards import append_shard, latest, read_ljson
from episodic.summary import pick_frames


class EpisodicMemory:
    def __init__(self, root, summarise, action_names):
        self.root = Path(root)
        self._summarise, self._action_names = summarise, action_names
        self.clip, self.task_idx = None, 0
        self._bases, self._weights = {}, {}
        self.index = index.connect(self.root / "index.sqlite")

    # ---- where things are

    def shard(self, episode):
        return self.root / "episodes" / episode["subject"] / f"{episode['run_id']}.ljson"

    def _attachment(self, scene, episode_id, kind):
        return self.root / "attachments" / f"scene-{scene}" / f"{episode_id}_{kind}.npz"

    def _basis_path(self, scene):
        return self.root / "pca" / f"scene-{scene}.npz"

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
        path = self._attachment(clip.scene_id, episode["id"], "frames")
        path.parent.mkdir(parents=True, exist_ok=True)
        # The last frame, seen after the last decision, is kept for the summary only.
        np.savez_compressed(path, frames=np.stack(
            [pca.small_frame(frame) for frame in played.seen[:len(played.rows)]]))
        picked = pick_frames(len(played.seen))
        self._pending.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self._pending.with_name(f"{episode['id']}.npz"),
                            frames=np.stack([played.seen[number] for number in picked]))
        append_shard(self._pending, episode)

    def on_task_end(self, task_idx):
        """The update: summaries, shard, PCA of the scenes played, index."""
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
        versions = {}
        for scene in dict.fromkeys(episode["scene"] for episode in ended):
            versions.update(self._refit(scene, task_idx))
        for episode in ended:
            index.index_episodes(self.index, [episode],
                                 self.shard(episode).relative_to(self.root), versions)
        index.set_basis_versions(self.index, versions)
        self._close_pending(waiting, ended)

    def _summary_of(self, episode):
        """The summary of an episode, paid for once."""
        path = self.root / "summaries.ljson"
        for known in read_ljson(path):
            if (known["id"], known["time"]) == (episode["id"], episode["time"]):
                return known["summary"]
        with np.load(self._pending.with_name(f"{episode['id']}.npz")) as stored:
            summary = self._summarise(episode, stored["frames"])
        append_shard(path, {
            "id": episode["id"], "time": episode["time"], "summary": summary.text,
            "model": self._summarise.name, "input_tokens": summary.input_tokens,
            "output_tokens": summary.output_tokens, "stop_reason": summary.stop_reason})
        return summary.text

    def _refit(self, scene, version):
        """Fit the PCA of a scene on all its frames, and project all its episodes again."""
        folder = self._attachment(scene, "", "frames").parent
        frames = {}
        for path in sorted(folder.glob("*_frames.npz")):
            with np.load(path) as stored:
                frames[path.name.removesuffix("_frames.npz")] = stored["frames"]
        basis = pca.fit(np.concatenate(list(frames.values())), version)
        pca.save_basis(self._basis_path(scene), basis)
        for episode_id, own in frames.items():
            np.savez_compressed(self._attachment(scene, episode_id, "pca"),
                                weights=pca.project(own, basis), version=version)
        self._bases.pop(scene, None)
        self._weights = {key: value for key, value in self._weights.items() if key[0] != scene}
        return dict.fromkeys(frames, version)

    def _close_pending(self, waiting, ended):
        """Drop the ended episodes from the pending ones; the others keep waiting."""
        ids = {episode["id"] for episode in ended}
        left = [episode for episode in waiting if episode["id"] not in ids]
        self._pending.unlink()
        for episode in left:
            append_shard(self._pending, episode)
        for episode_id in ids:
            self._pending.with_name(f"{episode_id}.npz").unlink(missing_ok=True)

    # ---- what the tools read: earlier tasks only

    def search(self, **conditions):
        return index.search(self.index, self.task_idx, **conditions)

    def read(self, episode_id):
        """The whole episode, or None when it is unknown or of the current run."""
        rows = self.search(id=episode_id, limit=1)
        if not rows:
            return None
        records = latest(read_ljson(self.root / rows[0]["shard"]))
        return next(record for record in records if record["id"] == episode_id)

    def nearest(self, frame, k):
        """The closest past frame of each episode: (distance, episode id, step), best first."""
        small, found = pca.small_frame(frame), []
        for row in self.search(limit=-1):
            basis, weights = self._projected(row["scene"], row["id"])
            away = pca.distances(small, weights, basis)
            step = int(np.argmin(away))
            found.append((float(away[step]), row["id"], step))
        return sorted(found)[:k]

    def _projected(self, scene, episode_id):
        if scene not in self._bases:
            self._bases[scene] = pca.load_basis(self._basis_path(scene))
        if (scene, episode_id) not in self._weights:
            with np.load(self._attachment(scene, episode_id, "pca")) as stored:
                self._weights[scene, episode_id] = stored["weights"]
        return self._bases[scene], self._weights[scene, episode_id]

    # ---- the whole store

    def reindex(self):
        """Delete the index and build it again from the shards."""
        self.index.close()
        versions = {}
        for path in self.root.glob("attachments/*/*_pca.npz"):
            with np.load(path) as stored:
                versions[path.name.removesuffix("_pca.npz")] = int(stored["version"])
        self.index = index.reindex_all(self.root / "index.sqlite", self.root, versions)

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
        self._bases, self._weights = {}, {}
        self.index = index.connect(self.root / "index.sqlite")

    def close(self):
        self.index.close()
