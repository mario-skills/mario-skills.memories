"""Small grey frames, and the PCA of each scene.

A scene has its own basis, fitted on all its frames and fitted again when it gains
episodes (decision 0029).
"""

from pathlib import Path

import numpy as np

SHRINK = 4  # 240 by 224 becomes 60 by 56
VARIANCE_KEPT = 0.95


def small_frame(frame):
    """A colour frame (H, W, 3) as a small grey one, by averaging blocks of pixels."""
    grey = np.asarray(frame, dtype=np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    height, width = (size // SHRINK for size in grey.shape)
    blocks = grey[:height * SHRINK, :width * SHRINK].reshape(height, SHRINK, width, SHRINK)
    return blocks.mean(axis=(1, 3)).round().astype(np.uint8)


def _flat(frames):
    frames = np.asarray(frames, dtype=np.float32)
    return frames.reshape(len(frames), -1)


def fit(frames, version, kept=VARIANCE_KEPT):
    """The basis of a scene: mean, components (one per row), and version."""
    flat = _flat(frames)
    mean = flat.mean(axis=0)
    _, singular, components = np.linalg.svd(flat - mean, full_matrices=False)
    variance = singular ** 2
    if variance.sum() == 0:  # frames all alike: the mean says everything
        n_components = 0
    else:
        share = np.cumsum(variance) / variance.sum()
        n_components = min(int(np.searchsorted(share, kept)) + 1, len(share))
    return {"mean": mean, "components": components[:n_components], "version": int(version)}


def project(frames, basis):
    """The weights of each frame, as float16: they are stored for every decision."""
    return ((_flat(frames) - basis["mean"]) @ basis["components"].T).astype(np.float16)


def reconstruct(weights, basis):
    return np.asarray(weights, dtype=np.float32) @ basis["components"] + basis["mean"]


def save_basis(path, basis):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **basis)


def load_basis(path):
    with np.load(path) as stored:
        return {"mean": stored["mean"], "components": stored["components"],
                "version": int(stored["version"])}
