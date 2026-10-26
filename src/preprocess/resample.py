"""
Resample a clip of any length to exactly T frames.

Why: the model needs a fixed input size, but clips differ in length (a sign
might take 0.8 s or 2 s; videos are 25-30 FPS, the webcam 15 FPS).

How: pick T evenly spaced moments in TIME between the first and last frame
(time, not frame index, so dropped frames don't distort speed), and linearly
interpolate between the two nearest real frames. If a part is missing in one
of those two frames, we don't blend a real point with zeros; we copy the
nearest frame instead (value and presence).
"""

import numpy as np

from src.preprocess.masks import PART_SLICES


def resample(frames, presence, t, T, start=None, end=None):
    """
    frames: (N, D), presence: (N, 3) bool, t: (N,) seconds, T: target length.
    start, end: time range to sample (default: first to last frame). Used by
                augmentation to crop a little off either end.
    returns (T, D) float32, (T, 3) bool
    """
    frames = np.asarray(frames, dtype=np.float64)
    presence = np.asarray(presence, dtype=bool)
    t = np.asarray(t, dtype=np.float64)
    n = len(frames)
    assert n >= 1 and len(t) == n

    if n == 1:
        return np.repeat(frames, T, 0).astype(np.float32), np.repeat(presence, T, 0)

    targets = np.linspace(t[0] if start is None else start, t[-1] if end is None else end, T)
    # For each target time: index i1 of the first frame at or after it, i0 = the one before.
    i1 = np.clip(np.searchsorted(t, targets, side="left"), 1, n - 1)
    i0 = i1 - 1
    span = np.maximum(t[i1] - t[i0], 1e-9)
    w = np.clip((targets - t[i0]) / span, 0, 1)  # 0 -> at frame i0, 1 -> at frame i1
    nearest = np.where(w < 0.5, i0, i1)

    out = np.empty((T, frames.shape[1]))
    out_pres = np.empty((T, presence.shape[1]), dtype=bool)
    for p, s in enumerate(PART_SLICES):
        both = presence[i0, p] & presence[i1, p]
        blended = (1 - w)[:, None] * frames[i0, s] + w[:, None] * frames[i1, s]
        out[:, s] = np.where(both[:, None], blended, frames[nearest, s])
        out_pres[:, p] = np.where(both, True, presence[nearest, p])
    return out.astype(np.float32), out_pres
