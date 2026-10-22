"""
Presence masks and short-gap interpolation.

MediaPipe sometimes loses a hand for 1-3 frames even though it never left
the picture (motion blur, fingers overlapping). In the raw data that hand's
slot is suddenly all zeros. Two tools here:

1. part_presence: turn "slot is all zeros" into an explicit True/False flag
   per body part (pose, left hand, right hand) per frame.
2. interpolate_gaps: if a part is missing only briefly AND we have a valid
   frame on both sides, fill the gap by drawing a straight line between the
   two valid frames. Longer gaps stay missing (the hand really left).
"""

import numpy as np

from src.extract.keypoints import FRAME_DIM, LEFT_HAND_SLICE, POSE_SLICE, RIGHT_HAND_SLICE

# Order of parts everywhere in this project: 0 = pose, 1 = left hand, 2 = right hand
PART_SLICES = (POSE_SLICE, LEFT_HAND_SLICE, RIGHT_HAND_SLICE)
N_PARTS = len(PART_SLICES)


def part_presence(frames):
    """
    frames: (N, 159) raw keypoints  ->  (N, 3) bool, True = part was detected.
    A real detection never has every coordinate exactly 0, so "all zeros" = missing.
    """
    frames = np.asarray(frames)
    return np.stack([np.any(frames[:, s] != 0, axis=1) for s in PART_SLICES], axis=1)


def element_mask(presence):
    """(N, 3) part flags -> (N, 159) per-number flags (each part's flag copied to its slice)."""
    presence = np.asarray(presence, dtype=bool)
    mask = np.zeros(presence.shape[:-1] + (FRAME_DIM,), dtype=bool)
    for p, s in enumerate(PART_SLICES):
        mask[..., s] = presence[..., p:p + 1]
    return mask


def interpolate_gaps(frames, presence, t, max_gap_s=0.3):
    """
    Fill short gaps by linear interpolation in time.

    frames:    (N, 159)
    presence:  (N, 3) bool
    t:         (N,) timestamps in seconds
    max_gap_s: fill a gap only if the time between the valid frame before it
               and the valid frame after it is <= this. We use seconds, not
               frame counts, because frame rates differ between sources.

    Returns (filled_frames, filled_presence) — new arrays, inputs untouched.
    Gaps at the very start or end are never filled (no frame on one side).
    """
    frames = np.array(frames, dtype=np.float32, copy=True)
    presence = np.array(presence, dtype=bool, copy=True)
    t = np.asarray(t, dtype=np.float64)

    for p, s in enumerate(PART_SLICES):
        valid_idx = np.flatnonzero(presence[:, p])
        # Look at each pair of consecutive valid frames; a gap is between them.
        for a, b in zip(valid_idx[:-1], valid_idx[1:]):
            if b - a <= 1:
                continue  # neighbours, no gap
            if t[b] - t[a] > max_gap_s:
                continue  # gap too long: the part really disappeared
            for i in range(a + 1, b):
                w = (t[i] - t[a]) / (t[b] - t[a])  # 0 at a, 1 at b
                frames[i, s] = (1 - w) * frames[a, s] + w * frames[b, s]
                presence[i, p] = True

    return frames, presence
