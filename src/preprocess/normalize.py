"""
Normalization: make keypoints independent of WHERE the signer stands and HOW
FAR they are from the camera, so the model only sees the sign itself.

Steps (for one window/clip of frames):

1. Pixels. MediaPipe's x is a fraction of image WIDTH and y of HEIGHT, so on a
   640x480 frame "0.1 in x" (64 px) != "0.1 in y" (48 px). Converting to pixels
   (x*W, y*H, z*W) puts all axes in the same unit. MediaPipe's z uses roughly
   the same scale as x, hence z*W.

2. Body reference. center = midpoint of the shoulders, scale = shoulder width.
   We take the MEDIAN over all frames where the body was detected, instead of
   each frame's own shoulders: shoulders jitter too, and a per-frame reference
   would shake every point in that frame together. One reference per window
   also lets us normalize frames where the body was briefly missed.

3. Pose points: (p - center) / scale.

4. Each hand = 21 points -> 63 numbers:
   - wrist position in the body frame: (wrist - center) / scale  -> WHERE the hand is
     (its z is set to 0: hand z is relative to its own wrist, so the wrist's z is meaningless)
   - 20 finger points relative to the wrist: (p - wrist) / scale  -> hand SHAPE
   We divide fingers by shoulder width, not hand size, on purpose: when a
   hand turns sideways it looks narrower, and that orientation is part of a sign.

Missing parts stay all zeros; the presence mask (added as 3 extra features)
tells the model to ignore them.
"""

import numpy as np

from src.extract.keypoints import (
    FRAME_DIM, HAND_DIM, LEFT_HAND_SLICE, N_COORDS, N_HAND, N_POSE, POSE_KEEP, POSE_SLICE,
    RIGHT_HAND_SLICE,
)

# Positions of points inside OUR 11-point pose list (not MediaPipe's 33-point indices).
_POSE_NAMES = list(POSE_KEEP.keys())
L_SHOULDER = _POSE_NAMES.index("left_shoulder")
R_SHOULDER = _POSE_NAMES.index("right_shoulder")

# Pairs to swap when mirroring the body (left <-> right).
_MIRROR_PAIRS = [
    (_POSE_NAMES.index(f"left_{part}"), _POSE_NAMES.index(f"right_{part}"))
    for part in ("eye", "shoulder", "elbow", "wrist")
] + [(_POSE_NAMES.index("mouth_left"), _POSE_NAMES.index("mouth_right"))]


def to_pixels(frames, width, height):
    """(N, 159) MediaPipe units -> (N, 53, 3) pixel units (zeros stay zeros)."""
    pts = np.asarray(frames, dtype=np.float64).reshape(len(frames), -1, N_COORDS).copy()
    pts[..., 0] *= width
    pts[..., 1] *= height
    pts[..., 2] *= width
    return pts


def body_reference(pose_px, pose_present):
    """
    pose_px: (N, 11, 3), pose_present: (N,) bool.
    Returns (center (3,), scale float) as the median over frames with a body.
    Raises ValueError if no frame has a body (can't normalize).
    """
    if not np.any(pose_present):
        raise ValueError("no body detected in any frame; cannot normalize")
    ls = pose_px[pose_present, L_SHOULDER]
    rs = pose_px[pose_present, R_SHOULDER]
    center = np.median((ls + rs) / 2, axis=0)
    # Shoulder width in the image plane only (x, y): MediaPipe's z is too noisy.
    scale = float(np.median(np.linalg.norm((ls - rs)[:, :2], axis=1)))
    if scale < 1e-6:
        raise ValueError("shoulder width is ~0; cannot normalize")
    return center, scale


def normalize(frames, presence, width, height):
    """
    frames:   (N, 159) raw (or smoothed) MediaPipe keypoints
    presence: (N, 3) bool  [pose, left hand, right hand]
    returns:  (N, 159) float32 normalized, same layout (pose | left hand | right hand)
    """
    n = len(frames)
    pts = to_pixels(frames, width, height)          # (N, 53, 3)
    pose = pts[:, :N_POSE]                           # (N, 11, 3)
    hands = (pts[:, N_POSE:N_POSE + N_HAND], pts[:, N_POSE + N_HAND:])

    center, scale = body_reference(pose, presence[:, 0])

    out = np.zeros((n, FRAME_DIM), dtype=np.float32)

    pose_n = (pose - center) / scale
    out[:, POSE_SLICE] = np.where(presence[:, 0:1], pose_n.reshape(n, -1), 0)

    for h, (hand, slc) in enumerate(zip(hands, (LEFT_HAND_SLICE, RIGHT_HAND_SLICE))):
        wrist = hand[:, 0]                                    # (N, 3)
        wrist_n = (wrist - center) / scale
        wrist_n[:, 2] = 0.0                                   # see docstring
        fingers = (hand[:, 1:] - wrist[:, None]) / scale      # (N, 20, 3)
        feat = np.concatenate([wrist_n, fingers.reshape(n, -1)], axis=1)  # (N, 63)
        assert feat.shape[1] == HAND_DIM
        out[:, slc] = np.where(presence[:, 1 + h:2 + h], feat, 0)

    return out


def hand_motion(normalized, presence):
    """
    How much each hand MOVES in a clip: total distance its wrist travels
    (in shoulder widths), counting only steps where the hand is visible in
    both frames. The signing hand moves; a resting hand barely does.
    returns (left_travel, right_travel)
    """
    travel = []
    for h, slc in ((1, LEFT_HAND_SLICE), (2, RIGHT_HAND_SLICE)):
        wrist = np.asarray(normalized)[:, slc][:, :2]           # wrist x, y in the body frame
        both = presence[1:, h] & presence[:-1, h]                # consecutive visible frames
        steps = np.linalg.norm(np.diff(wrist, axis=0), axis=1)
        travel.append(float(steps[both].sum()))
    return travel[0], travel[1]


def canonicalize_hands(normalized, presence):
    """
    Handedness handling: make the DOMINANT (most moving) hand always the right one.

    If the left hand moved more than the right, mirror the whole clip, so a
    left-handed signer looks like a right-handed one. Training and live
    input both go through this, so the model only ever has to learn one
    orientation of each sign (mirroring as random augmentation cost ~19
    points; see docs/why.md).
    Ties (e.g. no hands, or both perfectly still) keep the clip as it is.
    returns (normalized, presence, was_mirrored)
    """
    left, right = hand_motion(normalized, presence)
    if left > right:
        m, p = mirror(normalized, presence)
        return m, p, True
    return normalized, presence, False


def mirror(normalized, presence):
    """
    Mirror a NORMALIZED sequence left <-> right, as if a left-handed signer
    did the sign right-handed (used for augmentation and handedness).

    Because normalized coords are centred on the body midline, mirroring is
    just x -> -x, plus swapping every left/right pair (eyes, mouth corners,
    shoulders, elbows, wrists, and the two hand slots).
    Mirroring twice gives back the original.
    """
    n = len(normalized)
    x = np.array(normalized, dtype=np.float32, copy=True)

    pose = x[:, POSE_SLICE].reshape(n, N_POSE, N_COORDS)
    left = x[:, LEFT_HAND_SLICE].reshape(n, N_HAND, N_COORDS)
    right = x[:, RIGHT_HAND_SLICE].reshape(n, N_HAND, N_COORDS)

    pose[..., 0] *= -1
    left[..., 0] *= -1
    right[..., 0] *= -1
    for a, b in _MIRROR_PAIRS:
        pose[:, [a, b]] = pose[:, [b, a]]

    out = np.concatenate([pose.reshape(n, -1), right.reshape(n, -1), left.reshape(n, -1)], axis=1)
    pres = np.asarray(presence)[:, [0, 2, 1]]  # swap left/right hand flags
    # Keep "missing = exactly 0" (avoid -0.0 surprises in equality checks).
    out[out == 0] = 0.0
    return out, pres
