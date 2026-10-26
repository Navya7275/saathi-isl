"""
Keypoint augmentation, written by hand.

With 10-15 training clips per word, a model can simply memorise them. Each
time a clip is used for training we change it a little, in ways that do NOT
change which sign it is, so the model has to learn the sign itself.

Works on a NORMALIZED clip BEFORE resampling to T:
    norm: (N, 159) in body units (origin = shoulder midpoint)
    pres: (N, 3) bool, t: (N,) seconds
Order: mirror -> rotate/scale -> noise -> drop frames / hands -> time crop + warp.
Resampling to T happens afterwards in the dataset.

Why these are safe (don't change the sign):
- mirror: a left-handed signer makes the mirror image of the same sign.
- rotation/scale: leaning, camera tilt, different body proportions.
- time crop/warp: signing slightly faster/slower, clip cut a bit early/late.
- frame/hand drop: lower frame rates and MediaPipe misses, as seen live.
"""

from dataclasses import dataclass

import numpy as np

from src.extract.keypoints import FRAME_DIM, LEFT_HAND_SLICE, RIGHT_HAND_SLICE
from src.preprocess.normalize import mirror


@dataclass
class AugmentConfig:
    p_mirror: float = 0.5
    max_rotate_deg: float = 15.0
    scale_range: tuple = (0.9, 1.1)
    noise_std: float = 0.01          # body units (1 = shoulder width)
    p_frame_drop: float = 0.15       # each frame dropped with this probability
    p_hand_dropout: float = 0.3      # chance of hiding one hand for a short span
    max_crop_frac: float = 0.1       # cut up to 10% off each end
    max_warp: float = 0.2            # how uneven the speed change can be


def rotate_scale(norm, angle_rad, scale):
    """
    Rotate every (x, y) pair by the same angle and multiply by scale.
    All our numbers are vectors (pose: from body centre; wrist: from body
    centre; fingers: from the wrist), so rotating each vector the same way
    rotates the whole skeleton. z is left alone (in-plane rotation only).
    """
    out = norm.reshape(len(norm), -1, 3).copy()
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    x, y = out[..., 0].copy(), out[..., 1].copy()
    out[..., 0] = scale * (c * x - s * y)
    out[..., 1] = scale * (s * x + c * y)
    return out.reshape(len(norm), FRAME_DIM)


def drop_frames(norm, pres, t, p, rng):
    """Remove random frames (always keep first and last, and at least 4)."""
    keep = rng.random(len(t)) >= p
    keep[0] = keep[-1] = True
    if keep.sum() < 4:
        return norm, pres, t
    return norm[keep], pres[keep], t[keep]


def hand_dropout(norm, pres, rng, max_frac=0.25):
    """Hide one hand for a random span (up to 25% of the clip), like a MediaPipe miss."""
    n = len(norm)
    h = rng.integers(1, 3)  # 1 = left, 2 = right
    length = rng.integers(1, max(2, int(max_frac * n)))
    start = rng.integers(0, max(1, n - length))
    norm, pres = norm.copy(), pres.copy()
    slc = LEFT_HAND_SLICE if h == 1 else RIGHT_HAND_SLICE
    norm[start:start + length, slc] = 0
    pres[start:start + length, h] = False
    return norm, pres


def crop_and_warp_time(t, max_crop, max_warp, rng):
    """
    Return new timestamps for the same frames:
    1. crop: pretend the clip starts a bit later / ends a bit earlier (we only
       move the start/end times we resample between, frames are untouched),
    2. warp: bend time with a smooth monotonic curve so one part of the sign
       plays faster and another slower.
    Returns (new_t, t_start, t_end) for resampling.
    """
    t0, t1 = t[0], t[-1]
    dur = max(t1 - t0, 1e-6)
    start = t0 + rng.uniform(0, max_crop) * dur
    end = t1 - rng.uniform(0, max_crop) * dur
    # Warp: map u in [0,1] -> u + a*u*(1-u), with |a| < 1 so it stays increasing.
    a = rng.uniform(-max_warp, max_warp) * 4  # a*u*(1-u) peaks at a/4
    a = np.clip(a, -0.95, 0.95)
    u = (t - t0) / dur
    new_t = t0 + (u + a * u * (1 - u)) * dur
    return new_t, start, end


def augment(norm, pres, t, cfg: AugmentConfig, rng):
    """Apply all augmentations. Returns (norm, pres, t, t_start, t_end)."""
    norm = np.array(norm, dtype=np.float32)
    pres = np.array(pres, dtype=bool)
    t = np.array(t, dtype=np.float64)

    if rng.random() < cfg.p_mirror:
        norm, pres = mirror(norm, pres)

    angle = np.deg2rad(rng.uniform(-cfg.max_rotate_deg, cfg.max_rotate_deg))
    norm = rotate_scale(norm, angle, rng.uniform(*cfg.scale_range))

    if cfg.noise_std > 0:
        from src.preprocess.masks import element_mask
        noise = rng.normal(0, cfg.noise_std, norm.shape).astype(np.float32)
        norm = np.where(element_mask(pres), norm + noise, 0).astype(np.float32)

    norm, pres, t = drop_frames(norm, pres, t, cfg.p_frame_drop, rng)
    if rng.random() < cfg.p_hand_dropout:
        norm, pres = hand_dropout(norm, pres, rng)

    t, start, end = crop_and_warp_time(t, cfg.max_crop_frac, cfg.max_warp, rng)
    return norm, pres, t, start, end
