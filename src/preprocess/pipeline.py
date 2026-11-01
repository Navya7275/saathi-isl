"""
The full preprocessing pipeline: raw keypoints -> model input.

Two stages, so live use and offline use run EXACTLY the same code:

  Stage 1 — smooth (streaming, frame by frame, as frames arrive)
  Stage 2 — window_to_features (on a finished window of frames):
            presence -> fill short gaps -> normalize -> resample to T -> add masks

Offline (dataset clip): stage 1 over the whole clip, then stage 2.
Live (webcam):          stage 1 on each new frame, keep the last ~2 s in a
                        buffer, run stage 2 on that buffer.

Output per window: (T, 162) float32 = 159 normalized numbers + 3 presence flags.
"""

from dataclasses import dataclass, field

import numpy as np

from src.extract.keypoints import FRAME_DIM
from src.preprocess.masks import interpolate_gaps, part_presence
from src.preprocess.normalize import canonicalize_hands, hand_motion, mirror, normalize
from src.preprocess.resample import resample
from src.preprocess.smoothing import smooth_sequence

FEATURE_DIM = FRAME_DIM + 3  # 162


@dataclass
class PreprocessConfig:
    T: int = 30                       # frames per window (justified in docs/why.md)
    smoothing: str = "one_euro"       # "one_euro", "kalman", or "none"
    smoothing_params: dict = field(default_factory=dict)  # empty = filter defaults
    max_gap_s: float = 0.3            # fill missing-part gaps up to this long
    normalize: bool = True            # False = feed raw MediaPipe coords (ablation only)
    canonical_hand: bool = False      # True = mirror clips whose LEFT hand moves more (handedness)


def smooth(frames, t, cfg: PreprocessConfig):
    """Stage 1. (N, 159) raw -> (N, 159) smoothed (zeros where missing)."""
    if cfg.smoothing == "none":
        return np.asarray(frames, dtype=np.float32)
    return smooth_sequence(frames, t, method=cfg.smoothing, **cfg.smoothing_params)


def window_to_features(frames, t, width, height, cfg: PreprocessConfig, left_handed=False,
                       return_norm=False):
    """
    Stage 2. (N, 159) smoothed frames of one window -> (T, 162) model input.
    left_handed: mirror the window so a left-handed signer looks right-handed
                 (decided per USER by HandednessTracker, not per window).
    return_norm: also return the normalized window + presence (before mirroring),
                 which the HandednessTracker needs.
    Raises ValueError if the body was never detected (can't normalize).
    """
    presence = part_presence(frames)
    frames, presence = interpolate_gaps(frames, presence, t, cfg.max_gap_s)
    norm = normalize(frames, presence, width, height) if cfg.normalize else frames.astype(np.float32)
    raw_norm, raw_pres = norm, presence
    if left_handed and cfg.normalize:  # mirroring needs body-centred coordinates
        norm, presence = mirror(norm, presence)
    if cfg.canonical_hand and cfg.normalize:  # per-clip version (rejected, kept for the experiment)
        norm, presence, _ = canonicalize_hands(norm, presence)
    norm, presence = resample(norm, presence, t, cfg.T)
    features = np.concatenate([norm, presence.astype(np.float32)], axis=1)
    return (features, raw_norm, raw_pres) if return_norm else features


class HandednessTracker:
    """
    Decide once per USER whether they sign left-handed, from many signs.

    Per sign, "which hand moved more" is right only ~77% of the time (in
    two-handed signs the other hand moves too). Summed over ~10 different
    signs it's right ~99% of the time (docs/why.md). So we keep a running
    total of each hand's wrist travel, slowly forgetting old evidence, and
    switch to left-handed only when the left total is clearly bigger.

    update(norm, pres) with each normalized (un-mirrored) window; .left_handed
    says whether to mirror. A manual override (UI switch) beats the estimate.
    """

    def __init__(self, decay=0.99, margin=1.3, min_travel=5.0):
        self.decay = decay            # per update; old evidence fades slowly
        self.margin = margin          # left must exceed right by 30% to flip (and vice versa)
        self.min_travel = min_travel  # shoulder widths of total travel before deciding at all
        self.left = self.right = 0.0
        self.estimate = False         # start right-handed (the common case)
        self.override = None          # None = automatic, True/False = user's choice

    def update(self, norm, pres):
        l, r = hand_motion(norm, pres)
        self.left = self.decay * self.left + l
        self.right = self.decay * self.right + r
        if self.left + self.right >= self.min_travel:
            if self.left > self.margin * self.right:
                self.estimate = True
            elif self.right > self.margin * self.left:
                self.estimate = False

    def toggle(self):
        self.override = not self.left_handed

    @property
    def left_handed(self):
        return self.estimate if self.override is None else self.override


def preprocess_clip(clip, cfg: PreprocessConfig = PreprocessConfig()):
    """clip: dict from clipio.load_clip  ->  (T, 162) float32."""
    sm = smooth(clip["frames"], clip["t"], cfg)
    return window_to_features(sm, clip["t"], clip["width"], clip["height"], cfg)
