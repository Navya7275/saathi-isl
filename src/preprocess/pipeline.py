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
from src.preprocess.normalize import normalize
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


def smooth(frames, t, cfg: PreprocessConfig):
    """Stage 1. (N, 159) raw -> (N, 159) smoothed (zeros where missing)."""
    if cfg.smoothing == "none":
        return np.asarray(frames, dtype=np.float32)
    return smooth_sequence(frames, t, method=cfg.smoothing, **cfg.smoothing_params)


def window_to_features(frames, t, width, height, cfg: PreprocessConfig):
    """
    Stage 2. (N, 159) smoothed frames of one window -> (T, 162) model input.
    Raises ValueError if the body was never detected (can't normalize).
    """
    presence = part_presence(frames)
    frames, presence = interpolate_gaps(frames, presence, t, cfg.max_gap_s)
    norm = normalize(frames, presence, width, height) if cfg.normalize else frames.astype(np.float32)
    norm, presence = resample(norm, presence, t, cfg.T)
    return np.concatenate([norm, presence.astype(np.float32)], axis=1)


def preprocess_clip(clip, cfg: PreprocessConfig = PreprocessConfig()):
    """clip: dict from clipio.load_clip  ->  (T, 162) float32."""
    sm = smooth(clip["frames"], clip["t"], cfg)
    return window_to_features(sm, clip["t"], clip["width"], clip["height"], cfg)
