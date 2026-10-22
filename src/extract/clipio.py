"""
Save / load one clip of keypoints as a .npz file (NumPy's zipped format).

What a clip file contains:
    frames : (N, 159) float32  RAW keypoints from extract_keypoints (no smoothing!)
    t      : (N,)     float64  timestamp of each frame in seconds (starts at 0)
    width, height : int        size of the source video/camera frame
    label  : str               the sign word, e.g. "water" ("" if unknown)
    signer : str               who signed it (needed for signer-independent splits)
    source : str               where it came from, e.g. "own" or "include"

Why raw? Smoothing/normalization settings will change while we tune them.
Keeping raw data means we never have to re-run MediaPipe on the videos.
Why timestamps? Real frame rates vary (webcam 15 FPS, videos 25-30 FPS, and
dropped frames), and the smoothing filter needs the real time between frames.
"""

import os

import numpy as np

from src.extract.keypoints import FRAME_DIM


def save_clip(path, frames, t, width, height, label="", signer="", source=""):
    frames = np.asarray(frames, dtype=np.float32)
    t = np.asarray(t, dtype=np.float64)
    assert frames.ndim == 2 and frames.shape[1] == FRAME_DIM, frames.shape
    assert t.shape == (frames.shape[0],), "need one timestamp per frame"

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    # Write to a temporary file first, then rename. If the program is killed
    # halfway, we never leave a half-written file that looks finished.
    # (The temp name must end in .npz, or NumPy adds the extension itself.)
    tmp = path[:-4] + ".tmp.npz"
    np.savez_compressed(
        tmp, frames=frames, t=t, width=int(width), height=int(height),
        label=str(label), signer=str(signer), source=str(source),
    )
    os.replace(tmp, path)


def load_clip(path):
    """Returns a plain dict with the same keys as save_clip's arguments."""
    with np.load(path) as z:
        return {
            "frames": z["frames"],
            "t": z["t"],
            "width": int(z["width"]),
            "height": int(z["height"]),
            "label": str(z["label"]),
            "signer": str(z["signer"]),
            "source": str(z["source"]),
        }
