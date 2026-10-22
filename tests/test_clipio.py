import os

import numpy as np

from src.extract.clipio import load_clip, save_clip
from src.extract.keypoints import FRAME_DIM


def test_save_load_roundtrip(tmp_path):
    frames = np.random.rand(40, FRAME_DIM).astype(np.float32)
    t = np.arange(40) / 15.0
    path = str(tmp_path / "water" / "me_001.npz")

    save_clip(path, frames, t, 640, 480, label="water", signer="me", source="own")
    clip = load_clip(path)

    assert np.array_equal(clip["frames"], frames)
    assert np.allclose(clip["t"], t)
    assert (clip["width"], clip["height"]) == (640, 480)
    assert (clip["label"], clip["signer"], clip["source"]) == ("water", "me", "own")
    # No leftover temp file
    assert os.listdir(tmp_path / "water") == ["me_001.npz"]
