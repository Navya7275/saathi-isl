import os

import cv2
import numpy as np
import pytest

from src.extract.clipio import load_clip
from src.extract.extract_videos import extract_one, find_videos, label_from_folder, output_path


@pytest.mark.parametrize("folder,label", [
    ("12. Water", "water"),
    ("3. Thank you", "thank_you"),
    ("Doctor", "doctor"),
    ("45) good morning", "good_morning"),
])
def test_label_from_folder(folder, label):
    assert label_from_folder(folder) == label


def test_output_path_mirrors_structure():
    out = output_path(os.path.join("in", "Health", "12. Water", "MVI_1.MOV"), "in", "out")
    assert out == os.path.join("out", "Health", "12. Water", "MVI_1.npz")


def test_extract_one_on_tiny_video(tmp_path):
    # Write a 12-frame black video (no person -> all-zero keypoints).
    vdir = tmp_path / "in" / "7. Water"
    vdir.mkdir(parents=True)
    vpath = str(vdir / "clip.mp4")
    writer = cv2.VideoWriter(vpath, cv2.VideoWriter_fourcc(*"mp4v"), 25, (320, 240))
    for _ in range(12):
        writer.write(np.zeros((240, 320, 3), np.uint8))
    writer.release()

    assert find_videos(str(tmp_path / "in")) == [vpath]
    out = output_path(vpath, str(tmp_path / "in"), str(tmp_path / "out"))
    n = extract_one(vpath, out)

    clip = load_clip(out)
    assert n == 12 and clip["frames"].shape == (12, 159)
    assert clip["label"] == "water" and (clip["width"], clip["height"]) == (320, 240)
    assert np.allclose(clip["t"], np.arange(12) / 25.0, atol=1e-3)
