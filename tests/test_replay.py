"""The replay script must draw something sensible without opening a window."""

import numpy as np

from src.extract.replay import normalized_to_points, render_frame
from tests.test_normalize import ALL_PRESENT, H, W, fake_person_px, to_mediapipe
from src.preprocess.normalize import normalize


def test_render_raw_frame_draws_pixels():
    frames = to_mediapipe(fake_person_px())
    img = render_frame(frames[0], W, H)
    assert img.shape == (H, W, 3)
    assert (img > 0).any()


def test_render_empty_frame_is_blank():
    img = render_frame(np.zeros(159, np.float32), W, H)
    assert not (img > 0).any()


def test_normalized_points_rebuild_fingers():
    frames = to_mediapipe(fake_person_px())
    norm = normalize(frames, ALL_PRESENT, W, H)
    pts = normalized_to_points(norm[0], 640, 480)
    assert pts.shape == (53, 2) and np.isfinite(pts).all()
