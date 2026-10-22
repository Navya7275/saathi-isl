import numpy as np

from src.extract.keypoints import LEFT_HAND_SLICE, RIGHT_HAND_SLICE
from src.preprocess.masks import element_mask, interpolate_gaps, part_presence


def make_frames(n=10):
    frames = np.ones((n, 159), np.float32)
    t = np.arange(n) / 15.0
    return frames, t


def test_part_presence():
    frames, _ = make_frames()
    frames[3, LEFT_HAND_SLICE] = 0
    pres = part_presence(frames)
    assert pres.shape == (10, 3)
    assert not pres[3, 1] and pres[3, 0] and pres[3, 2]
    assert pres[[0, 1, 2, 4], 1].all()


def test_element_mask_matches_slices():
    pres = np.array([[True, False, True]])
    m = element_mask(pres)[0]
    assert m[:33].all() and not m[LEFT_HAND_SLICE].any() and m[RIGHT_HAND_SLICE].all()


def test_short_gap_filled_linearly():
    frames, t = make_frames()
    # value = frame index + 1 (not +0: an all-zero frame would count as "missing")
    frames[:, LEFT_HAND_SLICE] = np.arange(1, 11)[:, None]
    frames[4:6, LEFT_HAND_SLICE] = 0  # frames 4 and 5 missing
    filled, pres = interpolate_gaps(frames, part_presence(frames), t, max_gap_s=0.3)
    assert pres[:, 1].all()
    assert np.allclose(filled[4, LEFT_HAND_SLICE], 5) and np.allclose(filled[5, LEFT_HAND_SLICE], 6)


def test_long_gap_and_edges_not_filled():
    frames, t = make_frames(20)
    frames[5:15, LEFT_HAND_SLICE] = 0   # 10 frames = 0.73 s, too long
    frames[0:2, RIGHT_HAND_SLICE] = 0   # gap at the start: nothing before it
    filled, pres = interpolate_gaps(frames, part_presence(frames), t, max_gap_s=0.3)
    assert not pres[5:15, 1].any()
    assert np.all(filled[5:15, LEFT_HAND_SLICE] == 0)
    assert not pres[0:2, 2].any()
