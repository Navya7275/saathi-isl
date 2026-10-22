import numpy as np

from src.extract.keypoints import LEFT_HAND_SLICE
from src.preprocess.resample import resample


def test_length_and_linear_motion_preserved():
    n = 50
    t = np.arange(n) / 25.0
    frames = np.tile(t[:, None], (1, 159)) + 1  # every number = t + 1 (linear in time)
    pres = np.ones((n, 3), bool)
    out, out_pres = resample(frames, pres, t, 30)
    assert out.shape == (30, 159) and out_pres.shape == (30, 3)
    assert np.allclose(out[:, 0], np.linspace(t[0], t[-1], 30) + 1, atol=1e-5)


def test_uses_time_not_index():
    # Frames 0, 1, 2 at times 0.0, 0.1, 1.0 (a big drop between 1 and 2).
    t = np.array([0.0, 0.1, 1.0])
    frames = np.tile(t[:, None], (1, 159)) + 1
    out, _ = resample(frames, np.ones((3, 3), bool), t, 3)
    assert np.allclose(out[1, 0], 1.5, atol=1e-5)  # middle sample = time 0.5 -> value 1.5


def test_missing_part_not_blended_with_zeros():
    t = np.arange(4) / 10.0
    frames = np.ones((4, 159))
    pres = np.ones((4, 3), bool)
    frames[2, LEFT_HAND_SLICE] = 0
    pres[2, 1] = False
    out, out_pres = resample(frames, pres, t, 7)
    # Wherever the left hand is marked present, its values are real (1), never a blend like 0.5.
    lh = out[:, LEFT_HAND_SLICE]
    assert np.all((lh[out_pres[:, 1]] == 1))
    assert np.all(lh[~out_pres[:, 1]] == 0)
