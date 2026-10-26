import numpy as np

from src.extract.keypoints import LEFT_HAND_SLICE, N_POSE
from src.preprocess.augment import AugmentConfig, augment, crop_and_warp_time, rotate_scale
from src.preprocess.normalize import L_SHOULDER, R_SHOULDER, normalize
from src.preprocess.resample import resample
from tests.test_normalize import H, W, fake_person_px, to_mediapipe


def clip(n=12):
    pres = np.ones((n, 3), bool)
    norm = normalize(to_mediapipe(fake_person_px(n)), pres, W, H)
    return norm, pres, np.arange(n) / 25.0


def test_rotation_keeps_distances_and_scale_scales_them():
    norm, _, _ = clip()
    pose = lambda x: x[:, :N_POSE * 3].reshape(len(x), N_POSE, 3)
    width = lambda x: np.linalg.norm(pose(x)[:, L_SHOULDER, :2] - pose(x)[:, R_SHOULDER, :2], axis=1)
    rotated = rotate_scale(norm, np.deg2rad(30), 1.0)
    assert np.allclose(width(rotated), width(norm), atol=1e-5)          # rotation: same size
    assert not np.allclose(rotated, norm)                               # ...but different numbers
    assert np.allclose(width(rotate_scale(norm, 0.0, 1.2)), 1.2 * width(norm), atol=1e-5)


def test_time_warp_is_monotonic_and_crop_inside_clip():
    rng = np.random.default_rng(0)
    t = np.arange(60) / 25.0
    for _ in range(50):
        new_t, start, end = crop_and_warp_time(t, 0.1, 0.2, rng)
        assert np.all(np.diff(new_t) > 0)                     # time never goes backwards
        assert new_t[0] == t[0] and np.isclose(new_t[-1], t[-1])
        assert t[0] <= start < end <= t[-1]


def test_augment_output_is_valid_and_resamples_to_T():
    rng = np.random.default_rng(1)
    norm, pres, t = clip(40)
    for _ in range(30):
        a_norm, a_pres, a_t, s, e = augment(norm, pres, t, AugmentConfig(), rng)
        assert a_norm.shape[1] == 159 and len(a_norm) == len(a_pres) == len(a_t) >= 4
        assert np.isfinite(a_norm).all()
        # Missing parts must stay exactly zero (noise is not added to them).
        assert np.all(a_norm[~a_pres[:, 1]][:, LEFT_HAND_SLICE] == 0)
        x, p = resample(a_norm, a_pres, a_t, 30, s, e)
        assert x.shape == (30, 159) and p.shape == (30, 3)


def test_augment_is_reproducible_with_same_seed():
    norm, pres, t = clip(40)
    a = augment(norm, pres, t, AugmentConfig(), np.random.default_rng(7))
    b = augment(norm, pres, t, AugmentConfig(), np.random.default_rng(7))
    assert all(np.array_equal(x, y) for x, y in zip(a[:3], b[:3]))
