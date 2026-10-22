"""
Smoothing tests on synthetic signals where we KNOW the true value.
That lets us check "closer to the truth", not just "flatter".
"""

import numpy as np
import pytest

from src.preprocess.smoothing import KalmanFilterCV, OneEuroFilter, jitter_score, smooth_sequence

FPS = 15.0
NOISE = 0.004  # ~2.5 px at 640 wide: roughly MediaPipe-sized jitter (assumed, not measured)


def run(filt, xs, t, valid=None):
    out = []
    for i in range(len(xs)):
        v = None if valid is None else np.array([valid[i]])
        out.append(filt(np.array([xs[i]]), t[i], v)[0])
    return np.array(out)


@pytest.fixture
def slow_motion():
    rng = np.random.default_rng(0)
    t = np.arange(0, 10, 1 / FPS)
    truth = 0.5 + 0.1 * np.sin(2 * np.pi * 0.5 * t)  # slow hand sway
    noisy = truth + rng.normal(0, NOISE, t.shape)
    return t, truth, noisy


FILTERS = [lambda: OneEuroFilter(1), lambda: KalmanFilterCV(1)]


@pytest.mark.parametrize("make", FILTERS)
def test_smoothing_reduces_jitter_while_moving(make, slow_motion):
    # Note: we do NOT assert "closer to the truth" here. On smooth motion the
    # One Euro filter lags slightly, and that lag can cost more than the noise
    # it removes (measured on this data; see docs/why.md). That trade-off is a
    # finding to report, not a bug to hide by tuning on synthetic data.
    t, truth, noisy = slow_motion
    out = run(make(), noisy, t)
    skip = 5  # let the filter settle
    assert jitter_score(out[skip:]) < 0.7 * jitter_score(noisy[skip:])


def still_hand():
    rng = np.random.default_rng(1)
    t = np.arange(0, 5, 1 / FPS)
    return t, 0.5, 0.5 + rng.normal(0, NOISE, t.shape)


@pytest.mark.parametrize("make", FILTERS)
def test_still_hand_closer_to_truth(make):
    t, truth, noisy = still_hand()
    out = run(make(), noisy, t)
    assert np.mean(np.abs(out[10:] - truth)) < np.mean(np.abs(noisy[10:] - truth))


def test_one_euro_heavily_smooths_still_hand():
    # One Euro's key property: low cutoff when still -> heavy smoothing.
    # A Kalman filter with one fixed q can't do this AND follow fast motion;
    # with q tuned for motion it only removes ~15% of still-hand noise.
    t, _, noisy = still_hand()
    out = run(OneEuroFilter(1), noisy, t)
    assert np.std(out[10:]) < 0.5 * np.std(noisy[10:])


def test_beta_reduces_lag_on_fast_movement():
    # A fast jump (hand moves quickly). Adaptive filter (beta > 0) should
    # catch up faster than a plain low-pass filter (beta = 0).
    t = np.arange(0, 2, 1 / FPS)
    step = np.where(t < 1.0, 0.3, 0.6)
    plain = run(OneEuroFilter(1, beta=0.0), step, t)
    adaptive = run(OneEuroFilter(1, beta=10.0), step, t)
    i = np.searchsorted(t, 1.2)  # 0.2 s after the jump
    assert abs(adaptive[i] - 0.6) < abs(plain[i] - 0.6)


def test_missing_outputs_zero_and_short_gap_keeps_state():
    t = np.arange(0, 1, 1 / FPS)
    xs = np.full(t.shape, 0.5)
    xs[8] = 0.7  # value right after a 1-frame gap
    valid = np.ones(t.shape, bool)
    valid[7] = False  # 1 frame missing (~0.07 s, below reset_after_s)
    out = run(OneEuroFilter(1), xs, t, valid)
    assert out[7] == 0.0
    # State was kept, so frame 8 is smoothed (between 0.5 and 0.7), not a raw restart.
    assert 0.5 < out[8] < 0.7


def test_long_gap_resets_filter():
    t = np.arange(0, 2, 1 / FPS)
    xs = np.where(t < 1.0, 0.2, 0.8)
    valid = ~((t > 0.4) & (t < 1.0))  # gone for ~0.6 s > reset_after_s
    out = run(OneEuroFilter(1), xs, t, valid)
    first_back = np.flatnonzero(t >= 1.0)[0]
    assert out[first_back] == pytest.approx(0.8)  # fresh start, no drag from 0.2


def test_smooth_sequence_shape_and_missing_parts():
    rng = np.random.default_rng(2)
    frames = rng.random((20, 159)).astype(np.float32)
    frames[5:8, 33:96] = 0  # left hand missing
    t = np.arange(20) / FPS
    for method in ("one_euro", "kalman"):
        out = smooth_sequence(frames, t, method=method)
        assert out.shape == (20, 159)
        assert np.all(out[5:8, 33:96] == 0)
