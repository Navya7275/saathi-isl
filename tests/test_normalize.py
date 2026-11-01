"""
Normalization tests. The key acceptance tests: moving the person around the
frame (shift) or closer/further (scale) must NOT change the output.

We build fake people in PIXEL space, then convert to MediaPipe units
(x / W, y / H, z / W), exactly like MediaPipe would report them.
"""

import numpy as np
import pytest

from src.extract.keypoints import LEFT_HAND_SLICE, N_HAND, N_POSE, POSE_SLICE, RIGHT_HAND_SLICE
from src.preprocess.normalize import L_SHOULDER, R_SHOULDER, mirror, normalize
from src.preprocess.pipeline import FEATURE_DIM, PreprocessConfig, preprocess_clip

W, H = 640, 480


def fake_person_px(n=12, seed=0):
    """(n, 53, 3) pixel coords of a plausible upper body + two hands."""
    rng = np.random.default_rng(seed)
    pose = rng.uniform(200, 440, (n, N_POSE, 3))
    pose[:, :, 2] = rng.uniform(-50, 50, (n, N_POSE))
    # Shoulders clearly apart (person's left shoulder is on image right).
    pose[:, L_SHOULDER, :2] = [400, 300]
    pose[:, R_SHOULDER, :2] = [240, 300]
    pose[:, :, :2] += rng.normal(0, 1, (n, N_POSE, 2))  # a bit of jitter
    hands = rng.uniform(150, 450, (n, 2 * N_HAND, 3))
    hands[:, :, 2] = rng.uniform(-30, 30, (n, 2 * N_HAND))
    hands[:, [0, N_HAND], 2] = 0  # MediaPipe hand z is relative to the wrist
    return np.concatenate([pose, hands], axis=1)


def to_mediapipe(px, w=W, h=H):
    mp = px.copy()
    mp[..., 0] /= w
    mp[..., 1] /= h
    mp[..., 2] /= w
    return mp.reshape(len(px), -1).astype(np.float32)


ALL_PRESENT = np.ones((12, 3), bool)


def test_shift_invariance():
    px = fake_person_px()
    a = normalize(to_mediapipe(px), ALL_PRESENT, W, H)
    moved = px + np.array([-90.0, 55.0, 20.0])  # person moved left and down
    b = normalize(to_mediapipe(moved), ALL_PRESENT, W, H)
    assert np.allclose(a, b, atol=1e-4)


@pytest.mark.parametrize("s", [0.5, 1.7])
def test_scale_invariance(s):
    px = fake_person_px()
    a = normalize(to_mediapipe(px), ALL_PRESENT, W, H)
    c = np.array([320.0, 240.0, 0.0])
    zoomed = c + s * (px - c)  # person further away (0.5) or closer (1.7)
    b = normalize(to_mediapipe(zoomed), ALL_PRESENT, W, H)
    assert np.allclose(a, b, atol=1e-4)


def test_aspect_ratio_handled():
    # Same pixel positions reported from a 4:3 and a 16:9 camera -> same output.
    px = fake_person_px()
    a = normalize(to_mediapipe(px, 640, 480), ALL_PRESENT, 640, 480)
    b = normalize(to_mediapipe(px, 1280, 720), ALL_PRESENT, 1280, 720)
    assert np.allclose(a, b, atol=1e-4)


def test_shoulder_width_becomes_one():
    out = normalize(to_mediapipe(fake_person_px()), ALL_PRESENT, W, H)
    pose = out[:, POSE_SLICE].reshape(-1, N_POSE, 3)
    width = np.linalg.norm(pose[:, L_SHOULDER, :2] - pose[:, R_SHOULDER, :2], axis=1)
    assert np.allclose(np.median(width), 1.0, atol=0.02)


def test_missing_parts_zero_and_body_reference_from_other_frames():
    frames = to_mediapipe(fake_person_px())
    pres = ALL_PRESENT.copy()
    pres[3, 0] = False  # body missed in frame 3
    pres[5, 1] = False  # left hand missed in frame 5
    frames[3, POSE_SLICE] = 0
    frames[5, LEFT_HAND_SLICE] = 0
    out = normalize(frames, pres, W, H)
    assert np.all(out[3, POSE_SLICE] == 0)
    assert np.any(out[3, LEFT_HAND_SLICE] != 0)  # hands in frame 3 still normalized
    assert np.all(out[5, LEFT_HAND_SLICE] == 0)


def test_no_body_at_all_raises():
    frames = to_mediapipe(fake_person_px())
    pres = ALL_PRESENT.copy()
    pres[:, 0] = False
    with pytest.raises(ValueError):
        normalize(frames, pres, W, H)


def test_mirror_twice_is_identity_and_swaps_hands():
    pres = ALL_PRESENT.copy()
    pres[2, 1] = False
    frames = to_mediapipe(fake_person_px())
    frames[2, LEFT_HAND_SLICE] = 0
    x = normalize(frames, pres, W, H)

    m, mp = mirror(x, pres)
    assert not mp[2, 2] and mp[2, 1]  # left-hand flag moved to the right slot
    # Mirrored right hand = original left hand with x flipped.
    orig_left = x[:, LEFT_HAND_SLICE].reshape(-1, N_HAND, 3)
    new_right = m[:, RIGHT_HAND_SLICE].reshape(-1, N_HAND, 3)
    assert np.allclose(new_right[..., 0], -orig_left[..., 0])

    back, back_pres = mirror(m, mp)
    assert np.allclose(back, x) and np.array_equal(back_pres, pres)


def moving_hand_clip(moving="right", n=20):
    """Clip where one hand travels in an arc and the other stays still."""
    px = fake_person_px(n)
    px[:, N_POSE:] = px[0, N_POSE:]  # freeze both hands first
    off = N_POSE if moving == "left" else N_POSE + N_HAND
    arc = np.stack([60 * np.sin(np.linspace(0, 3, n)), -80 * np.sin(np.linspace(0, 3, n)), np.zeros(n)], 1)
    px[:, off:off + N_HAND] += arc[:, None, :]
    pres = np.ones((n, 3), bool)
    return normalize(to_mediapipe(px), pres, W, H), pres


def test_dominant_hand_detected():
    from src.preprocess.normalize import hand_motion
    x, p = moving_hand_clip("right")
    left, right = hand_motion(x, p)
    assert right > 10 * max(left, 1e-9)


def test_canonicalize_flips_only_left_handed_clips():
    from src.preprocess.normalize import canonicalize_hands
    right_clip, p = moving_hand_clip("right")
    out, _, flipped = canonicalize_hands(right_clip, p)
    assert not flipped and np.array_equal(out, right_clip)

    left_clip, p = moving_hand_clip("left")
    out, _, flipped = canonicalize_hands(left_clip, p)
    assert flipped


def test_clip_and_its_mirror_become_identical():
    # The whole point: a left-handed version of a sign ends up exactly like the right-handed one.
    from src.preprocess.normalize import canonicalize_hands
    x, p = moving_hand_clip("right")
    mx, mp_ = mirror(x, p)
    a = canonicalize_hands(x, p)
    b = canonicalize_hands(mx, mp_)
    assert np.allclose(a[0], b[0], atol=1e-6) and np.array_equal(a[1], b[1])


def test_handedness_tracker_flips_after_several_left_handed_signs():
    from src.preprocess.pipeline import HandednessTracker
    tr = HandednessTracker()
    right, p = moving_hand_clip("right")
    left, p2 = moving_hand_clip("left")
    for _ in range(5):
        tr.update(right, p)
    assert not tr.left_handed
    for _ in range(30):  # a left-handed user arrives; old evidence fades
        tr.update(left, p2)
    assert tr.left_handed
    tr.toggle()           # manual switch beats the estimate
    assert not tr.left_handed and tr.override is False


def test_preprocess_clip_shape():
    n = 45
    frames = to_mediapipe(fake_person_px(n))
    clip = {"frames": frames, "t": np.arange(n) / 25.0, "width": W, "height": H}
    out = preprocess_clip(clip, PreprocessConfig(T=30))
    assert out.shape == (30, FEATURE_DIM) == (30, 162)
    assert np.isfinite(out).all()
    assert np.all(out[:, -3:] == 1)  # all parts present
