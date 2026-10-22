"""
Tests for extract_keypoints.

We build FAKE MediaPipe results (simple objects with .landmark lists) so we
control every number and can check exactly where it ends up in the vector.
"""

from types import SimpleNamespace

import numpy as np

from src.extract.keypoints import (
    FRAME_DIM, LEFT_HAND_SLICE, N_HAND, POSE_IDX, POSE_SLICE, RIGHT_HAND_SLICE,
    extract_keypoints,
)


def fake_landmarks(n, x_offset=0.0):
    """n fake points where point i has x = x_offset + i, y = 0.5, z = -0.1."""
    pts = [SimpleNamespace(x=x_offset + i, y=0.5, z=-0.1) for i in range(n)]
    return SimpleNamespace(landmark=pts)


def fake_results(pose=True, left=True, right=True):
    return SimpleNamespace(
        pose_landmarks=fake_landmarks(33) if pose else None,
        left_hand_landmarks=fake_landmarks(N_HAND, x_offset=100) if left else None,
        right_hand_landmarks=fake_landmarks(N_HAND, x_offset=200) if right else None,
    )


def test_shape_and_dtype_all_present():
    kp = extract_keypoints(fake_results())
    assert kp.shape == (FRAME_DIM,) == (159,)
    assert kp.dtype == np.float32


def test_shape_is_fixed_when_parts_missing():
    for pose in (True, False):
        for left in (True, False):
            for right in (True, False):
                kp = extract_keypoints(fake_results(pose, left, right))
                assert kp.shape == (FRAME_DIM,)


def test_missing_parts_are_zeros():
    kp = extract_keypoints(fake_results(pose=True, left=False, right=True))
    assert np.all(kp[LEFT_HAND_SLICE] == 0)
    assert np.any(kp[RIGHT_HAND_SLICE] != 0)
    assert np.any(kp[POSE_SLICE] != 0)


def test_only_kept_pose_points_in_order():
    # Fake pose point i has x = i, so the x values we read back are the indices.
    kp = extract_keypoints(fake_results())
    pose_x = kp[POSE_SLICE].reshape(-1, 3)[:, 0]
    assert pose_x.tolist() == POSE_IDX


def test_left_and_right_go_to_the_right_slots():
    kp = extract_keypoints(fake_results())
    left_x = kp[LEFT_HAND_SLICE].reshape(-1, 3)[:, 0]
    right_x = kp[RIGHT_HAND_SLICE].reshape(-1, 3)[:, 0]
    assert left_x.tolist() == [100 + i for i in range(N_HAND)]
    assert right_x.tolist() == [200 + i for i in range(N_HAND)]


def test_real_mediapipe_on_blank_image():
    # A black image has no person -> every part missing -> all zeros, same shape.
    import mediapipe as mp

    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    with mp.solutions.holistic.Holistic(static_image_mode=True) as holistic:
        kp = extract_keypoints(holistic.process(blank))
    assert kp.shape == (FRAME_DIM,)
    assert np.all(kp == 0)
