"""
Turn one MediaPipe Holistic result into one fixed-size NumPy vector.

Why a fixed size? The model later needs every frame to look the same
(same length, same meaning at each position), even when a hand is missing.

Layout of the per-frame vector (FRAME_DIM = 159 floats):

    [ pose (11 points) | left hand (21 points) | right hand (21 points) ]
      each point = (x, y, z)  ->  (11 + 21 + 21) * 3 = 159

- x, y are in [0, 1], relative to image width/height (MediaPipe's format).
- z is MediaPipe's rough depth (pose: relative to hips, hand: relative to wrist).
- A part that MediaPipe did not detect is filled with zeros.
  Phase 2 turns "all zeros" into an explicit presence mask.

"Left" and "right" mean the SIGNER's left/right hand, which is what
Holistic reports as long as we feed it the un-mirrored camera frame.
"""

import numpy as np

# MediaPipe Pose has 33 points. We keep only the upper-body ones that matter
# for signing: face reference points (where a hand is relative to the face
# changes meaning in ISL) plus shoulders, elbows and wrists.
# Index numbers come from MediaPipe's pose landmark map.
POSE_KEEP = {
    "nose": 0,
    "left_eye": 2,
    "right_eye": 5,
    "mouth_left": 9,
    "mouth_right": 10,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
}
POSE_IDX = list(POSE_KEEP.values())

N_POSE = len(POSE_IDX)  # 11
N_HAND = 21             # MediaPipe hand model always gives 21 points
N_COORDS = 3            # x, y, z

POSE_DIM = N_POSE * N_COORDS   # 33
HAND_DIM = N_HAND * N_COORDS   # 63
FRAME_DIM = POSE_DIM + 2 * HAND_DIM  # 159

# Slices so later code never hard-codes numbers like 33:96.
POSE_SLICE = slice(0, POSE_DIM)
LEFT_HAND_SLICE = slice(POSE_DIM, POSE_DIM + HAND_DIM)
RIGHT_HAND_SLICE = slice(POSE_DIM + HAND_DIM, FRAME_DIM)


def _landmarks_to_array(landmark_list, keep_idx=None, n_expected=None):
    """
    Convert a MediaPipe landmark list into a flat (n * 3,) float32 array.

    landmark_list: MediaPipe NormalizedLandmarkList, or None if not detected.
    keep_idx:      which landmark indices to keep (None = keep all).
    n_expected:    how many points we expect; used for the zero-fill size.
    """
    n = len(keep_idx) if keep_idx is not None else n_expected
    if landmark_list is None:
        return np.zeros(n * N_COORDS, dtype=np.float32)

    points = landmark_list.landmark
    if keep_idx is not None:
        points = [points[i] for i in keep_idx]

    arr = np.array([[p.x, p.y, p.z] for p in points], dtype=np.float32)
    assert arr.shape == (n, N_COORDS), f"expected {n} points, got {arr.shape[0]}"
    return arr.reshape(-1)


def extract_keypoints(results) -> np.ndarray:
    """
    results: output of mediapipe.solutions.holistic.Holistic().process(rgb_frame)
    returns: np.ndarray of shape (FRAME_DIM,) = (159,), dtype float32
    """
    pose = _landmarks_to_array(results.pose_landmarks, keep_idx=POSE_IDX)
    left = _landmarks_to_array(results.left_hand_landmarks, n_expected=N_HAND)
    right = _landmarks_to_array(results.right_hand_landmarks, n_expected=N_HAND)

    frame = np.concatenate([pose, left, right])
    assert frame.shape == (FRAME_DIM,)
    return frame
