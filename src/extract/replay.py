"""
Skeleton replay: play back a saved clip as a stick figure, to check data by eye.

Run (from the project root):
    python -m src.extract.replay data/keypoints/own/water/navya_2026....npz
    python -m src.extract.replay CLIP.npz --view compare     # raw (grey) vs smoothed (colour)
    python -m src.extract.replay CLIP.npz --view normalized  # what the model sees (before resampling)

Keys: q = quit, SPACE = pause.  The clip loops.
Drawn as the camera saw it (not mirrored): the signer's LEFT hand is green.
"""

import argparse

import cv2
import numpy as np

from src.extract.clipio import load_clip
from src.extract.keypoints import N_HAND, N_POSE, POSE_KEEP
from src.preprocess.masks import interpolate_gaps, part_presence
from src.preprocess.normalize import normalize
from src.preprocess.pipeline import PreprocessConfig, smooth

# Standard 21-point hand skeleton (MediaPipe numbering).
HAND_LINES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
              (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
              (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]
_N = list(POSE_KEEP.keys())
POSE_LINES = [(_N.index(a), _N.index(b)) for a, b in [
    ("left_shoulder", "right_shoulder"), ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"), ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"), ("mouth_left", "mouth_right"),
    ("left_eye", "nose"), ("right_eye", "nose")]]

LEFT_COLOR, RIGHT_COLOR, POSE_COLOR = (0, 200, 0), (0, 140, 255), (230, 230, 230)


def raw_to_points(frame159, width, height):
    """Raw MediaPipe frame -> (53, 2) pixel points."""
    p = frame159.reshape(-1, 3)[:, :2].astype(np.float64)
    return p * [width, height]


def normalized_to_points(norm159, canvas_w, canvas_h, unit=None):
    """
    Normalized frame (body units, origin = shoulder midpoint) -> (53, 2) canvas points.
    Rebuilds absolute finger positions from wrist + wrist-relative offsets.
    """
    unit = unit or canvas_w / 4  # 1 shoulder width = a quarter of the canvas
    x = norm159.reshape(-1, 3)[:, :2].astype(np.float64)
    pose = x[:N_POSE]
    hands = []
    for h in range(2):
        block = x[N_POSE + h * N_HAND: N_POSE + (h + 1) * N_HAND]
        wrist = block[0]
        hands.append(np.vstack([wrist, wrist + block[1:]]))
    pts = np.vstack([pose] + hands)
    return pts * unit + [canvas_w / 2, canvas_h * 0.45]


def draw_skeleton(img, pts, present, colors=(POSE_COLOR, LEFT_COLOR, RIGHT_COLOR), thick=2):
    """pts: (53, 2) pixel points; present: (3,) bool [pose, left, right]."""
    P = lambda i: (int(round(pts[i, 0])), int(round(pts[i, 1])))
    if present[0]:
        for a, b in POSE_LINES:
            cv2.line(img, P(a), P(b), colors[0], thick)
    for h in range(2):
        if present[1 + h]:
            off = N_POSE + h * N_HAND
            for a, b in HAND_LINES:
                cv2.line(img, P(off + a), P(off + b), colors[1 + h], thick)
    return img


def render_frame(frame159, width, height, present=None):
    """Draw one RAW frame on a black canvas of the original size. Returns a BGR image."""
    img = np.zeros((height, width, 3), np.uint8)
    if present is None:
        present = part_presence(frame159[None])[0]
    return draw_skeleton(img, raw_to_points(frame159, width, height), present)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--view", choices=["raw", "compare", "normalized"], default="raw")
    ap.add_argument("--speed", type=float, default=1.0)
    args = ap.parse_args()

    clip = load_clip(args.clip)
    frames, t, W, H = clip["frames"], clip["t"], clip["width"], clip["height"]
    pres = part_presence(frames)
    smoothed = smooth(frames, t, PreprocessConfig())
    if args.view == "normalized":
        filled, fpres = interpolate_gaps(smoothed, pres, t)
        norm = normalize(filled, fpres, W, H)

    print(f"{args.clip}: label='{clip['label']}' signer='{clip['signer']}' "
          f"{len(frames)} frames, {t[-1]:.2f}s, {W}x{H}, "
          f"hands present {np.mean(pres[:, 1] | pres[:, 2]):.0%}")

    i, paused = 0, False
    while True:
        if args.view == "raw":
            img = render_frame(frames[i], W, H, pres[i])
        elif args.view == "compare":
            img = np.zeros((H, W, 3), np.uint8)
            grey = ((90, 90, 90),) * 3
            draw_skeleton(img, raw_to_points(frames[i], W, H), pres[i], grey, 1)
            draw_skeleton(img, raw_to_points(smoothed[i], W, H), pres[i])
        else:
            img = np.zeros((480, 640, 3), np.uint8)
            draw_skeleton(img, normalized_to_points(norm[i], 640, 480), fpres[i])

        cv2.putText(img, f"{clip['label']}  {i + 1}/{len(frames)}  t={t[i]:.2f}s  [{args.view}]",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.imshow("Saathi replay (q quit, space pause)", img)

        dt = (t[i + 1] - t[i]) if i + 1 < len(t) else 0.5  # pause a bit at the end
        key = cv2.waitKey(max(1, int(1000 * dt / args.speed))) & 0xFF
        if key == ord("q"):
            break
        if key == ord(" "):
            paused = not paused
        if not paused:
            i = (i + 1) % len(frames)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
