"""
Live webcam demo: draws hand + upper-body landmarks and shows FPS.

Run (from the project root):
    python -m src.extract.webcam_demo                 # window, press q to quit
    python -m src.extract.webcam_demo --benchmark 10  # no window, 10 s, prints FPS

Important detail: MediaPipe gets the ORIGINAL (un-mirrored) frame, so its
"left hand" is the signer's real left hand. We only mirror the image we
DISPLAY, so it feels like looking in a mirror.
"""

import argparse
import time

import cv2
import mediapipe as mp
import numpy as np

from src.extract.camera import ThreadedCamera
from src.extract.keypoints import (
    FRAME_DIM, LEFT_HAND_SLICE, POSE_IDX, RIGHT_HAND_SLICE, extract_keypoints,
)

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

# Lines to draw between the upper-body pose points we keep (MediaPipe indices).
POSE_LINES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (9, 10), (2, 0), (5, 0)]


def draw_landmarks(frame_bgr, results):
    """Draw kept pose points + both hands onto the frame (in place)."""
    h, w = frame_bgr.shape[:2]

    if results.pose_landmarks:
        lm = results.pose_landmarks.landmark
        to_px = lambda i: (int(lm[i].x * w), int(lm[i].y * h))
        for a, b in POSE_LINES:
            cv2.line(frame_bgr, to_px(a), to_px(b), (200, 200, 200), 2)
        for i in POSE_IDX:
            cv2.circle(frame_bgr, to_px(i), 4, (255, 255, 255), -1)

    # Left hand = green, right hand = orange (signer's left/right).
    for hand, color in ((results.left_hand_landmarks, (0, 200, 0)),
                        (results.right_hand_landmarks, (0, 140, 255))):
        if hand:
            spec = mp_drawing.DrawingSpec(color=color, thickness=2, circle_radius=2)
            mp_drawing.draw_landmarks(frame_bgr, hand, mp_holistic.HAND_CONNECTIONS, spec, spec)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--complexity", type=int, default=1, choices=[0, 1, 2],
                        help="Pose model size: 0 = fastest, 2 = most accurate")
    parser.add_argument("--benchmark", type=float, default=0,
                        help="Run N seconds without a window and print average FPS")
    args = parser.parse_args()

    # Background-thread camera: see src/extract/camera.py for why.
    cam = ThreadedCamera(args.camera)
    frame_id = -1

    holistic = mp_holistic.Holistic(
        model_complexity=args.complexity,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    n_frames, n_hand_frames = 0, 0
    t_read_total, t_mp_total = 0.0, 0.0  # where the time goes: camera vs MediaPipe
    fps_smooth = 0.0
    t_start = time.perf_counter()
    t_prev = t_start

    try:
        while True:
            t0 = time.perf_counter()
            frame_id, frame = cam.read(frame_id)
            t1 = time.perf_counter()
            if frame is None:
                print("Camera returned no frame; stopping.")
                break

            # MediaPipe expects RGB; OpenCV gives BGR.
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False  # lets MediaPipe skip a copy
            results = holistic.process(rgb)
            t2 = time.perf_counter()
            t_read_total += t1 - t0
            t_mp_total += t2 - t1

            keypoints = extract_keypoints(results)
            assert keypoints.shape == (FRAME_DIM,)
            n_frames += 1
            if np.any(keypoints[LEFT_HAND_SLICE]) or np.any(keypoints[RIGHT_HAND_SLICE]):
                n_hand_frames += 1

            # Smoothed FPS (exponential moving average) so the number doesn't flicker.
            t_now = time.perf_counter()
            inst_fps = 1.0 / max(t_now - t_prev, 1e-6)
            fps_smooth = inst_fps if fps_smooth == 0 else 0.9 * fps_smooth + 0.1 * inst_fps
            t_prev = t_now

            if args.benchmark:
                if t_now - t_start >= args.benchmark:
                    break
                continue

            draw_landmarks(frame, results)
            display = cv2.flip(frame, 1)  # mirror ONLY for display
            cv2.putText(display, f"FPS: {fps_smooth:.1f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow("Saathi - live keypoints (q to quit)", display)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        elapsed = time.perf_counter() - t_start
        cam.release()
        holistic.close()
        cv2.destroyAllWindows()
        if n_frames:
            print(f"Frames: {n_frames}  Time: {elapsed:.1f}s  "
                  f"Average FPS: {n_frames / elapsed:.1f}  "
                  f"Frames with a hand: {n_hand_frames}/{n_frames}  "
                  f"(complexity={args.complexity})")
            # If camera wait is large, the camera is the bottleneck, not our code.
            print(f"Avg per frame: camera wait {1000 * t_read_total / n_frames:.1f} ms, "
                  f"MediaPipe {1000 * t_mp_total / n_frames:.1f} ms "
                  f"(MediaPipe alone could run at ~{n_frames / max(t_mp_total, 1e-6):.0f} FPS)")


if __name__ == "__main__":
    main()
