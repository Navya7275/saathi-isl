"""
One place that creates MediaPipe Holistic and runs it on a frame, so the
webcam demo, recorder and video extractor all use identical settings.
"""

import cv2
import mediapipe as mp

from src.extract.keypoints import extract_keypoints


def make_holistic(complexity=1, static_image_mode=False):
    """
    static_image_mode=False -> "video mode": MediaPipe tracks points from the
    previous frame (faster, steadier). That memory means you must create a
    NEW Holistic for every separate video, or tracking leaks between clips.
    """
    return mp.solutions.holistic.Holistic(
        model_complexity=complexity,
        static_image_mode=static_image_mode,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )


def detect(holistic, frame_bgr):
    """Run Holistic on one OpenCV (BGR, un-mirrored) frame -> (results, keypoints (159,))."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    rgb.flags.writeable = False  # lets MediaPipe skip a copy
    results = holistic.process(rgb)
    return results, extract_keypoints(results)
