# Why — decision log

Every non-trivial decision, with alternatives and evidence. Format from `SAATHI_BUILD.md` §9.

---

## Scope: fixed-camera counter assistant, not a handheld ISL translator  (Phase 0, 2026-10-22)
- Decision: Build a communication assistant for service counters (hospital front desk first). Device on a stand faces the deaf visitor. Two-way: sign → speech, speech → text, plus type → speech fallback.
- Alternatives considered: (a) handheld phone app for the deaf person; (b) "ISL translator" framing.
- Why: (a) Many ISL signs need both hands, and a handheld front camera at arm's length sees mostly the face, not the signing space. (b) 30–50 signs is not a language; calling it a translator would be a false claim. Typing already works for many deaf users, so signing is offered as an extra input, not a replacement.
- Evidence / result: Reasoning only so far. Not validated with deaf users (no access); see `limitations.md`.

## Data: public datasets by default, own recordings only as a fallback  (Phase 0, 2026-10-22)
- Decision: INCLUDE for isolated words; ISL-CSLTR for continuous sentences if its vocabulary overlaps ours; few-shot "new signs" = INCLUDE words held out of training.
- Alternatives considered: recording 20+ samples per word from me and friends.
- Why: Saves time, gives many signers (needed for a fair signer-independent split), and INCLUDE signers are more fluent than us. Risk: domain gap between dataset videos and my live webcam. If the live demo is much worse than test accuracy, record ~10 clips/word as a fix.
- Evidence / result: TBD in Phase 3 (live vs test accuracy).

## Q1. Why keypoints instead of raw video frames?  (Phase 1, 2026-10-22)
- Decision: The model sees 159 numbers per frame (body + hand landmark coordinates), not pixels.
- Alternatives considered: a CNN/video model (e.g. 3D-CNN) on raw frames.
- Why:
  - **Size:** one 640×480 RGB frame = 921,600 numbers; our frame = 159. A small Transformer on 159-dim input trains in minutes on an RTX 4060 and runs in a browser.
  - **Less irrelevant information:** pixels include background, clothes, skin tone, lighting. Keypoints drop all of that, so the model can't overfit to "signer wore a red shirt".
  - **Privacy:** we can store and share keypoints without storing anyone's face video.
  - Trade-off: we lose facial expression and fine finger texture detail. Some ISL signs depend on expression → listed as a limitation.
- Evidence / result: 159-dim vector, shape-tested in `tests/test_keypoints.py`.

## Q2. Why MediaPipe is reused but the model is not  (Phase 1, 2026-10-22)
- Decision: Use MediaPipe Holistic for landmarks; write everything after it myself.
- Alternatives considered: train my own hand/pose detector; use a pre-made sign classifier.
- Why: Landmark detection is a solved, general problem trained on millions of labelled images I don't have. Rebuilding it teaches nothing new and would be worse. The sign-specific parts (normalization, smoothing, the sequence model, segmentation) are where the project's actual problems are, so those are mine.
- Evidence / result: —

## MediaPipe version: 0.10.14 with the legacy Holistic API, on Python 3.11  (Phase 1, 2026-10-22)
- Decision: `mediapipe==0.10.14`, `mp.solutions.holistic`, Python 3.11 venv, `numpy==1.26.4`.
- Alternatives considered: newest MediaPipe with the Tasks API (separate HandLandmarker + PoseLandmarker).
- Why: Holistic gives pose + both hands in one call and assigns left/right hand using the body, which is more reliable than guessing handedness from the hand alone. Newer releases dropped the legacy `solutions` API, so the version is pinned. 0.10.14 is built against NumPy 1.x. It installs `opencv-contrib-python` itself, so we don't also install `opencv-python` (both provide `cv2` and overwrite each other).
- Risk: the browser (Phase 7) uses the Tasks API — landmark indices are the same (33 pose, 21 hand) but handedness logic differs → must be checked in the Python/JS parity test.
- Evidence / result: imports verified together; tests pass.

## Q3. Which pose points were kept and why  (Phase 1, 2026-10-22)
- Decision: 11 of 33 pose points: nose (0), eyes (2, 5), mouth corners (9, 10), shoulders (11, 12), elbows (13, 14), wrists (15, 16).
- Alternatives considered: all 33 points; only shoulders.
- Why: Legs and hips are usually out of frame at a counter and say nothing about signs. Shoulders give a body reference for normalization (Phase 2). Elbows/wrists show arm movement. Eyes/nose/mouth matter because *where* the hand is relative to the face changes meaning in ISL (e.g. signs near the mouth vs the forehead). Hands themselves come from the separate 21-point hand models, which are far more detailed than pose wrists.
- Evidence / result: frame = 11×3 + 21×3 + 21×3 = 159 values.

## Missing parts are zero-filled; the signer's left/right is preserved  (Phase 1, 2026-10-22)
- Decision: A hand or body MediaPipe didn't detect → its slot is all zeros. MediaPipe always gets the un-mirrored frame; we mirror only the displayed image.
- Alternatives considered: variable-length vectors; NaN for missing; mirroring before detection (common in tutorials).
- Why: The model needs a fixed shape. NaN breaks math. Zeros are ambiguous on their own (0 is a valid coordinate), so Phase 2 adds explicit presence masks. Mirroring before detection would swap left and right hands, and in signing the dominant hand matters.
- Evidence / result: `test_left_and_right_go_to_the_right_slots`, `test_missing_parts_are_zeros`.

## Threaded camera reading  (Phase 1, 2026-10-22)
- Decision: A background thread reads the camera and keeps only the newest frame.
- Alternatives considered: read → process → read in one loop; lighter pose model (complexity 0).
- Why: In one loop, camera wait and MediaPipe time add up. With a thread they overlap, so FPS ≈ min(camera FPS, MediaPipe FPS). Dropping stale frames is fine for live use: the newest frame matters most.
- Evidence / result (laptop, RTX 4060 machine, CPU inference, 640×480, complexity 1):
  - sequential loop: 12.6–14.8 FPS (MediaPipe ~62 ms/frame + camera wait)
  - raw camera alone: **15.0 FPS** (reports 30, delivers 15; MJPG mode didn't help)
  - threaded: **14.8 FPS**, MediaPipe ~45 ms/frame → capable of ~22 FPS
  - Conclusion: the bottleneck is now the webcam, not our code. Probably low light → long exposure (untested guess).
