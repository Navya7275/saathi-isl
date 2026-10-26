# Results

All numbers are measured, dated, and labelled. Nothing here is estimated.

## Phase 1 — live keypoint extraction speed  (2026-10-22)

Setup: Windows 11 laptop, built-in webcam at 640×480, MediaPipe 0.10.14 Holistic on CPU, 10–15 s headless run (`python -m src.extract.webcam_demo --benchmark 15`).

| Version | Model complexity | Avg FPS | MediaPipe ms/frame | Note |
|---|---|---|---|---|
| Sequential read + process | 1 | 12.6–14.8 | ~62 | camera wait adds on top |
| Sequential read + process | 0 | 13.1 | ~35 | no hands in frame during run → optimistic |
| Raw camera only | — | 15.0 | — | camera reports 30 FPS, delivers 15 |
| **Threaded camera** | 1 | **14.8** | ~45 | at camera limit; MediaPipe alone ≈ 22 FPS |

Target was ≥ 15 FPS: **not strictly met (14.8)**, limited by the webcam's 15 FPS output, not by the pipeline. To re-check in brighter light.

## Phase 2 — smoothing on SYNTHETIC data  (2026-10-22)

Synthetic signals with known truth, 15 FPS, Gaussian noise std 0.004 in MediaPipe units (≈ 2.5 px; an assumption, not a measurement). Not real webcam data.

| Filter | Jitter left (×raw) | RMSE vs truth, slow sway (raw = 0.0039) | Error 0.2 s after a fast jump |
|---|---|---|---|
| One Euro (min_cutoff 1 Hz, beta 10) | 0.61 | 0.0095 | 0.000 |
| One Euro (min_cutoff 1 Hz, beta 0) | 0.33 | 0.0300 | 0.074 |
| Kalman (q = 1, r = 1.6e-5) | 0.65 | 0.0035 | 0.017 |

## INCLUDE subset — keypoint extraction quality  (2026-10-26)

10 words (`data/splits/vocab_10.txt`), 167 videos, all 1920×1080 at 25–26 FPS. MediaPipe 0.10.14 Holistic, complexity 1.

| Check | Result |
|---|---|
| Videos extracted | 167 / 167 (0 failures, 3.3 min with 4 workers) |
| Clips through full preprocessing | 167 / 167 |
| Body detected | 99.9% of frames (worst clip 93%) |
| ≥ 1 hand detected | 90.3% of frames (worst clip 36%) |
| Clip duration | min 1.60 s, median 2.44 s, max 3.80 s (41–96 frames) |
| Keypoints on disk | 5.5 MB (videos: 2.1 GB) |

| Word | Clips | ≥1 hand | Both hands | Median duration |
|---|---|---|---|---|
| bathroom | 14 | 87% | 58% | 2.6 s |
| doctor | 14 | 85% | 65% | 2.3 s |
| hello | 21 | 100% | 79% | 2.4 s |
| hospital | 20 | 86% | 55% | 2.6 s |
| medicine | 14 | 87% | 56% | 2.6 s |
| money | 14 | 94% | 63% | 2.2 s |
| patient | 14 | 94% | 64% | 2.7 s |
| sick | 21 | 87% | 72% | 2.4 s |
| thank_you | 21 | 85% | 76% | 2.4 s |
| today | 14 | 98% | 64% | 1.9 s |

## Phase 2 — smoothing on REAL webcam data

Pending: `python -m src.preprocess.jitter_test --record 10` (writes `docs/jitter.png`).
