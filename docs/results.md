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
