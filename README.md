# Saathi — ISL assistant for service counters

> **Work in progress.** Currently at Phase 1 (live keypoint extraction). No model is trained yet; no accuracy claims are made.

Saathi is a two-way communication assistant for places like a hospital front desk. A deaf visitor signs a small set of Indian Sign Language (ISL) words in front of a device on a stand; the app shows and speaks them. Staff speech is shown as text. Sign recognition runs fully in the browser.

MediaPipe is used only for keypoint extraction. Everything after it — normalization, smoothing, the attention model, segmentation and the browser pipeline — is written from scratch. See [`docs/why.md`](docs/why.md) for every design decision.

## Status

| Phase | State |
|---|---|
| 1. Live keypoints | ✅ done (FPS limited by webcam, see `docs/results.md`) |
| 2–8 | not started |

## Run it (Windows)

```bash
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m src.extract.webcam_demo        # live window, q to quit
.venv\Scripts\python -m pytest                         # tests
```

## Limitations

See [`docs/limitations.md`](docs/limitations.md).
