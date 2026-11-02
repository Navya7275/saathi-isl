# Saathi — ISL assistant for service counters

> **Work in progress.** Phases 1–4 (isolated sign recognition) are done; continuous signing, the speech side and the browser app are not built yet. Live webcam accuracy has not been measured.

Saathi is a two-way communication assistant for places like a hospital front desk. A deaf visitor signs a small set of Indian Sign Language (ISL) words in front of a device on a stand; the app shows and speaks them. Staff speech is shown as text. Sign recognition runs fully in the browser.

MediaPipe is used only for keypoint extraction. Everything after it — normalization, smoothing, the attention model, segmentation and the browser pipeline — is written from scratch. See [`docs/why.md`](docs/why.md) for every design decision.

## Status

| Phase | State |
|---|---|
| 1. Live keypoints | ✅ done (FPS limited by webcam, see `docs/results.md`) |
| 2. Smoothing, normalization, recorder | 🚧 code + tests done; real-webcam jitter measurement pending |
| 3. Hand-written Transformer + baselines | ✅ 10 words: 89% on held-out recording sessions; live webcam test pending |
| 4. Scale up + honest evaluation | ✅ 29 words, both models tuned the same way: **GRU 84%, hand-written Transformer 83% on held-out recording sessions** (a near-tie; LSTM 72% untuned). Live demo uses the GRU. |
| 5+ | not started |

Results and how they were measured: [`docs/results.md`](docs/results.md). INCLUDE's official split gives ~95% because its test clips are repeats from training sessions; the held-out-session number is the honest one. Known weak spots (I ↔ you, good morning ↔ good; "office" was dropped because it looks like "good") and other limitations: [`docs/limitations.md`](docs/limitations.md).

## Run it (Windows)

```bash
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m src.extract.webcam_demo        # live window, q to quit
.venv\Scripts\python -m pytest                         # tests

# Data tools
.venv\Scripts\python -m src.extract.recorder --label water --signer me     # record own clips
.venv\Scripts\python -m src.extract.extract_videos --input data/raw/include --output data/keypoints/include
.venv\Scripts\python -m src.extract.replay CLIP.npz --view compare        # raw vs smoothed skeleton
.venv\Scripts\python -m src.preprocess.jitter_test --record 10            # measure webcam jitter

# Model
.venv\Scripts\python -m src.extract.download_include --vocab data/splits/vocab_10.txt   # only the videos needed
.venv\Scripts\python -m src.train.train                                   # train (src/train/config.yaml)
.venv\Scripts\python -m src.train.compare --split sessions                # Transformer vs GRU vs LSTM
.venv\Scripts\python -m src.train.tune --model gru                        # fair tuning (per-fold, validation only)
.venv\Scripts\python -m src.realtime.live_predict                         # live webcam prediction
```

## Data

Trained on a subset of **INCLUDE** (Sridhar et al., "INCLUDE: A Large Scale Dataset for Indian Sign Language Recognition", ACM Multimedia 2020), CC BY 4.0, signed by students of St. Louis School for the Deaf, Chennai: https://zenodo.org/records/4010759

## Limitations

See [`docs/limitations.md`](docs/limitations.md).
