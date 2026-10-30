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

## Phase 3 — 10-word isolated sign recognition  (2026-10-26)

Data: INCLUDE, 10 words (`data/splits/vocab_10.txt`), 167 clips. Features: (30 frames × 162), One Euro smoothing, augmentation on. Models: `src/train/config.yaml` (d_model 64, 2 layers / 2 RNN layers). Training: AdamW lr 1e-3, label smoothing 0.1, cosine schedule, early stopping on val loss (patience 60). RTX 4060, ~30 s per run.

### Held-out recording sessions — the meaningful number

4-fold cross-validation where whole recording sessions (runs of consecutive camera file numbers = one person, one sitting) are held out (`src/train/session_split.py`). Stricter than the official split, but **not guaranteed signer-independent**: INCLUDE has no signer IDs, and one person may have recorded several sessions.

| Model | Test accuracy (mean ± std over 4 folds) | Macro-F1 | Pooled correct | Params | CPU latency / window |
|---|---|---|---|---|---|
| **Transformer (hand-written)** | **0.891 ± 0.051** | **0.894 ± 0.049** | 149 / 167 | 78,154 | 0.69 ms |
| GRU (bidirectional) | 0.881 ± 0.089 | 0.862 ± 0.102 | 148 / 167 | 48,842 | 2.12 ms |
| LSTM (bidirectional) | 0.745 ± 0.025 | 0.707 ± 0.037 | 124 / 167 | 61,386 | 0.49 ms |

- Transformer vs GRU: **one clip apart — a tie within noise**. Transformer is more consistent across folds and ~3× faster on CPU.
- Both beat the LSTM clearly; the LSTM over-predicts "hello" (today → hello 9/14).
- Per-fold test sets are 33–53 clips; one clip ≈ 2–3%.

Per-word recall (Transformer, pooled): hello 100%, money 100%, today 100%, hospital 95%, doctor 93%, bathroom 86%, medicine 86%, sick 81%, thank you 81%, patient 71%.

Most confused pairs (Transformer, true → predicted): thank you ↔ sick (3 each way), patient → medicine (3), medicine → doctor (2). Confusion matrix: `docs/confusion_transformer_sessions.png`.

### Ablations — what each preprocessing step is worth  (2026-10-30)

Transformer, same 10 words, same 4 held-out-session folds, one change at a time. Mirroring/rotation augmentation only makes sense in body-centred coordinates, so "no normalization" is compared against "normalization without augmentation" (the only difference between those two rows is normalization).

| Variant | Test accuracy (mean ± std, 4 folds) | Macro-F1 | Change vs full |
|---|---|---|---|
| Full (normalize + One Euro + augmentation) | 0.891 ± 0.051 | 0.894 ± 0.049 | — |
| No augmentation | 0.909 ± 0.038 | 0.909 ± 0.044 | +1.8 (within noise) |
| **No normalization**, no augmentation | **0.468 ± 0.136** | **0.356 ± 0.147** | **−44 vs no-aug row** |
| No smoothing | 0.889 ± 0.052 | 0.889 ± 0.039 | −0.2 (within noise) |
| Kalman instead of One Euro | 0.864 ± 0.049 | 0.854 ± 0.060 | −2.7 (within noise) |

- Normalization is the only step with a large, clear effect.
- Augmentation and smoothing show no measurable gain on these 10 words. INCLUDE videos are steady 1080p recordings, so jitter is low; a webcam may differ (jitter test pending).

### INCLUDE official split — optimistic, reported for comparison only

Official train/val/test lists (122 / 13 / 32 clips), 3 seeds each. Test clips are mostly repeats from the same recording session as training clips, so this measures "same person, same sitting".

| Model | Test accuracy (mean ± std, 3 seeds) | Macro-F1 |
|---|---|---|
| Transformer | 1.000 ± 0.000 | 1.000 ± 0.000 |
| GRU | 1.000 ± 0.000 | 1.000 ± 0.000 |
| LSTM | 0.990 ± 0.015 | 0.990 ± 0.015 |

The gap (≈100% → ≈89%) is how much the official split overstates performance on unseen sessions.

## Phase 2 — smoothing on REAL webcam data

Pending: `python -m src.preprocess.jitter_test --record 10` (writes `docs/jitter.png`).
