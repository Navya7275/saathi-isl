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

## Phase 4c — fair tuning, Transformer vs GRU, 29 words  (2026-11-02)

Same 16-setting grid for both models: width {64, 128} × layers {1, 2} × dropout {0.1, 0.3} × learning rate {1e-3, 5e-4} (feed-forward = 2 × width). 128 training runs (`src/train/tune.py`). **Each fold picks its own setting by its own validation loss only**, then is scored once on its test sessions. (A fold's validation sessions are the next fold's test sessions, so choosing one setting by averaging validation scores across folds would let test data leak into the choice.)

| Model | Test accuracy (mean ± std) | Per fold | Macro-F1 | Untuned (Phase 4b) |
|---|---|---|---|---|
| **GRU** | **0.844 ± 0.026** | 0.867 / 0.805 / 0.836 / 0.867 | 0.821 ± 0.043 | 0.853 ± 0.031 |
| Transformer | 0.827 ± 0.029 | 0.867 / 0.828 / 0.828 / 0.786 | 0.809 ± 0.034 | 0.805 ± 0.022 |

- **The gap is 1.7 points, inside the fold-to-fold spread (±3).** Fold by fold: tie, Transformer +2.3, GRU +0.8, GRU +8.1. Tuning helped the Transformer (+2.2) and not the GRU (−0.9), so most of the old 4.8-point gap came from its untuned settings.
- The GRU getting slightly *worse* after tuning shows that validation sets of ~100 clips pick settings noisily. That noise is the cost of not peeking at the test sets.
- Settings chosen: GRU width 128 / 2 layers / dropout 0.3 / lr 1e-3 in 2 of 4 folds (also the lowest mean validation loss). Transformer: width 128 in all 4 folds, 1 layer in 3 of 4.
- **Final model (live demo):** GRU, width 128, 2 layers, dropout 0.3, lr 1e-3, trained on INCLUDE's official train split (`runs/gru_29w_final_seed0`). Official test split: 0.947 accuracy, 0.943 macro-F1 (Transformer, untuned: 0.957). 173,853 parameters, 3.3 ms per window on CPU.

## Phase 4b — 29 words ("office" dropped)  (2026-11-01)

"office" removed because it was near-identical to "good" as keypoints (`docs/good_vs_office.png`). 513 clips, same 4 held-out-session folds, same untuned settings for every model.

| Model | Test accuracy (mean ± std) | Per fold | Macro-F1 | Params |
|---|---|---|---|---|
| **GRU** | **0.853 ± 0.031** | 0.867 / 0.805 / 0.852 / 0.888 | 0.836 ± 0.046 | 50,077 |
| Transformer | 0.805 ± 0.022 | 0.838 / 0.773 / 0.803 / 0.806 | 0.779 ± 0.038 | 79,389 |
| LSTM | 0.721 ± 0.097 | — | 0.684 ± 0.115 | 62,621 |

- **GRU beats the Transformer in all 4 folds (by 3–8 points).** Unlike the 10- and 30-word ties, this gap is consistent. Both models use untuned first-guess settings (after fair tuning the gap shrinks to 1.7 points, see Phase 4c).
- Dropping "office": GRU +6.0, Transformer +1.1. The Transformer's remaining confusions: I ↔ you (14), good morning ↔ good (14), good morning → bad (6).
- Official split (Transformer, 1 seed, model used by the live demo): 0.957.
- Confusion matrix: `docs/confusion_transformer_29w.png`.

## Phase 4 — 30-word isolated sign recognition  (2026-10-31)

Data: INCLUDE, 30 words (`data/splits/vocab_30.txt`), 533 clips, 4–7 recording sessions per word. Same pipeline and model sizes as Phase 3. **Augmentation without mirroring** (see below). RTX 4060.

### Held-out recording sessions (4 folds) — the headline

| Model | Test accuracy (mean ± std) | Macro-F1 | Pooled correct | Params | CPU latency / window |
|---|---|---|---|---|---|
| **Transformer (hand-written)** | **0.794 ± 0.026** | 0.777 ± 0.035 | 423 / 533 | 79,454 | 1.90 ms |
| GRU | 0.793 ± 0.032 | 0.789 ± 0.033 | 421 / 533 | 50,142 | 4.56 ms |
| LSTM | 0.639 ± 0.052 | 0.612 ± 0.076 | — | 62,686 | 1.18 ms |

Transformer and GRU tie (2 clips apart out of 533); both clearly beat the LSTM. Latencies were measured while other jobs ran on the laptop, so compare ratios, not absolute values.

### INCLUDE official split (3 seeds) — optimistic

| Model | Test accuracy | Macro-F1 |
|---|---|---|
| Transformer | 0.956 ± 0.013 | 0.953 ± 0.018 |
| GRU | 0.959 ± 0.008 | 0.959 ± 0.008 |
| LSTM | 0.949 ± 0.014 | 0.947 ± 0.012 |

Official split overstates held-out-session accuracy by ~16 points at 30 words (~11 at 10 words).

### Augmentation: which part helps, which hurts (Transformer, 30 words, held-out sessions)

| Variant | Test accuracy |
|---|---|
| No augmentation | 0.729 ± 0.032 |
| All augmentations | 0.603 ± 0.057 |
| All except frame/hand dropout | 0.582 ± 0.028 |
| All except rotation/scale | 0.639 ± 0.087 |
| All except time crop/warp | 0.600 ± 0.058 |
| All except noise | 0.594 ± 0.100 |
| **All except mirroring** | **0.794 ± 0.026** |

Mirroring alone costs ~19 points; the rest of the augmentation adds ~6.5 over none. (On 10 words the whole augmentation package was neutral, which hid this.)

### Error analysis (pooled over folds)

| Pair (true ↔ predicted) | Transformer | GRU | Likely reason |
|---|---|---|---|
| good ↔ office | 29 (15/14) | 29 (13/16) | Near-identical keypoint motion: right hand rises to the side of the face and returns (`docs/good_vs_office.png`). Data checked: no duplicate videos, different sessions. |
| I ↔ you | 13 | 14 | Pointing towards self vs towards the viewer: differs mainly in depth, which MediaPipe estimates poorly. |
| good morning → good | 5 | 7 | "good morning" appears to begin with "good" (unverified). |
| today ↔ tomorrow | 5 | — | Related time signs. |
| train ticket ↔ letter | 4 | 3 | — |

Worst words (Transformer recall): good 19%, office 20%, letter 29%, tomorrow 36%. Without good and office, the same predictions score 0.843 on the other 28 words (rough; not retrained). Confusion matrix: `docs/confusion_transformer_30w.png`.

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
