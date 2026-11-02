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

## First vocabulary: 10 counter words that exist in INCLUDE  (Phase 2→3, 2026-10-22)
- Decision: `data/splits/vocab_10.txt` = hello, thank you, doctor, patient, hospital, medicine, sick, money, bathroom, today.
- Alternatives considered: the planned list (hello, thank_you, yes, no, help, water, doctor, pain, please, sorry), recording the missing words myself.
- Why: INCLUDE's official label list (263 words) has **no** yes, no, help, water, pain, please or sorry — 7 of the planned 10. Recording them myself would give one signer only, so they couldn't be tested on unseen signers. INCLUDE was signed by deaf students (St. Louis School for the Deaf, Chennai), so its words give an honest test on real deaf signers. The chosen words fit a hospital/bank counter. Missing essentials (yes/no/help/pain) are planned for the few-shot "teach a new sign" phase.
- Evidence / result: INCLUDE official split for these words: train 10–15, val 1–2, **test 1–4 videos per word** (32 test videos total). One wrong test video moves accuracy by ~3%, so results on 10 words will be noisy — reported with that caveat.
- Open issue: INCLUDE file names (`MVI_xxxx.MOV`) don't identify the signer. Whether the official split keeps test signers out of training is unknown → to check in Phase 3.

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

## Save RAW keypoints + timestamps + frame size  (Phase 2, 2026-10-22)
- Decision: Clip files (`.npz`) store raw MediaPipe output, a timestamp per frame, and the frame width/height. Smoothing and normalization happen later, in code.
- Alternatives considered: saving already-smoothed/normalized features.
- Why: Running MediaPipe over thousands of videos takes hours. If we saved processed features, every change to smoothing or normalization would mean re-extracting. Timestamps are needed because frame rates differ (webcam 15 FPS, videos 25–30 FPS, dropped frames) and the filters use real time between frames. Width/height are needed to fix the aspect ratio (see Q4).
- Evidence / result: `tests/test_clipio.py`. Files are written to a temp name and renamed, so a killed run never leaves a half-written file.

## Q4. How normalization works  (Phase 2, 2026-10-22)
- Decision, step by step:
  1. **Pixels first:** x×width, y×height, z×width. MediaPipe's x is a fraction of the width and y of the height, so on 640×480 "0.1 in x" = 64 px but "0.1 in y" = 48 px. Without this, the same hand shape would look different on a 4:3 webcam and a 16:9 video.
  2. **Body frame:** origin = midpoint of the shoulders, unit = shoulder width. Standing left/right or near/far gives the same numbers.
  3. **One reference per window (median), not per frame:** shoulders jitter too, and a per-frame reference would shake every point in that frame together. The median also ignores a few bad shoulder detections and covers frames where the body was missed.
  4. **Hands = wrist position in the body frame (where) + 20 finger points relative to the wrist (shape).** Fingers are divided by shoulder width, not hand size: a hand turning sideways looks narrower, and that orientation is part of the sign.
  5. **Missing parts** stay zeros, and 3 presence flags (pose, left, right) are appended → 162 features per frame.
- Alternatives considered: per-frame reference; scaling hands by hand size; leaving coordinates as MediaPipe gives them.
- Why: The model should learn the sign, not where the signer stood or how far the camera was.
- Evidence / result: `tests/test_normalize.py`: output unchanged (to 1e-4) when the whole person is shifted, scaled ×0.5 and ×1.7, or seen at 4:3 vs 16:9; shoulder width comes out as 1.0.
- **What broke without it (measured 2026-10-30):** same Transformer, same held-out sessions, raw MediaPipe coordinates instead of normalized ones: accuracy **0.909 → 0.468**, macro-F1 0.909 → 0.356, and much less stable across folds (±0.136 vs ±0.038). Raw coordinates mix *where the signer stood and how far from the camera* into every number, so the model partly learned session/position instead of the sign, and that doesn't transfer to a new session. It's the single biggest effect of any preprocessing step (`docs/results.md`, Ablations).

## Mirroring for left-handed signers  (Phase 2, 2026-10-22)
- Decision: `mirror()` flips a normalized sequence left↔right (x → −x, swap every left/right pose pair and the two hand slots). Used in Phase 3 as augmentation.
- Alternatives considered: detecting the dominant hand and always moving it into one slot.
- Why: Because normalized coordinates are centred on the body midline, mirroring is one sign flip plus swaps. It's simple and exact (mirroring twice = original). Training on both versions teaches the model that a left-handed sign means the same thing.
- Evidence / result: `test_mirror_twice_is_identity_and_swaps_hands`.

## Q5. How One Euro smoothing works, and the comparison with Kalman  (Phase 2, 2026-10-22)
- Decision: Both written by hand in `src/preprocess/smoothing.py`, both vectorized over all 159 numbers. Default for now: One Euro (min_cutoff = 1 Hz, beta = 10, d_cutoff = 1 Hz). Final choice pending real webcam data.
- How One Euro works: exponential smoothing `x̂ = a·x + (1−a)·x̂_prev` with `a = r/(r+1)`, `r = 2π·fc·dt`. The cutoff `fc = min_cutoff + beta·|speed|` rises with speed: a still hand gets a low cutoff (heavy smoothing, no jitter), a fast hand a high cutoff (light smoothing, little lag). Speed is itself noisy, so it's smoothed with a fixed cutoff first.
- How the Kalman filter works: constant-velocity model per number. Each frame it predicts (position + velocity·dt), then corrects towards the measurement by the Kalman gain, which depends on q (how fast velocity may change) and r (how noisy MediaPipe is).
- Missing data: both filters keep their state through gaps up to 0.3 s (a flicker), and start fresh after longer gaps (otherwise the point would "drag" in from where the hand was long ago).
- Alternatives considered: moving average (lags on every movement); scipy filters (not allowed by project rules, and non-causal ones can't run live).
- Evidence / result, **synthetic data** (noise std 0.004 ≈ 2.5 px, assumed, not measured):
  | Filter | Jitter left | Error vs truth, smooth motion (raw = 0.0039) | Error 0.2 s after a fast jump |
  |---|---|---|---|
  | One Euro (1 Hz, beta 10) | 0.61× | 0.0095 (worse than raw) | 0.000 |
  | One Euro, beta 0 (plain low-pass) | 0.33× | 0.0300 | 0.074 |
  | Kalman (q = 1) | 0.65× | 0.0035 (better than raw) | 0.017 |
  - On a still hand, One Euro removes ~50%+ of the noise; Kalman with q tuned for motion removes only ~15%.
  - **Finding:** One Euro adapts (smooth when still, responsive when moving) but lags slightly on smooth continuous motion. Kalman with one fixed q must pick one: smooth when still OR responsive. Neither is strictly better.
  - Real webcam numbers: **pending** (`python -m src.preprocess.jitter_test --record 10`).
  - Effect on accuracy (10 words, held-out sessions, 2026-10-30): One Euro 0.891, none 0.889, Kalman 0.864, all **within noise**. On INCLUDE's steady 1080p videos smoothing doesn't change accuracy. One Euro stays the default because live webcam input is shakier (to confirm with the jitter test), and it costs almost nothing.

## Smoothing → fill gaps → normalize → resample (order)  (Phase 2, 2026-10-22)
- Decision: Smoothing runs first, frame by frame as frames arrive. Gap filling, normalization and resampling run on a finished window.
- Alternatives considered: fill gaps first, then smooth.
- Why: Filling a gap needs the frame *after* the gap. Live, we don't have the future, so a streaming filter can't wait for it. Running smoothing first (causal) and the rest on a window means **live and offline use the exact same code**, which matters for the Python/JS parity test in Phase 7.
- Evidence / result: `src/preprocess/pipeline.py` has the two stages; `preprocess_clip` = stage 1 + stage 2.

## Short-gap interpolation (max 0.3 s)  (Phase 2, 2026-10-22)
- Decision: If a part is missing and the valid frames on both sides are ≤ 0.3 s apart, draw a straight line between them. Longer gaps and gaps at the window edges stay missing.
- Alternatives considered: holding the last value; filling every gap.
- Why: 1–3 frame dropouts are MediaPipe failures (blur, overlapping fingers), not the hand leaving. Longer gaps probably mean the hand really left, and inventing data there would teach the model fake motion. Seconds, not frame counts, because frame rates differ between sources. 0.3 s is a judgement call, not tuned.
- Evidence / result: `tests/test_masks.py`.

## T = 30 frames per window, resampled by time  (Phase 2, 2026-10-22)
- Decision: Every window is resampled to 30 frames, at evenly spaced *times*. Where a part is missing in one of the two neighbouring frames, the nearest frame is copied instead of blending a real point with zeros.
- Alternatives considered: T = 16 / 64; resampling by frame index; padding instead of resampling.
- Why: The webcam runs at ~15 FPS, so a 2-second live window is ~30 frames: live windows need almost no resampling. A 30×30 attention matrix is tiny, which keeps the model fast in the browser. Resampling by time keeps speed correct when frames are dropped. **Tentative:** to re-check against INCLUDE clip lengths after download.
- Evidence / result: `tests/test_resample.py`.

## Q5. How attention is computed (draft — rewrite in my own words)  (Phase 3, 2026-10-26)
- Decision: Scaled dot-product attention, multi-head split/merge, sinusoidal positional encoding, feed-forward block and pre-norm encoder layer all written by hand in `src/models/attention.py`. PyTorch's `nn.MultiheadAttention` / `nn.TransformerEncoderLayer` appear only in `tests/test_attention.py`.
- How it works, simply:
  1. Each of the 30 frames becomes a 64-number vector. From it, three learned projections make a **query** (what this frame is looking for), a **key** (what this frame offers) and a **value** (what it passes on).
  2. Score every pair of frames: query_i · key_j. A high score means frame j is relevant to frame i.
  3. Divide by √(head size). Without this, scores grow with vector length, softmax becomes almost one-hot and gradients vanish.
  4. Softmax each row, giving weights that sum to 1.
  5. Each frame's output = weighted sum of all frames' values. So a frame in the middle of a sign can pull in information from the start and the end.
  6. **Multi-head:** split the 64 numbers into 4 heads of 16 and run steps 1–5 in each, so different heads can focus on different things (e.g. hand shape vs movement), then join them and mix with one more projection.
  7. **Positional encoding:** attention alone ignores order (shuffle the frames and you get the same outputs, shuffled; a test proves this). Adding a fixed sin/cos pattern per position lets the model tell "up then down" from "down then up".
  8. **Encoder layer** = attention + per-frame feed-forward network, each wrapped in LayerNorm and a residual connection (x + block(norm(x))).
- Alternatives considered: learned positional embeddings (fine for fixed T = 30, but sinusoidal has nothing to learn on tiny data); post-norm (original Transformer; less stable on small data); a [CLS] token instead of mean-pooling (one more thing to learn from 100 clips).
- Evidence / result: with the same weights, my attention and encoder layer match PyTorch's to within 1e-5, with and without a padding mask (`tests/test_attention.py`).

## INCLUDE's official split is not signer-independent → held-out sessions  (Phase 3, 2026-10-26)
- Decision: The headline number is 4-fold cross-validation over whole **recording sessions** (`src/train/session_split.py`). The official split is still reported, labelled "optimistic".
- Alternatives considered: trust the official split; leave-one-session-out (too many runs for little gain); wait for signer IDs (INCLUDE doesn't publish them).
- Why: Every model scored ~100% on the official split. Camera file numbers showed why: a signer records each word 3–4 times in a row (e.g. doctor = MVI_4470, 4471, 4472, 4473), and the test clip is usually one of those repeats (4471) while the others are in training. That tests "same person, same sitting, minutes later". Grouping runs of consecutive numbers into sessions and holding out whole sessions removes that leak.
- Limitation, stated everywhere this number appears: one person may have recorded several sessions, so this is **session-independent, not guaranteed signer-independent**.
- Evidence / result: official ≈ 100% vs held-out sessions 89% (Transformer). All 3 models are indistinguishable on the official split but clearly different on sessions, so the official split couldn't even pick a model.

## Final model for 10 words: Transformer  (Phase 3, 2026-10-26)
- Decision: Use the hand-written Transformer (d_model 64, 4 heads, 2 layers, 78k params).
- Alternatives considered: GRU (same accuracy), LSTM (clearly worse).
- Why: On held-out sessions it ties with the GRU (149 vs 148 of 167 correct, **not a significant difference**), with lower variance across folds (±5% vs ±9%) and ~3× lower CPU latency (0.69 vs 2.12 ms per window), which matters for the phone/browser. Honest framing: "matches a strong GRU baseline at lower latency", **not** "beats it".
- Evidence / result: `docs/results.md`, Phase 3 tables; `docs/confusion_transformer_sessions.png`.

## Training choices for tiny data  (Phase 3, 2026-10-26)
- Decision: small model (64 wide, 2 layers); augmentation; AdamW with weight decay 0.01; label smoothing 0.1; cosine learning-rate schedule; gradient clipping at 1.0; early stopping on **validation loss** (patience 60); every run seeded.
- Why: ~80–120 training clips for 10 classes is tiny, so everything leans against memorising. Early stopping uses loss, not accuracy, because with 13–53 validation clips accuracy moves in big jumps while loss changes smoothly. Results are repeated over seeds/folds because one run can be lucky by a few clips.
- Measured on 10 words (2026-10-30, `docs/results.md` Ablations): **augmentation gave no measurable gain** (0.891 with vs 0.909 without, within noise). Kept for now because the 30-word run and live webcam use may need it; to be re-measured at 30 words and dropped if it still doesn't help.

## 30-word vocabulary  (Phase 4, 2026-10-30)
- Decision: `data/splits/vocab_30.txt` = the 10 Phase-3 words + how are you, good morning, pleased, healthy, good, bad, bank, bill, price, card, office, police, location, I, you, time, tomorrow, hour, train ticket, letter.
- Alternatives considered: more pronouns (he/she); random INCLUDE words.
- Why: words useful at a hospital/bank/railway counter that exist in INCLUDE. He/she left out because they're likely the same pointing sign (unverified).
- Evidence / result: 533 videos, 4–7 sessions per word. Downloaded only those videos (6.85 GB of 56.8 GB) with HTTP range requests, 4 in parallel (~6× faster than one at a time).

## Mirroring augmentation turned OFF  (Phase 4, 2026-10-31)
- Decision: `augment.p_mirror: 0`. All other augmentations stay on.
- Alternatives considered: keep mirroring (planned in Phase 2 to cover left-handed signers); drop all augmentation.
- Why: On 30 words, mirroring cost ~19 points (0.794 without vs 0.603 with). Every other augmentation part was tested by switching it off alone; none hurt, and together they add ~6.5 points over no augmentation. Likely reason: INCLUDE signers sign right-handed, so mirrored copies (sign in the left-hand slot, on the other side of the face) never appear at test time and waste half the training signal. Where a sign happens relative to the face can be what separates two signs, and mirroring erases that. My first guess (hand dropout erasing short signs) was wrong; the ablation showed it.
- Consequence: left-handed signers aren't covered by training. Planned fix: **handedness canonicalisation**. Detect the more active hand; if it's the left, mirror the clip *before* the model, both in training and live. The model always sees "dominant hand = right" and left-handers still work.
- Evidence / result: `docs/results.md`, Phase 4 augmentation table.

## Handedness: decided per USER over many signs, not per clip  (Phase 4, 2026-11-01)
- Decision: The model is trained on clips as they are (no mirroring). Live, a `HandednessTracker` (`src/preprocess/pipeline.py`) sums how far each wrist travels over the user's recent signs, starts as right-handed, and switches to left-handed (mirroring every window before the model) only when the left hand has clearly done more of the moving. A manual switch (key `h` now, a button in the app later) overrides it.
- Alternatives considered:
  1. random mirroring augmentation: cost ~19 points (see above);
  2. **per-clip canonicalisation** ("if the left hand moved more in this clip, mirror it"), built and tested;
  3. a manual left-handed switch only.
- Why: Simulating left-handed signers by mirroring the test clips showed the problem is real: the un-handled model drops from 79.4% to **12.6%**. Per-clip canonicalisation fixed that (61.8% for both) but **cost 18 points for everyone**, because in 21.6% of INCLUDE's own right-handed clips the "other" hand moves more (two-handed signs, the passive hand shifting), so one 2-second clip is a bad judge. Handedness belongs to the person: summed over several *different* signs, "which hand travels more" is right 77% (1 sign), 88% (3), 94% (5), **99% (10)** of the time.
- Evidence / result: end-to-end simulation through the tracker and model (official test clips, so absolute numbers are optimistic; the right-vs-left comparison is the point): right-handed user 93.9%, never flipped by mistake; left-handed user detected at their **6th sign**, then 95.5% on the following signs (vs ~13% unhandled). Tests: `test_handedness_tracker_flips_after_several_left_handed_signs`, `test_clip_and_its_mirror_become_identical`.
- Limitation: a left-handed user's first ~5 signs may be wrong unless they press the switch. Real left-handed signers haven't been tested; this simulation assumes their signing is the exact mirror image of right-handed signing.

## Final 30-word model: Transformer (ties GRU)  (Phase 4, 2026-10-31) — superseded by "Final 29-word model: GRU"
- Decision: Keep the hand-written Transformer.
- Alternatives considered: GRU (same accuracy, fewer parameters); LSTM.
- Why: Held-out sessions: Transformer 0.794 ± 0.026 vs GRU 0.793 ± 0.032 (2 of 533 clips apart, a tie). Transformer is ~2.4× faster per window on CPU (1.90 vs 4.56 ms), and attention runs well in the browser later. LSTM is clearly worse (0.639). Honest framing for the resume: "matches a GRU baseline", not "beats".
- Evidence / result: `docs/results.md`, Phase 4.

## Fair tuning: each fold chooses its settings by its own validation loss  (Phase 4, 2026-11-02)
- Decision: Tune the Transformer and the GRU with the same 16-setting grid (width, layers, dropout, learning rate). For every held-out-session fold, train all 16, keep the one with the lowest validation loss, and score only that one on the fold's test sessions (`src/train/tune.py`).
- Alternatives considered:
  1. compare untuned first-guess settings (what Phases 3–4b did);
  2. pick the setting with the best average validation score over all folds;
  3. pick by test accuracy.
- Why: (1) is unfair: one model may just have had luckier defaults. (3) is cheating: the reported number would no longer be a test. (2) looks harmless but leaks: fold k's validation sessions are fold k+1's test sessions, so averaging validation over folds lets test data influence the choice. Per-fold choice keeps every test set out of its own fold's decision.
- Evidence / result: GRU 0.853 → 0.844, Transformer 0.805 → 0.827 (`docs/results.md`, Phase 4c). The untuned 4.8-point gap was mostly bad Transformer defaults.

## Final 29-word model: GRU  (Phase 4, 2026-11-02)
- Decision: The live demo and the next phases use a bidirectional GRU (width 128, 2 layers, dropout 0.3, lr 1e-3), the setting most folds chose. The hand-written Transformer stays in the repo as the compared model.
- Alternatives considered: the tuned Transformer (0.827, 1.7 points behind); keeping the Transformer for its lower CPU latency.
- Why: After fair tuning the GRU is ahead on average and in 2 folds, behind in 1, and tied in 1. That's a small edge inside the noise, but it's the best measured number, and choosing the model I'd *like* to win over the measured one isn't honest. Latency doesn't decide it: both need a few milliseconds per window, against a 66 ms frame budget at 15 FPS. Honest framing for the resume: "GRU and a hand-written Transformer reach 84% / 83% on held-out recording sessions under identical tuning", not "the Transformer beats the GRU".
- Evidence / result: `docs/results.md`, Phase 4c. Official split: GRU 0.947 vs Transformer 0.957; both near the ceiling, so it tells us nothing either way.
- Open: the ONNX/browser export (Phase 8) must handle a GRU instead of attention. Check that then.

## good ↔ office and I ↔ you are keypoint limits, not bugs  (Phase 4, 2026-10-31)
- Decision: Report them as limitations. Candidate fix for the app: drop "office" from the counter vocabulary (less useful than "good" at a hospital), pending a check of how the two signs really differ.
- Why: Both Transformer and GRU confuse good↔office ~29 times, so it's not one model's weakness. Rendering both signs as skeletons (`docs/good_vs_office.png`) shows nearly the same motion. Data checked: no duplicate files, different sessions. I↔you differ mainly towards/away from the camera (depth), which MediaPipe estimates poorly from one camera.
- Evidence / result: without good/office, the same predictions score ~0.84 on 28 words (rough estimate, not retrained).

## Bug found: 4 clips silently dropped  (Phase 4, 2026-10-31)
- What: INCLUDE keeps 4 videos one folder deeper (`35. Bank/Extra 2/`, `36. Location/Extra 2/`). Labels were read from the innermost folder name ("Extra 2"), so those clips matched no word and were skipped without an error.
- Fix: the label comes from the word folder, always the 2nd part of the path. Found because the clip count (529) didn't match the download count (533); counts are now checked after every data step.

## Batch extractor: resumable, parallel, one Holistic per video  (Phase 2, 2026-10-22)
- Decision: Skip videos whose `.npz` exists; run 4 worker processes; create a new Holistic per video; timestamps from frame index ÷ FPS; failures logged, not fatal.
- Why: Thousands of videos take hours, so the run must survive being stopped. In video mode Holistic tracks points from the previous frame, so reusing one instance would leak tracking from one clip into the next. Container timestamps are unreliable with some codecs.
- Open issue: INCLUDE's folder layout may not identify the signer of each video (to check after download). Without signer IDs there is no signer-independent split, which is the headline metric. `signer` is left empty until then.
- Evidence / result: tested on generated videos with 2 workers; the second run skips everything.
