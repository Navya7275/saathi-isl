"""
Live webcam sign prediction (isolated signs; no sentence logic yet — Phase 5).

Run (from the project root):
    python -m src.realtime.live_predict                               # default: tuned 29-word GRU
    python -m src.realtime.live_predict --run runs/transformer_29w_seed0     # Transformer instead

How it works, per camera frame:
  1. MediaPipe -> 159 raw keypoints
  2. One Euro filter, STREAMING (same filter as training, fed frame by frame)
  3. keep the last --window seconds of smoothed frames in a buffer
  4. every few frames: buffer -> window_to_features (fill gaps, normalize,
     resample to T=30, presence flags) -> model -> probabilities
  5. show the top 3 words with bars

Stage 2 is the SAME function the training data went through
(src/preprocess/pipeline.py), so live input looks like training input.
Left-handed signers: the app works it out over the first few signs, or press h
to switch manually (see HandednessTracker in src/preprocess/pipeline.py).
Press q to quit. Sign at roughly the same distance as INCLUDE (upper body in view).
"""

import argparse
import time
from collections import deque

import cv2
import numpy as np
import torch

from src.extract.camera import ThreadedCamera
from src.extract.holistic import detect, make_holistic
from src.extract.webcam_demo import draw_landmarks
from src.preprocess.masks import element_mask, part_presence
from src.preprocess.pipeline import HandednessTracker, PreprocessConfig, window_to_features
from src.preprocess.smoothing import KalmanFilterCV, OneEuroFilter
from src.train.eval import load_run


def main():
    ap = argparse.ArgumentParser()
    # Final model (docs/why.md, "Final 29-word model"). Trained with:
    #   python -m src.train.train --model gru --set run_name=transformer_29w_final model.d_model=128
    #       model.d_ff=256 model.n_layers=2 model.dropout=0.3 train.lr=0.001
    ap.add_argument("--run", default="runs/gru_29w_final_seed0")
    ap.add_argument("--window", type=float, default=2.4, help="seconds per window (median INCLUDE clip)")
    ap.add_argument("--every", type=int, default=3, help="predict every N frames")
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()

    model, ckpt = load_run(args.run, "cpu")  # CPU: one small window is fast (<1 ms)
    vocab = ckpt["vocab"]
    pp = PreprocessConfig(**ckpt["preprocess"])
    filt = {"one_euro": OneEuroFilter, "kalman": KalmanFilterCV}.get(pp.smoothing)
    filt = filt(159, **pp.smoothing_params) if filt else None

    hand = HandednessTracker()  # decides left/right-handed per user, over many signs
    cam = ThreadedCamera(args.camera)
    holistic = make_holistic()
    buf = deque()  # (t, smoothed keypoints)
    probs = np.zeros(len(vocab))
    status = "starting..."
    frame_id, n, t0 = -1, 0, time.perf_counter()
    fps = 0.0

    try:
        while True:
            frame_id, frame = cam.read(frame_id)
            if frame is None:
                break
            now = time.perf_counter() - t0
            results, kp = detect(holistic, frame)

            valid = element_mask(part_presence(kp[None]))[0]
            sm = filt(kp, now, valid) if filt else kp
            buf.append((now, sm))
            while buf and now - buf[0][0] > args.window:
                buf.popleft()

            n += 1
            fps = 0.9 * fps + 0.1 / max(now - getattr(main, "_last", now - 1 / 15), 1e-6)
            main._last = now

            if n % args.every == 0 and now - buf[0][0] > 0.6 * args.window:
                ts = np.array([b[0] for b in buf])
                frames = np.stack([b[1] for b in buf])
                pres = part_presence(frames)
                if not (pres[:, 1] | pres[:, 2]).any():
                    status, probs = "no hands in view", np.zeros(len(vocab))
                else:
                    try:
                        x, raw_norm, raw_pres = window_to_features(
                            frames, ts, frame.shape[1], frame.shape[0], pp,
                            left_handed=hand.left_handed, return_norm=True)
                        hand.update(raw_norm, raw_pres)
                        with torch.no_grad():
                            probs = torch.softmax(model(torch.from_numpy(x)[None]), 1)[0].numpy()
                        status = ""
                    except ValueError:  # no body in the window -> can't normalize
                        status, probs = "move back: shoulders not visible", np.zeros(len(vocab))

            # ---- display ----
            draw_landmarks(frame, results)
            disp = cv2.flip(frame, 1)
            cv2.rectangle(disp, (0, 0), (300, 150), (0, 0, 0), -1)
            if status:
                cv2.putText(disp, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
            else:
                for r, i in enumerate(np.argsort(probs)[::-1][:3]):
                    y = 30 + r * 38
                    color = (0, 255, 0) if r == 0 else (200, 200, 200)
                    cv2.rectangle(disp, (10, y - 18), (10 + int(probs[i] * 180), y + 6), color, -1)
                    cv2.putText(disp, f"{vocab[i]} {probs[i]:.0%}", (195, y), cv2.FONT_HERSHEY_SIMPLEX,
                                0.55, color, 1)
            mode = ("LEFT" if hand.left_handed else "RIGHT") + ("" if hand.override is None else " (manual)")
            cv2.putText(disp, f"FPS {fps:.0f}   hand: {mode}   [h] switch", (10, disp.shape[0] - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            cv2.imshow("Saathi - live sign prediction (q quit, h switch hand)", disp)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("h"):
                hand.toggle()
    finally:
        cam.release()
        holistic.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
