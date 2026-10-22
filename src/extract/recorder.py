"""
Recorder for own sign clips (optional fallback data, see docs/why.md).

Run (from the project root):
    python -m src.extract.recorder --label water --signer navya
    python -m src.extract.recorder --label water --signer navya --seconds 2.5 --save-video

Controls in the window:
    SPACE  -> 1 s countdown, then record one clip of --seconds
    q      -> quit

Each clip is saved as RAW keypoints (+ timestamps) to
    data/keypoints/own/<label>/<signer>_<date_time>.npz
and, with --save-video, the raw video to data/raw/own/<label>/<same name>.mp4
"""

import argparse
import glob
import os
import time
from datetime import datetime

import cv2
import numpy as np

from src.extract.camera import ThreadedCamera
from src.extract.clipio import save_clip
from src.extract.holistic import detect, make_holistic
from src.extract.webcam_demo import draw_landmarks
from src.preprocess.masks import part_presence

COUNTDOWN_S = 1.0


def put_text(img, text, y, color=(255, 255, 255), scale=0.7):
    cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4)
    cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True, help="sign word, e.g. water")
    ap.add_argument("--signer", required=True, help="who is signing (for signer-independent splits)")
    ap.add_argument("--seconds", type=float, default=2.5, help="length of each clip")
    ap.add_argument("--out", default="data/keypoints/own")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--save-video", action="store_true")
    args = ap.parse_args()

    label = args.label.strip().lower().replace(" ", "_")
    out_dir = os.path.join(args.out, label)
    n_saved = len(glob.glob(os.path.join(out_dir, "*.npz")))

    cam = ThreadedCamera(args.camera)
    holistic = make_holistic()
    frame_id = -1

    state = "idle"          # idle -> countdown -> recording -> idle
    t_state = 0.0
    frames, times, video = [], [], []
    message = ""

    try:
        while True:
            frame_id, frame = cam.read(frame_id)
            if frame is None:
                print("Camera returned no frame; stopping.")
                break
            now = time.perf_counter()
            results, kp = detect(holistic, frame)

            if state == "countdown" and now - t_state >= COUNTDOWN_S:
                state, t_state = "recording", now
                frames, times, video = [], [], []
            if state == "recording":
                frames.append(kp)
                times.append(now - t_state)
                if args.save_video:
                    video.append(frame.copy())
                if now - t_state >= args.seconds:
                    state = "idle"
                    n_saved += 1
                    message = save(args, label, out_dir, frames, times, video, frame.shape)

            # ---- display (mirrored, like a mirror) ----
            draw_landmarks(frame, results)
            display = cv2.flip(frame, 1)
            put_text(display, f"sign: {label}   saved: {n_saved}", 30)
            if state == "idle":
                put_text(display, "SPACE = record   q = quit", 60, (200, 200, 200), 0.6)
            elif state == "countdown":
                put_text(display, "get ready...", 60, (0, 255, 255))
            else:
                left = args.seconds - (now - t_state)
                cv2.circle(display, (display.shape[1] - 30, 30), 12, (0, 0, 255), -1)
                put_text(display, f"RECORDING {left:.1f}s", 60, (0, 0, 255))
            if message:
                put_text(display, message, display.shape[0] - 15, (0, 255, 0), 0.55)
            cv2.imshow("Saathi recorder", display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" ") and state == "idle":
                state, t_state, message = "countdown", now, ""
    finally:
        cam.release()
        holistic.close()
        cv2.destroyAllWindows()
        print(f"Done. {n_saved} clips for '{label}' in {out_dir}")


def save(args, label, out_dir, frames, times, video, shape):
    name = f"{args.signer}_{datetime.now():%Y%m%d_%H%M%S_%f}"[:-3]
    h, w = shape[:2]
    frames = np.array(frames)
    save_clip(os.path.join(out_dir, name + ".npz"), frames, times, w, h,
              label=label, signer=args.signer, source="own")

    if args.save_video and video:
        vdir = os.path.join("data/raw/own", label)
        os.makedirs(vdir, exist_ok=True)
        fps = max(len(times) / max(times[-1], 1e-6), 1.0)
        writer = cv2.VideoWriter(os.path.join(vdir, name + ".mp4"),
                                 cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        for f in video:
            writer.write(f)
        writer.release()

    # Quick quality check so bad takes are noticed immediately.
    pres = part_presence(frames)
    hand_frac = np.mean(pres[:, 1] | pres[:, 2])
    msg = f"saved {name}: {len(frames)} frames, hands in {hand_frac:.0%}"
    if hand_frac < 0.5:
        msg += "  <- hands missing a lot, consider re-recording"
    print(msg)
    return msg


if __name__ == "__main__":
    main()
