"""
Measure real MediaPipe jitter on the webcam, and how much each filter removes.

Run (from the project root), with one hand clearly in view:
    python -m src.preprocess.jitter_test --record 10
        -> first half: hold your hand STILL;  second half: move it naturally
    python -m src.preprocess.jitter_test --clip data/keypoints/jitter/<file>.npz
        -> re-analyze an earlier recording (e.g. after changing filter settings)

Two numbers per filter, both in PIXELS so they're easy to picture:
- still jitter: how much the hand points shake while the hand is still
  (std around their own average; lower = smoother)
- moving deviation: while moving, how far the filtered points are from the raw
  ones on average. A bit of deviation is expected (raw is noisy); a lot means
  the filter is LAGGING behind the hand.
A good filter has low still jitter AND low moving deviation.
Writes a plot to docs/jitter.png and prints a table for docs/results.md.
"""

import argparse
import os
import time
from datetime import datetime

import cv2
import matplotlib

matplotlib.use("Agg")  # save to file, no window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.extract.clipio import load_clip, save_clip  # noqa: E402
from src.extract.keypoints import LEFT_HAND_SLICE, RIGHT_HAND_SLICE  # noqa: E402
from src.preprocess.masks import part_presence  # noqa: E402
from src.preprocess.smoothing import smooth_sequence  # noqa: E402

FILTERS = {
    "raw": None,
    "one_euro": dict(method="one_euro"),
    "kalman": dict(method="kalman"),
}


def record(seconds, camera=0):
    from src.extract.camera import ThreadedCamera
    from src.extract.holistic import detect, make_holistic
    from src.extract.webcam_demo import draw_landmarks

    cam, holistic = ThreadedCamera(camera), make_holistic()
    frames, times, fid, t0 = [], [], -1, None
    countdown = 3.0
    t_start = time.perf_counter()
    try:
        while True:
            fid, frame = cam.read(fid)
            if frame is None:
                break
            now = time.perf_counter()
            results, kp = detect(holistic, frame)
            if now - t_start >= countdown:
                if t0 is None:
                    t0 = now
                frames.append(kp)
                times.append(now - t0)
                el = now - t0
                msg = "HOLD HAND STILL" if el < seconds / 2 else "MOVE HAND NATURALLY"
                if el >= seconds:
                    break
            else:
                msg = f"starting in {countdown - (now - t_start):.0f}... (hand in view)"
            draw_landmarks(frame, results)
            disp = cv2.flip(frame, 1)
            cv2.putText(disp, msg, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.imshow("Saathi jitter test", disp)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        h, w = frame.shape[:2] if frame is not None else (480, 640)
        cam.release()
        holistic.close()
        cv2.destroyAllWindows()
    path = f"data/keypoints/jitter/jitter_{datetime.now():%Y%m%d_%H%M%S}.npz"
    save_clip(path, np.array(frames), times, w, h, label="jitter", source="own")
    print(f"saved recording to {path}")
    return load_clip(path)


def hand_points_px(frames, slc, width, height):
    """(N, 63) hand slice -> (N, 21, 2) pixel x, y."""
    p = frames[:, slc].reshape(len(frames), 21, 3)[..., :2].astype(np.float64)
    return p * [width, height]


def analyze(clip, out_png="docs/jitter.png"):
    frames, t, W, H = clip["frames"], clip["t"], clip["width"], clip["height"]
    pres = part_presence(frames)
    # Use whichever hand was visible most.
    h = 1 if pres[:, 1].sum() >= pres[:, 2].sum() else 2
    slc = LEFT_HAND_SLICE if h == 1 else RIGHT_HAND_SLICE
    present = pres[:, h]
    if present.mean() < 0.8:
        print(f"warning: hand visible in only {present.mean():.0%} of frames; numbers are less reliable")

    half = t[-1] / 2
    still = present & (t < half)
    moving = present & (t >= half)

    results, series = {}, {}
    raw_px = hand_points_px(frames, slc, W, H)
    for name, params in FILTERS.items():
        out = frames if params is None else smooth_sequence(frames, t, **params)
        px = hand_points_px(out, slc, W, H)
        # Still: skip first 0.5 s so filters have settled.
        s = still & (t > 0.5)
        still_jitter = float(np.mean(np.std(px[s], axis=0)))  # avg over points and x/y
        dev = float(np.mean(np.linalg.norm(px[moving] - raw_px[moving], axis=-1)))
        results[name] = (still_jitter, dev)
        series[name] = px[:, 8, 0]  # index fingertip x, for the plot

    print(f"\nClip: {len(frames)} frames, {t[-1]:.1f}s, {len(frames) / t[-1]:.1f} FPS, "
          f"{W}x{H}, hand = {'left' if h == 1 else 'right'}")
    print("| Filter | Still jitter (px) | Moving deviation from raw (px) |")
    print("|---|---|---|")
    for name, (sj, dev) in results.items():
        print(f"| {name} | {sj:.2f} | {dev:.2f} |")

    fig, axes = plt.subplots(2, 1, figsize=(10, 6))
    for ax, mask, title in ((axes[0], still, "hand still"), (axes[1], moving, "hand moving")):
        for name, style in (("raw", dict(color="0.6", lw=1)), ("one_euro", dict(lw=1.8)),
                            ("kalman", dict(lw=1.2, ls="--"))):
            y = np.where(mask, series[name], np.nan)
            ax.plot(t, y, label=name, **style)
        ax.set_xlim(t[mask][0] if mask.any() else 0, t[mask][-1] if mask.any() else t[-1])
        ax.set_title(f"Index fingertip x position — {title}")
        ax.set_ylabel("pixels")
        ax.legend(loc="upper right")
    axes[1].set_xlabel("time (s)")
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=120)
    print(f"\nplot saved to {out_png}")
    return results


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--record", type=float, help="seconds to record (half still, half moving)")
    g.add_argument("--clip", help="analyze an existing recording")
    args = ap.parse_args()
    clip = record(args.record) if args.record else load_clip(args.clip)
    analyze(clip)


if __name__ == "__main__":
    main()
