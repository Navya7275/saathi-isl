"""
Batch-convert sign videos (e.g. the INCLUDE dataset) into keypoint clips.

Run (from the project root):
    python -m src.extract.extract_videos --input data/raw/include --output data/keypoints/include --workers 4

- Finds every video under --input (any depth) and writes one .npz per video
  under --output, mirroring the folder structure.
- RESUMABLE: a video whose .npz already exists is skipped, so you can stop
  (Ctrl+C) and re-run any time. save_clip writes to a temp file and renames,
  so a killed run never leaves a half-written .npz that looks finished.
- Failed videos are listed in <output>/_failures.txt; the run continues.
- Label = name of the folder the video is in, e.g. "12. Water" -> "water".

Signer IDs: INCLUDE's folder structure may not include who signed each video
(to verify after download). `signer` is left empty here and filled in later
from whatever signer information the dataset provides.
"""

import argparse
import os
import re
import time
from multiprocessing import Pool

import cv2
import numpy as np

from src.extract.clipio import save_clip

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
DEFAULT_FPS = 25.0

_holistic_complexity = 1  # set in each worker process by _init_worker


def label_from_folder(folder_name):
    """'12. Water' -> 'water';  'Thank you' -> 'thank_you'."""
    name = re.sub(r"^\s*\d+\s*[.)-]?\s*", "", folder_name)  # drop leading "12. "
    name = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return name


def find_videos(root):
    found = []
    for dirpath, _, files in os.walk(root):
        for f in files:
            if os.path.splitext(f)[1].lower() in VIDEO_EXTS:
                found.append(os.path.join(dirpath, f))
    return sorted(found)


def output_path(video_path, in_root, out_root):
    rel = os.path.relpath(video_path, in_root)
    return os.path.join(out_root, os.path.splitext(rel)[0] + ".npz")


def extract_one(video_path, out_path, source="include", complexity=1):
    """Run Holistic over one video and save the clip. Returns number of frames."""
    from src.extract.holistic import detect, make_holistic  # imported here: heavy

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("cannot open video")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps != fps or fps > 240:  # 0, NaN or nonsense
        fps = DEFAULT_FPS

    frames = []
    width = height = 0
    # New Holistic per video: video mode keeps tracking state between frames.
    with make_holistic(complexity=complexity) as holistic:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            height, width = frame.shape[:2]
            _, kp = detect(holistic, frame)
            frames.append(kp)
    cap.release()

    if not frames:
        raise RuntimeError("no frames decoded")
    # Timestamps from frame index: more reliable than the container's per-frame
    # times, which some codecs report badly.
    t = np.arange(len(frames)) / fps
    label = label_from_folder(os.path.basename(os.path.dirname(video_path)))
    save_clip(out_path, np.array(frames), t, width, height, label=label, signer="", source=source)
    return len(frames)


def _init_worker(complexity):
    global _holistic_complexity
    _holistic_complexity = complexity


def _work(job):
    video_path, out_path, source = job
    t0 = time.perf_counter()
    try:
        n = extract_one(video_path, out_path, source, _holistic_complexity)
        return video_path, n, time.perf_counter() - t0, None
    except Exception as e:  # keep going; report at the end
        return video_path, 0, time.perf_counter() - t0, f"{type(e).__name__}: {e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--source", default="include")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--complexity", type=int, default=1, choices=[0, 1, 2])
    ap.add_argument("--limit", type=int, default=0, help="only process the first N videos (testing)")
    args = ap.parse_args()

    videos = find_videos(args.input)
    jobs = [(v, output_path(v, args.input, args.output), args.source) for v in videos]
    todo = [j for j in jobs if not os.path.exists(j[1])]
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(videos)} videos found, {len(jobs) - len(todo)} already done, {len(todo)} to do "
          f"({args.workers} workers)")
    if not todo:
        return

    os.makedirs(args.output, exist_ok=True)
    fail_log = os.path.join(args.output, "_failures.txt")
    n_ok = n_fail = 0
    t_start = time.perf_counter()

    with Pool(args.workers, initializer=_init_worker, initargs=(args.complexity,)) as pool:
        for i, (video, n, secs, err) in enumerate(pool.imap_unordered(_work, todo), 1):
            if err:
                n_fail += 1
                with open(fail_log, "a", encoding="utf-8") as f:
                    f.write(f"{video}\t{err}\n")
            else:
                n_ok += 1
            if i % 20 == 0 or i == len(todo):
                el = time.perf_counter() - t_start
                eta = el / i * (len(todo) - i)
                print(f"[{i}/{len(todo)}] ok={n_ok} failed={n_fail} "
                      f"elapsed={el / 60:.1f} min  eta={eta / 60:.1f} min")

    if n_fail:
        print(f"{n_fail} failures listed in {fail_log}")


if __name__ == "__main__":
    main()
