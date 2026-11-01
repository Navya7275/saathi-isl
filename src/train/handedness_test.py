"""
Does the model work for LEFT-handed signers?

INCLUDE signers sign right-handed, so we simulate left-handed signers by
mirroring every TEST clip. Compare, per held-out-session fold:
    normal test clips  vs  mirrored test clips
for runs trained WITHOUT and WITH handedness canonicalisation.

Run (from the project root), after training both run sets with compare.py:
    python -m src.train.handedness_test --runs runs/transformer_30w_sessions_final --runs runs/transformer_30w_sessions_canon
"""

import argparse
import glob

import numpy as np
import yaml

from src.extract.clipio import load_clip
from src.preprocess.normalize import hand_motion
from src.preprocess.pipeline import PreprocessConfig
from src.train.dataset import prepare_clip, read_vocab
from src.train.eval import evaluate
from src.train.session_split import all_clips, session_folds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", action="append", required=True,
                    help="run prefix, e.g. runs/transformer_30w_sessions_final (folds are found by glob)")
    ap.add_argument("--folds", type=int, default=4)
    args = ap.parse_args()

    first = sorted(glob.glob(args.runs[0] + "_fold0_seed*"))[0]
    cfg = yaml.safe_load(open(first + "/config.yaml", encoding="utf-8"))
    items = all_clips(cfg["data"]["keypoint_root"], read_vocab(cfg["data"]["vocab"]))
    folds = session_folds(items, k=args.folds)

    # How many INCLUDE clips have a more active LEFT hand? (= would be flipped)
    pp = PreprocessConfig()
    lefty = sum(np.subtract(*hand_motion(*prepare_clip(load_clip(p), pp)[:2])) > 0 for p, _ in items)
    print(f"INCLUDE clips whose left hand moves more: {lefty}/{len(items)} ({lefty / len(items):.1%})\n")

    print("| Run set | Normal test clips | Mirrored test clips (simulated left-handed) |")
    print("|---|---|---|")
    for prefix in args.runs:
        normal, mirrored = [], []
        for k in range(args.folds):
            run = sorted(glob.glob(f"{prefix}_fold{k}_seed*"))[0]
            test = folds[k][2]
            normal.append(evaluate(run, items=test, verbose=False, save=False)["accuracy"])
            mirrored.append(evaluate(run, items=test, verbose=False, save=False, mirror_input=True)["accuracy"])
        print(f"| {prefix.split('/')[-1]} | {np.mean(normal):.3f} ± {np.std(normal):.3f} "
              f"| {np.mean(mirrored):.3f} ± {np.std(mirrored):.3f} |")


if __name__ == "__main__":
    main()
