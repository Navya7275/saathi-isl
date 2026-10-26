"""
Train and test several models with several seeds, and print one comparison table.

Run (from the project root):
    python -m src.train.compare                                  # transformer, gru, lstm x seeds 0,1,2
    python -m src.train.compare --models transformer --set augment.enabled=false --tag noaug
    python -m src.train.compare --split sessions        # held-out recording sessions, 4 folds

--split official (default): INCLUDE's own split, repeated over --seeds.
    Optimistic: test clips are repeats from sessions also used in training.
--split sessions: 4-fold cross-validation over whole recording sessions
    (src/train/session_split.py). Each fold is one repetition.

Why repeat at all: the 10-word test sets have only 32-53 clips, so ONE run
can be lucky or unlucky by a few clips. Mean +- std shows how much of a
difference between models is real and how much is noise.
"""

import argparse
import json

import numpy as np

from src.train.dataset import read_vocab
from src.train.eval import evaluate
from src.train.session_split import all_clips, session_folds
from src.train.train import load_config, train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["transformer", "gru", "lstm"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--tag", default="", help="suffix for run names, e.g. noaug")
    ap.add_argument("--split", choices=["official", "sessions"], default="official")
    ap.add_argument("--folds", type=int, default=4)
    args = ap.parse_args()

    if args.split == "sessions":
        base = load_config(overrides=args.set)
        folds = session_folds(all_clips(base["data"]["keypoint_root"], read_vocab(base["data"]["vocab"])),
                              k=args.folds)
        reps = [(f"fold{k}", k, folds[k]) for k in range(args.folds)]  # seed = fold index
        args.tag = "_".join(x for x in ("sessions", args.tag) if x)
    else:
        reps = [(f"seed{s}", s, None) for s in args.seeds]

    rows = []
    for m in args.models:
        results = []
        for name, seed, items in reps:
            cfg = load_config(model=m, seed=seed, overrides=args.set)
            if args.tag:
                cfg["run_name"] += f"_{args.tag}"
            if items is not None:
                cfg["run_name"] += f"_{name}"
            out_dir, best = train(cfg, verbose=False, items=items)
            res = evaluate(out_dir, "test", verbose=False, items=items[2] if items else None)
            results.append(res)
            print(f"{m} {name}: best epoch {best['epoch']}, val acc {best['val_acc']:.2f}, "
                  f"test acc {res['accuracy']:.3f} (n={res['n']}), macro-F1 {res['macro_f1']:.3f}")
        acc = np.array([r["accuracy"] for r in results])
        f1 = np.array([r["macro_f1"] for r in results])
        rows.append({"model": m, "acc_mean": acc.mean(), "acc_std": acc.std(), "f1_mean": f1.mean(),
                     "f1_std": f1.std(), "params": results[0]["params"],
                     "latency_ms_cpu": float(np.median([r["latency_ms_cpu"] for r in results])),
                     "n_test": results[0]["n"], "accs": acc.tolist()})

    tag = f" ({args.tag})" if args.tag else ""
    print(f"\n| Model{tag} | Test accuracy (mean ± std, {len(reps)} runs) | Macro-F1 | Params | CPU latency / window |")
    print("|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['model']} | {r['acc_mean']:.3f} ± {r['acc_std']:.3f} | {r['f1_mean']:.3f} ± {r['f1_std']:.3f} "
              f"| {r['params']:,} | {r['latency_ms_cpu']:.2f} ms |")
    json.dump(rows, open(f"runs/compare{('_' + args.tag) if args.tag else ''}.json", "w"), indent=2)


if __name__ == "__main__":
    main()
