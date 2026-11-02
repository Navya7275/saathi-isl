"""
Fair hyperparameter tuning for the Transformer and the GRU.

Run (from the project root):
    python -m src.train.tune --model transformer
    python -m src.train.tune --model gru
    python -m src.train.tune --model transformer --report-only     # just print the summary

Same small grid for both models (16 settings):
    d_model {64, 128} x layers {1, 2} x dropout {0.1, 0.3} x lr {1e-3, 5e-4}

HOW SETTINGS ARE CHOSEN (no test-set peeking):
Held-out-session folds: fold k's VALIDATION sessions are fold k+1's TEST
sessions. If we picked one setting by averaging validation scores over all
folds, test data of other folds would influence the choice. Instead EACH
fold picks its own best setting using ONLY its own validation loss, and is
then scored once on its own test sessions, which played no part in that choice.
The reported number is the mean of those per-fold test scores.

Resumable: results are appended to runs/tune_<model>.jsonl; finished
(setting, fold) pairs are skipped on re-run.
"""

import argparse
import itertools
import json
import os

import numpy as np

from src.train.dataset import read_vocab
from src.train.eval import evaluate
from src.train.session_split import all_clips, session_folds
from src.train.train import load_config, train

GRID = {
    "d_model": [64, 128],
    "n_layers": [1, 2],
    "dropout": [0.1, 0.3],
    "lr": [1e-3, 5e-4],
}


def settings():
    keys = list(GRID)
    for values in itertools.product(*(GRID[k] for k in keys)):
        yield dict(zip(keys, values))


def name_of(s):
    return f"d{s['d_model']}_l{s['n_layers']}_do{s['dropout']}_lr{s['lr']}"


def load_results(path):
    if not os.path.exists(path):
        return []
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def report(results, model, k):
    by_fold = {f: [r for r in results if r["fold"] == f] for f in range(k)}
    if any(not v for v in by_fold.values()):
        print("not all folds finished yet")
        return None
    chosen = [min(v, key=lambda r: r["val_loss"]) for v in by_fold.values()]
    tests = np.array([c["test_acc"] for c in chosen])
    f1s = np.array([c["test_f1"] for c in chosen])
    print(f"\n{model}: per-fold choice by validation loss only")
    for c in chosen:
        print(f"  fold {c['fold']}: {c['setting']:<28} val loss {c['val_loss']:.3f} -> test acc {c['test_acc']:.3f}")
    print(f"  TEST accuracy {tests.mean():.3f} ± {tests.std():.3f} | macro-F1 {f1s.mean():.3f} ± {f1s.std():.3f}")

    # For information only (biased: averages validation sets that are other folds' tests).
    names = sorted({r["setting"] for r in results})
    mean_val = {n: np.mean([r["val_loss"] for r in results if r["setting"] == n]) for n in names}
    best = min(mean_val, key=mean_val.get)
    t = [r["test_acc"] for r in results if r["setting"] == best]
    print(f"  (info) single setting with lowest mean val loss: {best}, test {np.mean(t):.3f} ± {np.std(t):.3f}")
    return {"model": model, "test_acc_mean": float(tests.mean()), "test_acc_std": float(tests.std()),
            "f1_mean": float(f1s.mean()), "f1_std": float(f1s.std()),
            "chosen": [c["setting"] for c in chosen], "per_fold_test": tests.tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["transformer", "gru", "lstm"], required=True)
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()

    out = f"runs/tune_{args.model}.jsonl"
    results = load_results(out)
    base = load_config(model=args.model)
    folds = session_folds(all_clips(base["data"]["keypoint_root"], read_vocab(base["data"]["vocab"])),
                          k=args.folds)

    if not args.report_only:
        done = {(r["setting"], r["fold"]) for r in results}
        total = len(list(settings())) * args.folds
        for s in settings():
            for k in range(args.folds):
                if (name_of(s), k) in done:
                    continue
                overrides = [f"model.d_model={s['d_model']}", f"model.n_layers={s['n_layers']}",
                             f"model.dropout={s['dropout']}", f"model.d_ff={2 * s['d_model']}",
                             f"train.lr={s['lr']}", f"run_name=tune_{args.model}_{name_of(s)}_fold{k}"]
                cfg = load_config(model=args.model, seed=k, overrides=overrides)
                run_dir, best = train(cfg, verbose=False, items=folds[k])
                res = evaluate(run_dir, items=folds[k][2], verbose=False, save=False)
                row = {"setting": name_of(s), "fold": k, "val_loss": best["val_loss"],
                       "val_acc": best["val_acc"], "test_acc": res["accuracy"], "test_f1": res["macro_f1"],
                       "best_epoch": best["epoch"]}
                with open(out, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
                results.append(row)
                print(f"[{len(results)}/{total}] {args.model} {name_of(s)} fold {k}: "
                      f"val loss {best['val_loss']:.3f} (test hidden from choice)", flush=True)

    summary = report(results, args.model, args.folds)
    if summary:
        json.dump(summary, open(f"runs/tune_{args.model}_summary.json", "w"), indent=2)


if __name__ == "__main__":
    main()
