"""
Evaluate a trained run on a split (default: the official TEST split).

Run (from the project root):
    python -m src.train.eval runs/transformer_10w_seed0
    python -m src.train.eval runs/transformer_10w_seed0 --split val

Prints accuracy, macro-F1, per-class F1 and the confusion matrix, measures
model size and speed, and writes:
    <run>/eval_<split>.json
    <run>/confusion_<split>.png
"""

import argparse
import json
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from src.models.factory import build_model, count_params  # noqa: E402
from src.preprocess.pipeline import FEATURE_DIM, PreprocessConfig  # noqa: E402
from src.train.dataset import SignDataset, find_clips  # noqa: E402
from src.train.metrics import summarize  # noqa: E402


def load_run(run_dir, device="cpu"):
    ckpt = torch.load(os.path.join(run_dir, "best.pt"), map_location=device, weights_only=False)
    model = build_model(ckpt["model_cfg"], FEATURE_DIM, len(ckpt["vocab"]))
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt


@torch.no_grad()
def predict(model, ds, device):
    x = torch.stack([ds[i][0] for i in range(len(ds))]).to(device)
    return model(x).argmax(1).cpu().numpy(), np.array(ds.labels)


@torch.no_grad()
def latency_ms(model, T, device, runs=200):
    """Time for ONE window (batch of 1), like live use. Median of many runs."""
    x = torch.randn(1, T, FEATURE_DIM, device=device)
    for _ in range(20):  # warm-up
        model(x)
    times = []
    for _ in range(runs):
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        model(x)
        if device == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times))


def plot_confusion(cm, vocab, title, path):
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(vocab)), vocab, rotation=45, ha="right")
    ax.set_yticks(range(len(vocab)), vocab)
    for i in range(len(vocab)):
        for j in range(len(vocab)):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def evaluate(run_dir, split="test", verbose=True, items=None, mirror_input=False, save=True):
    """
    items: optional explicit clip list to test on (e.g. a session fold's test set).
    mirror_input: test as if every signer were left-handed.
    """
    cfg = yaml.safe_load(open(os.path.join(run_dir, "config.yaml"), encoding="utf-8"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ckpt = load_run(run_dir, device)
    vocab = ckpt["vocab"]
    pp = PreprocessConfig(**ckpt["preprocess"])
    if items is None:
        items = find_clips(cfg["data"]["keypoint_root"], vocab, cfg["data"][f"{split}_split"])
    ds = SignDataset(items, pp, None, mirror_input=mirror_input)

    pred, true = predict(model, ds, device)
    if not save:  # quick check: just the scores
        return summarize(true, pred, len(vocab))
    res = summarize(true, pred, len(vocab))
    res.update({
        "run": run_dir, "split": split, "model": cfg["model"]["type"], "params": count_params(model),
        "latency_ms_cpu": latency_ms(model.cpu(), pp.T, "cpu"),
        "best_epoch": ckpt["best"]["epoch"], "vocab": vocab,
    })
    json.dump(res, open(os.path.join(run_dir, f"eval_{split}.json"), "w"), indent=2)
    plot_confusion(res["confusion_matrix"], vocab,
                   f"{cfg['model']['type']} - {split} (acc {res['accuracy']:.2f}, n={res['n']})",
                   os.path.join(run_dir, f"confusion_{split}.png"))
    if verbose:
        print(f"{run_dir} [{split}] n={res['n']} acc={res['accuracy']:.3f} macro-F1={res['macro_f1']:.3f} "
              f"params={res['params']:,} cpu latency={res['latency_ms_cpu']:.2f} ms")
        for w, f in zip(vocab, res["per_class_f1"]):
            print(f"  {w:10s} F1 {f:.2f}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    args = ap.parse_args()
    evaluate(args.run_dir, args.split)


if __name__ == "__main__":
    main()
