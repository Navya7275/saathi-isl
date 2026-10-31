"""
Train a sign classifier from a config file.

Run (from the project root):
    python -m src.train.train                                   # uses src/train/config.yaml
    python -m src.train.train --model gru --seed 1              # override model type / seed
    python -m src.train.train --set augment.enabled=false       # override any config value

Saves to runs/<run_name>_seed<seed>/:
    config.yaml   exact settings used
    best.pt       weights with the lowest validation loss (+ everything needed to rebuild the model)
    log.csv       per-epoch train/val loss and accuracy

Choices worth knowing for interviews:
- Seeded (Python, NumPy, PyTorch) so a run can be repeated.
- AdamW: Adam with weight decay applied properly (pulls weights towards 0
  -> less overfitting on tiny data).
- Label smoothing 0.1: target is 0.9 for the right class instead of 1.0, so
  the model isn't pushed to be 100% sure on 10 examples.
- Cosine learning-rate schedule: big steps early, small steps late.
- Early stopping on VALIDATION LOSS, not accuracy: with ~13 val clips,
  accuracy jumps in 8% steps, loss changes smoothly.
"""

import argparse
import copy
import csv
import os
import random

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from src.models.factory import build_model, count_params
from src.preprocess.augment import AugmentConfig
from src.preprocess.pipeline import FEATURE_DIM, PreprocessConfig
from src.train.dataset import SignDataset, find_clips, read_vocab

DEFAULT_CONFIG = "src/train/config.yaml"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_config(path=DEFAULT_CONFIG, model=None, seed=None, overrides=()):
    cfg = yaml.safe_load(open(path, encoding="utf-8"))
    for item in overrides:  # e.g. "train.lr=0.0005"
        key, value = item.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node[p]
        node[leaf] = yaml.safe_load(value)  # parses numbers/booleans
    # Model swap AFTER overrides, so an overridden run_name still gets the model's name.
    if model:
        cfg["model"]["type"] = model
        cfg["run_name"] = cfg["run_name"].replace("transformer", model)
    if seed is not None:
        cfg["seed"] = seed
    return cfg


def make_datasets(cfg, items=None):
    """
    items: optional (train_items, val_items, test_items) lists, e.g. from
           session_split.session_folds. Default: INCLUDE's official split files.
    """
    d = cfg["data"]
    vocab = read_vocab(d["vocab"])
    pp = PreprocessConfig(**cfg["preprocess"])
    # Any AugmentConfig field can be set in the config's augment: section (e.g. p_mirror: 0).
    aug_params = {k: v for k, v in cfg["augment"].items() if k != "enabled"}
    aug = AugmentConfig(**aug_params) if cfg["augment"]["enabled"] else None
    if items is None:
        items = [find_clips(d["keypoint_root"], vocab, d[s])
                 for s in ("train_split", "val_split", "test_split")]
    train = SignDataset(items[0], pp, aug, seed=cfg["seed"])
    val = SignDataset(items[1], pp, None)
    test = SignDataset(items[2], pp, None)
    return vocab, pp, train, val, test


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    """One pass over the data. Trains if an optimizer is given, otherwise just evaluates."""
    training = optimizer is not None
    model.train(training)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = loss_fn(logits, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                # Clip huge gradients so one bad batch can't wreck the weights.
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            n += len(y)
    return total_loss / n, correct / n


def train(cfg, verbose=True, items=None):
    """items: optional (train, val, test) clip lists; see make_datasets."""
    set_seed(cfg["seed"])
    tc = cfg["train"]
    device = tc["device"] if torch.cuda.is_available() else "cpu"
    out_dir = os.path.join("runs", f"{cfg['run_name']}_seed{cfg['seed']}")
    os.makedirs(out_dir, exist_ok=True)
    yaml.safe_dump(cfg, open(os.path.join(out_dir, "config.yaml"), "w"), sort_keys=False)

    vocab, pp, train_ds, val_ds, _ = make_datasets(cfg, items)
    # A seeded generator makes the shuffling order repeatable too.
    g = torch.Generator().manual_seed(cfg["seed"])
    train_dl = DataLoader(train_ds, batch_size=tc["batch_size"], shuffle=True, generator=g)
    val_dl = DataLoader(val_ds, batch_size=64)

    model = build_model(cfg["model"], FEATURE_DIM, len(vocab)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=tc["epochs"])
    loss_fn = nn.CrossEntropyLoss(label_smoothing=tc["label_smoothing"])
    val_loss_fn = nn.CrossEntropyLoss()  # plain loss for model selection

    if verbose:
        print(f"{cfg['model']['type']}: {count_params(model):,} params | train {len(train_ds)} "
              f"val {len(val_ds)} clips | {len(vocab)} classes | device {device} -> {out_dir}")

    best = {"val_loss": float("inf")}
    best_state, since_best = None, 0
    log = open(os.path.join(out_dir, "log.csv"), "w", newline="")
    writer = csv.writer(log)
    writer.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "lr"])

    for epoch in range(1, tc["epochs"] + 1):
        tr_loss, tr_acc = run_epoch(model, train_dl, loss_fn, device, optimizer)
        va_loss, va_acc = run_epoch(model, val_dl, val_loss_fn, device)
        scheduler.step()
        writer.writerow([epoch, f"{tr_loss:.4f}", f"{tr_acc:.4f}", f"{va_loss:.4f}", f"{va_acc:.4f}",
                         f"{scheduler.get_last_lr()[0]:.6f}"])

        if va_loss < best["val_loss"]:
            best = {"val_loss": va_loss, "val_acc": va_acc, "epoch": epoch}
            best_state, since_best = copy.deepcopy(model.state_dict()), 0
        else:
            since_best += 1
        if verbose and (epoch % 20 == 0 or epoch == 1):
            print(f"epoch {epoch:3d} | train loss {tr_loss:.3f} acc {tr_acc:.2f} | "
                  f"val loss {va_loss:.3f} acc {va_acc:.2f}")
        if since_best >= tc["patience"]:
            if verbose:
                print(f"early stop at epoch {epoch} (best epoch {best['epoch']})")
            break
    log.close()

    torch.save({"state_dict": best_state, "model_cfg": cfg["model"], "vocab": vocab,
                "preprocess": cfg["preprocess"], "best": best}, os.path.join(out_dir, "best.pt"))
    if verbose:
        print(f"best epoch {best['epoch']}: val loss {best['val_loss']:.3f}, val acc {best['val_acc']:.2f}")
    return out_dir, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--model", choices=["transformer", "gru", "lstm"])
    ap.add_argument("--seed", type=int)
    ap.add_argument("--set", nargs="*", default=[], help="override, e.g. train.lr=0.0005")
    args = ap.parse_args()
    train(load_config(args.config, args.model, args.seed, args.set))


if __name__ == "__main__":
    main()
