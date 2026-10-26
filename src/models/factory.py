"""Build any of the three models from a config dict, so training code doesn't care which one it gets."""

from src.models.rnn import RNNClassifier
from src.models.transformer import SignTransformer


def build_model(cfg, in_dim, n_classes):
    """cfg: e.g. {"type": "transformer", "d_model": 64, "n_heads": 4, "n_layers": 2, "d_ff": 128, "dropout": 0.1}"""
    cfg = dict(cfg)
    kind = cfg.pop("type")
    if kind == "transformer":
        return SignTransformer(in_dim, n_classes, **cfg)
    if kind in ("gru", "lstm"):
        for k in ("n_heads", "d_ff"):  # transformer-only settings
            cfg.pop(k, None)
        return RNNClassifier(in_dim, n_classes, kind=kind, **cfg)
    raise ValueError(f"unknown model type {kind}")


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
