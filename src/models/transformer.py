"""
SignTransformer: the main model, built from the hand-written blocks in attention.py.

    (B, T=30, 162) keypoint features
      -> Linear 162 -> D               (project each frame into the model's width)
      -> + positional encoding         (so the model knows frame order)
      -> N x EncoderLayer              (frames exchange information via attention)
      -> LayerNorm -> mean over time   (one vector summarising the whole window)
      -> Linear D -> n_classes         (one score per sign word)

The pooled vector before the last Linear is the sign's EMBEDDING; Phase 7
(few-shot "teach a new sign") compares these embeddings directly.

Why mean-pooling instead of a [CLS] token? With ~100 training clips, the
simpler option has nothing extra to learn. Listed as an alternative in why.md.
"""

import torch.nn as nn

from src.models.attention import EncoderLayer, SinusoidalPositionalEncoding


class SignTransformer(nn.Module):
    def __init__(self, in_dim, n_classes, d_model=64, n_heads=4, n_layers=2, d_ff=128, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(in_dim, d_model)
        self.pos = SinusoidalPositionalEncoding(d_model)
        self.drop = nn.Dropout(dropout)
        self.layers = nn.ModuleList(
            [EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def embed(self, x):
        """(B, T, in_dim) -> (B, d_model) window embedding."""
        h = self.drop(self.pos(self.input_proj(x)))
        for layer in self.layers:
            h = layer(h)
        return self.norm(h).mean(dim=1)

    def forward(self, x):
        """(B, T, in_dim) -> (B, n_classes) raw scores (logits)."""
        return self.head(self.drop(self.embed(x)))
