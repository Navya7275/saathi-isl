"""
GRU and LSTM baselines — the models the Transformer has to beat.

These may use PyTorch's nn.GRU / nn.LSTM: they are the comparison, not the
thing being built. Same input/output and same embedding size as the
Transformer, so the comparison is fair:

    (B, T, 162) -> Linear 162 -> D -> bidirectional RNN -> mean over time -> Linear -> classes

Bidirectional: one RNN reads the window forwards, one backwards, and their
outputs are joined. Fine here because we classify a finished window (we're
not predicting the future).
"""

import torch.nn as nn


class RNNClassifier(nn.Module):
    def __init__(self, in_dim, n_classes, kind="gru", d_model=64, n_layers=2, dropout=0.1):
        super().__init__()
        rnn_cls = {"gru": nn.GRU, "lstm": nn.LSTM}[kind]
        self.input_proj = nn.Linear(in_dim, d_model)
        # hidden = d_model // 2 per direction -> joined output is d_model wide.
        self.rnn = rnn_cls(d_model, d_model // 2, num_layers=n_layers, batch_first=True,
                           bidirectional=True, dropout=dropout if n_layers > 1 else 0.0)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(d_model, n_classes)

    def embed(self, x):
        h, _ = self.rnn(self.drop(self.input_proj(x)))  # (B, T, d_model)
        return self.norm(h).mean(dim=1)

    def forward(self, x):
        return self.head(self.drop(self.embed(x)))
