"""
Transformer building blocks, written by hand.

Allowed from PyTorch: tensors, matrix multiply, nn.Linear (= x @ W.T + b),
nn.LayerNorm, nn.Dropout, autograd. NOT used in the model:
nn.MultiheadAttention / nn.TransformerEncoder(Layer) — those appear only in
tests/test_attention.py, to prove these blocks compute the same thing.

Shapes used below:
    B = batch size, T = frames (30), D = model width, H = heads, Dh = D // H
"""

import math

import torch
import torch.nn as nn


def softmax(scores, dim=-1):
    """
    Softmax by hand: exp(x) / sum(exp(x)).
    We first subtract the max of each row. That doesn't change the result
    (it cancels out in the division) but stops exp() from overflowing.
    """
    shifted = scores - scores.amax(dim=dim, keepdim=True)
    e = torch.exp(shifted)
    return e / e.sum(dim=dim, keepdim=True)


def scaled_dot_product_attention(q, k, v, key_padding_mask=None, dropout=None):
    """
    q, k, v: (B, H, T, Dh)
    key_padding_mask: (B, T) bool, True = this frame is padding, ignore it.
                      (Our windows are always full length, so usually None.)
    returns: output (B, H, T, Dh), weights (B, H, T, T)

    1. scores[i, j] = q_i . k_j  -> how much frame i should look at frame j
    2. divide by sqrt(Dh): dot products of Dh-long vectors grow with Dh, and
       large scores make softmax nearly one-hot (tiny gradients). Dividing
       keeps their spread around 1 no matter the head size.
    3. softmax over j -> weights that sum to 1 for each frame i
    4. output_i = sum_j weights[i, j] * v_j
    """
    d_head = q.shape[-1]
    scores = q @ k.transpose(-2, -1) / math.sqrt(d_head)        # (B, H, T, T)
    if key_padding_mask is not None:
        # -inf before softmax -> weight exactly 0 for padded frames.
        scores = scores.masked_fill(key_padding_mask[:, None, None, :], float("-inf"))
    weights = softmax(scores, dim=-1)
    if dropout is not None:
        weights = dropout(weights)
    return weights @ v, weights


class MultiHeadAttention(nn.Module):
    """
    Run H attentions in parallel on different learned projections of the input,
    then merge them. Each head can specialise (e.g. one tracks hand shape,
    another movement) for the same total cost as one wide head.
    """

    def __init__(self, d_model, n_heads, dropout=0.0):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must divide evenly into heads"
        self.h = n_heads
        self.d_head = d_model // n_heads
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)  # mixes the heads back together
        self.drop = nn.Dropout(dropout)

    def split_heads(self, x):
        """(B, T, D) -> (B, H, T, Dh): cut the D numbers of each frame into H chunks."""
        B, T, _ = x.shape
        return x.view(B, T, self.h, self.d_head).transpose(1, 2)

    def merge_heads(self, x):
        """(B, H, T, Dh) -> (B, T, D): glue the heads' outputs back side by side."""
        B, _, T, _ = x.shape
        return x.transpose(1, 2).contiguous().view(B, T, self.h * self.d_head)

    def forward(self, x, key_padding_mask=None):
        q = self.split_heads(self.w_q(x))
        k = self.split_heads(self.w_k(x))
        v = self.split_heads(self.w_v(x))
        out, weights = scaled_dot_product_attention(q, k, v, key_padding_mask, self.drop)
        self.last_weights = weights.detach()  # kept for visualising what the model looks at
        return self.w_o(self.merge_heads(out))


class SinusoidalPositionalEncoding(nn.Module):
    """
    Attention by itself has no idea of ORDER: shuffle the frames and every
    frame gets the same output (just shuffled). But a sign's meaning depends
    on order (hand goes up then down != down then up). So we add a fixed
    "position signature" to each frame:

        PE[pos, 2i]   = sin(pos / 10000^(2i/D))
        PE[pos, 2i+1] = cos(pos / 10000^(2i/D))

    Low i = fast-changing waves, high i = slow waves, so every position gets a
    unique pattern, and nearby positions get similar patterns.
    """

    def __init__(self, d_model, max_len=512):
        super().__init__()
        pos = torch.arange(max_len).float()[:, None]                        # (L, 1)
        i2 = torch.arange(0, d_model, 2).float()[None, :]                   # (1, D/2)
        angle = pos / torch.pow(10000.0, i2 / d_model)                      # (L, D/2)
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(angle)
        pe[:, 1::2] = torch.cos(angle)
        # A buffer: saved with the model and moved to the GPU with it, but not trained.
        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[: x.shape[1]]


class FeedForward(nn.Module):
    """
    Applied to each frame on its own, after attention mixed information
    BETWEEN frames: expand -> non-linearity -> shrink. This is where most of
    the per-frame "thinking" happens.
    """

    def __init__(self, d_model, d_ff, dropout=0.0):
        super().__init__()
        self.lin1 = nn.Linear(d_model, d_ff)
        self.lin2 = nn.Linear(d_ff, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        # GELU: like ReLU but smooth around 0; standard in modern Transformers.
        return self.lin2(self.drop(nn.functional.gelu(self.lin1(x))))


class EncoderLayer(nn.Module):
    """
    One Transformer encoder layer, "pre-norm" style:
        x = x + Attention(LayerNorm(x))
        x = x + FeedForward(LayerNorm(x))
    The "x +" parts are residual connections: each block only has to learn a
    CHANGE to x, and gradients can flow straight through the additions, which
    makes deep stacks train reliably. Pre-norm (normalising before each block)
    is more stable than the original post-norm on small datasets like ours.
    """

    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, key_padding_mask=None):
        x = x + self.drop(self.attn(self.norm1(x), key_padding_mask))
        x = x + self.drop(self.ff(self.norm2(x)))
        return x
