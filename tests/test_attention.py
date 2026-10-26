"""
Correctness proof for the hand-written attention.

PyTorch's own nn.MultiheadAttention / nn.TransformerEncoderLayer appear ONLY
here, as a reference: we copy the SAME weights into both versions and check
they produce the same numbers. They are never used in the model itself.
"""

import torch
import torch.nn as nn

from src.models.attention import (
    EncoderLayer, MultiHeadAttention, SinusoidalPositionalEncoding,
    scaled_dot_product_attention, softmax,
)

torch.manual_seed(0)
B, T, D, H = 3, 30, 64, 4
ATOL = 1e-5


def copy_mha_weights(mine: MultiHeadAttention, ref: nn.MultiheadAttention):
    """PyTorch stores Wq, Wk, Wv stacked in one matrix: in_proj_weight = [Wq; Wk; Wv]."""
    with torch.no_grad():
        ref.in_proj_weight.copy_(torch.cat([mine.w_q.weight, mine.w_k.weight, mine.w_v.weight]))
        ref.in_proj_bias.copy_(torch.cat([mine.w_q.bias, mine.w_k.bias, mine.w_v.bias]))
        ref.out_proj.weight.copy_(mine.w_o.weight)
        ref.out_proj.bias.copy_(mine.w_o.bias)


def test_softmax_matches_torch_and_is_stable():
    x = torch.randn(4, 7) * 50
    x[0, 0] = 1000.0  # would overflow exp() without the max-subtraction trick
    assert torch.allclose(softmax(x), torch.softmax(x, dim=-1), atol=1e-6)
    assert torch.isfinite(softmax(x)).all()


def test_scaled_dot_product_matches_reference():
    q, k, v = (torch.randn(B, H, T, D // H) for _ in range(3))
    out, w = scaled_dot_product_attention(q, k, v)
    ref = nn.functional.scaled_dot_product_attention(q, k, v)
    assert torch.allclose(out, ref, atol=ATOL)
    assert torch.allclose(w.sum(-1), torch.ones(B, H, T), atol=ATOL)  # rows sum to 1


def test_multihead_matches_pytorch():
    mine = MultiHeadAttention(D, H).eval()
    ref = nn.MultiheadAttention(D, H, batch_first=True).eval()
    copy_mha_weights(mine, ref)
    x = torch.randn(B, T, D)

    out = mine(x)
    ref_out, ref_w = ref(x, x, x, need_weights=True, average_attn_weights=False)
    assert torch.allclose(out, ref_out, atol=ATOL)
    assert torch.allclose(mine.last_weights, ref_w, atol=ATOL)


def test_multihead_padding_mask_matches_pytorch():
    mine = MultiHeadAttention(D, H).eval()
    ref = nn.MultiheadAttention(D, H, batch_first=True).eval()
    copy_mha_weights(mine, ref)
    x = torch.randn(B, T, D)
    pad = torch.zeros(B, T, dtype=torch.bool)
    pad[0, 20:] = True  # last 10 frames of sample 0 are padding

    out = mine(x, key_padding_mask=pad)
    ref_out, _ = ref(x, x, x, key_padding_mask=pad)
    assert torch.allclose(out, ref_out, atol=ATOL)
    assert torch.all(mine.last_weights[0, :, :, 20:] == 0)  # padded frames get zero weight


def test_encoder_layer_matches_pytorch():
    mine = EncoderLayer(D, H, d_ff=128, dropout=0.0).eval()
    ref = nn.TransformerEncoderLayer(D, H, dim_feedforward=128, dropout=0.0, activation="gelu",
                                     batch_first=True, norm_first=True).eval()
    copy_mha_weights(mine.attn, ref.self_attn)
    with torch.no_grad():
        ref.linear1.load_state_dict(mine.ff.lin1.state_dict())
        ref.linear2.load_state_dict(mine.ff.lin2.state_dict())
        ref.norm1.load_state_dict(mine.norm1.state_dict())
        ref.norm2.load_state_dict(mine.norm2.state_dict())
    x = torch.randn(B, T, D)
    assert torch.allclose(mine(x), ref(x), atol=ATOL)


def test_attention_alone_ignores_order_so_we_need_positions():
    # Shuffle the frames: without positional encoding, the output is just the
    # same outputs shuffled the same way -> the model can't tell order apart.
    mha = MultiHeadAttention(D, H).eval()
    x = torch.randn(1, T, D)
    perm = torch.randperm(T)
    assert torch.allclose(mha(x)[:, perm], mha(x[:, perm]), atol=ATOL)
    # With positional encoding added, shuffling changes the result.
    pe = SinusoidalPositionalEncoding(D)
    assert not torch.allclose(mha(pe(x))[:, perm], mha(pe(x[:, perm])), atol=1e-3)


def test_positional_encoding_values():
    pe = SinusoidalPositionalEncoding(D).pe
    assert torch.allclose(pe[0, 0::2], torch.zeros(D // 2))  # sin(0) = 0
    assert torch.allclose(pe[0, 1::2], torch.ones(D // 2))   # cos(0) = 1
    # Every one of the first 30 positions has a distinct signature.
    dists = torch.cdist(pe[:T], pe[:T]) + torch.eye(T) * 1e9
    assert dists.min() > 0.1


def test_gradients_flow():
    layer = EncoderLayer(D, H, d_ff=128)
    x = torch.randn(B, T, D, requires_grad=True)
    layer(x).sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert all(p.grad is not None for p in layer.parameters())
