import pytest
import torch
import torch.nn as nn

import math

from model import RMSNorm, RoPE

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def norm_weight(norm):
    # the learned gain, whatever it's called
    return next(norm.parameters())


def reference(dim, eps, weight):
    ref = nn.RMSNorm(dim, eps=eps)
    with torch.no_grad():
        ref.weight.copy_(weight)
    return ref


def test_rmsnorm_hand_example():
    out = RMSNorm(2)(torch.tensor([3.0, 4.0]))
    assert torch.allclose(out, torch.tensor([0.8485, 1.1314]), atol=1e-4)


def test_rmsnorm_unit_rms():
    out = RMSNorm(64)(torch.randn(4, 8, 64) * 7)
    rms = out.pow(2).mean(-1).sqrt()
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-4)


def test_rmsnorm_matches_torch():
    torch.manual_seed(0)
    norm = RMSNorm(256)
    with torch.no_grad():
        norm_weight(norm).copy_(torch.randn(256))
    ref = reference(256, norm.eps, norm_weight(norm))
    x = torch.randn(4, 16, 256)
    assert torch.allclose(norm(x), ref(x), atol=1e-6)


def test_rmsnorm_grads_match_torch():
    torch.manual_seed(0)
    norm = RMSNorm(256)
    ref = reference(256, norm.eps, norm_weight(norm))
    x1 = torch.randn(4, 16, 256, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    g = torch.randn(4, 16, 256)
    (norm(x1) * g).sum().backward()
    (ref(x2) * g).sum().backward()
    assert torch.allclose(x1.grad, x2.grad, atol=1e-5)
    assert torch.allclose(norm_weight(norm).grad, ref.weight.grad, atol=1e-4)


def test_rmsnorm_bf16_keeps_dtype():
    # under autocast the activations are bf16 and the gain is fp32
    norm = RMSNorm(256).to(DEVICE)
    x = torch.randn(4, 16, 256, device=DEVICE, dtype=torch.bfloat16)
    assert norm(x).dtype == torch.bfloat16


def test_rmsnorm_bf16_accuracy():
    # bf16 input, compared to the exact fp32 answer on the same (rounded) input
    torch.manual_seed(0)
    norm = RMSNorm(1024).to(DEVICE)
    x = (torch.randn(8, 128, 1024, device=DEVICE) * 30).to(torch.bfloat16)
    exact = norm(x.float())
    err = (norm(x).float() - exact).abs().max().item()
    torch_err = (reference(1024, norm.eps, norm_weight(norm)).to(DEVICE)(x).float() - exact).abs().max().item()
    assert err <= 2 * torch_err + 1e-3, f"yours {err:.4f} vs torch.nn.RMSNorm {torch_err:.4f}"


# ---- RoPE: x is (B, T, H, D) ----


def test_rope_tables():
    rope = RoPE(64, 128)
    assert rope.cos.shape == rope.sin.shape == (128, 32)
    assert rope.cos.dtype == torch.float32
    assert torch.allclose(rope.cos[:, 0], torch.cos(torch.arange(128.0)))  # pair 0 turns 1 rad per step
    assert math.isclose(rope.sin[1, -1].item(), math.sin(10000 ** (-62 / 64)), rel_tol=1e-4)


def test_rope_hand_example():
    x = torch.tensor([1.0, 0.0]).expand(1, 2, 1, 2)
    out = RoPE(2, 2)(x)
    assert torch.allclose(out[0, 1, 0], torch.tensor([0.5403, 0.8415]), atol=1e-4)


def test_rope_position_zero_is_identity():
    x = torch.randn(2, 16, 4, 64)
    assert torch.allclose(RoPE(64, 32)(x)[:, 0], x[:, 0])


def test_rope_keeps_norms():
    x = torch.randn(2, 200, 4, 64)  # shorter than the table
    out = RoPE(64, 256)(x)
    assert out.shape == x.shape
    assert torch.allclose(out.norm(dim=-1), x.norm(dim=-1), atol=1e-4)


def test_rope_relative_position_only():
    torch.manual_seed(0)
    rope = RoPE(64, 256)
    q = rope(torch.randn(64).expand(1, 256, 1, 64))[0, :, 0]
    k = rope(torch.randn(64).expand(1, 256, 1, 64))[0, :, 0]
    dot = lambda m, n: (q[m] @ k[n]).item()
    assert math.isclose(dot(5, 2), dot(105, 102), rel_tol=1e-4, abs_tol=1e-4)
    assert math.isclose(dot(0, 7), dot(200, 207), rel_tol=1e-4, abs_tol=1e-4)
    assert not math.isclose(dot(5, 2), dot(5, 3), rel_tol=1e-2)


def test_rope_heads_independent():
    # every head at the same position gets the same rotation
    out = RoPE(64, 32)(torch.randn(64).expand(1, 32, 8, 64))
    assert torch.allclose(out, out[:, :, :1].expand_as(out))


def test_rope_tables_are_buffers():
    rope = RoPE(64, 32)
    names = dict(rope.named_buffers())
    assert "cos" in names and "sin" in names     # registered, so .to(device) moves them
    assert "cos" not in rope.state_dict()        # persistent=False, so not in checkpoints


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
def test_rope_moves_to_gpu_and_keeps_bf16():
    rope = RoPE(64, 32).to("cuda")
    assert rope.cos.is_cuda
    x = torch.randn(2, 16, 4, 64, dtype=torch.bfloat16, device="cuda")
    assert rope(x).dtype == torch.bfloat16
