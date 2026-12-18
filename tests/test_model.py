import pytest
import torch
import torch.nn as nn

from model import RMSNorm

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
