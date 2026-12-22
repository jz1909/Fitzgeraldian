import pytest
import torch
import torch.nn as nn

import math

import itertools

import torch.nn.functional as F

from model import GPT, GPTConfig, RMSNorm, RoPE, SwiGLU, block, multiheadAttention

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


# ---- SwiGLU ----


def n_params(m):
    return sum(p.numel() for p in m.parameters())


@pytest.mark.parametrize("dim, expected", [(1024, 3 * 1024 * 2752), (384, 3 * 384 * 1024)])
def test_swiglu_param_count(dim, expected):
    assert n_params(SwiGLU(dim)) == expected


def test_swiglu_no_biases():
    for m in SwiGLU(256).modules():
        if isinstance(m, nn.Linear):
            assert m.bias is None


def test_swiglu_shape():
    x = torch.randn(2, 16, 384)
    assert SwiGLU(384)(x).shape == x.shape


def test_swiglu_matches_reference():
    # down(silu(gate(x)) * up(x)), with the weights taken from your module
    torch.manual_seed(0)
    mlp = SwiGLU(384)
    linears = [m for m in mlp.modules() if isinstance(m, nn.Linear)]
    down = [m for m in linears if m.out_features == 384]
    ins = [m for m in linears if m.in_features == 384]
    assert len(down) == 1, "expected one down projection hidden -> dim"
    x = torch.randn(2, 16, 384)
    out = mlp(x)
    if len(ins) == 1:  # fused gate+up, chunked in two
        a, b = ins[0](x).chunk(2, dim=-1)
        pairs = [(a, b), (b, a)]
    else:
        pairs = [(g(x), u(x)) for g, u in itertools.permutations(ins, 2)]
    assert any(torch.allclose(out, down[0](F.silu(g) * u), atol=1e-5) for g, u in pairs)


def test_swiglu_grads_reach_all_weights():
    mlp = SwiGLU(128)
    mlp(torch.randn(2, 8, 128)).sum().backward()
    for name, p in mlp.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, name


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
def test_swiglu_bf16_autocast():
    mlp = SwiGLU(384).cuda()
    x = torch.randn(2, 16, 384, device="cuda", dtype=torch.bfloat16)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        assert mlp(x).dtype == torch.bfloat16


# ---- Attention ----


def reference_attention(attn, x):
    # QK-norm -> RoPE -> causal SDPA -> proj, using the module's own weights
    B, T, C = x.shape
    H, D = attn.n_heads, C // attn.n_heads
    norms = [m for m in attn.children() if isinstance(m, RMSNorm)]
    assert len(norms) == 2, "expected a q_norm and a k_norm (RMSNorm over head_dim)"
    q = attn.query(x).view(B, T, H, D)
    k = attn.key(x).view(B, T, H, D)
    v = attn.value(x).view(B, T, H, D)
    q, k = norms[0](q), norms[1](k)
    rope = RoPE(D, 512).to(x.device)
    q, k = rope(q), rope(k)
    q, k, v = (t.transpose(1, 2) for t in (q, k, v))
    y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    return attn.proj(y.transpose(1, 2).reshape(B, T, C))


def test_attention_param_count():
    attn = multiheadAttention(1024, 16, 256)
    assert n_params(attn) == 4 * 1024 * 1024 + 2 * 64


def test_attention_no_biases():
    for m in multiheadAttention(256, 4, 64).modules():
        if isinstance(m, nn.Linear):
            assert m.bias is None


@pytest.mark.parametrize("n_heads", [1, 4, 16])
def test_attention_shape(n_heads):
    x = torch.randn(2, 32, 256)
    assert multiheadAttention(256, n_heads, 64)(x).shape == x.shape


@pytest.mark.parametrize("n_heads", [1, 8])
def test_attention_matches_sdpa(n_heads):
    torch.manual_seed(0)
    attn = multiheadAttention(256, n_heads, 128).eval()
    x = torch.randn(2, 100, 256)
    assert torch.allclose(attn(x), reference_attention(attn, x), atol=1e-5)


def test_attention_grads_match_sdpa():
    torch.manual_seed(0)
    attn = multiheadAttention(128, 4, 64).eval()
    x1 = torch.randn(2, 50, 128, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    attn(x1).pow(2).sum().backward()
    mine = {n: p.grad.clone() for n, p in attn.named_parameters()}
    attn.zero_grad()
    reference_attention(attn, x2).pow(2).sum().backward()
    assert torch.allclose(x1.grad, x2.grad, atol=1e-4)
    for n, p in attn.named_parameters():
        assert torch.allclose(mine[n], p.grad, atol=1e-4), n


def test_attention_is_causal():
    torch.manual_seed(0)
    attn = multiheadAttention(128, 4, 64).eval()
    x = torch.randn(1, 40, 128)
    x2 = x.clone()
    x2[:, 20:] = torch.randn(1, 20, 128)  # change only the future
    assert torch.allclose(attn(x)[:, :20], attn(x2)[:, :20], atol=1e-6)
    assert not torch.allclose(attn(x)[:, 20:], attn(x2)[:, 20:], atol=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
def test_attention_bf16_autocast():
    torch.manual_seed(0)
    attn = multiheadAttention(256, 4, 128).cuda().eval()
    x = torch.randn(2, 64, 256, device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = attn(x)
        ref = reference_attention(attn, x)
    assert out.dtype == torch.bfloat16
    assert (out.float() - ref.float()).abs().max() < 5e-2


# ---- Block ----


def block_parts(blk):
    norms = [m for m in blk.children() if isinstance(m, RMSNorm)]
    attn = [m for m in blk.children() if isinstance(m, multiheadAttention)]
    mlp = [m for m in blk.children() if isinstance(m, SwiGLU)]
    assert len(norms) == 2 and len(attn) == 1 and len(mlp) == 1
    return norms, attn[0], mlp[0]


def test_block_param_count():
    assert n_params(block(1024, 16, 256)) == 12_650_624


def test_block_shape():
    x = torch.randn(2, 32, 256)
    assert block(256, 4, 64)(x).shape == x.shape


def test_block_is_prenorm():
    # x + attn(norm1(x)), then h + mlp(norm2(h))
    torch.manual_seed(0)
    blk = block(256, 4, 64).eval()
    (n1, n2), attn, mlp = block_parts(blk)
    with torch.no_grad():
        for n in (n1, n2):
            n.gamma.copy_(torch.rand(256) + 0.5)  # distinct gains, so mixing them up shows
    x = torch.randn(2, 32, 256)
    h = x + attn(n1(x))
    assert torch.allclose(blk(x), h + mlp(n2(h)), atol=1e-5)


def test_block_residual_passes_through():
    # with both output projections zeroed, the block must be the identity
    blk = block(256, 4, 64).eval()
    _, attn, mlp = block_parts(blk)
    with torch.no_grad():
        attn.proj.weight.zero_()
        next(m for m in mlp.modules() if isinstance(m, nn.Linear) and m.out_features == 256).weight.zero_()
    x = torch.randn(2, 32, 256)
    assert torch.equal(blk(x), x)


def test_block_is_causal():
    torch.manual_seed(0)
    blk = block(128, 4, 64).eval()
    x = torch.randn(1, 40, 128)
    x2 = x.clone()
    x2[:, 20:] = torch.randn(1, 20, 128)
    assert torch.allclose(blk(x)[:, :20], blk(x2)[:, :20], atol=1e-6)


def test_block_grads_reach_everything():
    blk = block(128, 4, 64).eval()
    blk(torch.randn(2, 16, 128)).pow(2).sum().backward()
    for name, p in blk.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, name


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
def test_block_bf16_autocast():
    blk = block(256, 4, 128).cuda().eval()
    x = torch.randn(2, 64, 256, device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = blk(x)
    assert torch.isfinite(out).all()


# ---- GPT ----

TINY = dict(vocab_size=512, dim=128, n_layers=2, n_heads=4, max_len=64)


def test_gpt_param_count_full():
    with torch.device("meta"):  # no memory, just shapes
        model = GPT(GPTConfig())
    assert n_params(model) == 244_218_624  # untied: 210,664,192 + 32768*1024


def test_gpt_param_count_proxy():
    with torch.device("meta"):
        model = GPT(GPTConfig(dim=512, n_layers=10, n_heads=8))
    assert n_params(model) == 65_679_104  # untied: 48,901,888 + 32768*512


def test_gpt_weights_untied():
    model = GPT(GPTConfig(**TINY))
    embs = [m for m in model.modules() if isinstance(m, nn.Embedding)]
    assert len(embs) == 1
    assert model.lm_head.weight is not embs[0].weight
    assert model.lm_head.bias is None


def test_gpt_init_stds():
    torch.manual_seed(0)
    cfg = GPTConfig(dim=512, n_layers=10, n_heads=8)
    model = GPT(cfg)
    assert abs(model.lm_head.weight.std().item() - 0.02) < 1e-3
    small = 0.02 / math.sqrt(2 * cfg.n_layers)
    for blk in model.blocks:
        assert abs(blk.attention.proj.weight.std().item() - small) < 5e-4
        assert abs(blk.attention.query.weight.std().item() - 0.02) < 1e-3
    for m in model.modules():
        if isinstance(m, RMSNorm):
            assert torch.all(m.gamma == 1)


def test_gpt_shapes_and_no_targets():
    model = GPT(GPTConfig(**TINY))
    idx = torch.randint(0, 512, (2, 32))
    logits, loss = model(idx)
    assert logits.shape == (2, 32, 512)
    assert loss is None
    _, loss = model(idx, idx)
    assert loss.shape == () and loss.dtype == torch.float32


def test_gpt_initial_loss_real_batch():
    from corpus import Corpus
    torch.manual_seed(0)
    model = GPT(GPTConfig(dim=256, n_layers=4, n_heads=4, max_len=256))
    x, y = Corpus(seed=0).get_batch("validation", 256, 8)
    with torch.no_grad():
        _, loss = model(x, y)
    assert abs(loss.item() - math.log(32768)) < 0.1, loss.item()


def test_gpt_is_causal():
    torch.manual_seed(0)
    model = GPT(GPTConfig(**TINY)).eval()
    idx = torch.randint(0, 512, (1, 40))
    idx2 = idx.clone()
    idx2[:, 20:] = torch.randint(0, 512, (1, 20))
    with torch.no_grad():
        a, _ = model(idx)
        b, _ = model(idx2)
    assert torch.allclose(a[:, :20], b[:, :20], atol=1e-5)


def test_gpt_overfits_one_batch():
    torch.manual_seed(0)
    model = GPT(GPTConfig(**TINY)).eval()  # eval: no dropout
    x = torch.randint(0, 512, (4, 32))
    y = torch.roll(x, -1, dims=1)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(150):
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.1, loss.item()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
def test_gpt_bf16_autocast():
    model = GPT(GPTConfig(**TINY)).cuda()
    idx = torch.randint(0, 512, (2, 64), device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits, loss = model(idx, idx)
    assert torch.isfinite(logits.float()).all() and torch.isfinite(loss)
    assert loss.dtype == torch.float32
