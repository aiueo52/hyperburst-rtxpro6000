"""Offline CPU-only Pixtral 30-layer vision tower parity and validation tests."""
from __future__ import annotations

import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from hyperburst_mistral5.vision import BF16, Pixtral, _weights


def _independent(image: np.ndarray, w: dict[str, torch.Tensor], *, eager_attention: bool = False) -> torch.Tensor:
    def norm(t, name):
        return F.rms_norm(t.float(), (2048,), w[name].float(), eps=1e-5).bfloat16()

    pixels = torch.tensor(image, dtype=torch.bfloat16).unsqueeze(0)
    x = F.conv2d(pixels, w["vision_encoder.patch_conv"], stride=14)
    h, v = x.shape[2:]
    x = norm(x.flatten(2).transpose(1, 2).contiguous(), "vision_encoder.ln_pre")
    coords = torch.cartesian_prod(torch.arange(h), torch.arange(v))
    scales = torch.pow(10000.0, torch.arange(64).float() / 64).reciprocal()
    phases = torch.cat([coords[:, i, None] * scales[None, i::2] for i in (0, 1)], dim=1)
    c, s = phases.cos(), phases.sin()

    def rope(q):
        a, b = q.float()[..., ::2], q.float()[..., 1::2]
        return torch.stack((a * c - b * s, a * s + b * c), -1).flatten(-2).bfloat16()

    for i in range(30):
        p = f"vision_encoder.transformer.layers.{i}."
        n = norm(x, p + "attention_norm")
        qkv = F.linear(n, torch.cat([w[p + "attention.w" + k] for k in "qkv"]))
        q, k, val = qkv.reshape(1, h * v, 3, 16, 128).permute(2, 0, 3, 1, 4).unbind(0)
        q, k = rope(q), rope(k)
        if eager_attention:
            scores = (q.float() @ k.float().transpose(-1, -2)) / math.sqrt(128)
            attn = (scores.softmax(-1) @ val.float()).bfloat16()
        else:
            attn = F.scaled_dot_product_attention(q, k, val)
        x = x + F.linear(attn.transpose(1, 2).flatten(-2), w[p + "attention.wo"])
        ffn = p + "feed_forward."
        up = torch.cat((w[ffn + "w1"], w[ffn + "w3"]))
        a, b = F.linear(norm(x, p + "ffn_norm"), up).chunk(2, -1)
        x = x + F.linear(F.silu(a) * b, w[ffn + "w2"])
    x = norm(x, "pre_mm_projector_norm")
    grid = x.transpose(1, 2).reshape(1, 2048, h, v)
    blocks = F.unfold(grid, kernel_size=2, stride=2).squeeze(0).T
    x = F.linear(blocks, w["patch_merger.merging_layer"])
    x = F.linear(x, w["vision_language_adapter.w_in"])
    return F.linear(F.gelu(x, approximate="tanh"), w["vision_language_adapter.w_out"])


@pytest.fixture(scope="module")
def synthetic_tower() -> Pixtral:
    gen = torch.Generator(device="cpu").manual_seed(20261221)
    tensors: dict[str, torch.Tensor] = {}
    for key, shape in _weights().items():
        name = key.removesuffix(".weight")
        if len(shape) == 1:
            tensors[name] = torch.ones(shape, dtype=BF16)
        else:
            scale = 1.0 / math.sqrt(shape[1] * (shape[2] * shape[3] if len(shape) == 4 else 1))
            tensors[name] = (torch.randn(shape, generator=gen, dtype=torch.float32) * scale).to(BF16)
    return Pixtral("cpu", tensors=tensors)


@torch.inference_mode()
def test_offline_pixtral_parity_and_validation(synthetic_tower: Pixtral):
    assert not torch.cuda.is_initialized()
    with pytest.raises(ValueError):
        Pixtral("unavailable")  # type: ignore[arg-type]

    rng = np.random.default_rng(42)
    im1 = rng.uniform(-1.0, 1.0, size=(3, 56, 84)).astype(np.float32)  # 2x3 = 6 merged tokens
    im2 = rng.uniform(-1.0, 1.0, size=(3, 56, 28)).astype(np.float32)  # 2x1 = 2 merged tokens
    # Grid tokens: ([10]*w + [12])*h with last replaced by 13.
    grid1 = [10, 10, 10, 12, 10, 10, 10, 13]
    grid2 = [10, 12, 10, 13]
    prompt = [1, 1005, *grid1, 1006, *grid2, 1007]

    positions, raw = synthetic_tower.project(prompt, [im1, im2])
    assert positions == [i for i, tok_id in enumerate(prompt) if tok_id == 10]
    assert len(positions) == 8
    projected = torch.frombuffer(bytearray(raw), dtype=BF16).view(8, 3072)
    assert torch.isfinite(projected).all() and projected.abs().sum() > 0

    for eager in (False, True):
        ref = torch.cat(
            [_independent(im, synthetic_tower.tensors, eager_attention=eager) for im in (im1, im2)],
            dim=0,
        )
        cos = F.cosine_similarity(projected.double(), ref.double(), dim=1)
        assert float(cos.min()) >= 0.9995

    with pytest.raises(ValueError):
        synthetic_tower.project([1, 10, 13], [np.zeros((3, 27, 28), dtype=np.float32)])
    with pytest.raises(ValueError):
        synthetic_tower.project([1, 10, 13], [np.zeros((3, 28, 28), dtype=np.float64)])
    with pytest.raises(ValueError):
        synthetic_tower.project([1, 10, 13], [np.full((3, 28, 28), np.nan, dtype=np.float32)])
    with pytest.raises(ValueError):
        synthetic_tower.project([1, 10, 12, 10, 13], [np.zeros((3, 28, 28), dtype=np.float32)])
    assert not torch.cuda.is_initialized()
