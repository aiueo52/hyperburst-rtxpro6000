"""Optional Pixtral image tower. Its entire forward pass precedes native admission."""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
from threading import Lock
from typing import Literal

import numpy as np
from safetensors import safe_open
import torch
from torch import Tensor
from torch.nn import functional as F

from .model_config import INDEX, model_dir

BF16 = torch.bfloat16
_IMAGE_ID = 10


def _weights() -> dict[str, tuple[int, ...]]:
    shapes = {
        "vision_encoder.patch_conv": (2048, 3, 14, 14),
        "vision_encoder.ln_pre": (2048,),
        "pre_mm_projector_norm": (2048,),
        "patch_merger.merging_layer": (2048, 8192),
        "vision_language_adapter.w_in": (3072, 2048),
        "vision_language_adapter.w_out": (3072, 3072),
    }
    for i in range(30):
        stem = f"vision_encoder.transformer.layers.{i}."
        shapes[stem + "attention_norm"] = (2048,)
        shapes[stem + "ffn_norm"] = (2048,)
        for projection in ("wq", "wk", "wv", "wo"):
            shapes[stem + "attention." + projection] = (2048, 2048)
        for layer in ("w1", "w3"):
            shapes[stem + "feed_forward." + layer] = (6144, 2048)
        shapes[stem + "feed_forward.w2"] = (2048, 6144)
    return {name + ".weight": shape for name, shape in shapes.items()}


def _load(device: str, root: Path | None = None) -> dict[str, Tensor]:
    base = root if root is not None else model_dir()
    params = json.loads((base / "params.json").read_text())
    expected = {
        "image_token_id": 10, "image_break_token_id": 12, "image_end_token_id": 13,
        "intermediate_size": 6144, "num_hidden_layers": 30, "num_attention_heads": 16,
        "mm_projector_id": "patch_merge", "spatial_merge_size": 2, "hidden_size": 2048,
        "num_channels": 3, "max_image_size": 1540, "image_size": 1540, "patch_size": 14,
        "rope_theta": 10000.0, "add_pre_mm_projector_layer_norm": True,
        "adapter_bias": False, "projector_gelu_tanh_approximate": True,
    }
    if (params.get("vision_encoder") != expected or params.get("norm_eps") != 1e-5
            or params.get("dim") != 3072):
        raise ValueError("unsupported vision configuration")
    shapes = _weights()
    table = json.loads((base / INDEX).read_text())["weight_map"]
    actual = {k for k in table if k.startswith((
        "vision_encoder.", "vision_language_adapter.", "pre_mm_projector_norm.", "patch_merger.",
    ))}
    if actual != shapes.keys():
        raise ValueError("incomplete or unexpected vision weights")
    files: dict[str, list[str]] = defaultdict(list)
    for name in shapes:
        files[table[name]].append(name)
    tensors = {}
    for filename, names in files.items():
        if filename not in {f"consolidated-{i:05d}-of-00004.safetensors" for i in range(1, 5)}:
            raise ValueError("unexpected checkpoint shard")
        with safe_open(base / filename, framework="pt", device="cpu") as f:
            for name in names:
                t = f.get_tensor(name)
                if t.dtype != BF16 or tuple(t.shape) != shapes[name]:
                    raise ValueError(f"unexpected shape or type for {name}")
                tensors[name.removesuffix(".weight")] = t.to(device)
    return tensors


def _norm(x: Tensor, w: Tensor) -> Tensor:
    # Match vLLM's CUDA RMSNorm, with the weight multiplied before the BF16 store.
    y = x.float()
    return (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-5) * w.float()).to(BF16)


def _rotate(x: Tensor, freqs: Tensor) -> Tensor:
    paired = torch.view_as_complex(x.float().reshape(-1, 16, 64, 2))
    return torch.view_as_real(paired * freqs[:, None]).flatten(2).to(BF16)


def _positions(rows: int, cols: int, device: str) -> Tensor:
    # The two axes use interleaved inverse frequencies, then separate halves of the head.
    omega = 1 / (10000.0 ** (torch.arange(0, 128, 2, device="cpu").float() / 128))
    vertical = torch.outer(torch.arange(rows, device="cpu").float(), omega[::2])
    horizontal = torch.outer(torch.arange(cols, device="cpu").float(), omega[1::2])
    phase = torch.cat((vertical[:, None].expand(-1, cols, -1),
                       horizontal[None].expand(rows, -1, -1)), dim=-1)
    return torch.polar(torch.ones_like(phase), phase).reshape(-1, 64).to(device)


class Pixtral:
    """One 30-layer tower, serialized per server to bound concurrent image scratch."""

    def __init__(self, device: Literal["cpu", "cuda"] = "cpu", *, tensors: dict[str, Tensor] | None = None):
        if device not in ("cpu", "cuda"):
            raise ValueError("vision device must be cpu or cuda")
        self.device = device
        self.tensors = tensors if tensors is not None else _load(device)
        self.lock = Lock()

    def _encode(self, image: np.ndarray) -> Tensor:
        if (image.ndim != 3 or image.shape[0] != 3 or image.dtype != np.float32
                or any(not 0 < d <= 1540 or d % 28 for d in image.shape[1:])
                or not np.isfinite(image).all()):
            raise ValueError("expected a finite CHW Pixtral image on a 28-pixel grid")
        rows, cols = image.shape[1] // 14, image.shape[2] // 14
        w = self.tensors
        pixels = torch.from_numpy(np.ascontiguousarray(image)).to(device=self.device, dtype=BF16)
        patches = (pixels.reshape(3, rows, 14, cols, 14).permute(1, 3, 0, 2, 4)
                   .reshape(rows * cols, 3 * 14 * 14))
        x = F.linear(patches, w["vision_encoder.patch_conv"].flatten(1))
        x = _norm(x, w["vision_encoder.ln_pre"])
        freqs = _positions(rows, cols, self.device)
        for i in range(30):
            p = f"vision_encoder.transformer.layers.{i}."
            n = _norm(x, w[p + "attention_norm"])
            q, k, v = (F.linear(n, w[p + "attention.w" + projection]).view(-1, 16, 128)
                       for projection in "qkv")
            q, k = _rotate(q, freqs), _rotate(k, freqs)
            # One image per SDPA call prevents attention crossing image boundaries.
            a = F.scaled_dot_product_attention(*(
                t.transpose(0, 1).unsqueeze(0) for t in (q, k, v)
            ), dropout_p=0.0, is_causal=False)
            x = x + F.linear(a.squeeze(0).transpose(0, 1).reshape(-1, 2048), w[p + "attention.wo"])
            n = _norm(x, w[p + "ffn_norm"])
            gate = F.silu(F.linear(n, w[p + "feed_forward.w1"]))
            up = F.linear(n, w[p + "feed_forward.w3"])
            x = x + F.linear(gate * up, w[p + "feed_forward.w2"])
        x = _norm(x, w["pre_mm_projector_norm"])
        # Channel-major 2x2 blocks in row-major image order, as in torch.unfold.
        merged = (x.reshape(rows // 2, 2, cols // 2, 2, 2048).permute(0, 2, 4, 1, 3)
                  .reshape(-1, 8192))
        y = F.linear(merged, w["patch_merger.merging_layer"])
        y = F.gelu(F.linear(y, w["vision_language_adapter.w_in"]), approximate="tanh")
        return F.linear(y, w["vision_language_adapter.w_out"])

    @torch.inference_mode()
    def project(self, prompt: list[int], images: list[np.ndarray]) -> tuple[list[int], bytes]:
        positions = [p for p, token in enumerate(prompt) if token == _IMAGE_ID]
        if not images or not positions:
            raise ValueError("missing image or image placeholder")
        encoded = []
        offset = 0
        with self.lock:
            for image in images:
                x = self._encode(image).contiguous().cpu()
                h, w = image.shape[1] // 28, image.shape[2] // 28
                expected = ([_IMAGE_ID] * w + [12]) * h
                expected[-1] = 13
                if offset >= len(positions) or x.shape != (w * h, 3072):
                    raise ValueError("wrong number of image patches")
                start = positions[offset]
                if prompt[start:start + len(expected)] != expected:
                    raise ValueError("image token grid differs from normalized image")
                if not torch.isfinite(x).all():
                    raise RuntimeError("non-finite vision projection")
                encoded.append(x.view(torch.uint16).numpy().tobytes())
                offset += x.shape[0]
        if offset != len(positions):
            raise ValueError("unmatched image placeholders")
        return positions, b"".join(encoded)
