"""Portable model directory and Tekken v15 tokenizer resolution for hyperburst (Mistral 5 Nano)."""
from __future__ import annotations

import os
from pathlib import Path

MODEL_NAME = "NemoChonk-Nano-95B-A7B-Preview"
MODEL_ID = "mistralai/" + MODEL_NAME
INDEX = "consolidated.safetensors.index.json"


def model_dir() -> Path:
    """Resolve the local NemoChonk-Nano-95B-A7B-Preview checkpoint directory."""
    raw = os.environ.get("HBM5_MODEL_PATH") or os.environ.get("TARGET_MODEL")
    if not raw:
        raise RuntimeError(
            "Set HBM5_MODEL_PATH=/path/to/NemoChonk-Nano-95B-A7B-Preview (or pass --model-path)"
        )
    return Path(raw)


def tokenizer(path: Path | str | None = None):
    """Load the Tekken v15 MistralTokenizer from tekken.json."""
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

    root = Path(path) if path is not None else model_dir()
    tekken = root if root.is_file() else root / "tekken.json"
    return MistralTokenizer.from_file(str(tekken))


def verbatim(tok, ids: list[int]) -> str:
    """Decode token IDs preserving all special control tokens verbatim."""
    from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy

    return tok.decode(ids, special_token_policy=SpecialTokenPolicy.KEEP)
