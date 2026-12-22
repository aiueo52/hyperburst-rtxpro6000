"""Offline CPU test fixtures (mock Tekken v15 tokenizer + compiled C++20 host scheduler)."""
from __future__ import annotations

from base64 import b64decode, b64encode
import importlib.util
from io import BytesIO
import os
from pathlib import Path
import shlex
import subprocess
import sys
import sysconfig
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

MISTRAL5_ROOT = Path(__file__).resolve().parents[1]
PYTHON_ROOT = MISTRAL5_ROOT / "python"
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

from hyperburst_mistral5.parsing import EOS, TOKENS  # noqa: E402

SPECIAL_ID_TO_STR = {
    1: "<s>",
    EOS: "</s>",
    **{idx: name for name, idx in TOKENS.items()},
    14: "[AVAILABLE_TOOLS]",
    15: "[/AVAILABLE_TOOLS]",
    16: "[TOOL_RESULTS]",
    17: "[/TOOL_RESULTS]",
}


class _InnerTekken:
    """Offline Tekken v15 mock supporting byte-level round-trip and control tokens."""

    n_words = 262144
    eos_id = EOS
    num_special_tokens = 1000
    version = SimpleNamespace(value="v15")

    def get_special_token(self, name: str) -> int:
        return TOKENS[name]

    def encode(self, text: str, bos: bool = False, eos: bool = False) -> list[int]:
        ids = [self.num_special_tokens + b for b in text.encode("utf-8")]
        if bos:
            ids = [1, *ids]
        if eos:
            ids = [*ids, EOS]
        return ids

    def id_to_byte_piece(self, token: int, special_token_policy=None) -> bytes:
        if token in SPECIAL_ID_TO_STR:
            return SPECIAL_ID_TO_STR[token].encode("utf-8")
        if self.num_special_tokens <= token < self.num_special_tokens + 256:
            return bytes([token - self.num_special_tokens])
        return f"<tok:{token}>".encode("utf-8")


class MockMistralTokenizer:
    """Offline replacement for MistralTokenizer matching encode_chat_completion & decode."""

    def __init__(self):
        self._inner = _InnerTekken()
        self.instruct_tokenizer = SimpleNamespace(tokenizer=self._inner)

    def decode(self, ids: list[int], special_token_policy=None) -> str:
        buf = bytearray()
        for t in ids:
            buf.extend(self._inner.id_to_byte_piece(t, special_token_policy=special_token_policy))
        return buf.decode("utf-8", errors="replace")

    def encode_chat_completion(self, request):
        tokens: list[int] = [1]
        images: list[np.ndarray] = []
        if getattr(request, "tools", None):
            tokens.append(14)
            names = ",".join(t.function.name for t in request.tools)
            tokens.extend(self._inner.encode(names))
            tokens.append(15)
        effort = getattr(request, "reasoning_effort", None)
        if effort:
            effort_val = effort.value if hasattr(effort, "value") else str(effort)
            tokens.extend(self._inner.encode(f"<effort:{effort_val}>"))
        for msg in request.messages:
            role = getattr(msg, "role", "user")
            tokens.extend(self._inner.encode(f"<{role}>"))
            content = getattr(msg, "content", None)
            if isinstance(content, str):
                tokens.extend(self._inner.encode(content))
            elif isinstance(content, list):
                for chunk in content:
                    ctype = getattr(chunk, "type", None) or (chunk.get("type") if isinstance(chunk, dict) else None)
                    if ctype == "text":
                        txt = getattr(chunk, "text", None) if not isinstance(chunk, dict) else chunk["text"]
                        tokens.extend(self._inner.encode(txt))
                    elif ctype == "image_url":
                        im_url = getattr(chunk, "image_url", None)
                        url = getattr(im_url, "url", im_url) if not isinstance(im_url, str) else im_url
                        raw = b64decode(url.split(",", 1)[1])
                        with Image.open(BytesIO(raw)) as pil_im:
                            rgb = pil_im.convert("RGB")
                            h = max(28, ((rgb.height + 27) // 28) * 28)
                            w = max(28, ((rgb.width + 27) // 28) * 28)
                            resized = rgb.resize((w, h))
                            arr = np.asarray(resized, dtype=np.float32).transpose(2, 0, 1) / 255.0
                        images.append(arr)
                        gh, gw = h // 28, w // 28
                        grid = ([10] * gw + [12]) * gh
                        grid[-1] = 13
                        tokens.extend(grid)
            if role == "assistant" and getattr(msg, "tool_calls", None):
                for call in msg.tool_calls:
                    tokens.append(9)
                    tokens.extend(self._inner.encode(call.function.name))
                    tokens.append(32)
                    tokens.extend(self._inner.encode(call.function.arguments))
            if role == "tool":
                tokens.append(16)
                if isinstance(content, str):
                    tokens.extend(self._inner.encode(content))
                tokens.append(17)
        return SimpleNamespace(tokens=tokens, images=images, audios=[])


@pytest.fixture(scope="session")
def tok():
    return MockMistralTokenizer()


def inline_png(width: int, height: int) -> str:
    y, x = np.mgrid[:height, :width]
    rgb = np.stack([x * 11 + y, y * 13 + x, x * 7 + y * 17], axis=-1).astype("uint8")
    b = BytesIO()
    Image.fromarray(rgb).save(b, format="PNG")
    return "data:image/png;base64," + b64encode(b.getvalue()).decode("ascii")


@pytest.fixture(scope="session")
def image_input():
    return {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": inline_png(82, 42)}},
                    {"type": "text", "text": "Compare the images."},
                    {"type": "image_url", "image_url": {"url": inline_png(28, 55)}},
                ],
            }
        ]
    }


def _resolve_pybind11_inc() -> Path | None:
    if os.environ.get("HBM5_PYBIND11_INCLUDE"):
        p = Path(os.environ["HBM5_PYBIND11_INCLUDE"])
        if (p / "pybind11" / "pybind11.h").is_file():
            return p
    res = subprocess.run([sys.executable, "-m", "pybind11", "--includes"], capture_output=True, text=True)
    if res.returncode == 0:
        for t in shlex.split(res.stdout):
            if t.startswith("-I") and (Path(t[2:]) / "pybind11" / "pybind11.h").is_file():
                return Path(t[2:])
    for cand in (
        Path("/usr/include"),
        Path("/usr/local/include"),
        Path.home() / ".cache" / "hyperburst-mistral5" / "headers" / "pybind11" / "include",
    ):
        if (cand / "pybind11" / "pybind11.h").is_file():
            return cand
    return None


@pytest.fixture(scope="session")
def host_scheduler(tmp_path_factory):
    pybind_inc = _resolve_pybind11_inc()
    if pybind_inc is None:
        pytest.skip("pybind11 headers unavailable for C++ scheduler host test")
    out_dir = tmp_path_factory.mktemp("hbm5_host_sched")
    so_path = out_dir / "_test_hbm5_scheduler.so"
    cxx = os.environ.get("CXX", "g++")
    py_inc = sysconfig.get_path("include")
    serving = MISTRAL5_ROOT / "csrc" / "runtime" / "serving"
    host_cpp = MISTRAL5_ROOT / "tests" / "host_backend.cpp"
    cmd = [
        cxx,
        "-std=c++20",
        "-fPIC",
        "-fvisibility=hidden",
        "-pthread",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-DHBM5_DIAGNOSTICS",
        "-DHBM5_SERVING_TESTS",
        "-Dlibhyperburst_mistral5_sm120=_test_hbm5_scheduler",
        f"-I{py_inc}",
        f"-isystem{pybind_inc}",
        f"-I{serving}",
        "-shared",
        str(serving / "scheduler.cpp"),
        str(serving / "bindings.cpp"),
        str(host_cpp),
        "-o",
        str(so_path),
    ]
    subprocess.run(cmd, check=True)
    spec = importlib.util.spec_from_file_location("_test_hbm5_scheduler", so_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="session")
def radix_engine(tmp_path_factory):
    pybind_inc = _resolve_pybind11_inc()
    if pybind_inc is None:
        pytest.skip("pybind11 headers unavailable for C++ radix prefix-cache test")
    out_dir = tmp_path_factory.mktemp("hbm5_host_radix")
    so_path = out_dir / "_test_hbm5_radix.so"
    cxx = os.environ.get("CXX", "g++")
    py_inc = sysconfig.get_path("include")
    core = MISTRAL5_ROOT / "csrc" / "runtime" / "core"
    serving = MISTRAL5_ROOT / "csrc" / "runtime" / "serving"
    radix_cpp = MISTRAL5_ROOT / "tests" / "radix_backend.cpp"
    cmd = [
        cxx,
        "-std=c++20",
        "-fPIC",
        "-fvisibility=hidden",
        "-pthread",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-DHBM5_RADIX_CPU_TESTS",
        "-Dhbm5=hbm5_radix_test",
        "-Dlibhyperburst_mistral5_sm120=_test_hbm5_radix",
        f"-I{py_inc}",
        f"-isystem{pybind_inc}",
        f"-I{core}",
        f"-I{serving}",
        "-shared",
        str(core / "radix.cpp"),
        str(core / "prefill.cpp"),
        str(serving / "scheduler.cpp"),
        str(serving / "bindings.cpp"),
        str(radix_cpp),
        "-o",
        str(so_path),
    ]
    subprocess.run(cmd, check=True)
    spec = importlib.util.spec_from_file_location("_test_hbm5_radix", so_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
