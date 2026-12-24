# hyperburst & hyperloop: Native `SM120a` C++/CUDA Engine for Mistral 5 Nano Preview

[日本語版 README (`README.ja.md`)](README.ja.md) ·
[Top-Level Repository (`../README.md`)](../README.md) ·
[Technical Release Notes (`../docs/updates/2026-12-21-mistral5-hyperloop.md`)](../docs/updates/2026-12-21-mistral5-hyperloop.md) ·
[Hugging Face Overlays (`aiueo52/Mistral-5-Nano-hyperburst`)](https://huggingface.co/aiueo52/Mistral-5-Nano-hyperburst)

**`hyperburst`** (`mistral5/`) is a standalone, clean-room **C++20 / CUDA 13 (`SM120a`)** continuous-batching inference engine and loopback OpenAI-compatible server for **Mistral 5 Nano Preview (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, 95.2B total / 6.7B active parameters, 1M context)** on **one NVIDIA RTX PRO 6000 Blackwell (96 GB GDDR7)**.

Its flagship **`hyperloop` (`--mode hyperloop`)** configuration pairs a distilled **Rank-256 Residual-Gate `T=2` Tail-8 Looped Transformer bridge** (`hyperloop/`) with a **Zero-Overhead Dual-Span (`[THINK]` vs `Answer`) Target-Aligned `D8` Tree8 MTP drafter** (`mtp_dual_d8/`) — achieving **lower held-out NLL (`1.3653 → 1.2642`) and lower blind prose perplexity (`20.7436 → 20.2552`) than the lossless `normal` base model** while running at **`423.34` CUDA decode / `405.51` HTTP tok/s (`27.27 ms` TTFT)** on single-client `prose-en` (`thinking ON`), **`100.0%` (`120/120`)** on **AIME 2025**, **`92.42%`** on **Google IFEval**, **`83.84%`** on **GPQA-Diamond** (`91.71%` non-truncated), **`78.29%`** on **LiveCodeBench v6**, and **`73.00%`** on **AllenAI IFBench**.

---

## Requirements

- **GPU**: 1× NVIDIA RTX PRO 6000 Blackwell (96 GB GDDR7, `SM120a` / compute capability `12.0`; single-GPU residency is ~`65.5–70.3 GiB` depending on page budget and edition with no multi-GPU sharding or CPU offload; minimum VRAM check defaults to `80 GiB`, overrideable via `HBM5_MIN_VRAM_GB` only if free single-GPU VRAM covers residency).
- **CUDA Toolkit**: CUDA 13.0+ with `sm_120a` support in `nvcc` and `cuobjdump` (validated on CUDA 13.0.88).
- **C++ Toolchain & Headers**: GCC/G++ with C++20 support, OpenSSL 3 (`libcrypto.so.3` / `libssl-dev` for overlay SHA-256 verification), `pybind11`, and `nlohmann/json.hpp`:
  ```bash
  # Debian / Ubuntu system headers (or `pip install pybind11` for pybind11)
  sudo apt install nlohmann-json3-dev pybind11-dev libssl-dev
  ```
  Custom header paths can also be supplied via `HBM5_PYBIND11_INCLUDE` and `HBM5_JSON_INCLUDE`.
- **Python**: Python 3.11–3.13 (validated on Python 3.12 with `mistral-common 2.0.0rc1`) with `huggingface_hub[cli]`, `mistral-common>=1.13.1`, `pillow`, `safetensors`, `numpy`, and `torch>=2.4` + `pytest` (CPU PyTorch is used only when the optional Pixtral vision tower encodes inline images or runs offline vision tests).

---

## Quick Start

### 1. Clone, Install Dependencies, Download Weights & Overlays, and Build

```bash
git clone https://github.com/aiueo52/hyperburst-rtxpro6000.git
cd hyperburst-rtxpro6000/mistral5

# Install Python CLI & runtime dependencies (use CPU PyTorch for text/vision tests without pulling extra CUDA wheels)
python3 -m pip install -U "huggingface_hub[cli]" "mistral-common>=1.13.1" pillow pybind11 safetensors numpy pytest
python3 -m pip install -U "torch>=2.4" --index-url https://download.pytorch.org/whl/cpu
python3 -m pip install -e . --no-build-isolation --no-deps  # optional editable package install

# Download base checkpoint (~63.3 GB)
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir /path/to/NemoChonk-Nano-95B-A7B-Preview

# Download public MTP Dual-D8 + hyperloop overlays (~245 MB / 234 MiB) into ./overlays/
hf download aiueo52/Mistral-5-Nano-hyperburst --local-dir ./overlays

# Compile all 12 CUDA (.cu) + 13 C++ (.cpp) units and audit all 608 sm_120a SASS functions (0 spills, 0 cuBLAS)
python3 build_sm120.py --jobs 4 --verify-sass
```

### 2. Launch Server (`http://127.0.0.1:8000/v1`)

```bash
export HBM5_MODEL_PATH=/path/to/NemoChonk-Nano-95B-A7B-Preview
export PYTHONPATH="$PWD/python"

# 1) Flagship: hyperloop (T=2 Tail-8 Looped + Dual-Span D8 Tree8; beats lossless base NLL/PPL at 423 decode / 406 HTTP tok/s)
python3 -m hyperburst_mistral5.server --mode hyperloop

# 2) Fastest 1-pass: hyper (Dual-Span D8 Tree8 on unmodified base weights; 490 decode / 470 HTTP tok/s, c=32 2,014 tok/s)
python3 -m hyperburst_mistral5.server --precision hyper

# 3) Strict lossless reference: normal (stock linear3 MTP; 273 decode / 259 HTTP tok/s)
python3 -m hyperburst_mistral5.server --precision normal
```

### 3. Send an OpenAI Chat or Text Completion Request

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
    "reasoning_effort": "high",
    "temperature": 0.0,
    "messages": [{"role": "user", "content": "Prove that there are infinitely many primes."}]
  }' | python3 -m json.tool
```

- **OpenAI / vLLM / Benchmark Harness Compatibility**:
  - `POST /v1/chat/completions` emits both `reasoning_content` and `reasoning` (in JSON and SSE deltas), unpacks `extra_body` and `chat_template_kwargs` (including `enable_thinking: false` → `reasoning_effort="none"`), accepts any non-empty `model` alias or local checkpoint path, and evaluates `stop` sequences strictly on visible `content` after `[/THINK]` with streaming prefix holdback.
  - `POST /v1/completions` serves untemplated raw `bos=True` base completions (`str`, `list[int]`, or 1-item `list[str]` / `list[list[int]]`) with `stop` holdback and streaming SSE for `lm-eval` (`local-completions`), `evalplus`, and MBPP / HumanEval harnesses.
  - When `max_tokens` / `max_completion_tokens` is omitted or `<= 0` (e.g. `-1`), generation defaults to the full remaining context budget `min(1,048,576, page_count * 64) - prompt_tokens` (allocating KV pages lazily on demand).
  - Automatic thinking budget & loop protection (`--answer-room auto`, plus per-request `answer_room`, `thinking_token_budget`, and `reasoning_budget_tokens`): reserves answer tokens when an explicit `max_tokens` / `max_completion_tokens` cap is supplied and closes degenerate `[THINK]` repetition/rumination loops via prefix-cached `[/THINK]` continuation (`--answer-room 0` disables automatic budget reservation).

> **Security note:** `hyperburst_mistral5.server` restricts `--host` to `127.0.0.1` or `localhost` and serves unauthenticated inference endpoints (`POST /v1/chat/completions`, `POST /v1/completions`, `GET /v1/models`, `GET /health`, `GET /stats`). Do not expose it to untrusted networks without an authenticating reverse proxy.

---

## Verified Speed, Quality & Public Benchmarks (`1× RTX PRO 6000 Blackwell Max-Q`, 300 W)

| benchmark / metric (`1× RTX PRO 6000 Max-Q`, 300 W) | **`hyperloop`** (`--mode hyperloop`, `T=2`) | **`hyper`** (`--precision hyper`, 1-pass) | **`normal`** (`--precision normal`, lossless) |
| --- | ---: | ---: | ---: |
| `prose-en` (think ON, CUDA / HTTP tok/s) | **`423.34` / `405.51`** | **`489.77` / `469.64`** | `272.57` / `258.62` |
| `prose-ja` (think ON, CUDA / HTTP tok/s) | `385.14` / `371.26` | **`486.55` / `470.70`** | `233.31` / `224.88` |
| `All-15` pooled (think ON, CUDA / HTTP tok/s) | **`426.84` / `403.60`** | **`510.99` / `484.80`** | `294.52` / `279.78` |
| `code-edit` (think ON, CUDA / HTTP tok/s) | `640.27` / `556.15` | **`743.54` / `646.72`** | `363.90` / `334.38` |
| `tool-call` (think ON, CUDA / HTTP tok/s) | `609.17` / `346.85` | **`653.45` / `393.25`** | `400.29` / `222.81` |
| `copy/edit` (no-think, CUDA / HTTP tok/s)\* | `895.81` / `750.12` | **`912.25` / `773.90`** | `594.56` / `493.75` |
| Batch `c=4 / c=8 / c=32` (CUDA decode tok/s) | `466.0` / `922.5` / **`1,835.3`** | `552.1` / `1,014.0` / **`2,014.1`** | `487.9` / `817.5` / `2,044.8` |
| TTFT (`prose-en`) | **`27.27 ms`** | **`24.34 ms`** | `46.88 ms` |
| | | | |
| Held-out Gold NLL *(2,412 tok; lower = better)* | **`1.2642`** *(beats base)* | `1.5523` | `1.3653` |
| Blind 10-Passage Prose PPL *(lower = better)* | **`20.2552`** *(beats base)* | `28.7300` | `20.7436` |
| Blind 60-Item Thinking Eval (`EOS`) | **`59 / 60` (`60/60`)** | `59 / 60` (`59/60`) | `59 / 60` (`60/60`) |
| **AIME 2025 I+II** (`30×4 = 120`, `\boxed{}`) | **`100.0%` (`120 / 120`)** | — | — |
| **Google IFEval** (`541`, strict prompt) | **`92.42%` (`500 / 541`)** | — | — |
| **GPQA-Diamond** (`198`, `\boxed{A..D}`) | **`83.84%` (`166 / 198`)** | — | — |
| **LiveCodeBench v6** (`175`, `test6_only`) | **`78.29%` (`137 / 175`)** | — | — |
| **AllenAI IFBench** (`300`, strict prompt) | **`73.00%` (`219 / 300`)** | — | — |

<sub>\* On `copy/edit` (`reasoning_effort="none"`), `hyperloop` and `hyper` wrapped edited code in Markdown code fences, scoring `0/3` on the strict un-fenced raw-Python AST check (`normal` scored `3/3`). On thinking-ON `All-15`, `hyperloop` finished `15/15` (`Edit 3/3, Math 3/3, Tool 3/3`) vs `normal` and `hyper` `14/15`.<br>
Public 5-suite Frontier benchmarks (`1,334/1,334` completed trials, `0` errors) were evaluated on `hyperloop` at `c=6, seed=42, T=1.0, top_p=1.0, min_p=0.005` with `65,536` max completion tokens (`reasoning_effort="max"`) on GPQA-Diamond, AIME 2025, and LiveCodeBench v6 and `32,768` (`reasoning_effort="high"`) on Google IFEval and AllenAI IFBench (`hyper` and `normal` omitted `—`). AIME 2025 reports standard final `\boxed{}` integer accuracy (`120/120 = 100.0%`: `pass@1 = avg@4 = maj@4 = 100.0%`, `0` truncations; legacy strict raw parser `99/120 = 82.50%`); GPQA-Diamond reports single-final `\boxed{A..D}` accuracy (`166/198 = 83.84%`, `166/181 = 91.71%` on non-truncated responses; Mistral 5 Nano emits inline LaTeX `\(\boxed{\mathrm{B}}\)` which an un-delimited regex marks as abstention on `195/198` items). Full per-workload tables & diagnostics: [`../docs/updates/2026-12-21-mistral5-hyperloop.md`](../docs/updates/2026-12-21-mistral5-hyperloop.md).</sub>

---

## Key CLI Options (`python3 -m hyperburst_mistral5.server`)

| Flag | Default | Description |
| --- | --- | --- |
| `--mode hyperloop` | *(unset)* | Enable **`hyperloop`** (`--precision hyper --loop-steps 2 --loop-tail 8 --loop-overlay default`, loading `<overlay-dir>/hyperloop` and `<overlay-dir>/mtp_dual_d8`; fails fast if `hyperloop/manifest.json` is absent unless `--loop-overlay none` is explicitly set). |
| `--precision {normal,turbo,hyper}` | `normal` (`hyper` if `--mode hyperloop`) | Select strict lossless `normal`, lossless-routing `turbo`, or full 1-pass `hyper` stack. |
| `--model-path DIR` | `$HBM5_MODEL_PATH` / `$TARGET_MODEL` | Local `NemoChonk-Nano-95B-A7B-Preview` checkpoint directory. |
| `--overlay-dir DIR` | `$HBM5_OVERLAY_DIR` / `./overlays` | Directory containing `mtp_dual_d8/` and `hyperloop/`. |
| `--host {127.0.0.1,localhost}` | `127.0.0.1` | Loopback bind address. |
| `--port PORT` | `8000` | Listening TCP port. |
| `--capacity N` | `8` | Maximum concurrent active requests (`1..64`; use `32` for `c=32` batch runs). |
| `--page-count N` | `16384` | Physical KV/state pages (`64` tokens/page; `16384` pages = `1,048,576` tokens). |
| `--prefix-snapshots N` | `64` | Number of full FP32 GDP + DSA radix-cache prefix checkpoints (`0..8192`). |
| `--hyper-l2-mib N` | `64` (`hyper` / `hyperloop`) | CUDA L2 persisting cache hint window (`1..80` MiB) for `--precision hyper` / `--mode hyperloop`. |
| `--verifier {linear3,linear6,linear8,tree8,tree16}` | `tree8` (`D8`) / `linear3` (stock) | Speculative verification schedule (`tree8` / `tree16` shared trees up to 4 active clients, auto-fallback to `linear3` at higher concurrency). |
| `--drafter-overlay DIR` | auto `mtp_dual_d8` (`hyper`) / `stock` (`normal`) | Explicit drafter overlay directory (e.g. `./overlays/mtp_dual_d8`), OR a mode name (`stock`, `d6`, `litetree`, `d8`, `litetree_v2`, paired with `--drafter-path ./overlays/mtp_dual_d8`). |
| `--loop-overlay DIR` | auto `hyperloop` (`--mode hyperloop`) | Explicit loop bridge directory, `default`/`hyperloop`, or `none` (zero-gate two-pass). |
| `--vision {cpu,cuda,off}` | `cpu` | Optional 30-layer Pixtral inline base64 image encoder placement. |
| `--answer-room {auto,N}` | `auto` | Reserve answer tokens after `[/THINK]` on explicit `max_tokens` caps and cap runaway `[THINK]` traces (`0` disables automatic budget reservation). |

### Reproducing Non-Default Benchmark Variants

- **Single-client default (`tree8` on `hyperloop` / `hyper`; stock `linear3` on `normal`):** launch with `--mode hyperloop`, `--precision hyper`, or `--precision normal` directly.
- **`Copy/edit OFF · tree16` (`hyperloop` / `hyper`) & `normal` tree variants:**
  ```bash
  # hyperloop / hyper with 16-node tree verifier
  python3 -m hyperburst_mistral5.server --mode hyperloop --verifier tree16 --draft-min-gap 0 --capacity 4
  # normal with D8 tree8 / tree16 drafter overlay (strict lossless target network)
  python3 -m hyperburst_mistral5.server --precision normal --drafter-overlay ./overlays/mtp_dual_d8 --drafter-topology dp --verifier tree8 --capacity 4
  ```
- **Concurrent `Batch c=4 / c=8 / c=32` waves:** add `--capacity 32 --prefix-snapshots 0 --page-count 4096 --prefill-chunk 1024`.

---

## Architecture Overview (`mistral5/`)

- **Zero-cuBLAS, Zero-Spill Native `SM120a` C++20 / CUDA 13 Engine**:
  - **12 CUDA compilation units** and **13 C++20 host units** compiling to **`libhyperburst_mistral5_sm120.so`** (**608 `sm_120a` SASS functions** verified at **`0` bytes stack frame, `0` bytes local memory, `0` `LDL`, and `0` `STL`** by `tools/check_sass.py`, with **0 cuBLAS dependencies**).
  - **`csrc/quant_gemm/`**: Custom `SM120a` block-scaled `MXFP8` (`E4M3` + `UE8M0` per-32 scale) & `E2M1` Tensor-Core linear projections (`QMMA` / `HMMA` / `F2FP`) and fused quantizers.
  - **`csrc/moe/`**: 512-expert Top-10 `MXFP4` Latent-MoE (`3072 → 768 → 4096 → 3072`, squared-ReLU) featuring a **`160-CTA` Tensor-Core `pole_tensor` router/latent projection**, SubMoE root-protected speculative routing, and `T=2` pass-two expert-route reuse.
  - **`csrc/gdp/`**: 32-layer 3-Householder Gated DeltaProduct (`GDP`) linear-attention recurrence with **2-tile 96-CTA paired WY-Householder state propagation**, Programmatic Dependent Launch (`ACQBULK` / `PREEXIT`), and compact short-prompt prefill (cutting TTFT in half).
  - **`csrc/dsa/`**: 8-layer 16:1 NoPE Dynamic Sparse-MQA (`topk=2048`, `FP8` indexer & paged KV cache) with radix prefix snapshot sharing.
  - **`csrc/runtime/`**: Multi-round CUDA Graph `WHILE` speculative decode loop, `0.00 ms` device-pointer Dual-Span (`[THINK]` ID `34` vs `Answer` ID `35`) `D8` adapter switching on single-stream (`c=1`) decode (`72.3 MiB` device-resident adapter banks with a `64–80 MiB` L2 persistence hint; `c=2..4` uses per-request span tree topologies on the base Answer adapter bank), multi-SM compact 262,144-vocab `min_p + top_k + top_p` categorical / target-draw verification from each edition's computed target logits (`normal` computes strict lossless prefix-only target logits; `hyper` and `hyperloop` use accelerated SubMoE speculative expert budgets & direct MXFP8/FP4 projections), and GIL-free C++20 continuous-batching scheduler (`scheduler.cpp`, `bindings.cpp`).

---

## Offline CPU Tests

All Python request/parser/CLI/vision unit tests and C++20 scheduler protocol tests run offline on CPU (`CUDA_VISIBLE_DEVICES=""`) without needing the 63 GB checkpoint on disk:

```bash
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 pytest -p no:cacheprovider -q tests/
```

---

## License

All engine source code in `mistral5/` is licensed under **Apache License 2.0** ([`../LICENSE`](../LICENSE)). Model weights (`mistralai/NemoChonk-Nano-95B-A7B-Preview`) and overlay weights (`aiueo52/Mistral-5-Nano-hyperburst`) are external and governed by the **Mistral 5 Ecosystem Open-Weight License** (see [`../NOTICE`](../NOTICE)).
