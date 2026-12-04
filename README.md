<p align="center"><img src="docs/images/hyperburst-logo.png" alt="hyperburst" width="600"></p>

# Hyperburst: fast Qwen3.8-Flash-Next on one RTX PRO 6000 Blackwell

[日本語版 README](README.ja.md) ·
[Runnable fork (`flash-next-fast`)](https://github.com/aiueo52/sglang-rtxpro6000/tree/flash-next-fast) ·
[Public MTP head H4](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-MTP-H4) ·
[HyperLoop adapters](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-HyperLoop)

Engineering notes, patches, benchmarks and launch configs for running **Qwen3.8-Flash-Next (NVFP4)** fast on **one NVIDIA RTX PRO 6000 Blackwell Max-Q (96 GB, 300–325 W)** — built on [jpezzulli/sglang-rtxpro6000](https://github.com/jpezzulli/sglang-rtxpro6000).

## Speed

### Latest 4-genre & BetterBench results (`2026-12-04`, fork [`6398fe0`](https://github.com/aiueo52/sglang-rtxpro6000/commit/6398fe0a0))

Single-stream (`c=1`) decode on one RTX PRO 6000 Max-Q (`CONC=4`, 32 GB RAM HiCache, screen off, `wa` adaptive speculation, measured with the author's fine-tuned MTP head & token maps; all engine optimizations are live in fork `6398fe0`). 4-genre cells are mean client-side tok/s (min–max) over 8 held-out prompts per genre (greedy, thinking on); BetterBench 0.6.0 is the weighted `c=1` decode median across 8 categories:

| Edition | Code edit | English prose | Japanese prose | Agent | BetterBench `c=1` |
|---|---:|---:|---:|---:|---:|
| `normal` *(strict)* | **742** (690–783) | **289** (281–299) | **317** (285–397) | **445** (415–465) | **425.2** tok/s |
| `hyperpro` | **1,065** (1030–1094) | **434** (389–511) | **507** (419–555) | **561** (509–616) | **574.6** tok/s |
| `hyperloop` *(non-pro, `T=2`)* | **484** (453–507) | **264** (225–303) | **346** (174–507) | **322** (305–365) | — |

- **Concurrency, prefill, start-up & quality (`2026-12-04`, [`docs/updates/2026-12-04-v3-full10.md`](docs/updates/2026-12-04-v3-full10.md))**:
  - `hyperpro` reaches **1,065 tok/s** mean on `code-edit` (every held-out prompt >1,000 tok/s, median **1,067 tok/s**), **909.7 tok/s** at 4 concurrent (`c=8` **903.3 tok/s**), TTFT p50 **93 ms**, 32K/64K prefill **14.8k / 14.7k tok/s**, start-up **22.4 s** (first request `0.135 s`), GSM8K **195/200**, 2×48K needle VT **1.000**.
  - Strict `normal` reaches **665.3 tok/s** at 4 concurrent, 32K/64K prefill **14.6k / 14.5k tok/s**, start-up **22.2 s** (`0.153 s` first request), GSM8K **197/200**, 2×48K & 1×250K needle VT **1.000**.
  - `hyperloop` (`SYNTH T=2`) gains **+6.8–9.2%** step speed across all 4 genres and **−12.3%** `code-edit` TTFT on top of its −72% `<think>` reduction; experimental `minigun32` boots in **30.8 s**.
- **Public-assets baseline (`7fc255d`, 100% public components + [H4 head](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-MTP-H4))**: BetterBench `c=1` **445.6 tok/s** (stock head 391.8 tok/s), 4 concurrent **734.2 tok/s**, cold start **31.5 s** — full public-only tables in [`docs/updates/2026-11-30.md`](docs/updates/2026-11-30.md).
- Baseline before optimization: **130–210 tok/s** (`c=1`).

## Quick start

Follow the upstream [`BUILD.md`](https://github.com/jpezzulli/sglang-rtxpro6000/blob/16e5682aad6e3335f38ec8d5711176278f12a086/BUILD.md) to create and activate the venv (Python 3.12, PyTorch 2.13.0+cu130, CUDA 13 with `nvcc`), then run from the fork (`pip install ./python` is unsupported):

```bash
git clone --branch flash-next-fast https://github.com/aiueo52/sglang-rtxpro6000.git
cd sglang-rtxpro6000
python3 -m pip install flashinfer-python==0.6.17 ninja
python3 tools/assemble_flashinfer.py
export TARGET_MODEL=/path/to/Qwen3.8-Flash-Next-NVFP4   # hyperpro: ThinkingCap overlay dir
CONC=4 FLASH_NEXT_EDITION=normal bash serve-fast.sh wa  # or FLASH_NEXT_EDITION=hyperpro

# hyperloop (non-pro standard base + Looped Transformer + packed MXFP4 KV):
hf download aiueo52/Qwen3.8-Flash-Next-HyperLoop --local-dir ./hyperloop-adapters
export LOOP_ADAPTER_DIR=./hyperloop-adapters
CONC=4 FLASH_NEXT_EDITION=hyperloop bash serve-fast.sh wa  # LOOP_PRESET=synth (default, T=2) | rlvr2 (T=3) | s1b2k (T=3)
# minigun32 (experimental 32-stream, pinned expert tier + packed MXFP4 KV):
bash serve-fast.sh minigun32
```

Serves an OpenAI-compatible API at `http://127.0.0.1:8001/v1` (model name `flash-next`). To plug in the faster public [H4 MTP head](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-MTP-H4), see [Using H4 with the fork](docs/updates/2026-11-30.md#using-it-with-the-fork).

### Before you use it

- **GPU**: RTX PRO 6000 Blackwell (96 GB; other sm120 GPUs untested).
- **RAM & VRAM**: ~100 GiB host RAM at default (`FLASH_NEXT_HICACHE_GB=32`, peak 100.5 GiB) and 7 GB VRAM reserved for desktop display (`DISPLAY_RESERVE_GB=7`). Lower RAM/VRAM with `FLASH_NEXT_HICACHE_GB` or `EXPERT_TIER_K` ([guide](docs/updates/2026-10-27.md#requirements-and-how-to-run)).
- **First start**: compiles FlashInfer/SGLang kernels with `nvcc` (~25 min on 12 CPUs, `MAX_JOBS=2`, peak ~20 GiB RAM); cached on subsequent starts.
- **Security**: binds to `127.0.0.1` with unauthenticated inference endpoints. **Do not expose to a network without an authenticating proxy** ([details](docs/updates/2026-10-27.md#server-access-and-redaction)).

## Editions

| Name | Design goal | What it enables |
|---|---|---|
| **`normal`** | **Strict non-degrading baseline** | FP8 dense/KV + exact lossless SM120 speedups only (`PRUNE_TAU=0`, `SGLANG_GDN_QKVZ_NVFP4=0`, lossless BF16 HC prefill). Preserves long-context fidelity (250K needle `1.000`). |
| **`super`** | **Practical speedups (no OEA)** | Adds `PRUNE_TAU=0.08`, RHT-256 MSE 4-bit dense (`d4_rht`), H22 hybrid `lm_head`, and FP8 HC prefill without approximate MoE routing (`OEA=0`). |
| **`hyper`** / **`hyperpro`** | **Aggressive tok/s push (>1,000 tok/s)** | Full SM120 stack: `d4_rht` + H22 49K dual-stream `lm_head` + unified 32K+256 4-in-1 draft head + SM120 low-M NVFP4 Fused MoE (`SGLANG_SM120_LOWM_MOE=1`) + in-prologue Q14 batch-consensus L-OEA (`L4_guard_k6_k3_cons`, `bs=1..8`) + fused RHT-256/QSA/HC kernels. The **`pro`** suffix applies the [ThinkingCap](https://huggingface.co/bottlecapai/ThinkingCap-Qwen3.8-Flash-Next-NVFP4) weight overlay. |
| **`hyperloop`** | **Shorter `<think>` + higher coding accuracy (non-pro)** | Standard `RadixArk` base (no ThinkingCap) + full `hyper` v3 kernel stack + real-packed `RHT-256 + OCP MXFP4` KV (`-29%` KV VRAM at `T=2` vs FP8 `T=1`) + Looped Transformer (`T=2`/`T=3`, [HyperLoop adapters](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-HyperLoop)). Cuts coding `<think>` tokens by 58–72%, raises coding pass rate (`71.7% → 96.7–98.3%`), and finishes **1.38–1.89× faster** wall-clock ([notes](docs/updates/2026-12-03-hyperloop.md)). |
| **`minigun`** / **`minigun32`** *(experimental)* | **High-concurrency 16/32-stream** | Pinned MoE expert tiering (`ExpertTierBulkLoader`, `K=416/368`) + sparse high-BS graphs + packed 4-bit MXFP4 KV cache (~1.7M KV tokens on one 96 GB GPU, 30.8 s start-up). |

<sub>Public fork [`6398fe0`](https://github.com/aiueo52/sglang-rtxpro6000/commit/6398fe0a0) (`flash-next-fast`) ships all five editions (`normal`, `super`, `hyper`, `hyperpro`, `hyperloop`) and the `minigun`/`minigun32` profiles.</sub>

## Documentation

| Topic | Links |
|---|---|
| How the speedups work | [`docs/how-it-works.md`](docs/how-it-works.md) · [`docs/optimizations.md`](docs/optimizations.md) · [`docs/roofline.md`](docs/roofline.md) |
| What did not work (rejected ideas) | [`docs/what-did-not-work.md`](docs/what-did-not-work.md) · [`docs/rejected.md`](docs/rejected.md) |
| Public-fork benchmarks & update history | [`docs/updates/2026-12-04-v3-full10.md`](docs/updates/2026-12-04-v3-full10.md) · [`docs/updates/2026-12-03-hyperloop.md`](docs/updates/2026-12-03-hyperloop.md) · [`docs/updates/2026-11-30.md`](docs/updates/2026-11-30.md) · [`docs/updates/2026-10-27.md`](docs/updates/2026-10-27.md) · [`docs/timeline.md`](docs/timeline.md) |
| All launcher options & fork README | [Fork `README.md`](https://github.com/aiueo52/sglang-rtxpro6000/blob/flash-next-fast/README.md) · [`docs/updates/2026-10-27.md#requirements-and-how-to-run`](docs/updates/2026-10-27.md#requirements-and-how-to-run) |
| MTP heads & token maps | [H4 on Hugging Face](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-MTP-H4) · [`docs/train-your-own-mtp-head.md`](docs/train-your-own-mtp-head.md) · [`tokenmaps/README.md`](tokenmaps/README.md) |
| Limitations, reproduction & repo map | [`docs/limitations.md`](docs/limitations.md) · [`docs/reproduce.md`](docs/reproduce.md) · [`docs/repository-layout.md`](docs/repository-layout.md) · [`docs/README.md`](docs/README.md) |

## Credits and licenses

**Upstream credits.** Built on **[jpezzulli/sglang-rtxpro6000](https://github.com/jpezzulli/sglang-rtxpro6000)** (`pennyroyal-main-sm120-final`, commit `16e5682aad`) and **FlashInfer 0.6.17**. The Flash-Next model code in that fork (QSA, hyper-connections, PLE, native MTP, memory pool) is adapted from unmerged [SGLang](https://github.com/sgl-project/sglang) PR [#36497](https://github.com/sgl-project/sglang/pull/36497) (Qiaolin-Yu with co-authors ch-wan, ispobock, JustinTong0323, samuellees, YAMY1234, yhyang201, yizhang2077 and zijiexia), with GDN MTP state from PR [#30967](https://github.com/sgl-project/sglang/pull/30967) (RecoverSSM); John Pezzulli contributed the SM120 integration, recovery CUDA graphs, HiCache/NIXL persistence and qualification. Please credit that project first.

**Code & token map licenses.** Code in this repository is under **Apache License 2.0** (`LICENSE`), matching SGLang and FlashInfer (see `NOTICE`). Patch hunks touching files derived from `flash-linear-attention` (MIT) and `causal-conv1d` (BSD-3-Clause) keep their original licenses (`licenses/`, `NOTICE`). The two public token maps (`public_49152.pt`, `public_32768.pt`) and their `.sources.json` files are derived from public datasets including Wikipedia and are licensed under **CC BY-SA 4.0** (not Apache-2.0; see `NOTICE` and the fork's `THIRD_PARTY_NOTICES.md`). The MUSA `fused_add_rms_norm_kernel.mu` and Hunyuan3D `rasterizer.*` / `mesh_processor.cpp` files were removed for licensing reasons and are unavailable in the fork.

**Model weights (not included).** Weights have separate terms — read each model card before use:
- [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/tree/de4b8e4d43b917e7706784d8bb445c9af86a3540) (`de4b8e4`), [bottlecapai/ThinkingCap-Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/bottlecapai/ThinkingCap-Qwen3.8-Flash-Next-NVFP4/tree/df3922b21fc28a8604cc9b31451495690d155194) (`df3922b`), [aiueo52/Qwen3.8-Flash-Next-MTP-H4](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-MTP-H4/tree/cbae682eb40e1deac2991fd5691ad2a8835d7d15) (`cbae682`), and [aiueo52/Qwen3.8-Flash-Next-HyperLoop](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-HyperLoop/tree/30e00b4e1608aa2a80cb332aa312260f9a1537f5) (`30e00b4`): **Qwen Community License 1.0** (not Apache-2.0; includes conditions on some commercial uses).
- [RadixArk/Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/RadixArk/Qwen3.8-Flash-Next-NVFP4/tree/7b719225242aacd3dbd3f9407468c2ee9a9d2594) (`7b71922`): listed as `other`, referring to the source model's terms.

<sub>Much of the implementation and measurement work was performed with AI coding assistants under the author's direction; all numbers were measured on the author's machine.</sub>
