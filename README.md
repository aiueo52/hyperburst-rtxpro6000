<p align="center"><img src="docs/images/hyperburst-logo.png" alt="hyperburst" width="600"></p>

# Hyperburst: fast Qwen3.8-Flash-Next on one RTX PRO 6000 Blackwell

[日本語版 README](README.ja.md) ·
[Runnable fork (`flash-next-fast`)](https://github.com/aiueo52/sglang-rtxpro6000/tree/flash-next-fast) ·
[Public MTP head H4](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-MTP-H4)

Engineering notes, patches, benchmarks and launch configs for running **Qwen3.8-Flash-Next (NVFP4)** fast on **one NVIDIA RTX PRO 6000 Blackwell Max-Q (96 GB, 300–325 W)** — built on [jpezzulli/sglang-rtxpro6000](https://github.com/jpezzulli/sglang-rtxpro6000).

## Speed

Measured on the **public fork** (`flash-next-fast`, `2026-12-01`) using 100% public components on one RTX PRO 6000 Max-Q (screen off, `wa` adaptive speculation):

- **Single-stream (`c=1`) decode**: **445.6 tok/s** on BetterBench 0.6.0 with public MTP head [H4](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-MTP-H4) (**391.8 tok/s** with the stock head; up from 130–210 tok/s baseline).
- **4 concurrent requests**: **734.2 tok/s** total (TTFT p50 **93 ms**, 262,144-token context each, 32 GB RAM HiCache).
- **Cold start**: **31.5 s** (`7fc255d`, down from ~170 s; first-ever kernel compile ~25 min).

### Per-genre single-stream decode (`c=1`, greedy, thinking on)

Mean client-side decode tok/s (min–max) over 8 held-out prompts per genre; `normal` and `hyperpro` stock are 3-start means, `hyperpro` + H4 is 1 start:

| Edition + MTP head | Code edit | English prose | Japanese prose | Agent |
|---|---:|---:|---:|---:|
| `normal` + **H4** (public) | **778** (668–877) | **330** (304–423) | **354** (304–496) | **463** (426–492) |
| `normal` + stock | 655 (580–770) | 297 (284–356) | 323 (281–535) | 398 (355–423) |
| `hyperpro` + **H4** (public) | **927** (725–1140) | 313 (300–327) | **373** (321–450) | 448 (408–479) |
| `hyperpro` + stock | 819 (673–1052) | 291 (275–325) | 360 (291–492) | 422 (363–1038) ‡ |

<sub>‡ One agent prompt in 1 of 3 `hyperpro` stock runs thought for all 8,192 tokens at 1,038 tok/s without answering; excluding it gives 396 tok/s. Full BetterBench tables, GSM8K accuracy, acceptance lengths and measurement conditions: [`docs/updates/2026-11-30.md`](docs/updates/2026-11-30.md).</sub>

## Quick start

Follow the upstream [`BUILD.md`](https://github.com/jpezzulli/sglang-rtxpro6000/blob/16e5682aad6e3335f38ec8d5711176278f12a086/BUILD.md) to create and activate the venv (Python 3.12, PyTorch 2.13.0+cu130, CUDA 13 with `nvcc`), then run from the fork (`pip install ./python` is unsupported):

```bash
git clone --branch flash-next-fast https://github.com/aiueo52/sglang-rtxpro6000.git
cd sglang-rtxpro6000
python3 -m pip install flashinfer-python==0.6.17 ninja
python3 tools/assemble_flashinfer.py
export TARGET_MODEL=/path/to/Qwen3.8-Flash-Next-NVFP4   # hyperpro: ThinkingCap overlay dir
CONC=4 FLASH_NEXT_EDITION=normal bash serve-fast.sh wa  # or FLASH_NEXT_EDITION=hyperpro
```

Serves an OpenAI-compatible API at `http://127.0.0.1:8001/v1` (model name `flash-next`). To plug in the faster public [H4 MTP head](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-MTP-H4), see [Using H4 with the fork](docs/updates/2026-11-30.md#using-it-with-the-fork).

### Before you use it

- **GPU & editions**: RTX PRO 6000 Blackwell (96 GB; other sm120 GPUs untested). `normal` uses `RadixArk/Qwen3.8-Flash-Next-NVFP4`; `hyperpro` uses a local ThinkingCap overlay with OEA approximate MoE routing (outputs differ slightly).
- **RAM & VRAM**: ~100 GiB host RAM at default (`FLASH_NEXT_HICACHE_GB=32`, peak 100.5 GiB) and 7 GB VRAM reserved for desktop display (`DISPLAY_RESERVE_GB=7`). Lower RAM/VRAM with `FLASH_NEXT_HICACHE_GB` or `EXPERT_TIER_K` ([guide](docs/updates/2026-10-27.md#requirements-and-how-to-run)).
- **First start**: compiles FlashInfer/SGLang kernels with `nvcc` (~25 min on 12 CPUs, `MAX_JOBS=2`, peak ~20 GiB RAM); cached on subsequent starts.
- **Security**: binds to `127.0.0.1` with unauthenticated inference endpoints. **Do not expose to a network without an authenticating proxy** ([details](docs/updates/2026-10-27.md#server-access-and-redaction)).

## Documentation

| Topic | Links |
|---|---|
| How the speedups work | [`docs/how-it-works.md`](docs/how-it-works.md) · [`docs/optimizations.md`](docs/optimizations.md) · [`docs/roofline.md`](docs/roofline.md) |
| What did not work (rejected ideas) | [`docs/what-did-not-work.md`](docs/what-did-not-work.md) · [`docs/rejected.md`](docs/rejected.md) |
| Latest benchmarks & update history | [`docs/updates/2026-11-30.md`](docs/updates/2026-11-30.md) · [`docs/updates/2026-10-27.md`](docs/updates/2026-10-27.md) · [`docs/timeline.md`](docs/timeline.md) |
| All launcher options & fork README | [Fork `README.md`](https://github.com/aiueo52/sglang-rtxpro6000/blob/7fc255d6592021900e0b0f6aec18b5ee54cc70f8/README.md) · [`docs/updates/2026-10-27.md#requirements-and-how-to-run`](docs/updates/2026-10-27.md#requirements-and-how-to-run) |
| MTP heads & token maps | [H4 on Hugging Face](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-MTP-H4) · [`docs/train-your-own-mtp-head.md`](docs/train-your-own-mtp-head.md) · [`tokenmaps/README.md`](tokenmaps/README.md) |
| Limitations, reproduction & repo map | [`docs/limitations.md`](docs/limitations.md) · [`docs/reproduce.md`](docs/reproduce.md) · [`docs/repository-layout.md`](docs/repository-layout.md) · [`docs/README.md`](docs/README.md) |

## Credits and licenses

**Upstream credits.** Built on **[jpezzulli/sglang-rtxpro6000](https://github.com/jpezzulli/sglang-rtxpro6000)** (`pennyroyal-main-sm120-final`, commit `16e5682aad`) and **FlashInfer 0.6.17**. The Flash-Next model code in that fork (QSA, hyper-connections, PLE, native MTP, memory pool) is adapted from unmerged [SGLang](https://github.com/sgl-project/sglang) PR [#36497](https://github.com/sgl-project/sglang/pull/36497) (Qiaolin-Yu with co-authors ch-wan, ispobock, JustinTong0323, samuellees, YAMY1234, yhyang201, yizhang2077 and zijiexia), with GDN MTP state from PR [#30967](https://github.com/sgl-project/sglang/pull/30967) (RecoverSSM); John Pezzulli contributed the SM120 integration, recovery CUDA graphs, HiCache/NIXL persistence and qualification. Please credit that project first.

**Code & token map licenses.** Code in this repository is under **Apache License 2.0** (`LICENSE`), matching SGLang and FlashInfer (see `NOTICE`). Patch hunks touching files derived from `flash-linear-attention` (MIT) and `causal-conv1d` (BSD-3-Clause) keep their original licenses (`licenses/`, `NOTICE`). The two public token maps (`public_49152.pt`, `public_32768.pt`) and their `.sources.json` files are derived from public datasets including Wikipedia and are licensed under **CC BY-SA 4.0** (not Apache-2.0; see `NOTICE` and the fork's `THIRD_PARTY_NOTICES.md`). The MUSA `fused_add_rms_norm_kernel.mu` and Hunyuan3D `rasterizer.*` / `mesh_processor.cpp` files were removed for licensing reasons and are unavailable in the fork.

**Model weights (not included).** Weights have separate terms — read each model card before use:
- [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/tree/de4b8e4d43b917e7706784d8bb445c9af86a3540) (`de4b8e4`), [bottlecapai/ThinkingCap-Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/bottlecapai/ThinkingCap-Qwen3.8-Flash-Next-NVFP4/tree/df3922b21fc28a8604cc9b31451495690d155194) (`df3922b`), and [aiueo52/Qwen3.8-Flash-Next-MTP-H4](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-MTP-H4/tree/cbae682eb40e1deac2991fd5691ad2a8835d7d15) (`cbae682`): **Qwen Community License 1.0** (not Apache-2.0; includes conditions on some commercial uses).
- [RadixArk/Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/RadixArk/Qwen3.8-Flash-Next-NVFP4/tree/7b719225242aacd3dbd3f9407468c2ee9a9d2594) (`7b71922`): listed as `other`, referring to the source model's terms.

<sub>Much of the implementation and measurement work was performed with AI coding assistants under the author's direction; all numbers were measured on the author's machine.</sub>
