<p align="center"><img src="docs/images/hyperburst-logo.png" alt="hyperburst" width="600"></p>

# Hyperburst: fast Qwen3.8-Flash-Next on one RTX PRO 6000 Blackwell

[日本語版 README](README.ja.md) ·
[Runnable fork (`flash-next-fast`)](https://github.com/aiueo52/sglang-rtxpro6000/tree/flash-next-fast) ·
[Public MTP head H4](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-MTP-H4) ·
[HyperLoop adapters](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-HyperLoop)

Engineering notes, patches, benchmarks and launch configs for running **Qwen3.8-Flash-Next (NVFP4)** fast on **one NVIDIA RTX PRO 6000 Blackwell Max-Q (96 GB, 300–325 W)** — built on [jpezzulli/sglang-rtxpro6000](https://github.com/jpezzulli/sglang-rtxpro6000).

## Speed

### Latest v5 & `hyperloop` v5 results (`2026-12-07`, fork [`29c4bb9f9`](https://github.com/aiueo52/sglang-rtxpro6000/commit/29c4bb9f90dfea5f98ee48cbf939dfe6e8edfa1e))

Single-stream (`c=1`) and concurrent decode on one RTX PRO 6000 Max-Q (`CONC=4`/`CONC=8`, 32 GB RAM HiCache, screen off, `wa` adaptive speculation, measured with the author's fine-tuned MTP head & token maps; all v4 + v5 + `hyperloop` v5 engine optimizations are live in fork `29c4bb9f9`). **Thinking-OFF copy/edit (`Hybrid PLD W=32`) and Thinking-ON `fnbench` are measured and reported separately** (greedy):

| Edition | Copy/Edit **Thinking OFF** (`verbatim` / `ce04_nothink`) | `fnbench` **Thinking ON**: `code-edit` | `agent-loop` | `prose-en` | `prose-ja` | BetterBench `c=4` / `c=8` |
|---|---:|---:|---:|---:|---:|---:|
| `normal` *(strict)* | **1,547** / **1,475** tok/s | **787** tok/s | **480** tok/s | **310** tok/s | **325** tok/s | **724** / **715** tok/s |
| `hyperpro` | **2,315** / **2,177** tok/s | **1,161** tok/s | **689** tok/s | **427** tok/s | **584** tok/s | **1,115** / **1,426** tok/s *(`CONC=8`)* |
| `hyperloop` *(non-pro, `T=2`)* | **1,705** tok/s | **991** tok/s *(+`ThinkGuard`: **1,291**)* | **513** *(+`TG`: **561**)* | **443** *(+`TG`: **472**)* | **669*** *(see audit)* | — |

<sub>\* `hyperloop` `prose-ja` tok/s includes acceptance inflation during 6K greedy repetition and is not healthy prose throughput; see the honest 6K `prose-ja` audit below and in [`docs/updates/2026-12-07-v5-hyperloop.md`](docs/updates/2026-12-07-v5-hyperloop.md).</sub>

- **Default-ON v4 (7 tracks) + v5 SM120 engine (`2026-12-07`, [`docs/updates/2026-12-07-v5-hyperloop.md`](docs/updates/2026-12-07-v5-hyperloop.md))**:
  - **Boot time (warm vs cold explicitly separated):** Warm page-cache boot (OS RAM page cache → PCIe Gen5×16 `22.4 GiB/s`, auto-guarded at `MemTotal >= 180 GiB` / cgroup `>= 180 GiB`) finishes in **`14.5–15.9 s`** (`hyperpro` `14.57–14.95 s`, `normal` `14.51–15.86 s`, first request `0.077–0.132 s`). Cold / pure `O_DIRECT` boot (or `<180 GiB` cgroup fallback) finishes in **`18.8 s`** (`18.83 s`, first request `0.123 s`). `minigun32` boots in **24.3 s** warm.
  - **Concurrency, prefill & strict `normal` parity:** `hyperpro` (`CONC=8`) reaches **1,425.6 tok/s** on BetterBench `c=8` (`step_probe bs=8` peak **1,711.3 tok/s**), TTFT p50 **66–68 ms**, 32K/64K prefill **17.6k / 17.1k tok/s**, GSM8K **194/200**, 2×48K VT **1.000** (`CONC=4`; `0.900` at `CONC=8`). Strict **`normal`** keeps all approximate v4/v5 decode kernels isolated OFF (`sub5ms=0`, `MoE v3=0`, `PolicyError=0`) and preserves **GSM8K 197/200**, **2×48K VT 1.000**, and **1×250K VT 1.000** (`32K/64K` prefill **15.6k / 15.3k tok/s**, TTFT p50 **63–64 ms**). `minigun32` (`K=368`) reaches **1,933 tok/s** `code c=32` (`GSM8K 195/200`).
  - **Opt-in v5 features (default OFF):**
    - `SGLANG_THINK_GUARD=1` (`ThinkGuard-CUSUM` + `DRY-Spec`, default `dry_scope=think_only`, `0.27 µs/step` fast-skip outside `<think>`): lifts `coding_think 60` (`c=4`) to **56/60 (+11.7 pp, `truncs 9→0`)** on `normal` and **59/60 (98.3%, `truncs 15→0`, 1.22× wall)** on `hyperpro` (`+ASC-Think`: **1.34×** wall, `<think> −33.3%`), with `0` GSM8K interventions.
    - `SGLANG_PLE_Q4=1` (CPU 4-bit Gaussian Lloyd-Max N-gram PLE PTQ): compresses the `51.20 GB` PLE table to **`26.24 GB` (−48.75% PLE RAM, `0` extra VRAM)** (`super` GSM8K **196/200**, 2×48K VT **1.000**).
    - `SGLANG_SM120_SUB4BIT_MOE=1` (experimental `minigun32` decode opt-in): hybrid 3-bit `E2M1-ODD` + NVFP4 Super-Experts (`−15.11 GiB` MoE VRAM) gives **512/512 resident** `minigun32` (`0` PCIe misses, `c=32` **2,128 tok/s**, 2×48K VT **1.000**; decode-only trade-off: `GSM8K 194/200`, `M>64` prefill `~3.6K tok/s`).
  - **Honest `hyperloop` v5 6K `prose-ja` audit:** Even the **unmodified `T=1` base control** collapses on **7/8** greedy 6K `prose-ja` prompts (`、、` comma runaway). Opt-in `DRY-Spec` (`dry_scope=all, allow=8`) eradicates 512-token-window repetition (**`8/8 → 0/8`** on `hyperloop`, `6/8` natural `finish=stop`, `prose-en` `1/4 → 3/4 HEALTHY`), while strict `zlib_tail >= 0.25` on 6K `prose-ja` remains **2/8** (with non-greedy sampling) due to 730–910-char long-period loops beyond the 512-token window.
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
CONC=4 FLASH_NEXT_EDITION=normal bash serve-fast.sh wa  # strict lossless; or FLASH_NEXT_EDITION=hyperpro (CONC=4|8)

# Optional v5 opt-in flags (default OFF):
#   SGLANG_THINK_GUARD=1           (ThinkGuard-CUSUM + DRY-Spec; default think_only)
#   SGLANG_PLE_Q4=1                (CPU 4-bit N-gram PLE PTQ, -48.75% PLE RAM)
#   SGLANG_SM120_SUB4BIT_MOE=1     (experimental minigun32 512/512 3-bit MoE residency)

# hyperloop v5 (non-pro standard base + Looped Transformer + v5 accuracy guards):
hf download aiueo52/Qwen3.8-Flash-Next-HyperLoop --local-dir ./hyperloop-adapters
export LOOP_ADAPTER_DIR=./hyperloop-adapters
CONC=4 FLASH_NEXT_EDITION=hyperloop bash serve-fast.sh wa  # LOOP_PRESET=synth (default, T=2) | rlvr2 (T=3) | s1b2k (T=3)
# minigun32 (experimental 32-stream, pinned expert tier + packed MXFP4 KV):
bash serve-fast.sh minigun32
```

Serves an OpenAI-compatible API at `http://127.0.0.1:8001/v1` (model name `flash-next`). All SM120 CUDA/C++ extensions auto-JIT-compile into `$SGLANG_JIT_CACHE_DIR` on first start. To plug in the faster public [H4 MTP head](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-MTP-H4), see [Using H4 with the fork](docs/updates/2026-11-30.md#using-it-with-the-fork).

### Before you use it

- **GPU**: RTX PRO 6000 Blackwell (96 GB; other sm120 GPUs untested).
- **RAM & VRAM**: ~100 GiB host RAM at default (`FLASH_NEXT_HICACHE_GB=32`, peak 100.5 GiB; set `SGLANG_PLE_Q4=1` to cut PLE RAM by `25 GB`, or lower `FLASH_NEXT_HICACHE_GB`/`EXPERT_TIER_K`) and 7 GB VRAM reserved for desktop display (`DISPLAY_RESERVE_GB=7`; [guide](docs/updates/2026-10-27.md#requirements-and-how-to-run)). Warm page-cache MoE bulk loading auto-enables only when `MemTotal >= 180 GiB`, `MemAvailable >= 120 GiB`, and cgroup `memory.max >= 180 GiB` (otherwise falls back to `O_DIRECT`).
- **First start**: compiles FlashInfer/SGLang/SM120 kernels with `nvcc` (~25 min on 12 CPUs, `MAX_JOBS=2`, peak ~20 GiB RAM); cached on subsequent starts.
- **Security**: binds to `127.0.0.1` with unauthenticated inference endpoints. **Do not expose to a network without an authenticating proxy** ([details](docs/updates/2026-10-27.md#server-access-and-redaction)).

## Editions

| Name | Design goal | What it enables |
|---|---|---|
| **`normal`** | **Strict non-degrading baseline** | FP8 dense/KV + exact lossless SM120 speedups only (`PRUNE_TAU=0`, `SGLANG_GDN_QKVZ_NVFP4=0`, lossless BF16 HC prefill, exact SM120 low-M MoE v2.6 deterministic FP32 finalize, lossless Hybrid PLD `W=32`, SM120 draft-fast + CUDA 13 `WHILE`). All approximate v4/v5 kernels stay OFF; preserves **GSM8K 197/200**, **2×48K** & **1×250K needle VT 1.000**. |
| **`super`** | **Practical speedups (no OEA)** | Adds `PRUNE_TAU=0.08`, RHT-256 MSE 4-bit dense (`d4_rht`), H22 hybrid `lm_head`, FP8 HC prefill, SM120 low-M MoE v2.6 det, and Hybrid PLD `W=32` without approximate MoE routing (`OEA=0`). |
| **`hyper`** / **`hyperpro`** | **Full v4+v5 SM120 stack** | `d4_rht` + H22 49K `lm_head` + unified 32K+256 draft head + SM120 low-M MoE v2.6 det (`M<=64`) + v5 native FP4×FP4 `OMMA.SF.16864` MoE v3 (`M>=16`) + 1-launch NVFP4 Shared Expert + 1-launch GDN `qkvz+ba` (`M<=8`) + 0-atomic `out_proj v4` (`M<=4`) + SM120 draft-fast + CUDA 13 `WHILE` + Hybrid PLD `W=32` + Poisson batch Q14 L-OEA (`bs=1..8`) + fast prefill & boot. The **`pro`** suffix applies the [ThinkingCap](https://huggingface.co/bottlecapai/ThinkingCap-Qwen3.8-Flash-Next-NVFP4) weight overlay. |
| **`hyperloop`** | **Shorter `<think>` + higher coding accuracy (non-pro)** | Standard `RadixArk` base + v4+v5 engine with 64L/80L accuracy guards (`PRUNE_TAU=0`, `L1_guard_p2_k4`, exact W4A16 MoE v2.6 det, SE CUDA guard) + Triton fused cross-pass/LoRA kernels + Hybrid PLD `W=32` + Looped Transformer (`T=2`/`T=3`, [HyperLoop adapters](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-HyperLoop); FP8 KV at `CONC<=4, T=2`, packed RHT-256 MXFP4 KV at `CONC>=8` or `T>=3`). Cuts coding `<think>` tokens by 58–72%, raises coding pass rate (`71.7% → 96.7–98.3%`), and pairs cleanly with opt-in `SGLANG_THINK_GUARD=1` ([v5 notes](docs/updates/2026-12-07-v5-hyperloop.md) · [v3 adapter notes](docs/updates/2026-12-03-hyperloop.md)). |
| **`minigun`** / **`minigun32`** *(experimental)* | **High-concurrency 16/32-stream** | Pinned MoE expert tiering (`ExpertTierBulkLoader`, `K=416/368`) + SM120 low-M MoE (`M<=64`) + route-only Q14 L-OEA + sparse high-BS graphs + packed MXFP4 KV (~1.7M KV tokens, 24.3 s warm boot, 1,933 tok/s `code c=32`). Opt-in `SGLANG_SM120_SUB4BIT_MOE=1` enables 512/512 3-bit residency (`2,128 tok/s` `c=32`, decode-focused). |

<sub>Public fork [`29c4bb9f9`](https://github.com/aiueo52/sglang-rtxpro6000/commit/29c4bb9f90dfea5f98ee48cbf939dfe6e8edfa1e) (`flash-next-fast`) ships all five editions (`normal`, `super`, `hyper`, `hyperpro`, `hyperloop`), `minigun`/`minigun32`, and all opt-in v5 flags.</sub>

## Documentation

| Topic | Links |
|---|---|
| How the speedups work | [`docs/how-it-works.md`](docs/how-it-works.md) · [`docs/optimizations.md`](docs/optimizations.md) · [`docs/roofline.md`](docs/roofline.md) |
| What did not work (rejected ideas) | [`docs/what-did-not-work.md`](docs/what-did-not-work.md) · [`docs/rejected.md`](docs/rejected.md) |
| Public-fork benchmarks & update history | [`docs/updates/2026-12-07-v5-hyperloop.md`](docs/updates/2026-12-07-v5-hyperloop.md) · [`docs/updates/2026-12-04-v3-full10.md`](docs/updates/2026-12-04-v3-full10.md) · [`docs/updates/2026-12-03-hyperloop.md`](docs/updates/2026-12-03-hyperloop.md) · [`docs/updates/2026-11-30.md`](docs/updates/2026-11-30.md) · [`docs/updates/2026-10-27.md`](docs/updates/2026-10-27.md) · [`docs/timeline.md`](docs/timeline.md) |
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
