<p align="center"><img src="docs/images/hyperburst-logo.png" alt="hyperburst" width="600"></p>

# hyperburst: fast Mistral 5 Nano (`95B-A7B`) & Qwen3.8-Flash-Next on one RTX PRO 6000 Blackwell

[日本語版 README](README.ja.md) ·
[Mistral 5 Nano Engine (`mistral5/`)](mistral5/) ·
[Mistral 5 Overlays (`Mistral-5-Nano-hyperburst`)](https://huggingface.co/aiueo52/Mistral-5-Nano-hyperburst) ·
[Qwen3.8 Fork (`flash-next-fast`)](https://github.com/aiueo52/sglang-rtxpro6000/tree/flash-next-fast) ·
[Qwen3.8 MTP H4](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-MTP-H4) ·
[Qwen3.8 HyperLoop](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-HyperLoop)

Native `SM120a` engines, kernels, speculative/looped adapters, and verified benchmarks for running **Mistral 5 Nano Preview (`NemoChonk-Nano-95B-A7B-Preview`, 95.2B-A6.7B)** — via our standalone C++20 / CUDA 13 engine **[`hyperburst` & `hyperloop` in `mistral5/`](mistral5/)** — and **Qwen3.8-Flash-Next (NVFP4)** — built on [jpezzulli/sglang-rtxpro6000](https://github.com/jpezzulli/sglang-rtxpro6000) — on **one NVIDIA RTX PRO 6000 Blackwell Max-Q (96 GB, 300–325 W)**.

---

## NEW (`2026-12-21`): `hyperburst` & `hyperloop` (`Mistral 5 Nano Preview` on 1× RTX PRO 6000)

**Full technical report & benchmark diagnostics:** [`docs/updates/2026-12-21-mistral5-hyperloop.md`](docs/updates/2026-12-21-mistral5-hyperloop.md) · **Standalone C++20/CUDA 13 engine:** [`mistral5/`](mistral5/) · **Public overlays:** [`aiueo52/Mistral-5-Nano-hyperburst`](https://huggingface.co/aiueo52/Mistral-5-Nano-hyperburst)

- **`hyperloop` (`--mode hyperloop`, Rank-256 Residual-Gate `T=2` Tail-8 Looped Transformer + Dual-Span `D8` Tree8):** Iterates sublayers `64..71` twice (`~0.86 ms` extra round cost with expert-route reuse), achieving **lower held-out Gold NLL (`1.3653 → 1.2642`, `-0.1011`) and lower blind 10-passage Prose Perplexity (`20.7436 → 20.2552`, `-0.4884`) than the strict lossless `normal` base model**, `59/60` (`EOS 60/60`) on Blind Thinking Eval, and `15/15` (`Math 3/3`) on live serving while running at **`423.34` CUDA decode / `405.51` HTTP tok/s (`27.27 ms` TTFT)** on single-client `prose-en` (`thinking ON`) and **`1,835.3` CUDA tok/s** at `c=32`.
- **`hyper` (`--precision hyper`, 1-pass Dual-Span `[THINK]` vs `Answer` `D8` Tree8):** Runs directly on unmodified `mistralai/NemoChonk-Nano-95B-A7B-Preview` base weights (per our `Editions` convention, `pro` is reserved for external ThinkingCap base weight overlays) at **`489.77` CUDA decode / `469.64` HTTP tok/s (`24.34 ms` TTFT)** on `prose-en` (`thinking ON`), **`510.99` decode / `484.80` HTTP tok/s** across `All-15`, **`743.54` decode tok/s** on `code-edit`, **`912.25` decode / `773.90` HTTP tok/s** on no-think `copy/edit`, and **`2,014.1` CUDA decode tok/s** at `c=32`.
- **100% Custom `SM120a` C++20 / CUDA 13 Engine (`0` cuBLAS):** **608 / 608** `sm_120a` SASS functions verified at **`0` stack / `0` spill / `0` `LDL` / `0` `STL`**, featuring `160-CTA` Tensor-Core `pole_tensor` Latent-MoE, 2-tile 96-CTA paired `GDP` WY-Householder + PDL, `0.00 ms` in-graph Dual-Span `[THINK]`/`Answer` adapter pointer switching (`c=1`), multi-SM compact non-greedy sampling, and compact short-prompt prefill.
- **5-Suite Public Frontier Benchmark (`hyperloop`, `1,334/1,334` completed trials, `0` errors):** **AIME 2025 I+II `100.0%` (`120/120` across 4 repeats, `0` truncations)**, **Google IFEval `92.42%` (`500/541`)**, **GPQA-Diamond `83.84%` (`166/198`; `91.71%` [`166/181`] non-truncated)**, **LiveCodeBench v6 `78.29%` (`137/175`)**, and **AllenAI IFBench `73.00%` (`219/300`)**.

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

<sub>\* On `copy/edit` (`reasoning_effort="none"`), `hyperloop` and `hyper` wrapped edited functions in Markdown code fences (`0/3` on strict raw un-fenced AST parse vs `normal` `3/3`); on thinking-ON `All-15`, `hyperloop` finished `15/15` (`Math 3/3`) vs `hyper` and `normal` `14/15`. Public 5-suite Frontier benchmarks were evaluated on `hyperloop` at `c=6, seed=42, T=1.0, top_p=1.0, min_p=0.005` with `65,536` max completion tokens (`reasoning_effort="max"`) on GPQA-Diamond, AIME 2025, and LiveCodeBench v6 and `32,768` (`reasoning_effort="high"`) on IFEval and IFBench (`hyper` and `normal` omitted `—`). AIME 2025 reports standard final `\boxed{}` integer accuracy (`120/120 = 100.0%`: `pass@1 = avg@4 = maj@4 = 100.0%`, `0` truncations; legacy raw parser `99/120 = 82.50%`); GPQA-Diamond reports single-final `\boxed{A..D}` accuracy (`166/198 = 83.84%`, `166/181 = 91.71%` non-truncated; Mistral 5 Nano formats inline LaTeX `\(\boxed{\mathrm{B}}\)` which an un-delimited regex misses on `195/198` items). Full tables & diagnostics: [`docs/updates/2026-12-21-mistral5-hyperloop.md`](docs/updates/2026-12-21-mistral5-hyperloop.md).</sub>

### `hyperburst` Quick Start (`Mistral 5 Nano Preview`)

```bash
git clone https://github.com/aiueo52/hyperburst-rtxpro6000.git
cd hyperburst-rtxpro6000/mistral5
python3 -m pip install -U "huggingface_hub[cli]" "mistral-common>=1.13.1" pillow pybind11 safetensors numpy
python3 -m pip install -U "torch>=2.4" --index-url https://download.pytorch.org/whl/cpu
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir /path/to/NemoChonk-Nano-95B-A7B-Preview
hf download aiueo52/Mistral-5-Nano-hyperburst --local-dir ./overlays
python3 build_sm120.py --jobs 4 --verify-sass

export HBM5_MODEL_PATH=/path/to/NemoChonk-Nano-95B-A7B-Preview
export PYTHONPATH="$PWD/python"
python3 -m hyperburst_mistral5.server --mode hyperloop      # flagship T=2 looped (or --precision hyper / --precision normal)
```

---

## Qwen3.8-Flash-Next speed (v6 & `hyperloop` v6)

### Latest v6 & `hyperloop` v6 release (`2026-12-09`, fork [`31d982ca5`](https://github.com/aiueo52/sglang-rtxpro6000/commit/31d982ca5e5252ea49348dabae8688f663aa30fb))

**What's new in v6 ([full EN update](docs/updates/2026-12-09-v6.md)):**
- **Long-range multi-turn tool-call forensics, C5F clean CTA EXIT (all 111 PDL sites) & `HB_STABLE_TOOLCALL=1`:** Built `bench/toolcall_long_stability.py` (4 scenarios, 24–28 turns, 54K–95.9K ctx, 5 sampling modes) and eradicated SM120 Blackwell `PREEXIT` inter-warp PDL races across **all 111 kernel-exit PDL sites** (64 Triton `pdl_trigger` + 47 CUDA `pdl_finish_cta` across all 5 SM120 `.cu` files, unified on **C5F clean hardware CTA EXIT**: `0 PREEXIT` / `0 CCTL.IVALL` / Forced-Token Replay **`+5.88%`**), 12 Split-K `.cg` counter resets, `fast_topk` sync, `reject_sampling` OOV `248319`, 88–97% missing speculative penalty accumulation, `HybridPLD` `-1` OOB & slot leak, 3-slot scratch collisions, and `hyperloop`'s uncloned `anchor` 31× in-place corruption. On the official 5-mode long-range tool-call gate:
  - **`v6 hyperpro` default:** **`349/351 (99.43% Valid)`**, **Late T21–35 `71/71 (100.0%)`**, **`0` structural corruptions** (`436.6 / 444.6 tok/s`, Late `510–533 tok/s`).
  - **`v6 hyperpro` + `HB_STABLE_TOOLCALL=1` (1-flag preset):** **`350/350 (100.0% Valid / 100.0% Schema / 0 errors)`**, **Late T21–35 `70/70 (100.0%)`** (`354.7–384.3 tok/s`, Late `401–437 tok/s`), keeping all safe SM120 speedups (`MoE v3`, `H22 49K`, `SE_LOWBIT`, `HC_MODE`, `OUTPROJ_V4`, `PLD v2`).
  - **`v6 normal` strict isolation:** **`349/351 (99.43%)`**, **Late `72/72 (100.0%)`**, **`0` structural corruptions**, **`GSM8K 197/200 strict (98.5%) / 198/200 lenient (99.0%)`**, **`2×48K` & `1×250K VT 1.000`**.
- **Official integrated `hyperpro` ABBA (`v5` vs `v6`, `CONC=4, HiCache=32G`):** `fnbench` 4-genre geometric mean **`635.1 → 659.7 tok/s (+3.87%)`** (`prose-ja +16.11%`, `agent-loop +2.54%`, `prose-en +0.87%`, `code-edit −2.99%` [`fwd/s +0.10%`]), **`BetterBench` Prefill improved at every depth 2K–64K** (`2K +0.84%`, `8K +1.61%`, `16K +2.17%`, **`32K +2.74%` [`17,948 tok/s`]**, **`64K +3.12%` [`17,613 tok/s`]**), `BetterBench` decode aggregate `c1 517.4 (−1.3%) / c4 1,081.7 (−2.0%) / c8 1,093.9 (+0.1%)`, **`GSM8K 194/200 (97.0%)`**, **`2×48K VT 1.000`**, and 50-prompt Logit-KL **`top1 50/50 (100.0%)` (`kl_mean 0.0103`)**.
- **SM120 SASS optimization (`−133.7 µs/step`, 1,229/1,229 kernels 0-spill) & lossless `PLD v2 ThinkTmpl`:** Native `cvt.rn.bf16x2.e4m3x2`, 0-SMEM `MoE v2.6 fc2` (`−77.4 µs`), `hc_k2_up_fp8` (`−30.7 µs`), `se_fused_nvfp4` K128 (`−5.1 µs`), unified C5F clean CTA EXIT (`0 B stack / 0 spill / 0 LDL / 0 STL` across all 1,229 SM120 kernels), plus zero-training lossless `PLD v2 ThinkTmpl` (`hyper`/`hyperpro`/`hyperloop` default ON, `normal`/`super` OFF).
- **Warm Boot & `SGLANG_PLE_Q4=1 (THP=0)`:** Single-slot Warm Boot **`14.2 s`** (`CONC=4, HiCache=32G` integrated median **`22.7 s`**, short TTFT p50 `50.5–52.7 ms`); Zen 5 AVX-512 `ple_q4_cpu.cpp` (`5.59×` pack) + `SGLANG_PLE_Q4_THP=0` (fixing a 48.15 s Linux THP compaction stall) cuts Host RAM RSS **`85.52 → 61.16 GB (−24.4 GB / −28.5%)`** with **`25.3 s`** `CONC=4 HiCache=32G` boot (single-slot `64.4 → 20.4 s [3.15×]`) and `48.9 ms` short TTFT.
- **Official `hyperloop` v6 (`T=2` 64L, `anchor` 31× fix + `dry_reset_on_think_end=1` 4096-window DRY):** **`coding_think-60` `57/60 → 59/60 (98.3%, trunc=0)`**, **`GSM8K 195/200 (97.5% strict / 196/200 lenient)`**, Japanese 6K long-form novels **`0/3` loops (`rep120=0`, 3/3 `finish=stop`)**, `2×48K VT 1.000`, `fnbench` loop-cap hits **`28/32 → 8/32`** and effective `fwd/s` **`prose-ja +20.1%` / `prose-en +5.4%` / `agent-loop +3.0%`**.
- **New v6 opt-in flags (all default OFF):** `SGLANG_GDN_REPLAYSSM_V2=1` (**`minigun32 c=32` ABBA `2,011.2 → 2,232.8 tok/s [+11.02%]`**, `2×48K VT 1.000`; `hyperpro c=8 1,414 → 1,452 tok/s [+2.7%]`), `SGLANG_SPARSE_CTX_ENABLE=1` (clean-room classical-IR pure-`input_ids` multi-hop long-context prefill & KV selector: **240K `c=1` TTFT `27.5×` / KV `117.3×`**, **240K `c=8` wall `112.3s → 3.20s [35.1×]`**, **`2×48K VT 1.000` [5-hop `vt 1.000`]**, `9.78 ms` CPU filter, `0` VRAM), `HB_STABLE_TOOLCALL=1`, lossless `TreeWY`/`LumoTree`/`Graft`, and `SGLANG_HB_BENCH_V2_HOOKS=1` (`2 min / ±0.2%` forced-token replay + 1-shot `concurrency=1` Logit-KL).

Single-stream (`c=1`) and concurrent decode reference table on one RTX PRO 6000 Max-Q (`CONC=4`/`CONC=8`, 32 GB RAM HiCache, screen off, `wa` adaptive speculation, measured with the author's fine-tuned MTP head & token maps; all v4 + v5 + v6 + `hyperloop` v6 engine optimizations are live in fork `31d982ca5`). **Thinking-OFF copy/edit (`Hybrid PLD W=32`) and Thinking-ON `fnbench` are measured and reported separately** (greedy):

| Edition | Copy/Edit **Thinking OFF** (`verbatim` / `ce04_nothink`) | `fnbench` **Thinking ON**: `code-edit` | `agent-loop` | `prose-en` | `prose-ja` | BetterBench `c=4` / `c=8` |
|---|---:|---:|---:|---:|---:|---:|
| `normal` *(v6 strict)* | **1,547** / **1,475** tok/s | **891.0** tok/s | **467.6** tok/s | **305.3** tok/s | **328.3** tok/s | **715.8** / **722.4** tok/s |
| `hyperpro` *(v6 ABBA)* | **2,315** / **2,177** tok/s | **1,162.6** tok/s | **626.9** tok/s | **428.4** tok/s | **607.4\*** tok/s | **1,081.7** / **1,093.9** *(c=4 cfg)* · **1,452** *(`CONC=8 + ReplaySSM`)* |
| `hyperloop` *(v6, non-pro `T=2` + DRY-4096)* | **1,705** tok/s | **705.4** *(p90 **836.3**)* tok/s | **510.4** tok/s | **391.0** tok/s | **386.0** tok/s *(`0/3` 6K loops)* | — |

<sub>\* On greedy 6K `prose-ja` without DRY (`hyperpro` default), tail repetition occurs on most prompts and `Hybrid PLD` matches the loop up to `843 tok/s`; non-looping prompts run at **~440 tok/s** (pass `SGLANG_THINK_GUARD=1` for DRY-4096, which v6 `hyperloop` enables by default — reducing `fnbench` loop-cap hits from `28/32` to `8/32` while lifting effective `fwd/s` by **`+20.1%`** on `prose-ja`). Full official v6 ABBA tables are in [`docs/updates/2026-12-09-v6.md`](docs/updates/2026-12-09-v6.md).</sub>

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

# Optional v5/v6 opt-in flags (default OFF, except hyperloop DRY-4096):
#   HB_STABLE_TOOLCALL=1           (1-flag zero-lossy hyperpro tool-call preset: 350/350 = 100%/100%)
#   SGLANG_THINK_GUARD=1           (ThinkGuard-CUSUM + 4096-win O(1) DRY-Spec + </think> ring reset)
#   SGLANG_PLE_Q4=1                (CPU 4-bit N-gram PLE PTQ, -24.4 GB Host RSS, 25.3s boot)
#   SGLANG_GDN_REPLAYSSM_V2=1      (SM120 ReplaySSM v2: minigun32 c=32 +11.02% / hyperpro c=8 +2.7%)
#   SGLANG_SPARSE_CTX_ENABLE=1     (classical-IR pure-input_ids 32K-240K prefill & KV selector: 240K c=1 27.5x, c=8 35.1x, KV 117x)
#   SGLANG_SM120_SUB4BIT_MOE=1     (experimental minigun32 512/512 3-bit MoE residency)
#   SGLANG_GDN_TREE_WY=1           (experimental lossless dynamic speculative trees; +LUMOTREE_PLE/+GRAFT)
#   SGLANG_HB_BENCH_V2_HOOKS=1     (opt-in forced-token replay & 1-shot concurrency=1 logit-KL endpoints)

# hyperloop v6 (non-pro standard base + Looped Transformer + v6 anchor/Triton/64L-prepin + default DRY-4096):
hf download aiueo52/Qwen3.8-Flash-Next-HyperLoop --local-dir ./hyperloop-adapters
export LOOP_ADAPTER_DIR=./hyperloop-adapters
CONC=4 FLASH_NEXT_EDITION=hyperloop bash serve-fast.sh wa  # LOOP_PRESET=synth (default, T=2) | rlvr2 (T=3) | s1b2k (T=3)
# minigun32 (experimental 32-stream, pinned expert tier + packed MXFP4 KV; add SGLANG_GDN_REPLAYSSM_V2=1 for 2,232.8 tok/s ABBA):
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
| **`hyper`** / **`hyperpro`** | **Full v4–v6 SM120 stack** | `d4_rht` + H22 49K `lm_head` + unified 32K+256 draft head + 0-SMEM SM120 low-M MoE v2.6 det (`M<=64`) + native FP4×FP4 `OMMA.SF.16864` MoE v3 (`M>=16`) + 1-launch NVFP4 Shared Expert (K128) + 1-launch GDN `qkvz+ba` (`M<=8`) + 0-atomic `out_proj v4` (`M<=4`) + unified C5F clean CTA EXIT (`0 PREEXIT` / `0 CCTL.IVALL`) + SM120 draft-fast + CUDA 13 `WHILE` + Hybrid PLD `W=32` + **`PLD v2 ThinkTmpl`** + Poisson batch Q14 L-OEA (`bs=1..8`) + fast prefill (`32K +2.74% / 64K +3.12%`). For strict 50K–95K multi-turn tool-calling (`350/350 = 100.0%`), pass **`HB_STABLE_TOOLCALL=1`**. The **`pro`** suffix applies the [ThinkingCap](https://huggingface.co/bottlecapai/ThinkingCap-Qwen3.8-Flash-Next-NVFP4) weight overlay. |
| **`hyperloop`** | **Shorter `<think>` + higher coding accuracy (non-pro)** | Standard `RadixArk` base + v4–v6 engine with 64L/80L accuracy guards (`PRUNE_TAU=0`, `L1_guard_p2_k4`, 0-SMEM exact W4A16 MoE v2.6 det, SE CUDA guard) + v6 uncloned `anchor` 31× fix + `M>=2` Triton fused cross-pass/LoRA kernels + 64L HiCache prepin (`557056`) + Hybrid PLD `W=32` + `PLD v2 ThinkTmpl` + **default calibrated 4096-window DRY with `</think>` ring reset** (`DRY_SCOPE=all, DRY_LONG_BYPASS=24, DRY_SEED_PROMPT=0, DRY_RESET_ON_THINK_END=1`; `coding_think 59/60 [98.3%, trunc=0]`, `GSM8K 195/200`, `0/3` 6K novel loops; disable with `SGLANG_THINK_GUARD=0`) + Looped Transformer (`T=2`/`T=3`, [HyperLoop adapters](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-HyperLoop)) ([v6 notes](docs/updates/2026-12-09-v6.md) · [v5 notes](docs/updates/2026-12-07-v5-hyperloop.md) · [v3 adapter notes](docs/updates/2026-12-03-hyperloop.md)). |
| **`minigun`** / **`minigun32`** *(experimental)* | **High-concurrency 16/32-stream** | Pinned MoE expert tiering (`ExpertTierBulkLoader`, `K=416/368`) + SM120 low-M MoE (`M<=64`) + route-only Q14 L-OEA + sparse high-BS graphs + packed MXFP4 KV (~1.7M KV tokens, `2,011.2 tok/s` `c=32` baseline; opt-in `SGLANG_GDN_REPLAYSSM_V2=1` reaches **`2,232.8 tok/s [+11.02%]` ABBA** with `2×48K VT 1.000`). Opt-in `SGLANG_SM120_SUB4BIT_MOE=1` enables 512/512 3-bit residency (`2,128 tok/s` `c=32`, decode-focused). |

<sub>Public fork [`31d982ca5`](https://github.com/aiueo52/sglang-rtxpro6000/commit/31d982ca5e5252ea49348dabae8688f663aa30fb) (`flash-next-fast`) ships all five editions (`normal`, `super`, `hyper`, `hyperpro`, `hyperloop`), `minigun`/`minigun32`, and all v5/v6 opt-in flags.</sub>

## Documentation

| Topic | Links |
|---|---|
| How the speedups work | [`docs/how-it-works.md`](docs/how-it-works.md) · [`docs/optimizations.md`](docs/optimizations.md) · [`docs/roofline.md`](docs/roofline.md) |
| What did not work (rejected ideas) | [`docs/what-did-not-work.md`](docs/what-did-not-work.md) · [`docs/rejected.md`](docs/rejected.md) |
| Public-fork benchmarks & update history | [`docs/updates/2026-12-21-mistral5-hyperloop.md`](docs/updates/2026-12-21-mistral5-hyperloop.md) · [`mistral5/README.md`](mistral5/README.md) · [`docs/updates/2026-12-09-v6.md`](docs/updates/2026-12-09-v6.md) · [`docs/updates/2026-12-07-v5-hyperloop.md`](docs/updates/2026-12-07-v5-hyperloop.md) · [`docs/updates/2026-12-04-v3-full10.md`](docs/updates/2026-12-04-v3-full10.md) · [`docs/updates/2026-12-03-hyperloop.md`](docs/updates/2026-12-03-hyperloop.md) · [`docs/updates/2026-11-30.md`](docs/updates/2026-11-30.md) · [`docs/updates/2026-10-27.md`](docs/updates/2026-10-27.md) · [`docs/timeline.md`](docs/timeline.md) |
| All launcher options & fork README | [Fork `README.md`](https://github.com/aiueo52/sglang-rtxpro6000/blob/flash-next-fast/README.md) · [`docs/updates/2026-10-27.md#requirements-and-how-to-run`](docs/updates/2026-10-27.md#requirements-and-how-to-run) |
| MTP heads & token maps | [H4 on Hugging Face](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-MTP-H4) · [`docs/train-your-own-mtp-head.md`](docs/train-your-own-mtp-head.md) · [`tokenmaps/README.md`](tokenmaps/README.md) |
| Limitations, reproduction & repo map | [`docs/limitations.md`](docs/limitations.md) · [`docs/reproduce.md`](docs/reproduce.md) · [`docs/repository-layout.md`](docs/repository-layout.md) · [`docs/README.md`](docs/README.md) |

## Credits and licenses

**Upstream credits.** Built on **[jpezzulli/sglang-rtxpro6000](https://github.com/jpezzulli/sglang-rtxpro6000)** (`pennyroyal-main-sm120-final`, commit `16e5682aad`) and **FlashInfer 0.6.17**. The Flash-Next model code in that fork (QSA, hyper-connections, PLE, native MTP, memory pool) is adapted from unmerged [SGLang](https://github.com/sgl-project/sglang) PR [#36497](https://github.com/sgl-project/sglang/pull/36497) (Qiaolin-Yu with co-authors ch-wan, ispobock, JustinTong0323, samuellees, YAMY1234, yhyang201, yizhang2077 and zijiexia), with GDN MTP state from PR [#30967](https://github.com/sgl-project/sglang/pull/30967) (RecoverSSM); John Pezzulli contributed the SM120 integration, recovery CUDA graphs, HiCache/NIXL persistence and qualification. Please credit that project first.

**Code & token map licenses.** Code in this repository is under **Apache License 2.0** (`LICENSE`), matching SGLang and FlashInfer (see `NOTICE`). Patch hunks touching files derived from `flash-linear-attention` (MIT) and `causal-conv1d` (BSD-3-Clause) keep their original licenses (`licenses/`, `NOTICE`). The two public token maps (`public_49152.pt`, `public_32768.pt`) and their `.sources.json` files are derived from public datasets including Wikipedia and are licensed under **CC BY-SA 4.0** (not Apache-2.0; see `NOTICE` and the fork's `THIRD_PARTY_NOTICES.md`). The MUSA `fused_add_rms_norm_kernel.mu` and Hunyuan3D `rasterizer.*` / `mesh_processor.cpp` files were removed for licensing reasons and are unavailable in the fork.

**Model weights (not included).** Weights have separate terms — read each model card before use:
- [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (`9cd610c`) and [aiueo52/Mistral-5-Nano-hyperburst](https://huggingface.co/aiueo52/Mistral-5-Nano-hyperburst) (`mtp_dual_d8/` & `hyperloop/`): **Mistral 5 Ecosystem Open-Weight License** (`Attribution notice: 2026 - Mistral`; not Apache-2.0; includes commercial conditions above threshold / MaaS).
- [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/tree/de4b8e4d43b917e7706784d8bb445c9af86a3540) (`de4b8e4`), [bottlecapai/ThinkingCap-Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/bottlecapai/ThinkingCap-Qwen3.8-Flash-Next-NVFP4/tree/df3922b21fc28a8604cc9b31451495690d155194) (`df3922b`), [aiueo52/Qwen3.8-Flash-Next-MTP-H4](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-MTP-H4/tree/cbae682eb40e1deac2991fd5691ad2a8835d7d15) (`cbae682`), and [aiueo52/Qwen3.8-Flash-Next-HyperLoop](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-HyperLoop/tree/30e00b4e1608aa2a80cb332aa312260f9a1537f5) (`30e00b4`): **Qwen Community License 1.0** (not Apache-2.0; includes conditions on some commercial uses).
- [RadixArk/Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/RadixArk/Qwen3.8-Flash-Next-NVFP4/tree/7b719225242aacd3dbd3f9407468c2ee9a9d2594) (`7b71922`): listed as `other`, referring to the source model's terms.

<sub>Much of the implementation and measurement work was performed with AI coding assistants under the author's direction; all numbers were measured on the author's machine.</sub>
