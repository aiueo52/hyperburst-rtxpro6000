# 2026-12-07 — Hyperburst v5 & `hyperloop` v5 (7-track v4 + 3-track v5: 2,315 tok/s copy/edit, 1,426 tok/s `c=8`, 14.5 s warm boot, ThinkGuard & PLE Q4)

Fork commit [`29c4bb9f9`](https://github.com/aiueo52/sglang-rtxpro6000/commit/29c4bb9f90dfea5f98ee48cbf939dfe6e8edfa1e) (`flash-next-fast`) integrates all seven v4 optimization tracks, all three adopted v5 tracks, and the `hyperloop` v5 recurrent-depth runtime across `normal`, `super`, `hyper`, `hyperpro`, `hyperloop`, and `minigun32`. Every SM120 CUDA extension auto-JIT-compiles into `$SGLANG_JIT_CACHE_DIR` on first run (`0` register spills across all 595 verified kernels; no `.so` binaries shipped).

## What is new in `29c4bb9f9`

### Default-ON engine upgrades (v4 7-track + v5 SM120 decode)

1. **Fast start-up (`14.5–15.9 s` warm page-cache / `18.8 s` pure `O_DIRECT`):** Pre-fork single-threaded scheduler (`_prefork_scheduler.py`), GIL-free MoE bulk pump (`22.4 GiB/s` over PCIe Gen5×16 from OS page cache, auto-guarded at `MemTotal >= 180 GiB`, `MemAvailable >= 120 GiB`, and cgroup `memory.max >= 180 GiB`), register-after-target PLE gate, deferred async tokenizer/XGrammar, `MAP_PRIVATE` HiCache prepin, and atomic `MTP_EXPERT_CACHE` + `MTP_EMBED_TABLE_CACHE` (bit-exact `1,959/1,959` & `2,151/2,151` target tensors; zero latency shift to first request).
2. **SM120 low-M MoE v2.6 deterministic (`M<=128, E<=512`):** Zero-atomic FP32 finalize (`SGLANG_SM120_LOWM_MOE_DET=1`) with SMEM-coalesced linear GDDR7 streaming TC, enabled across all editions including strict `normal` and `minigun32`.
3. **SM120 native decode & draft CUDA kernels (`hyper` / `hyperpro`, isolated OFF on `normal`/`super`/`minigun32`):**
   - **v4 non-MoE decode (`sm120_decode_kernels.cu`):** Fused Shared Expert, parallel Router Softmax + VT MaskTail, HC Mix2 `K0/K1/K2`, BF16 `in_proj_ba`, and 0-atomic NVFP4 `out_proj v3`.
   - **v4 draft-fast & CUDA 13 `WHILE` (`sm120_draft_fast.cu`):** SM120 1-layer MTP draft CUDA kernels (`L2::evict_first` / `evict_last`), compact draft extend, single-pass sparse index reuse, and native CUDA 13 conditional `WHILE` draft loop (lossless, enabled across all editions).
   - **v5 SM120 decode kernels:** Native FP4×FP4 `OMMA.SF.16864` MoE v3 (`M>=16`, dynamic per-token scale, deterministic FP32 finalize), 1-launch NVFP4 Shared Expert (`-48` launches/step), 1-launch GDN `qkvz+ba` (`M<=8`, `-36` launches & `-72` stream syncs/step), 0-atomic 320-CTA `out_proj v4` (`M<=4`), and `pdl_finish_cta` barrier fix for Blackwell `PREEXIT` inter-warp PDL ordering.
4. **Mathematically lossless Hybrid PLD + dynamic `W=32` burst (`hybrid_pld.py`, `gdn_wy_t32.py`):** Streaming edit-aware cursor + suffix Prompt Lookup Decoding bridged to CUDA 13 `WHILE`, backed by parallel Schur-complement block-doubling `T=32` WY GDN verify/recover kernels. Zero overhead on non-copy prose.
5. **High-concurrency scaling (`CONC=8` / `minigun32`):** HC Mix2 extended to `M<=64/128` with K1-fused gate, `GDN_BOUNDARY_COND`, Poisson-scaled `M`-bucketed batch Q14 L-OEA (`bs>=3`, keeping `bs=1..2` conservative), and `minigun32` route-only Q14 L-OEA + low-M MoE (`M<=64`).
6. **Fast SM120 prefill:** RHT-256 `z_scale` deferral, QSA `DENSE_CAUSAL` bypass + lossless coalesced `splitD_bf16` (`cos=1.000000`) + multi-batch SMEM fix `(64, 4, 2)` (`~74 KB <= 101 KB`), GDN zero-copy & small-`M` recurrent Triton prefill, HC 5-register prefill fusion, and dynamic `context_vocab`.
7. **`hyperloop` v5 (`qwen4_exp_looped_kernels.py`):** Triton fused `WorkspaceEntry + CrossPassMixer` + `_PendingHCCombine` deferral, unrotated `SlicedLoRALinear` + RHT-256 `normed_ptr` fusion for `o_proj`/`out_proj`, and 64L/80L accuracy guards (`PRUNE_TAU=0`, `L1_guard_p2_k4`, exact W4A16 MoE v2.6 det, SE CUDA guard; FP8 KV at `CONC<=4, T=2`, packed RHT-256 MXFP4 KV at `CONC>=8` or `T>=3`).
8. **EAGLE/MTP `custom_logit_processor` bug fix (always ON):** Wires `custom_logit_processor` into `eagle_sample()` with multi-token batch expansion and dynamic `<think>` token ID resolution (`248068/248069` for Qwen3.8/4 vs `151667/151668` for legacy Qwen3).

### Opt-in v5 features (default OFF — strict `normal` stays 100% bit-identical unless opted in)

- **`ThinkGuard-CUSUM` + `DRY-Spec` (`SGLANG_THINK_GUARD=1`) & `ASC-Think` (`SGLANG_ASC_THINK_VEC=<path>`):** Two-phase CUSUM entropy detector, confidence-gated NoWait reflection suppression, and DRY-Spec suffix-extension loop breaker (`19.9 µs/step` active inside `<think>`, `0.27 µs/step` fast-skip outside `<think>`). Defaults to `dry_scope=think_only` for `0%` non-thinking impact; supports `SGLANG_THINK_GUARD_DRY_SCOPE=all` or per-request `custom_params={"think_guard": {"dry_scope": "all", "dry_allowed_length": 8}}` for long-form prose loop prevention.
- **CPU 4-bit N-gram PLE PTQ (`SGLANG_PLE_Q4=1`):** Packs the `51.20 GB` FP8 PLE table into `26.24 GB` (`82 B/row`, 16-level symmetric Gaussian Lloyd-Max + FP16 scale, `-48.75%` PLE host RAM, `0` extra VRAM) with OpenMP C++17 packer and zero-copy Triton GPU gather.
- **SM120 Hybrid 3-bit `E2M1-ODD` MoE (`SGLANG_SM120_SUB4BIT_MOE=1`, experimental `minigun32` decode opt-in):** Keeps `112` Hot + Top-16 Super-Experts in untouched NVFP4 and quantizes `400` cold experts online to Blackwell-native 3-bit `E2M1-ODD` (`2× lop3.b32` → `cvt.rn.bf16x2.e2m1x2`, `-15.11 GiB` MoE VRAM), enabling `512/512` resident `minigun32` with `0` PCIe misses.

---

## Verified benchmarks (`2026-12-07`, RTX PRO 6000 Blackwell Max-Q, screen off)

Measured on one RTX PRO 6000 Blackwell Max-Q (96 GB, 300–325 W) with `wa` adaptive speculation and the author's fine-tuned MTP head & token maps (all engine code is live in fork `29c4bb9f9`). All unit suites (12/12 GPU + CPU) passed with `PolicyError=0`.

### 1. Thinking-OFF copy/edit (`Hybrid PLD W=32`) vs Thinking-ON `fnbench` (`CONC=4`, greedy)

Copy/edit workloads with thinking disabled (`Hybrid PLD W=32`) and full-thinking `fnbench` workloads are measured and reported separately:

| Edition | Copy/Edit **Thinking OFF** (`verbatim` / `ce04_nothink`) | `fnbench` **Thinking ON**: `code-edit` | `agent-loop` | `prose-en` | `prose-ja` |
|---|---:|---:|---:|---:|---:|
| `normal` *(strict)* | **1,547** / **1,475** tok/s | **787** tok/s | **480** tok/s | **310** tok/s | **325** tok/s |
| `hyperpro` | **2,315** / **2,177** tok/s | **1,161** tok/s *(v4: 1,189; `ce04_think`: 1,171)* | **689** tok/s | **427** tok/s | **584** tok/s |
| `hyperloop` *(non-pro, `T=2`, `DRY OFF`)* | **1,705** tok/s *(acc 31.27)* | **991** tok/s *(`ce04_think`: 927)* | **513** tok/s | **443** tok/s | **669*** tok/s |
| `hyperloop` *(`T=2` + opt-in `ThinkGuard think_only`)* | **1,690** tok/s *(0% slowdown)* | **1,291** tok/s *(acc 21.76; `ce04_think`: 1,035)* | **561** tok/s | **472** tok/s | **681*** tok/s |

<sub>\* `hyperloop` `prose-ja` tok/s includes speculative acceptance inflation during 6K greedy repetition and must not be read as healthy prose throughput; see the honest 6K `prose-ja` audit below.</sub>

### 2. Boot time (Warm page-cache vs Cold `O_DIRECT`), Concurrency, Prefill & Quality

| Metric | `hyperpro` (`CONC=4` / `CONC=8`) | `normal` *(strict, `CONC=4`)* | `minigun32` *(`K=368`, 1.70M KV)* |
|---|---:|---:|---:|
| **Warm page-cache boot** *(RAM page cache → PCIe Gen5×16 `22.4 GiB/s`, `>=180 GiB` guard)* | **14.57 s** / **14.95 s** *(ABBA 14.67 s; 1st req `0.077–0.132 s`)* | **14.51–15.86 s** *(v4: 14.78 s; v5 cgroup: 15.86 s)* | **24.30 s** |
| **Cold / pure `O_DIRECT` boot** *(`SGLANG_*_PAGE_CACHE=0` or cgroup `<180 GiB`)* | **18.83 s** *(1st req `0.123 s`)* | **~18.8 s** | — |
| BetterBench `c=1` / `c=4` / `c=8` | `525.7` / `1,038–1,115` / **`1,425.6 tok/s`** *(`CONC=8`, 48/48 OK)* | `396.8–440.3` / `707.9–724.4` / `715.3 tok/s` | `code c=32`: **`1,933.3 tok/s`** *(`K=416` prose: `1,989.2`)* |
| `step_probe` peak (`bs=8` / `bs=32`) | **`1,711.3 tok/s`** *(`CONC=8`, `bs=8`)* | — | **`1,861.3 tok/s`** *(`K=368`, `bs=32`)* |
| TTFT p50 (`c=1`) | **66–68 ms** *(−27% vs v3 `93 ms`)* | **63–64 ms** *(−30% vs v3 `90.5 ms`)* | — |
| 32K / 64K prefill throughput | **17,564 / 17,128 tok/s** *(`/generate` 240K: `17,052`)* | **15,637 / 15,337 tok/s** *(`/generate` 240K: `15,225`)* | — |
| **GSM8K-200** (strict / lenient) | **194 / 195** (`err=0`) | **197 / 200 (98.5%)** *(v4: 198/200)* | **195 / 200** (`c=32`, `err=0`) |
| **2×48K needle VT** | **1.000** (`CONC=4`, 26/26) / **0.900*** (`CONC=8`) | **1.000** (26/26) | — |
| **1×250K needle VT** | — | **1.000** (strict lossless) | — |
| Strict isolation (`sub5ms` / `MoE v3` / `PolicyError`) | active / active / **0** | **0 / 0 / 0** | **0 / 0 / 0** (`hit 99.34%, ovf=0`) |

<sub>\* At `hyperpro CONC=8` (`c=2`), 2×48K achieved `mk/mv/nt=1.000` and `vt=0.900` (`s12=1.0`, `s11=0.8`: 1-word early EOS fluctuation under W4A4 `MoE v3` at `M>=16`; `CONC=4` scored `26/26 = 1.000`, and `normal` keeps strict W4A16 `MoE v2.6 det` with `2×48K` & `1×250K VT=1.000`).</sub>

### 3. Opt-in v5 feature measurements (`ThinkGuard`, `SGLANG_PLE_Q4`, `SGLANG_SM120_SUB4BIT_MOE`)

| Opt-in feature | Configuration | Verified result | Trade-offs / Limitations |
|---|---|---|---|
| **`SGLANG_THINK_GUARD=1`** (`ThinkGuard-CUSUM` + `DRY-Spec`, default `dry_scope=think_only`) | `coding_think` 60 (`c=4`, `max_tokens=2048`) | `normal`: **49/60 → 56/60 (+11.7 pp)**, `truncs 9→0`, **1.22×** wall (`+ASC-Think`: **1.34×**, `<think> −33.3%`, `55/60`); `hyperpro`: **49/60 → 59/60 (98.3%)**, `truncs 15→0`, **1.22×** wall (`1.74×` vs `normal` base); `hyperloop T=2`: **57/60**, `truncs 3→0` | Default OFF; `0.27 µs/step` fast-skip outside `<think>`. `GSM8K-200` has `0` interventions. |
| **`SGLANG_PLE_Q4=1`** (CPU 4-bit N-gram PLE PTQ) | `hyperpro` / `super` / `minigun32` | PLE RAM **`51.20 → 26.24 GB (−48.75%)`**, `0` extra VRAM; `hyperpro` HostRSS **`84.12 → 60.89 GiB (−23.23 GiB)`**; `super` **GSM8K 196/200**, **2×48K VT 1.000**; GPU zero-copy gather up to **−44%** faster at `M=32` | Default OFF; disables FP8 early PLE reader (`~7–9 s` 48-thread pack on boot). |
| **`SGLANG_SM120_SUB4BIT_MOE=1`** (3-bit `E2M1-ODD` + NVFP4 Super-Experts) | `minigun32 K=512` (112 Hot NVFP4 + 400 Cold 3-bit, `1.69M` KV) | **`512/512` resident (`0` PCIe misses)**, MoE VRAM **`−15.11 GiB`**, HostRSS **`−63.55 GiB`** (`−86.81 GiB` with `PLE_Q4`), steady `c=32` peak **`1,751 → 2,128 tok/s (+21.5%)`**, **2×48K VT 1.000** | **Decode-only experimental opt-in:** online NVFP4→3-bit double-quant yields `GSM8K 194/200` (`code_4k NLL +0.031`), and chunked `M>64` prefill runs at `~3.6K tok/s`. |

### 4. Honest `hyperloop` v5 6K `prose-ja` / `prose-en` repetition audit

To separate recurrent-depth (`T=2`) behavior from base-model behavior on 6,144-token Japanese literary prose (`prose-ja:1–8`) and English prose (`prose-en:1–4`), we evaluated an unmodified `T=1` base control alongside `hyperloop` v5 (`T=2`, `synth` preset) with and without `DRY-Spec`:

| Arm (`max_tokens=6144`) | `prose-ja` 512-tok window collapse (`tok16_t512 >= 0.15`) | `prose-ja` strict `HEALTHY` (`zlib_tail >= 0.25`) | `prose-ja` natural `finish=stop` | `prose-en` strict `HEALTHY` |
|---|---:|---:|---:|---:|
| **Unmodified `T=1` base control** *(greedy)* | **7/8 collapsed** *(comma runaway up to `Q4=100%`, 1,095 `、、`)* | 1/8 | — | — |
| `hyperloop` v5 `T=2` `DRY OFF` *(greedy)* | **8/8 collapsed** (`0.590–0.990`, period 10–622) | 0/8 | 0/8 | 1/4 |
| `hyperloop` v5 `T=2` + `DRY-Spec` (`dry_scope=all, allow=8, min_occ=2`, greedy) | **0/8 collapsed (`0.014–0.083`, eradicated!)** | 0/8 | **6/8** | **3/4** |
| `hyperloop` v5 `T=2` + `DRY-Spec` + sampling (`T=0.8, p=0.95, min_p=0.05`) | **0/8 collapsed (`0.000–0.070`; `6/8 c64_tail=0.000`)** | **2/8** *(vs 0/8 without DRY; 2 more at `0.235–0.236`)* | **6/8** | **3/4** |

- **Takeaways:**
  1. **Base-model fact:** Even the unmodified `T=1` Qwen3.8-Flash-Next base model collapses on `7/8` greedy 6K `prose-ja` prompts (`、、、、` comma runaway), proving 6K Japanese prose repetition is an inherent base-model attractor rather than a `hyperloop`-only regression.
  2. **What `DRY-Spec` solves:** `DRY-Spec` completely eliminates 512-token-window repetition (`8/8 → 0/8` on `hyperloop`, `5/8 → 0/8` on `normal`, `7/8 → 0/8` on `hyperpro`), moves `6/8` `prose-ja` prompts from 6,144-token runaway to natural `finish=stop`, lifts `prose-en` `HEALTHY` from `1/4 → 3/4`, and cuts `coding_think 60` truncations from `3 → 0` (`57/60`, `0` wrong logic).
  3. **What remains open:** Strict `zlib_tail >= 0.25` on 6K `prose-ja` stays at `2/8` because `DRY_WINDOW = 512` does not cover 730–910-character long-period loops and `allow=8` permits short-span inflection/numbering drift (`四十三度 → 四十四度`).
  4. **Recommended usage:** Run `SGLANG_THINK_GUARD=1` with default `dry_scope=think_only` (`0%` non-thinking slowdown + `coding_think truncs=0`), and pass per-request `custom_params={"think_guard": {"dry_scope": "all", "dry_allowed_length": 8}}` + non-greedy sampling only on long-form prose requests.

## Quick start (`29c4bb9f9`)

```bash
git clone --branch flash-next-fast https://github.com/aiueo52/sglang-rtxpro6000.git
cd sglang-rtxpro6000
python3 -m pip install flashinfer-python==0.6.17 ninja
python3 tools/assemble_flashinfer.py

export TARGET_MODEL=/path/to/Qwen3.8-Flash-Next-NVFP4
CONC=4 FLASH_NEXT_EDITION=normal bash serve-fast.sh wa                    # strict lossless baseline (GSM8K 197/200, 250K VT=1.000)
CONC=4 FLASH_NEXT_EDITION=hyperpro bash serve-fast.sh wa                  # full v5 SM120 stack (ThinkingCap overlay)
CONC=8 FLASH_NEXT_EDITION=hyperpro bash serve-fast.sh wa                  # high-concurrency 8-stream (1,426 tok/s BetterBench c=8)

# Opt-in ThinkGuard + DRY-Spec (think_only default, 0% non-thinking slowdown):
CONC=4 FLASH_NEXT_EDITION=hyperpro SGLANG_THINK_GUARD=1 bash serve-fast.sh wa

# Opt-in CPU 4-bit N-gram PLE (-48.75% PLE RAM, 0 extra VRAM):
CONC=4 FLASH_NEXT_EDITION=hyperpro SGLANG_PLE_Q4=1 bash serve-fast.sh wa

# hyperloop v5 (non-pro standard base + Looped Transformer + v5 accuracy guards):
hf download aiueo52/Qwen3.8-Flash-Next-HyperLoop --local-dir ./hyperloop-adapters
export LOOP_ADAPTER_DIR=./hyperloop-adapters
CONC=4 FLASH_NEXT_EDITION=hyperloop bash serve-fast.sh wa

# minigun32 (32-stream; add SGLANG_SM120_SUB4BIT_MOE=1 for experimental 512/512 3-bit residency):
bash serve-fast.sh minigun32
```
