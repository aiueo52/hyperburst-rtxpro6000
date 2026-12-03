# 2026-12-03 — `hyperloop` edition: Looped Transformer (`T=2` / `T=3`) + real-packed MXFP4 KV

Fork commit [`50da2fc`](https://github.com/aiueo52/sglang-rtxpro6000/commit/50da2fc47d4c42025d8cf4c46f79f514e4b47d87) (`flash-next-fast`) adds the non-pro **`hyperloop`** edition together with three self-trained recurrent-depth adapters published at [aiueo52/Qwen3.8-Flash-Next-HyperLoop](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-HyperLoop) (Qwen Community License 1.0).

## What `hyperloop` is

- **Non-pro standard base:** Runs on standard `RadixArk/Qwen3.8-Flash-Next-NVFP4` (no ThinkingCap overlay).
- **Looped Transformer (frozen trunk, 69.2M-param adapter):** Loops the 16 middle layers (`layers 16..31`) `T=2` or `T=3` times through lightweight `CrossPassMixer` + `WorkspaceEntry` + routing/out LoRA adapters (`~138 MB` BF16 in VRAM, `0` extra MoE expert copies), adapted from [jasontitus/loopedqwen](https://github.com/jasontitus/loopedqwen) (MIT).
- **Real-packed `RHT-256 + OCP MXFP4` KV cache (`SGLANG_QSA_PACKED_MXFP4=1`):** Packs QSA KV to 136 bytes/head (`−46.9%` vs FP8), so `T=2` KV cache uses **29.1% less VRAM** than stock FP8 `T=1` (`3.46 GB` vs `4.88 GB` at `425,984` tokens), and `T=3` still uses **11.5% less** (`4.32 GB`).
- **Zero-retraining inference speedups:** Pass-batched BF16 cross-pass mixers (`GroupedRMSNorm` once per pass + single Blackwell `bf16_gemv`), zero-clone fused `SlicedLoRALinear`, restored GDN/router fused kernels on LoRA layers, and loop-scaled MTP adaptive speculation (`SGLANG_ADAPTIVE_STEP_A`).

## Quick start

```bash
git clone --branch flash-next-fast https://github.com/aiueo52/sglang-rtxpro6000.git
cd sglang-rtxpro6000
python3 -m pip install flashinfer-python==0.6.17 ninja
python3 tools/assemble_flashinfer.py

hf download aiueo52/Qwen3.8-Flash-Next-HyperLoop --local-dir ./hyperloop-adapters
export TARGET_MODEL=/path/to/Qwen3.8-Flash-Next-NVFP4
export LOOP_ADAPTER_DIR=./hyperloop-adapters

# Default preset: synth (T=2, fastest & -72% shorter thinking)
CONC=4 FLASH_NEXT_EDITION=hyperloop bash serve-fast.sh wa

# Alternatives:
CONC=4 FLASH_NEXT_EDITION=hyperloop LOOP_PRESET=rlvr2 bash serve-fast.sh wa  # T=3 all-around best
CONC=4 FLASH_NEXT_EDITION=hyperloop LOOP_PRESET=s1b2k bash serve-fast.sh wa  # T=3 8x48K 104/104 (VT 1.000)
```

## Measured comparison (`K=384`, Real Packed MXFP4 KV, RTX PRO 6000 Max-Q)

All 5 arms were evaluated on the exact same machine and greedy evaluation suite (`CONC=8`, `K=384` `minigun` harness, real-packed MXFP4 KV, zero test-set contamination):

| Benchmark | Stock `T=1` | `rlvr2` `T=2` / `T=3` | `s1b2k` `T=2` / `T=3` | `synth` `T=2` / `T=3` |
|---|---:|---:|---:|---:|
| **`c=1` smoke (`tok/s`, K384)** | 245.8 | 230.2 / 183.6 | 225.0 / 192.2 | **237.2** / 186.6 |
| **Coding Think (60)** | 43/60 (71.7%) | 52 / **59 (98.3%, 0 wrong)** | **59 (0 trunc)** / **58 (0 wrong)** | **58 (96.7%)** / 54 (90.0%) |
| └ avg `<think>` tok (median) | 1,157 (1,116) | 540 (375) / 490 (393) | 360 (311) / **348 (112)** | **320 (239, −72.3%)** / 361 (238) |
| └ wall time (vs Stock `T=1`) | 121.1 s (1.00×) | 79.3 s / 87.7 s (**1.38×**) | 68.2 s (**1.78×**) / 73.8 s (**1.64×**) | **64.0 s (1.89×)** / 79.4 s |
| **Coding Direct (60)** | 52/60 (86.7%) | **60** / **60 (100%)** | 58 / 57 | 58 / **60 (100%)** |
| **GSM8K Direct (200)** | 195/200 (97.5%) | 196 / 196 (98.0%) | 194 / **197 (98.5%)** | 196 / 196 (98.0%) |
| **GSM8K Think (100)** | 99/100 (99.0%) | 98 / **99 (99.0%)** | 93 / 97 | 96 / 95 |
| **8×48K Long-Context MK / MV / NT** | 64 / 1.00 / 24 | 64 / 1.00 / 24 | 64 / 1.00 / 24 | 64 / 1.00 / 24 |
| **8×48K Long-Context VT (8)** | 0.975 (7/8) | **0.975 (7/8)** / 0.900 (6/8) | 0.750 (2/8) / **1.000 (8/8)** | 0.775 (3/8) / **0.925 (7/8)** |
| **MTP accept len (Coding Think)** | 3.08 | 4.10 / **4.59** | 3.05 / 3.05 | 3.12 / 4.10 |

## Choosing a preset

1. **`synth` (`T=2`, default):** Fastest coding and concise reasoning (`−72.3%` `<think>` tokens, `1.89×` faster wall-clock than stock `T=1`, `c=1` 96.5% of stock `tok/s`). Avoid running `synth` at `T=3` (slightly over-compressed).
2. **`rlvr2` (`T=3`):** Zero-weakness all-around champion (Coding Think `59/60` with 0 wrong logic, Direct `60/60`, GSM8K `99/100`, MTP `4.59`; at `T=2`, 8×48K VT matches stock `0.975`).
3. **`s1b2k` (`T=3`):** Long-context `T=3` champion (**8×48K 104/104 perfect, VT `1.000`**, GSM8K Direct `197/200`, median coding `<think>` `112 tok` = `−90%`).
