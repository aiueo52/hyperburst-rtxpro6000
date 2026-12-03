# 2026-12-03 — `hyperloop` 版：Looped Transformer（`T=2` / `T=3`）＋実パック MXFP4 KV 公開

公開フォーク commit [`50da2fc`](https://github.com/aiueo52/sglang-rtxpro6000/commit/50da2fc47d4c42025d8cf4c46f79f514e4b47d87)（`flash-next-fast`）にて、非 pro（ThinkingCap なし・標準 `RadixArk` ベース）の **`hyperloop`** エディションと、自前学習した Looped アダプタ 3 本（[aiueo52/Qwen3.8-Flash-Next-HyperLoop](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-HyperLoop)、Qwen Community License 1.0）を公開しました。

## `hyperloop` の特徴

- **非 pro 標準ベース**: 標準の `RadixArk/Qwen3.8-Flash-Next-NVFP4` 上で動作します（ThinkingCap オーバーレイ不要）。
- **Looped Transformer（本体重み凍結・69.2M アダプタ）**: 中間 16 層（`layers 16..31`）を `CrossPassMixer`＋`WorkspaceEntry`＋ルーティング/出力 LoRA 経由で `T=2` または `T=3` 周回させます（VRAM 追加約 138 MB BF16、MoE エキスパート複製ゼロ。[jasontitus/loopedqwen](https://github.com/jasontitus/loopedqwen) MIT の設計を参考に SGLang へ実装）。Qwen3.8-Flash-Next の弱点だった長考（`<think>`）を **58〜72% 削減**しつつ、コーディング正答率を **71.7% → 96.7〜98.3%** へ引き上げ、実時間でも標準 `T=1` の **1.38〜1.89 倍高速**に完了します。
- **実パック `RHT-256 + OCP MXFP4` KV（`SGLANG_QSA_PACKED_MXFP4=1`）**: QSA KV を 136 B/head（FP8 比 −46.9%）へ実パックするため、`T=2` でも標準 FP8 `T=1` より **KV VRAM を 29.1% 削減**（`3.46 GB` vs `4.88 GB` @ 425,984 tok）、`T=3` でも **−11.5%**（`4.32 GB`）に収まります。
- **再学習なしの推論高速化**: パス一括 BF16 Mixer・ゼロコピー結合 `SlicedLoRALinear`・LoRA 層での GDN/ルーター融合カーネル復帰・ループ補正 MTP 適応先読み（`SGLANG_ADAPTIVE_STEP_A`）を同梱。

## 動かし方

```bash
git clone --branch flash-next-fast https://github.com/aiueo52/sglang-rtxpro6000.git
cd sglang-rtxpro6000
python3 -m pip install flashinfer-python==0.6.17 ninja
python3 tools/assemble_flashinfer.py

hf download aiueo52/Qwen3.8-Flash-Next-HyperLoop --local-dir ./hyperloop-adapters
export TARGET_MODEL=/path/to/Qwen3.8-Flash-Next-NVFP4
export LOOP_ADAPTER_DIR=./hyperloop-adapters

# 既定プリセット: synth（T=2・最速＆思考 -72%）
CONC=4 FLASH_NEXT_EDITION=hyperloop bash serve-fast.sh wa

# プリセット切替:
CONC=4 FLASH_NEXT_EDITION=hyperloop LOOP_PRESET=rlvr2 bash serve-fast.sh wa  # T=3 万能ベスト
CONC=4 FLASH_NEXT_EDITION=hyperloop LOOP_PRESET=s1b2k bash serve-fast.sh wa  # T=3 8x48K 全問満点
```

## 実測比較（同一 `K=384`・実パック MXFP4 KV・RTX PRO 6000 Max-Q）

全 5 系統を同一マシン・同一 `K=384` `minigun` 評価条件（`CONC=8`・greedy・テストセット重複ゼロ）で実測した比較表です：

| ベンチマーク | 標準 `T=1` | `rlvr2` (`T=2` / `T=3`) | `s1b2k` (`T=2` / `T=3`) | `synth` (`T=2` / `T=3`) |
|---|---:|---:|---:|---:|
| **`c=1` smoke (`tok/s`, K384)** | 245.8 | 230.2 / 183.6 | 225.0 / 192.2 | **237.2** / 186.6 |
| **Coding Think (60問)** | 43/60 (71.7%) | 52 / **59 (98.3%, 誤答0)** | **59 (打切0)** / **58 (誤答0)** | **58 (96.7%)** / 54 (90.0%) |
| └ 平均 `<think>` (中央値) | 1,157 (1,116) | 540 (375) / 490 (393) | 360 (311) / **348 (112)** | **320 (239, −72.3%)** / 361 (238) |
| └ 総実行時間 (標準比) | 121.1s (1.00×) | 79.3s / 87.7s (**1.38×**) | 68.2s (**1.78×**) / 73.8s (**1.64×**) | **64.0s (1.89×)** / 79.4s |
| **Coding Direct (60問)** | 52/60 (86.7%) | **60** / **60 (100%)** | 58 / 57 | 58 / **60 (100%)** |
| **GSM8K Direct (200問)** | 195/200 (97.5%) | 196 / 196 (98.0%) | 194 / **197 (98.5%)** | 196 / 196 (98.0%) |
| **GSM8K Think (100問)** | 99/100 (99.0%) | 98 / **99 (99.0%)** | 93 / 97 | 96 / 95 |
| **8×48K 長文 MK / MV / NT** | 64 / 1.00 / 24 | 64 / 1.00 / 24 | 64 / 1.00 / 24 | 64 / 1.00 / 24 |
| **8×48K 長文 VT (8問)** | 0.975 (7/8) | **0.975 (7/8)** / 0.900 (6/8) | 0.750 (2/8) / **1.000 (8/8)** | 0.775 (3/8) / **0.925 (7/8)** |
| **MTP 受理長 (Coding Think)** | 3.08 | 4.10 / **4.59** | 3.05 / 3.05 | 3.12 / 4.10 |

## 3 プリセットの使い分け

1. **`synth`（`T=2`・既定）**: 最速・長考極限短縮（`<think>` 平均 **−72.3%**、実時間 **1.89 倍速**、`c=1` は標準の 96.5%）。※ `synth` の `T=3` は思考がやや過圧縮になるため `T=2` 運用推奨。
2. **`rlvr2`（`T=3`）**: 全タスク穴ゼロの万能ベスト（Coding Think **59/60・誤答 0**、Direct **60/60**、GSM8K **99/100**、MTP **4.59**、`T=2` で 8×48K VT **0.975**）。
3. **`s1b2k`（`T=3`）**: 長文 `T=3` 最強（**8×48K 104/104 満点・VT `1.000`**、GSM8K Direct **197/200**、Coding 思考中央値 **112 tok = −90%**）。
