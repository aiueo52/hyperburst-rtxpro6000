<p align="center"><img src="docs/images/hyperburst-logo.png" alt="hyperburst" width="600"></p>

# Hyperburst: Qwen3.8-Flash-Next を RTX PRO 6000 Blackwell 1 枚で高速化

[English README](README.md) ·
[動かせるフォーク (`flash-next-fast`)](https://github.com/aiueo52/sglang-rtxpro6000/tree/flash-next-fast) ·
[公開 MTP ヘッド H4](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-MTP-H4) ·
[HyperLoop アダプタ](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-HyperLoop)

**Qwen3.8-Flash-Next (NVFP4)** を **NVIDIA RTX PRO 6000 Blackwell Max-Q (96 GB, 300–325 W) 1 枚**で高速に動かすための最適化パッチ・起動設定・計測記録リポジトリです（土台: [jpezzulli/sglang-rtxpro6000](https://github.com/jpezzulli/sglang-rtxpro6000)）。

## 速度

### 最新 v5 & `hyperloop` v5 実測（`2026-12-07`・フォーク [`29c4bb9f9`](https://github.com/aiueo52/sglang-rtxpro6000/commit/29c4bb9f90dfea5f98ee48cbf939dfe6e8edfa1e)）

RTX PRO 6000 Max-Q 1 枚での単発 (`c=1`) および並列生成速度（`CONC=4`/`CONC=8`, RAM 32 GB HiCache, 画面 OFF, `wa` 適応先読み, 作者の手元 MTP ヘッド・対応表で計測／v4＋v5＋`hyperloop` v5 のエンジン最適化はすべて公開フォーク `29c4bb9f9` に反映済み）。**思考 OFF のコピー/編集（`Hybrid PLD W=32`）と、思考 ON の通常 `fnbench` は必ず区別して計測・表記しています**（greedy）：

| エディション | コピー/編集 **思考 OFF**（`verbatim` / `ce04_nothink`） | `fnbench` **思考 ON**: `code-edit` | `agent-loop` | `prose-en` | `prose-ja` | BetterBench `c=4` / `c=8` |
|---|---:|---:|---:|---:|---:|---:|
| `normal` *(厳格)* | **1,547** / **1,475** tok/s | **787** tok/s | **480** tok/s | **310** tok/s | **325** tok/s | **724** / **715** tok/s |
| `hyperpro` | **2,315** / **2,177** tok/s | **1,161** tok/s | **689** tok/s | **427** tok/s | **584** tok/s | **1,115** / **1,426** tok/s *(`CONC=8`)* |
| `hyperloop` *(非 pro, `T=2`)* | **1,705** tok/s | **991** tok/s *(+`ThinkGuard`: **1,291**)* | **513** *(+`TG`: **561**)* | **443** *(+`TG`: **472**)* | **669*** *(下記監査参照)* | — |

<sub>※ `hyperloop` の `prose-ja` tok/s は 6K greedy 反復時の見かけ受理長膨張を含むため健全な散文生成速度ではありません。詳細は下記の正直な 6K `prose-ja` 監査および [`docs/ja/updates/2026-12-07-v5-hyperloop.md`](docs/ja/updates/2026-12-07-v5-hyperloop.md) を参照してください。</sub>

- **既定 ON の v4（7 トラック）+ v5 SM120 エンジン（`2026-12-07`・[`docs/ja/updates/2026-12-07-v5-hyperloop.md`](docs/ja/updates/2026-12-07-v5-hyperloop.md)）**:
  - **起動時間（ウォームとコールドを明確区別）**: ウォーム page-cache 起動（OS RAM ページキャッシュ → PCIe Gen5×16 `22.4 GiB/s`、`MemTotal >= 180 GiB` / cgroup `>= 180 GiB` 自動ガード成立時）は **`14.5–15.9 秒`**（`hyperpro` `14.57–14.95 秒`、`normal` `14.51–15.86 秒`、初回応答 `0.077–0.132 s`）。コールド純 `O_DIRECT` 起動（または `<180 GiB` cgroup フォールバック時）は **`18.8 秒`**（`18.83 秒`、初回応答 `0.123 s`）。`minigun32` はウォーム **24.3 秒**。
  - **並列・Prefill・厳格 `normal` 無劣化**: `hyperpro`（`CONC=8`）は BetterBench `c=8` **1,425.6 tok/s**（`step_probe bs=8` ピーク **1,711.3 tok/s**）、TTFT p50 **66–68 ms**、32K/64K Prefill **17.6k / 17.1k tok/s**、GSM8K **194/200**、2×48K VT **1.000**（`CONC=4`、`CONC=8` は `0.900`）。厳格 **`normal`** は近似 v4/v5 デコードカーネルをすべて隔離 OFF（`sub5ms=0`, `MoE v3=0`, `PolicyError=0`）とし、**GSM8K 197/200**・**2×48K VT 1.000**・**1×250K VT 1.000** を厳守（32K/64K Prefill **15.6k / 15.3k tok/s**、TTFT p50 **63–64 ms**）。`minigun32`（`K=368`）は `code c=32` **1,933 tok/s**（`GSM8K 195/200`）。
  - **Opt-in の v5 機能（既定 OFF）**:
    - `SGLANG_THINK_GUARD=1`（`ThinkGuard-CUSUM` + `DRY-Spec`、既定 `dry_scope=think_only`、`<think>` 外 `0.27 µs/step` fast-skip）: `coding_think 60`（`c=4`）を `normal` で **56/60 (+11.7 pp, `truncs 9→0`)**、`hyperpro` で **59/60 (98.3%, `truncs 15→0`, 実時間 1.22×)** へ改善（`+ASC-Think`: 実時間 **1.34×**, `<think> −33.3%`）、GSM8K 介入 0 回。
    - `SGLANG_PLE_Q4=1`（CPU 4-bit ガウス Lloyd-Max N-gram PLE PTQ）: `51.20 GB` の PLE テーブルを **`26.24 GB`（PLE RAM −48.75%・VRAM 増分 0）** へ圧縮（`super` GSM8K **196/200**、2×48K VT **1.000**）。
    - `SGLANG_SM120_SUB4BIT_MOE=1`（実験的 `minigun32` デコード特化 opt-in）: ハイブリッド 3-bit `E2M1-ODD` + NVFP4 Super-Experts（MoE VRAM **−15.11 GiB**）で `minigun32` 全 **512/512 常駐**（PCIe ミス 0、`c=32` **2,128 tok/s**、2×48K VT **1.000**。デコード特化の制約: `GSM8K 194/200`、`M>64` Prefill 約 `3.6K tok/s`）。
  - **`hyperloop` v5 6K `prose-ja` の正直な反復監査**: **無改変 `T=1` ベース対照** でも 6K greedy `prose-ja` は **7/8 崩壊**（「、、」読点暴走）。Opt-in `DRY-Spec`（`dry_scope=all, allow=8`）は 512-tok 窓反復を **`8/8 → 0/8` へ完全根絶**し `6/8` が自然 `finish=stop`・`prose-en` `1/4 → 3/4 HEALTHY` へ改善する一方、6K `prose-ja` の厳格 `zlib_tail >= 0.25` は 512-tok 窓を超える 730–910 文字の長周期ループが残り **2/8**（非 greedy 併用時）が現在地です。
- **公開部品のみの基準計測（`7fc255d`＋[公開 H4 ヘッド](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-MTP-H4)）**: BetterBench `c=1` **445.6 tok/s**（元ヘッド 391.8 tok/s）、4 並列 **734.2 tok/s**、コールド起動 **31.5 秒** — 公開部品のみの全計測表は [`docs/ja/updates/2026-11-30.md`](docs/ja/updates/2026-11-30.md)。
- 最適化前の初期値: **130–210 tok/s**（`c=1`）。

## 動かし方

上流 [`BUILD.md`](https://github.com/jpezzulli/sglang-rtxpro6000/blob/16e5682aad6e3335f38ec8d5711176278f12a086/BUILD.md) に従って venv（Python 3.12 / PyTorch 2.13.0+cu130 / CUDA 13 + `nvcc`）を作成・有効化し、フォークから起動します（`pip install ./python` は非対応）：

```bash
git clone --branch flash-next-fast https://github.com/aiueo52/sglang-rtxpro6000.git
cd sglang-rtxpro6000
python3 -m pip install flashinfer-python==0.6.17 ninja
python3 tools/assemble_flashinfer.py
export TARGET_MODEL=/path/to/Qwen3.8-Flash-Next-NVFP4   # hyperpro は ThinkingCap オーバーレイ
CONC=4 FLASH_NEXT_EDITION=normal bash serve-fast.sh wa  # 厳格無劣化／hyperpro は FLASH_NEXT_EDITION=hyperpro (CONC=4|8)

# 任意の v5 opt-in フラグ（既定 OFF）:
#   SGLANG_THINK_GUARD=1           (ThinkGuard-CUSUM + DRY-Spec、既定 think_only)
#   SGLANG_PLE_Q4=1                (CPU 4-bit N-gram PLE PTQ、PLE RAM -48.75%)
#   SGLANG_SM120_SUB4BIT_MOE=1     (実験的 minigun32 512/512 3-bit 全常駐)

# hyperloop v5（非 pro 標準ベース＋Looped Transformer＋v5 精度ガード）:
hf download aiueo52/Qwen3.8-Flash-Next-HyperLoop --local-dir ./hyperloop-adapters
export LOOP_ADAPTER_DIR=./hyperloop-adapters
CONC=4 FLASH_NEXT_EDITION=hyperloop bash serve-fast.sh wa  # LOOP_PRESET=synth (既定, T=2) | rlvr2 (T=3) | s1b2k (T=3)
# minigun32（実験的 32 並列・ピン留めエキスパート階層化＋実パック MXFP4 KV）:
bash serve-fast.sh minigun32
```

`http://127.0.0.1:8001/v1` で OpenAI 互換 API（モデル名 `flash-next`）が立ち上がります。すべての SM120 CUDA / C++ 拡張は初回起動時に `$SGLANG_JIT_CACHE_DIR` へ自動 JIT ビルドされます。高速な公開 [H4 ヘッド](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-MTP-H4) の組み込み手順は[フォークでの使い方](docs/ja/updates/2026-11-30.md#フォークで使う)を参照してください。

### 使う前に

- **GPU**: RTX PRO 6000 Blackwell (96 GB。他 sm120 GPU は未検証)。
- **RAM / VRAM**: 既定ではメインメモリ約 100 GiB（`FLASH_NEXT_HICACHE_GB=32`、実測最大 100.5 GiB。`SGLANG_PLE_Q4=1` で PLE RAM を約 `25 GB` 削減でき、`FLASH_NEXT_HICACHE_GB` や `EXPERT_TIER_K` でも調整可能）、画面表示用に VRAM 7 GB 確保（`DISPLAY_RESERVE_GB=7`、[詳細](docs/ja/updates/2026-10-27.md#必要なものと起動方法)）。ウォーム page-cache バルク読込は `MemTotal >= 180 GiB`・`MemAvailable >= 120 GiB`・cgroup `memory.max >= 180 GiB` をすべて満たす場合のみ自動有効化し、未達時は自動で `O_DIRECT` へフォールバックします。
- **初回起動**: `nvcc` による FlashInfer/SGLang/SM120 カーネルビルドが走ります（12 CPU / `MAX_JOBS=2` で約 25 分、ピーク RAM 約 20 GiB）。2 回目以降はキャッシュ再利用。
- **セキュリティ**: `127.0.0.1` バインド・推論エンドポイント無認証です。**認証プロキシなしでネットワーク公開しないでください**（[詳細](docs/ja/updates/2026-10-27.md#サーバーへのアクセスと秘密の伏せ字)）。

## エディション（名前の意味）

| 名前 | 位置づけ | 主な内容 |
|---|---|---|
| **`normal`** | **厳格な無劣化基準** | 密層/KV の FP8 化と出力を変えない SM120 最適化のみ（`PRUNE_TAU=0`, `SGLANG_GDN_QKVZ_NVFP4=0`, 無劣化 BF16 HC Prefill、厳密 SM120 低 M MoE v2.6 決定論 FP32 最終和、数学的無劣化 Hybrid PLD `W=32`、SM120 ドラフト高速化＋CUDA 13 `WHILE`）。近似 v4/v5 カーネルは全 OFF で **GSM8K 197/200**・**2×48K**・**1×250K ニードル VT 1.000** を維持。 |
| **`super`** | **OEA なしの実用高速化** | 近似 MoE ルーティング（`OEA=0`）なしで `PRUNE_TAU=0.08`・RHT-256 MSE 4-bit 密層（`d4_rht`）・H22 ハイブリッド `lm_head`・FP8 HC Prefill・SM120 低 M MoE v2.6 det・Hybrid PLD `W=32` を適用。 |
| **`hyper`** / **`hyperpro`** | **フル v4+v5 SM120 最適化** | `d4_rht`＋H22 49K `lm_head`＋統合 32K+256 ドラフトヘッド＋SM120 低 M MoE v2.6 det（`M<=64`）＋v5 ネイティブ FP4×FP4 `OMMA.SF.16864` MoE v3（`M>=16`）＋1-launch NVFP4 Shared Expert＋1-launch GDN `qkvz+ba`（`M<=8`）＋0-atomic `out_proj v4`（`M<=4`）＋SM120 ドラフト高速化＋CUDA 13 `WHILE`＋Hybrid PLD `W=32`＋Poisson バッチ Q14 L-OEA（`bs=1..8`）＋高速 Prefill ＆ 起動。末尾の **`pro`** は [ThinkingCap](https://huggingface.co/bottlecapai/ThinkingCap-Qwen3.8-Flash-Next-NVFP4) 重みオーバーレイ適用。 |
| **`hyperloop`** | **長考短縮＆コーディング精度向上（非 pro）** | 標準 `RadixArk` ベース＋v4+v5 エンジン＆ 64L/80L 精度ガード（`PRUNE_TAU=0`, `L1_guard_p2_k4`, 厳密 W4A16 MoE v2.6 det, SE CUDA 遮断）＋Triton 融合クロスパス/LoRA カーネル＋Hybrid PLD `W=32`＋Looped Transformer（`T=2`/`T=3`、[HyperLoop アダプタ](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-HyperLoop)。`CONC<=4, T=2` は FP8 KV、`CONC>=8` または `T>=3` は実パック RHT-256 MXFP4 KV）。コーディング `<think>` を **58〜72% 削減**しつつ正答率を **71.7% → 96.7〜98.3%** へ引き上げ、opt-in `SGLANG_THINK_GUARD=1` とも好相性（[v5 詳細](docs/ja/updates/2026-12-07-v5-hyperloop.md) · [v3 アダプタ詳細](docs/ja/updates/2026-12-03-hyperloop.md)）。 |
| **`minigun`** / **`minigun32`** *(実験中)* | **16/32 並列・大容量 KV** | ピン留め MoE エキスパート階層化（`ExpertTierBulkLoader`, `K=416/368`）＋SM120 低 M MoE（`M<=64`）＋route-only Q14 L-OEA＋疎な高 BS グラフ＋実パック MXFP4 KV（約 170 万トークン KV、ウォーム起動 24.3 秒、`code c=32` 1,933 tok/s）。opt-in `SGLANG_SM120_SUB4BIT_MOE=1` で 512/512 3-bit 全常駐（`c=32` 2,128 tok/s・デコード特化）。 |

<sub>公開フォーク [`29c4bb9f9`](https://github.com/aiueo52/sglang-rtxpro6000/commit/29c4bb9f90dfea5f98ee48cbf939dfe6e8edfa1e)（`flash-next-fast`）では全 5 エディション（`normal`・`super`・`hyper`・`hyperpro`・`hyperloop`）・`minigun`/`minigun32`・全 v5 opt-in フラグが利用可能です。</sub>

## ドキュメント

| 目的 | リンク |
|---|---|
| 高速化の仕組み・根拠・限界速度 | [`docs/ja/how-it-works.md`](docs/ja/how-it-works.md) · [`docs/optimizations.md`](docs/optimizations.md)（英） · [`docs/roofline.md`](docs/roofline.md)（英） |
| うまくいかなかった実験（不採用一覧） | [`docs/ja/what-did-not-work.md`](docs/ja/what-did-not-work.md) · [`docs/rejected.md`](docs/rejected.md)（英） |
| 公開フォークの計測結果・更新履歴 | [`docs/ja/updates/2026-12-07-v5-hyperloop.md`](docs/ja/updates/2026-12-07-v5-hyperloop.md) · [`docs/ja/updates/2026-12-04-v3-full10.md`](docs/ja/updates/2026-12-04-v3-full10.md) · [`docs/ja/updates/2026-12-03-hyperloop.md`](docs/ja/updates/2026-12-03-hyperloop.md) · [`docs/ja/updates/2026-11-30.md`](docs/ja/updates/2026-11-30.md) · [`docs/ja/updates/2026-10-27.md`](docs/ja/updates/2026-10-27.md) · [`docs/timeline.md`](docs/timeline.md) |
| 全起動オプション・フォーク本体 README | [フォーク `README.md`](https://github.com/aiueo52/sglang-rtxpro6000/blob/flash-next-fast/README.md)（英） · [`docs/ja/updates/2026-10-27.md#必要なものと起動方法`](docs/ja/updates/2026-10-27.md#必要なものと起動方法) |
| MTP ヘッド・トークンマップ | [Hugging Face の H4](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-MTP-H4) · [`docs/train-your-own-mtp-head.md`](docs/train-your-own-mtp-head.md) · [`tokenmaps/README.md`](tokenmaps/README.md)（英） |
| 限界と注意・再現手順・構成一覧 | [`docs/ja/limitations.md`](docs/ja/limitations.md) · [`docs/reproduce.md`](docs/reproduce.md)（英） · [`docs/ja/repository-layout.md`](docs/ja/repository-layout.md) · [`docs/README.md`](docs/README.md) |

## クレジットとライセンス

**土台とクレジット。** 本プロジェクトは **[jpezzulli/sglang-rtxpro6000](https://github.com/jpezzulli/sglang-rtxpro6000)**（`pennyroyal-main-sm120-final`, commit `16e5682aad`）および **FlashInfer 0.6.17** の上に構築されています。同フォークの Flash-Next モデル実装（QSA・ハイパーコネクション・PLE・MTP・メモリプール）は SGLang 未マージ PR [#36497](https://github.com/sgl-project/sglang/pull/36497)（Qiaolin-Yu 氏および共著者 ch-wan, ispobock, JustinTong0323, samuellees, YAMY1234, yhyang201, yizhang2077, zijiexia の各氏）、GDN MTP 状態は PR [#30967](https://github.com/sgl-project/sglang/pull/30967)（RecoverSSM）が元になっており、John Pezzulli 氏が SM120 統合・リカバリ CUDA グラフ・HiCache/NIXL 永続化と検証を行いました。まずそちらのプロジェクトを参照・クレジットしてください。

**コードおよびトークンマップのライセンス。** 本リポジトリのコードは SGLang・FlashInfer と同じく **Apache License 2.0**（`LICENSE`、詳細は `NOTICE`）です。`flash-linear-attention`（MIT）および `causal-conv1d`（BSD-3-Clause）由来ファイルに触れるパッチ部分は元ライセンスを維持します（`licenses/`, `NOTICE`）。公開トークンマップ 2 種（`public_49152.pt`, `public_32768.pt`）および `.sources.json` は Wikipedia 等の公開データ由来のため **CC BY-SA 4.0**（Apache-2.0 ではありません。`NOTICE` およびフォークの `THIRD_PARTY_NOTICES.md` 参照）です。ライセンス上の理由により MUSA `fused_add_rms_norm_kernel.mu` および Hunyuan3D の `rasterizer.*` / `mesh_processor.cpp` はフォークから削除されており利用できません。

**モデルの重み（本リポジトリには含まれません）。** 利用前に各モデルカードとライセンスを確認してください：
- [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/tree/de4b8e4d43b917e7706784d8bb445c9af86a3540) (`de4b8e4`), [bottlecapai/ThinkingCap-Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/bottlecapai/ThinkingCap-Qwen3.8-Flash-Next-NVFP4/tree/df3922b21fc28a8604cc9b31451495690d155194) (`df3922b`), [aiueo52/Qwen3.8-Flash-Next-MTP-H4](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-MTP-H4/tree/cbae682eb40e1deac2991fd5691ad2a8835d7d15) (`cbae682`), [aiueo52/Qwen3.8-Flash-Next-HyperLoop](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-HyperLoop/tree/30e00b4e1608aa2a80cb332aa312260f9a1537f5) (`30e00b4`): **Qwen Community License 1.0**（Apache-2.0 ではなく一部商用利用に条件あり）。
- [RadixArk/Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/RadixArk/Qwen3.8-Flash-Next-NVFP4/tree/7b719225242aacd3dbd3f9407468c2ee9a9d2594) (`7b71922`): カード表記は `other`（元モデルの条件を参照）。

<sub>実装と計測の多くは作者の指示のもと AI コーディングアシスタントと一緒に行いました。数値はすべて作者のマシンでの実測値です。</sub>
