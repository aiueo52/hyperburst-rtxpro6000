<p align="center"><img src="docs/images/hyperburst-logo.png" alt="hyperburst" width="600"></p>

# Hyperburst: Qwen3.8-Flash-Next を RTX PRO 6000 Blackwell 1 枚で高速化

[English README](README.md) ·
[動かせるフォーク (`flash-next-fast`)](https://github.com/aiueo52/sglang-rtxpro6000/tree/flash-next-fast) ·
[公開 MTP ヘッド H4](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-MTP-H4) ·
[HyperLoop アダプタ](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-HyperLoop)

**Qwen3.8-Flash-Next (NVFP4)** を **NVIDIA RTX PRO 6000 Blackwell Max-Q (96 GB, 300–325 W) 1 枚**で高速に動かすための最適化パッチ・起動設定・計測記録リポジトリです（土台: [jpezzulli/sglang-rtxpro6000](https://github.com/jpezzulli/sglang-rtxpro6000)）。

## 速度

### 最新 4 分野 & BetterBench 実測（`2026-12-04`・フォーク [`6398fe0`](https://github.com/aiueo52/sglang-rtxpro6000/commit/6398fe0a0)）

RTX PRO 6000 Max-Q 1 枚での単発 (`c=1`) 生成速度（`CONC=4`, RAM 32 GB HiCache, 画面 OFF, `wa` 適応先読み, 作者の手元 MTP ヘッド・対応表で計測／エンジン側の最適化はすべて公開フォーク `6398fe0` に反映済み）。4 分野は各ジャンル 8 問のクライアント側平均 tok/s（最小–最大、greedy・思考 ON）、BetterBench 0.6.0 は 8 カテゴリ加重 `c=1` 生成中央値：

| エディション | コード編集 | 英語の文章 | 日本語の文章 | エージェント | BetterBench `c=1` |
|---|---:|---:|---:|---:|---:|
| `normal` *(厳格)* | **742** (690–783) | **289** (281–299) | **317** (285–397) | **445** (415–465) | **425.2** tok/s |
| `hyperpro` | **1,065** (1030–1094) | **434** (389–511) | **507** (419–555) | **561** (509–616) | **574.6** tok/s |
| `hyperloop` *(非 pro, `T=2`)* | **484** (453–507) | **264** (225–303) | **346** (174–507) | **322** (305–365) | — |

- **並列・Prefill・起動・精度（`2026-12-04`・[`docs/ja/updates/2026-12-04-v3-full10.md`](docs/ja/updates/2026-12-04-v3-full10.md)）**:
  - `hyperpro` はコード編集で **全 8 問 1,000 tok/s 超え**（平均 **1,065**・中央値 **1,067 tok/s**）、4 並列合計 **909.7 tok/s**（8 並列 **903.3 tok/s**）、TTFT p50 **93 ms**、32K/64K Prefill **14.8k / 14.7k tok/s**、起動 **22.4 秒**（初回応答 `0.135 s`）、GSM8K **195/200**、2×48K ニードル VT **1.000**。
  - 厳格 `normal` は 4 並列 **665.3 tok/s**、32K/64K Prefill **14.6k / 14.5k tok/s**、起動 **22.2 秒**（初回応答 `0.153 s`）、GSM8K **197/200**、2×48K・1×250K ニードル VT **1.000**。
  - `hyperloop`（`SYNTH T=2`）は長考 −72% 削減に加えて全 4 分野のステップ速度が **+6.8〜9.2%**、コード編集 TTFT が **−12.3%** 改善。実験的 `minigun32` は **30.8 秒**起動を達成。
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
CONC=4 FLASH_NEXT_EDITION=normal bash serve-fast.sh wa  # hyperpro は FLASH_NEXT_EDITION=hyperpro

# hyperloop（非 pro 標準ベース＋Looped Transformer＋実パック MXFP4 KV）:
hf download aiueo52/Qwen3.8-Flash-Next-HyperLoop --local-dir ./hyperloop-adapters
export LOOP_ADAPTER_DIR=./hyperloop-adapters
CONC=4 FLASH_NEXT_EDITION=hyperloop bash serve-fast.sh wa  # LOOP_PRESET=synth (既定, T=2) | rlvr2 (T=3) | s1b2k (T=3)
# minigun32（実験的 32 並列・ピン留めエキスパート階層化＋実パック MXFP4 KV）:
bash serve-fast.sh minigun32
```

`http://127.0.0.1:8001/v1` で OpenAI 互換 API（モデル名 `flash-next`）が立ち上がります。高速な公開 [H4 ヘッド](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-MTP-H4) の組み込み手順は[フォークでの使い方](docs/ja/updates/2026-11-30.md#フォークで使う)を参照してください。

### 使う前に

- **GPU**: RTX PRO 6000 Blackwell (96 GB。他 sm120 GPU は未検証)。
- **RAM / VRAM**: 既定ではメインメモリ約 100 GiB（`FLASH_NEXT_HICACHE_GB=32`、実測最大 100.5 GiB）、画面表示用に VRAM 7 GB 確保（`DISPLAY_RESERVE_GB=7`）。`FLASH_NEXT_HICACHE_GB` や `EXPERT_TIER_K` で削減可能（[詳細](docs/ja/updates/2026-10-27.md#必要なものと起動方法)）。
- **初回起動**: `nvcc` によるカーネルビルドが走ります（12 CPU / `MAX_JOBS=2` で約 25 分、ピーク RAM 約 20 GiB）。2 回目以降はキャッシュ再利用。
- **セキュリティ**: `127.0.0.1` バインド・推論エンドポイント無認証です。**認証プロキシなしでネットワーク公開しないでください**（[詳細](docs/ja/updates/2026-10-27.md#サーバーへのアクセスと秘密の伏せ字)）。

## エディション（名前の意味）

| 名前 | 位置づけ | 主な内容 |
|---|---|---|
| **`normal`** | **厳格な無劣化基準** | 密層/KV の FP8 化と出力を変えない SM120 最適化のみ（`PRUNE_TAU=0`, `SGLANG_GDN_QKVZ_NVFP4=0`, 無劣化 BF16 HC Prefill）。長文精度（250K ニードル `1.000`）を維持。 |
| **`super`** | **OEA なしの実用高速化** | 近似 MoE ルーティング（`OEA=0`）なしで `PRUNE_TAU=0.08`・RHT-256 MSE 4-bit 密層（`d4_rht`）・H22 ハイブリッド `lm_head`・FP8 HC Prefill を適用。 |
| **`hyper`** / **`hyperpro`** | **1,000 tok/s 超えの攻め構成** | SM120 フル最適化スタック：`d4_rht`＋H22 49K デュアルストリーム `lm_head`＋統合 32K+256 4-in-1 ドラフトヘッド＋SM120 低 M NVFP4 Fused MoE（`SGLANG_SM120_LOWM_MOE=1`）＋プロローグ内 Q14 バッチ合意 L-OEA（`L4_guard_k6_k3_cons`, `bs=1..8`）＋融合 RHT-256/QSA/HC カーネル。末尾の **`pro`** は [ThinkingCap](https://huggingface.co/bottlecapai/ThinkingCap-Qwen3.8-Flash-Next-NVFP4) 重みオーバーレイ適用を意味します。 |
| **`hyperloop`** | **長考短縮＆コーディング精度向上（非 pro）** | 標準 `RadixArk` ベース（ThinkingCap なし）＋最新 `hyper` v3 カーネル群＋実パック `RHT-256 + OCP MXFP4` KV（`T=2` で FP8 `T=1` 比 KV −29%）＋Looped Transformer（`T=2`/`T=3`、[HyperLoop アダプタ](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-HyperLoop)）。コーディングの `<think>` を **58〜72% 削減**しつつ正答率を **71.7% → 96.7〜98.3%** へ引き上げ、実時間でも **1.38〜1.89 倍高速**（[詳細](docs/ja/updates/2026-12-03-hyperloop.md)）。 |
| **`minigun`** / **`minigun32`** *(実験中)* | **16/32 並列・大容量 KV** | ピン留め MoE エキスパート階層化（`ExpertTierBulkLoader`, `K=416/368`）＋疎な高 BS グラフ＋実パック 4-bit MXFP4 KV キャッシュ（96 GB 1 枚で約 170 万トークン KV、起動 30.8 秒）。 |

<sub>公開フォーク [`6398fe0`](https://github.com/aiueo52/sglang-rtxpro6000/commit/6398fe0a0)（`flash-next-fast`）では全 5 エディション（`normal`・`super`・`hyper`・`hyperpro`・`hyperloop`）および `minigun`/`minigun32` プロファイルがすべて利用可能です。</sub>

## ドキュメント

| 目的 | リンク |
|---|---|
| 高速化の仕組み・根拠・限界速度 | [`docs/ja/how-it-works.md`](docs/ja/how-it-works.md) · [`docs/optimizations.md`](docs/optimizations.md)（英） · [`docs/roofline.md`](docs/roofline.md)（英） |
| うまくいかなかった実験（不採用一覧） | [`docs/ja/what-did-not-work.md`](docs/ja/what-did-not-work.md) · [`docs/rejected.md`](docs/rejected.md)（英） |
| 公開フォークの計測結果・更新履歴 | [`docs/ja/updates/2026-12-04-v3-full10.md`](docs/ja/updates/2026-12-04-v3-full10.md) · [`docs/ja/updates/2026-12-03-hyperloop.md`](docs/ja/updates/2026-12-03-hyperloop.md) · [`docs/ja/updates/2026-11-30.md`](docs/ja/updates/2026-11-30.md) · [`docs/ja/updates/2026-10-27.md`](docs/ja/updates/2026-10-27.md) · [`docs/timeline.md`](docs/timeline.md) |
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
