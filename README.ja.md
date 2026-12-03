<p align="center"><img src="docs/images/hyperburst-logo.png" alt="hyperburst" width="600"></p>

# Hyperburst: Qwen3.8-Flash-Next を RTX PRO 6000 Blackwell 1 枚で高速化

[English README](README.md) ·
[動かせるフォーク (`flash-next-fast`)](https://github.com/aiueo52/sglang-rtxpro6000/tree/flash-next-fast) ·
[公開 MTP ヘッド H4](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-MTP-H4) ·
[HyperLoop アダプタ](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-HyperLoop)

**Qwen3.8-Flash-Next (NVFP4)** を **NVIDIA RTX PRO 6000 Blackwell Max-Q (96 GB, 300–325 W) 1 枚**で高速に動かすための最適化パッチ・起動設定・計測記録リポジトリです（土台: [jpezzulli/sglang-rtxpro6000](https://github.com/jpezzulli/sglang-rtxpro6000)）。

## 速度

### 最新 4 分野 & BetterBench 実測（`2026-12-03`・手元本番ビルド）

RTX PRO 6000 Max-Q 1 枚での単発 (`c=1`) 生成速度（`CONC=4`, RAM 32 GB HiCache, 画面 OFF, `wa` 適応先読み, 非公開 MTP ヘッド・対応表を使用／公開フォークへ順次反映予定）。4 分野は各ジャンル 8 問のクライアント側平均 tok/s（最小–最大、greedy・思考 ON）、BetterBench 0.6.0 は 8 カテゴリ加重 `c=1` 生成中央値：

| エディション | コード編集 | 英語の文章 | 日本語の文章 | エージェント | BetterBench `c=1` |
|---|---:|---:|---:|---:|---:|
| `normal` *(厳格)* | **754** (690–859) | **282** (277–290) | **305** (285–361) | **415** (394–432) | **405.0** tok/s |
| `hyperpro` | **979** (907–1065) | **367** (327–416) | **487** (336–613) | **514** (431–647) | **506.7** tok/s |

- **4 並列・Prefill・起動（`2026-12-03`）**: `hyperpro` は 4 件同時合計 **759.4 tok/s**（TTFT p50 **98 ms**、コールド起動 **36.2 秒**、GSM8K **197/200**）。厳格 `normal` は 4 件同時合計 **666.0 tok/s**（TTFT p50 **91 ms**、32K Prefill **14.3k tok/s**、コールド起動 **32.2 秒**、250K ニードル VT **1.000**）。
- **現行公開フォーク（`7fc255d`・公開部品のみ＋[公開 H4 ヘッド](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-MTP-H4)）**: BetterBench `c=1` **445.6 tok/s**（元ヘッド 391.8 tok/s）、4 並列 **734.2 tok/s**、コールド起動 **31.5 秒** — 公開フォーク側の全計測表は [`docs/ja/updates/2026-11-30.md`](docs/ja/updates/2026-11-30.md)。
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
| **`normal`** | **厳格な無劣化基準** | 密層/KV の FP8 化と出力を変えない最適化のみ（`PRUNE_TAU=0`, `SGLANG_GDN_QKVZ_NVFP4=0`）。長文精度（250K ニードル `1.000`）を維持。 |
| **`hyper`** / **`hyperpro`** | **挑戦的な tok/s 重視** | 出力へのわずかな変化を許容して生成速度を +25〜60% 攻める構成（近似 MoE ルーティング `OEA`／バッチ合意 top-k、最新ビルドでは RHT-256 4-bit 密層＋ハイブリッド `lm_head` も併用）。末尾の **`pro`** は [ThinkingCap](https://huggingface.co/bottlecapai/ThinkingCap-Qwen3.8-Flash-Next-NVFP4) 重みオーバーレイ適用を意味します。 |
| **`hyperloop`** | **長考短縮＆コーディング精度向上（非 pro）** | 標準 `RadixArk` ベース（ThinkingCap なし）＋OEA＋実パック `RHT-256 + OCP MXFP4` KV（`T=2` で FP8 `T=1` 比 KV −29%）＋Looped Transformer（`T=2`/`T=3`、[HyperLoop アダプタ](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-HyperLoop)）。コーディングの `<think>` を **58〜72% 削減**しつつ正答率を **71.7% → 96.7〜98.3%** へ引き上げ、実時間でも **1.38〜1.89 倍高速**（[詳細](docs/ja/updates/2026-12-03-hyperloop.md)）。 |
| **`minigun32`** *(実験中)* | **32 並列・大容量 KV** | MoE エキスパート階層化 (`EXPERT_TIER_K`)＋実パック 4-bit MXFP4 KV キャッシュ（96 GB 1 枚で約 170 万トークン KV）。 |

<sub>現行公開フォーク (`50da2fc`) で利用できるのは厳格 `normal`・`hyperpro`（OEA + ThinkingCap）・`hyperloop`（非 pro Looped + 実パック MXFP4 KV）です。最新 `hyperpro` の 4-bit 密層・合意ルーティングと `minigun32` は順次公開フォークへ反映予定です。</sub>

## ドキュメント

| 目的 | リンク |
|---|---|
| 高速化の仕組み・根拠・限界速度 | [`docs/ja/how-it-works.md`](docs/ja/how-it-works.md) · [`docs/optimizations.md`](docs/optimizations.md)（英） · [`docs/roofline.md`](docs/roofline.md)（英） |
| うまくいかなかった実験（不採用一覧） | [`docs/ja/what-did-not-work.md`](docs/ja/what-did-not-work.md) · [`docs/rejected.md`](docs/rejected.md)（英） |
| 公開フォークの計測結果・更新履歴 | [`docs/ja/updates/2026-12-03-hyperloop.md`](docs/ja/updates/2026-12-03-hyperloop.md) · [`docs/ja/updates/2026-11-30.md`](docs/ja/updates/2026-11-30.md) · [`docs/ja/updates/2026-10-27.md`](docs/ja/updates/2026-10-27.md) · [`docs/timeline.md`](docs/timeline.md) |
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
