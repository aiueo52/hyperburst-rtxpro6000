<p align="center"><img src="docs/images/hyperburst-logo.png" alt="hyperburst" width="600"></p>

# Hyperburst: Qwen3.8-Flash-Next を RTX PRO 6000 Blackwell 1 枚で高速化

[English README](README.md) ·
[動かせるフォーク (`flash-next-fast`)](https://github.com/aiueo52/sglang-rtxpro6000/tree/flash-next-fast) ·
[公開 MTP ヘッド H4](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-MTP-H4)

**Qwen3.8-Flash-Next (NVFP4)** を **NVIDIA RTX PRO 6000 Blackwell Max-Q (96 GB, 300–325 W) 1 枚**で高速に動かすための最適化パッチ・起動設定・計測記録リポジトリです（土台: [jpezzulli/sglang-rtxpro6000](https://github.com/jpezzulli/sglang-rtxpro6000)）。

## 速度

**公開フォーク**（`flash-next-fast`, `2026-12-01`）＋公開部品のみで RTX PRO 6000 Max-Q 1 枚にて実測（画面 OFF、`wa` 適応先読み）：

- **単発 (`c=1`) 生成**: BetterBench 0.6.0 で **445.6 tok/s**（公開 MTP ヘッド [H4](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-MTP-H4) 使用／元ヘッド **391.8 tok/s**、初期 130–210 tok/s から高速化）。
- **4 件同時処理**: 合計 **734.2 tok/s**（TTFT p50 **93 ms**、各 262,144 トークン文脈、RAM 32 GB HiCache）。
- **コールド起動**: **31.5 秒**（`7fc255d`、以前の約 170 秒から短縮。初回のみのカーネルビルドは約 25 分）。

### ジャンル別 `c=1` 生成速度（greedy・思考 ON）

各ジャンル 8 問のクライアント側平均 tok/s（最小–最大）。`normal` および `hyperpro` 元は 3 起動平均、`hyperpro` + H4 は 1 起動：

| 版 + MTP ヘッド | コード編集 | 英語の文章 | 日本語の文章 | エージェント |
|---|---:|---:|---:|---:|
| `normal` + **H4**（公開） | **778** (668–877) | **330** (304–423) | **354** (304–496) | **463** (426–492) |
| `normal` + 元 | 655 (580–770) | 297 (284–356) | 323 (281–535) | 398 (355–423) |
| `hyperpro` + **H4**（公開） | **927** (725–1140) | 313 (300–327) | **373** (321–450) | 448 (408–479) |
| `hyperpro` + 元 | 819 (673–1052) | 291 (275–325) | 360 (291–492) | 422 (363–1038) ‡ |

<sub>‡ `hyperpro` 元の 3 回のうち 1 回で、エージェントの 1 問が 8,192 トークンすべてを思考に使い 1,038 tok/s で回答未完（除くと 396 tok/s）。BetterBench 全表・GSM8K 精度・当たり数・測定条件の詳細: [`docs/ja/updates/2026-11-30.md`](docs/ja/updates/2026-11-30.md)。</sub>

## 動かし方

上流 [`BUILD.md`](https://github.com/jpezzulli/sglang-rtxpro6000/blob/16e5682aad6e3335f38ec8d5711176278f12a086/BUILD.md) に従って venv（Python 3.12 / PyTorch 2.13.0+cu130 / CUDA 13 + `nvcc`）を作成・有効化し、フォークから起動します（`pip install ./python` は非対応）：

```bash
git clone --branch flash-next-fast https://github.com/aiueo52/sglang-rtxpro6000.git
cd sglang-rtxpro6000
python3 -m pip install flashinfer-python==0.6.17 ninja
python3 tools/assemble_flashinfer.py
export TARGET_MODEL=/path/to/Qwen3.8-Flash-Next-NVFP4   # hyperpro は ThinkingCap オーバーレイ
CONC=4 FLASH_NEXT_EDITION=normal bash serve-fast.sh wa  # hyperpro は FLASH_NEXT_EDITION=hyperpro
```

`http://127.0.0.1:8001/v1` で OpenAI 互換 API（モデル名 `flash-next`）が立ち上がります。高速な公開 [H4 ヘッド](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-MTP-H4) の組み込み手順は[フォークでの使い方](docs/ja/updates/2026-11-30.md#フォークで使う)を参照してください。

### 使う前に

- **GPU と版**: RTX PRO 6000 Blackwell (96 GB。他 sm120 GPU は未検証)。`normal` は `RadixArk/Qwen3.8-Flash-Next-NVFP4`、`hyperpro` は ThinkingCap オーバーレイ＋近似 MoE (`OEA`) で出力が少し変わります。
- **RAM / VRAM**: 既定ではメインメモリ約 100 GiB（`FLASH_NEXT_HICACHE_GB=32`、実測最大 100.5 GiB）、画面表示用に VRAM 7 GB 確保（`DISPLAY_RESERVE_GB=7`）。`FLASH_NEXT_HICACHE_GB` や `EXPERT_TIER_K` で削減可能（[詳細](docs/ja/updates/2026-10-27.md#必要なものと起動方法)）。
- **初回起動**: `nvcc` によるカーネルビルドが走ります（12 CPU / `MAX_JOBS=2` で約 25 分、ピーク RAM 約 20 GiB）。2 回目以降はキャッシュ再利用。
- **セキュリティ**: `127.0.0.1` バインド・推論エンドポイント無認証です。**認証プロキシなしでネットワーク公開しないでください**（[詳細](docs/ja/updates/2026-10-27.md#サーバーへのアクセスと秘密の伏せ字)）。

## ドキュメント

| 目的 | リンク |
|---|---|
| 高速化の仕組み・根拠・限界速度 | [`docs/ja/how-it-works.md`](docs/ja/how-it-works.md) · [`docs/optimizations.md`](docs/optimizations.md)（英） · [`docs/roofline.md`](docs/roofline.md)（英） |
| うまくいかなかった実験（不採用一覧） | [`docs/ja/what-did-not-work.md`](docs/ja/what-did-not-work.md) · [`docs/rejected.md`](docs/rejected.md)（英） |
| 最新の計測結果・更新履歴 | [`docs/ja/updates/2026-11-30.md`](docs/ja/updates/2026-11-30.md) · [`docs/ja/updates/2026-10-27.md`](docs/ja/updates/2026-10-27.md) · [`docs/timeline.md`](docs/timeline.md) |
| 全起動オプション・フォーク本体 README | [フォーク `README.md`](https://github.com/aiueo52/sglang-rtxpro6000/blob/7fc255d6592021900e0b0f6aec18b5ee54cc70f8/README.md)（英） · [`docs/ja/updates/2026-10-27.md#必要なものと起動方法`](docs/ja/updates/2026-10-27.md#必要なものと起動方法) |
| MTP ヘッド・トークンマップ | [Hugging Face の H4](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-MTP-H4) · [`docs/train-your-own-mtp-head.md`](docs/train-your-own-mtp-head.md) · [`tokenmaps/README.md`](tokenmaps/README.md)（英） |
| 限界と注意・再現手順・構成一覧 | [`docs/ja/limitations.md`](docs/ja/limitations.md) · [`docs/reproduce.md`](docs/reproduce.md)（英） · [`docs/ja/repository-layout.md`](docs/ja/repository-layout.md) · [`docs/README.md`](docs/README.md) |

## クレジットとライセンス

**土台とクレジット。** 本プロジェクトは **[jpezzulli/sglang-rtxpro6000](https://github.com/jpezzulli/sglang-rtxpro6000)**（`pennyroyal-main-sm120-final`, commit `16e5682aad`）および **FlashInfer 0.6.17** の上に構築されています。同フォークの Flash-Next モデル実装（QSA・ハイパーコネクション・PLE・MTP・メモリプール）は SGLang 未マージ PR [#36497](https://github.com/sgl-project/sglang/pull/36497)（Qiaolin-Yu 氏および共著者 ch-wan, ispobock, JustinTong0323, samuellees, YAMY1234, yhyang201, yizhang2077, zijiexia の各氏）、GDN MTP 状態は PR [#30967](https://github.com/sgl-project/sglang/pull/30967)（RecoverSSM）が元になっており、John Pezzulli 氏が SM120 統合・リカバリ CUDA グラフ・HiCache/NIXL 永続化と検証を行いました。まずそちらのプロジェクトを参照・クレジットしてください。

**コードおよびトークンマップのライセンス。** 本リポジトリのコードは SGLang・FlashInfer と同じく **Apache License 2.0**（`LICENSE`、詳細は `NOTICE`）です。`flash-linear-attention`（MIT）および `causal-conv1d`（BSD-3-Clause）由来ファイルに触れるパッチ部分は元ライセンスを維持します（`licenses/`, `NOTICE`）。公開トークンマップ 2 種（`public_49152.pt`, `public_32768.pt`）および `.sources.json` は Wikipedia 等の公開データ由来のため **CC BY-SA 4.0**（Apache-2.0 ではありません。`NOTICE` およびフォークの `THIRD_PARTY_NOTICES.md` 参照）です。ライセンス上の理由により MUSA `fused_add_rms_norm_kernel.mu` および Hunyuan3D の `rasterizer.*` / `mesh_processor.cpp` はフォークから削除されており利用できません。

**モデルの重み（本リポジトリには含まれません）。** 利用前に各モデルカードとライセンスを確認してください：
- [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/tree/de4b8e4d43b917e7706784d8bb445c9af86a3540) (`de4b8e4`), [bottlecapai/ThinkingCap-Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/bottlecapai/ThinkingCap-Qwen3.8-Flash-Next-NVFP4/tree/df3922b21fc28a8604cc9b31451495690d155194) (`df3922b`), [aiueo52/Qwen3.8-Flash-Next-MTP-H4](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-MTP-H4/tree/cbae682eb40e1deac2991fd5691ad2a8835d7d15) (`cbae682`): **Qwen Community License 1.0**（Apache-2.0 ではなく一部商用利用に条件あり）。
- [RadixArk/Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/RadixArk/Qwen3.8-Flash-Next-NVFP4/tree/7b719225242aacd3dbd3f9407468c2ee9a9d2594) (`7b71922`): カード表記は `other`（元モデルの条件を参照）。

<sub>実装と計測の多くは作者の指示のもと AI コーディングアシスタントと一緒に行いました。数値はすべて作者のマシンでの実測値です。</sub>
