<p align="center"><img src="docs/images/hyperburst-logo.png" alt="hyperburst" width="600"></p>

# hyperburst: Mistral 5 Nano (`95B-A7B`) ＆ Qwen3.8-Flash-Next を RTX PRO 6000 Blackwell 1 枚で高速化

[English README](README.md) ·
[Mistral 5 Nano エンジン (`mistral5/`)](mistral5/README.ja.md) ·
[Mistral 5 公開オーバーレイ (`Mistral-5-Nano-hyperburst`)](https://huggingface.co/aiueo52/Mistral-5-Nano-hyperburst) ·
[Qwen3.8 フォーク (`flash-next-fast`)](https://github.com/aiueo52/sglang-rtxpro6000/tree/flash-next-fast) ·
[Qwen3.8 公開 MTP H4](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-MTP-H4) ·
[Qwen3.8 HyperLoop](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-HyperLoop)

**Mistral 5 Nano Preview (`NemoChonk-Nano-95B-A7B-Preview`, 95.2B-A6.7B)** 向けのスタンドアロン C++20 / CUDA 13 推論エンジン **[`hyperburst` & `hyperloop` (`mistral5/`)](mistral5/README.ja.md)**、および **Qwen3.8-Flash-Next (NVFP4)** 向けの最適化パッチ・起動設定・計測記録（土台: [jpezzulli/sglang-rtxpro6000](https://github.com/jpezzulli/sglang-rtxpro6000)）を **NVIDIA RTX PRO 6000 Blackwell Max-Q (96 GB, 300–325 W) 1 枚**向けにまとめたリポジトリです。

---

## NEW (`2026-12-21`): `hyperburst` & `hyperloop`（`Mistral 5 Nano Preview` 単一 GPU ネイティブ C++/CUDA エンジン）

**技術詳細・全ベンチマーク解説:** [`docs/ja/updates/2026-12-21-mistral5-hyperloop.md`](docs/ja/updates/2026-12-21-mistral5-hyperloop.md) · **C++20/CUDA 13 エンジン本体:** [`mistral5/`](mistral5/README.ja.md) · **公開オーバーレイ重み:** [`aiueo52/Mistral-5-Nano-hyperburst`](https://huggingface.co/aiueo52/Mistral-5-Nano-hyperburst)

- **`hyperloop`（`--mode hyperloop`、Rank-256 Residual-Gate `T=2` Tail-8 Looped Transformer + Dual-Span `D8` Tree8）**: 最終 8 サブレイヤ（`64..71`）をエキスパート経路再利用つきで 2 周反復（追加コスト `~0.86 ms`/round）することで、**厳密無損失の `normal` ベースモデルより低い Held-out Gold NLL（`1.3653 → 1.2642`, `-0.1011`）および低い Prose Perplexity（`20.7436 → 20.2552`, `-0.4884`）を達成**（Blind 思考 60 問 `59/60`・EOS `60/60`、ライブ 15 問 `15/15` 全完走［`Math 3/3`］）しながら、`prose-en`（思考 ON、`c=1`）で **`423.34` CUDA decode / `405.51` HTTP tok/s（TTFT `27.27 ms`）**、`c=32` で **`1,835.3` CUDA tok/s** を実現。
- **`hyper`（`--precision hyper`、1-pass Dual-Span `[THINK]` vs `Answer` `D8` Tree8）**: 無改変の `mistralai/NemoChonk-Nano-95B-A7B-Preview` ベース重み上で動作（本リポジトリのエディション命名規則により `pro` は外部 ThinkingCap 重みオーバーレイ専用）し、`prose-en`（思考 ON）で **`489.77` CUDA decode / `469.64` HTTP tok/s（TTFT `24.34 ms`）**、`All-15` 統合 **`510.99` decode / `484.80` HTTP tok/s**、`code-edit` **`743.54` decode tok/s**、思考 OFF `copy/edit` **`912.25` decode / `773.90` HTTP tok/s**、`c=32` **`2,014.1` CUDA decode tok/s**。
- **フルカスタム `SM120a` C++20 / CUDA 13 エンジン（`0` cuBLAS）**: 全 **608 / 608** `sm_120a` SASS 関数で **`0` stack / `0` spill / `0` `LDL` / `0` `STL`** を検証済み。`160-CTA` Tensor-Core `pole_tensor` Latent-MoE、2 タイル 96-CTA 統合 `GDP` WY-Householder + PDL、単一 CUDA Graph 内オーバーヘッド `0.00 ms` の `[THINK]`/`Answer` アダプタ切替（`c=1`）、マルチ SM 圧縮非 Greedy サンプリング、短プロンプト Compact Prefill を搭載。
- **公開 5 大 Frontier ベンチマーク（`hyperloop`、全 `1,334/1,334` 試行完走・エラー `0`）**: **AIME 2025 I+II `100.0%`（`120/120` 4 回全満点・切詰 `0`）**、**Google IFEval `92.42%`（`500/541`）**、**GPQA-Diamond `83.84%`（`166/198`；未切り詰め分 `91.71%` [`166/181`]）**、**LiveCodeBench v6 `78.29%`（`137/175`）**、**AllenAI IFBench `73.00%`（`219/300`）**。

| ベンチマーク / 指標（`1× RTX PRO 6000 Max-Q`, 300 W） | **`hyperloop`** (`--mode hyperloop`, `T=2`) | **`hyper`** (`--precision hyper`, 1-pass) | **`normal`** (`--precision normal`, 無損失) |
| --- | ---: | ---: | ---: |
| `prose-en` (思考 ON, CUDA / HTTP tok/s) | **`423.34` / `405.51`** | **`489.77` / `469.64`** | `272.57` / `258.62` |
| `prose-ja` (思考 ON, CUDA / HTTP tok/s) | `385.14` / `371.26` | **`486.55` / `470.70`** | `233.31` / `224.88` |
| `All-15` 統合 (思考 ON, CUDA / HTTP tok/s) | **`426.84` / `403.60`** | **`510.99` / `484.80`** | `294.52` / `279.78` |
| `code-edit` (思考 ON, CUDA / HTTP tok/s) | `640.27` / `556.15` | **`743.54` / `646.72`** | `363.90` / `334.38` |
| `tool-call` (思考 ON, CUDA / HTTP tok/s) | `609.17` / `346.85` | **`653.45` / `393.25`** | `400.29` / `222.81` |
| `copy/edit` (思考 OFF, CUDA / HTTP tok/s)\* | `895.81` / `750.12` | **`912.25` / `773.90`** | `594.56` / `493.75` |
| バッチ `c=4 / c=8 / c=32` (CUDA decode tok/s) | `466.0` / `922.5` / **`1,835.3`** | `552.1` / `1,014.0` / **`2,014.1`** | `487.9` / `817.5` / `2,044.8` |
| TTFT (`prose-en`) | **`27.27 ms`** | **`24.34 ms`** | `46.88 ms` |
| | | | |
| Held-out Gold NLL *(2,412 tok; 低いほど優秀)* | **`1.2642`** *(ベース超え)* | `1.5523` | `1.3653` |
| Blind 10-Passage Prose PPL *(低いほど優秀)* | **`20.2552`** *(ベース超え)* | `28.7300` | `20.7436` |
| Blind 60 問思考評価 (`EOS`) | **`59 / 60` (`60/60`)** | `59 / 60` (`59/60`) | `59 / 60` (`60/60`) |
| **AIME 2025 I+II** (`30×4 = 120`, `\boxed{}`) | **`100.0%` (`120 / 120`)** | — | — |
| **Google IFEval** (`541`, 厳格プロンプト) | **`92.42%` (`500 / 541`)** | — | — |
| **GPQA-Diamond** (`198`, `\boxed{A..D}`) | **`83.84%` (`166 / 198`)** | — | — |
| **LiveCodeBench v6** (`175`, `test6_only`) | **`78.29%` (`137 / 175`)** | — | — |
| **AllenAI IFBench** (`300`, 厳格プロンプト) | **`73.00%` (`219 / 300`)** | — | — |

<sub>\* `copy/edit`（`reasoning_effort="none"`）では `hyperloop`・`hyper` が編集後コードを Markdown コードフェンス付きで返したため、フェンス無し生 Python 構文木一致では `0/3`（`normal` は `3/3`）；思考 ON の `All-15` では `hyperloop` が `15/15` 全完走（`Math 3/3`、`hyper`・`normal` は `14/15`）。公開 5 スイート Frontier ベンチマークは `hyperloop` を `c=6, seed=42, T=1.0, top_p=1.0, min_p=0.005`、GPQA / AIME / LCB v6 は上限 `65,536`（`reasoning_effort="max"`）、IFEval / IFBench は上限 `32,768`（`reasoning_effort="high"`）で計測（`hyper`・`normal` は未実施 `—`）。AIME 2025 は標準最終 `\boxed{}` 整数採点（`120/120 = 100.0%`: `pass@1 = avg@4 = maj@4 = 100.0%`、切詰 `0`；旧生パーサ `99/120 = 82.50%`）、GPQA-Diamond は単一最終 `\boxed{A..D}` 採点（`166/198 = 83.84%`、未切り詰め分 `166/181 = 91.71%`；Mistral 5 Nano のインライン LaTeX `\(\boxed{\mathrm{B}}\)` 表記によりデリミタ非対応の旧正規表現では `195/198` 件が無回答扱い）。全詳細: [`docs/ja/updates/2026-12-21-mistral5-hyperloop.md`](docs/ja/updates/2026-12-21-mistral5-hyperloop.md)。</sub>

### `hyperburst` クイックスタート（`Mistral 5 Nano Preview`）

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
python3 -m hyperburst_mistral5.server --mode hyperloop      # 主役 T=2 looped（または --precision hyper / --precision normal）
```

---

## Qwen3.8-Flash-Next の速度（v6 & `hyperloop` v6）

### 最新 v6 & `hyperloop` v6 公開（`2026-12-09`・フォーク [`31d982ca5`](https://github.com/aiueo52/sglang-rtxpro6000/commit/31d982ca5e5252ea49348dabae8688f663aa30fb)）

**v6 の主な新機能（[詳細な日本語解説](docs/ja/updates/2026-12-09-v6.md)）**:
- **長距離マルチターン・ツールコール安定性フォレンジック、C5F 全 111 箇所クリーン CTA EXIT ＆ `HB_STABLE_TOOLCALL=1`**: 専用ベンチ `bench/toolcall_long_stability.py`（4 シナリオ・24〜28 ターン・54K〜95.9K 文脈・5 モード）を新設し、SM120 Blackwell `PREEXIT` PDL レース（**全 111 箇所**: Triton `pdl_trigger` 64 箇所＋全 5 本 SM120 `.cu` `pdl_finish_cta` 47 箇所を **C5F クリーンハードウェア CTA EXIT** へ統一し **`0 PREEXIT` / `0 CCTL.IVALL` / Forced-Replay `+5.88%`**）、Split-K `.cg` リセット 12 箇所、`fast_topk` 同期、`reject_sampling` OOV `248319`、投機ペナルティ 88〜97% 欠落、`HybridPLD` `-1` OOB ＆スロットリーク、3 系統スクラッチ競合、および `hyperloop` の未 clone `anchor` 31 回破壊を完全根治。公式 5 モード長距離ツールコール検証の結果：
  - **`v6 hyperpro` 既定**: **`349/351（99.43% Valid）`**・**後半 T21–35 `71/71（100.0%）`**・**構造破損 0 件**（`436.6 / 444.6 tok/s`、後半 `510–533 tok/s`）。
  - **`v6 hyperpro` + `HB_STABLE_TOOLCALL=1`（1 フラグ安定プリセット）**: **`350/350（100.0% Valid / 100.0% Schema / 0 エラー）`**・**後半 T21–35 `70/70（100.0%）`**（`354.7–384.3 tok/s`、後半 `401–437 tok/s`）。安全実証済みの SM120 高速化（`MoE v3` / `H22 49K` / `SE_LOWBIT` / `HC_MODE` / `OUTPROJ_V4` / `PLD v2`）はすべて維持。
  - **`v6 normal` 厳格隔離**: **`349/351（99.43%）`**・**後半 `72/72（100.0%）`**・**構造破損 0 件**・**`GSM8K 197/200 strict（98.5%）/ 198/200 lenient（99.0%）`**・**`2×48K`＆`1×250K VT 1.000`**。
- **公式統合 `hyperpro` ABBA（`v5` vs `v6`・`CONC=4, HiCache=32G`）**: `fnbench` 4 分野幾何平均 **`635.1 → 659.7 tok/s（+3.87%）`**（`prose-ja +16.11%`, `agent-loop +2.54%`, `prose-en +0.87%`, `code-edit −2.99%`［`fwd/s +0.10%`］）、**`BetterBench` Prefill 2K〜64K 全深度向上**（`2K +0.84%`, `8K +1.61%`, `16K +2.17%`, **`32K +2.74%`［`17,948 tok/s`］**, **`64K +3.12%`［`17,613 tok/s`］**）、`BetterBench` Decode 合計 `c1 517.4 (−1.3%) / c4 1,081.7 (−2.0%) / c8 1,093.9 (+0.1%)`、**`GSM8K 194/200（97.0%）`**、**`2×48K VT 1.000`**、50 問 Logit-KL **`top1 50/50（100.0%）`（`kl_mean 0.0103`）**。
- **SM120 SASS 最適化（`−133.7 µs/step`・全 1,229 カーネル 0-spill）＆無劣化 `PLD v2 ThinkTmpl`**: ネイティブ `cvt.rn.bf16x2.e4m3x2`、0-SMEM `MoE v2.6 fc2`（`−77.4 µs`）、`hc_k2_up_fp8`（`−30.7 µs`）、`se_fused_nvfp4` K128（`−5.1 µs`）、全 111 箇所 C5F クリーン CTA EXIT（全 1,229 SM120 カーネル **`0 B stack / 0 spill / 0 LDL / 0 STL`**）、さらに学習ゼロ・数学的無劣化 `PLD v2 ThinkTmpl`（`hyper`/`hyperpro`/`hyperloop` 既定 ON・`normal`/`super` OFF）。
- **ウォーム起動 ＆ `SGLANG_PLE_Q4=1 (THP=0)`**: 単一スロット Warm Boot **`14.2 秒`**（`CONC=4, HiCache=32G` 公式統合中央値 **`22.7 秒`**、短文 TTFT p50 `50.5–52.7 ms`）。Zen 5 AVX-512 `ple_q4_cpu.cpp`（`5.59×` パック）＋ `SGLANG_PLE_Q4_THP=0`（Linux THP 48.15 秒コンパクション停止を解消）でホスト RAM RSS **`85.52 → 61.16 GB（−24.4 GB / −28.5%）`**、`CONC=4 HiCache=32G` 起動 **`25.3 秒`**（単一スロット `64.4 → 20.4 秒 [3.15×]`）・短文 TTFT `48.9 ms`。
- **公式 `hyperloop` v6（`T=2` 64L・`anchor` 31 回破壊修正＋`dry_reset_on_think_end=1` 4,096 窓 DRY）**: **`coding_think-60` `57/60 → 59/60（98.3%, trunc=0）`**、**`GSM8K 195/200（97.5% strict / 196/200 lenient）`**、日本語 6K 長編小説 **`0/3` ループ（`rep120=0`・全 3 本 `finish=stop` 完結）**、`2×48K VT 1.000`、`fnbench` ループ上限到達 **`28/32 → 8/32`** ＆実効 `fwd/s` **`prose-ja +20.1%` / `prose-en +5.4%` / `agent-loop +3.0%`**。
- **新規 v6 opt-in フラグ（すべて既定 OFF）**: `SGLANG_GDN_REPLAYSSM_V2=1`（**`minigun32 c=32` ABBA `2,011.2 → 2,232.8 tok/s [+11.02%]`**、`2×48K VT 1.000`；`hyperpro c=8 1,414 → 1,452 tok/s [+2.7%]`）、`SGLANG_SPARSE_CTX_ENABLE=1`（古典 IR ベースの純 `input_ids` 多段スパン選択：**240K `c=1` TTFT `27.5×`・KV `117.3×` 削減**、**240K `c=8` 実時間 `112.3s → 3.20s [35.1×]`**、**`2×48K VT 1.000`［5-hop `vt 1.000`］**、CPU フィルタ `9.78 ms`、追加 VRAM `0`）、`HB_STABLE_TOOLCALL=1`、無劣化 `TreeWY`/`LumoTree`/`Graft`、および `SGLANG_HB_BENCH_V2_HOOKS=1`（2 分・±0.2% Forced-Token Replay + 1-shot `concurrency=1` Logit-KL）。

RTX PRO 6000 Max-Q 1 枚での単発 (`c=1`) および並列生成速度の基準表（`CONC=4`/`CONC=8`, RAM 32 GB HiCache, 画面 OFF, `wa` 適応先読み, 作者の手元 MTP ヘッド・対応表で計測／v4＋v5＋v6＋`hyperloop` v6 のエンジン最適化はすべて公開フォーク `31d982ca5` に反映済み）。**思考 OFF のコピー/編集（`Hybrid PLD W=32`）と、思考 ON の通常 `fnbench` は必ず区別して計測・表記しています**（greedy）：

| エディション | コピー/編集 **思考 OFF**（`verbatim` / `ce04_nothink`） | `fnbench` **思考 ON**: `code-edit` | `agent-loop` | `prose-en` | `prose-ja` | BetterBench `c=4` / `c=8` |
|---|---:|---:|---:|---:|---:|---:|
| `normal` *(v6 厳格)* | **1,547** / **1,475** tok/s | **891.0** tok/s | **467.6** tok/s | **305.3** tok/s | **328.3** tok/s | **715.8** / **722.4** tok/s |
| `hyperpro` *(v6 ABBA)* | **2,315** / **2,177** tok/s | **1,162.6** tok/s | **626.9** tok/s | **428.4** tok/s | **607.4\*** tok/s | **1,081.7** / **1,093.9** *(c=4 設定)* · **1,452** *(`CONC=8 + ReplaySSM`)* |
| `hyperloop` *(v6 非 pro `T=2` + DRY-4096)* | **1,705** tok/s | **705.4** *(p90 **836.3**)* tok/s | **510.4** tok/s | **391.0** tok/s | **386.0** tok/s *(`0/3` 6K ループ)* | — |

<sub>\* `hyperpro`（既定 DRY OFF）の greedy 6K `prose-ja` は大半の設問で後半反復に入り `Hybrid PLD` が反復列にヒットして最大 `843 tok/s` まで加速しています。非反復設問の実測中央値は **約 440 tok/s** です（`SGLANG_THINK_GUARD=1` で DRY-4096 を有効化可能。v6 `hyperloop` は既定で DRY-4096 有効のためループ上限到達が `28/32 → 8/32` へ激減し、実効 `fwd/s` は `prose-ja +20.1%` 高速化）。公式 v6 ABBA 全表は [`docs/ja/updates/2026-12-09-v6.md`](docs/ja/updates/2026-12-09-v6.md) を参照してください。</sub>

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

# 任意の v5/v6 opt-in フラグ（既定 OFF、hyperloop DRY-4096 を除く）:
#   HB_STABLE_TOOLCALL=1           (1 フラグ完全安定 hyperpro ツールコール: 350/350 = 100%/100%)
#   SGLANG_THINK_GUARD=1           (ThinkGuard-CUSUM + 4096 窓 O(1) DRY-Spec + </think> リセット)
#   SGLANG_PLE_Q4=1                (CPU 4-bit N-gram PLE PTQ、Host RSS -24.4 GB、起動 25.3 秒)
#   SGLANG_GDN_REPLAYSSM_V2=1      (SM120 ReplaySSM v2、minigun32 c=32 +11.02% / hyperpro c=8 +2.7%)
#   SGLANG_SPARSE_CTX_ENABLE=1     (古典IR純input_ids 32K-240K Prefill & KV選択: 240K c=1 27.5x, c=8 35.1x, KV 117x削減)
#   SGLANG_SM120_SUB4BIT_MOE=1     (実験的 minigun32 512/512 3-bit 全常駐)
#   SGLANG_GDN_TREE_WY=1           (実験的・無劣化動的投機ツリー +LUMOTREE_PLE/+GRAFT)
#   SGLANG_HB_BENCH_V2_HOOKS=1     (opt-in Forced-Token Replay & 1-shot concurrency=1 Logit-KL)

# hyperloop v6（非 pro 標準ベース＋Looped Transformer＋v6 anchor/Triton/64L-prepin＋既定 DRY-4096）:
hf download aiueo52/Qwen3.8-Flash-Next-HyperLoop --local-dir ./hyperloop-adapters
export LOOP_ADAPTER_DIR=./hyperloop-adapters
CONC=4 FLASH_NEXT_EDITION=hyperloop bash serve-fast.sh wa  # LOOP_PRESET=synth (既定, T=2) | rlvr2 (T=3) | s1b2k (T=3)
# minigun32（実験的 32 並列・ピン留めエキスパート階層化＋実パック MXFP4 KV。SGLANG_GDN_REPLAYSSM_V2=1 併用で 2,232.8 tok/s ABBA）:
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
| **`hyper`** / **`hyperpro`** | **フル v4–v6 SM120 最適化** | `d4_rht`＋H22 49K `lm_head`＋統合 32K+256 ドラフトヘッド＋0-SMEM SM120 低 M MoE v2.6 det（`M<=64`）＋ネイティブ FP4×FP4 `OMMA.SF.16864` MoE v3（`M>=16`）＋1-launch NVFP4 Shared Expert（K128）＋1-launch GDN `qkvz+ba`（`M<=8`）＋0-atomic `out_proj v4`（`M<=4`）＋全 111 箇所 C5F クリーン CTA EXIT（`0 PREEXIT` / `0 CCTL.IVALL`）＋SM120 ドラフト高速化＋CUDA 13 `WHILE`＋Hybrid PLD `W=32`＋**`PLD v2 ThinkTmpl`**＋Poisson バッチ Q14 L-OEA（`bs=1..8`）＋高速 Prefill（`32K +2.74% / 64K +3.12%`）。50K〜95K 厳格マルチターン・ツールコール用途（`350/350 = 100.0%`）には **`HB_STABLE_TOOLCALL=1`** を付与。末尾の **`pro`** は [ThinkingCap](https://huggingface.co/bottlecapai/ThinkingCap-Qwen3.8-Flash-Next-NVFP4) 重みオーバーレイ適用。 |
| **`hyperloop`** | **長考短縮＆コーディング精度向上（非 pro）** | 標準 `RadixArk` ベース＋v4–v6 エンジン＆ 64L/80L 精度ガード（`PRUNE_TAU=0`, `L1_guard_p2_k4`, 0-SMEM 厳密 W4A16 MoE v2.6 det, SE CUDA 遮断）＋v6 未 clone `anchor` 31 回破壊修正＋`M>=2` 融合 Triton 復活＋64L HiCache prepin（`557056`）＋Hybrid PLD `W=32`＋`PLD v2 ThinkTmpl`＋**既定の較正済 4,096 窓 DRY（`</think>` リングリセット）**（`DRY_SCOPE=all, DRY_LONG_BYPASS=24, DRY_SEED_PROMPT=0, DRY_RESET_ON_THINK_END=1`、`coding_think 59/60 [98.3%, trunc=0]`・`GSM8K 195/200`・6K 小説 `0/3` ループ、`SGLANG_THINK_GUARD=0` で解除可）＋Looped Transformer（`T=2`/`T=3`、[HyperLoop アダプタ](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-HyperLoop)）（[v6 詳細](docs/ja/updates/2026-12-09-v6.md) · [v5 詳細](docs/ja/updates/2026-12-07-v5-hyperloop.md) · [v3 アダプタ詳細](docs/ja/updates/2026-12-03-hyperloop.md)）。 |
| **`minigun`** / **`minigun32`** *(実験中)* | **16/32 並列・大容量 KV** | ピン留め MoE エキスパート階層化（`ExpertTierBulkLoader`, `K=416/368`）＋SM120 低 M MoE（`M<=64`）＋route-only Q14 L-OEA＋疎な高 BS グラフ＋実パック MXFP4 KV（約 170 万トークン KV、基準 `2,011.2 tok/s` `c=32`。opt-in `SGLANG_GDN_REPLAYSSM_V2=1` で **`2,232.8 tok/s [+11.02%]` ABBA**・`2×48K VT 1.000`）。opt-in `SGLANG_SM120_SUB4BIT_MOE=1` で 512/512 3-bit 全常駐（`c=32` 2,128 tok/s・デコード特化）。 |

<sub>公開フォーク [`31d982ca5`](https://github.com/aiueo52/sglang-rtxpro6000/commit/31d982ca5e5252ea49348dabae8688f663aa30fb)（`flash-next-fast`）では全 5 エディション（`normal`・`super`・`hyper`・`hyperpro`・`hyperloop`）・`minigun`/`minigun32`・全 v5/v6 opt-in フラグが利用可能です。</sub>

## ドキュメント

| 目的 | リンク |
|---|---|
| 高速化の仕組み・根拠・限界速度 | [`docs/ja/how-it-works.md`](docs/ja/how-it-works.md) · [`docs/optimizations.md`](docs/optimizations.md)（英） · [`docs/roofline.md`](docs/roofline.md)（英） |
| うまくいかなかった実験（不採用一覧） | [`docs/ja/what-did-not-work.md`](docs/ja/what-did-not-work.md) · [`docs/rejected.md`](docs/rejected.md)（英） |
| 公開フォークの計測結果・更新履歴 | [`docs/ja/updates/2026-12-21-mistral5-hyperloop.md`](docs/ja/updates/2026-12-21-mistral5-hyperloop.md) · [`mistral5/README.ja.md`](mistral5/README.ja.md) · [`docs/ja/updates/2026-12-09-v6.md`](docs/ja/updates/2026-12-09-v6.md) · [`docs/ja/updates/2026-12-07-v5-hyperloop.md`](docs/ja/updates/2026-12-07-v5-hyperloop.md) · [`docs/ja/updates/2026-12-04-v3-full10.md`](docs/ja/updates/2026-12-04-v3-full10.md) · [`docs/ja/updates/2026-12-03-hyperloop.md`](docs/ja/updates/2026-12-03-hyperloop.md) · [`docs/ja/updates/2026-11-30.md`](docs/ja/updates/2026-11-30.md) · [`docs/ja/updates/2026-10-27.md`](docs/ja/updates/2026-10-27.md) · [`docs/timeline.md`](docs/timeline.md) |
| 全起動オプション・フォーク本体 README | [フォーク `README.md`](https://github.com/aiueo52/sglang-rtxpro6000/blob/flash-next-fast/README.md)（英） · [`docs/ja/updates/2026-10-27.md#必要なものと起動方法`](docs/ja/updates/2026-10-27.md#必要なものと起動方法) |
| MTP ヘッド・トークンマップ | [Hugging Face の H4](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-MTP-H4) · [`docs/train-your-own-mtp-head.md`](docs/train-your-own-mtp-head.md) · [`tokenmaps/README.md`](tokenmaps/README.md)（英） |
| 限界と注意・再現手順・構成一覧 | [`docs/ja/limitations.md`](docs/ja/limitations.md) · [`docs/reproduce.md`](docs/reproduce.md)（英） · [`docs/ja/repository-layout.md`](docs/ja/repository-layout.md) · [`docs/README.md`](docs/README.md) |

## クレジットとライセンス

**土台とクレジット。** 本プロジェクトは **[jpezzulli/sglang-rtxpro6000](https://github.com/jpezzulli/sglang-rtxpro6000)**（`pennyroyal-main-sm120-final`, commit `16e5682aad`）および **FlashInfer 0.6.17** の上に構築されています。同フォークの Flash-Next モデル実装（QSA・ハイパーコネクション・PLE・MTP・メモリプール）は SGLang 未マージ PR [#36497](https://github.com/sgl-project/sglang/pull/36497)（Qiaolin-Yu 氏および共著者 ch-wan, ispobock, JustinTong0323, samuellees, YAMY1234, yhyang201, yizhang2077, zijiexia の各氏）、GDN MTP 状態は PR [#30967](https://github.com/sgl-project/sglang/pull/30967)（RecoverSSM）が元になっており、John Pezzulli 氏が SM120 統合・リカバリ CUDA グラフ・HiCache/NIXL 永続化と検証を行いました。まずそちらのプロジェクトを参照・クレジットしてください。

**コードおよびトークンマップのライセンス。** 本リポジトリのコードは SGLang・FlashInfer と同じく **Apache License 2.0**（`LICENSE`、詳細は `NOTICE`）です。`flash-linear-attention`（MIT）および `causal-conv1d`（BSD-3-Clause）由来ファイルに触れるパッチ部分は元ライセンスを維持します（`licenses/`, `NOTICE`）。公開トークンマップ 2 種（`public_49152.pt`, `public_32768.pt`）および `.sources.json` は Wikipedia 等の公開データ由来のため **CC BY-SA 4.0**（Apache-2.0 ではありません。`NOTICE` およびフォークの `THIRD_PARTY_NOTICES.md` 参照）です。ライセンス上の理由により MUSA `fused_add_rms_norm_kernel.mu` および Hunyuan3D の `rasterizer.*` / `mesh_processor.cpp` はフォークから削除されており利用できません。

**モデルの重み（本リポジトリには含まれません）。** 利用前に各モデルカードとライセンスを確認してください：
- [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (`9cd610c`) および [aiueo52/Mistral-5-Nano-hyperburst](https://huggingface.co/aiueo52/Mistral-5-Nano-hyperburst)（`mtp_dual_d8/` & `hyperloop/`）: **Mistral 5 Ecosystem Open-Weight License**（`Attribution notice: 2026 - Mistral`、Apache-2.0 ではなく収益閾値超・Model as a Service 提供時に商用条件あり）。
- [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/tree/de4b8e4d43b917e7706784d8bb445c9af86a3540) (`de4b8e4`), [bottlecapai/ThinkingCap-Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/bottlecapai/ThinkingCap-Qwen3.8-Flash-Next-NVFP4/tree/df3922b21fc28a8604cc9b31451495690d155194) (`df3922b`), [aiueo52/Qwen3.8-Flash-Next-MTP-H4](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-MTP-H4/tree/cbae682eb40e1deac2991fd5691ad2a8835d7d15) (`cbae682`), [aiueo52/Qwen3.8-Flash-Next-HyperLoop](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-HyperLoop/tree/30e00b4e1608aa2a80cb332aa312260f9a1537f5) (`30e00b4`): **Qwen Community License 1.0**（Apache-2.0 ではなく一部商用利用に条件あり）。
- [RadixArk/Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/RadixArk/Qwen3.8-Flash-Next-NVFP4/tree/7b719225242aacd3dbd3f9407468c2ee9a9d2594) (`7b71922`): カード表記は `other`（元モデルの条件を参照）。

<sub>実装と計測の多くは作者の指示のもと AI コーディングアシスタントと一緒に行いました。数値はすべて作者のマシンでの実測値です。</sub>
