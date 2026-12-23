# 2026-12-21 — `hyperburst` & `hyperloop` 公開：Mistral 5 Nano Preview (`95B-A7B`) を RTX PRO 6000 Blackwell (`SM120a`) 1 枚で無損失ベース超え精度＆`400+ tok/s` 推論

[`mistral5/`](../../../mistral5/README.ja.md) に、**Mistral 5 Nano Preview（`mistralai/NemoChonk-Nano-95B-A7B-Preview`、総パラメータ 95.2B / 活性 6.7B、最大 1M コンテキスト）** を **NVIDIA RTX PRO 6000 Blackwell Max-Q（96 GB GDDR7、188 SMs、300 W）1 枚**で高速動作させる 100% フルスクラッチ・スタンドアロン **C++20 / CUDA 13（`SM120a`）** 連続バッチ推論エンジン **`hyperburst`** および **`hyperloop`** を公開しました（cuBLAS 依存 **0**、全 **608 / 608** 個の `sm_120a` カーネルで **0 B stack / 0 spill / 0 `LDL` / 0 `STL`** を検証済）。

公開オーバーレイ重み（`mtp_dual_d8/` および `hyperloop/`）は単一の Hugging Face リポジトリ **[`aiueo52/Mistral-5-Nano-hyperburst`](https://huggingface.co/aiueo52/Mistral-5-Nano-hyperburst)** から取得できます。

---

## 1. ハイライト＆統合サマリー表

従来の量子化・近似ルーティング高速化は速度と引き換えにわずかな Loss 劣化を伴うのが一般的でした。主役モードである **`hyperloop`（`--mode hyperloop`）** は、全 72 サブレイヤのうち最終 8 サブレイヤ（`64..71`: `DSA 64 + MoE 65,67 + GDP 66,68,70 + Dense 69,71`）を **蒸留済み Rank-256 Residual-Gate ブリッジ（`0.50 KL + 0.50 Gold CE`）＋エキスパート経路再利用で 2 周反復（`T=2` Looped Transformer）** し、さらに **オーバーヘッド `0.00 ms` の Dual-Span（`[THINK]` vs `Answer`）Target-Aligned `D8` Tree8 MTP ドラフタ**と統合することで、速度とベース超え品質を同時に達成しています：

- **速度（`prose-en` 思考 ON、`c=1`、greedy）**: **`423.34` CUDA decode tok/s**（**`405.51` End-to-End HTTP tok/s**、TTFT **`27.27 ms`**）— 厳密無損失 `normal` ベースライン（`272.57` decode / `258.62` HTTP tok/s、TTFT `46.88 ms`）比で **約 1.55〜1.57 倍高速**、32 並列バッチ（`c=32`）では **`1,835.30` CUDA decode tok/s**。
- **1-pass 最速特化エディション（`hyper`, `--precision hyper`）**: 無改変の `mistralai/NemoChonk-Nano-95B-A7B-Preview` ベース重み上で動作（本リポジトリの命名規則に従い `pro` は外部 ThinkingCap ベース重みオーバーレイ専用）し、`prose-en` 思考 ON で **`489.77` CUDA decode / `469.64` HTTP tok/s**（TTFT **`24.34 ms`**）、`All-15` 統合で **`510.99` decode / `484.80` HTTP tok/s**、`code-edit` で **`743.54` decode tok/s**、思考 OFF `copy/edit` で **`912.25` decode tok/s**、`c=32` バッチで **`2,014.09` CUDA decode tok/s**。
- **ベース超えの品質証明（`hyperloop` vs 無損失 `normal`）**: Held-out Gold NLL が **`1.3653 → 1.2642（-0.1011 改善）`**（2,412 トークン）、Blind 10-Passage Prose Perplexity が **`20.7436 → 20.2552（-0.4884 改善）`** といずれも無圧縮・無損失ベースモデルを上回り、Blind 60 問思考評価 **`59/60`（`EOS 60/60` 完走率 100%）**、実機 15 リクエスト検証でも **`15/15` 全件完走（`Math 3/3`）**（`normal` は `14/15`）。
- **公開 5 大 Frontier ベンチマーク（`hyperloop`、全 `1,334/1,334` 試行完走・エラー `0`）**: **AIME 2025 I+II `100.0%`（`120/120`: `pass@1`・`avg@4`・`maj@4` 全満点・切り詰め `0`）**、**Google IFEval `92.42%`（`500/541`）**、**GPQA-Diamond `83.84%`（`166/198`；未切り詰め分 `91.71%` [`166/181`]）**、**LiveCodeBench v6 `78.29%`（`137/175`）**、**AllenAI IFBench `73.00%`（`219/300`）**。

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

---

## 2. ワークロード別スピード＆レイテンシ詳細表（`1× RTX PRO 6000 Blackwell Max-Q`, 300 W）

**計測定義:**
- **HTTP tok/s**: プロンプト Prefill・連続バッチスケジューリング・SSE ストリーミング・Tekken v15 逐次デトークナイズ・クライアント受信までをすべて含む End-to-End 実効スループット。
- **CUDA decode tok/s**: 同一のライブ HTTP リクエスト実行中に本番 `cudaGraphLaunch` 前後を CUDA イベントで挟んで計測した純 GPU デコード速度。
- **TTFT**: 最初の非空の思考・本文・ツールコール断片がストリーム到達するまでの実測中央値（ミリ秒）。
- 単一クライアント思考 ON 行は `reasoning_effort` の `low`・`high`・`max` をプール（生成トークン総数 ÷ 所要時間合計、greedy `temperature=0`、上限 `1,024` トークン；`All-15` は 5 分野 × 3 強度の計 15 リクエスト統合）。`Copy/edit OFF · tree16` 行は `--verifier tree16 --draft-min-gap 0 --capacity 4`（`normal` の `tree8`/`tree16` 行は `--drafter-overlay ./overlays/mtp_dual_d8 --drafter-topology dp --verifier tree8|tree16 --capacity 4`；それ以外の `normal` 行は既定の標準 `linear3`）。並列 `c=4 / c=8 / c=32` は同期 SSE ウェーブ（上限 `256` トークン、`--capacity 32 --prefix-snapshots 0 --page-count 4096 --prefill-chunk 1024`）。
- **ビルド履歴と非 Greedy 高速化:** 速度表 33 行および Frontier 公開ベンチ 1,334 試行（`T=1.0, top_p=1.0, min_p=0.005`）は 605 カーネル検証ベースライン上で計測し、公開コミットではそこにゼロスピルのマルチ SM 圧縮サンプリングカーネル 3 本（計 `608 / 608` カーネル 0-spill、`compute-sanitizer --tool memcheck` 検証済）および非 Greedy 時ランク木提案を追加しています（`temperature=0` Greedy 時の CUDA Graph 実行は不変のまま、日常対話 `T > 0` 単一ストリーム時の `hyperloop` 速度を `2.5` 倍へ引き上げ）。

### 2.1 `hyperloop`（`--mode hyperloop` · `T=2` Tail-8 Looped + Dual-Span `D8` `tree8`）

| ワークロード | HTTP tok/s | CUDA tok/s | IDs / Round | TTFT (ms) | 常駐 GiB | 生成 ID 数 | 完走 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Copy/edit OFF · tree8`\* | `750.12` | `895.81` | `6.714` | `15.87` | `69.41` | `423` | `3 / 3` |
| `Copy/edit OFF · tree16`\* | `664.95` | `775.58` | `8.812` | `19.63` | `70.29` | `423` | `3 / 3` |
| `Code-edit · ON` | `556.15` | `640.27` | `4.483` | `76.82` | `69.41` | `901` | `3 / 3` |
| `Prose EN · ON` | **`405.51`** | **`423.34`** | `2.838` | **`27.27`** | `69.41` | `684` | `3 / 3` |
| `Prose JA · ON` | `371.26` | `385.14` | `2.498` | `31.19` | `69.41` | `797` | `3 / 3` |
| `Tool call · ON` | `346.85` | `609.17` | `4.083` | `34.85` | `69.41` | `98` | `3 / 3` |
| `Math · ON` | `372.03` | `380.30` | `2.612` | `47.36` | `69.41` | `1943` | **`3 / 3`** |
| `All 15 · ON` *(統合)* | **`403.60`** | **`426.84`** | `2.893` | `37.86` | `69.41` | `4423` | **`15 / 15`** |
| `Batch c=4` | `432.15` | `466.02` | `2.751` | `187.86` | `66.77` | `575` | `4 / 4` |
| `Batch c=8` | `818.79` | `922.49` | `2.330` | `232.45` | `66.77` | `1102` | `8 / 8` |
| `Batch c=32` | `1,502.82` | **`1,835.30`** | `2.324` | `684.27` | `66.77` | `4390` | `32 / 32` |

### 2.2 `hyper`（`--precision hyper` · 1-Pass + Dual-Span `D8` `tree8`）

| ワークロード | HTTP tok/s | CUDA tok/s | IDs / Round | TTFT (ms) | 常駐 GiB | 生成 ID 数 | 完走 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Copy/edit OFF · tree8`\* | **`773.90`** | **`912.25`** | `5.875` | `20.15` | `69.21` | `423` | `3 / 3` |
| `Copy/edit OFF · tree16`\* | `668.45` | `768.91` | `7.833` | `27.58` | `70.09` | `423` | `3 / 3` |
| `Code-edit · ON` | **`646.72`** | **`743.54`** | `4.390` | `69.70` | `69.21` | `979` | `3 / 3` |
| `Prose EN · ON` | **`469.64`** | **`489.77`** | `2.759` | **`24.34`** | `69.21` | `756` | `3 / 3` |
| `Prose JA · ON` | **`470.70`** | **`486.55`** | `2.660` | `27.70` | `69.21` | `1016` | `3 / 3` |
| `Tool call · ON` | **`393.25`** | **`653.45`** | `3.690` | `31.01` | `69.21` | `107` | `3 / 3` |
| `Math · ON` | `452.67` | `462.25` | `2.669` | `41.86` | `69.21` | `2330` | `2 / 3` |
| `All 15 · ON` *(統合)* | **`484.80`** | **`510.99`** | `2.913` | `32.83` | `69.21` | `5188` | `14 / 15` |
| `Batch c=4` | `514.81` | `552.14` | `2.867` | `170.44` | `66.55` | `711` | `4 / 4` |
| `Batch c=8` | `924.52` | `1,013.97` | `2.312` | `210.55` | `66.55` | `1468` | `8 / 8` |
| `Batch c=32` | **`1,733.60`** | **`2,014.09`** | `2.303` | `606.60` | `66.55` | `5884` | `32 / 32` |

### 2.3 `normal`（`--precision normal` · 厳密無損失ベースライン + 標準 `linear3` MTP）

| ワークロード | HTTP tok/s | CUDA tok/s | IDs / Round | TTFT (ms) | 常駐 GiB | 生成 ID 数 | 完走 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Copy/edit OFF · tree8`\* | `493.75` | `594.56` | `5.913` | `45.95` | `69.02` | `408` | `3 / 3` |
| `Copy/edit OFF · tree16`\* | `492.09` | `590.73` | `8.000` | `52.24` | `69.90` | `408` | `3 / 3` |
| `Code-edit · ON` | `334.38` | `363.90` | `3.049` | `86.71` | `68.14` | `997` | `3 / 3` |
| `Prose EN · ON` | `258.62` | `272.57` | `2.250` | `46.88` | `68.14` | `621` | `3 / 3` |
| `Prose JA · ON` | `224.88` | `233.31` | `1.880` | `48.37` | `68.14` | `812` | `3 / 3` |
| `Tool call · ON` | `222.81` | `400.29` | `3.321` | `51.98` | `68.14` | `93` | `3 / 3` |
| `Math · ON` | `294.61` | `301.19` | `2.526` | `66.71` | `68.14` | `2185` | `2 / 3` |
| `All 15 · ON` *(統合)* | `279.78` | `294.52` | `2.442` | `56.46` | `68.14` | `4708` | `14 / 15` |
| `Batch c=4` | `436.21` | `487.90` | `2.231` | `189.27` | `65.50` | `464` | `4 / 4` |
| `Batch c=8` | `717.33` | `817.51` | `2.231` | `246.73` | `65.50` | `928` | `8 / 8` |
| `Batch c=32` | `1,614.57` | `2,044.76` | `2.231` | `621.28` | `65.50` | `3712` | `32 / 32` |

<sub>\* `Copy/edit OFF` の正直な開示：`reasoning_effort="none"` 指定時、高速化 2 エディション（`hyper` / `hyperloop`）は全 12 応答で編集後コードを Markdown コードフェンス（```` ```python ````）付きで返したため、フェンス無しの生 Python 文字列として `ast.parse` する厳格チェッカでは `0/3`（`normal` は `3/3`）でした。速度表には全応答を含めています。また `c=32` 大規模バッチではアクティブ数 `> 4` で自動的に `linear3` 検証へ切り替わるため、`T=2` の 2 周目演算を持たない 1-pass の `normal`（`2,044.76` CUDA tok/s）および `hyper`（`2,014.09` CUDA tok/s）がピークバッチ速度で優位となります。</sub>

---

## 3. Held-Out 品質証明：`hyperloop` は無損失 `normal` ベースモデルを上回る

| 評価指標 | **`hyperloop`（`T=2` Tail-8 Looped）** | `hyper`（1-Pass 高速特化） | `normal`（厳密無損失ベース） | `hyperloop` 対 `normal` 差分 |
| --- | ---: | ---: | ---: | --- |
| **Held-out Gold NLL** *（90 継続系列・2,412 予測トークン、低いほど優秀）* | **`1.2642` (`1.264213`)** | `1.5523` (`1.552324`) | `1.3653` (`1.365282`) | **`-0.1011` 改善（無損失ベース超え）** |
| **Blind 10-Passage Prose Perplexity** *（257 予測トークン、低いほど優秀）* | **`20.2552` (`20.255233`)** | `28.7300` (`28.730044`) | `20.7436` (`20.743572`) | **`-0.4884` 改善（無損失ベース超え）** |
| **Blind 60 問思考評価** *（`Math 25 + MC 20 + Python 15`、greedy low effort）* | **`59 / 60` (`25 + 20 + 14`)** | `59 / 60` (`25 + 20 + 14`) | `59 / 60` (`25 + 20 + 14`) | 正答率同点 |
| **Blind 60 問 自然 EOS 完走率** | **`60 / 60` (`100.0%`)** | `59 / 60` (`98.3%`) | `60 / 60` (`100.0%`) | **100% 自然 EOS 完走** |
| **ライブ 15 リクエスト思考 ON サービング検証** *（`Edit 3 + Prose 6 + Math 3 + Tool 3`）* | **`15 / 15` (`Math 3/3`)** | `14 / 15` (`Math 2/3`) | `14 / 15` (`Math 2/3`) | **全件完走（ベース `+1`）** |

さらに `hyper`・`hyperloop` ともに `compute-sanitizer` memcheck で **エラー `0` 件**・自然 `[/THINK]` 閉鎖〜`EOS` までの完全一致リプレイを検証済みです。

---

## 4. 公開 5 大 Frontier ベンチマーク結果（`hyperloop`、全 `1,334 / 1,334` 試行完走・エラー `0`）

検証済みデータセットマニフェストを用い、推論・コーディング・厳格指示追従の公開 5 スイート全 **`1,334 / 1,334` 試行（ランタイム/プロトコルエラー `0` 件）** で **`hyperloop`**（`Mistral 5 Nano Preview`）を評価しました。本キャンペーンでは `hyper` および `normal` は意図的に未計測（`—`）としています。

| ベンチマークスイート | 試行数 | **`hyperloop`** (`--mode hyperloop`, `T=2`) | `hyper` (`--precision hyper`) | `normal` (`--precision normal`) | 長さ上限到達 (`hyperloop`) | 1 リクエスト実時間 tok/s 中央値 (`c=6`) |
| --- | ---: | ---: | :---: | :---: | ---: | ---: |
| **AIME 2025 I+II** *（標準最終 `\boxed{}` 整数採点）*¹ | `120` (`30×4`) | **`100.0%`（`120 / 120`: `pass@1 = avg@4 = maj@4 = 100.0%`）** | — | — | `0 / 120` | `82.71` |
| **Google IFEval** *（厳格プロンプト正答率）* | `541` | **`92.42%`（`500 / 541`）** | — | — | `1 / 541` | `95.83` |
| **GPQA-Diamond** *（単一最終 `\boxed{A..D}` 採点）*² | `198` | **`83.84%`（`166 / 198`；未切り詰め分 `91.71%` [`166 / 181`]）** | — | — | `17 / 198` | `80.24` |
| **LiveCodeBench v6** *(`test6_only`)* | `175` | **`78.29%`（`137 / 175`）** | — | — | `23 / 175` | `76.29` |
| **AllenAI IFBench** *（厳格プロンプト正答率）* | `300` | **`73.00%`（`219 / 300`）** | — | — | `7 / 300` | `96.18` |

### 採点パーサと計測設定の透明な開示

1. **¹ AIME 2025 旧生パーサ値とローカル再採点（標準最終 `\boxed{}` 抽出）**: いずれも保持された全 120 試行出力からの実数値です。旧来の生テキスト行厳格パーサでは `hyperloop` は **`99 / 120 (82.50%)`**（`Repeat 0: 25 / 30 = 83.33%`）であり、標準の最終 `\boxed{}` 整数抽出でローカル再採点すると **4 リピート全問全回正解の `120 / 120 = 100.0%`**（`pass@1 = 100.0%`, `avg@4 = 100.0%`, `maj@4 = 100.0%`、長さ上限切り詰め `0` 件）を達成しています。
2. **² GPQA-Diamond の LaTeX デリミタ診断とローカル再採点**: Mistral 5 Nano は最終選択肢を `\(\boxed{\mathrm{B}}\)` のようなインライン LaTeX 数式デリミタ付きで出力するため、`\( ... \)` / `\mathrm{...}` を剥がさない旧正規表現では **`195 / 198` 件が `abstain`（無回答扱い、生スコア `3 / 198 = 1.52%`）** となります。無回答判定分に対して対応するインライン/ディスプレイ数式デリミタ内の単一最終 `\boxed{A..D}`（`\mathrm` 許容、複数候補や上限切り詰めは除外）を抽出するローカル再採点では、未切り詰め `174` 件が正常評価され、全体 **`166 / 198 (83.84%)`**（未切り詰め `181` 問中 **`166 / 181 = 91.71%`**）となります。
3. **並列数・トークン上限・サンプリング条件**: 全 5 スイートともローカルの検証済みマニフェスト上で並列 **`c=6`**、`seed=42`、`temperature=1.0, top_p=1.0, min_p=0.005`、GPQA-Diamond / AIME 2025 / LiveCodeBench v6 `test6_only` は `reasoning_effort="max"`（最大生成 `65,536` トークン）、Google IFEval / AllenAI IFBench は `reasoning_effort="high"`（最大生成 `32,768` トークン）で計測しました。`c=6` 長文思考負荷下での 1 リクエストあたり実時間生成中央値は `76.29〜96.18 tok/s`（6 スロット合計換算 `~458〜577 tok/s`）です。

---

## 5. アーキテクチャ深掘り：`hyperburst`（`mistral5/`）を支える 3 つの技術ピラー

### ピラー 1：Rank-256 Residual-Gate `hyperloop`（`T=2` Tail-8 Looped Transformer）

Mistral 5 Nano Preview は 72 サブレイヤのハイブリッドデコーダ（32 `GDP` 3-Householder 線形 Attention `M` + 8 `DSA` 16:1 NoPE Sparse-MQA `*` + 28 `512`-expert Top-10 `MXFP4` Latent-MoE `E` + 4 Dense squared-ReLU FFN `-`）と **3-stream Wide Residual**（`3 × 3072 = 9216` チャネル）を持ちます。

`hyperloop`（`--mode hyperloop`）では先頭 `0..63` サブレイヤを 1 回通過した後、最終 8 サブレイヤ（`64..71`、`*EMEM-M-`：`DSA 64`、`MoE 65, 67`、`GDP 66, 68, 70`、`Dense 69, 71`）を 2 周推論（`T=2`）します：

1. **ストリーム別 RMS Residual-Gate ブリッジ（`hyperloop/loop_bridge.safetensors`）**: 1 周目のサブレイヤ `64` 入口で保存した 3 ストリーム BF16 状態 `entry` に対し、サブレイヤ `71` 出口 `end` をストリームごとに独立 RMS 正規化（`w_norm [3, 3072]`、`eps = 1e-5`）した上で Rank-256 低ランク射影 `A [9216, 256]`・`B [256, 9216]` とゲート `gate [3, 3072]` を掛け戻し、2 周目各サブレイヤの残差更新を `step_scale [8, 3]` で調整します（`0.50 KL + 0.50 Gold CE` で蒸留）。
2. **状態汚染ゼロ＆エキスパート経路再利用（1 ラウンド追加わずか `~0.86 ms`）**: 1 周目の `GDP` はコミット済み状態を読むだけで最終状態書き込みを抑止（木検証は 2 周目で上書きされる一時ブランチ領域を使用）し、`DSA` も同一未コミット KV 位置を使うため履歴が二重進行しません。さらに `--loop-reuse-experts auto`（既定）により 1 周目の Top-10 エキスパート ID を保持し、2 周目で L2 キャッシュ上の温かいエキスパートを再利用（最上位エキスパートが変化した行のみ自動再ルーティング）します。

### ピラー 2：オーバーヘッド `0.00 ms` の Dual-Span（`[THINK]` vs `Answer`）Target-Aligned `D8` Tree8 ドラフタ

1. **思考・回答別 8 ステップ低ランク蒸留アダプタ（`mtp_dual_d8/`）**: 事前学習時 `mtp.depth = 3` 制約による深さ `4..7` でのドリフトを解消するため、実ターゲット量子化分布から直接蒸留した 2 組の 8 ステップ Rank-256 LoRA + ルータバイアス（思考区間 `[THINK]` ID `34` 用の `m5_d8_think_step_adapters.safetensors` と回答区間 ID `35` 以降の `m5_d8_step_adapters.safetensors`）、改良非エキスパート MTP ベース重み（`m5_mtp_base_nonexpert_delta.safetensors`）、および `65,536` 語彙ショートリストを統合しました。
2. **単一 CUDA Graph 内デバイスポインタ自動切替＆`span_hybrid` Tree8**: 両アダプタバンク（合計 `72.3 MiB`）を GPU VRAM 上に配置して `64〜80 MiB` の CUDA L2 永続キャッシュヒント枠（`--hyper-l2-mib`、既定 `64`）を設定し、単一ストリーム（`c=1`）デコードでは CUDA Graph `WHILE` ループ内でデバイスポインタを切り替えることで **ホスト同期ゼロ・切替コスト `0.00 ms`** を実現し、コミット済み 3 トークン以上の接尾辞一致枝を `tree8` の空き葉へ自動接ぎ木します（`c=2..4` 共有木バッチでは回答側アダプタバンク上でリクエスト別の木トポロジを適用し、`c >= 5` は自動で `linear3` へフォールバック）。

### ピラー 3：フルカスタム `SM120a`（`Blackwell`）ゼロスピル C++/CUDA エンジン（`0` cuBLAS）

- **全 `608 / 608` `sm_120a` カーネル 0-Spill & 0 cuBLAS**: 12 本の `.cu` すべてを `arch=compute_120a,code=sm_120a`（`libhyperburst_mistral5_sm120.so`、`QMMA` / `HMMA` / `F2FP` / `ACQBULK` / `PREEXIT`）で直接コンパイルし、`tools/check_sass.py` で **`STACK = 0`, `LOCAL = 0`, `LDL = 0`, `STL = 0`** および `libcublas` 非依存を厳格検証。
- **`160-CTA` Tensor-Core `pole_tensor` Latent-MoE ＆ エディション別ターゲット分布**: `160 × 256` Tensor-Core `pole_tensor` ルータ・潜在射影＋`56 × 32` マージ構成を実装。サンプリングと木検証は各エディションが算出したターゲットロジットから厳密に抽選します（`normal` は厳密無損失の Prefix ターゲットロジット、`hyper` / `hyperloop` はアンカー行 Top-10 保護付き SubMoE 投機エキスパート予算［序盤 4 層 `10/8`、以降 `6/5`、`mass=0.90`、`beta=0.5`、投機行間の共有エキスパートマスク］および MXFP8/FP4 直接射影を使用）。
- **2 タイル 96-CTA 統合 `GDP` WY-Householder + PDL ＆ 短プロンプト Compact Prefill**: 3-Householder `DeltaProduct` 更新を 2 タイル 96-CTA 射影＋Programmatic Dependent Launch（PDL）で融合し、さらに 64 トークン以下の短プロンプト Compact Prefill をホスト待機なしで初回デコードへ直結することで、`prose-en` の TTFT を `46.88 ms`（`normal`）から **`24.34 ms`（`hyper`）** / **`27.27 ms`（`hyperloop`）** へ約半減させています。

---

## 6. クイックスタート

```bash
git clone https://github.com/aiueo52/hyperburst-rtxpro6000.git
cd hyperburst-rtxpro6000/mistral5

# Python CLI ＆ ランタイム依存パッケージ導入（CUDA 13.0+ / Python 3.11+）
python3 -m pip install -U "huggingface_hub[cli]" "mistral-common>=1.13.1" pillow pybind11 safetensors numpy
python3 -m pip install -U "torch>=2.4" --index-url https://download.pytorch.org/whl/cpu

# ベースモデルのダウンロード（約 63.3 GB）
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir /path/to/NemoChonk-Nano-95B-A7B-Preview

# 公開オーバーレイ（約 245 MB / 234 MiB）を ./overlays/{mtp_dual_d8,hyperloop} へ取得
hf download aiueo52/Mistral-5-Nano-hyperburst --local-dir ./overlays

# SM120a ネイティブエンジンの CPU ビルド＆608 関数ゼロスピル SASS 監査
python3 build_sm120.py --jobs 4 --verify-sass

# OpenAI 互換サーバー起動（http://127.0.0.1:8000/v1）
export HBM5_MODEL_PATH=/path/to/NemoChonk-Nano-95B-A7B-Preview
export PYTHONPATH="$PWD/python"
python3 -m hyperburst_mistral5.server --mode hyperloop      # または --precision hyper / --precision normal
```
