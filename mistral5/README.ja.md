# hyperburst & hyperloop: Mistral 5 Nano Preview 向けネイティブ `SM120a` C++/CUDA 推論エンジン

[English README (`README.md`)](README.md) ·
[トップ README (`../README.ja.md`)](../README.ja.md) ·
[技術リリースノート (`../docs/ja/updates/2026-12-21-mistral5-hyperloop.md`)](../docs/ja/updates/2026-12-21-mistral5-hyperloop.md) ·
[Hugging Face オーバーレイ重み (`aiueo52/Mistral-5-Nano-hyperburst`)](https://huggingface.co/aiueo52/Mistral-5-Nano-hyperburst)

**`hyperburst`**（`mistral5/`）は、**Mistral 5 Nano Preview（`mistralai/NemoChonk-Nano-95B-A7B-Preview`、総パラメータ 95.2B / 活性 6.7B、最大 1M コンテキスト）** を **NVIDIA RTX PRO 6000 Blackwell（96 GB GDDR7、`SM120a`）1 枚**で高速実行するためにフルスクラッチ設計されたスタンドアロン **C++20 / CUDA 13** 連続バッチ推論エンジン＆OpenAI 互換ローカルサーバーです。

主役モードである **`hyperloop`（`--mode hyperloop`）** は、最終 8 サブレイヤ（`64..71`）を反復する蒸留済み **Rank-256 Residual-Gate `T=2` Tail-8 Looped Transformer ブリッジ**（`hyperloop/`）と、思考区間・回答区間を単一 CUDA Graph 内でオーバーヘッド `0.00 ms` 自動切替する **Dual-Span（`[THINK]` vs `Answer`）Target-Aligned `D8` Tree8 MTP ドラフタ**（`mtp_dual_d8/`）を組み合わせることで、**厳密無損失のベースモデル（`normal`）より低い Held-out NLL（`1.3653 → 1.2642`）および低い Prose Perplexity（`20.7436 → 20.2552`）を達成**しながら、`prose-en`（思考 ON、`c=1`）で **`423.34` CUDA decode / `405.51` HTTP tok/s（TTFT `27.27 ms`）**、**AIME 2025 `100.0%`（`120/120` 全問全回満点）**、**Google IFEval `92.42%`**、**GPQA-Diamond `83.84%`**（未切り詰め分 `91.71%`）、**LiveCodeBench v6 `78.29%`**、**AllenAI IFBench `73.00%`** を記録します。

---

## 動作要件

- **GPU**: NVIDIA RTX PRO 6000 Blackwell × 1 枚（96 GB GDDR7、`SM120a` / Compute Capability `12.0`；マルチ GPU 分散や CPU オフロード無しの単一 GPU 常駐で VRAM 約 `65.5〜70.3 GiB` が必要、最小 VRAM チェック既定 `80 GiB`、`HBM5_MIN_VRAM_GB` は十分な空き VRAM がある単一 GPU 向けにのみ変更可）。
- **CUDA Toolkit**: `nvcc` / `cuobjdump` が `sm_120a` に対応した **CUDA 13.0 以上**（CUDA 13.0.88 で検証済）。
- **C++ コンパイラ＆ヘッダ**: C++20 対応 `g++`、OpenSSL 3（`libcrypto.so.3` / `libssl-dev`、オーバーレイ SHA-256 検証用）、`pybind11`、`nlohmann/json.hpp`：
  ```bash
  # Debian / Ubuntu パッケージ（pybind11 は `pip install pybind11` でも可）
  sudo apt install nlohmann-json3-dev pybind11-dev libssl-dev
  ```
  任意のヘッダ場所は `HBM5_PYBIND11_INCLUDE` / `HBM5_JSON_INCLUDE` でも指定可能です。
- **Python**: Python 3.11–3.13（Python 3.12 + `mistral-common 2.0.0rc1` で検証済）、`huggingface_hub[cli]`、`mistral-common>=1.13.1`、`pillow`、`safetensors`、`numpy`、`torch>=2.4`、`pytest`（CPU 版 PyTorch は任意の Pixtral 画像エンコーダおよびオフライン Vision テスト時のみ利用）。

---

## クイックスタート

### 1. クローン・依存導入・重み取得・ビルド

```bash
git clone https://github.com/aiueo52/hyperburst-rtxpro6000.git
cd hyperburst-rtxpro6000/mistral5

# Python CLI ＆ ランタイム依存パッケージの導入（CPU 版 torch で余計な CUDA wheel を回避）
python3 -m pip install -U "huggingface_hub[cli]" "mistral-common>=1.13.1" pillow pybind11 safetensors numpy pytest
python3 -m pip install -U "torch>=2.4" --index-url https://download.pytorch.org/whl/cpu
python3 -m pip install -e . --no-build-isolation --no-deps  # 任意の editable インストール

# ベースモデルのダウンロード（約 63.3 GB）
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir /path/to/NemoChonk-Nano-95B-A7B-Preview

# 公開オーバーレイ（mtp_dual_d8 + hyperloop、計約 245 MB / 234 MiB）を ./overlays/ へ配置
hf download aiueo52/Mistral-5-Nano-hyperburst --local-dir ./overlays

# 全 12 CUDA (.cu) + 13 C++ (.cpp) ユニットをビルドし、全 608 個の sm_120a SASS 関数で 0-spill / 0-cuBLAS を検証
python3 build_sm120.py --jobs 4 --verify-sass
```

### 2. ローカル OpenAI 互換サーバーの起動（`http://127.0.0.1:8000/v1`）

```bash
export HBM5_MODEL_PATH=/path/to/NemoChonk-Nano-95B-A7B-Preview
export PYTHONPATH="$PWD/python"

# 1) 推奨・主役モード: hyperloop（T=2 Tail-8 Looped + Dual-Span D8 Tree8；無損失ベース超え NLL/PPL ＆ 423 decode / 406 HTTP tok/s）
python3 -m hyperburst_mistral5.server --mode hyperloop

# 2) 1-pass 最速モード: hyper（無改変ベース重み上の Dual-Span D8 Tree8；490 decode / 470 HTTP tok/s、c=32 2,014 tok/s）
python3 -m hyperburst_mistral5.server --precision hyper

# 3) 厳密無損失リファレンス: normal（標準 linear3 MTP；273 decode / 259 HTTP tok/s）
python3 -m hyperburst_mistral5.server --precision normal
```

### 3. OpenAI チャット / テキスト補完リクエスト送信例

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
    "reasoning_effort": "high",
    "temperature": 0.0,
    "messages": [{"role": "user", "content": "Prove that there are infinitely many primes."}]
  }' | python3 -m json.tool
```

- **OpenAI / vLLM / ベンチマークハーネス互換仕様**:
  - `POST /v1/chat/completions` は `reasoning_content` と `reasoning` を両方出力（JSON / SSE 共通）し、`extra_body` / `chat_template_kwargs`（`enable_thinking: false` → `reasoning_effort="none"` 等）の展開、任意の `model` 名・ローカルパス指定、および `[/THINK]` 終了後の可視 `content` 区間に対する `stop` シーケンス切断（SSE 部分一致ホールドバック付き）に対応しています。
  - `POST /v1/completions` はチャットテンプレート無しの生テキスト補完（`bos=True`、`str` / `list[int]` / 単一要素配列、`stop` ホールドバック＆SSE 対応）を提供し、`lm-eval`（`local-completions`）や `evalplus`、MBPP / HumanEval ハーネスをそのまま実行できます。
  - `max_tokens` / `max_completion_tokens` 未指定時（または `-1` 等の `<= 0` 指定時）は、コンテキスト残量上限 `min(1,048,576, page_count * 64) - prompt_tokens` が自動設定されます（物理 KV ページは生成に応じたオンデマンド確保）。
  - 自動回答枠確保＆思考ループ保護（`--answer-room auto`、およびリクエスト単位の `answer_room` / `thinking_token_budget` / `reasoning_budget_tokens`）：明示的な `max_tokens` / `max_completion_tokens` 指定時に `[/THINK]` 後の回答用トークン枠を自動確保するとともに、`[THINK]` 内の反復・堂々巡りループを検知して基数キャッシュ経由の `[/THINK]` 継続で回答へ遷移します（`--answer-room 0` で自動枠確保を無効化）。

> **セキュリティ注意:** `hyperburst_mistral5.server` は `--host` を `127.0.0.1` / `localhost` に制限しており、推論エンドポイント（`POST /v1/chat/completions`, `POST /v1/completions`, `GET /v1/models`, `GET /health`, `GET /stats`）に認証はありません。信頼できないネットワークへ公開する場合は必ず認証プロキシを前段に置いてください。

---

## 実測速度・品質＆公開ベンチマーク一覧（`1× RTX PRO 6000 Blackwell Max-Q`, 300 W）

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

<sub>\* `copy/edit`（`reasoning_effort="none"`）では `hyperloop`・`hyper` が Markdown コードフェンスを付与したため、フェンス無し生 Python 構文木一致チェックでは `0/3`（`normal` は `3/3`）。思考 ON の `All-15` では `hyperloop` が **`15/15` 全件完走（`Math 3/3`）**（`normal` / `hyper` は `14/15`）。<br>
公開 5 スイート Frontier ベンチマーク（全 `1,334/1,334` 試行完走・エラー `0`）は `hyperloop` を `c=6, seed=42, T=1.0, top_p=1.0, min_p=0.005`、GPQA / AIME / LCB v6 は上限 `65,536`（`reasoning_effort="max"`）、IFEval / IFBench は上限 `32,768`（`reasoning_effort="high"`）で計測（`hyper`・`normal` は未実施 `—`）。AIME 2025 は標準最終 `\boxed{}` 整数採点（`120/120 = 100.0%`: `pass@1 = avg@4 = maj@4 = 100.0%`、切詰 `0`；旧生パーサ `99/120 = 82.50%`）、GPQA-Diamond は単一最終 `\boxed{A..D}` 採点（`166/198 = 83.84%`、未切り詰め分 `166/181 = 91.71%`；インライン LaTeX `\(\boxed{\mathrm{B}}\)` 表記によりデリミタ非対応の旧正規表現では `195/198` 件が無回答扱い）。ワークロード別全表とパーサ診断は [`../docs/ja/updates/2026-12-21-mistral5-hyperloop.md`](../docs/ja/updates/2026-12-21-mistral5-hyperloop.md) を参照してください。</sub>

---

## 主な CLI オプション（`python3 -m hyperburst_mistral5.server`）

| フラグ | 既定値 | 説明 |
| --- | --- | --- |
| `--mode hyperloop` | *(未指定)* | **`hyperloop`** を有効化（`--precision hyper --loop-steps 2 --loop-tail 8 --loop-overlay default` と等価；`<overlay-dir>/hyperloop/manifest.json` が無い場合は `--loop-overlay none` 明示時を除き即座にエラー終了）。 |
| `--precision {normal,turbo,hyper}` | `normal`（`--mode hyperloop` 時は `hyper`） | 厳密無損失 `normal`、無損失ルーティング `turbo`、またはフル 1-pass 高速化 `hyper` を選択。 |
| `--model-path DIR` | `$HBM5_MODEL_PATH` / `$TARGET_MODEL` | `NemoChonk-Nano-95B-A7B-Preview` チェックポイントディレクトリ。 |
| `--overlay-dir DIR` | `$HBM5_OVERLAY_DIR` / `./overlays` | `mtp_dual_d8/` および `hyperloop/` を格納するディレクトリ。 |
| `--host {127.0.0.1,localhost}` | `127.0.0.1` | ループバック待受アドレス。 |
| `--port PORT` | `8000` | 待受 TCP ポート。 |
| `--capacity N` | `8` | 同時アクティブ上限（`1..64`、`c=32` バッチ時は `32`）。 |
| `--page-count N` | `16384` | 物理 KV/状態ページ数（`64` tok/page、`16384` ページ = `1,048,576` トークン）。 |
| `--prefix-snapshots N` | `64` | フル FP32 GDP + DSA 基数キャッシュチェックポイント数（`0..8192`）。 |
| `--hyper-l2-mib N` | `64` (`hyper` / `hyperloop`) | `--precision hyper` / `--mode hyperloop` 時の CUDA L2 永続キャッシュヒント枠（`1..80` MiB）。 |
| `--verifier {linear3,linear6,linear8,tree8,tree16}` | `tree8` (`D8`) / `linear3` (標準) | 投機検証スケジュール（4 並列以下で共有木 `tree8`/`tree16`、それ以上は自動で `linear3`）。 |
| `--drafter-overlay DIR` | 自動 `mtp_dual_d8` (`hyper`) / `stock` (`normal`) | 明示的なドラフタディレクトリ（例: `./overlays/mtp_dual_d8`）、またはモード名（`stock` / `d6` / `litetree` / `d8` / `litetree_v2`、併用時は `--drafter-path ./overlays/mtp_dual_d8`）。 |
| `--loop-overlay DIR` | 自動 `hyperloop` (`--mode hyperloop`) | 明示的なループブリッジディレクトリ、`default`/`hyperloop`、または `none`（ゼロゲート 2 周）。 |
| `--vision {cpu,cuda,off}` | `cpu` | 任意の 30 層 Pixtral 画像エンコーダの実行デバイス。 |
| `--answer-room {auto,N}` | `auto` | 明示的 `max_tokens` 指定時の `[/THINK]` 後回答トークン枠確保および長大 `[THINK]` 上限保護（`0` で自動枠確保を無効化）。 |

### 各ベンチマーク設定の再現フラグ

- **単一クライアント既定（`hyperloop` / `hyper` は `tree8`、`normal` は標準 `linear3`）**: `--mode hyperloop`、`--precision hyper`、`--precision normal` でそのまま起動します（Dual-Span `[THINK]`/`Answer` アダプタバンクの `0.00 ms` 切替は `c=1` 単一ストリーム時に有効；`c=2..4` 共有木バッチは回答側アダプタバンク上でリクエスト別の木トポロジを適用）。
- **`Copy/edit OFF · tree16` および `normal` の木検証行**: `--verifier tree16 --draft-min-gap 0 --capacity 4`（`normal` 木検証は `--precision normal --drafter-overlay ./overlays/mtp_dual_d8 --drafter-topology dp --verifier tree8 --capacity 4`）。
- **並列 `Batch c=4 / c=8 / c=32`**: `--capacity 32 --prefix-snapshots 0 --page-count 4096 --prefill-chunk 1024` を付与。
- **ターゲット分布と高速化近似について**: カテゴリカルサンプリング・木検証は各エディションが算出したターゲットロジット分布から厳密に抽選します（`normal` は厳密無損失の Prefix ターゲットロジット、`hyper` / `hyperloop` はアンカー保護付き SubMoE 投機エキスパート予算および MXFP8/FP4 直接射影による高速化ターゲットロジットを使用）。

---

## オフライン CPU ユニットテスト

63 GB のモデルシャードがディスク上に無くても、CPU のみ（`CUDA_VISIBLE_DEVICES=""`）で Python チャット/パーサ/CLI/Vision テストおよび C++20 スケジューラテストを実行できます：

```bash
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 pytest -p no:cacheprovider -q tests/
```

---

## ライセンス

`mistral5/` 内のエンジンソースコードはすべて **Apache License 2.0**（[`../LICENSE`](../LICENSE)）です。ベースモデル（`mistralai/NemoChonk-Nano-95B-A7B-Preview`）および公開オーバーレイ重み（`aiueo52/Mistral-5-Nano-hyperburst`）は本リポジトリには含まれず、**Mistral 5 Ecosystem Open-Weight License**（[`../NOTICE`](../NOTICE) 参照）が適用されます。
