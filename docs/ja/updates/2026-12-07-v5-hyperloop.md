# 2026-12-07 — Hyperburst v5 & `hyperloop` v5 公開（v4 7 トラック + v5 3 トラック：コピー/編集 2,315 tok/s・8 並列 1,426 tok/s・14.5 秒ウォーム起動・ThinkGuard & 4-bit PLE）

フォークコミット [`29c4bb9f9`](https://github.com/aiueo52/sglang-rtxpro6000/commit/29c4bb9f90dfea5f98ee48cbf939dfe6e8edfa1e)（`flash-next-fast`）では、v4 の全 7 トラック・v5 採用 3 トラック・および `hyperloop` v5 再帰深度ランタイムをすべて統合し、`normal`・`super`・`hyper`・`hyperpro`・`hyperloop`・`minigun32` へ反映しました。すべての SM120 CUDA / C++ 拡張は初回起動時に `$SGLANG_JIT_CACHE_DIR` へ自動 JIT ビルドされます（検証済み 595 CUDA カーネルすべて **0 spill**、`.so` バイナリは非同梱）。

## `29c4bb9f9` の主な新機能

### 既定 ON のエンジン強化（v4 7 トラック + v5 SM120 デコード）

1. **高速起動（ウォーム page-cache `14.5–15.9 秒` / コールド純 `O_DIRECT` `18.8 秒`）**: 事前フォーク単スレッド Scheduler（`_prefork_scheduler.py`）、GIL フリー MoE バルクポンプ（OS ページキャッシュから PCIe Gen5×16 **`22.4 GiB/s`**、ただし `MemTotal >= 180 GiB`・`MemAvailable >= 120 GiB`・cgroup `memory.max >= 180 GiB` ガード成立時のみ有効で、未達時は安全に純 `O_DIRECT` へ自動フォールバック）、ターゲット読込後 PLE ピン留めゲート、非同期遅延 Tokenizer/XGrammar、`MAP_PRIVATE` HiCache ピン留め、および原子的 `MTP_EXPERT_CACHE` + `MTP_EMBED_TABLE_CACHE`（全テンソル 100% ビット一致・初回応答への遅延転嫁ゼロ）。
2. **SM120 低 M MoE v2.6 決定論カーネル（`M<=128, E<=512`）**: 0-atomic FP32 最終和（`SGLANG_SM120_LOWM_MOE_DET=1`）＋ SMEM コアレス線形 GDDR7 ストリーミング TC。厳格 `normal` と `minigun32` を含む全エディションで既定 ON。
3. **SM120 ネイティブデコード＆ドラフト CUDA カーネル群**:
   - **v4 非 MoE デコード（`sm120_decode_kernels.cu`、`hyper`/`hyperpro` 専用・`normal`/`super`/`minigun32` は厳格隔離 OFF）**: Shared Expert、並列 Router Softmax + VT MaskTail、HC Mix2 `K0/K1/K2`、BF16 `in_proj_ba`、0-atomic NVFP4 `out_proj v3`。
   - **v4 ドラフト高速化＆CUDA 13 `WHILE`（`sm120_draft_fast.cu`、無劣化・全エディション ON）**: 1 層 MTP ドラフト専用 SM120 CUDA カーネル（`L2::evict_first`/`evict_last`）、コンパクト draft extend、単一スパースインデックス再利用、および CUDA 13 ネイティブ `WHILE` 条件グラフ。
   - **v5 SM120 デコードカーネル群（`hyper`/`hyperpro` 専用・`normal`/`super`/`minigun32` 厳格隔離 OFF）**: ネイティブ FP4×FP4 `OMMA.SF.16864` MoE v3（`M>=16`、動的トークン毎スケール・決定論 FP32 最終和）、1-launch NVFP4 Shared Expert（`-48` launches/step）、1-launch GDN `qkvz+ba`（`M<=8`、`-36` launches・`-72` ストリーム同期/step）、0-atomic 320-CTA `out_proj v4`（`M<=4`）、および Blackwell `PREEXIT` ワープ間 PDL レース恒久修正（`pdl_finish_cta`）。
4. **数学的無劣化 Hybrid PLD ＋動的 `W=32` バースト（`hybrid_pld.py`, `gdn_wy_t32.py`）**: 編集追従カーソル＋接尾辞 Prompt Lookup Decoding を CUDA 13 `WHILE` と直結し、並列 Schur 補元ダブリングによる `T=32` WY GDN 検証・復元カーネルで支える。非コピー散文ではオーバーヘッド実質ゼロ。
5. **高並列スケーリング（`CONC=8` / `minigun32`）**: HC Mix2 の `M<=64/128`＋K1 融合ゲート拡張、`GDN_BOUNDARY_COND`、Poisson スケール `M` バケット別バッチ Q14 L-OEA（`bs>=3`、長文精度のため `bs=1..2` は保守プリセット維持）、および `minigun32` 向け route-only Q14 L-OEA ＋低 M MoE（`M<=64`）。
6. **高速 SM120 Prefill**: RHT-256 `z_scale` 遅延、QSA `DENSE_CAUSAL` バイパス＋厳密無劣化コアレス `splitD_bf16`（`cos=1.000000`）＋マルチバッチ短文 Prefill SMEM 修正 `(64, 4, 2)`（`~74 KB <= 101 KB`）、GDN ゼロコピー＆小 `M` 再帰 Triton Prefill、HC 5-レジスタ Prefill 融合、動的 `context_vocab`。
7. **`hyperloop` v5（`qwen4_exp_looped_kernels.py`）**: Triton 融合 `WorkspaceEntry + CrossPassMixer`＋`_PendingHCCombine` 遅延、`o_proj`/`out_proj` 向け非回転 `SlicedLoRALinear`＋RHT-256 `normed_ptr` 融合、および 64L/80L 精度ガード（`PRUNE_TAU=0`, `L1_guard_p2_k4`, 厳密 W4A16 MoE v2.6 det 維持, SE CUDA 遮断。`CONC<=4, T=2` は FP8 KV 既定、`CONC>=8` または `T>=3` は実パック RHT-256 MXFP4 KV 既定）。
8. **EAGLE/MTP `custom_logit_processor` バグ修正（常時 ON）**: 投機検証（`eagle_sample()`）への `custom_logit_processor` 接続とマルチトークン展開修正、および動的 `<think>` ID 解決（Qwen3.8/4 は `248068/248069`、旧 Qwen3 は `151667/151668`）。

### Opt-in の v5 新機能（既定 OFF — 明示指定しない限り `normal` は 100% ビット同一）

- **`ThinkGuard-CUSUM` + `DRY-Spec`（`SGLANG_THINK_GUARD=1`）＆ `ASC-Think`（`SGLANG_ASC_THINK_VEC=<path>`）**: 2 相 CUSUM エントロピー変化点検出、信頼度ゲート付き NoWait 反省抑制、および DRY-Spec 接尾辞ループ遮断（`<think>` 内監視 `19.9 µs/step`、非思考 fast-skip `0.27 µs/step`）。既定は `dry_scope=think_only`（非思考 0% 減速）で、長文散文向けに `SGLANG_THINK_GUARD_DRY_SCOPE=all` またはリクエスト単位 `custom_params={"think_guard": {"dry_scope": "all", "dry_allowed_length": 8}}` も選択可能。
- **CPU 4-bit N-gram PLE PTQ（`SGLANG_PLE_Q4=1`）**: `51.20 GB` の FP8 PLE テーブルを `26.24 GB`（`82 B/行`、16 レベル対称ガウス Lloyd-Max＋FP16 行スケール、PLE ホスト RAM **`-48.75%`**、VRAM 増分 **`0`**）へ圧縮。OpenMP C++17 パッカーとゼロコピー GPU Triton ギャザーを同梱。
- **SM120 ハイブリッド 3-bit `E2M1-ODD` MoE（`SGLANG_SM120_SUB4BIT_MOE=1`、実験的 `minigun32` デコード特化 opt-in）**: `112` ホット＋Top-16 Super-Experts を無改変 NVFP4 で保護しつつ残り `400` エキスパートをオンラインで Blackwell ネイティブ 3-bit `E2M1-ODD`（`2× lop3.b32` → `cvt.rn.bf16x2.e2m1x2`、MoE VRAM **`-15.11 GiB`**）へ量子化し、`minigun32` 全 `512/512` 常駐（PCIe ミス 0）を実現。

---

## 検証済みベンチマーク（`2026-12-07`・RTX PRO 6000 Blackwell Max-Q・画面 OFF）

RTX PRO 6000 Blackwell Max-Q 1 枚（96 GB, 300–325 W）にて `wa` 適応先読み・作者の手元 MTP ヘッド＆対応表で実測（エンジン側コードはすべて公開フォーク `29c4bb9f9` に収録）。全単体テスト（GPU 12/12 + CPU）PASS・`PolicyError=0`。

### 1. 思考 OFF コピー/編集（`Hybrid PLD W=32`）vs 思考 ON `fnbench`（`CONC=4`・greedy）

思考 OFF のコピー/編集スループット（`Hybrid PLD W=32`）と、思考 ON の通常 `fnbench` スループットは必ず区別して記載しています：

| エディション | コピー/編集 **思考 OFF**（`verbatim` / `ce04_nothink`） | `fnbench` **思考 ON**: `code-edit` | `agent-loop` | `prose-en` | `prose-ja` |
|---|---:|---:|---:|---:|---:|
| `normal` *(厳格)* | **1,547** / **1,475** tok/s | **787** tok/s | **480** tok/s | **310** tok/s | **325** tok/s |
| `hyperpro` | **2,315** / **2,177** tok/s | **1,161** tok/s *(v4: 1,189 / `ce04_think`: 1,171)* | **689** tok/s | **427** tok/s | **584** tok/s |
| `hyperloop` *(非 pro, `T=2`, `DRY OFF`)* | **1,705** tok/s *(acc 31.27)* | **991** tok/s *(`ce04_think`: 927)* | **513** tok/s | **443** tok/s | **669*** tok/s |
| `hyperloop` *(`T=2` + opt-in `ThinkGuard think_only`)* | **1,690** tok/s *(非思考減速 0%)* | **1,291** tok/s *(acc 21.76 / `ce04_think`: 1,035)* | **561** tok/s | **472** tok/s | **681*** tok/s |

<sub>※ `hyperloop` の `prose-ja` tok/s は 6K greedy 反復ループ時の見かけ受理長膨張を含むため健全な散文生成速度としては引用不可。詳細は下記の正直な 6K `prose-ja` 監査を参照してください。</sub>

### 2. 起動時間（ウォーム page-cache vs コールド純 `O_DIRECT`）・並列・Prefill・品質

| 指標 | `hyperpro`（`CONC=4` / `CONC=8`） | `normal` *(厳格, `CONC=4`)* | `minigun32` *(`K=368`, 1.70M KV)* |
|---|---:|---:|---:|
| **ウォーム page-cache 起動** *（RAM ページキャッシュ → PCIe Gen5×16 `22.4 GiB/s`・`>=180 GiB` ガード時）* | **14.57 秒** / **14.95 秒** *(ABBA 14.67 秒・初回応答 `0.077–0.132 s`)* | **14.51–15.86 秒** *(v4: 14.78 秒 / v5 cgroup: 15.86 秒)* | **24.30 秒** |
| **コールド / 純 `O_DIRECT` 起動** *（`SGLANG_*_PAGE_CACHE=0` または cgroup `<180 GiB` 時）* | **18.83 秒** *(初回応答 `0.123 s`)* | **約 18.8 秒** | — |
| BetterBench `c=1` / `c=4` / `c=8` | `525.7` / `1,038–1,115` / **`1,425.6 tok/s`** *(`CONC=8`, 48/48 OK)* | `396.8–440.3` / `707.9–724.4` / `715.3 tok/s` | `code c=32`: **`1,933.3 tok/s`** *(`K=416` prose: `1,989.2`)* |
| `step_probe` ピーク（`bs=8` / `bs=32`） | **`1,711.3 tok/s`** *(`CONC=8`, `bs=8`)* | — | **`1,861.3 tok/s`** *(`K=368`, `bs=32`)* |
| TTFT p50（`c=1`） | **66–68 ms** *(v3 `93 ms` 比 −27%)* | **63–64 ms** *(v3 `90.5 ms` 比 −30%)* | — |
| 32K / 64K Prefill 速度 | **17,564 / 17,128 tok/s** *(`/generate` 240K: `17,052`)* | **15,637 / 15,337 tok/s** *(`/generate` 240K: `15,225`)* | — |
| **GSM8K-200**（strict / lenient） | **194 / 195** (`err=0`) | **197 / 200 (98.5%)** *(v4: 198/200)* | **195 / 200** (`c=32`, `err=0`) |
| **2×48K ニードル VT** | **1.000** (`CONC=4`, 26/26) / **0.900*** (`CONC=8`) | **1.000** (26/26) | — |
| **1×250K ニードル VT** | — | **1.000**（厳格無劣化） | — |
| 厳格隔離（`sub5ms` / `MoE v3` / `PolicyError`） | 有効 / 有効 / **0** | **0 / 0 / 0** | **0 / 0 / 0** (`hit 99.34%, ovf=0`) |

<sub>※ `hyperpro CONC=8`（`c=2`）の 2×48K は `mk/mv/nt=1.000`, `vt=0.900`（`s12=1.0, s11=0.8`：`M>=16` W4A4 `MoE v3` による 1 語早期 EOS 揺らぎ。`CONC=4` は `26/26 = 1.000`、厳格 `normal` は厳密 W4A16 `MoE v2.6 det` 維持で `2×48K`・`1×250K` とも `VT=1.000`）。</sub>

### 3. Opt-in v5 機能の実測結果（`ThinkGuard`・`SGLANG_PLE_Q4`・`SGLANG_SM120_SUB4BIT_MOE`）

| Opt-in 機能 | 評価条件 | 検証済み実測結果 | トレードオフ / 限界 |
|---|---|---|---|
| **`SGLANG_THINK_GUARD=1`**（`ThinkGuard-CUSUM` + `DRY-Spec`、既定 `dry_scope=think_only`） | `coding_think` 60 問（`c=4`, `max_tokens=2048`） | `normal`: **49/60 → 56/60 (+11.7 pp)**, `truncs 9→0`, 実時間 **1.22×**（`+ASC-Think`: **1.34×**, `<think> −33.3%`, `55/60`）；`hyperpro`: **49/60 → 59/60 (98.3%)**, `truncs 15→0`, 実時間 **1.22×**（`normal` ベース比 **1.74×**）；`hyperloop T=2`: **57/60**, `truncs 3→0` | 既定 OFF。`<think>` 外は `0.27 µs/step` で fast-skip、`GSM8K-200` への介入 0 回。 |
| **`SGLANG_PLE_Q4=1`**（CPU 4-bit N-gram PLE PTQ） | `hyperpro` / `super` / `minigun32` | PLE RAM **`51.20 → 26.24 GB (−48.75%)`**, VRAM 増分 **`0`**；`hyperpro` HostRSS **`84.12 → 60.89 GiB (−23.23 GiB)`**；`super` **GSM8K 196/200**, **2×48K VT 1.000**；GPU ゼロコピーギャザー `M=32` で最大 **−44%** 高速化 | 既定 OFF。FP8 早期 PLE 読込は無効化され起動時に 48T パック（約 7〜9 秒）を実行。 |
| **`SGLANG_SM120_SUB4BIT_MOE=1`**（3-bit `E2M1-ODD` + NVFP4 Super-Experts） | `minigun32 K=512`（112 Hot NVFP4 + 400 Cold 3-bit, `1.69M` KV） | **`512/512` 全常駐（PCIe ミス 0）**, MoE VRAM **`−15.11 GiB`**, HostRSS **`−63.55 GiB`**（`PLE_Q4` 併用時 **`−86.81 GiB`**）, 定常 `c=32` ピーク **`1,751 → 2,128 tok/s (+21.5%)`**, **2×48K VT 1.000** | **デコード特化の実験的 opt-in**：オンライン NVFP4→3-bit 二重量子化により `GSM8K 194/200`（`code_4k NLL +0.031`）、かつ `M>64` チャンク Prefill は約 `3.6K tok/s`。 |

### 4. `hyperloop` v5 6K `prose-ja` / `prose-en` 反復監査の正直な結果

6,144 トークン日本語文学散文（`prose-ja:1–8`）および英語散文（`prose-en:1–4`）について、無改変 **`T=1` ベース対照** と `hyperloop` v5（`T=2`, `synth` プリセット）の `DRY-Spec` ON/OFF を同一条件で監査しました：

| 条件（`max_tokens=6144`） | `prose-ja` 512-tok 窓反復崩壊（`tok16_t512 >= 0.15`） | `prose-ja` 厳格 `HEALTHY`（`zlib_tail >= 0.25`） | `prose-ja` 自然終了（`finish=stop`） | `prose-en` 厳格 `HEALTHY` |
|---|---:|---:|---:|---:|
| **無改変 `T=1` ベース対照** *(greedy)* | **7/8 崩壊** *（読点暴走最大 `Q4=100%`, `、、`×1,095 回）* | 1/8 | — | — |
| `hyperloop` v5 `T=2` `DRY OFF` *(greedy)* | **8/8 崩壊** (`0.590–0.990`, 周期 10–622) | 0/8 | 0/8 | 1/4 |
| `hyperloop` v5 `T=2` + `DRY-Spec`（`dry_scope=all, allow=8, min_occ=2`, greedy） | **0/8 崩壊（`0.014–0.083`、完全根絶！）** | 0/8 | **6/8** | **3/4** |
| `hyperloop` v5 `T=2` + `DRY-Spec` + サンプリング（`T=0.8, p=0.95, min_p=0.05`） | **0/8 崩壊（`0.000–0.070`, `6/8 c64_tail=0.000`）** | **2/8** *(DRY 無し 0/8 対比・他 2 問 `0.235–0.236` 境界)* | **6/8** | **3/4** |

- **要点と残課題**:
  1. **無改変 `T=1` 対照の事実**: 無改変の `T=1` ベースモデル自体が 6K greedy `prose-ja` で **`7/8` 崩壊**（「、、、、」連続 1,095 回等）しており、6K 日本語散文反復は `hyperloop` 固有ではなくベースモデル固有の反復アトラクタであることが実証されました。
  2. **`DRY-Spec` の効果**: 512-tok 窓の短周期反復（`tok16_t512`）を **`8/8 → 0/8`** へ完全根絶し（`normal` でも `5/8 → 0/8`、`hyperpro` でも `7/8 → 0/8`）、`prose-ja` `6/8` を 6,144-tok 張り付きから自然 `finish=stop` へ脱出させ、`prose-en` を `1/4 → 3/4 HEALTHY`、`coding_think 60` の途中打切りを `3 → 0`（`57/60`, 論理誤答 0）へ解消しました。
  3. **残る課題**: 厳格 `zlib_tail >= 0.25` が `2/8` に留まる原因は、`DRY_WINDOW = 512` を超える 730–910 文字の長周期ループと `allow=8` 未満の連番/活用変形逃げ（`四十三度 → 四十四度` 等）です。
  4. **推奨運用**: サーバ既定は `SGLANG_THINK_GUARD=1`＋`dry_scope=think_only`（非思考 0% 減速＋`coding_think truncs=0`）とし、長文散文リクエストのみ per-request で `custom_params={"think_guard": {"dry_scope": "all", "dry_allowed_length": 8}}`＋非 greedy サンプリングを併用するのが最適です。

## クイックスタート（`29c4bb9f9`）

```bash
git clone --branch flash-next-fast https://github.com/aiueo52/sglang-rtxpro6000.git
cd sglang-rtxpro6000
python3 -m pip install flashinfer-python==0.6.17 ninja
python3 tools/assemble_flashinfer.py

export TARGET_MODEL=/path/to/Qwen3.8-Flash-Next-NVFP4
CONC=4 FLASH_NEXT_EDITION=normal bash serve-fast.sh wa                    # 厳格な無劣化基準（GSM8K 197/200, 250K VT=1.000）
CONC=4 FLASH_NEXT_EDITION=hyperpro bash serve-fast.sh wa                  # フル v5 SM120 最適化（ThinkingCap オーバーレイ）
CONC=8 FLASH_NEXT_EDITION=hyperpro bash serve-fast.sh wa                  # 高並列 8 ストリーム（BetterBench c=8 1,426 tok/s）

# Opt-in ThinkGuard + DRY-Spec（既定 think_only・非思考 0% 減速）:
CONC=4 FLASH_NEXT_EDITION=hyperpro SGLANG_THINK_GUARD=1 bash serve-fast.sh wa

# Opt-in CPU 4-bit N-gram PLE（PLE RAM -48.75%・VRAM 増分 0）:
CONC=4 FLASH_NEXT_EDITION=hyperpro SGLANG_PLE_Q4=1 bash serve-fast.sh wa

# hyperloop v5（非 pro 標準ベース＋Looped Transformer＋v5 精度ガード）:
hf download aiueo52/Qwen3.8-Flash-Next-HyperLoop --local-dir ./hyperloop-adapters
export LOOP_ADAPTER_DIR=./hyperloop-adapters
CONC=4 FLASH_NEXT_EDITION=hyperloop bash serve-fast.sh wa

# minigun32（32 並列・実験的 512/512 3-bit 全常駐は SGLANG_SM120_SUB4BIT_MOE=1 を付与）:
bash serve-fast.sh minigun32
```
