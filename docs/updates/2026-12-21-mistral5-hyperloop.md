# 2026-12-21 — `hyperburst` & `hyperloop`: Mistral 5 Nano Preview (`95B-A7B`) on One RTX PRO 6000 Blackwell (`SM120a`)

[`mistral5/`](../../mistral5/) ships **`hyperburst`** and **`hyperloop`** for **Mistral 5 Nano Preview** — a 100% custom, standalone **C++20 / CUDA 13 (`SM120a`)** continuous-batching inference engine (`0` cuBLAS, **608 / 608** `sm_120a` kernels verified at **0 B stack / 0 spill / 0 `LDL` / 0 `STL`**) running `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`95.2B` total / `6.7B` active, `1M` context) on **one NVIDIA RTX PRO 6000 Blackwell Max-Q (96 GB GDDR7, 188 SMs, 300 W)**.

Public overlay weights (`mtp_dual_d8/` and `hyperloop/`) are available in a single Hugging Face repository: **[`aiueo52/Mistral-5-Nano-hyperburst`](https://huggingface.co/aiueo52/Mistral-5-Nano-hyperburst)**.

---

## 1. Headline Result & Unified Summary Table

Standard speculative or low-bit acceleration trades off a small amount of perplexity for higher throughput. **`hyperloop` (`--mode hyperloop`)** iterates the final 8 sublayers (`64..71`: `DSA 64 + MoE 65,67 + GDP 66,68,70 + Dense 69,71`) twice (`T=2`) through a distilled **Rank-256 Residual-Gate Looped Transformer bridge** (`0.50 KL + 0.50 Gold CE`) with expert-route reuse, paired with a **Zero-Overhead Dual-Span (`[THINK]` vs `Answer`) Target-Aligned `D8` Tree8 MTP drafter**:

- **Speed (`prose-en`, thinking ON, `c=1`, greedy):** **`423.34` CUDA decode tok/s** (**`405.51` end-to-end HTTP tok/s**, **`27.27 ms` TTFT**) — **1.55×–1.57× faster** than the strict lossless `normal` baseline (`272.57` decode / `258.62` HTTP tok/s, `46.88 ms` TTFT), scaling to **`1,835.30` CUDA decode tok/s** at `c=32`.
- **Single-pass maximum speed (`hyper`, `--precision hyper`):** Runs directly on unmodified `mistralai/NemoChonk-Nano-95B-A7B-Preview` base weights (following our edition convention where `pro` is reserved strictly for external ThinkingCap base weight overlays) at **`489.77` CUDA decode / `469.64` HTTP tok/s** (`24.34 ms` TTFT) on `prose-en` thinking ON, **`510.99` decode / `484.80` HTTP tok/s** pooled across `All-15`, **`743.54` decode tok/s** on `code-edit`, **`912.25` decode tok/s** on no-think `copy/edit`, and **`2,014.09` CUDA decode tok/s** at `c=32`.
- **Quality (`hyperloop` beats lossless `normal` base):** Held-out Gold NLL improves **`1.3653 → 1.2642 (-0.1011)`** across 2,412 target tokens, Blind 10-Passage Prose Perplexity improves **`20.7436 → 20.2552 (-0.4884)`**, Blind 60-Item Thinking Eval scores **`59/60` (`EOS 60/60`)**, and Live 15-Request Serving finishes **`15/15` (`Math 3/3`)** vs `normal` `14/15`.
- **Public 5-Suite Frontier Benchmark (`hyperloop`, `1,334/1,334` completed trials, `0` errors):** **`100.0%` (`120/120`)** on **AIME 2025 I+II** (`pass@1 = avg@4 = maj@4 = 100.0%`, `0` truncations), **`92.42%` (`500/541`)** on **Google IFEval**, **`83.84%` (`166/198`; `91.71%` [`166/181`] non-truncated)** on **GPQA-Diamond**, **`78.29%` (`137/175`)** on **LiveCodeBench v6**, and **`73.00%` (`219/300`)** on **AllenAI IFBench**.

| benchmark / metric (`1× RTX PRO 6000 Max-Q`, 300 W) | **`hyperloop`** (`--mode hyperloop`, `T=2`) | **`hyper`** (`--precision hyper`, 1-pass) | **`normal`** (`--precision normal`, lossless) |
| --- | ---: | ---: | ---: |
| `prose-en` (think ON, CUDA / HTTP tok/s) | **`423.34` / `405.51`** | **`489.77` / `469.64`** | `272.57` / `258.62` |
| `prose-ja` (think ON, CUDA / HTTP tok/s) | `385.14` / `371.26` | **`486.55` / `470.70`** | `233.31` / `224.88` |
| `All-15` pooled (think ON, CUDA / HTTP tok/s) | **`426.84` / `403.60`** | **`510.99` / `484.80`** | `294.52` / `279.78` |
| `code-edit` (think ON, CUDA / HTTP tok/s) | `640.27` / `556.15` | **`743.54` / `646.72`** | `363.90` / `334.38` |
| `tool-call` (think ON, CUDA / HTTP tok/s) | `609.17` / `346.85` | **`653.45` / `393.25`** | `400.29` / `222.81` |
| `copy/edit` (no-think, CUDA / HTTP tok/s)\* | `895.81` / `750.12` | **`912.25` / `773.90`** | `594.56` / `493.75` |
| Batch `c=4 / c=8 / c=32` (CUDA decode tok/s) | `466.0` / `922.5` / **`1,835.3`** | `552.1` / `1,014.0` / **`2,014.1`** | `487.9` / `817.5` / `2,044.8` |
| TTFT (`prose-en`) | **`27.27 ms`** | **`24.34 ms`** | `46.88 ms` |
| | | | |
| Held-out Gold NLL *(2,412 tok; lower = better)* | **`1.2642`** *(beats base)* | `1.5523` | `1.3653` |
| Blind 10-Passage Prose PPL *(lower = better)* | **`20.2552`** *(beats base)* | `28.7300` | `20.7436` |
| Blind 60-Item Thinking Eval (`EOS`) | **`59 / 60` (`60/60`)** | `59 / 60` (`59/60`) | `59 / 60` (`60/60`) |
| **AIME 2025 I+II** (`30×4 = 120`, `\boxed{}`) | **`100.0%` (`120 / 120`)** | — | — |
| **Google IFEval** (`541`, strict prompt) | **`92.42%` (`500 / 541`)** | — | — |
| **GPQA-Diamond** (`198`, `\boxed{A..D}`) | **`83.84%` (`166 / 198`)** | — | — |
| **LiveCodeBench v6** (`175`, `test6_only`) | **`78.29%` (`137 / 175`)** | — | — |
| **AllenAI IFBench** (`300`, strict prompt) | **`73.00%` (`219 / 300`)** | — | — |

---

## 2. Full Per-Workload Speed & Latency Tables (`1× RTX PRO 6000 Blackwell Max-Q`, 300 W)

**Measurement methodology:**
- **HTTP tok/s** measures end-to-end live client throughput including prompt prefill, continuous-batch scheduling, SSE streaming, Tekken v15 incremental detokenization, and socket delivery.
- **CUDA decode tok/s** counts generated token IDs over GPU time measured by CUDA events bracketing production `cudaGraphLaunch` calls on the exact same live HTTP requests.
- **TTFT** is the median wall-clock milliseconds to the first non-empty streamed reasoning, content, or tool-call delta.
- Single-client thinking-ON rows pool `low`, `high`, and `max` `reasoning_effort` (summed generated IDs / summed time, greedy `temperature=0`, `1,024`-token cap; `All-15` pools 5 categories × 3 efforts). `Copy/edit OFF · tree16` adds `--verifier tree16 --draft-min-gap 0 --capacity 4` (and `normal` `tree8`/`tree16` rows pass `--drafter-overlay ./overlays/mtp_dual_d8 --drafter-topology dp --verifier tree8|tree16 --capacity 4`; `normal` defaults to stock `linear3` everywhere else). Concurrent `c=4 / c=8 / c=32` waves run synchronized SSE streams (`256`-token cap, `--capacity 32 --prefix-snapshots 0 --page-count 4096 --prefill-chunk 1024`).
- **Build provenance:** The 33 greedy speed rows and 1,334 Frontier trials (`T=1.0, top_p=1.0, min_p=0.005`) were recorded on the 605-kernel qualification baseline; the published release commit adds 3 zero-spill multi-SM compact sampling kernels (`608 / 608` zero-spill, verified under `compute-sanitizer --tool memcheck`) and ranked non-greedy DP tree support, leaving `temperature=0` greedy CUDA Graph execution unchanged while lifting interactive `T > 0` single-stream `hyperloop` decode throughput by `2.5×`.

### 2.1 `hyperloop` (`--mode hyperloop` · `T=2` Tail-8 Looped + Dual-Span `D8` `tree8`)

| Workload | HTTP tok/s | CUDA tok/s | IDs / Round | TTFT (ms) | Resident GiB | Emitted IDs | Finished |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Copy/edit OFF · tree8`\* | `750.12` | `895.81` | `6.714` | `15.87` | `69.41` | `423` | `3 / 3` |
| `Copy/edit OFF · tree16`\* | `664.95` | `775.58` | `8.812` | `19.63` | `70.29` | `423` | `3 / 3` |
| `Code-edit · ON` | `556.15` | `640.27` | `4.483` | `76.82` | `69.41` | `901` | `3 / 3` |
| `Prose EN · ON` | **`405.51`** | **`423.34`** | `2.838` | **`27.27`** | `69.41` | `684` | `3 / 3` |
| `Prose JA · ON` | `371.26` | `385.14` | `2.498` | `31.19` | `69.41` | `797` | `3 / 3` |
| `Tool call · ON` | `346.85` | `609.17` | `4.083` | `34.85` | `69.41` | `98` | `3 / 3` |
| `Math · ON` | `372.03` | `380.30` | `2.612` | `47.36` | `69.41` | `1943` | **`3 / 3`** |
| `All 15 · ON` *(pooled)* | **`403.60`** | **`426.84`** | `2.893` | `37.86` | `69.41` | `4423` | **`15 / 15`** |
| `Batch c=4` | `432.15` | `466.02` | `2.751` | `187.86` | `66.77` | `575` | `4 / 4` |
| `Batch c=8` | `818.79` | `922.49` | `2.330` | `232.45` | `66.77` | `1102` | `8 / 8` |
| `Batch c=32` | `1,502.82` | **`1,835.30`** | `2.324` | `684.27` | `66.77` | `4390` | `32 / 32` |

### 2.2 `hyper` (`--precision hyper` · 1-Pass + Dual-Span `D8` `tree8`)

| Workload | HTTP tok/s | CUDA tok/s | IDs / Round | TTFT (ms) | Resident GiB | Emitted IDs | Finished |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Copy/edit OFF · tree8`\* | **`773.90`** | **`912.25`** | `5.875` | `20.15` | `69.21` | `423` | `3 / 3` |
| `Copy/edit OFF · tree16`\* | `668.45` | `768.91` | `7.833` | `27.58` | `70.09` | `423` | `3 / 3` |
| `Code-edit · ON` | **`646.72`** | **`743.54`** | `4.390` | `69.70` | `69.21` | `979` | `3 / 3` |
| `Prose EN · ON` | **`469.64`** | **`489.77`** | `2.759` | **`24.34`** | `69.21` | `756` | `3 / 3` |
| `Prose JA · ON` | **`470.70`** | **`486.55`** | `2.660` | `27.70` | `69.21` | `1016` | `3 / 3` |
| `Tool call · ON` | **`393.25`** | **`653.45`** | `3.690` | `31.01` | `69.21` | `107` | `3 / 3` |
| `Math · ON` | `452.67` | `462.25` | `2.669` | `41.86` | `69.21` | `2330` | `2 / 3` |
| `All 15 · ON` *(pooled)* | **`484.80`** | **`510.99`** | `2.913` | `32.83` | `69.21` | `5188` | `14 / 15` |
| `Batch c=4` | `514.81` | `552.14` | `2.867` | `170.44` | `66.55` | `711` | `4 / 4` |
| `Batch c=8` | `924.52` | `1,013.97` | `2.312` | `210.55` | `66.55` | `1468` | `8 / 8` |
| `Batch c=32` | **`1,733.60`** | **`2,014.09`** | `2.303` | `606.60` | `66.55` | `5884` | `32 / 32` |

### 2.3 `normal` (`--precision normal` · Strict Lossless Baseline + Stock `linear3` MTP)

| Workload | HTTP tok/s | CUDA tok/s | IDs / Round | TTFT (ms) | Resident GiB | Emitted IDs | Finished |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Copy/edit OFF · tree8`\* | `493.75` | `594.56` | `5.913` | `45.95` | `69.02` | `408` | `3 / 3` |
| `Copy/edit OFF · tree16`\* | `492.09` | `590.73` | `8.000` | `52.24` | `69.90` | `408` | `3 / 3` |
| `Code-edit · ON` | `334.38` | `363.90` | `3.049` | `86.71` | `68.14` | `997` | `3 / 3` |
| `Prose EN · ON` | `258.62` | `272.57` | `2.250` | `46.88` | `68.14` | `621` | `3 / 3` |
| `Prose JA · ON` | `224.88` | `233.31` | `1.880` | `48.37` | `68.14` | `812` | `3 / 3` |
| `Tool call · ON` | `222.81` | `400.29` | `3.321` | `51.98` | `68.14` | `93` | `3 / 3` |
| `Math · ON` | `294.61` | `301.19` | `2.526` | `66.71` | `68.14` | `2185` | `2 / 3` |
| `All 15 · ON` *(pooled)* | `279.78` | `294.52` | `2.442` | `56.46` | `68.14` | `4708` | `14 / 15` |
| `Batch c=4` | `436.21` | `487.90` | `2.231` | `189.27` | `65.50` | `464` | `4 / 4` |
| `Batch c=8` | `717.33` | `817.51` | `2.231` | `246.73` | `65.50` | `928` | `8 / 8` |
| `Batch c=32` | `1,614.57` | `2,044.76` | `2.231` | `621.28` | `65.50` | `3712` | `32 / 32` |

<sub>\* Honest `Copy/edit OFF` disclosure: with `reasoning_effort="none"`, all 12 accelerated (`hyper` & `hyperloop`) responses wrapped the edited Python function in Markdown code fences, scoring `0/3` on the strict un-fenced raw-Python `ast.parse` check (`normal` scored `3/3`); all responses are included in throughput denominators. At `c=32`, `Scheduler` automatically switches active batches `> 4` to `linear3` verification, where single-pass `normal` (`2,044.76` CUDA tok/s) and `hyper` (`2,014.09` CUDA tok/s) avoid `T=2` second-pass compute.</sub>

---

## 3. Held-Out Quality Proof: `hyperloop` Beats Lossless `normal` Base

| Evaluation Metric | **`hyperloop` (`T=2` Tail-8 Looped)** | `hyper` (1-Pass Fast Edition) | `normal` (Strict Lossless Base) | `hyperloop` vs `normal` Delta |
| --- | ---: | ---: | ---: | --- |
| **Held-out Gold NLL** *(90 continuations, 2,412 target IDs; lower is better)* | **`1.2642` (`1.264213`)** | `1.5523` (`1.552324`) | `1.3653` (`1.365282`) | **`-0.1011` (beats lossless base)** |
| **Blind 10-Passage Prose Perplexity** *(257 target IDs; lower is better)* | **`20.2552` (`20.255233`)** | `28.7300` (`28.730044`) | `20.7436` (`20.743572`) | **`-0.4884` (beats lossless base)** |
| **Blind 60-Item Thinking Eval** *(`Math 25 + MC 20 + Python 15`, greedy low effort, 1,024-ID cap)* | **`59 / 60` (`25 + 20 + 14`)** | `59 / 60` (`25 + 20 + 14`) | `59 / 60` (`25 + 20 + 14`) | Tied accuracy |
| **Blind 60-Item Natural EOS Completion** | **`60 / 60` (`100.0%`)** | `59 / 60` (`98.3%`) | `60 / 60` (`100.0%`) | **100% EOS completion** |
| **Live 15-Request Thinking-ON Serving Check** *(`Edit 3 + Prose 6 + Math 3 + Tool 3`)* | **`15 / 15` (`Math 3/3`)** | `14 / 15` (`Math 2/3`) | `14 / 15` (`Math 2/3`) | **15/15 finished (`+1` over base)** |

Both `hyper` and `hyperloop` also passed `compute-sanitizer` memcheck with **0 errors** and exact token-ID replay through natural `[/THINK]` and `EOS`.

---

## 4. 5-Suite Public Frontier Benchmark (`hyperloop`, `1,334 / 1,334` Trials, `0` Errors)

We evaluated **`hyperloop`** (`Mistral 5 Nano Preview`) across **1,334 / 1,334 completed trials (`0` runtime or protocol errors)** on five public reasoning, coding, and instruction-following benchmark suites. `hyper` and `normal` were intentionally not run on this 5-suite campaign (`—`).

| Suite | Trials | **`hyperloop`** (`--mode hyperloop`, `T=2`) | `hyper` (`--precision hyper`) | `normal` (`--precision normal`) | Length Truncations (`hyperloop`) | Median Per-Request Wall tok/s (`c=6`) |
| --- | ---: | ---: | :---: | :---: | ---: | ---: |
| **AIME 2025 I+II** *(standard final `\boxed{}` integer)*¹ | `120` (`30×4`) | **`100.0%` (`120 / 120`: `pass@1 = avg@4 = maj@4 = 100.0%`)** | — | — | `0 / 120` | `82.71` |
| **Google IFEval** *(strict prompt accuracy)* | `541` | **`92.42%` (`500 / 541`)** | — | — | `1 / 541` | `95.83` |
| **GPQA-Diamond** *(single final `\boxed{A..D}`)*² | `198` | **`83.84%` (`166 / 198`; `91.71%` [`166 / 181`] non-truncated)** | — | — | `17 / 198` | `80.24` |
| **LiveCodeBench v6** *(`test6_only`)* | `175` | **`78.29%` (`137 / 175`)** | — | — | `23 / 175` | `76.29` |
| **AllenAI IFBench** *(strict prompt accuracy)* | `300` | **`73.00%` (`219 / 300`)** | — | — | `7 / 300` | `96.18` |

### Transparent Scoring & Evaluation Setup Notes

1. **¹ AIME 2025 raw vs locally rescored final-`\boxed{}` parser:** Both figures are reported directly from the retained 120 trial outputs. Under the legacy strict raw answer-line parser, `hyperloop` scored **`99 / 120 (82.50%)`** (`Repeat 0: 25 / 30 = 83.33%`). Under our locally rescored standard final-`\boxed{}` integer evaluation, **`hyperloop` solved every problem on every repeat: `120 / 120 = 100.0%`** (`pass@1 = 100.0%`, `avg@4 = 100.0%`, `maj@4 = 100.0%`, `0` length truncations).
2. **² GPQA-Diamond LaTeX delimiter diagnostic & local final-`\boxed{A..D}` rescoring:** Mistral 5 Nano emits final multiple-choice answers inside inline LaTeX math delimiters such as `\(\boxed{\mathrm{B}}\)`. An un-delimited regex that does not strip `\( ... \)` / `\mathrm{...}` marks **`195 / 198` responses as abstentions** (`3 / 198 = 1.52%` raw). Locally rescoring abstentions only with a single-final `\boxed{A..D}` extractor (allowing optional `\mathrm` inside matched inline/display math delimiters while excluding competing boxes and length-truncated outputs) evaluates `174` non-truncated responses cleanly to **`166 / 198 (83.84%)` overall** and **`166 / 181 (91.71%)` on non-truncated trials**.
3. **Concurrency, token caps & sampling parameters:** All 5 suites ran locally against verified dataset manifests at concurrency **`c=6`**, `seed=42`, `temperature=1.0, top_p=1.0, min_p=0.005`, with `reasoning_effort="max"` (`65,536` max completion tokens) on GPQA-Diamond, AIME 2025, and LiveCodeBench v6 `test6_only`, and `reasoning_effort="high"` (`32,768` max completion tokens) on Google IFEval and AllenAI IFBench. Under `c=6` multi-request load with long reasoning traces, median per-request wall-clock generation rates were `76.29–96.18 tok/s` (`~458–577 tok/s` aggregate across 6 concurrent slots).

---

## 5. Architecture Deep-Dive: Three Core Pillars of `hyperburst` (`mistral5/`)

### Pillar 1: Rank-256 Residual-Gate `hyperloop` (`T=2` Tail-8 Looped Transformer)

Mistral 5 Nano Preview uses a 72-sublayer hybrid decoder (`M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-`: 32 `GDP` 3-Householder linear-attention mixers `M`, 8 `DSA` 16:1 NoPE Sparse-MQA mixers `*`, 28 512-expert Top-10 `MXFP4` Latent-MoE FFNs `E`, and 4 Dense squared-ReLU FFNs `-`) connected across a **3-stream Wide Residual** (`3 × 3072 = 9216` channels).

In `hyperloop` (`--mode hyperloop`), sublayers `0..63` run once, and the final 8 sublayers (`64..71`, pattern `*EMEM-M-`: `DSA 64`, `MoE 65, 67`, `GDP 66, 68, 70`, `Dense 69, 71`) execute a second recurrent pass (`T=2`):

1. **Stream-wise RMS Residual-Gate Bridge (`hyperloop/loop_bridge.safetensors`):** Before entering sublayer `64` on pass 1, the BF16 3-stream entry state `entry` is saved. After sublayer `71` finishes pass 1 (`end`), each 3,072-dim stream is independently RMS-normalized with learned gain `w_norm` (`[3, 3072]`), projected through a rank-256 bottleneck `A` (`[9216, 256]`) and `B` (`[256, 9216]`) in FP32, and gated back onto `entry`:
   $$\mathbf{z}_s = \frac{\mathbf{x}_s}{\sqrt{\operatorname{mean}(\mathbf{x}_s^2) + 10^{-5}}} \odot \mathbf{w}_{\text{norm}, s}, \qquad \mathbf{entry}^{(2)} = \operatorname{BF16}\!\left(\mathbf{entry}^{(1)} + \mathbf{gate} \odot \operatorname{reshape}(\mathbf{z}\mathbf{A}\mathbf{B})\right)$$
   Each pass-2 sublayer update is modulated per stream by learned `step_scale` (`[8, 3]`), distilled end-to-end with `0.50 KL + 0.50 Gold CE`.
2. **State & Route Hygiene (`~0.86 ms` extra round cost):** Pass 1 reads committed `GDP` recurrent state while suppressing final state commits (tree verification uses private branch snapshots overwritten by pass 2), and both passes write the same uncommitted `DSA` KV slot so only pass 2 advances the sequence. With `--loop-reuse-experts auto` (default), pass 1 caches the biased Top-10 expert IDs (unpadded 10-int stride on compact prompt tiles); pass 2 re-scores those warm L2-resident experts and only recomputes a fresh route if the top-1 expert changes.

### Pillar 2: Zero-Overhead Dual-Span (`[THINK]` vs `Answer`) Target-Aligned `D8` Tree8 Drafter

Stock Mistral 5 Nano ships a 1-layer MoE+DSA MTP drafter trained only to `mtp.depth = 3`, whose acceptance degrades sharply at depths `4..7` and across `[THINK]...[/THINK]` transitions.

1. **Dual-Span Target-Aligned Step Adapters (`mtp_dual_d8/`):** We distilled two dedicated 8-step rank-256 LoRA + FP32 router-bias adapter stacks directly against the quantized target distribution — `m5_d8_think_step_adapters.safetensors` for reasoning spans (`[THINK]`, token ID `34`) and `m5_d8_step_adapters.safetensors` for final answer/tool spans (`[/THINK]`, token ID `35`), plus refined non-expert MTP base projections (`m5_mtp_base_nonexpert_delta.safetensors`) and a `65,536`-token Tekken v15 draft shortlist (`m5_shortlist_64k.safetensors`).
2. **`0.00 ms` In-Graph Device-Pointer Switching & `span_hybrid` Tree8:** Both adapter banks (`72.3 MiB` total) reside permanently in device VRAM backed by a `64–80 MiB` CUDA L2 persistence window hint (`--hyper-l2-mib`, default `64`). On single-stream (`c=1`) decode inside the captured CUDA Graph `WHILE` loop, the device inspects the committed reasoning flag (`ID 34` opens immediately; `ID 35` switches on commit) and selects the `[THINK]` or `Answer` adapter pointer with **zero host sync and `0.00 ms` switching overhead**, grafting verified 3+-token committed suffix matches into spare `tree8` leaves (batched shared-tree decode at `c=2..4` applies per-request span tree topologies on the base Answer adapter bank, while `c >= 5` switches automatically to `linear3`).

### Pillar 3: 100% Custom `SM120a` (`Blackwell`) Zero-Spill Native C++/CUDA Engine (`0` cuBLAS)

- **`608 / 608` `sm_120a` SASS Functions at Zero Spill:** Every kernel across all 12 `.cu` units compiles directly to `arch=compute_120a,code=sm_120a` (`libhyperburst_mistral5_sm120.so`, `QMMA`, `HMMA`, `F2FP`, `ACQBULK`, `PREEXIT`) and passes `tools/check_sass.py` with **`STACK = 0`, `LOCAL = 0`, `LDL = 0`, `STL = 0`** and **0 cuBLAS links**.
- **`160-CTA` Tensor-Core `pole_tensor` Latent-MoE & Edition Target Semantics:** Replaces 56-CTA scalar/narrow router & latent bottleneck dispatches with a `160 × 256` Tensor-Core `pole_tensor` + `56 × 32` merge schedule. Categorical sampling and tree verification draw strictly from each edition's computed target logits: `normal` evaluates exact lossless prefix-only target logits, whereas `hyper` and `hyperloop` intentionally use accelerated root-protected SubMoE speculative expert budgets (`4` early routed layers at `10/8`, remaining layers at `6/5`, `mass=0.90`, `beta=0.5`, with request-wide prior-expert masks across speculative rows) and direct MXFP8/FP4 projections.
- **2-Tile 96-CTA Paired `GDP` WY-Householder + PDL & Compact Short-Prompt Prefill:** Fuses the 3-Householder `DeltaProduct` state update into 2-tile 96-CTA paired projections chained via Blackwell Programmatic Dependent Launch (`PDL`), while compact short-prompt prefill (`<= 64` tokens) chains directly into first-token decode without an intermediate host barrier — cutting single-request `prose-en` TTFT from `46.88 ms` (`normal`) down to **`24.34 ms` (`hyper`)** and **`27.27 ms` (`hyperloop`)**.

---

## 6. Quick Start

```bash
git clone https://github.com/aiueo52/hyperburst-rtxpro6000.git
cd hyperburst-rtxpro6000/mistral5

# Install Python CLI & runtime dependencies (CUDA 13.0+, Python 3.11+)
python3 -m pip install -U "huggingface_hub[cli]" "mistral-common>=1.13.1" pillow pybind11 safetensors numpy
python3 -m pip install -U "torch>=2.4" --index-url https://download.pytorch.org/whl/cpu

# Download base checkpoint (~63.3 GB)
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir /path/to/NemoChonk-Nano-95B-A7B-Preview

# Download overlays (~245 MB / 234 MiB) into ./overlays/{mtp_dual_d8,hyperloop}
hf download aiueo52/Mistral-5-Nano-hyperburst --local-dir ./overlays

# Build native SM120a engine (CPU-only compile + 608-function zero-spill SASS verification)
python3 build_sm120.py --jobs 4 --verify-sass

# Launch OpenAI-compatible server on http://127.0.0.1:8000/v1
export HBM5_MODEL_PATH=/path/to/NemoChonk-Nano-95B-A7B-Preview
export PYTHONPATH="$PWD/python"
python3 -m hyperburst_mistral5.server --mode hyperloop      # or --precision hyper / --precision normal
```
