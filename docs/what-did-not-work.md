# What did not work

> Moved from the top-level [README](../README.md) on 2026-11-12. The text is unchanged; only heading levels and relative link paths were adjusted.

These historical September and 2026-10-02 rejected experiments are as useful as the adopted ones;
each has numbers in [`docs/rejected.md`](rejected.md). A few examples:

| idea | result |
|---|---|
| dense FP8 via CUTLASS W8A8 GEMM | −29 to −36 % t/s (≈40 µs fixed cost per small GEMM) |
| n-gram (suffix-match) drafting, width 16 | hit rate 37–49 %, but 314–347 t/s on code-edit vs 429–433 for plain MTP-15 |
| NVFP4 (4-bit) dense GEMVs / lm_heads | kernels 1.5–1.7× faster, but in-server acceptance loss on the benchmark workloads outweighed it |
| persistent "megakernel" with grid barriers | a grid barrier costs more than the kernel launch it replaces |
| L2-cache prefetch / persisting pins for the next layer's weights | slower: the desktop's GPU context evicts persisting lines; HC kernels lose bandwidth |
| raising the pruning threshold to 0.10 | quality gate inconclusive and unexplained behaviour changes: not shipped |
| dense rejection sampling over the draft vocabulary (2026-10) | acceptance +5–8 % under sampling, but code-edit t/s −3.6 % to −7.7 %: the per-step cost ate the gain |
| fixing the draft's attention prefix as a speed-up (2026-10) | no measurable change in acceptance over 8 server starts; ships only as a correctness fix |
| draft-head candidate shortlists, sparse FP4 experts, lossless FP8 weight coding, narrower experts / HC bottleneck without retraining | all no-go (quality loss or no net speed-up) |
| retraining the MTP head on more data (several rounds) | in-server acceptance on the benchmark workloads mostly did not improve |

## 2026-12 v5 & v6 rejected / opt-in-only experiments

| idea | result & why it did not become default |
|---|---|
| persistent 1-launch SM120 MoE (`b12x`-style) & CUDA 13.1 Green Contexts (v5) | persistent MoE was `+0.54` to `+3.29 ms` slower than our 2D-grid MoE at `M<=8`; Green Contexts spiked CUDA Graph inter-stream gaps `6.5×` (`24.1 → 156.3 µs`) |
| `draft_head_4in1` `L2::evict_first` & `outproj_v3` `step_pair` (v6 SASS) | `L2::evict_first` evicted L2-resident draft weights and caused a **`+244.7%`** regression; `step_pair` regressed `+3.0%` (`+12 µs`) |
| `FIFO-32K` draft vocab & `Draft TempCal` (v6 Step 1) | net slowdown on current heads (`FIFO-32K` BetterBench `c=1 −0.20%`; `TempCal` `−1.18%`, `code-edit T=0.8 −13.2%`); left default OFF |
| Triton `TreeWY` / `LumoTree` / `Graft` dynamic speculative trees (`W∈{4,8}`, v6) | 100% lossless (`GSM8K 194/200`, `2×48K VT 1.000`) and highest acceptance (`tok/up = 4.17`), but Triton overhead (`+0.28..+0.58 ms/step` vs FlashInfer CuTe-DSL WY + `VT MaskTail`) caused net `−2.2%` on `BB c=1` (`T=0.8 −9.3%`); shipped opt-in default OFF |
| small-scale public-data MTP distillation (3,995 prompts / 4.38M tok, v6) | improved offline acceptance (`3.350 → 3.406`, `agent +9.6%`, `ECE −51%..−71%`), `BB c=4 +2.48%`, and `normal code-edit +7.9%`, but better calibration lowered `p_max` by `−4.2 pp`, tripping the confidence early-stop policy tuned for overconfident heads (`BB c=1 −2.5%`); held pending joint threshold calibration |
| `ReaDy` (`arXiv:2610.20503`) L22/L46 low-rank GDN state reader (v6) | fused 5 SM120 PDL kernels ran in `21.2 µs` (0-spill, `<128 MB` L2) and proved genuine causal GDN lift offline (`+2.53%`), but `+21.2 µs/step` exceeded acceptance gains on standard-length prompts (`BB c=1 −4.7%..−7.3%`); not merged into v6 default |
| naive `membar.gl + bar.sync 0 + PREEXIT` PDL barrier across 111 sites (v6 Phase 2) | fixed the SM120 inter-warp race, but emitted ~150 `CCTL.IVALL` SM L1 cache flushes per step (`−5.64%` / `+0.36 ms/step` forced-replay regression); replaced by unified **C5F clean hardware CTA EXIT** across all 111 kernel-exit sites (`0 PREEXIT`, `0 CCTL.IVALL`, `+5.88%` forced-replay recovery) |
| `DRY_SCOPE=all` without `</think>` ring reset on `hyperloop` (v6 Phase 2) | seeding the prompt or carrying `<think>` draft code across `</think>` penalized valid function signatures/code in the final answer and collapsed `coding_think-60` to `11/60 (18.3%)`; fixed by `dry_reset_on_think_end=1` + `DRY_LONG_BYPASS=24, DRY_SEED_PROMPT=0` (**`59/60 [98.3%, trunc=0]`** while keeping `0/3` 6K Japanese novel loops) |

## 2026-12-21 `hyperburst` & `hyperloop` (`Mistral 5 Nano`) rejected experiments

| idea | result & why it did not become default |
|---|---|
| 4th-step+ stock MTP drafting without step-specific adapters | stock Mistral 5 Nano MTP was pretrained to `mtp.depth = 3`; unrolling step 4+ directly on stock weights suffered severe rollout feature drift in `[THINK]` spans whose verification cost exceeded marginal hits — solved by distilling Dual-Span (`[THINK]` vs `Answer`) 8-step rank-256 `D8` adapters (`mtp_dual_d8/`) with adaptive logit-gap stops |
| uncalibrated single-pass block-32 activation / SubMoE compression without looped refinement | single-pass `hyper` reaches `489.8` decode / `469.6` HTTP tok/s on `prose-en`, but compact projections + speculative routing raise held-out Gold NLL (`1.3653 → 1.5523`) and blind prose PPL (`20.74 → 28.73`); distilling the Rank-256 `T=2` Tail-8 residual-gate bridge (`hyperloop`) reversed the loss trade-off and beat the lossless `normal` base (`Gold NLL 1.2642`, `Prose PPL 20.26`) at `423.3` decode / `405.5` HTTP tok/s |
| cold-BF16 tail-MoE fallback & host-fenced padded short prefill | keeping short (`<= 64`-token) prompts on the general host-fenced prefill path left `prose-en` TTFT around `47–56 ms` and wasted workspace rows on tail route buffers; switching to compact short-prompt prefill chained directly into first-token decode with unpadded 10-int tail route striding cut `prose-en` TTFT to `24.3 ms` (`hyper`) and `27.3 ms` (`hyperloop`) |
