<p align="center"><img src="docs/images/hyperburst-logo.png" alt="hyperburst" width="600"></p>

# Qwen3.8-Flash-Next: fast single-stream decode on one RTX PRO 6000 Blackwell Max-Q

[日本語版 README](README.ja.md)

This repository documents how we made **Qwen3.8-Flash-Next** (NVFP4 checkpoint) decode fast on
**one NVIDIA RTX PRO 6000 Blackwell Max-Q (96 GB, 300–325 W)**, and what did *not* work along the way.
It holds the patch series, the FlashInfer patches, the launch scripts, the benchmark harness,
stripped result files and the engineering notes. The code you run is in the fork
[aiueo52/sglang-rtxpro6000](https://github.com/aiueo52/sglang-rtxpro6000/tree/flash-next-fast), branch `flash-next-fast`.

## Status (2026-11-30)

| what | where | state |
|---|---|---|
| **Code you can run** | the fork's `flash-next-fast` branch, latest commit [`7fc255d`](https://github.com/aiueo52/sglang-rtxpro6000/commit/7fc255d6592021900e0b0f6aec18b5ee54cc70f8) (2026-12-01) | the 2026-10-27 release plus the changes listed below, now including the start-up and decode changes of our production build. There has been no new full release since 2026-10-27. |
| **Public MTP head H4** (new) | [aiueo52/Qwen3.8-Flash-Next-MTP-H4](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-MTP-H4) on Hugging Face | a drop-in draft head trained on public data only: about ×1.13 at one request over the checkpoint's own head. Works with the public fork. |
| **Faster start-up and decode** | measured on our production build; **in the public fork since 2026-11-30** (`0a75869`) | Cold start about 34–37 s (was about 170 s); c=1 decode 399 tok/s in BetterBench. A few settings tied to our machine are not in the fork. The fork itself, measured on 2026-12-01: c=1 decode 392–395 tok/s, within 2 % of our build, and a cold start of 34.5 s, 31.5 s since `7fc255d` ([details](docs/updates/2026-11-30.md#the-fork-itself-2026-12-01)). |

Changes in the public fork since the 2026-10-27 release:

- 2026-11-08, bundle 2: H35a and H38 launcher defaults (`HB_BUNDLE2=1`) and the H40 FlashInfer patch; about +3 % in one measurement window.
- 2026-11-10: the normal edition pins the HiCache host pool before the weights load.
- 2026-11-12: `SGLANG_QSA_RELATIVE_PREFILL`, an experimental setting for very long prompts; off by default.
- 2026-11-27: `h4-trims/`, five opt-in patches for the H4 draft loop; off by default.
- 2026-11-30: the start-up and decode changes of our production build (five commits, [`0a75869`](https://github.com/aiueo52/sglang-rtxpro6000/commit/0a758694db631d9a303d014682eb66f3631e82e2)). The start-up switches and trims 1–4 of `h4-trims/` are on by default; two new defaults change the output slightly ([details](docs/updates/2026-11-30.md#in-the-public-fork)).
- 2026-12-01: hyperpro also gets bundle 2's two draft-side defaults, as in our build since 2026-11-09 ([`9d2c24f`](https://github.com/aiueo52/sglang-rtxpro6000/commit/9d2c24fd20ca503d9fe82789fd0d54418329563e)); the `wa` launch no longer adds two logging flags ([`b0d4b85`](https://github.com/aiueo52/sglang-rtxpro6000/commit/b0d4b858acc140da95fc9ae1eb840a9f168e8550)); Python now caches bytecode, which took about 4 s off the fork's cold start ([`3affa62`](https://github.com/aiueo52/sglang-rtxpro6000/commit/3affa62c6778b15a1d8f457e21bae32aaaf78aa7)); the start-up warm-up now also builds the GDN prefill kernel's checkpoint variant and keeps the compiled GDN kernels on disk, so the first prompt after a start no longer waits about 1 s (2.5 s with a new kernel cache) for a compile, and a cold start takes about 2 s less ([`9408911`](https://github.com/aiueo52/sglang-rtxpro6000/commit/94089118b51a5688ae5ffa74777d37bf72852a5a), [`7fc255d`](https://github.com/aiueo52/sglang-rtxpro6000/commit/7fc255d6592021900e0b0f6aec18b5ee54cc70f8)).

> **Built on [jpezzulli/sglang-rtxpro6000](https://github.com/jpezzulli/sglang-rtxpro6000).**
> The Flash-Next model code in that fork (QSA, hyper-connections, PLE, native MTP, the memory pool)
> is an adapted import of the unmerged [SGLang](https://github.com/sgl-project/sglang) PR
> [#36497](https://github.com/sgl-project/sglang/pull/36497) (Qwen 3.8 Flash-Next; Qiaolin-Yu with
> co-authors ch-wan, ispobock, JustinTong0323, samuellees, YAMY1234, yhyang201, yizhang2077 and
> zijiexia), with the GDN MTP state adapted from the unmerged PR
> [#30967](https://github.com/sgl-project/sglang/pull/30967) (RecoverSSM). John Pezzulli's work in
> that fork is the SM120 integration and qualification: running it on this GPU, recovery CUDA
> graphs, HiCache/NIXL persistence and the validation behind it (see the fork's `CHANGES.md` and
> `PROVENANCE.md`). Our work is a
> 121-commit patch series on top of its `pennyroyal-main-sm120-final` branch (commit `16e5682aad`)
> plus ten patches to FlashInfer 0.6.17 (105 and seven of them for the September results below, the
> rest for the 2026-10-02 build). Please credit and read that project first.

## Results

### Latest (2026-11-30)

BetterBench 0.6.0 with the public components: the fork's public token maps and the checkpoint's own
MTP head (not H4). One server start per row.

| build | edition | c=1 decode tok/s | 4 concurrent, total tok/s | TTFT p50 at c=1 |
|---|---|---:|---:|---:|
| production build, 2026-11-30 ² | `normal` | 399.1 | 733.8 | 94 ms |
| production build, 2026-11-30 ² | `hyperpro` ¹ | 399.4 | 709.9 | 91 ms |
| public fork, 2026-12-01 ³ | `normal` | 391.8 | 734.2 | 93 ms |
| public fork, 2026-12-01 ³ | `hyperpro` ¹ | 394.8 | 724.2 | 93 ms |
| public fork, 2026-10-27 release | `normal` | 369.9 | 710.2 | 101 ms |
| public fork, 2026-10-27 release | `hyperpro` | 342.3 | 693.7 | 103 ms |

¹ These runs used `CONC=8`; the 2026-11-30 one had the screen on. The other rows used `CONC=4`. All other runs had the screen off.

² Its start-up and decode changes went into the public fork on 2026-11-30, except a few settings tied to our machine ([list](docs/updates/2026-11-30.md#in-the-public-fork));
the fork itself is in the rows marked ³.

³ Fork commits `0a75869` (normal) and `9d2c24f` (hyperpro), measured on 2026-12-01; the hyperpro run started from the kernel-tuning
cache of the production run. 32k prefill: −4 % (normal; tactic rows are off in the fork) and +1.5 % (hyperpro) against the production rows
([details](docs/updates/2026-11-30.md#the-fork-itself-2026-12-01)).

- **Public MTP head H4** against the checkpoint's own head: ×1.13 at one request (greedy: 415 vs 366 tok/s),
  ×1.03–1.07 at 4 or 8 requests. Against our private head: within about −4 % to +3 %. These were separate runs
  (normal edition, four domains, fixed output length), so do not compare them with the table above.
  In BetterBench on the public fork with H4, so that every part is public (normal, 2026-12-01): c=1 decode 445.6 tok/s,
  +13.7 % over the stock head on the same commit, and faster in all 8 categories
  ([details](docs/updates/2026-11-30.md#the-fork-itself-2026-12-01)).
- **Start-up**, production build: a cold start (weights evicted from the page cache, kernel caches already built)
  went from about 170 s to about 34–37 s. The public fork measured 34.5 s at `3affa62` and 31.5 s at `7fc255d`, with the screen off; on a fresh install the very first start, which
  compiles the kernels, took 25.3 min ([details](docs/updates/2026-11-30.md#start-up-time)).
- **Accuracy**, production build: GSM8K, 200 problems, thinking off, strict scoring: normal 108/200
  (2026-10-27 release: 106), hyperpro 114/200 (115). Public fork: normal 108, 106 and 105 with the stock head and
  104, 106 and 106 with H4 (no change beyond run-to-run variation); hyperpro 115.
- One start per build: treat differences of a few percent as run-to-run noise.
- All tables and conditions: [2026-11-30](docs/updates/2026-11-30.md).

### Per-genre table (public fork, 2026-12-01)

Measured on the public fork on 2026-12-01 with its public token maps, the same way as the 2026-10-27 table:
one request at a time, greedy, thinking on, screen off. Normal rows are the mean of three server starts, hyperpro
stock of three, hyperpro with H4 of one.
"Stock" is the MTP head in the checkpoint; H4 is our [public MTP head](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-MTP-H4).
Cells: mean client-side decode tok/s (min–max) over 8 held-out prompts per genre.

| edition, MTP head | code edit | English prose | Japanese prose | agent |
|---|---|---|---|---|
| `normal`, H4 | 778 (668–877) | 330 (304–423) | 354 (304–496) | 463 (426–492) |
| `normal`, stock | 655 (580–770) | 297 (284–356) | 323 (281–535) | 398 (355–423) |
| `hyperpro`, H4 (one start) | 927 (725–1140) | 313 (300–327) | 373 (321–450) | 448 (408–479) |
| `hyperpro`, stock | 819 (673–1052) | 291 (275–325) | 360 (291–492) | 422 (363–1038) ‡ |
| `normal`, stock, 2026-10-27 release | 611 (529–680) | 279 (272–285) | 288 (265–371) | 382 (357–410) |
| `hyperpro`, stock, 2026-10-27 release | 657 (575–731) | 270 (259–294) | 288 (257–339) | 367 (350–389) |

- With H4 and only public components, normal is at or above the speed our private head and private maps had on
  2026-10-27 in all four genres (code editing 778 vs 764 tok/s; those private files are not shipped).
  Hyperpro with H4 is faster than its 2026-10-27 private-head run in all four genres (code editing 927 vs 768 tok/s).
- Between starts, code editing moved by up to 6 %, agent turns by up to 3 % (apart from ‡), prose by up to 14 %.
  ‡ One agent prompt in the second of three hyperpro stock starts thought for all 8,192 tokens without answering,
  at 1,038 tok/s (it answered in the other two); without it the cell is 396.
- Acceptance, commits and notes: [the fork itself (2026-12-01)](docs/updates/2026-11-30.md#the-fork-itself-2026-12-01).
  The 2026-10-27 tables: [2026-10-27 measured results](docs/updates/2026-10-27.md#measured-results).
- 2026-11-08, bundle 2: about +3% in one measurement window (431.0 → 443.6 tok/s, +2.91%),
  measured with a private MTP head, so absolute tok/s differ from the table; see [measurements and limitations](docs/bundle2-measurements.md).
- Older numbers: the historical September and 2026-10-02 work took single-request (batch size 1) decoding
  from about **130–210 tokens/s** to **about 260–670 tokens/s**, depending on the kind of text being
  generated; see [2026-09](docs/updates/2026-09.md) and [2026-10-02](docs/updates/2026-10-02.md).

## Before you use it

1. **GPU and model.** An RTX PRO 6000 Blackwell (96 GB). Other sm120 cards are untested.
   Weights are not included. Normal uses RadixArk/Qwen3.8-Flash-Next-NVFP4; hyper pro uses a local
   ThinkingCap overlay on that model.
2. **Host RAM.** About 100 GiB for the server process with the defaults (measured peak 100.5 GiB).
   Set `FLASH_NEXT_HICACHE_GB` lower to reduce the pool. A lower-memory setting is in
   [Requirements and how to run](docs/updates/2026-10-27.md#requirements-and-how-to-run).
3. **VRAM.** Up to 4 concurrent requests, 262,144-token context each, with 7 GB of VRAM left for the
   display (`DISPLAY_RESERVE_GB=7`). The opt-in expert tier lowers VRAM (see Editions and options).
4. **The first start compiles kernels with nvcc.** On the machine used by aiueo52 and contributors:
   the first start of a fresh `3affa62` install took 25.3 min (2026-12-01, `MAX_JOBS=2` on 12 CPUs; an earlier build
   took about 47 min), peak RAM about 20 GiB. You need `nvcc`, a host C++ compiler and `ninja` on `PATH`.
5. **Outputs.** Hyper pro turns OEA on, an approximate MoE path; outputs change slightly.
   Greedy decoding was not bit-reproducible in the historical runs (see Limitations).
6. **Security.** The server binds to 127.0.0.1. Inference endpoints are unauthenticated by default.
   **Do not expose the server to a network without an authenticating proxy.**
   Details: [Server access and redaction](docs/updates/2026-10-27.md#server-access-and-redaction).

## Quick start

Clone the fork's branch, then build and activate a venv following the upstream
[`BUILD.md`](https://github.com/jpezzulli/sglang-rtxpro6000/blob/16e5682aad6e3335f38ec8d5711176278f12a086/BUILD.md)
(Python 3.12, PyTorch 2.13.0+cu130, FlashInfer 0.6.17 and a CUDA 13 toolkit with `nvcc`).
Only that venv plus `serve-fast.sh` is tested; **installing this branch with pip (for example `pip install ./python`) is not tested or supported**.

```bash
git clone --branch flash-next-fast https://github.com/aiueo52/sglang-rtxpro6000.git
cd sglang-rtxpro6000
# Build and activate the venv from the upstream BUILD.md before continuing.
python3 -m pip install flashinfer-python==0.6.17 ninja
python3 tools/assemble_flashinfer.py
export TARGET_MODEL=/path/to/Qwen3.8-Flash-Next-NVFP4   # hyper pro: the model-overlay-orig directory
CONC=4 FLASH_NEXT_EDITION=normal bash serve-fast.sh wa  # FLASH_NEXT_EDITION=hyperpro for hyper pro
```

The server serves the OpenAI-compatible API under `/v1` on `PORT` (default `8001`) with the model
name `flash-next`. All steps and settings: [Requirements and how to run](docs/updates/2026-10-27.md#requirements-and-how-to-run)
and the [fork README](https://github.com/aiueo52/sglang-rtxpro6000/blob/7fc255d6592021900e0b0f6aec18b5ee54cc70f8/README.md).

Optional: to use the public H4 head, make a model folder with it and point `TARGET_MODEL` there; nothing
else changes. Steps: [Using it with the fork](docs/updates/2026-11-30.md#using-it-with-the-fork).

## Editions and options

| name | what it does | details |
|---|---|---|
| `normal` edition (default) | Qwen3.8-Flash-Next NVFP4 | [2026-10-27](docs/updates/2026-10-27.md) |
| `hyperpro` edition | ThinkingCap (Qwen3.8-Flash-Next NVFP4); OEA on | [Live OEA control](docs/updates/2026-10-27.md#live-oea-control-hyperpro) |
| `CONC=4` (default) / `CONC=8` / `CONC=1` | `CONC=8` uses `adaptive/w16_c8.json`; `CONC=1` is not a one-request admission limit; `CONC=6` is unvalidated | [Concurrency](docs/updates/2026-10-27.md#concurrency-and-adaptive-settings) |
| `EXPERT_TIER_K=<K>` (opt-in) | keeps K routed experts per MoE layer in VRAM; off by default; refused when FlashInfer-VT carries the H40 patch of 2026-11-08 (rebuild without it first) | [Expert tier](docs/updates/2026-10-27.md#optional-expert-tier-lower-vram) |
| `HB_BUNDLE2=1` (fork default) | supplies the H35a and H38 flags for the measured `wa` configuration | [2026-11-08](docs/updates/2026-11-08.md) |
| `SGLANG_QSA_RELATIVE_PREFILL=1` (opt-in, experimental) | request-relative QSA prefill for contexts well above 100,000 tokens; off by default, not bit-exact | [2026-11-12](docs/updates/2026-11-12.md) |
| public MTP head H4 (optional) | replaces the checkpoint's draft head; changes the speed, not the answers | [2026-11-30](docs/updates/2026-11-30.md#using-it-with-the-fork) |
| H4 draft-loop trims (fork default since 2026-11-30) | trims 1–4 are built in and on (`HBMTP_PB_TRIMn=0` turns one off); trim 5 stays off; same output; step time −0.46 to −0.63 % in the patch measurement, throughput change within noise | [fork `h4-trims/README.md`](https://github.com/aiueo52/sglang-rtxpro6000/blob/b4dab6f5cf14237f975c047dad8df70eddc98ee4/h4-trims/README.md) |
| `wa` profile | adaptive draft width | [How it works](docs/how-it-works.md) |
| `w4` / `w16` profiles | draft width 4 / draft width 16 (historical September tables) | [2026-09](docs/updates/2026-09.md) |

## How it works (short version)

At batch size 1, every decode step is a long chain of small GPU kernels that mostly stream weights
from DRAM. Speed comes from two multipliers: **tokens accepted per step** (speculative decoding) and
**step time**. The undated items describe the historical September and 2026-10-02 configurations.

- **Wider, cheaper speculation:** a reduced draft vocabulary (token map), wider draft widths,
  an adaptive width policy (`wa`) and a fine-tuned MTP head.
- **Dense weights as FP8** through a custom Triton W8A16 GEMV.
- **Fewer, cheaper kernels:** fused KV-FP8 store, hyper-connection mix, fused norms and more.
- **MoE glue inside FlashInfer:** six csrc patches to the CUTLASS fused-MoE path.
- **Singleton-route pruning:** changes the model's computation; set `PRUNE_TAU=0` to turn it off.
- **2026-10-02:** fixed-cost cuts, sampling fidelity fixes, rejection sampling, opt-in 524,288-token context.
- **2026-10-27:** up to 4 concurrent requests, a hierarchical prefix cache in host RAM, and MTP
  speculative decoding with an adaptive draft length.
- **2026-11-30:** a public MTP head (H4). Faster start-up from direct and bulk weight reads, host-memory pinning
  on worker threads and the NVFP4 scale swizzle on the GPU (in the public fork since 2026-11-30).

Full text: [`docs/how-it-works.md`](docs/how-it-works.md). Evidence per item:
[`docs/optimizations.md`](docs/optimizations.md). Bandwidth floor: [`docs/roofline.md`](docs/roofline.md).

## What did not work

Rejected experiments are as useful as the adopted ones. Examples: dense FP8 via CUTLASS W8A8 GEMM,
n-gram drafting, NVFP4 dense GEMVs, a persistent megakernel and L2-cache prefetch.
Summary table: [`docs/what-did-not-work.md`](docs/what-did-not-work.md); all numbers: [`docs/rejected.md`](docs/rejected.md).
Latest: a training-free skip of eight layers made decoding faster but lost accuracy (GSM8K 108 → 81 of 200),
so we removed it on 2026-11-30 ([details](docs/updates/2026-11-30.md#rejected-training-free-layer-skip)).

## Reproduce

For the public fork (the 2026-10-27 release and later changes), use the Quick start above. The following recipe rebuilds the historical 2026-10-02
configuration; see [`docs/reproduce.md`](docs/reproduce.md). In short: clone the base fork, `patches/sglang/apply.sh`,
build its venv, `patches/flashinfer/apply.sh`, download the NVFP4 checkpoint, use the public token map
`tokenmaps/public/public_49152.pt` or build your own (`tokenmaps/`), then `SGLANG_DIR=… TOKEN_MAP=… launch/serve-fast.sh wa` and measure with `bench/`
(`fnbench`).

## Limitations and measurement noise

Full list (historical September and 2026-10-02 configurations): [`docs/limitations.md`](docs/limitations.md).

- **Private components.** Our fine-tuned MTP heads (trained on private data) and private token maps are not published.
  The public components were slower in the measured runs (numbers in the updates).
  A public-data head, [H4](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-MTP-H4), comes within about −4 % to +3 % of our private head
  ([2026-11-30](docs/updates/2026-11-30.md#public-mtp-head-h4)).
- **Production build vs fork.** The 2026-11-30 start-up, speed and accuracy numbers come from our local tree on top of
  the fork. Its start-up and decode changes went into the public fork on 2026-11-30, except tactic rows (tied to our
  machine's FlashInfer build). The fork itself, measured on 2026-12-01, is within about 2 % of our build at c=1 and 4 concurrent;
  its 32k prefill is 4 % lower in the normal edition, where tactic rows matter.
- **Workloads are narrow.** Thinking is on, so most counted tokens are reasoning text.
- **Noise.** The GPU also drives a 4K 160 Hz desktop. Comparisons were made within one session.
- **Greedy is not bit-reproducible:** atomic adds make outputs and acceptance vary run to run.
- **The pruning changes the model.** "No significant difference" is not non-inferiority.

## Documentation map

| I want to | read |
|---|---|
| run the public fork | [Quick start](#quick-start), [Requirements and how to run](docs/updates/2026-10-27.md#requirements-and-how-to-run), [fork README](https://github.com/aiueo52/sglang-rtxpro6000/blob/7fc255d6592021900e0b0f6aec18b5ee54cc70f8/README.md) |
| see the latest results | [2026-11-30](docs/updates/2026-11-30.md); per-genre table: [public fork, 2026-12-01](#per-genre-table-public-fork-2026-12-01) |
| rebuild the historical 2026-10-02 stack | [`docs/reproduce.md`](docs/reproduce.md) |
| know what each optimisation does | [`docs/optimizations.md`](docs/optimizations.md), [`docs/how-it-works.md`](docs/how-it-works.md) |
| see what failed | [`docs/rejected.md`](docs/rejected.md), [`docs/what-did-not-work.md`](docs/what-did-not-work.md) |
| understand the speed limit | [`docs/roofline.md`](docs/roofline.md) |
| check how numbers were measured | [`docs/measurement.md`](docs/measurement.md), [`docs/limitations.md`](docs/limitations.md) |
| build my own token map | [`tokenmaps/README.md`](tokenmaps/README.md) |
| use a public MTP head | [H4 on Hugging Face](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-MTP-H4), [how to use it with the fork](docs/updates/2026-11-30.md#using-it-with-the-fork) |
| train my own MTP head | [`docs/train-your-own-mtp-head.md`](docs/train-your-own-mtp-head.md), [`docs/public-data-mtp-head.md`](docs/public-data-mtp-head.md) |
| read the dated history | [`docs/timeline.md`](docs/timeline.md), [`docs/lab-notes/`](docs/lab-notes/) |
| find a file in this repository | [`docs/repository-layout.md`](docs/repository-layout.md) |
| see every docs page | [`docs/README.md`](docs/README.md) |

## Updates

| date | what changed | full section |
|---|---|---|
| 2026-11-30 (latest) | public MTP head H4 on Hugging Face; production-build start-up about 170 s → 34–37 s (start-up and decode changes in the public fork since 2026-11-30); new speed and accuracy runs; rejected layer skip | [2026-11-30](docs/updates/2026-11-30.md) |
| 2026-11-27 | five opt-in trims for the H4 draft loop in the fork (`h4-trims/`), off by default | [fork `h4-trims/README.md`](https://github.com/aiueo52/sglang-rtxpro6000/blob/27c312ce9ce8d051e07689e96afe9f4a23d7c324/h4-trims/README.md) |
| 2026-11-12 | experimental QSA relative prefill setting in the fork, off by default | [2026-11-12](docs/updates/2026-11-12.md) |
| <a id="2026-11-08-bundle-2-preparation"></a>2026-11-08 | bundle 2 preparation: H35a and H38 launcher defaults, H40 FlashInfer patch | [2026-11-08](docs/updates/2026-11-08.md) |
| <a id="2026-10-27-update"></a>2026-10-27 | fork release (the last full release): up to 4 concurrent requests, normal and hyperpro editions, optional expert tier | [2026-10-27](docs/updates/2026-10-27.md) |
| <a id="2026-10-update"></a>2026-10-02 | fixed-cost cuts, sampling fixes, rejection sampling, 524,288-token context | [2026-10-02](docs/updates/2026-10-02.md) |
| 2026-09 | September study: `w4` / `w16` / `wa` profiles, headline and final tables | [2026-09](docs/updates/2026-09.md) |

## Repository layout

What each top-level directory holds (patches, launchers, results, bench, kernels, token maps, MTP training):
[`docs/repository-layout.md`](docs/repository-layout.md).

## Model cards and licenses

Model weights have separate terms from this code. Read the model cards and linked licenses before use:

- [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/tree/de4b8e4d43b917e7706784d8bb445c9af86a3540) (revision `de4b8e4`): the source model. Its LICENSE file is the Qwen Community License 1.0, which sets conditions on some commercial uses.
- [bottlecapai/ThinkingCap-Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/bottlecapai/ThinkingCap-Qwen3.8-Flash-Next-NVFP4/tree/df3922b21fc28a8604cc9b31451495690d155194) (revision `df3922b`): its LICENSE file is the Qwen Community License 1.0, which sets conditions on some commercial uses.
- [RadixArk/Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/RadixArk/Qwen3.8-Flash-Next-NVFP4/tree/7b719225242aacd3dbd3f9407468c2ee9a9d2594) (revision `7b71922`): its card lists the license as `other` and refers to the source model for terms.
- [aiueo52/Qwen3.8-Flash-Next-MTP-H4](https://huggingface.co/aiueo52/Qwen3.8-Flash-Next-MTP-H4/tree/cbae682eb40e1deac2991fd5691ad2a8835d7d15) (revision `cbae682`): our public MTP head. It is a derivative of Qwen3.8-Flash-Next and is under the Qwen Community License 1.0, not Apache-2.0.

In the fork: the two public maps and their two `.sources.json` files are offered under **CC BY-SA 4.0, not Apache-2.0**; see the attributions and source-use caveats in the fork's `THIRD_PARTY_NOTICES.md`.

- Removed for licensing reasons: the MUSA `fused_add_rms_norm_kernel.mu` and the Hunyuan3D `rasterizer.cpp`, `rasterizer_gpu.cu`, `rasterizer.h` and `mesh_processor.cpp`. The MUSA fused-add-RMSNorm kernel and Hunyuan3D rasterizer/mesh extensions are therefore unavailable in this release.

## Licence and credits

Apache License 2.0 (`LICENSE`), matching SGLang and FlashInfer; see `NOTICE` for the upstream
projects whose code the patches modify. A few patch hunks touch files derived from
flash-linear-attention (MIT) and causal-conv1d (BSD-3-Clause); those keep their own licences
(texts in `licenses/`, file list in `NOTICE`). The two public token maps (`tokenmaps/public/public_49152.pt`,
`tokenmaps/public/public_32768.pt` and their two source records) are derived from public datasets including
Wikipedia and are offered under CC BY-SA 4.0
with the attributions in `NOTICE`. No model weights are included. Qwen3.8-Flash-Next is under the Qwen Community License 1.0 (https://huggingface.co/Qwen/Qwen3.8-Flash-Next/raw/main/LICENSE), not Apache-2.0; this repo contains no model files. Much of the implementation
and measurement work was done with AI coding assistants under the author's direction; all numbers
come from the author's machine.
