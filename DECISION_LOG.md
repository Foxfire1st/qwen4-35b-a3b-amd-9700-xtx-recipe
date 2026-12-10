# Decision Log — RX 7900 XTX (`gfx1100`) Strata Engine Recipe

Chronological, append-only architectural, kernel, numerical-verification, and benchmark-methodology log for this repository. Superseded or falsified experiments stay visible with explicit pointers so future contributors do not repeat dead ends.

---

## Log Entries

### `ER-001` — `2026-12-05` — Baseline Evaluation & Toolchain Gate (ROCm 6.4 Rejected -> AMD TheRock `10.2.0`)
- **Status:** Active foundation
- **Context:** Initial `Qwen4-35B-A3B-UD-IQ3_XXS` runs on stock `Niko1221/Strata` (`v0.2.26`/`v0.2.27`) on Windows 11 + AMD Radeon RX 7900 XTX (`24 GiB GDDR6`, `gfx1100`) achieved `120.8 / 109.1 tok/s` raw `nospec` decode, `151.6 tok/s` `cur_mean` MTP decode, `2,260–2,504 tok/s` prefill, and `2,189 MiB` startup free VRAM (with `~170–182 tok/s` pure decode in separate internal multi-turn sessions).
- **Finding:** Building custom Wave32 HIP kernels with ROCm 6.4 (LLVM 20.0.0) triggered silent `permlanex16` codegen corruption on `gfx1100`.
- **Decision:** Ban ROCm 6.4 / LLVM 20.0.0; pin builds to AMD TheRock Windows nightlies **`rocm 10.2.0a20260930`** (`clang++` LLVM 22+) against stock Adrenalin Windows CLR (`C:\WINDOWS\SYSTEM32\amdhip64_7.dll`, zero System32 or registry edits).

### `ER-002` — `2026-12-06` — Wave32 RDNA 3 Core Kernels (`Patches 0001–0008`)
- **Status:** Active (with `Q80_WMMA` later flipped OFF in `ER-011`)
- **Decision:** Implemented and bit-exact verified on `gfx1100`:
  - `0001`: `STRATA_Q4_OPT` fused `256x8` MoE router & plan.
  - `0002`: `small_mmvq` coalesced path for `T <= 8` (and split-K fix for `rdna_q80_wmma`).
  - `0003` & `0008`: Exact-FP32 2-kernel RDNA 3 Hyper-Connection `Q8_0` (`272`-WG aligned-4 `u32` `RPW=4` `gr_down` + `tsum q32` `gr_up`) + GDN `out_norm` `T`-invariance fix.
  - `0004`: Lossless draft-only MTP sliding window (`W = 4096`, `128` sinks).
  - `0005`: Wave32 RDNA 3 QSA INT8 v3 attention default; dropped `STRATA_ATTN_LANECELL=1` (cut `24K` `T=8` QSA attention from `3.253 ms` -> `1.210 ms`).
  - `0006`: `q4_lite` (`2048/512`) MoE `sub16` fused gate/up + `sub8` down kernels.
  - `0007`: GDN 2D-grid `a/b`, fused `conv+a/b`, split recurrence, 128-thread `out_norm`, `fuse_hits`.

### `ER-003` — `2026-12-07` — MIT JSON-Escape Copy Speculation (`Patch 0009`) & Drafter Plumbing (`0010–0011`)
- **Status:** Active (`STRATA_JSON_COPY=1` default ON; `LOOKCONF`, `COPY_RESUME`, `DFlash 2` default OFF)
- **Decision:**
  - Ported `JsonCopyDrafter` and `LookConf` from `JakeATX/llamAmpere` (`v0.8.1`, commit `56cec26e`, MIT License) with verbatim `THIRD_PARTY_MIT_LLAMAMPERE.md` attribution, plus `DeferMtpGuard`.
  - Added opt-in 3/48 edit-break Copy-Resume cursor (`0010`, default OFF) and opt-in DFlash 2 `N=2048` causal drafter hooks (`0011`, default OFF).
- **Negative results logged:** `TreeWY` tree speculation exploded 256-expert MoE routing fan-out; `SAM` and `HybridSpec` produced net neutral/negative E2E gains and were rejected.

### `ER-004` — `2026-12-07` — Prefill & Verify Fusion Bundle + Public 75-Row hipBLASLt Table (`Patches 0012–0014`)
- **Status:** Active (`STRATA_PF_W16_CACHE_MIB` kept default OFF)
- **Decision:**
  - `0012–0013`: Zero-doorbell sync, `kVerifyMaxT` window fill guarded by `lookup_max_t`, GDN `qkv+z` fusion, Wave32 `vhead_bitplane`, opt-in `STRATA_PF_W16_CACHE_MIB`.
  - `0014`: Split-graph verify launch (`k=2/4/8`), QSA `wk+wv` and `idx_k+idx_q` pair fusions, and `STRATA_PF_EXPERT_BATCH` grouped `IQ3_XXS`/`IQ3_S` prefill.
  - Tuned and froze the public bit-exact **`75`-row `gfx1100` hipBLASLt tuning table** (`tuning/gfx1100-hipblaslt-100500-qwen4-2048-75row.txt`, SHA-256 `569f52ba...`), lifting `pp18k–pp45k` prefill past `3.7–3.9K tok/s` when paired with `--prefill 8192`.

### `ER-005` — `2026-12-07` — Multi-Slot Plumbing & `STRATA_OUT_QUANT_FUSE=1` (`Patches 0015–0016`)
- **Status:** `STRATA_OUT_QUANT_FUSE=1` active default; multi-slot flags strictly opt-in experimental
- **Decision:** Landed `STRATA_OUT_QUANT_FUSE=1` (40× GDN+QSA -> `q8_1` fusion, bit-exact win) alongside opt-in multi-slot scheduling (`STRATA_BATCH_DF2_MAX_T=16`, `STRATA_BATCH_DRAFT_BUCKETS=1|2`, `STRATA_IDLE_PREFILL_BORROW=1`). Multi-slot remains experimental and excluded from headline public claims (see `ER-010`).

### `ER-006` — `2026-12-08` — HIP Slab Arena & App-Local CLR Falsification (`Patch 0017`, `667ede1`)
- **Status:** `STRATA_HIP_SLAB_ARENA=1` active default; `STRATA_APPLOCAL_HIP=0` permanently default OFF
- **Win:** `STRATA_HIP_SLAB_ARENA=1` packed 496 dense tensors (`1,612.3 MiB`) into a single HIP slab (`0` individual allocations), saving **`~462 MiB`** of standalone WDDM overhead. Combined with removing `Q8_PACKED`/`Q6_PACKED`/`EXPDEC` (`~1.1 GiB`) and keeping `W16=0`, total free VRAM vs Stock `0.2.26` rose by **`+1.6–1.8 GiB`** (`3,786–4,053 MiB` free out of `24 GiB` with `10,240/10,240` resident experts, `0` evictions, `0` TDRs).
- **Falsification:** Testing an app-local ROCm `#17666` CLR overlap DLL showed no clean E2E speedup on Windows WDDM and carried extra runtime fragility. Kept strictly opt-in OFF; stay on stock Windows Adrenalin CLR.

### `ER-007` — `2026-12-09` — Measure-Before-Code HIP Verify-Kernel Profile (`Iter 13a`)
- **Status:** Completed & archived ([`reports/archive/20261209_HIP_VERIFY_KERNEL_PROFILE_GFX1100.md`](reports/archive/20261209_HIP_VERIFY_KERNEL_PROFILE_GFX1100.md))
- **Finding:** Profiling every verify stage across `T = 1, 2, 3, 4, 6, 8, 10, 12, 16` exposed a **`+4.11 ms` (`20K`) / `+3.86 ms` (`2K`) `T = 8 -> 10` cliff** caused by `+439` extra kernel launches per round across HC, LM Head (`Q6_K`), `Q8_0`/`BF16` projections, and QSA multi-query/union dispatch, plus under-occupied router/GDN launches at `T = 3..8`.

### `ER-008` — `2026-12-09` — Bit-Exact RDNA 3 Verify Kernels & `T = 9..16` Cliff Reduction (`Patch 0018`, `05c23ae`)
- **Status:** Active & bit-exact verified (`3/3` Peer Review PASS)
- **Decision:** Landed bit-exact `256`-WG router, GDN split `T >= 8`, and `T = 9..16` wide kernels (`STRATA_Q80_WIDE16`, wide `Q6_K`, unchunked LM Head, `BF16` aux/pair, QSA `MQ=16`), cutting **`-191` net / `-221` cliff launches/round** out of the `+439`-node `T=8->10` cliff with `bit_diff = 0` across `T = 1..16` and `0` register spills. (Hot-L3 2-slice HC beat 1-pass `wide16` HC and was kept.)

### `ER-009` — `2026-12-09` — Opt-In INT8 / WMMA Evaluation & Honest Solo Ceiling (`Patch 0019`, `d20a930`)
- **Status:** HC `gr_up` N-split (`T <= 2`) active bit-exact; `STRATA_RDNA_Q6K_WMMA` strictly opt-in OFF; `HC INT8` & Persistent-group MoE `sgrid` reuse (Item 3d) rejected (`3/3` Peer Review PASS)
- **Findings:**
  - `HC INT8` collapsed logits (`KL = 8.0–17.7`) -> **rejected**.
  - **Persistent-group MoE `sgrid` reuse (Item 3d)** passed `bit_diff = 0` & `priv = 0`, but regressed Solo MTP `T4..T16` by **`+0.03..+0.57 ms`** due to static `g += gridDim.y` tail-wave imbalance on skewed MoE groups -> **reverted**.
  - `Q6_K` LM Head Wave32 WMMA (`T >= 10`) achieved `KL = 8.81e-12` -> landed strictly opt-in (`default OFF`).
  - **Honest conclusion:** Per-round verify improvements yielded no measurable solo E2E breakout above `~245–255 tok/s`; the `300+ tok/s` sustained solo target was explicitly recorded as **not reached**.

### `ER-010` — `2026-12-09` — Forensic Audit of `"121 decode"` & Multi-Slot Parser Bug
- **Status:** Completed & formally errata'd (`ER-011`)
- **Trigger:** Developer challenged an apparent `121 tok/s` decode figure.
- **Forensic root cause:**
  1. `121.3 tok/s` was **multi-slot (`concurrency=3`) per-slot mean decode** (`89,840 tok / 740.5 s` summed per-slot decode time), NOT solo decode (`244–252 tok/s` solo MTP; `146–151 tok/s` raw `nospec`).
  2. The prior multi-slot log parser had `batch_log_lines = 0`, silently dropping batched slot lines and reporting inflated `agg_dec` (`244.8 tok/s`) instead of true interval-union aggregate (`219.6 tok/s`) and per-slot mean (`121.3 tok/s`).
  3. Auditing bare-CLI C++ defaults also exposed two real engine defects: `STRATA_RDNA_Q80_WMMA` was still default-ON at `T >= 9` (`max_kl = 0.118`), and `gfx11_discrete_exact_env()` still turned on 4 banned flags (`Q8_PACKED`, `Q6_PACKED`, `EXPDEC`, `GDN_SPLIT`) while leaving 12 proven bit-exact wins (`SLAB_ARENA`, `DF_PLE`, `QDEDUP`, etc.) default-OFF (`-1.45 GiB` wasted VRAM bare).

### `ER-011` — `2026-12-09` — Bare-CLI Default Cleanup, Zero-Spill HSACO Proof & `--prefill 8192` Lock (`Patch 0020`, `900c694`)
- **Status:** **FROZEN ENGINE BASELINE (`3/3` Peer Review UNANIMOUS PASS)**
- **Decision:**
  - Strictly path-scoped `4`-file C++ fix (`+59 / -16` lines, zero new kernels): flipped `STRATA_RDNA_Q80_WMMA` and `STRATA_LOOKCONF` to default OFF, removed 4 banned flags, promoted 12 bit-exact wins via `set_if_unset`, updated `gfx11_extra_test`.
  - Fixed Windows COFF `.cu.obj` HSACO extraction in `verify_hsaco_spills.py`, verifying **`rc = 0`, `52 / 52` kernels `private_segment_fixed_size == 0`**.
  - Verified **`bit_diff = 0`, `max_abs = 0.0`** across `36.3M` floats (BARE `0`-env) and `35.3M` floats (`1`-env `LT75` vs full pinned `d20a930` AND vs `667ede1`), plus `5/5` `T`-invariance.
  - Verified `N = 3` interleaved `A-B-C` + paired `pf8192` vs `pf4096` (`0` evictions, `0` TDRs): `1`-env `LT75` + `--prefill 8192` achieves `3,534–3,930 tok/s` prefill at **`0 MiB` VRAM penalty** (`4,053 MiB` min free VRAM) and `-13.7%` Long-form anchors A/B wall time.
  - Published explicit 3-item errata for `ITER13B2` and froze the engine to package this public recipe repository.

### `ER-012` — `2026-12-09` — High-Context (`128K` / `256K` / `512K` Tiered DDR4) & Multi-Session Concurrency Matrix (`N = 1, 2, 4, 8`)
- **Status:** Completed & documented ([`docs/HIGH_CONTEXT_AND_CONCURRENCY.md`](docs/HIGH_CONTEXT_AND_CONCURRENCY.md), [`runs/20261209_highctx_and_multislot/`](runs/20261209_highctx_and_multislot/)) — zero C++ or patch changes
- **Findings (frozen binary `036ebe5a...`, `1`-env `LT75`, `--prefill 8192`, Apache-2.0 MTP, `10,240/10,240` experts, `96 GiB DDR4` host RAM, `+15%` PL, `0` expert evictions, `0` TDRs):**
  - **Solo high-context scaling:** Full `128K` (`2,541 MiB` free) and full **`256K`** (`262,144` KV resident, `1,149 MiB` free; `255.5K` cold coding @ `2,850.5 tok/s` prefill / `152.3 tok/s` decode) fit **100% in VRAM**. **`512K` tiered** (`--kv-resident 131072` + DDR4 RAM) ran `404.7K` (`2,571.9` pp / `129.8` dec) and `506.0K` (`2,417.4` pp / `127.4` dec, `1,884 MiB` free VRAM, `68.15 GiB` DDR4 RAM).
  - **Realistic 6-turn `128K` coding + `pytest`/`ruff` loop (`45.7K → 91.3K`):** `54,859` tokens in `303.7 s`, `86.2%` warm KV hit (`1.6–3.7 s` TTFT), **`218.9 tok/s` overall pure decode** (`252–263 tok/s` code turns, `229.3 tok/s` at `91.3K`), **`180.6 tok/s` true E2E**, `0` `ruff` errors, `130/130` existing + `17/21` new tests (`0` production bugs).
  - **All-VRAM multi-slot ceilings & WDDM finding:** `N=2` `80K/slot` (`160K`, `963 MiB` start free), `N=4` `48K/slot` all-VRAM (`192K`, `796 MiB` start free) / **`32K/slot` tiered sweet spot** (`1,237–1,684 MiB` free, avoiding Windows WDDM prefill throttling to `885 tok/s` seen when pushing tiered `N=4` to `kv=49,152` near the `~20.3 GiB` dedicated cap), and `N=8` `16K/slot` (`8×64K = 512K`, `670 MiB` start free, `2,763.5 tok/s` cold agg prefill).
  - **Honest lockstep concurrent decode verdict:** Under Apache-2.0 `--batch-mtp` (`99.9%` warm KV hit), lockstep aggregate decode runs at **`0.79×–0.85×` of `1×` solo** (`147.8` at `2×` vs `174.7`; `162.0` at `4×` & `152.6` at `8×` vs `193.2`) due to the shared `kVerifyNarrowT = 8` verify window + 256-expert MoE fan-out. **`N = 1` Solo** wins pure GPU throughput & latency; **`N = 4` (`4×64K`, `kv=32768`)** is the practical multi-agent sweet spot for overlapping tool/`pytest`/human think gaps.

### `ER-013` — `2026-12-09` — `GSQ-RCO IQ3_XXS` Unlock, RDNA 3 Kernels & Dec-7 `Q4_0` MTP Repack (`Patches 0021–0022`)
- **Status:** **ACTIVE `main` ENGINE (`3/3` Peer Review UNANIMOUS PASS; verified upstream `v0.2.27` `git am 0001..0022` -> tree `50482153...`)**
- **Motivation:** `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` (`IQ3_XXS`, Apache-2.0, `3.25 bpw`) reduces routed expert weights from `13.20 GiB` to `11.28 GiB` (`-14.5%`) and dense slab from `1.61 GiB` to `1.26 GiB`, freeing **`~2.3 GiB`** of additional VRAM on a 24 GiB RX 7900 XTX — enough to unlock `448K` all-VRAM solo, `2×128K` all-VRAM, and `4×64K` all-VRAM (eliminating the Windows WDDM tiering cliff!).
- **Patches landed:**
  - **`0021` (`gguf_reader.hpp`, `iq_kernels.cu`, `+14/-7`):** Unlocked `IQ2_XXS (16)`, `IQ2_XS (17)`, `IQ2_S (22)` MoE down-projection dispatch (`STRATA_D_FMTS`), added `IQ1_M (29)` display naming, and replaced 3 silent switch default paths with fail-closed `fprintf + abort()`.
  - **`0022` (`rdna_mmvq.cu`, `native_mmvq.cu`, `iq_kernels.cu`, `+84/-16` + comment fix):**
    - Extended bit-exact `native_mmvq_pair2` to `IQ4_XS (23)` at `T >= 1` (`10/30` GDN layers) and `Q4_K`/`Q5_K (12/13)` strictly at **`T >= 4`** (`30/30` GDN layers; `STRATA_RDNA_KQ_ALL=1` at `T < 4` was tested and rejected after regressing `-0.2%..-5.5%` and flipping output SHA).
    - Added bit-exact 1-pass `STRATA_KQ_WIDE16` (`NC = 9..16`, `UNR = 1` for `NC > 8`) for `{12, 13, 23}`.
    - Extended Patch `0006` (`STRATA_Q4_MOE_RDNA=1`) to `{16, 17, 22}` (`alignas(16)` `sgrid`, no sign-LUT on `IQ2_*`, `apply_u` guard, atomic `q4m` gating; skipping `IQ1_M`).
- **Verification gates (all passed, `0` evictions, `0` TDRs):**
  - **HSACO `priv=0` (`hsaco_all3_summary.json`, TheRock `10.2.0` `llvm-readelf --notes` across all `1,356` kernels):** `rdna_mmvq.cu.obj` `76/76 priv=0` (`24` new), `native_mmvq.cu.obj` `536/536 priv=0`, `iq_kernels.cu.obj` `12/12` new `priv=0` (only 4 pre-existing untouched symbols spill).
  - **Parity:** Target #1 (`pair2` + `KQ_WIDE16`) **`bit_diff = 0`, `max_abs = 0.0`** (`6.2M` floats); Target #2 (`IQ2_*` MoE) **1-ULP FMA-contraction equivalent** (**per-layer kernel `max_abs <= 2.98e-8`** across 8 real layers, **full-model logit `KL = 5.83e-14`**, `T`-inv `5/5`, top-1 exact `248068`, clean `STRATA_Q4_MOE_RDNA=0` fallback); **Unsloth `UD-IQ3_XXS` zero-regression: `bit_diff = 0`, `max_abs = 0.0`** across `T = 1..16` (`19` records) + `p18k = a1b3dfaa02f6` exact.
- **Strict attribution separation & honest trade-offs (`~370–410 W` sustained / `441–449 W` peak under `+15%` PL):**
  - **Same-head Dec-7 `Q4_0` `p=0.50` comparison (GSQ vs Unsloth):** **`+7.1%` `cur_mean`** (`257.4` vs `240.4 tok/s`), **`-9.7%` `p18k`** (`396.4` vs `439.2 tok/s`, Unsloth faster on `p18k` & `pp45k` `3,949.5 vs 3,846.1`), plus **`~2.3 GiB`** extra free VRAM.
  - **Patch `0022` C++ alone (Dec-5 `p=0.35`, `N=3`):** `+1.9% cur_mean` (`238.3 -> 242.9`, `p2 +7.3%`), `+3.0% p18k` (`335.4 -> 345.6`), `T=10 -5.4%` (`-1.07 ms`), `T=16 -2.5%` (`-0.60 ms`), `nospec` flat (`153.8/148.8 -> 154.1/148.1`).
  - **Disclosed `tg128` regression (`-12.5%`, `259.4 [239.5..263.2] -> 226.9 [223.2..235.7]` on Dec-5 `p=0.35`):** Tracks acceptance-length shift (`2.51 -> 2.25 tok/rd`, `-10.4%`) on the short 128-token prompt after Target #2's 1-ULP trajectory shift, plus `10/30` vs `30/30` GDN fusion below `T = 4`.
  - **Dec-7 `Q4_0` repack (`scripts/repack_mtp_q4_0.py`, zero C++):** Lifted `cur_mean` `+5.9%` on GSQ-RCO (`242.9 -> 257.4`) and `+8.6%` on Unsloth (`221.4 -> 240.4`, `p18k 381.9 -> 439.2`).

### `ER-014` — `2026-12-09` — Promotion Gate Verification (`22K` Raw-Text PPL + Out-of-Sample `--spec-min-p`) & `main` Promotion
- **Status:** Completed — `GSQ-RCO IQ3_XXS` promoted to `main`; Unsloth `UD-IQ3_XXS` preserved cleanly on dedicated branch `unsloth-ud-iq3-xxs` (`16d29e1`)
- **Check 1 — `22,000`-token Varied Raw-Text PPL (`runs/20261209_gsq_rco_stage2b/raw_text_ppl_2k6_and_22k.json`):**
  - Scored on Stage 2B binary (`59a18d12...`) via raw `GEN 1 <ids>` + `STRATA_LOGPOS` (ZERO chat template, `parse_special=False`, `special_token_hits=0`, `bos_prepended=False`, zero repeats, genuine Markdown prose + Python + C++/HIP code; completely voiding an earlier chat-wrapped PPL artifact).
  - **`22,000` tokens:** GSQ-RCO `mean_nll = 1.12026` (**`PPL = 3.0656`**, `median_nll = 0.06879`, `top1 = 72.92%`) vs Unsloth `mean_nll = 1.11175` (**`PPL = 3.0397`**, `median_nll = 0.07174`, `top1 = 72.97%`). Per-token `gsq - unsloth`: `mean = +0.008513 nats` (**`+0.85%` mean PPL**), **`median = -0.000026 nats`** (`55.59%` lower NLL on GSQ-RCO), `p05 = -0.3988`, `p25 = -0.0152`, `p75 = +0.0130`, `p95 = +0.4433`, `p99 = +1.1781`.
  - **`2,599` tokens (Step B0):** GSQ-RCO `8.0300` vs Unsloth `7.7887` (`+3.1%` mean PPL, `median = -0.000081`, `55.52%` lower, `p95 = +0.814`, `p99 = +1.746`).
  - **Honest verdict:** Heavy-tail trade (`+0.85%` to `+3.1%` mean PPL from `p95/p99` outliers, slightly better median token) in exchange for `-14.5%` expert bytes and `+2.3 GiB` free VRAM. *(Corpus caveat: the 22K corpus consists of 9 files from this repo across 3 domains, including 3 Stage 2B target files — a clean same-token A/B rather than a general benchmark; the `+0.85%` vs `+3.1%` contraction reflects corpus predictability [`median_nll 0.069` vs `0.614`], not a model change.)*
- **Check 2 — Out-of-Sample 4-Turn Coding (`27.9K -> 76.9K` ctx) `--spec-min-p 0.50` vs `0.35` (`runs/20261209_gsq_rco_stage2b/mtp_repack_and_oos_spec_min_p.json`):**
  - On a held-out 4-turn coding/codebase review session NOT in the sweep (`0` evictions, `0` TDRs):
    - **Equal-settings GSQ vs Unsloth (`p=0.50`, identical Dec-7 `Q4_0` head):** Unsloth **`221.3 tok/s`** vs GSQ-RCO **`215.7 tok/s`** (**`-2.5%` for GSQ-RCO**, reversing the in-sample `+7.1%` lead — decode speed lead is workload-dependent; GSQ-RCO's firm advantages are `~2.3 GiB` extra free VRAM and `448K` / `4×64K` all-VRAM reach).
    - **Per-pack `p=0.50` vs `0.35`:** **Unsloth** (`3,035 MiB` free at `kv=64K`) produced byte-identical output streams on all 4 turns and won `4/4` turns (**`+2.5%`**, `221.3 vs 215.8 tok/s`); **GSQ-RCO** (`8,103 MiB` free at `kv=98K`) produced different output streams across all 4 turns (`215.7 vs 216.3 tok/s`, `p=0.50` won `1/4` turns — not strictly like-for-like).
  - **Decision:** State `--spec-min-p` per pack: **`0.50`** for Unsloth (`4/4` OOS win, byte-identical outputs), and **`0.50` (structured prompts) / `0.35` (free-form coding)** for GSQ-RCO.

### `ER-015` — `2026-12-10` — `STRATA_RDNA_KQ_ALL=1` Determinism & FP64 Accuracy Fix for `GSQ-RCO` (`runs/20261210_kq_all_determinism/`)
- **Status:** **ACTIVE `main` CONFIG RECOMMENDATION (`0` C++ patch changes; supersedes prior `KQ_ALL=0` GSQ-RCO configs & anchor `e5d78b0048e2`)**
- **Root Cause Disclosed:** Under `STRATA_RDNA_KQ_ALL=0` (the earlier GSQ-RCO recipe default), greedy multi-turn / multi-call runs produced **run-to-run varying output** whenever speculative verify width crossed `T <= 3` vs `T >= 4`. On `GSQ-RCO IQ3_XXS`, **71 dense `Q4_K`/`Q5_K` tensors** routed `T = 1..3` through `native_mmvq` while `T = 4..16` routed through `rdna_kq_mmvq2`, producing **`max_abs = 1.014399`** full-model logit divergence between `T <= 3` and `T >= 4` on verify `rec[1]` (position 1970). *(Unsloth `UD-IQ3_XXS` has `0` `Q4_K`/`Q5_K` dense tensors and is unaffected.)*
- **Verification Evidence (`runs/20261210_kq_all_determinism/`):**
  1. **Full-logit `T`-invariance (`rec[1]`, `T = 1, 2, 3, 4, 8, 16`, `248,320` floats):** With `STRATA_RDNA_KQ_ALL=1`, **`0 / 248,320` bit diffs (`max_abs = 0.0`)** across all `T = 1..16`, eliminating the `T <= 3` vs `T >= 4` kernel split completely.
  2. **Single-tensor CPU FP64 Reference (exact `q8_1` input):**
     - `blk.0.attn_qkv.weight` (`Q4_K`, `2048 × 8192`): `rdna_T4` `l2_rel = 8.93e-8` (`max_abs = 3.07e-7`) vs `native_T1` `l2_rel = 1.37e-7` (`max_abs = 2.60e-7`).
     - `blk.1.ssm_out.weight` (`Q5_K`, `4096 × 2048`): `rdna_T4` `l2_rel = 1.06e-7` (`max_abs = 1.69e-7`) vs `native_T1` `l2_rel = 1.35e-7` (`max_abs = 2.27e-7`).
     - Zero math bug — `rdna_kq` is slightly closer to CPU FP64 than `native_mmvq`.
  3. **Model-level `22,000`-token raw-text PPL:** **`3.0656`** (`mean_nll = 1.120258`, `top1 = 72.92%`, **`+0.0000` delta** vs `KQ_ALL=0` `3.0656`).
  4. **Clean Cold `N = 3` Interleaved (`--conversation-cache-mib 0`, `reused = 0` asserted on every call, `Dec-7 Q4_0 p=0.50`, `pf8192`, `LT75`, `0` evict / `0` TDR):**
     - `KQ_ALL=1` active: `pp8k..45k = 3,452.6 / 3,678.2 / 3,857.9 / 3,875.0`, `tg128 = 254.0`, `p18k = 379.0` (**`c96f82ad28d0`**, `content = 7bbdc404b6fc`, `len = 255`, `3/3` exact, needle + code exact), `cur_mean = 253.5` (`277.6 / 229.2`), `nospec = 152.2 / 144.7`.
     - `KQ_ALL=0` superseded: `pp8k..45k = 2,959.3 / 3,583.0 / 3,828.5 / 3,864.0`, `tg128 = 230.2`, `p18k = 375.7` (`e5d78b0048e2`, `content = f017e96f0296`, `len = 308`, `3/3` exact), `cur_mean = 260.8` (`295.2 / 226.5`), `nospec = 153.3 / 148.0`.
- **Decision & Honest Framing:** Enable `STRATA_RDNA_KQ_ALL=1` across all GSQ-RCO configs (`configs/profile_gsq_*.json`) and serve scripts (`scripts/serve_*.ps1`) strictly as a **determinism + FP64 accuracy fix** (not a speedup — greedy token trajectories shift to anchor `c96f82ad28d0`, superseding `e5d78b0048e2`). Keep `STRATA_RDNA_KQ_ALL` unset on Unsloth (`unsloth-ud-iq3-xxs`).
