# High-Context (`128K` / `256K` / `448K` All-VRAM / `512K` Tiered DDR4) & Multi-Session Concurrency Guide

Measured on **one AMD Radeon RX 7900 XTX (`24 GiB GDDR6`, `gfx1100`) + `96 GiB DDR4` host RAM** (Windows 11 WDDM, stock Adrenalin CLR, `+15%` AMD Power Limit disclosed: `~370–410 W` sustained / `441–449 W` peak board power during full-boost runs).

- **Primary recipe (`main`):** `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` (`IQ3_XXS`, `3.25 bpw`, `11.28 GiB` experts, `~2.3 GiB` extra free VRAM over Unsloth `UD-IQ3_XXS`) + Dec-7 `Q4_0` MTP (`--spec 7 --spec-min-p 0.50 --lookup-chain 4`) on `Niko1221/Strata @ v0.2.27` + `patches/hip/0001..0022` (tree `50482153...`, binary SHA-256 `59a18d12...`).
- **Archive comparison (`unsloth-ud-iq3-xxs` branch):** Unsloth `UD-IQ3_XXS` (`13.20 GiB` experts) on `patches/hip/0001..0020` (tree `8b1198cf...`, binary SHA-256 `036ebe5a...`; also `bit_diff = 0` compatible with `0001..0022`).
- **Environment:** **1 env var only** (`STRATA_HIPBLASLT_TUNING` pointing to `tuning/gfx1100-hipblaslt-100500-qwen4-2048-75row.txt`).
- **Hard invariants maintained across EVERY run below:** **`10,240 / 10,240` experts GPU-resident**, **`0` GPU expert evictions**, **`0` Windows TDRs**.
- **Raw JSON evidence:**
  - GSQ-RCO `IQ3_XXS` (`Patches 0001..0022`): [`runs/20261209_gsq_rco_stage2b/highctx_and_parallel_matrix.json`](../runs/20261209_gsq_rco_stage2b/highctx_and_parallel_matrix.json)
  - Unsloth `UD-IQ3_XXS` reference (`Patches 0001..0020`): [`runs/20261209_highctx_and_multislot/coding_sim_16k_112k_summary.json`](../runs/20261209_highctx_and_multislot/coding_sim_16k_112k_summary.json) & [`highctx_concurrency_matrix_summary.json`](../runs/20261209_highctx_and_multislot/highctx_concurrency_matrix_summary.json)
- **Prompt provenance note:** The codebase-reading, coding-session, and multi-session document-audit prompts below were drawn from a private Python project not redistributed in this repository; these rows are reference measurements rather than byte-for-byte reproducible from this repo.

---

## 1. Primary Recipe (`GSQ-RCO IQ3_XXS` + Dec-7 `Q4_0` MTP): `256K` / `448K` All-VRAM & `512K` Tiered

Because GSQ-RCO `IQ3_XXS` trims routed expert weights (`11.28` vs `13.20 GiB`) and dense slab (`1.26` vs `1.61 GiB`) by **`~2.3 GiB`** total, one 24 GiB RX 7900 XTX fits **up to `448K` (`458,752` tokens) 100% in VRAM** alongside all `10,240 / 10,240` experts with `1,419 MiB` free VRAM remaining.

### 1.1 Solo High-Context Live Prefill & Decode (`GSQ-RCO IQ3_XXS`)

| Config (`max_ctx / kv_res`) | Live Prompt Tok | Cold Prefill (`tok/s`) | TTFT | Live Decode (`tok/s`) | Min ADL Free VRAM | Peak Host RAM (`DDR4`) | Evict / TDR |
|---|---:|---:|---:|---:|---:|---:|---|
| **`128K` All-VRAM** (`131072 / 131072`, `68K` coding) | `67,722` | `3,714.7` | `18.2 s` | **`295.6`** | **`5,270 MiB`** | `53.83 GiB` | `0 / 0` |
| **`128K` All-VRAM** (`131072 / 131072`, `46K` audit) | `45,664` | `3,727.5` | `12.3 s` | **`272.2`** | **`5,275 MiB`** | `55.00 GiB` | `0 / 0` |
| **`256K` All-VRAM** (`262144 / 262144`) | `234,382` | **`3,569.1`** | `65.7 s` | **`190.5`** (`512` tok) | **`3,620 MiB`** | `53.94 GiB` | `0 / 0` |
| **`448K` All-VRAM (Recommended Safe Max)** (`458752 / 458752`) | **`420,109`** | **`3,288.7`** | `127.7 s` | **`193.6`** (`512` tok) | **`1,419 MiB`** | `54.23 GiB` | **`0 / 0`** |
| **`512K` Tiered** (`524288 / 458752`) | **`477,754`** | **`3,027.5`** | `157.8 s` | **`170.2`** (`256` tok) | **`1,289 MiB`** | `59.49 GiB` | **`0 / 0`** |

> **Why `448K` (`profile_gsq_lt75_448k_vram.json`) is the recommended safe all-VRAM max:** Raw `512K` (`524,288 / 524,288`) all-VRAM leaves only `~160 MiB` free VRAM under Windows WDDM — too razor-thin for desktop compositor headroom. Keep **`--kv-resident 458752`** (`448K` all-VRAM at `1,419 MiB` free, or `--max-context 524288 --kv-resident 458752` for full `512K` at `1,289 MiB` free and `170.2 tok/s`).

### 1.2 Multi-Session Parallel Matrix (`GSQ-RCO IQ3_XXS`, Distinct Zero-Shared-Prefix Prompts, True Warm Turn-2 Lockstep Interval-Union)

After Turn 1 warms all `N` distinct prompts into the conversation cache, Turn 2 launches all `N` follow-up prompts simultaneously (`eff_c = sum(decode_s) / union_decode_s`):

| Case (`Slots × Ctx`, `kv_resident`) | Total Prompt Tok | Cold Agg Prefill (`tok/s`) | Warm `eff_c` | Warm Per-Slot Dec (`tok/s`) | **Warm Lockstep Agg Dec (`tok/s`)** | Warm E2E (`tok/s`) | Scaling vs Named Solo Denom | Min ADL Free VRAM | Peak Host RAM (`DDR4`) |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| **`1×` Solo Coding (`68K`, `128K` VRAM)** | `67,722` | `3,714.7` | `1.00×` | `295.6` | **`295.6`** | `275.0` | `1.00×` (`68K` coding denom) | `5,270 MiB` | `53.83 GiB` |
| **`1×` Solo Audit (`46K`, `128K` VRAM)** | `45,664` | `3,727.5` | `1.00×` | `272.2` | **`272.2`** | `254.3` | `1.00×` (`46K` solo denom) | `5,275 MiB` | `55.00 GiB` |
| **`2 × 128K` Coding — 100% ALL-VRAM (`kv=131,072`)** | `201,327` | `3,051.2` | `1.86×` | `107.1` `[99.9..115.5]` | **`199.8`** | `179.7` | `0.68×` vs `68K` solo (`1.05×` vs `256K` solo) | **`1,989 MiB`** | `60.83 GiB` |
| **`4 × 64K` Audit — 100% ALL-VRAM (`kv=65,536`)** | `190,625` | **`3,422.6`** | `3.65×` | **`72.2`** `[66.5..79.6]` | **`263.9`** | **`248.2`** | **`0.97×` vs `46K` solo** (`1.39×` vs `256K` solo) | **`2,548 MiB`** | `60.06 GiB` |
| `4 × 64K` Audit — Tiered (`kv=32,768`) | `190,627` | `3,366.0` | `3.67×` | `60.0` `[55.2..66.0]` | `220.6` | `210.0` | `0.81×` vs `46K` solo | `4,193 MiB` | `63.55 GiB` |
| **`4 × 128K` Coding — `512K` Tiered (`kv=32,768`)** | `409,739` | **`3,427.3`** | `3.16×` | `49.0` `[39.6..62.3]` | **`155.0`** | `136.1` | `0.52×` vs `68K` solo | **`3,699 MiB`** | `71.80 GiB` |
| **`8 × 64K` Audit — `512K` (`kv=32,768`)** | `368,412` | **`3,324.7`** | `6.81×` | **`30.7`** `[26.8..38.2]` | **`209.2`** | **`202.6`** | **`0.77×` vs `46K` solo** (flat vs Unsloth `0.79×`; **`+37.1%` agg** `209.2 vs 152.6`) | **`2,124 MiB`** | `70.44 GiB` |

- **Key GSQ-RCO multi-session wins over Unsloth:**
  1. **`2 × 128K` (`256K` total)** fits **100% in VRAM** (`1,989 MiB` free) — Unsloth capped all-VRAM at `2 × 80K`.
  2. **`4 × 64K` (`256K` total)** fits **100% in VRAM** (`2,548 MiB` free, **zero WDDM tiering cliff!**), jumping from `220.6 tok/s` tiered (`kv=32K`) to **`263.9 tok/s` true lockstep aggregate** (`72.2 tok/s/slot`, **`0.97×` vs `46K` solo**, `1.39×` vs `256K` solo).
  3. **`8 × 64K` (`512K` total)** doubles per-slot VRAM-resident KV (`kv=32,768` vs `16,384` on Unsloth) with `2,124 MiB` free, lifting aggregate decode **`+37.1%`** (`209.2 vs 152.6 tok/s`) while keeping the scaling ratio vs `46K` solo flat (`0.77×` vs `0.79×`).
- **Honest scaling caveat:** Every `N > 1` lockstep configuration remains **`< 1.0×` vs `46K` (`272.2`) / `68K` (`295.6`) `1×` solo** because Apache-2.0 `--batch-mtp` shares a fixed `kVerifyNarrowT = 8` verify window across active slots (`N=8` splits `1×8` = zero speculation/slot) and increases 256-expert MoE fan-out. Use **`N = 1` Solo** (`profile_gsq_lt75_128k.json`, `profile_gsq_lt75_256k_vram.json`, `profile_gsq_lt75_448k_vram.json`) for maximum single-stream speed, and **`N = 4` `4×64K` All-VRAM (`profile_gsq_lt75_batch4_64k_vram.json`)** for concurrent multi-agent/multi-user workloads with tool/`pytest`/human think gaps!

---

## 2. Reference Comparison: Unsloth `UD-IQ3_XXS` (`unsloth-ud-iq3-xxs` Branch, `Patches 0001..0020`)

Preserved for side-by-side comparison (`--mtp q4_0-dvocab --spec 7 --spec-min-p 0.35 --lookup-chain 4`, `0` evictions, `0` TDRs):

### 2.1 Unsloth Single-Session Scaling (`16K` → `256K` All-VRAM → `512K` Tiered DDR4)

| Context Point | Mode (`max_ctx / kv_res`) | Prompt Tok | Cold Prefill (`tok/s`) | TTFT (`s`) | Ctok | Decode (`tok/s`) | Min Free VRAM (`MiB`) | Host RAM (`GiB`, DDR4) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`16K` → `112K` (Codebase reading)** | `131072 / 131072` (100% VRAM) | `15,909 → 111,315` | `3,166.7 → 3,096.1` | `5.14 → 36.32` | `512` | `151.3 → 145.0` | `2,557 → 2,541` | — |
| **`128K` 6-Turn Python Coding + `pytest`** | `131072 / 131072` (100% VRAM) | `45,699 → 91,318` | `2,956.2` *(cold)* | `1.60 → 7.62` *(warm)* | `54,859` | **`218.9`** *(252–263 code; 180.6 E2E)* | `2,333` | — |
| **`256K` Solo Coding** | `262144 / 262144` (100% VRAM) | `255,482` | `2,850.5` | `89.63` | `640` | `152.3` | `1,149` | `61.69` |
| **`384K` Solo Tiered** | `524288 / 131072` (DDR4 Tiered) | `404,688` | `2,571.9` | `157.35` | `512` | `129.8` | `1,877` | `62.66` |
| **`512K` Solo Tiered** | `524288 / 131072` (DDR4 Tiered) | `505,998` | `2,417.4` | `209.31` | `512` | `127.4` | `1,884` | `68.15` |

### 2.2 Unsloth Multi-Session Lockstep Summary (`N = 1, 2, 4, 8`)

| Case | `N` | Config (`max_ctx / kv_res`) | Live Ctx (Total) | `eff_c` | Per-Slot Dec (`tok/s`) | **True Agg Dec (`tok/s`)** | **vs `1×` Solo** | Min Free VRAM (`MiB`) | Host RAM (`GiB`, DDR4) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **`1×` Solo Coding** | `1` | `131072 / 131072` (VRAM) | `67,723` | `1.00×` | `174.7` | `174.7` | `1.00×` | `2,663` | `56.29` |
| **`2×` Coding (All-VRAM)** | `2` | `81920 / 81920` (All-VRAM) | `134,247` | `1.83×` | `80.7` | `147.8` | `0.85×` | `1,199` | `59.52` |
| **`1×` Solo Audit** | `1` | `131072 / 131072` (VRAM) | `45,819` | `1.00×` | `193.2` | `193.2` | `1.00×` | `2,566` | `57.41` |
| **`4×64K` Tiered Sweet Spot** | `4` | `65536 / 32768` (DDR4 Tiered) | `196,124` | `3.69×` | `43.9` | `162.0` | `0.84×` | `1,678` | `63.91` |
| **`8×64K` (`512K` Tiered)** | `8` | `65536 / 16384` (DDR4 Tiered) | `390,496` | `6.84×` | `22.3` | `152.6` | `0.79×` | `773` | `71.15` |

> **Windows WDDM Tiering Finding (Unsloth `N=4`):** On Unsloth `UD-IQ3_XXS`, pushing tiered `--batch 4 --max-context 65536` to `kv_resident = 49,152` crossed the `~20.3 GiB` WDDM dedicated budget (`start_free = 629 MiB`) and throttled prefill to `885 tok/s`; stepping down to `kv_resident = 32,768` restored `2,901.3 tok/s`. On **GSQ-RCO `IQ3_XXS`**, the `~2.3 GiB` weight reduction eliminates this cliff entirely — `4 × 64K` runs **100% all-VRAM (`kv_resident = 65,536`)** with **`2,548 MiB` free VRAM** and `3,422.6 tok/s` aggregate prefill!

---

## 3. Portable Config Quick Index (`configs/`)

| Config File | Quant | Mode | Free VRAM | Best For |
|---|---|---|---:|---|
| [`profile_gsq_lt75_128k.json`](../configs/profile_gsq_lt75_128k.json) | **GSQ-RCO** | `1× 128K` all-VRAM | `~5.3 GiB` | **Primary daily driver** (coding, agentic tasks, long docs) |
| [`profile_gsq_lt75_256k_vram.json`](../configs/profile_gsq_lt75_256k_vram.json) | **GSQ-RCO** | `1× 256K` all-VRAM | `~3.6 GiB` | Whole-repo coding & `256K` single-session context |
| [`profile_gsq_lt75_448k_vram.json`](../configs/profile_gsq_lt75_448k_vram.json) | **GSQ-RCO** | `1× 448K` all-VRAM *(512K w/ `kv=448K`)* | `1.42 GiB` *(1.29 GiB at 512K)* | **Recommended safe maximum single-session context** |
| [`profile_gsq_lt75_batch2_128k_vram.json`](../configs/profile_gsq_lt75_batch2_128k_vram.json) | **GSQ-RCO** | `2× 128K` all-VRAM | `1.99 GiB` | Two parallel full-`128K` coding agents (`199.8 tok/s` agg) |
| [`profile_gsq_lt75_batch4_64k_vram.json`](../configs/profile_gsq_lt75_batch4_64k_vram.json) | **GSQ-RCO** | `4× 64K` all-VRAM | `2.55 GiB` | **Best multi-agent / multi-user sweet spot** (`263.9 tok/s` agg, `0.97×` vs `46K` solo, zero WDDM cliff) |
| `profile_lt75_*.json` / `profile_bare_0env.json` | Unsloth | `128K` / `256K` / `512K` / `4×64K` | `1.1–4.0 GiB` | Unsloth `UD-IQ3_XXS` reference configs (see also branch `unsloth-ud-iq3-xxs`) |
