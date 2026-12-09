# Building & Running on Windows 11 — AMD Radeon RX 7900 XTX (`gfx1100`)

This guide reproduces the exact frozen binary (`patches/hip/0001..0022` on `Niko1221/Strata @ v0.2.27`) running **`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` (`IQ3_XXS`) + Dec-7 `Q4_0` MTP** on Windows 11 with **zero System32 or Windows registry modifications**.

> Prefer Unsloth `UD-IQ3_XXS`? See the dedicated archive branch **`unsloth-ud-iq3-xxs`** (or use the exact same 22-patch binary — Patch `0022` is `bit_diff = 0` on Unsloth `UD-IQ3_XXS` across `T = 1..16`!).

---

## Prerequisites

1. **GPU & Driver:** AMD Radeon RX 7900 XTX (`24 GiB`, `gfx1100`) with stock AMD Adrenalin Windows driver providing `C:\WINDOWS\SYSTEM32\amdhip64_7.dll`.
2. **Build Tools:**
   - Git for Windows (`git.exe`)
   - CMake `>= 3.24` (`cmake.exe`)
   - Ninja (`ninja.exe`)
   - Visual Studio 2022 Build Tools (Windows SDK + MSVC CRT headers/libs for linking)
   - Python `>= 3.10` (`python.exe`, with `numpy` and `gguf` for MTP repacking)
3. **AMD TheRock Windows ROCm `10.2.0` SDK** (required — **do NOT use ROCm 6.4 / LLVM 20.0.0**, which has a `permlanex16` Wave32 codegen bug on `gfx1100`):

```powershell
python -m venv C:\work\rocm-venv
C:\work\rocm-venv\Scripts\pip.exe install --pre --index-url https://rocm.nightlies.amd.com/v2/gfx110X-dgpu/ `
    rocm==10.2.0a20260930 `
    rocm-sdk-core==10.2.0a20260930 `
    rocm-sdk-devel==10.2.0a20260930 `
    rocm-sdk-device-gfx1100==10.2.0a20260930 `
    rocm-sdk-libraries==10.2.0a20260930
```

> If the exact nightly wheel timestamp rotates upstream, install the newest `10.2.0` `gfx110X-dgpu` wheel set and confirm `clang++ --version` reports LLVM 22+ and `scripts/verify_hsaco_spills.py` reports `76/76` kernels in `rdna_mmvq.cu.obj` and `536/536` in `native_mmvq.cu.obj` with `private_segment_fixed_size == 0`.

---

## Step 1 — Verify Recipe Integrity

From the root of this repository:

```powershell
python scripts\verify_pins.py
```

Expected output:
```text
PASS: verified 22 patches + 1 tuning file(s) (size+sha256)
```

---

## Step 2 — Clone, Patch, Verify Tree SHA, Build & Audit Spills

Run inside a **Visual Studio x64 Native Tools Command Prompt** (or PowerShell with `vcvars64` imported):

```powershell
.\scripts\setup_windows.ps1 `
    -StrataDir C:\work\Strata `
    -RocmDevelRoot C:\work\rocm-venv\Lib\site-packages\_rocm_sdk_devel
```

What `setup_windows.ps1` verifies automatically:
1. Checks out `Niko1221/Strata @ v0.2.27` (`117c554a849ee34b46be7055de552d32fb1aa2b1`) and asserts base tree SHA `b2a6d32ea5ae182e8113fbfe98f00a5790b7be6c`.
2. Applies all **22 patches (`patches/hip/0001..0022`)** via `git am` with `0` conflicts.
3. Asserts exact patched tree SHA **`504821532a3db3823a7edd93c4e1b247b7e00ad6`** (and `engine/` tree SHA **`4280e15630a1bc0e401d7176ec0ca479fe12cc37`**).
4. Configures CMake with `-DCMAKE_HIP_ARCHITECTURES=gfx1100 -DSTRATA_GEOMETRY=q4_lite -DSTRATA_ENABLE_HIP=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_AMD_COMMUNITY_TUNING=ON -DSTRATA_OWN_CPU_QUANT=ON -DSTRATA_PORTABLE=ON`.
5. Builds `strata.exe`.
6. Compiles & runs `gfx11_extra_test` (`gfx11_extra_test: OK`).
7. Audits embedded AMDGPU HSACO in `rdna_mmvq.cu.obj` (`76/76` `priv=0`) and `native_mmvq.cu.obj` (`536/536` `priv=0`) for **zero register spills** (`scripts/verify_hsaco_spills.py`).

> **License notice:** Because Patch `0020` enables `STRATA_JSON_COPY=1` by default on discrete RDNA 3, keep [`THIRD_PARTY_MIT_LLAMAMPERE.md`](../THIRD_PARTY_MIT_LLAMAMPERE.md) alongside any redistributed `strata.exe`.

---

## Step 3 — Download `GSQ-RCO IQ3_XXS` (Apache-2.0), Pack & Repack Dec-7 `Q4_0` MTP

1. **Download public Apache-2.0 GGUF files from [`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF):**
   - `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` (`15,537,914,144` bytes / `15.54 GB` — 40-layer mixed-precision trunk + embedded Dec-7 `blk.40` MTP layer)
   - `ngram/Qwen4-35B-A3B-ngram-BF16.gguf` (`40,960,917,696` bytes / `40.96 GB` — full BF16 Per-Layer Embeddings streamed via `--ple-io direct`)
   - *(Tip: also symlink or copy `ngram/Qwen4-35B-A3B-ngram-BF16.gguf` as `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf` if your packer expects split shard-2 naming.)*

2. **Pack the 40-layer trunk for Strata** (using Strata's `terminal/tools/qwen4_split_gguf.py` and `terminal/tools/iq_pack.py --compat-bf16` so `blk.40` is split cleanly from the 40-layer trunk):

```powershell
# Split trunk40 GGUF (layers 0..39) from shard1
python C:\work\Strata\terminal\tools\qwen4_split_gguf.py `
    --gguf C:\models\gsq-rco\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf `
    --out C:\models\gsq-rco\pack-gsq-rco-iq3xxs-bf16ple\qwen4-35b-a3b-gsq-rco-iq3xxs-trunk40.gguf

# Pack dense tensors + native expert index with --compat-bf16
python C:\work\Strata\terminal\tools\iq_pack.py `
    --gguf C:\models\gsq-rco\pack-gsq-rco-iq3xxs-bf16ple\qwen4-35b-a3b-gsq-rco-iq3xxs-trunk40.gguf `
    --out C:\models\gsq-rco\pack-gsq-rco-iq3xxs-bf16ple `
    --compat-bf16
```

3. **Extract & repack the embedded Dec-7 `blk.40` MTP head (`Q4_K -> Q4_0`)** (~17 seconds, requires `pip install numpy gguf`):

```powershell
python scripts\repack_mtp_q4_0.py `
    --gguf C:\models\gsq-rco\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf `
    --out C:\models\gsq-rco\pack-gsq-rco-iq3xxs-bf16ple\mtp-gsq-dec7-q4_0-dvocab `
    --draft-vocab C:\work\Strata\data\draft_vocab_latin.bin
```

4. **Expected model directory layout** (`C:\models\gsq-rco\`):
   - `pack-gsq-rco-iq3xxs-bf16ple/`
     - `qwen4-35b-a3b-gsq-rco-iq3xxs-trunk40.gguf` (`15,051,128,128` bytes)
     - `mtp-gsq-dec7-q4_0-dvocab/` (`dense.bin`, `dense.txt`, `experts.bin` `452,984,832` bytes `Q4_0`, `experts.txt`, `draft_vocab.bin`)
   - `ngram\Qwen4-35B-A3B-ngram-BF16.gguf` (`40,960,917,696` bytes, PLE shard)
   - `expert-profile-40x256.bin`

---

## Step 4 — Launch & Verify

### Recommended `1`-Env Profile (`GSQ-RCO` + `LT75` + `--prefill 8192`)

```powershell
.\scripts\serve_lt75.ps1 `
    -StrataExe C:\work\Strata\build-therock102\strata.exe `
    -RocmBin C:\work\rocm-venv\Lib\site-packages\_rocm_sdk_devel\bin `
    -ModelDir C:\models\gsq-rco `
    -Prefill 8192
```

Check startup logs for all 4 health markers:
- `native dense: STRATA_HIP_SLAB_ARENA=1 packed 496 tensors into 1 slab (1260.x / 1260.x MiB used, 0 individual allocs)`
- `prefill gemm: hipBLASLt tuning enabled (75 rows, gfx1100, version 100500)`
- `10240 of 10240` (or `10240 resident experts`)
- `strata serve: ~6,150+ MiB of VRAM free with everything loaded` (at `--kv-resident 20480`; `~3,620 MiB` free at full `256K` all-VRAM; `~1,419 MiB` free at full `448K` all-VRAM!)

### Quick Determinism & Speed Sanity Check

```powershell
python gates\verify_gates.py check-greedy --base-url http://127.0.0.1:8080/v1 --repeats 3
python scripts\bench_interleaved.py --base-url http://127.0.0.1:8080/v1 --rounds 3
```

---

## Troubleshooting

- **Missing ROCm DLLs at launch:** Ensure `$RocmBin` (`_rocm_sdk_devel\bin`) is prepended to `PATH` (handled automatically by `serve_bare.ps1` and `serve_lt75.ps1`). Do **not** copy DLLs into `C:\Windows\System32`.
- **hipBLASLt tuning table ignored:** Confirm `STRATA_HIPBLASLT_TUNING` points to `tuning\gfx1100-hipblaslt-100500-qwen4-2048-75row.txt` and that your TheRock `hipBLASLt` runtime reports version `100500`.
- **Tight VRAM at `512K` context:** Prefer **`448K` all-VRAM** (`configs/profile_gsq_lt75_448k_vram.json`, `1,419 MiB` free VRAM) or **`512K` with `--kv-resident 458752`** (`1,289 MiB` free VRAM) rather than raw `512K` all-VRAM (`160 MiB` free — too razor-thin for WDDM desktop headroom).
