<!-- Copyright Advanced Micro Devices, Inc. -->
<!-- SPDX-License-Identifier: MIT -->

# RDNA 3.5 (`gfx1150`) Samples

Kernel samples targeting the **RDNA 3.5 (`gfx1150`)** extension of ROCm Super Assembler on branch `rdna3.5`.

## Files

| File | Kernel | Summary |
|---|---|---|
| `gemm_tile.py` | `gemm_tile_wmma_gfx11` | FP16 -> FP32 tiled GEMM using `v_wmma_f32_16x16x16_f16` in wave32 with LDS double-chunk staging. |
| `int8_dot4.py` | `int8_dot4_gfx1150` | Per-lane 64-element signed INT8 dot product (`16 x v_dot4_i32_i8` over 4-byte packed dwords into `i32`) + bank-conflict-free `ds_store_b32` into LDS (with optional global `buffer_store_b32` writeback). |

## `gfx1150` / RDNA 3.5 Caveats

- **Wave32 execution**: RDNA 3.5 runs natively in wave32 (`32` lanes per wavefront, up to `1024` threads / `32` waves per workgroup) and has no AGPR file. Kernel finalizers must strip `.amdhsa_accum_offset` (accepted only on `gfx90a+`) and set `.amdhsa_wavefront_size32 1` / `.wavefront_size: 32`.
- **Generated `RDNA3_5` ISA + escape hatches**:
  - `gemm_tile.py` predates `superasm/gen/rdna3_5_isa.py` and reuses `CDNA3` for shared instructions alongside `func.add_inst(...)` escapes for `v_wmma_f32_16x16x16_f16` and gfx11 `buffer_store_dword`.
  - `int8_dot4.py` imports `RDNA3_5` from `superasm/gen/rdna3_5_isa.py` (using typed `v_dot4_i32_i8` — the all-signed alias of `v_dot4_i32_iu8` — plus scalar/vector ALU, `s_waitcnt`, `s_barrier`, and `s_endpgm`) and retains explicit `func.add_inst(...)` helpers for gfx1150 encodings not yet matched by the first-pass `superasm/encoding/rdna3_5.py` tables:
    - `ds_store_b32` / `ds_load_b32` (gfx11 canonical names for `ds_write_b32` / `ds_read_b32`).
    - `buffer_load_b128` (4-VGPR `VDATA` width) and `buffer_store_b32` with gfx11 cache-policy modifiers (`glc`, `slc`, `dlc` instead of CDNA3's `sc0`, `nt`, `sc1`).
  - In the first-pass `rdna3_5_isa.py`, base VOP1/VOP2 names such as `v_mov_b32` and `v_lshlrev_b32` currently bind to their DPP16 forms; `int8_dot4.py` uses the explicit VOP3 `_e64` forms (`v_mov_b32_e64`, `v_lshlrev_b32_e64`) with `InlineConst(...)` until VOP1/VOP2 base selectors are separated.
- **Buffer SRDs on gfx11**: Host code constructing MUBUF descriptors (`BufSrd`) for `gfx11*` targets must set `reserved2 = 3` (`SQ_OOB_COMPLETE`) for byte-granular bounds checking (see `srsrc()` in `samples/gemm_tile.py`).
- **LDS geometry**: `gfx1150` exposes `64 KiB` of workgroup-addressable LDS across `32` 4-byte banks.
