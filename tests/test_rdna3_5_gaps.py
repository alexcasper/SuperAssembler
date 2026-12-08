# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Pins for rdna3.5 (gfx1150) facade gaps closed after the ops_rec fragment smoke.

Each test authors instructions through the generated RDNA3_5 facade inside a
@kernel, emits assembly with AsmFile, checks the emitted text, and assembles it
with ``llvm-mc -mcpu=gfx1150 -filetype=obj`` (the acceptance check). The llvm-mc
step is skipped when no llvm-mc is found ($LLVM_MC or PATH). It needs no GPU
and no hiprtc.
"""

import io
import os
import shutil
import subprocess
import sys
import tempfile

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "samples", "rdna3_5"))

from superasm.asmfile import AsmFile  # noqa: E402
from superasm.gen.rdna3_5_isa import RDNA3_5, Function, kernel  # noqa: E402
from superasm.operands import NULL, OFF  # noqa: E402
from superasm.regs import SReg, VReg, VccLo, abs, neg  # noqa: E402

VCC_LO = VccLo()

from int8_dot4 import gfx11_finalize  # noqa: E402


def _llvm_mc() -> str | None:
    return os.getenv("LLVM_MC") or shutil.which("llvm-mc")


def _emit(body) -> str:
    @kernel(on_finalize=gfx11_finalize)
    def frag(func: Function):
        I = RDNA3_5(func)
        body(I)
        I.s_endpgm()

    kf = frag()
    buf = io.StringIO()
    AsmFile(buf).write_kernel(list(kf.kernels.values()))
    return buf.getvalue()


def _assemble(asm: str) -> None:
    mc = _llvm_mc()
    if mc is None:
        pytest.skip("llvm-mc not available")
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "k.s")
        with open(src, "w") as f:
            f.write(asm)
        r = subprocess.run(
            [mc, "-triple=amdgcn-amd-amdhsa", "-mcpu=gfx1150", "-filetype=obj", src, "-o", os.path.join(d, "k.o")],
            capture_output=True, text=True,
        )
        assert r.returncode == 0, r.stderr


def _check(body, expected: list[str]) -> None:
    asm = _emit(body)
    lines = [ln.strip() for ln in asm.splitlines()]
    for e in expected:
        assert e in lines, f"missing {e!r}; emitted: {[ln for ln in lines if ln.startswith(('v_', 's_', 'buffer_', 'exp', 'lds_')) and ln != 's_endpgm']}"
    _assemble(asm)


# Gap A: gfx11 SOPK split-counter waits (rec flint_mid_megakernel.hip:556 uses vscnt).
def test_gap_a_sopk_split_waitcnts():
    def body(I):
        I.s_waitcnt_vscnt(NULL, 0)
        I.s_waitcnt_vmcnt(NULL, 0)
        I.s_waitcnt_lgkmcnt(NULL, 0)
        I.s_waitcnt_expcnt(NULL, 0)
        I.s_waitcnt_vscnt(NULL, 0x1234)
        I.s_version(0x1234)
    _check(body, [
        "s_waitcnt_vscnt null, 0",
        "s_waitcnt_vmcnt null, 0",
        "s_waitcnt_lgkmcnt null, 0",
        "s_waitcnt_expcnt null, 0",
        "s_waitcnt_vscnt null, 4660",
        "s_version 4660",
    ])


def test_gap_a_sopk_split_waitcnt_rejects_sgpr_sdst():
    # llvm-mc gfx11: "src0 must be null" -- the facade refuses it up front.
    with pytest.raises(AssertionError):
        _emit(lambda I: I.s_waitcnt_vscnt(SReg(4), 0))


# Gap C: carry-out SDST family in wave32 (gfx1150 native). The CDNA3 encoders
# asserted a 64-bit sdst, which wave32 llvm-mc rejects. Covers the 64-bit
# address-add pair (v_add_co_u32 + v_add_co_ci_u32_e64) and v_mad_u64_u32.
def test_gap_c_carry_sdst_wave32():
    v, s = VReg, SReg

    def body(I):
        I.v_add_co_u32_e64(v(0), VCC_LO, v(2), v(4))            # lo half, carry -> vcc_lo
        I.v_add_co_ci_u32(v(1), v(3), v(5))                     # hi half, VOP2 implicit vcc_lo
        I.v_add_co_u32_e64(v(6), s(10), v(2), v(4))             # lo half, carry -> s10
        I.v_add_co_ci_u32_e64(v(7), NULL, v(3), v(5), s(10))    # hi half, explicit carry-in
        I.v_sub_co_u32_e64(v(8), s(11), v(2), v(4))
        I.v_subrev_co_u32_e64(v(9), [s(12)], v(2), v(4))        # 1-element list == wave32 SGPR
        I.v_sub_co_ci_u32_e64(v(10), s(13), v(3), v(5), s(11))
        I.v_mad_u64_u32([v(12), v(13)], NULL, v(2), v(4), [v(14), v(15)])
        I.v_mad_i64_i32([v(16), v(17)], s(14), v(2), v(4), [v(14), v(15)])
    _check(body, [
        "v_add_co_u32_e64 v0, vcc_lo, v2, v4",
        "v_add_co_ci_u32 v1, v3, v5",
        "v_add_co_u32_e64 v6, s10, v2, v4",
        "v_add_co_ci_u32_e64 v7, null, v3, v5, s10",
        "v_sub_co_u32_e64 v8, s11, v2, v4",
        "v_subrev_co_u32_e64 v9, s12, v2, v4",
        "v_sub_co_ci_u32_e64 v10, s13, v3, v5, s11",
        "v_mad_u64_u32 v[12:13], null, v2, v4, v[14:15]",
        "v_mad_i64_i32 v[16:17], s14, v2, v4, v[14:15]",
    ])


def test_gap_c_carry_sdst_wave64_text():
    # Wave64 carry pairs are still expressible (emit-only: the gfx1150 llvm-mc
    # accept check runs in wave32 and would correctly reject them).
    asm = _emit(lambda I: I.v_add_co_u32_e64(VReg(0), [SReg(6), SReg(7)], VReg(1), VReg(2)))
    assert "v_add_co_u32_e64 v0, s[6:7], v1, v2" in [ln.strip() for ln in asm.splitlines()]


# Gap B: gfx11 WMMA (VOP3P). Forms mirror llvm/test/MC/AMDGPU/gfx11_asm_wmma.s (W32).
def _vr(a, n):
    return [VReg(a + i) for i in range(n)]


def test_gap_b_wmma_wave32():
    D, A8, B8 = _vr(16, 8), _vr(0, 8), _vr(8, 8)
    Di, A4, B4 = _vr(8, 8), _vr(0, 4), _vr(4, 4)
    D4, A2, B2 = _vr(4, 8), _vr(0, 2), _vr(2, 2)

    def body(I):
        I.v_wmma_f32_16x16x16_f16(D, A8, B8, D)
        I.v_wmma_f32_16x16x16_bf16(D, A8, B8, D, neg_lo=[1, 1, 0], neg_hi=[1, 1, 0])
        I.v_wmma_f16_16x16x16_f16(D, A8, B8, D, op_sel=[0, 0, 1])
        I.v_wmma_bf16_16x16x16_bf16(D, A8, B8, D, neg_lo=[1, 0, 0], neg_hi=[1, 0, 0])
        I.v_wmma_i32_16x16x16_iu8(Di, A4, B4, Di)
        I.v_wmma_i32_16x16x16_iu8(Di, A4, B4, Di, neg_lo=[1, 1, 0], neg_hi=[1, 1, 0], clamp=1)
        I.v_wmma_i32_16x16x16_iu4(D4, A2, B2, D4, clamp=1)
        I.v_wmma_i32_16x16x16_iu8(Di, A4, B4, 1)
    _check(body, [
        "v_wmma_f32_16x16x16_f16 v[16:23], v[0:7], v[8:15], v[16:23]",
        "v_wmma_f32_16x16x16_bf16 v[16:23], v[0:7], v[8:15], v[16:23] neg_lo:[1, 1, 0] neg_hi:[1, 1, 0]",
        "v_wmma_f16_16x16x16_f16 v[16:23], v[0:7], v[8:15], v[16:23] op_sel:[0, 0, 1]",
        "v_wmma_bf16_16x16x16_bf16 v[16:23], v[0:7], v[8:15], v[16:23] neg_lo:[1, 0, 0] neg_hi:[1, 0, 0]",
        "v_wmma_i32_16x16x16_iu8 v[8:15], v[0:3], v[4:7], v[8:15]",
        "v_wmma_i32_16x16x16_iu8 v[8:15], v[0:3], v[4:7], v[8:15] neg_lo:[1, 1, 0] neg_hi:[1, 1, 0] clamp",
        "v_wmma_i32_16x16x16_iu4 v[4:11], v[0:1], v[2:3], v[4:11] clamp",
        "v_wmma_i32_16x16x16_iu8 v[8:15], v[0:3], v[4:7], 0x1",
    ])


@pytest.mark.parametrize("bad", [
    lambda I: I.v_wmma_i32_16x16x16_iu8(_vr(8, 8), _vr(0, 8), _vr(4, 4), _vr(8, 8)),            # A len 8 on iu8
    lambda I: I.v_wmma_f32_16x16x16_f16(_vr(16, 6), _vr(0, 8), _vr(8, 8), _vr(16, 6)),          # D len 6
    lambda I: I.v_wmma_f32_16x16x16_f16(_vr(16, 8), _vr(0, 8), _vr(8, 8), _vr(16, 4)),          # C != D
    lambda I: I.v_wmma_f16_16x16x16_f16(_vr(16, 8), _vr(0, 8), _vr(8, 8), _vr(16, 8), op_sel=[1, 0, 0]),
    lambda I: I.v_wmma_i32_16x16x16_iu8(_vr(8, 8), _vr(0, 4), _vr(4, 4), _vr(8, 8), neg_lo=[0, 0, 1]),
])
def test_gap_b_wmma_rejects_illegal_forms(bad):
    with pytest.raises(AssertionError):
        _emit(bad)


def test_gap_b_wmma_no_opsel_on_f32_and_no_clamp_on_float():
    # Not offered in the signature at all (llvm-mc rejects both).
    with pytest.raises(TypeError):
        _emit(lambda I: I.v_wmma_f32_16x16x16_f16(_vr(16, 8), _vr(0, 8), _vr(8, 8), _vr(16, 8), op_sel=[0, 0, 1]))
    with pytest.raises(TypeError):
        _emit(lambda I: I.v_wmma_f16_16x16x16_f16(_vr(16, 8), _vr(0, 8), _vr(8, 8), _vr(16, 8), clamp=1))


# Class D: gfx11-new VOP3 ops whose plain form was missing (DPP8-only before).
# D1: 32-bit integer, bound to the CDNA3 v_or3_b32 / v_max3_* / v_add_i32 encoder shapes.
def test_class_d1_int32():
    v, s = VReg, SReg

    def body(I):
        I.v_xor3_b32(v(5), v(1), v(2), s(3))
        I.v_maxmin_i32(v(5), v(1), v(2), s(3))
        I.v_minmax_i32(v(5), v(1), v(2), v(3))
        I.v_maxmin_u32(v(5), v(1), v(2), 7)
        I.v_minmax_u32(v(5), v(1), v(2), v(3))
        I.v_add_nc_i32(v(5), v(1), v(2), clamp=1)
        I.v_sub_nc_i32(v(5), v(1), s(2))
    _check(body, [
        "v_xor3_b32 v5, v1, v2, s3",
        "v_maxmin_i32 v5, v1, v2, s3",
        "v_minmax_i32 v5, v1, v2, v3",
        "v_maxmin_u32 v5, v1, v2, 0x7",
        "v_minmax_u32 v5, v1, v2, v3",
        "v_add_nc_i32 v5, v1, v2 clamp",
        "v_sub_nc_i32 v5, v1, s2",
    ])


# D2: f32, bound to the CDNA3 v_max3_f32 / v_fma_f32 (clamp, omod) and v_cvt_pknorm_*_f32 shapes.
def test_class_d2_f32():
    v, s = VReg, SReg

    def body(I):
        I.v_maxmin_f32(v(5), neg(v(1)), abs(v(2)), s(3), clamp=1, mul=2)
        I.v_minmax_f32(v(5), v(1), v(2), v(3), div=2)
        I.v_fma_dx9_zero_f32(v(5), v(1), v(2), s(3), clamp=1, mul=4)
        I.v_mullit_f32(v(5), v(1), v(2), s(3), clamp=1)
        I.v_cvt_pk_i16_f32(v(5), v(1), v(2))
        I.v_cvt_pk_u16_f32(v(5), neg(v(1)), abs(v(2)))
        I.v_cvt_pk_norm_i16_f32(v(5), v(1), v(2))
        I.v_cvt_pk_norm_u16_f32(v(5), v(1), s(2))
    _check(body, [
        "v_maxmin_f32 v5, neg(v1), abs(v2), s3 clamp mul:2",
        "v_minmax_f32 v5, v1, v2, v3 div:2",
        "v_fma_dx9_zero_f32 v5, v1, v2, s3 clamp mul:4",
        "v_mullit_f32 v5, v1, v2, s3 clamp",
        "v_cvt_pk_i16_f32 v5, v1, v2",
        "v_cvt_pk_u16_f32 v5, neg(v1), abs(v2)",
        "v_cvt_pk_norm_i16_f32 v5, v1, v2",
        "v_cvt_pk_norm_u16_f32 v5, v1, s2",
    ])


# D3: 16-bit VALU (fake16 syntax) + v_dot2_{f16,bf16} + wave32 v_cndmask lane mask.
def test_class_d3_16bit():
    v, s = VReg, SReg

    def body(I):
        I.v_add_nc_i16(v(5), v(1), v(2), op_sel=[1, 0, 0], clamp=1)
        I.v_add_nc_u16(v(5), v(1), v(2), clamp=1)
        I.v_sub_nc_i16(v(5), v(1), v(2))
        I.v_sub_nc_u16(v(5), v(1), v(2), op_sel=[0, 0, 1])
        I.v_and_b16(v(5), v(1), v(2))
        I.v_or_b16(v(5), v(1), s(2))
        I.v_xor_b16(v(5), v(1), 3)
        I.v_maxmin_f16(v(5), v(1), v(2), v(3), op_sel=[1, 0, 0, 0], clamp=1)
        I.v_minmax_f16(v(5), neg(v(1)), v(2), v(3), mul=2)
        I.v_cvt_pk_norm_i16_f16(v(5), v(1), v(2), op_sel=[1, 0, 0])
        I.v_cvt_pk_norm_u16_f16(v(5), neg(v(1)), v(2))
        I.v_dot2_f16_f16(v(5), v(1), v(2), v(3))
        I.v_dot2_f16_f16(v(5), neg(v(1)), v(2), v(3), op_sel=[0, 0, 1, 1])
        I.v_dot2_bf16_bf16(v(5), v(1), v(2), s(3), op_sel=[0, 0, 0, 1])
        I.v_cndmask_b16(v(5), v(1), v(2), s(3))
        I.v_cndmask_b16(v(5), neg(v(1)), abs(v(2)), VCC_LO)
        I.v_cndmask_b32_e64(v(5), v(1), v(2), s(3))
        I.v_cndmask_b32_e64(v(5), v(1), 0, [s(4)])
    _check(body, [
        "v_add_nc_i16 v5, v1, v2 op_sel:[1, 0, 0] clamp",
        "v_add_nc_u16 v5, v1, v2 clamp",
        "v_sub_nc_i16 v5, v1, v2",
        "v_sub_nc_u16 v5, v1, v2 op_sel:[0, 0, 1]",
        "v_and_b16 v5, v1, v2",
        "v_or_b16 v5, v1, s2",
        "v_xor_b16 v5, v1, 0x3",
        "v_maxmin_f16 v5, v1, v2, v3 op_sel:[1, 0, 0, 0] clamp",
        "v_minmax_f16 v5, neg(v1), v2, v3 mul:2",
        "v_cvt_pk_norm_i16_f16 v5, v1, v2 op_sel:[1, 0, 0]",
        "v_cvt_pk_norm_u16_f16 v5, neg(v1), v2",
        "v_dot2_f16_f16 v5, v1, v2, v3",
        "v_dot2_f16_f16 v5, neg(v1), v2, v3 op_sel:[0, 0, 1, 1]",
        "v_dot2_bf16_bf16 v5, v1, v2, s3 op_sel:[0, 0, 0, 1]",
        "v_cndmask_b16 v5, v1, v2, s3",
        "v_cndmask_b16 v5, neg(v1), abs(v2), vcc_lo",
        "v_cndmask_b32_e64 v5, v1, v2, s3",
        "v_cndmask_b32_e64 v5, v1, 0x0, s4",
    ])


def test_class_d3_dot2_has_no_clamp():
    # llvm-mc gfx1150 rejects clamp on v_dot2_f16_f16, so it is absent from the signature.
    with pytest.raises(TypeError):
        _emit(lambda I: I.v_dot2_f16_f16(VReg(5), VReg(1), VReg(2), VReg(3), clamp=1))


# D4: v_fma_mix* (gfx9 v_mad_mix* shape).
def test_class_d4_fma_mix():
    v = VReg

    def body(I):
        I.v_fma_mix_f32(v(5), v(1), v(2), v(3), op_sel=[0, 0, 1], op_sel_hi=[1, 1, 1], clamp=1)
        I.v_fma_mixlo_f16(v(5), neg(v(1)), abs(v(2)), v(3), op_sel_hi=[1, 1, 0])
        I.v_fma_mixhi_f16(v(5), v(1), v(2), v(3))
    _check(body, [
        "v_fma_mix_f32 v5, v1, v2, v3 op_sel:[0, 0, 1] op_sel_hi:[1, 1, 1] clamp",
        "v_fma_mixlo_f16 v5, neg(v1), abs(v2), v3 op_sel_hi:[1, 1, 0]",
        "v_fma_mixhi_f16 v5, v1, v2, v3",
    ])


# E1 (rec g64 fragment escape): gfx11 MUBUF data width from the gfx11 mnemonic.
def test_e1_mubuf_widths():
    vr = lambda a, n: [VReg(a + i) for i in range(n)]
    srd = [SReg(i) for i in range(4)]

    def body(I):
        I.buffer_load_b128(vr(0, 4), VReg(8), srd, SReg(5), offen=1, offset=16)
        I.buffer_load_b96(vr(0, 3), VReg(8), srd, SReg(5), offen=1)
        I.buffer_load_b64(vr(0, 2), VReg(8), srd, SReg(5), offen=1)
        I.buffer_load_b32(VReg(0), VReg(8), srd, SReg(5), offen=1)
        I.buffer_store_b128(vr(0, 4), VReg(8), srd, SReg(5), offen=1, offset=32)
        I.buffer_store_b64(vr(0, 2), VReg(8), srd, SReg(5), offen=1)
        I.buffer_load_format_xyzw(vr(0, 4), VReg(8), srd, SReg(5), offen=1)
        I.buffer_load_d16_format_xyzw(vr(0, 2), VReg(8), srd, SReg(5), offen=1)
        I.buffer_load_d16_format_xyz(vr(0, 2), VReg(8), srd, SReg(5), offen=1)
        I.buffer_store_d16_format_xy(VReg(0), VReg(8), srd, SReg(5), offen=1)
    _check(body, [
        "buffer_load_b128 v[0:3], v8, s[0:3], s5 offen offset:16",
        "buffer_load_b96 v[0:2], v8, s[0:3], s5 offen",
        "buffer_load_b64 v[0:1], v8, s[0:3], s5 offen",
        "buffer_load_b32 v0, v8, s[0:3], s5 offen",
        "buffer_store_b128 v[0:3], v8, s[0:3], s5 offen offset:32",
        "buffer_store_b64 v[0:1], v8, s[0:3], s5 offen",
        "buffer_load_format_xyzw v[0:3], v8, s[0:3], s5 offen",
        "buffer_load_d16_format_xyzw v[0:1], v8, s[0:3], s5 offen",
        "buffer_load_d16_format_xyz v[0:1], v8, s[0:3], s5 offen",
        "buffer_store_d16_format_xy v0, v8, s[0:3], s5 offen",
    ])


def test_e1_mubuf_rejects_wrong_width():
    srd = [SReg(i) for i in range(4)]
    # A wrong-length tuple is caught by the facade.
    with pytest.raises(AssertionError):
        _emit(lambda I: I.buffer_load_b128([VReg(0), VReg(1), VReg(2)], VReg(8), srd, SReg(5), offen=1))
    # A bare VReg passes the CDNA3 length check (assert_if_length only checks
    # sequences), but the llvm-mc accept check still rejects it.
    with pytest.raises(AssertionError):
        _assemble(_emit(lambda I: I.buffer_load_b128(VReg(0), VReg(8), srd, SReg(5), offen=1)))


# v_permlane16_b32 / v_permlanex16_b32. OPSEL is overloaded as [FI, BOUND_CTRL]
# per the ISA, and exposed as fi= / bound_ctrl=.
def test_permlane16():
    v, s = VReg, SReg

    def body(I):
        I.v_permlane16_b32(v(5), v(1), s(2), s(3))
        I.v_permlane16_b32(v(5), v(1), s(2), s(3), fi=1)
        I.v_permlanex16_b32(v(5), v(1), s(2), s(3), bound_ctrl=1)
        I.v_permlanex16_b32(v(5), v(1), s(2), 7, fi=1, bound_ctrl=1)
    _check(body, [
        "v_permlane16_b32 v5, v1, s2, s3",
        "v_permlane16_b32 v5, v1, s2, s3 op_sel:[1, 0]",
        "v_permlanex16_b32 v5, v1, s2, s3 op_sel:[0, 1]",
        "v_permlanex16_b32 v5, v1, s2, 0x7 op_sel:[1, 1]",
    ])


def test_permlane16_rejects_vgpr_selects():
    with pytest.raises(AssertionError):
        _emit(lambda I: I.v_permlane16_b32(VReg(5), VReg(1), VReg(2), SReg(3)))


def _encodings(asm: str, mcpu: str = "gfx1150") -> dict[str, str]:
    """Map each emitted instruction line to its llvm-mc encoding bytes."""
    mc = _llvm_mc()
    if mc is None:
        pytest.skip("llvm-mc not available")
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "k.s")
        with open(src, "w") as f:
            f.write(asm)
        r = subprocess.run([mc, "-triple=amdgcn-amd-amdhsa", f"-mcpu={mcpu}", "-show-encoding", src],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
    out = {}
    for ln in r.stdout.splitlines():
        if "; encoding:" in ln:
            text, enc = ln.split("; encoding:")
            out[text.strip()] = enc.strip()
    return out


# VINTERP (ISA 15.4.1 / 12.3 Table 58): one pin per instruction.
_VINTERP_F32 = ["v_interp_p10_f32", "v_interp_p2_f32"]
_VINTERP_F16 = ["v_interp_p10_f16_f32", "v_interp_p2_f16_f32", "v_interp_p10_rtz_f16_f32", "v_interp_p2_rtz_f16_f32"]


@pytest.mark.parametrize("op", _VINTERP_F32 + _VINTERP_F16)
def test_vinterp(op):
    v = VReg
    f16 = op in _VINTERP_F16

    def body(I):
        fn = getattr(I, op)
        fn(v(0), v(1), v(2), v(3))
        fn(v(0), neg(v(1)), v(2), neg(v(3)), wait_exp=7, clamp=1)
        if f16:
            fn(v(0), v(1), v(2), v(3), op_sel=[1, 0, 0, 1], wait_exp=2, clamp=1)
    exp = [f"{op} v0, v1, v2, v3", f"{op} v0, neg(v1), v2, neg(v3) clamp wait_exp:7"]
    if f16:
        exp.append(f"{op} v0, v1, v2, v3 clamp op_sel:[1, 0, 0, 1] wait_exp:2")
    _check(body, exp)


def test_vinterp_neg_really_encodes():
    # llvm-mc silently drops |v| on VINTERP. This pins that neg() is not
    # dropped: NEG[63:61] must differ from the plain form.
    enc = _encodings(_emit(lambda I: (I.v_interp_p10_f32(VReg(0), VReg(1), VReg(2), VReg(3)),
                                      I.v_interp_p10_f32(VReg(0), neg(VReg(1)), VReg(2), VReg(3)))))
    plain = [e for t, e in enc.items() if t.startswith("v_interp_p10_f32 v0, v1,")]
    negd = [e for t, e in enc.items() if t.startswith("v_interp_p10_f32 v0, -v1,")]
    assert plain and negd and plain[0] != negd[0], enc


def test_vinterp_rejects_abs_sgpr_and_bad_wait():
    with pytest.raises(AssertionError):
        _emit(lambda I: I.v_interp_p10_f32(VReg(0), abs(VReg(1)), VReg(2), VReg(3)))
    with pytest.raises(AssertionError):
        _emit(lambda I: I.v_interp_p2_f32(VReg(0), SReg(1), VReg(2), VReg(3)))
    with pytest.raises(AssertionError):
        _emit(lambda I: I.v_interp_p2_f32(VReg(0), VReg(1), VReg(2), VReg(3), wait_exp=8))
    with pytest.raises(TypeError):  # op_sel is f16-only
        _emit(lambda I: I.v_interp_p2_f32(VReg(0), VReg(1), VReg(2), VReg(3), op_sel=[1, 0, 0, 0]))


# EXP (ISA ch.14/15): targets, EN derived from OFF, done, row_en, 16-bit (packed) export.
def test_exp():
    v = VReg

    def body(I):
        I.exp("mrt0", v(0), v(1), v(2), v(3), done=1)
        I.exp("mrt7", v(0), OFF, OFF, OFF)
        I.exp("mrtz", v(0), OFF, v(2), OFF)
        I.exp("pos0", v(4), v(5), v(6), v(7))
        I.exp("pos4", v(4), v(5), v(6), v(7), done=1)
        I.exp("prim", v(0), OFF, OFF, OFF, done=1, row_en=1)
        I.exp("dual_src_blend0", v(0), v(1), v(2), v(3))
        I.exp("dual_src_blend1", v(0), v(1), v(2), v(3))
        # 16-bit export: pre-packed {G,R} in vsrc0 and {A,B} in vsrc1 (no compr bit on gfx11)
        I.exp("mrt1", v(8), v(9), OFF, OFF, done=1)
    _check(body, [
        "exp mrt0 v0, v1, v2, v3 done",
        "exp mrt7 v0, off, off, off",
        "exp mrtz v0, off, v2, off",
        "exp pos0 v4, v5, v6, v7",
        "exp pos4 v4, v5, v6, v7 done",
        "exp prim v0, off, off, off done row_en",
        "exp dual_src_blend0 v0, v1, v2, v3",
        "exp dual_src_blend1 v0, v1, v2, v3",
        "exp mrt1 v8, v9, off, off done",
    ])


def test_exp_target_field_matches_isa_table():
    # TARGET[9:4] must match ISA 15: mrt0-7=0-7, mrtz=8, pos0-4=12-16, prim=20, dual_src_blend0/1=21/22.
    want = {"mrt0": 0, "mrt7": 7, "mrtz": 8, "pos0": 12, "pos4": 16, "prim": 20, "dual_src_blend0": 21, "dual_src_blend1": 22}

    def body(I):
        for t in want:
            I.exp(t, VReg(0), OFF, OFF, OFF)
    enc = _encodings(_emit(body))
    for t, n in want.items():
        e = [x for k, x in enc.items() if k.startswith(f"exp {t} ")]
        assert e, (t, enc)
        b = [int(x, 16) for x in e[0].strip("[]").split(",")]
        assert ((b[0] | (b[1] << 8)) >> 4) & 0x3F == n, (t, e[0])
        assert b[0] & 0xF == 0x1, (t, "EN must be 0b0001 for v0, off, off, off")


def test_exp_rejects_invalid():
    with pytest.raises(AssertionError):
        _emit(lambda I: I.exp("mrt8", VReg(0), OFF, OFF, OFF))
    with pytest.raises(AssertionError):
        _emit(lambda I: I.exp("param0", VReg(0), OFF, OFF, OFF))   # removed on gfx11
    with pytest.raises(AssertionError):
        _emit(lambda I: I.exp("mrt0", SReg(0), OFF, OFF, OFF))
    with pytest.raises(TypeError):  # gfx11 has no compr/vm bits
        _emit(lambda I: I.exp("mrt0", VReg(0), VReg(1), OFF, OFF, compr=1))


# LDSDIR (ISA 15 LDSDIR / 12.2): one pin per instruction + field checks.
def test_lds_param_load():
    def body(I):
        I.lds_param_load(VReg(1), 0, "x")
        I.lds_param_load(VReg(1), 32, "w", wait_vdst=15)
        I.lds_param_load(VReg(2), 11, "y", wait_vdst=0)
    _check(body, [
        "lds_param_load v1, attr0.x",
        "lds_param_load v1, attr32.w wait_vdst:15",
        "lds_param_load v2, attr11.y wait_vdst:0",
    ])


def test_lds_direct_load():
    def body(I):
        I.lds_direct_load(VReg(1))
        I.lds_direct_load(VReg(4), wait_vdst=3)
    _check(body, ["lds_direct_load v1", "lds_direct_load v4 wait_vdst:3"])


def test_ldsdir_fields_match_isa():
    # attr32.w -> ATTR[15:10]=32, ATTR_CHAN[9:8]=3; wait_vdst:15 -> WAIT_VA[19:16]=15.
    enc = _encodings(_emit(lambda I: (I.lds_param_load(VReg(1), 32, "w"),
                                      I.lds_param_load(VReg(1), 0, "x", wait_vdst=15))))
    w = {k: [int(x, 16) for x in e.strip("[]").split(",")] for k, e in enc.items()}
    a = next(b for k, b in w.items() if "attr32.w" in k)
    word = a[0] | a[1] << 8 | a[2] << 16
    assert (word >> 10) & 0x3F == 32 and (word >> 8) & 0x3 == 3, a
    b = next(b for k, b in w.items() if "wait_vdst:15" in k)
    assert ((b[0] | b[1] << 8 | b[2] << 16) >> 16) & 0xF == 15, b


def test_ldsdir_rejects_out_of_range():
    with pytest.raises(AssertionError):
        _emit(lambda I: I.lds_param_load(VReg(1), 33, "x"))
    with pytest.raises(AssertionError):
        _emit(lambda I: I.lds_param_load(VReg(1), 0, "q"))
    with pytest.raises(AssertionError):
        _emit(lambda I: I.lds_direct_load(VReg(1), wait_vdst=16))


# Typed gfx11 MUBUF load/store signatures (ISA 15 MUBUF): offen/idxen/offset/glc/slc/dlc/tfe.
def test_mubuf_typed_signature():
    vr = lambda a, n: [VReg(a + i) for i in range(n)]
    srd = [SReg(i) for i in range(4)]

    def body(I):
        I.buffer_load_b32(VReg(0), VReg(1), srd, SReg(4), offen=1, offset=4095)
        I.buffer_load_b32(VReg(0), VReg(1), srd, SReg(4), idxen=1)
        I.buffer_load_b32(VReg(0), vr(2, 2), srd, SReg(4), idxen=1, offen=1)
        I.buffer_load_b32(VReg(0), OFF, srd, SReg(4), offset=16)
        I.buffer_load_b32(VReg(0), VReg(1), srd, SReg(4), offen=1, glc=1, slc=1, dlc=1)
        I.buffer_load_b32(vr(0, 2), VReg(1), srd, SReg(4), offen=1, tfe=1)
        I.buffer_load_b128(vr(4, 5), VReg(1), srd, 0, offen=1, tfe=1)
        I.buffer_store_b32(VReg(0), VReg(1), srd, SReg(4), offen=1, offset=8, glc=1, slc=1, dlc=1)
        I.buffer_store_b128(vr(4, 4), VReg(1), srd, 0, offen=1, dlc=1)
    _check(body, [
        "buffer_load_b32 v0, v1, s[0:3], s4 offen offset:4095",
        "buffer_load_b32 v0, v1, s[0:3], s4 idxen",
        "buffer_load_b32 v0, v[2:3], s[0:3], s4 idxen offen",
        "buffer_load_b32 v0, off, s[0:3], s4 offset:16",
        "buffer_load_b32 v0, v1, s[0:3], s4 offen glc slc dlc",
        "buffer_load_b32 v[0:1], v1, s[0:3], s4 offen tfe",
        "buffer_load_b128 v[4:8], v1, s[0:3], 0x0 offen tfe",
        "buffer_store_b32 v0, v1, s[0:3], s4 offen offset:8 glc slc dlc",
        "buffer_store_b128 v[4:7], v1, s[0:3], 0x0 offen dlc",
    ])


def test_mubuf_cache_bits_match_isa():
    # GLC[14], DLC[13], SLC[12], OFFSET[11:0] (ISA 15 MUBUF)
    srd = [SReg(i) for i in range(4)]
    enc = _encodings(_emit(lambda I: (
        I.buffer_load_b32(VReg(0), VReg(1), srd, SReg(4), offen=1, offset=4095, glc=1),
        I.buffer_load_b32(VReg(0), VReg(1), srd, SReg(4), offen=1, slc=1),
        I.buffer_load_b32(VReg(0), VReg(1), srd, SReg(4), offen=1, dlc=1))))
    lo = {k: (lambda b: b[0] | b[1] << 8)([int(x, 16) for x in e.strip("[]").split(",")]) for k, e in enc.items()}
    g = next(v for k, v in lo.items() if "glc" in k)
    assert g & 0xFFF == 4095 and (g >> 14) & 1 == 1, hex(g)
    assert (next(v for k, v in lo.items() if " slc" in k) >> 12) & 1 == 1
    assert (next(v for k, v in lo.items() if " dlc" in k) >> 13) & 1 == 1


def test_mubuf_rejects_invalid():
    srd = [SReg(i) for i in range(4)]
    with pytest.raises(AssertionError):  # llvm-mc silently truncates 4096 -> 0
        _emit(lambda I: I.buffer_load_b32(VReg(0), VReg(1), srd, SReg(4), offen=1, offset=4096))
    with pytest.raises(AssertionError):  # tfe needs N+1 destination VGPRs
        _emit(lambda I: I.buffer_load_b32(VReg(0), VReg(1), srd, SReg(4), offen=1, tfe=1))
    with pytest.raises(AssertionError):  # VGPR vaddr needs offen/idxen
        _emit(lambda I: I.buffer_load_b32(VReg(0), VReg(1), srd, SReg(4)))
    with pytest.raises(TypeError):  # gfx940 names are gone
        _emit(lambda I: I.buffer_load_b32(VReg(0), VReg(1), srd, SReg(4), offen=1, sc0=1))
    with pytest.raises(TypeError):  # no tfe on stores (llvm-mc rejects)
        _emit(lambda I: I.buffer_store_b32(VReg(0), VReg(1), srd, SReg(4), offen=1, tfe=1))


# buffer_gl0_inv / buffer_gl1_inv (ISA 16-MUBUF ops 43/44): no operands.
def test_buffer_gl_inv():
    def body(I):
        I.buffer_gl0_inv()
        I.buffer_gl1_inv()
    _check(body, ["buffer_gl0_inv", "buffer_gl1_inv"])
    enc = _encodings(_emit(body))
    assert enc["buffer_gl0_inv"] == "[0x00,0x00,0xac,0xe0,0x00,0x00,0x00,0x00]", enc
    assert enc["buffer_gl1_inv"] == "[0x00,0x00,0xb0,0xe0,0x00,0x00,0x00,0x00]", enc


# gfx11 MUBUF atomics: typed signature; GLC = return pre-op value (ISA 15 MUBUF).
def test_mubuf_atomics():
    vr = lambda a, n: [VReg(a + i) for i in range(n)]
    srd = [SReg(i) for i in range(4)]

    def body(I):
        I.buffer_atomic_add_u32(VReg(0), VReg(1), srd, SReg(4), offen=1, glc=1)
        I.buffer_atomic_add_u32(VReg(0), VReg(1), srd, SReg(4), offen=1, slc=1, dlc=1)
        I.buffer_atomic_add_u64(vr(0, 2), VReg(2), srd, SReg(4), offen=1, offset=8, glc=1, slc=1)
        I.buffer_atomic_cmpswap_b32(vr(0, 2), VReg(2), srd, SReg(4), offen=1, glc=1)
        I.buffer_atomic_cmpswap_b64(vr(0, 4), VReg(4), srd, SReg(4), offen=1, glc=1)
        I.buffer_atomic_csub_u32(VReg(0), VReg(1), srd, SReg(4), offen=1, glc=1)
        I.buffer_atomic_add_f32(VReg(0), OFF, srd, SReg(4), offset=4)
        I.buffer_atomic_cmpswap_f32(vr(0, 2), VReg(2), srd, SReg(4), offen=1, glc=1)
        I.buffer_atomic_max_i64(vr(0, 2), vr(2, 2), srd, SReg(4), idxen=1, offen=1)
    _check(body, [
        "buffer_atomic_add_u32 v0, v1, s[0:3], s4 offen glc",
        "buffer_atomic_add_u32 v0, v1, s[0:3], s4 offen slc dlc",
        "buffer_atomic_add_u64 v[0:1], v2, s[0:3], s4 offen offset:8 glc slc",
        "buffer_atomic_cmpswap_b32 v[0:1], v2, s[0:3], s4 offen glc",
        "buffer_atomic_cmpswap_b64 v[0:3], v4, s[0:3], s4 offen glc",
        "buffer_atomic_csub_u32 v0, v1, s[0:3], s4 offen glc",
        "buffer_atomic_add_f32 v0, off, s[0:3], s4 offset:4",
        "buffer_atomic_cmpswap_f32 v[0:1], v2, s[0:3], s4 offen glc",
        "buffer_atomic_max_i64 v[0:1], v[2:3], s[0:3], s4 idxen offen",
    ])


def test_mubuf_atomics_reject_wrong_width_and_tfe():
    srd = [SReg(i) for i in range(4)]
    with pytest.raises(AssertionError):  # cmpswap_b64 needs 4 VGPRs
        _emit(lambda I: I.buffer_atomic_cmpswap_b64([VReg(0), VReg(1)], VReg(4), srd, SReg(4), offen=1))
    with pytest.raises(TypeError):
        _emit(lambda I: I.buffer_atomic_add_u32(VReg(0), VReg(1), srd, SReg(4), offen=1, tfe=1))


# Typed gfx11 MTBUF (tbuffer_*): MUBUF fields + FORMAT[25:19] (ISA 15 MTBUF).
def test_mtbuf_typed_signature():
    vr = lambda a, n: [VReg(a + i) for i in range(n)]
    srd = [SReg(i) for i in range(4)]

    def body(I):
        I.tbuffer_load_format_x(VReg(0), VReg(1), srd, SReg(4), format=22, offen=1)
        I.tbuffer_load_format_xyzw(vr(0, 4), VReg(1), srd, SReg(4), format=77, offen=1, offset=4, glc=1, slc=1, dlc=1)
        I.tbuffer_load_d16_format_xyzw(vr(0, 2), VReg(1), srd, SReg(4), format=22, offen=1)
        I.tbuffer_load_d16_format_x(VReg(0), vr(2, 2), srd, SReg(4), format=1, idxen=1, offen=1)
        I.tbuffer_store_format_xy(vr(0, 2), VReg(1), srd, SReg(4), format=22, offen=1)
        I.tbuffer_store_d16_format_xyz(vr(0, 2), OFF, srd, SReg(4), format=22, offset=16)
        I.tbuffer_load_format_x(VReg(0), VReg(1), srd, SReg(4), offen=1)
    _check(body, [
        "tbuffer_load_format_x v0, v1, s[0:3], s4 format:22 offen",
        "tbuffer_load_format_xyzw v[0:3], v1, s[0:3], s4 format:77 offen offset:4 glc slc dlc",
        "tbuffer_load_d16_format_xyzw v[0:1], v1, s[0:3], s4 format:22 offen",
        "tbuffer_load_d16_format_x v0, v[2:3], s[0:3], s4 format:1 idxen offen",
        "tbuffer_store_format_xy v[0:1], v1, s[0:3], s4 format:22 offen",
        "tbuffer_store_d16_format_xyz v[0:1], off, s[0:3], s4 format:22 offset:16",
        "tbuffer_load_format_x v0, v1, s[0:3], s4 offen",
    ])


def test_mtbuf_format_field_matches_isa():
    srd = [SReg(i) for i in range(4)]
    enc = _encodings(_emit(lambda I: I.tbuffer_load_format_x(VReg(0), VReg(1), srd, SReg(4), format=77, offen=1)))
    b = [int(x, 16) for x in next(iter(enc.values())).strip("[]").split(",")]
    assert ((b[0] | b[1] << 8 | b[2] << 16 | b[3] << 24) >> 19) & 0x7F == 77, b


def test_mtbuf_rejects_invalid():
    srd = [SReg(i) for i in range(4)]
    with pytest.raises(AssertionError):
        _emit(lambda I: I.tbuffer_load_format_x(VReg(0), VReg(1), srd, SReg(4), format=128, offen=1))
    with pytest.raises(TypeError):  # llvm-mc 20 cannot assemble tfe on gfx11 tbuffer
        _emit(lambda I: I.tbuffer_load_format_x([VReg(0), VReg(1)], VReg(1), srd, SReg(4), format=22, offen=1, tfe=1))


# MIMG M1 (no sampler): ISA 10 Table 48 / 15 MIMG. One pin per instruction.
_SR8 = [SReg(8 + i) for i in range(8)]
_SR12 = [SReg(12 + i) for i in range(8)]


def _vr(a, n):
    return [VReg(a + i) for i in range(n)]


_M1_CASES = {
    "image_load": (lambda I: I.image_load(_vr(5, 2), VReg(1), _SR8, 0x3, "1D"),
                   "image_load v[5:6], v1, s[8:15] dmask:0x3 dim:SQ_RSRC_IMG_1D"),
    "image_load_mip": (lambda I: I.image_load_mip(_vr(5, 4), _vr(1, 3), _SR8, 0xF, "2D", glc=1, slc=1, dlc=1),
                       "image_load_mip v[5:8], v[1:3], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_2D glc slc dlc"),
    "image_load_pck": (lambda I: I.image_load_pck(_vr(5, 2), VReg(1), _SR8, 0x3, 0),
                       "image_load_pck v[5:6], v1, s[8:15] dmask:0x3 dim:SQ_RSRC_IMG_1D"),
    "image_load_pck_sgn": (lambda I: I.image_load_pck_sgn(VReg(5), _vr(1, 2), _SR8, 0x1, "2D"),
                           "image_load_pck_sgn v5, v[1:2], s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_2D"),
    "image_load_mip_pck": (lambda I: I.image_load_mip_pck(_vr(5, 3), _vr(1, 3), _SR8, 0x7, "1D_ARRAY"),
                           "image_load_mip_pck v[5:7], v[1:3], s[8:15] dmask:0x7 dim:SQ_RSRC_IMG_1D_ARRAY"),
    "image_load_mip_pck_sgn": (lambda I: I.image_load_mip_pck_sgn(VReg(5), _vr(1, 2), _SR8, 0x8, "1D"),
                               "image_load_mip_pck_sgn v5, v[1:2], s[8:15] dmask:0x8 dim:SQ_RSRC_IMG_1D"),
    "image_msaa_load": (lambda I: I.image_msaa_load(_vr(5, 2), _vr(1, 3), _SR8, 0x1, "2D_MSAA", d16=1),
                        "image_msaa_load v[5:6], v[1:3], s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_2D_MSAA d16"),
    "image_get_resinfo": (lambda I: I.image_get_resinfo(_vr(5, 4), VReg(1), _SR8, 0xF, "CUBE"),
                          "image_get_resinfo v[5:8], v1, s[8:15] dmask:0xf dim:SQ_RSRC_IMG_CUBE"),
    "image_store": (lambda I: I.image_store(_vr(1, 2), VReg(2), _SR12, 0x3, "1D", a16=1),
                    "image_store v[1:2], v2, s[12:19] dmask:0x3 dim:SQ_RSRC_IMG_1D unorm a16"),
    "image_store_mip": (lambda I: I.image_store_mip(_vr(0, 2), _vr(2, 3), _SR12, 0xF, "2D", d16=1),
                        "image_store_mip v[0:1], v[2:4], s[12:19] dmask:0xf dim:SQ_RSRC_IMG_2D unorm d16"),
    "image_store_pck": (lambda I: I.image_store_pck(VReg(1), VReg(2), _SR12, 0x1, "1D"),
                        "image_store_pck v1, v2, s[12:19] dmask:0x1 dim:SQ_RSRC_IMG_1D unorm"),
    "image_store_mip_pck": (lambda I: I.image_store_mip_pck(_vr(0, 4), [VReg(4), VReg(9), VReg(6), VReg(11)], _SR12, 0xF, "2D_ARRAY"),
                            "image_store_mip_pck v[0:3], [v4, v9, v6, v11], s[12:19] dmask:0xf dim:SQ_RSRC_IMG_2D_ARRAY unorm"),
}


@pytest.mark.parametrize("op", sorted(_M1_CASES))
def test_mimg_m1(op):
    body, expect = _M1_CASES[op]
    _check(body, [expect])


def test_mimg_m1_tfe_and_nsa():
    def body(I):
        I.image_load(_vr(5, 5), _vr(1, 2), _SR8, 0xF, "2D", tfe=1)
        I.image_load(_vr(5, 2), [VReg(1), VReg(3)], _SR8, 0x3, "2D")
    _check(body, ["image_load v[5:9], v[1:2], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_2D tfe",
                  "image_load v[5:6], [v1, v3], s[8:15] dmask:0x3 dim:SQ_RSRC_IMG_2D"])


def test_mimg_fields_match_isa():
    # DIM[4:2], UNRM[7], DMASK[11:8] (ISA 15 MIMG)
    enc = _encodings(_emit(lambda I: I.image_store(_vr(0, 3), _vr(4, 3), _SR12, 0xB, "2D_ARRAY")))
    b = [int(x, 16) for x in next(iter(enc.values())).strip("[]").split(",")]
    w = b[0] | b[1] << 8
    assert (w >> 2) & 7 == 5 and (w >> 7) & 1 == 1 and (w >> 8) & 0xF == 0xB, hex(w)


def test_mimg_m1_rejects_invalid():
    with pytest.raises(AssertionError):  # UNRM must be 1 for stores (llvm-mc would accept 0)
        _emit(lambda I: I.image_store(VReg(1), VReg(2), _SR12, 0x1, "1D", unorm=0))
    with pytest.raises(AssertionError):  # data width vs dmask
        _emit(lambda I: I.image_load(VReg(5), VReg(1), _SR8, 0x3, "1D"))
    with pytest.raises(AssertionError):  # d16 not on the ISA list
        _emit(lambda I: I.image_load_pck(VReg(5), VReg(1), _SR8, 0x1, "1D", d16=1))
    with pytest.raises(AssertionError):  # msaa_load: single-bit dmask
        _emit(lambda I: I.image_msaa_load(_vr(5, 4), _vr(1, 3), _SR8, 0x3, "2D_MSAA"))
    with pytest.raises(AssertionError):  # 4-SGPR T# (r128) not assemblable
        _emit(lambda I: I.image_load(VReg(5), VReg(1), _SR8[:4], 0x1, "1D"))
    with pytest.raises(AssertionError):  # >5 NSA components
        _emit(lambda I: I.image_load(VReg(5), [VReg(1), VReg(3), VReg(5), VReg(7), VReg(9), VReg(11)], _SR8, 0x1, "3D"))
    with pytest.raises(AssertionError):  # bad dim
        _emit(lambda I: I.image_load(VReg(5), VReg(1), _SR8, 0x1, "4D"))
    with pytest.raises(TypeError):  # lwe is open (ISA vs llvm sizing), not offered
        _emit(lambda I: I.image_load(VReg(5), VReg(1), _SR8, 0x1, "1D", lwe=1))


# MIMG M2 atomics (ISA 10: dmask 0x1/0x3/0xf by width and cmpswap; GLC = return; UNRM=1).
_M2_OPS = ['add', 'and', 'cmpswap', 'dec', 'inc', 'or', 'smax', 'smin', 'sub', 'swap', 'umax', 'umin', 'xor']


@pytest.mark.parametrize("op", _M2_OPS)
def test_mimg_m2_atomic(op):
    name = "image_atomic_" + op
    if op == "cmpswap":
        body = lambda I: (getattr(I, name)(_vr(0, 2), VReg(2), _SR12, 0x3, "1D", glc=1),
                          getattr(I, name)(_vr(0, 4), _vr(4, 2), _SR12, 0xF, "2D"))
        exp = [name + " v[0:1], v2, s[12:19] dmask:0x3 dim:SQ_RSRC_IMG_1D unorm glc",
               name + " v[0:3], v[4:5], s[12:19] dmask:0xf dim:SQ_RSRC_IMG_2D unorm"]
    else:
        body = lambda I: (getattr(I, name)(VReg(1), VReg(2), _SR12, 0x1, "1D", glc=1, slc=1),
                          getattr(I, name)(_vr(0, 2), _vr(4, 2), _SR12, 0x3, "2D"))
        exp = [name + " v1, v2, s[12:19] dmask:0x1 dim:SQ_RSRC_IMG_1D unorm glc slc",
               name + " v[0:1], v[4:5], s[12:19] dmask:0x3 dim:SQ_RSRC_IMG_2D unorm"]
    _check(body, exp)


def test_mimg_m2_rejects_invalid():
    with pytest.raises(AssertionError):  # 32-bit cmpswap is 0x3, not 0x1
        _emit(lambda I: I.image_atomic_cmpswap(VReg(1), VReg(2), _SR12, 0x1, "1D"))
    with pytest.raises(AssertionError):  # 0x7 is not a valid atomic dmask (llvm-mc would accept)
        _emit(lambda I: I.image_atomic_add(_vr(0, 3), VReg(2), _SR12, 0x7, "1D"))
    with pytest.raises(AssertionError):
        _emit(lambda I: I.image_atomic_add(VReg(1), VReg(2), _SR12, 0x1, "1D", unorm=0))


# MIMG M3 sampler ops: one pin per instruction (2D). The address count is
# derived from the ISA rule: 2 coords, +1 each for o/b/c/l/cl, +4 gradients
# for d, packed to 2 with g16. Verified accepted by llvm-mc for all 57.
_M3_OPS = ['image_gather4', 'image_gather4_b', 'image_gather4_b_cl', 'image_gather4_c', 'image_gather4_c_b', 'image_gather4_c_b_cl', 'image_gather4_c_cl', 'image_gather4_c_l', 'image_gather4_cl', 'image_gather4_c_lz', 'image_gather4_c_lz_o', 'image_gather4h', 'image_gather4_l', 'image_gather4_lz', 'image_gather4_lz_o', 'image_gather4_o', 'image_get_lod', 'image_sample', 'image_sample_b', 'image_sample_b_cl', 'image_sample_b_cl_o', 'image_sample_b_o', 'image_sample_c', 'image_sample_c_b', 'image_sample_c_b_cl', 'image_sample_c_b_cl_o', 'image_sample_c_b_o', 'image_sample_c_cl', 'image_sample_c_cl_o', 'image_sample_c_d', 'image_sample_c_d_cl', 'image_sample_c_d_cl_g16', 'image_sample_c_d_cl_o', 'image_sample_c_d_cl_o_g16', 'image_sample_c_d_g16', 'image_sample_c_d_o', 'image_sample_c_d_o_g16', 'image_sample_c_l', 'image_sample_cl', 'image_sample_c_l_o', 'image_sample_cl_o', 'image_sample_c_lz', 'image_sample_c_lz_o', 'image_sample_c_o', 'image_sample_d', 'image_sample_d_cl', 'image_sample_d_cl_g16', 'image_sample_d_cl_o', 'image_sample_d_cl_o_g16', 'image_sample_d_g16', 'image_sample_d_o', 'image_sample_d_o_g16', 'image_sample_l', 'image_sample_l_o', 'image_sample_lz', 'image_sample_lz_o', 'image_sample_o']
_SS = [SReg(12 + i) for i in range(4)]


def _m3_addr(op):
    parts = op.replace("image_", "").split("_")[1:]
    c = 2 + sum(1 for x in parts if x in ("o", "b", "c", "l", "cl")) + (4 if "d" in parts else 0)
    return c - (2 if "g16" in parts else 0)


@pytest.mark.parametrize("op", _M3_OPS)
def test_mimg_m3_sampler(op):
    a = _m3_addr(op)
    gather = op.startswith("image_gather4")
    vd = _vr(0, 4) if gather else VReg(0)
    dst = "v[0:3]" if gather else "v0"
    _check(lambda I: getattr(I, op)(vd, _vr(4, a), _SR8, _SS, 0x1, "2D"),
           [f"{op} {dst}, v[4:{4 + a - 1}], s[8:15], s[12:15] dmask:0x1 dim:SQ_RSRC_IMG_2D"])


def test_mimg_m3_modifiers():
    def body(I):
        I.image_sample(_vr(0, 3), _vr(4, 2), _SR8, _SS, 0x3, "2D", tfe=1)
        I.image_sample_lz(_vr(0, 2), _vr(4, 2), _SR8, _SS, 0x7, "2D", d16=1, unorm=1, glc=1, slc=1, dlc=1)
        I.image_gather4(_vr(0, 2), [VReg(4), VReg(9)], _SR8, _SS, 0x4, "2D", d16=1)
        I.image_sample(VReg(0), VReg(4), _SR8, _SS, 0x1, "2D", a16=1)
        I.image_get_lod(_vr(0, 2), _vr(4, 2), _SR8, _SS, 0x3, "2D")
    _check(body, [
        "image_sample v[0:2], v[4:5], s[8:15], s[12:15] dmask:0x3 dim:SQ_RSRC_IMG_2D tfe",
        "image_sample_lz v[0:1], v[4:5], s[8:15], s[12:15] dmask:0x7 dim:SQ_RSRC_IMG_2D unorm glc slc dlc d16",
        "image_gather4 v[0:1], [v4, v9], s[8:15], s[12:15] dmask:0x4 dim:SQ_RSRC_IMG_2D d16",
        "image_sample v0, v4, s[8:15], s[12:15] dmask:0x1 dim:SQ_RSRC_IMG_2D a16",
        "image_get_lod v[0:1], v[4:5], s[8:15], s[12:15] dmask:0x3 dim:SQ_RSRC_IMG_2D",
    ])


def test_mimg_m3_rejects_invalid():
    with pytest.raises(AssertionError):  # gather4: single-bit dmask
        _emit(lambda I: I.image_gather4(_vr(0, 4), _vr(4, 2), _SR8, _SS, 0x3, "2D"))
    with pytest.raises(AssertionError):  # d16 on gather4 variants is OPEN (ISA list names only IMAGE_GATHER4)
        _emit(lambda I: I.image_gather4_lz(_vr(0, 2), _vr(4, 2), _SR8, _SS, 0x1, "2D", d16=1))
    with pytest.raises(AssertionError):  # d16 not on get_lod
        _emit(lambda I: I.image_get_lod(VReg(0), _vr(4, 2), _SR8, _SS, 0x1, "2D", d16=1))
    with pytest.raises(AssertionError):  # S# is 4 SGPRs
        _emit(lambda I: I.image_sample(VReg(0), _vr(4, 2), _SR8, _SR8, 0x1, "2D"))


# MIMG M4 ray tracing (ISA 10.9, Table 53).
def test_mimg_m4_bvh():
    S4 = [SReg(12 + i) for i in range(4)]

    def body(I):
        I.image_bvh_intersect_ray(_vr(0, 4), _vr(4, 11), S4)
        I.image_bvh_intersect_ray(_vr(0, 4), _vr(4, 8), S4, a16=1)
        I.image_bvh_intersect_ray(_vr(0, 4), [VReg(4), VReg(5), _vr(6, 3), _vr(20, 3), _vr(30, 3)], S4)
        I.image_bvh64_intersect_ray(_vr(0, 4), _vr(4, 12), S4)
        I.image_bvh64_intersect_ray(_vr(0, 4), [_vr(4, 2), VReg(6), _vr(7, 3), _vr(20, 3)], S4, a16=1)
    _check(body, [
        "image_bvh_intersect_ray v[0:3], v[4:14], s[12:15]",
        "image_bvh_intersect_ray v[0:3], v[4:11], s[12:15] a16",
        "image_bvh_intersect_ray v[0:3], [v4, v5, v[6:8], v[20:22], v[30:32]], s[12:15]",
        "image_bvh64_intersect_ray v[0:3], v[4:15], s[12:15]",
        "image_bvh64_intersect_ray v[0:3], [v[4:5], v6, v[7:9], v[20:22]], s[12:15] a16",
    ])


def test_mimg_m4_rejects_invalid():
    S4 = [SReg(12 + i) for i in range(4)]
    with pytest.raises(AssertionError):  # a16 needs 8, not 11
        _emit(lambda I: I.image_bvh_intersect_ray(_vr(0, 4), _vr(4, 11), S4, a16=1))
    with pytest.raises(AssertionError):  # 8-SGPR T# not supported (R128=1)
        _emit(lambda I: I.image_bvh_intersect_ray(_vr(0, 4), _vr(4, 11), _SR8))
    with pytest.raises(TypeError):  # no tfe/d16/cache bits on BVH
        _emit(lambda I: I.image_bvh_intersect_ray(_vr(0, 4), _vr(4, 11), S4, tfe=1))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
