# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Pins for rdna4 (gfx1201) facade gaps (audit after rdna3.5 gaps A-D).

Each test authors instructions through the generated RDNA3_5 facade inside a
@kernel, emits assembly with AsmFile, checks the emitted text, and assembles it
with ``llvm-mc -mcpu=gfx1201 -filetype=obj`` (the acceptance check). The llvm-mc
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
from superasm.gen.rdna4_isa import RDNA4, Function, kernel  # noqa: E402
from superasm.operands import NULL, OFF  # noqa: E402
from superasm.regs import SReg, VReg, VccLo, abs, neg  # noqa: E402

VCC_LO = VccLo()

from int8_dot4 import gfx11_finalize  # noqa: E402


def _llvm_mc() -> str | None:
    return os.getenv("LLVM_MC") or shutil.which("llvm-mc")


def _emit(body) -> str:
    @kernel(on_finalize=gfx11_finalize)
    def frag(func: Function):
        I = RDNA4(func)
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
            [mc, "-triple=amdgcn-amd-amdhsa", "-mcpu=gfx1201", "-filetype=obj", src, "-o", os.path.join(d, "k.o")],
            capture_output=True, text=True,
        )
        assert r.returncode == 0, r.stderr


def _check(body, expected: list[str]) -> None:
    asm = _emit(body)
    lines = [ln.strip() for ln in asm.splitlines()]
    for e in expected:
        assert e in lines, f"missing {e!r}; emitted: {[ln for ln in lines if ln.startswith(('v_', 's_', 'buffer_', 'global_', 'ds_')) and ln != 's_endpgm']}"
    _assemble(asm)


# Inherited from rdna3.5 via the shared selectors: C (wave32 carry / lane mask), A (s_version), D.
def test_rdna4_c_carry_and_lane_mask_wave32():
    v, s = VReg, SReg

    def body(I):
        I.v_add_co_u32_e64(v(0), VCC_LO, v(2), v(4))
        I.v_add_co_ci_u32_e64(v(1), NULL, v(3), v(5), s(10))
        I.v_sub_co_u32_e64(v(8), s(11), v(2), v(4))
        I.v_cndmask_b32_e64(v(5), v(1), v(2), s(3))
        I.v_cndmask_b16(v(5), v(1), v(2), VCC_LO)
    _check(body, [
        "v_add_co_u32_e64 v0, vcc_lo, v2, v4",
        "v_add_co_ci_u32_e64 v1, null, v3, v5, s10",
        "v_sub_co_u32_e64 v8, s11, v2, v4",
        "v_cndmask_b32_e64 v5, v1, v2, s3",
        "v_cndmask_b16 v5, v1, v2, vcc_lo",
    ])


def test_rdna4_d_gfx11_names_present_in_gfx12():
    v, s = VReg, SReg

    def body(I):
        I.v_xor3_b32(v(5), v(1), v(2), s(3))
        I.v_maxmin_i32(v(5), v(1), v(2), s(3))
        I.v_minmax_u32(v(5), v(1), v(2), v(3))
        I.v_add_nc_i32(v(5), v(1), v(2), clamp=1)
        I.v_sub_nc_u16(v(5), v(1), v(2))
        I.v_and_b16(v(5), v(1), v(2))
        I.v_cvt_pk_norm_i16_f32(v(5), v(1), v(2))
        I.v_mullit_f32(v(5), v(1), v(2), s(3))
        I.v_dot2_f16_f16(v(5), v(1), v(2), v(3))
        I.v_fma_mix_f32(v(5), v(1), v(2), v(3), op_sel_hi=[1, 1, 1])
        I.s_version(0x1234)
    _check(body, [
        "v_xor3_b32 v5, v1, v2, s3",
        "v_maxmin_i32 v5, v1, v2, s3",
        "v_minmax_u32 v5, v1, v2, v3",
        "v_add_nc_i32 v5, v1, v2 clamp",
        "v_sub_nc_u16 v5, v1, v2",
        "v_and_b16 v5, v1, v2",
        "v_cvt_pk_norm_i16_f32 v5, v1, v2",
        "v_mullit_f32 v5, v1, v2, s3",
        "v_dot2_f16_f16 v5, v1, v2, v3",
        "v_fma_mix_f32 v5, v1, v2, v3 op_sel_hi:[1, 1, 1]",
        "s_version 4660",
    ])


def test_rdna4_wmma_not_bound_to_gfx11_shapes():
    # gfx12 WMMA shapes differ, so class B stays open on rdna4 and no facade method exists.
    assert not hasattr(RDNA4, "v_wmma_i32_16x16x16_iu8")
    assert not hasattr(RDNA4, "v_wmma_f32_16x16x16_f16")


# gfx12 split-counter waits take a uimm16 (they were SOPP_none before).
def test_rdna4_a_gfx12_waits_take_simm16():
    def body(I):
        for n in ("s_wait_loadcnt", "s_wait_storecnt", "s_wait_samplecnt", "s_wait_bvhcnt", "s_wait_expcnt",
                  "s_wait_dscnt", "s_wait_kmcnt", "s_wait_loadcnt_dscnt", "s_wait_storecnt_dscnt", "s_wait_alu"):
            getattr(I, n)(0)
        I.s_wait_loadcnt(0x1234)
        I.s_wait_event(0x3141)
    _check(body, [
        "s_wait_loadcnt 0", "s_wait_storecnt 0", "s_wait_samplecnt 0", "s_wait_bvhcnt 0",
        "s_wait_expcnt 0", "s_wait_dscnt 0", "s_wait_kmcnt 0", "s_wait_loadcnt_dscnt 0",
        "s_wait_storecnt_dscnt 0", "s_wait_alu 0", "s_wait_loadcnt 4660", "s_wait_event 12609",
    ])


# gfx12 table-driven memory emitters resolve at call time (they raised
# AttributeError on `rdna4._impl` before). Modifier-free forms only: see the
# next test.
def _vr(a, n):
    return [VReg(a + i) for i in range(n)]


def _sr(a, n):
    return [SReg(a + i) for i in range(n)]


def test_rdna4_memory_emitters_resolve():
    def body(I):
        I.buffer_load_b128(_vr(0, 4), OFF, _sr(0, 4), SReg(5))
        I.buffer_load_b32(VReg(4), OFF, _sr(0, 4), SReg(5))
        I.buffer_store_b32(VReg(4), OFF, _sr(0, 4), SReg(5))
        I.global_load_b128(_vr(0, 4), _vr(4, 2), OFF)
        I.global_store_b32(_vr(4, 2), VReg(0), OFF)
        I.ds_load_b32(VReg(0), VReg(1))
        I.ds_store_b32(VReg(1), VReg(0))
        I._function.set_lds_size(64)  # the finalizer requires an LDS allocation when DS ops are used
    _check(body, [
        "buffer_load_b128 v[0:3], off, s[0:3], s5",
        "buffer_load_b32 v4, off, s[0:3], s5",
        "buffer_store_b32 v4, off, s[0:3], s5",
        "global_load_b128 v[0:3], v[4:5], off",
        "global_store_b32 v[4:5], v0, off",
        "ds_load_b32 v0, v1",
        "ds_store_b32 v1, v0",
    ])


def test_rdna4_memory_modifiers_still_missing():
    # Open gap (the gfx12 analogue of rec's E1/E2): offen/idxen, offset:, th:, scope:
    # are not in the generated signatures. Pinned so that closing the gap flips this test.
    import inspect
    params = inspect.signature(RDNA4.buffer_load_b128).parameters
    assert not ({"offen", "offset", "th", "scope"} & set(params))


# gfx12-new family 1: IEEE maximum/minimum (2-src, 3-src, maximumminimum, f16/f32/f64).
def test_rdna4_g1_ieee_maximum_minimum():
    v, s = VReg, SReg

    def body(I):
        I.v_maximum3_f32(v(5), neg(v(1)), abs(v(2)), s(3), clamp=1, mul=2)
        I.v_minimum3_f32(v(5), v(1), v(2), v(3))
        I.v_maximumminimum_f32(v(5), v(1), v(2), v(3), div=2)
        I.v_minimummaximum_f32(v(5), v(1), v(2), s(3))
        I.v_maximum3_f16(v(5), v(1), v(2), v(3), op_sel=[1, 0, 0, 0], clamp=1)
        I.v_minimum3_f16(v(5), v(1), v(2), v(3))
        I.v_maximumminimum_f16(v(5), v(1), v(2), v(3), mul=2)
        I.v_minimummaximum_f16(v(5), neg(v(1)), v(2), v(3))
        I.v_maximum_f32(v(5), neg(v(1)), abs(v(2)), clamp=1)
        I.v_minimum_f32(v(5), v(1), s(2), mul=2)
        I.v_maximum_f16(v(5), v(1), v(2), op_sel=[1, 0, 0], clamp=1)
        I.v_minimum_f16(v(5), v(1), v(2), div=2)
        I.v_maximum_f64([v(6), v(7)], [v(2), v(3)], [v(4), v(5)], clamp=1)
        I.v_minimum_f64([v(6), v(7)], [v(2), v(3)], [v(4), v(5)])
    _check(body, [
        "v_maximum3_f32 v5, neg(v1), abs(v2), s3 clamp mul:2",
        "v_minimum3_f32 v5, v1, v2, v3",
        "v_maximumminimum_f32 v5, v1, v2, v3 div:2",
        "v_minimummaximum_f32 v5, v1, v2, s3",
        "v_maximum3_f16 v5, v1, v2, v3 op_sel:[1, 0, 0, 0] clamp",
        "v_minimum3_f16 v5, v1, v2, v3",
        "v_maximumminimum_f16 v5, v1, v2, v3 mul:2",
        "v_minimummaximum_f16 v5, neg(v1), v2, v3",
        "v_maximum_f32 v5, neg(v1), abs(v2) clamp",
        "v_minimum_f32 v5, v1, s2 mul:2",
        "v_maximum_f16 v5, v1, v2 op_sel:[1, 0, 0] clamp",
        "v_minimum_f16 v5, v1, v2 div:2",
        "v_maximum_f64 v[6:7], v[2:3], v[4:5] clamp",
        "v_minimum_f64 v[6:7], v[2:3], v[4:5]",
    ])


# gfx12-new family 2: *_num_f* (3-op minNum/maxNum family).
def test_rdna4_g2_num_family():
    v, s = VReg, SReg

    def body(I):
        I.v_max3_num_f32(v(5), neg(v(1)), abs(v(2)), s(3), clamp=1)
        I.v_min3_num_f32(v(5), v(1), v(2), v(3), mul=2)
        I.v_med3_num_f32(v(5), v(1), v(2), s(3))
        I.v_maxmin_num_f32(v(5), v(1), v(2), v(3), div=2)
        I.v_minmax_num_f32(v(5), v(1), v(2), v(3))
        I.v_max3_num_f16(v(5), v(1), v(2), v(3), op_sel=[1, 1, 1, 1])
        I.v_min3_num_f16(v(5), v(1), v(2), v(3), clamp=1)
        I.v_med3_num_f16(v(5), neg(v(1)), v(2), v(3))
        I.v_maxmin_num_f16(v(5), v(1), v(2), s(3), mul=2)
        I.v_minmax_num_f16(v(5), v(1), v(2), v(3), op_sel=[0, 0, 0, 1])
        I.v_max_num_f32_e64(v(5), s(1), s(2), clamp=1)
        I.v_min_num_f32_e64(v(5), neg(v(1)), v(2), mul=2)
        I.v_max_num_f16_e64(v(5), v(1), v(2), mul=2)
        I.v_min_num_f16_e64(v(5), v(1), s(2), clamp=1)
        I.v_max_num_f64_e64([v(6), v(7)], [v(2), v(3)], [v(4), v(5)], div=2)
        I.v_min_num_f64_e64([v(6), v(7)], [v(2), v(3)], [v(4), v(5)])
    _check(body, [
        "v_max_num_f32_e64 v5, s1, s2 clamp",
        "v_min_num_f32_e64 v5, neg(v1), v2 mul:2",
        "v_max_num_f16_e64 v5, v1, v2 mul:2",
        "v_min_num_f16_e64 v5, v1, s2 clamp",
        "v_max_num_f64_e64 v[6:7], v[2:3], v[4:5] div:2",
        "v_min_num_f64_e64 v[6:7], v[2:3], v[4:5]",
        "v_max3_num_f32 v5, neg(v1), abs(v2), s3 clamp",
        "v_min3_num_f32 v5, v1, v2, v3 mul:2",
        "v_med3_num_f32 v5, v1, v2, s3",
        "v_maxmin_num_f32 v5, v1, v2, v3 div:2",
        "v_minmax_num_f32 v5, v1, v2, v3",
        "v_max3_num_f16 v5, v1, v2, v3 op_sel:[1, 1, 1, 1]",
        "v_min3_num_f16 v5, v1, v2, v3 clamp",
        "v_med3_num_f16 v5, neg(v1), v2, v3",
        "v_maxmin_num_f16 v5, v1, v2, s3 mul:2",
        "v_minmax_num_f16 v5, v1, v2, v3 op_sel:[0, 0, 0, 1]",
    ])


# gfx12-new family 3: pseudo-scalar transcendentals v_s_* (SGPR dst/src, RDNA4 ISA 7.10).
def test_rdna4_g3_pseudo_scalar_trans():
    s = SReg

    def body(I):
        I.v_s_exp_f32(s(5), s(1))
        I.v_s_log_f32(s(5), neg(s(1)), clamp=1)
        I.v_s_rcp_f32(s(5), abs(s(1)), mul=2)
        I.v_s_rsq_f32(s(5), 1.0)
        I.v_s_sqrt_f32(s(5), s(1), div=2)
        I.v_s_exp_f16(s(5), s(1))
        I.v_s_log_f16(s(5), neg(s(1)))
        I.v_s_rcp_f16(s(5), s(1), clamp=1)
        I.v_s_rsq_f16(s(5), abs(s(1)))
        I.v_s_sqrt_f16(s(5), s(1))
    _check(body, [
        "v_s_exp_f32 s5, s1",
        "v_s_log_f32 s5, neg(s1) clamp",
        "v_s_rcp_f32 s5, abs(s1) mul:2",
        "v_s_rsq_f32 s5, 1.0",
        "v_s_sqrt_f32 s5, s1 div:2",
        "v_s_exp_f16 s5, s1",
        "v_s_log_f16 s5, neg(s1)",
        "v_s_rcp_f16 s5, s1 clamp",
        "v_s_rsq_f16 s5, abs(s1)",
        "v_s_sqrt_f16 s5, s1",
    ])


def test_rdna4_g3_pseudo_scalar_trans_rejects_vgprs():
    with pytest.raises(AssertionError):
        _emit(lambda I: I.v_s_exp_f32(VReg(5), SReg(1)))
    with pytest.raises(AssertionError):
        _emit(lambda I: I.v_s_exp_f32(SReg(5), VReg(1)))


# gfx12-new family 4: permlane. v_permlane16/x16 are inherited from rdna3.5,
# and the _var forms are added here (OPSEL = [FI, BOUND_CTRL] per ISA 7).
def test_rdna4_g4_permlane():
    v, s = VReg, SReg

    def body(I):
        I.v_permlane16_b32(v(5), v(1), s(2), s(3), fi=1)
        I.v_permlanex16_b32(v(5), v(1), s(2), s(3))
        I.v_permlane16_var_b32(v(5), v(1), v(2))
        I.v_permlane16_var_b32(v(5), v(1), v(2), fi=1, bound_ctrl=1)
        I.v_permlanex16_var_b32(v(5), v(1), v(2), bound_ctrl=1)
    _check(body, [
        "v_permlane16_b32 v5, v1, s2, s3 op_sel:[1, 0]",
        "v_permlanex16_b32 v5, v1, s2, s3",
        "v_permlane16_var_b32 v5, v1, v2",
        "v_permlane16_var_b32 v5, v1, v2 op_sel:[1, 1]",
        "v_permlanex16_var_b32 v5, v1, v2 op_sel:[0, 1]",
    ])


def test_rdna4_g4_permlane_var_rejects_sgpr():
    with pytest.raises(AssertionError):
        _emit(lambda I: I.v_permlane16_var_b32(VReg(5), VReg(1), SReg(2)))


# gfx12-new family 5: v_mad_co_* (gfx12 rename of mad64), wave32 carry.
def test_rdna4_g5_mad_co():
    v, s = VReg, SReg

    def body(I):
        I.v_mad_co_u64_u32([v(6), v(7)], s(6), v(1), v(2), [v(2), v(3)])
        I.v_mad_co_i64_i32([v(6), v(7)], NULL, v(1), s(2), [v(2), v(3)], clamp=1)
        I.v_mad_co_u64_u32([v(6), v(7)], VCC_LO, v(1), v(2), 0)
    _check(body, [
        "v_mad_co_u64_u32 v[6:7], s6, v1, v2, v[2:3]",
        "v_mad_co_i64_i32 v[6:7], null, v1, s2, v[2:3] clamp",
        "v_mad_co_u64_u32 v[6:7], vcc_lo, v1, v2, 0x0",
    ])


# VINTERP on gfx12: same field layout as gfx11 (RDNA4 ISA Table 105), typed rdna3.5 encoder.
@pytest.mark.parametrize("op", ["v_interp_p10_f32", "v_interp_p2_f32", "v_interp_p10_f16_f32",
                                "v_interp_p2_f16_f32", "v_interp_p10_rtz_f16_f32", "v_interp_p2_rtz_f16_f32"])
def test_rdna4_vinterp(op):
    v = VReg
    f16 = "f16" in op

    def body(I):
        fn = getattr(I, op)
        fn(v(0), v(1), v(2), v(3))
        fn(v(0), neg(v(1)), v(2), neg(v(3)), wait_exp=7, clamp=1)
        if f16:
            fn(v(0), v(1), v(2), v(3), op_sel=[1, 0, 0, 1], wait_exp=2)
    exp = [f"{op} v0, v1, v2, v3", f"{op} v0, neg(v1), v2, neg(v3) clamp wait_exp:7"]
    if f16:
        exp.append(f"{op} v0, v1, v2, v3 op_sel:[1, 0, 0, 1] wait_exp:2")
    _check(body, exp)


# EXPORT on gfx12: same layout as gfx11, typed rdna3.5 encoder. The gfx12 mnemonic is
# `export`, and the `exp` alias is kept.
def test_rdna4_export():
    v = VReg

    def body(I):
        I.export("mrt0", v(0), v(1), v(2), v(3), done=1)
        I.export("pos4", v(4), v(5), v(6), v(7))
        I.export("prim", v(0), OFF, OFF, OFF, done=1, row_en=1)
        I.export("mrt1", v(8), v(9), OFF, OFF, done=1)   # 16-bit (pre-packed) export
        I.exp("mrtz", v(0), OFF, v(2), OFF)
    _check(body, [
        "export mrt0 v0, v1, v2, v3 done",
        "export pos4 v4, v5, v6, v7",
        "export prim v0, off, off, off done row_en",
        "export mrt1 v8, v9, off, off done",
        "exp mrtz v0, off, v2, off",
    ])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
