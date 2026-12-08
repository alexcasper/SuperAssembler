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
    # Flipped by the gfx12 WMMA pass. The methods exist now, but with gfx12 shapes
    # (ISA Table 43), never the gfx11 8-VGPR A/B shape.
    assert hasattr(RDNA4, "v_wmma_i32_16x16x16_iu8") and hasattr(RDNA4, "v_wmma_f32_16x16x16_f16")
    with pytest.raises(AssertionError):
        _emit(lambda I: I.v_wmma_f32_16x16x16_f16([VReg(i) for i in range(8)], [VReg(i) for i in range(8, 16)],
                                                  [VReg(i) for i in range(16, 24)], [VReg(i) for i in range(24, 32)]))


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


# gfx12 memory options (alex-approved typed signatures): offen/idxen/offset/th/scope
# on every VBUFFER/FLAT/GLOBAL/SCRATCH op. RDNA4 ISA 4 Tables 13-16, 15 VBUFFER,
# Table 117. This replaces the audit pin test_rdna4_memory_modifiers_still_missing.
from superasm.encoding import rdna3_5 as _r35  # noqa: E402
from superasm.gen.rdna4_vfields import RDNA4_V_FIELDS as _VF  # noqa: E402

rdna3_5 = _r35
RDNA4_V_FIELDS = _VF


def vr(a, n):
    return VReg(a) if n == 1 else [VReg(a + i) for i in range(n)]


def sr(a, n):
    return [SReg(a + i) for i in range(n)]


def width(op):
    if "_atomic_" in op:
        return rdna3_5._mubuf_atomic_dwords(op)
    tail = op.rsplit("_", 1)[1]
    if tail == "block":  # ISA 16.20: 32 VGPRs, each gated by M0[i]
        return 32
    if "format" in op:
        return rdna3_5._mubuf_dwords(op)
    return {"b64": 2, "b96": 3, "b128": 4}.get(tail, 1)


def ret_width(op):
    # flat-like returning atomics: vdst = the memory width (cmpswap returns one value)
    wide = op.endswith(("_x2", "_b64", "_u64", "_i64", "_f64"))
    return 2 if wide else 1


def _mem_call(I, op):
    f = getattr(I, op)
    fields = RDNA4_V_FIELDS[op]
    w = width(op)
    if op.startswith(("buffer_", "tbuffer_")):
        kw = {"offen": 1, "offset": 4}
        if op.startswith("tbuffer_"):
            kw["format"] = 22
        if "_atomic_" in op:
            kw.update(ret=1, nt=1, scope="DEV")
        else:
            kw.update(th="NT", scope="SE")
        return f(vr(10, w), VReg(2), sr(4, 4), SReg(3), **kw)
    args = {}
    if "vdst" in fields:
        args["vdst"] = vr(10, ret_width(op) if "_atomic_" in op else w)
    if "vsrc" in fields:
        args["vsrc"] = vr(20, w)
    if op.startswith("flat_"):
        args["vaddr"] = vr(2, 2)
    elif op.startswith("global_"):
        if "vaddr" in fields:
            args["vaddr"] = VReg(2)
        args["saddr"] = sr(6, 2)
    else:  # scratch
        args["vaddr"] = VReg(2)
        args["saddr"] = OFF
    kw = {"offset": -8}
    if "_atomic_" in op:
        kw.update(nt=1, scope="DEV")
    else:
        kw.update(th="HT", scope="DEV")
    return f(*[args[x] for x in fields], **kw)


_MEM_OPS = sorted(k for k in RDNA4_V_FIELDS if k.startswith(("buffer_", "tbuffer_", "flat_", "global_", "scratch_")))


@pytest.mark.parametrize("op", _MEM_OPS)
def test_gfx12_mem_options_per_op(op):
    # One pin per instruction: authored with offset + th/scope (atomics: return + nt +
    # scope), accepted by llvm-mc -mcpu=gfx1201.
    asm = _emit(lambda I: _mem_call(I, op))
    assert any(ln.strip().startswith(op + " ") and "scope:SCOPE_" in ln for ln in asm.splitlines()), asm
    _assemble(asm)


def _enc(body):
    mc = _llvm_mc()
    if mc is None:
        pytest.skip("llvm-mc not available")
    asm = _emit(body)
    r = subprocess.run([mc, "-triple=amdgcn-amd-amdhsa", "-mcpu=gfx1201", "-show-encoding"], input=asm,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    out = []
    for ln in r.stdout.splitlines():
        if "encoding:" in ln and not ln.strip().startswith("s_endpgm"):
            b = [int(x, 16) for x in ln.split("encoding: [")[1].rstrip("]").split(",")]
            out.append(int.from_bytes(bytes(b), "little"))
    return out


def test_gfx12_cpol_bits_match_isa():
    S = sr(6, 2)
    loads = ["RT", "NT", "HT", "LU", "NT_RT", "RT_NT", "NT_HT"]
    stores = ["RT", "NT", "HT", "WB", "NT_RT", "RT_NT", "NT_HT", "NT_WB"]

    def body(I):
        for th in loads:
            I.global_load_b32(VReg(1), VReg(2), S, th=th)
        for th in stores:  # WB (3) is only assemblable at SCOPE_SYS in llvm-mc 20
            I.global_store_b32(VReg(2), VReg(1), S, th=th, scope="SYS" if th == "WB" else None)
        for sc in ("CU", "SE", "DEV", "SYS"):
            I.global_load_b32(VReg(1), VReg(2), S, scope=sc)
        I.global_load_b32(VReg(1), VReg(2), S, offset=-8388608)
        I.buffer_load_b32(VReg(1), [VReg(2), VReg(3)], sr(4, 4), SReg(3), idxen=1, offen=1, offset=8388607)
    w = _enc(body)
    th = [(x >> 52) & 7 for x in w]
    sc = [(x >> 50) & 3 for x in w]
    assert th[:7] == list(range(7)) and th[7:15] == list(range(8)), th
    assert sc[15:19] == [0, 1, 2, 3] and sc[10] == 3, sc
    assert (w[19] >> 72) & 0xFFFFFF == 0x800000  # IOFFSET[95:72] = -2^23
    b = w[20]
    assert (b >> 72) & 0xFFFFFF == 0x7FFFFF and (b >> 62) & 1 == 1 and (b >> 63) & 1 == 1, hex(b)


def test_gfx12_th3_spellings():
    S = sr(6, 2)
    _check(lambda I: (I.global_load_b32(VReg(1), VReg(2), S, th="LU", scope="DEV"),
                      I.global_load_b32(VReg(1), VReg(2), S, th=3, scope="SYS"),
                      I.global_store_b32(VReg(2), VReg(1), S, th="WB", scope="SYS")),
           ["global_load_b32 v1, v2, s[6:7] th:TH_LOAD_LU scope:SCOPE_DEV",
            "global_load_b32 v1, v2, s[6:7] th:TH_LOAD_BYPASS scope:SCOPE_SYS",
            "global_store_b32 v2, v1, s[6:7] th:TH_STORE_BYPASS scope:SCOPE_SYS"])


def test_gfx12_atomic_th_forms():
    S = sr(6, 2)

    def body(I):
        I.global_atomic_add_u32(VReg(1), VReg(2), VReg(3), S)                # returning (vdst)
        I.global_atomic_add_u32(None, VReg(2), VReg(3), S)                   # non-returning
        I.global_atomic_add_u32(None, VReg(2), VReg(3), S, cascade=1, nt=1, scope="DEV")
        I.global_atomic_add_u32(VReg(1), VReg(2), VReg(3), S, nt=1, scope="DEV")
        I.buffer_atomic_add_u32(VReg(1), VReg(2), sr(4, 4), SReg(3), offen=1)          # non-returning
        I.buffer_atomic_cmpswap_b32(vr(0, 2), VReg(2), sr(4, 4), SReg(3), offen=1, ret=1)
    _check(body, [
        "global_atomic_add_u32 v1, v2, v3, s[6:7] th:TH_ATOMIC_RETURN",
        "global_atomic_add_u32 v2, v3, s[6:7]",
        "global_atomic_add_u32 v2, v3, s[6:7] th:TH_ATOMIC_CASCADE_NT scope:SCOPE_DEV",
        "global_atomic_add_u32 v1, v2, v3, s[6:7] th:TH_ATOMIC_NT_RETURN scope:SCOPE_DEV",
        "buffer_atomic_add_u32 v1, v2, s[4:7], s3 offen",
        "buffer_atomic_cmpswap_b32 v[0:1], v2, s[4:7], s3 offen th:TH_ATOMIC_RETURN",
    ])


def test_gfx12_mem_options_reject_invalid():
    S = sr(6, 2)
    bad = [
        lambda I: I.global_load_b32(VReg(1), VReg(2), S, th=7),                     # load TH 7 reserved
        lambda I: I.global_load_b32(VReg(1), VReg(2), S, th="WB"),                  # store-only code name
        lambda I: I.global_store_b32(VReg(2), VReg(1), S, th="WB", scope="SE"),     # llvm-mc 20 cannot spell
        lambda I: I.global_load_b32(VReg(1), VReg(2), S, scope=4),
        lambda I: I.global_load_b32(VReg(1), VReg(2), S, offset=1 << 23),           # 24-bit signed
        lambda I: I.buffer_load_b32(VReg(1), VReg(2), sr(4, 4), SReg(3), offen=1, offset=-4),  # ISA: non-negative
        lambda I: I.buffer_load_b32(VReg(1), VReg(2), sr(4, 4), SReg(3)),           # VGPR vaddr needs offen/idxen
        lambda I: I.global_atomic_add_u32(VReg(1), VReg(2), VReg(3), S, cascade=1),  # cascade is non-returning only
        lambda I: I.global_atomic_add_u32(VReg(1), VReg(2), VReg(3), S, nt=1, scope="SYS"),  # llvm TH=3/SYS rule
    ]
    for f in bad:
        with pytest.raises(AssertionError):
            _emit(f)
    with pytest.raises(TypeError):  # atomics take nt/cascade(/ret), not th
        _emit(lambda I: I.global_atomic_add_u32(None, VReg(2), VReg(3), S, th="NT"))
    with pytest.raises(TypeError):  # no tfe on stores
        _emit(lambda I: I.buffer_store_b32(VReg(1), VReg(2), sr(4, 4), SReg(3), offen=1, tfe=1))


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


# gfx12 cache control (ISA 16.20 ops 43/44/79, Table 16) and ds_nop.
def test_gfx12_cache_control_and_ds_nop():
    def body(I):
        I.global_inv()
        I.global_inv(scope="DEV")
        I.global_wb(scope="SYS")
        I.global_wbinv(scope=1)
        I.ds_nop()
        I._function.set_lds_size(64)  # the finalizer requires an LDS allocation when DS ops are used
    _check(body, ["global_inv", "global_inv scope:SCOPE_DEV", "global_wb scope:SCOPE_SYS",
                  "global_wbinv scope:SCOPE_SE", "ds_nop"])
    w = _enc(body)
    assert [(x >> 50) & 3 for x in w[:4]] == [0, 2, 3, 1]
    # OP is at [21:14] per the spec XML and llvm; the RDNA4 PDF Table 117 says [20:13] (erratum)
    assert [(x >> 14) & 0xFF for x in w[:4]] == [43, 43, 44, 79]
    with pytest.raises(TypeError):
        _emit(lambda I: I.global_inv(th="NT"))


# gfx12 VIMAGE / VSAMPLE typed signatures: one pin per instruction (2D unless noted),
# with th/scope set; ISA 10 / 15 Tables 113 (VIMAGE) and VSAMPLE.
_IMG_OPS = sorted(k for k in RDNA4_V_FIELDS if k.startswith("image_")
                  and k not in ("image_bvh8_intersect_ray", "image_bvh_dual_intersect_ray"))
_T8 = sr(8, 8)
_S4 = sr(16, 4)


def _sampler_addr(op):
    parts = op.replace("image_", "").split("_")[1:]
    c = 2 + sum(1 for x in parts if x in ("o", "b", "c", "l", "cl")) + (4 if "d" in parts else 0)
    return c - (2 if "g16" in parts else 0)


def _fields4(a, base=40):
    # up to 4 VSAMPLE fields: singles, then the remainder as one contiguous group
    regs = list(range(base, base + a))
    if a <= 4:
        return [VReg(r) for r in regs]
    return [VReg(r) for r in regs[:3]] + [[VReg(r) for r in regs[3:]]]


def _img_call(I, op):
    f = getattr(I, op)
    if op in ("image_bvh_intersect_ray", "image_bvh64_intersect_ray"):
        n = 12 if "64" in op else 11
        return f(vr(0, 4), [VReg(40), VReg(41), vr(42, 3), vr(46, 3), vr(50, 3)] if n == 11 else
                 [vr(40, 2), VReg(42), vr(43, 3), vr(47, 3), vr(51, 3)], sr(12, 4))
    if op.startswith(("image_sample", "image_gather4")) or op == "image_get_lod":
        a = _sampler_addr(op)
        vd = vr(0, 4) if op.startswith("image_gather4") else VReg(0)
        return f(vd, _fields4(a), _T8, _S4, 0x1, "2D", th="NT", scope="SE")
    if op.startswith("image_atomic_"):
        if op == "image_atomic_cmpswap":
            return f(vr(0, 2), [VReg(40), VReg(41)], _T8, 0x3, "2D", ret=1, nt=1, scope="DEV")
        return f(VReg(0), [VReg(40), VReg(41)], _T8, 0x1, "2D", ret=1, scope="DEV")
    mip = 1 if "_mip" in op else 0
    if op == "image_msaa_load":
        return f(vr(0, 4), [VReg(40), VReg(41), VReg(42)], _T8, 0x1, "2D_MSAA", th="HT", scope="SYS")
    if op == "image_get_resinfo":
        return f(vr(0, 4), VReg(40), _T8, 0xF, "1D")
    addr = [VReg(40 + i) for i in range(2 + mip)]
    if op.startswith("image_store"):
        return f(vr(0, 2), addr, _T8, 0x3, "2D", th="NT_WB", scope="DEV")
    return f(vr(0, 2), addr, _T8, 0x3, "2D", th="LU", scope="SE")


@pytest.mark.parametrize("op", _IMG_OPS)
def test_gfx12_image_per_op(op):
    asm = _emit(lambda I: _img_call(I, op))
    assert any(ln.strip().startswith(op + " ") for ln in asm.splitlines()), asm
    _assemble(asm)


def test_gfx12_image_forms():
    def body(I):
        I.image_load(vr(0, 5), [VReg(40), VReg(41)], _T8, 0xF, "2D", th="NT", scope="SYS", tfe=1)
        I.image_load(vr(0, 2), VReg(40), _T8, 0x7, 0, a16=1, d16=1)
        I.image_sample(VReg(0), [VReg(4), VReg(9)], _T8, _S4, 0x1, "2D", unorm=1, th="HT", scope="SE")
        I.image_sample_d(VReg(0), [VReg(4), VReg(5), VReg(6), vr(10, 3)], _T8, _S4, 0x1, "2D")
        I.image_gather4(vr(0, 2), [VReg(4), VReg(5)], _T8, _S4, 0x8, "2D", d16=1)
        I.image_atomic_add_uint(VReg(0), [VReg(4), VReg(5)], _T8, 0x1, "2D")              # non-returning
        I.image_atomic_add_uint(VReg(0), [VReg(4), VReg(5)], _T8, 0x1, "2D", cascade=1, nt=1, scope="DEV")
        I.image_bvh64_intersect_ray(vr(0, 4), [vr(4, 2), VReg(6), vr(7, 3), vr(10, 3)], sr(12, 4), a16=1)
    _check(body, [
        "image_load v[0:4], [v40, v41], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_2D th:TH_LOAD_NT scope:SCOPE_SYS tfe",
        "image_load v[0:1], v40, s[8:15] dmask:0x7 dim:SQ_RSRC_IMG_1D a16 d16",
        "image_sample v0, [v4, v9], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm th:TH_LOAD_HT scope:SCOPE_SE",
        "image_sample_d v0, [v4, v5, v6, v[10:12]], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_2D",
        "image_gather4 v[0:1], [v4, v5], s[8:15], s[16:19] dmask:0x8 dim:SQ_RSRC_IMG_2D d16",
        "image_atomic_add_uint v0, [v4, v5], s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_2D",
        "image_atomic_add_uint v0, [v4, v5], s[8:15] dmask:0x1 dim:SQ_RSRC_IMG_2D th:TH_ATOMIC_CASCADE_NT scope:SCOPE_DEV",
        "image_bvh64_intersect_ray v[0:3], [v[4:5], v6, v[7:9], v[10:12]], s[12:15] a16",
    ])


def test_gfx12_image_fields_match_isa():
    # VIMAGE: DIM[2:0], DMASK[25:22], SCOPE[51:50], TH[54:52], TFE[55]; VSAMPLE: UNRM[13]
    w = _enc(lambda I: (I.image_store(vr(0, 3), [VReg(40), VReg(41), VReg(42)], _T8, 0xB, "2D_ARRAY", th="NT", scope="DEV"),
                        I.image_sample(VReg(0), [VReg(4), VReg(5)], _T8, _S4, 0x1, "2D", unorm=1)))
    a, b = w
    assert a & 7 == 5 and (a >> 22) & 0xF == 0xB and (a >> 50) & 3 == 2 and (a >> 52) & 7 == 1, hex(a)
    assert (b >> 13) & 1 == 1, hex(b)


def test_gfx12_image_rejects_invalid():
    bad = [
        lambda I: I.image_load(VReg(0), [VReg(40), VReg(41)], sr(8, 4), 0x1, "2D"),          # 4-SGPR T#
        lambda I: I.image_load(VReg(0), [VReg(i) for i in range(40, 46)], _T8, 0x1, "3D"),   # >5 fields
        lambda I: I.image_sample(VReg(0), [VReg(i) for i in range(40, 45)], _T8, _S4, 0x1, "2D"),  # >4 fields
        lambda I: I.image_atomic_add_uint(vr(0, 3), [VReg(40), VReg(41)], _T8, 0x7, "2D"),    # atomic dmask
        lambda I: I.image_gather4(vr(0, 4), [VReg(40), VReg(41)], _T8, _S4, 0x3, "2D"),       # gather: 1 bit
        lambda I: I.image_gather4_lz(vr(0, 2), [VReg(40), VReg(41)], _T8, _S4, 0x1, "2D", d16=1),  # OPEN
        lambda I: I.image_load_pck(VReg(0), [VReg(40), VReg(41)], _T8, 0x1, "2D", d16=1),     # not on D16 list
        lambda I: I.image_bvh_intersect_ray(vr(0, 4), vr(40, 11), sr(12, 4), a16=1),          # a16 -> 8 addrs
        lambda I: I.image_atomic_add_uint(VReg(0), [VReg(40), VReg(41)], _T8, 0x1, "2D", ret=1, cascade=1),
    ]
    for f in bad:
        with pytest.raises(AssertionError):
            _emit(f)
    for f in (lambda I: I.image_store(VReg(0), [VReg(40), VReg(41)], _T8, 0x1, "2D", unorm=1),  # no UNRM in VIMAGE
              lambda I: I.image_sample(VReg(0), [VReg(4), VReg(5)], _T8, _S4, 0x1, "2D", lwe=1),  # lwe OPEN
              lambda I: I.image_bvh_intersect_ray(vr(0, 4), vr(40, 11), sr(12, 4), th="NT")):
        with pytest.raises(TypeError):
            _emit(f)
    assert not hasattr(RDNA4, "image_bvh8_intersect_ray")  # toolchain-blocked (llvm-mc 20)


# gfx12 VDS offsets (ISA 12: 16-bit {OFFSET1,OFFSET0}, or two raw 8-bit offsets on
# *_2addr*) and VDSDIR waits (ISA 15 Table 107). One pin per DS instruction.
_DS_BLOCKED = ("ds_bvh_stack_push4_pop1_rtn_b32", "ds_bvh_stack_push8_pop1_rtn_b32",
               "ds_bvh_stack_push8_pop2_rtn_b64")
_DS_OPS = sorted(k for k in RDNA4_V_FIELDS if k.startswith("ds_")
                 and k not in ("ds_param_load", "ds_direct_load", "ds_nop") + _DS_BLOCKED)


def elem(op):
    t = op.rsplit("_", 1)[1]
    return {"b64": 2, "u64": 2, "i64": 2, "f64": 2, "b96": 3, "b128": 4}.get(t, 1)


def shapes(op):
    e = elem(op)
    two = "_2addr" in op
    d = e
    vd = e * (2 if two and ("load" in op or "storexchg" in op) else 1)
    if "bvh_stack" in op:
        return {"vdst": 1, "data0": 1, "data1": 4}
    return {"vdst": vd, "data0": d, "data1": d}




def _ds_call(I, op):
    sh = shapes(op)
    fields = RDNA4_V_FIELDS[op]
    base = {"vdst": 10, "addr": 1, "data0": 20, "data1": 30}
    args = [vr(base[f], sh.get(f, 1)) for f in fields]
    if "_2addr" in op:
        return getattr(I, op)(*args, offset0=1, offset1=255)
    return getattr(I, op)(*args, offset=65535 if "addr" in fields else 4)


@pytest.mark.parametrize("op", _DS_OPS)
def test_gfx12_ds_offsets_per_op(op):
    def body(I):
        _ds_call(I, op)
        I._function.set_lds_size(64)
    asm = _emit(body)
    assert any(ln.strip().startswith(op + " ") and "offset" in ln for ln in asm.splitlines()), asm
    _assemble(asm)


def test_gfx12_ds_offset_fields_and_vdsdir():
    def body(I):
        I.ds_load_b32(VReg(0), VReg(1), offset=0x1234)
        I.ds_load_2addr_stride64_b64(vr(0, 4), VReg(1), offset0=1, offset1=255)
        I.ds_param_load(VReg(1), 2, "y", wait_va_vdst=3, wait_vm_vsrc=1)
        I.ds_direct_load(VReg(1), wait_va_vdst=15)
        I._function.set_lds_size(64)
    _check(body, ["ds_load_b32 v0, v1 offset:4660",
                  "ds_load_2addr_stride64_b64 v[0:3], v1 offset0:1 offset1:255",
                  "ds_param_load v1, attr2.y wait_va_vdst:3 wait_vm_vsrc:1",
                  "ds_direct_load v1 wait_va_vdst:15"])
    w = _enc(body)
    assert w[0] & 0xFFFF == 0x1234 and w[1] & 0xFF == 1 and (w[1] >> 8) & 0xFF == 255  # OFFSET0[7:0], OFFSET1[15:8]
    assert (w[2] >> 16) & 0xF == 3 and (w[2] >> 23) & 1 == 1 and (w[2] >> 10) & 0x3F == 2 and (w[2] >> 8) & 3 == 1
    assert (w[3] >> 16) & 0xF == 15 and (w[3] >> 23) & 1 == 0  # omitted wait_vm_vsrc -> 0 (wait; conservative)


def test_gfx12_ds_rejects_invalid():
    for f in (lambda I: I.ds_load_b32(VReg(0), VReg(1), offset=65536),
              lambda I: I.ds_load_2addr_b32(vr(0, 2), VReg(1), offset0=256),
              lambda I: I.ds_param_load(VReg(1), 0, "x", wait_va_vdst=16),
              lambda I: I.ds_direct_load(VReg(1), wait_vm_vsrc=2)):
        with pytest.raises(AssertionError):
            _emit(f)
    with pytest.raises(TypeError):  # 2addr ops take offset0/offset1, not offset
        _emit(lambda I: I.ds_load_2addr_b32(vr(0, 2), VReg(1), offset=4))
    for op in _DS_BLOCKED:
        assert not hasattr(RDNA4, op)  # toolchain-blocked (llvm-mc 20)


# gfx12 WMMA / SWMMAC (RDNA4 ISA 7.12, Tables 41-43). One pin per instruction per wave size.
from superasm.encoding.rdna4 import _GFX12_WMMA_SHAPES, _wmma_index_key_max, _wmma_kind  # noqa: E402


def _assemble_w(asm, w64):
    mc = _llvm_mc()
    if mc is None:
        pytest.skip("llvm-mc not available")
    body = "\n".join(ln for ln in asm.splitlines() if ln.strip().startswith(("v_wmma", "v_swmmac")))
    r = subprocess.run([mc, "-triple=amdgcn-amd-amdhsa", "-mcpu=gfx1201",
                        "-mattr=" + ("+wavefrontsize64" if w64 else "+wavefrontsize32"), "-show-encoding"],
                       input=body + "\n", capture_output=True, text=True)
    assert r.returncode == 0 and "error" not in r.stderr, r.stderr
    return [int.from_bytes(bytes(int(x, 16) for x in ln.split("encoding: [")[1].rstrip("]").split(",")), "little")
            for ln in r.stdout.splitlines() if "encoding:" in ln]


def _wmma_call(I, op, w64, mods=True):
    d, a, b, c = _GFX12_WMMA_SHAPES[op][1 if w64 else 0]
    vd, s0, s1 = vr(0, d), vr(40, a), vr(60, b)
    sparse = op.startswith("v_swmmac")
    s2 = VReg(80) if sparse else vr(80, c)
    kind = _wmma_kind(op)
    kw = {}
    if mods:
        if kind == "int":
            kw = {"neg_lo": [1, 1, 0], "clamp": 1}
        elif kind == "f16":
            kw = {"neg_lo": [1, 0, 0], "neg_hi": [0, 1, 0]}
        elif not sparse:
            kw = {"neg_lo": [0, 0, 1], "neg_hi": [0, 0, 1]}
        if sparse and _wmma_index_key_max(op, w64):
            kw["index_key"] = _wmma_index_key_max(op, w64)
    return getattr(I, op)(vd, s0, s1, s2, **kw)


@pytest.mark.parametrize("w64", [False, True], ids=["w32", "w64"])
@pytest.mark.parametrize("op", sorted(_GFX12_WMMA_SHAPES))
def test_gfx12_wmma_per_op(op, w64):
    asm = _emit(lambda I: (_wmma_call(I, op, w64), _wmma_call(I, op, w64, mods=False)))
    assert len(_assemble_w(asm, w64)) == 2, asm


def test_gfx12_wmma_forms_and_bits():
    def body(I):
        I.v_wmma_f32_16x16x16_f16(vr(0, 8), vr(8, 4), vr(12, 4), 1.0)                       # inline C
        I.v_wmma_f16_16x16x16_f16(vr(0, 4), vr(8, 4), vr(12, 4), vr(16, 4), neg_lo=[0, 0, 1], neg_hi=[0, 0, 1])
        I.v_wmma_i32_16x16x16_iu8(vr(0, 8), vr(8, 2), vr(10, 2), vr(16, 8), neg_lo=[1, 0, 0], clamp=1)
        I.v_swmmac_f32_16x16x32_f16(vr(0, 8), vr(8, 4), vr(12, 8), VReg(20), index_key=1)
    _check(body, [
        "v_wmma_f32_16x16x16_f16 v[0:7], v[8:11], v[12:15], 1.0",
        "v_wmma_f16_16x16x16_f16 v[0:3], v[8:11], v[12:15], v[16:19] neg_lo:[0,0,1] neg_hi:[0,0,1]",
        "v_wmma_i32_16x16x16_iu8 v[0:7], v[8:9], v[10:11], v[16:23] neg_lo:[1,0,0] clamp",
        "v_swmmac_f32_16x16x32_f16 v[0:7], v[8:11], v[12:19], v20 index_key:1",
    ])
    w = _assemble_w(_emit(body), False)
    # VOP3P: NEG_HI[10:8], OPSEL[13:11], CLAMP[15], NEG[63:61]
    assert (w[1] >> 61) & 7 == 4 and (w[1] >> 8) & 7 == 4      # C abs/neg = {NEG_HI[2], NEG[2]}
    assert (w[2] >> 61) & 7 == 1 and (w[2] >> 15) & 1 == 1      # A signed, clamp
    assert (w[3] >> 11) & 7 == 1                                # index_key -> OPSEL[0]


def test_gfx12_wmma_rejects_invalid():
    bad = [
        lambda I: I.v_wmma_f32_16x16x16_f16(vr(0, 8), vr(8, 8), vr(16, 8), vr(24, 8)),   # gfx11 8-reg A/B
        lambda I: I.v_wmma_f32_16x16x16_f16(vr(0, 8), vr(8, 2), vr(12, 2), vr(16, 8)),   # mixed wave rows
        lambda I: I.v_wmma_i32_16x16x16_iu8(vr(0, 8), vr(8, 2), vr(10, 2), vr(16, 8), neg_lo=[0, 0, 1]),
        lambda I: I.v_wmma_f32_16x16x16_fp8_fp8(vr(0, 8), vr(8, 2), vr(10, 2), vr(16, 8), neg_lo=[1, 0, 0]),
        lambda I: I.v_swmmac_f32_16x16x32_f16(vr(0, 8), vr(8, 4), vr(12, 8), VReg(20), neg_lo=[0, 0, 1]),
        lambda I: I.v_swmmac_f32_16x16x32_f16(vr(0, 8), vr(8, 4), vr(12, 8), VReg(20), index_key=2),  # w32: 0-1
        lambda I: I.v_swmmac_i32_16x16x64_iu4(vr(0, 8), vr(8, 2), vr(10, 4), VReg(20), index_key=1),  # w32: 0
        lambda I: I.v_swmmac_f32_16x16x32_f16(vr(0, 8), vr(8, 4), vr(12, 8), vr(20, 2)),  # index is 1 VGPR
    ]
    for f in bad:
        with pytest.raises(AssertionError):
            _emit(f)
    for f in (lambda I: I.v_wmma_i32_16x16x16_iu8(vr(0, 8), vr(8, 2), vr(10, 2), vr(16, 8), neg_hi=[1, 0, 0]),
              lambda I: I.v_wmma_f32_16x16x16_f16(vr(0, 8), vr(8, 4), vr(12, 4), vr(16, 8), clamp=1),
              lambda I: I.v_wmma_f32_16x16x16_f16(vr(0, 8), vr(8, 4), vr(12, 4), vr(16, 8), index_key=1),
              lambda I: I.v_wmma_f16_16x16x16_f16(vr(0, 4), vr(8, 4), vr(12, 4), vr(16, 4), op_sel=[0, 0, 1])):
        with pytest.raises(TypeError):
            _emit(f)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
