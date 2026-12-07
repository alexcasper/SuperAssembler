# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# RDNA4 (gfx1201) encoding module — first pass (branch rdna4, stacked on
# rdna3.5).
#
# ISA source: isa/amdgpu_isa_rdna4.xml (machine-readable spec,
# Architecture "AMD RDNA 4", 1264 instructions). Shared scalar/VOP formats
# reuse the rdna3.5/CDNA3 tolerant selector set; the gfx12 unified memory/
# image/export families (V-prefixed) are table-driven emitters built from
# the per-instruction operand field names extracted from the spec
# (superasm/gen/rdna4_vfields.py). llvm mnemonics for these are the plain
# instruction names, so the emitters are positional pass-throughs.
# Stubbed: VOPDXY dual-issue encodings, DPP8, VOP3-family DPP16/DPP8.

from types import FunctionType

from ..function import Function
from ..operands import Opr
from ..regs import SReg, UImm16, VReg, to_opr, to_uimm16
from ..gen.rdna4_vfields import RDNA4_V_FIELDS
from . import cdna3, rdna3_5
from .generic import EncodingLUT, ExportRegisters, ExportTypes


def _not_impl(instruction: str) -> tuple[None, str]:
    return None, instruction


def _dpp8(instruction: str) -> tuple[None, str]:
    # TODO(rdna4): DPP8 (8-bit dpp_ctrl) — same recipe as rdna3.5 Dpp8Mod
    return _not_impl(instruction)


def VOP3_VOP_DPP16(instruction: str) -> tuple[None, str]:
    # TODO(rdna4): VOP3+DPP16 combined encoding
    return _not_impl(instruction)


def VOP3_VOP_DPP8(instruction: str) -> tuple[None, str]:
    return _not_impl(instruction)


def VOP3_SDST_ENC_VOP_DPP16(instruction: str) -> tuple[None, str]:
    return _not_impl(instruction)


def VOP3_SDST_ENC_VOP_DPP8(instruction: str) -> tuple[None, str]:
    return _not_impl(instruction)


def VOP3P_VOP_DPP16(instruction: str) -> tuple[None, str]:
    return _not_impl(instruction)


def VOP3P_VOP_DPP8(instruction: str) -> tuple[None, str]:
    return _not_impl(instruction)


def VOPC_VOP_DPP16(instruction: str) -> tuple[None, str]:
    return _not_impl(instruction)


def VOPC_VOP_DPP8(instruction: str) -> tuple[None, str]:
    return _not_impl(instruction)


def VOPDXY(instruction: str) -> tuple[None, str]:
    # TODO(rdna4): v_dual_* dual-issue encodings
    return _not_impl(instruction)


# ── gfx12 unified V-format families: table-driven emitters ──────────────
# The machine-readable spec provides per-instruction operand field names
# (superasm/gen/rdna4_vfields.py); the gfx12 llvm mnemonics are the plain
# instruction names, so the emitter is a straight positional pass-through.

def _make_mem_impl(fields):
    """One emitter per distinct operand-field tuple, registered on this module
    under a deterministic name. The generated facade calls
    `rdna4.<py_func.__name__>`. Before this, every impl was named `_impl` and
    lived only in a throwaway exec namespace, so all ~948 table-driven memory
    methods raised AttributeError when called. Operands go through to_opr, so
    VGPR/SGPR tuples and OFF/NULL emit their asm syntax."""
    name = "_vmem_" + "_".join(fields)
    impl = globals().get(name)
    if impl is not None:
        return impl
    args = ", ".join(fields)
    conv = ", ".join(f"_opr({f})" for f in fields)
    src = f"def {name}(instruction, context, {args}):\n    context.add_inst(instruction, {conv})\n"
    ns: dict = {}
    exec(src, {"Function": Function, "_opr": _opr}, ns)
    impl = ns[name]
    impl.__module__ = __name__
    globals()[name] = impl
    return impl


def _opr(op):
    return op if op is None or isinstance(op, Opr) else to_opr(op)


def _v_selector(encoding_name: str):
    def sel(instruction: str):
        fields = RDNA4_V_FIELDS.get(instruction)
        if not fields:
            return None, instruction
        return _make_mem_impl(fields), instruction
    return sel


# Register every emitter at import time so the generated facade resolves them.
for _fields in sorted(set(RDNA4_V_FIELDS.values())):
    _make_mem_impl(_fields)
del _fields


VBUFFER = _v_selector("ENC_VBUFFER")
VDS = _v_selector("ENC_VDS")
VDSDIR = _v_selector("ENC_VDSDIR")
VEXPORT = _v_selector("ENC_VEXPORT")
VFLAT = _v_selector("ENC_VFLAT")
VGLOBAL = _v_selector("ENC_VGLOBAL")
VIMAGE = _v_selector("ENC_VIMAGE")
VINTERP = _v_selector("ENC_VINTERP")
VSAMPLE = _v_selector("ENC_VSAMPLE")
VSCRATCH = _v_selector("ENC_VSCRATCH")

# gfx12 split-counter waits are SOPP with a uimm16 operand, for example
# `s_wait_loadcnt 0x0` (llvm/test/MC/AMDGPU/gfx12_asm_sopp.s). The reused
# rdna3.5/CDNA3 SOPP selector bound them to SOPP_none (no operand), and
# llvm-mc rejects that form ("too few operands").
_GFX12_WAITS = (
    "s_wait_loadcnt", "s_wait_storecnt", "s_wait_samplecnt", "s_wait_bvhcnt",
    "s_wait_expcnt", "s_wait_dscnt", "s_wait_kmcnt", "s_wait_loadcnt_dscnt",
    "s_wait_storecnt_dscnt", "s_wait_alu", "s_wait_event",
)


def _sopp_wait_simm16(instruction: str, context: Function, simm16: UImm16 | int) -> None:
    context.add_inst(instruction, to_uimm16(simm16))


def SOPP(instruction: str):
    if instruction in _GFX12_WAITS or instruction == "s_waitcnt_depctr":  # s_waitcnt_depctr = s_wait_alu alias
        return _sopp_wait_simm16, instruction
    return rdna3_5.SOPP(instruction)


# gfx12-new VOP3 families. Each binds to the CDNA3 encoder of a same-shaped
# gfx9 sibling. Modifier legality was checked per op with llvm-mc
# -mcpu=gfx1201: clamp and omod on all of them, op_sel only on the f16 forms.
_VOP3_GFX12_SIBLING: dict[str, str] = {
    # IEEE-754-2019 maximum/minimum (NaN-propagating; gfx12-new)
    "v_maximum3_f32": "v_max3_f32", "v_minimum3_f32": "v_max3_f32",
    "v_maximumminimum_f32": "v_max3_f32", "v_minimummaximum_f32": "v_max3_f32",
    "v_maximum3_f16": "v_max3_f16", "v_minimum3_f16": "v_max3_f16",
    "v_maximumminimum_f16": "v_max3_f16", "v_minimummaximum_f16": "v_max3_f16",
    "v_maximum_f32": "v_max_f32", "v_minimum_f32": "v_max_f32",
    "v_maximum_f64": "v_max_f64", "v_minimum_f64": "v_max_f64",
    # *_num_f*: the gfx12 renames of the IEEE-754 minNum/maxNum 3-op family
    "v_max3_num_f32": "v_max3_f32", "v_min3_num_f32": "v_max3_f32", "v_med3_num_f32": "v_max3_f32",
    "v_maxmin_num_f32": "v_max3_f32", "v_minmax_num_f32": "v_max3_f32",
    "v_max3_num_f16": "v_max3_f16", "v_min3_num_f16": "v_max3_f16", "v_med3_num_f16": "v_max3_f16",
    "v_maxmin_num_f16": "v_max3_f16", "v_minmax_num_f16": "v_max3_f16",
}


# 2-src f16 with op_sel[3] + clamp + omod. No CDNA3 sibling has this shape.
def _vop3_2src_f16_opsel(instruction: str, context: Function, vdst: VReg, src0: cdna3.VOP3_SRC32_d578c4,
                         src1: cdna3.VOP3_SRC32_d578c4, op_sel: cdna3.OpSel | None = None, clamp: int | None = None,
                         mul: int | None = None, div: int | None = None) -> VReg:
    context.add_inst(instruction, vdst, to_opr(src0), to_opr(src1), cdna3.to_opsel_mod(op_sel=op_sel, check_cnt=3),
                     cdna3.to_clamp_mod(clamp), cdna3.to_mul_mod(mul), cdna3.to_div_mod(div))
    return vdst


# Pseudo-scalar transcendentals v_s_{exp,log,rcp,rsq,sqrt}_{f32,f16}
# (RDNA4 ISA 7.10). VOP3, single lane, with both source and destination SGPRs.
# The destination goes in VDST, and VCC is not allowed there. OPSEL must be
# zero, so no op_sel is offered. f16 data sits in bits [15:0], and the upper
# half of the destination is zeroed. clamp/omod are accepted by llvm-mc gfx1201.
def _vop3_pseudo_scalar_trans(instruction: str, context: Function, sdst: SReg, src: cdna3.VOP3_SRC32_d578c4,
                              clamp: int | None = None, mul: int | None = None, div: int | None = None) -> SReg:
    assert isinstance(sdst, SReg), f"{instruction}: destination must be an SGPR (VCC not allowed)"
    assert not isinstance(src, VReg), f"{instruction}: source must be an SGPR or constant"
    context.add_inst(instruction, sdst, to_opr(src), cdna3.to_clamp_mod(clamp), cdna3.to_mul_mod(mul), cdna3.to_div_mod(div))
    return sdst


# v_permlane16_var_b32 / v_permlanex16_var_b32 (gfx12-new): vdst, src0, src1.
# Both sources must be VGPRs, and src1 holds a per-lane gather index. RDNA4
# ISA 7 (OPSEL table): "Uniquely for V_PERMLANE*: OPSEL[0] is fetch invalid;
# OPSEL[1] is bounds control". This is exposed as fi= / bound_ctrl=, like the
# rdna3.5 permlane16 forms. ABS/NEG/OMOD must be zero. Scheduling hazard
# (ISA 7, not enforced here): a V_PERMLANE* may not immediately follow a
# V_CMPX.
def _vop3_permlane16_var(instruction: str, context: Function, vdst: VReg, src0: VReg, src1: VReg,
                         fi: int | None = None, bound_ctrl: int | None = None) -> VReg:
    assert isinstance(src0, VReg) and isinstance(src1, VReg), f"{instruction}: both sources must be VGPRs"
    op_sel = None if not (fi or bound_ctrl) else [1 if fi else 0, 1 if bound_ctrl else 0]
    context.add_inst(instruction, vdst, src0, src1, cdna3.to_opsel_mod(op_sel=op_sel, check_cnt=2))
    return vdst


_VOP3_GFX12_CUSTOM = {
    "v_permlane16_var_b32": (_vop3_permlane16_var, "v_permlane16_var_b32"),
    "v_permlanex16_var_b32": (_vop3_permlane16_var, "v_permlanex16_var_b32"),
    "v_maximum_f16": (_vop3_2src_f16_opsel, "v_maximum_f16"),
    "v_minimum_f16": (_vop3_2src_f16_opsel, "v_minimum_f16"),
}
for _op in ("exp", "log", "rcp", "rsq", "sqrt"):
    for _t in ("f32", "f16"):
        _VOP3_GFX12_CUSTOM[f"v_s_{_op}_{_t}"] = (_vop3_pseudo_scalar_trans, f"v_s_{_op}_{_t}")
del _op, _t
# 2-src *_num: the VOP2 form exists; the VOP3 form is emitted as <name>_e64.
# The f16 e64 forms are VOP2-promoted and take no op_sel in llvm-mc's fake16
# mode ("not a valid operand"), so they use the clamp+omod v_max_f16 shape.
for _n, _sib in (("v_max_num_f16", "v_max_f16"), ("v_min_num_f16", "v_max_f16"),
                 ("v_max_num_f32", "v_max_f32"), ("v_min_num_f32", "v_max_f32"),
                 ("v_max_num_f64", "v_max_f64"), ("v_min_num_f64", "v_max_f64")):
    _VOP3_GFX12_CUSTOM[_n] = (cdna3.VOP3(instruction=_sib)[0], f"{_n}_e64")
del _n, _sib


def VOP3(instruction: str):
    custom = _VOP3_GFX12_CUSTOM.get(instruction)
    if custom is not None:
        return custom
    sibling = _VOP3_GFX12_SIBLING.get(instruction)
    if sibling is not None:
        py_func, _ = cdna3.VOP3(instruction=sibling)
        return py_func, instruction
    return rdna3_5.VOP3(instruction)


# v_mad_co_{u64_u32,i64_i32}: the gfx12 rename of gfx11 v_mad_{u64_u32,i64_i32}.
# Same shape: vdst[2], carry sdst (one SGPR/vcc_lo/null in wave32, a pair in
# wave64), src0, src1, src2[2], clamp. It reuses the rdna3.5 wave-agnostic encoder.
def VOP3_SDST(instruction: str):
    if instruction in ("v_mad_co_u64_u32", "v_mad_co_i64_i32"):
        return rdna3_5._vop3_sdst_mad64, instruction
    return rdna3_5.VOP3_SDST(instruction)


# gfx12 WMMA/SWMMAC operand shapes differ from gfx11. For example, in wave32
# f16 A/B is 4 VGPRs on gfx12 but 8 on gfx11. The rdna3_5 VOP3P wrapper encodes
# the gfx11 shapes, so on gfx12 those names must NOT bind to it. They stay
# unimplemented until a gfx12 WMMA pass derives shapes from
# llvm/test/MC/AMDGPU/gfx12_asm_wmma_w32.s. (Class B is still open on rdna4.)
def VOP3P(instruction: str):
    if instruction.startswith(("v_wmma_", "v_swmmac_")):
        return _not_impl(instruction)
    return rdna3_5.VOP3P(instruction)


ENCODINGS: EncodingLUT = {
    # shared scalar/VOP formats — rdna3.5 module (tolerant CDNA3 selectors)
    'ENC_SMEM': rdna3_5.SMEM,
    'ENC_SOP1': rdna3_5.SOP1,
    'SOP1_INST_LITERAL': rdna3_5.SOP1,
    'ENC_SOP2': rdna3_5.SOP2,
    'SOP2_INST_LITERAL': rdna3_5.SOP2,
    'ENC_SOPC': rdna3_5.SOPC,
    'SOPC_INST_LITERAL': rdna3_5.SOPC,
    'ENC_SOPK': rdna3_5.SOPK,
    'SOPK_INST_LITERAL': rdna3_5.SOPK,
    'ENC_SOPP': SOPP,
    'ENC_VOP1': rdna3_5.VOP1,
    'VOP1_INST_LITERAL': rdna3_5.VOP1,
    'VOP1_VOP_DPP16': rdna3_5.VOP1_VOP_DPP16,
    'VOP1_VOP_DPP8': _dpp8,
    'ENC_VOP2': rdna3_5.VOP2_BASE,
    'VOP2_INST_LITERAL': rdna3_5.VOP2_BASE,
    'VOP2_VOP_DPP16': rdna3_5.VOP2_VOP_DPP16,
    'VOP2_VOP_DPP8': _dpp8,
    'ENC_VOP3': VOP3,
    'VOP3_INST_LITERAL': VOP3,
    'VOP3_VOP_DPP16': VOP3_VOP_DPP16,
    'VOP3_VOP_DPP8': VOP3_VOP_DPP8,
    'VOP3_SDST_ENC': VOP3_SDST,
    'VOP3_SDST_ENC_INST_LITERAL': VOP3_SDST,
    'VOP3_SDST_ENC_VOP_DPP16': VOP3_SDST_ENC_VOP_DPP16,
    'VOP3_SDST_ENC_VOP_DPP8': VOP3_SDST_ENC_VOP_DPP8,
    'ENC_VOP3P': VOP3P,
    'VOP3P_INST_LITERAL': VOP3P,
    'VOP3P_VOP_DPP16': VOP3P_VOP_DPP16,
    'VOP3P_VOP_DPP8': VOP3P_VOP_DPP8,
    'ENC_VOPC': rdna3_5.VOPC,
    'VOPC_INST_LITERAL': rdna3_5.VOPC,
    'VOPC_VOP_DPP16': VOPC_VOP_DPP16,
    'VOPC_VOP_DPP8': VOPC_VOP_DPP8,
    'VOPDXY': VOPDXY,
    'VOPDXY_INST_LITERAL': VOPDXY,
    # gfx12 unified memory/image/export formats — table-driven
    'ENC_VBUFFER': VBUFFER,
    'ENC_VDS': VDS,
    'ENC_VDSDIR': VDSDIR,
    # EXPORT: the gfx12 field layout is identical to gfx11 (RDNA4 ISA 15 EXPORT vs RDNA3.5 15).
    # It uses the typed rdna3.5 encoder (target validation, OFF sources, done/row_en, no compr).
    'ENC_VEXPORT': rdna3_5.ENC_EXP,
    'ENC_VFLAT': VFLAT,
    'ENC_VGLOBAL': VGLOBAL,
    'ENC_VIMAGE': VIMAGE,
    # VINTERP: the gfx12 field layout is identical to gfx11 (RDNA4 ISA Table 105 vs
    # RDNA3.5 15.4.1), so it uses the typed rdna3.5 encoder (neg/op_sel/clamp/wait_exp,
    # no abs) instead of the untyped table-driven pass-through.
    'ENC_VINTERP': rdna3_5.ENC_VINTERP,
    'ENC_VSAMPLE': VSAMPLE,
    'ENC_VSCRATCH': VSCRATCH,
}

EXPORTS: ExportTypes = dict(rdna3_5.EXPORTS)
EXPORT_REGS: ExportRegisters = rdna3_5.EXPORT_REGS
