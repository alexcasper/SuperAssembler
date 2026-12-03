# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# RDNA3.5 (gfx1150) encoding module — first pass (branch rdna3.5).
#
# ISA source: isa/amdgpu_isa_rdna3_5.xml (machine-readable spec,
# Architecture "AMD RDNA 3.5", 1517 instructions). Shared encoding formats
# reuse the CDNA3 encoders; gfx11-only formats are stubbed as skip-selectors
# for this first pass and are the named TODOs for the next iteration:
#   ENC_VINTERP, ENC_LDSDIR, ENC_MIMG, MIMG_NSA1, ENC_EXP,
#   VOPDXY (+ literal), *_VOP_DPP8 (8-bit DPP control layout).
# *_VOP_DPP16 maps onto the CDNA3 DPP (32-bit control) selectors.

from types import FunctionType

from . import cdna3
from .generic import EncodingLUT, ExportRegisters, ExportTypes


def _not_impl(instruction: str) -> tuple[None, str]:
    # skip-selector: generator logs "skipping [2]" and continues
    return None, instruction


def ENC_VINTERP(instruction: str) -> tuple[None, str]:
    # TODO(rdna3.5): V_INTERP_P2_F32 / V_INTERP_P10_F32 / V_INTERP_P2_F16 ...
    return _not_impl(instruction)


def ENC_LDSDIR(instruction: str) -> tuple[None, str]:
    # TODO(rdna3.5): ds_load_b64_d / ds_store_b32_d ... (gfx11 LDS-direct)
    return _not_impl(instruction)


def ENC_MIMG(instruction: str) -> tuple[None, str]:
    return _not_impl(instruction)


def MIMG_NSA1(instruction: str) -> tuple[None, str]:
    return _not_impl(instruction)


def ENC_EXP(instruction: str) -> tuple[None, str]:
    # TODO(rdna3.5): exp/exp_done_wait — needed for full kernel epilogues
    return _not_impl(instruction)


def VOPDXY(instruction: str) -> tuple[None, str]:
    return _not_impl(instruction)


def _dpp8(instruction: str) -> tuple[None, str]:
    # TODO(rdna3.5): DPP8 (8-bit dpp_ctrl) — distinct bit layout from DPP32
    return _not_impl(instruction)


def _tolerant(selector):
    """First-pass wrapper: CDNA3 selectors raise ValueError for mnemonics
    outside their gfx9 match tables. For the rdna3.5 bring-up we skip those
    (the generator logs every skip to stderr) instead of dying, so coverage
    grows incrementally. Each skip is a TODO for a gfx11-specific match."""
    def sel(instruction: str):
        try:
            return selector(instruction=instruction)
        except (ValueError, KeyError, AssertionError, IndexError):
            return None, instruction
    sel.__name__ = getattr(selector, '__name__', 'sel')
    return sel


def DS(instruction: str):
    """gfx11 DS selector. RDNA renames CDNA's ds_write_* to ds_store_* and
    ds_read_* to ds_load_*, and adds cmpstore/storexchg/2addr/stride64
    variants. Match the gfx11 families first (returning the shared CDNA3
    encoding impl for each operand shape), then fall back to cdna3.DS
    (which covers atomics, rtn forms, gws, swizzle, bpermute, permute)."""
    if instruction.startswith("ds_store_"):
        if instruction.startswith(("ds_store_2addr_", "ds_store_2addr_stride64_")):
            if instruction.endswith("_b64"):
                return cdna3.DS_vaddr_vdata0_vdata1_64, instruction
            return cdna3.DS_vaddr_vdata0_vdata1_32, instruction
        if instruction.endswith("_b128"):
            return cdna3.DS_vaddr4_vdata, instruction
        if instruction.endswith("_b96"):
            return cdna3.DS_vaddr3_vdata, instruction
        if instruction.endswith("_b64"):
            return cdna3.DS_vaddr2_vdata, instruction
        return cdna3.DS_vaddr_vdata, instruction  # b8/b16/b32/addtid
    if instruction.startswith("ds_storexchg_"):
        if "2addr" in instruction:
            return cdna3.DS_vdst2_vaddr_vdata2_offset_gds, instruction
        return cdna3.DS_vdst_vaddr_vdata_offset_gds, instruction
    if instruction.startswith("ds_cmpstore_"):
        if instruction.startswith("ds_cmpstore_rtn"):
            if instruction.endswith(("_b64", "_f64")):
                return cdna3.DS_vdst_vaddr_vdata0_vdata1_64, instruction
            return cdna3.DS_vdst_vaddr_vdata0_vdata1_32, instruction
        if instruction.endswith(("_b64", "_f64")):
            return cdna3.DS_vaddr_vdata0_vdata1_64, instruction
        return cdna3.DS_vaddr_vdata0_vdata1_32, instruction
    if instruction.startswith("ds_load_"):
        if instruction.endswith("_b128"):
            return cdna3.DS_vdst4_vaddr, instruction
        if instruction.endswith("_b96"):
            return cdna3.DS_vdst3_vaddr, instruction
        if instruction.endswith("_b64") or "2addr" in instruction:
            return cdna3.DS_vdst2_vaddr, instruction
        return cdna3.DS_vdst_vaddr, instruction  # b32/i8/u8/i16/u16/d16/addtid
    if instruction == "ds_ordered_count":
        return cdna3.DS_vdst_vaddr, instruction
    if instruction == "ds_bvh_stack_rtn_b32":
        return cdna3.DS_vdst_vaddr_vdata_offset_gds, instruction
    return cdna3.DS(instruction=instruction)


DS = _tolerant(DS)
FLAT = _tolerant(cdna3.FLAT)
EXP = ENC_EXP
FLAT_GLBL_SCRATCH = _tolerant(cdna3.FLAT_GLBL_SCRATCH)
SOP1 = _tolerant(cdna3.SOP1)
SOP2 = _tolerant(cdna3.SOP2)
SOPC = _tolerant(cdna3.SOPC)
SOPK = _tolerant(cdna3.SOPK)
SOPP = _tolerant(cdna3.SOPP)
SMEM = _tolerant(cdna3.SMEM)
VOP1 = _tolerant(cdna3.VOP1)
VOP2_BASE = _tolerant(cdna3.ENC_VOP2_INST_LITERAL)
VOP3 = _tolerant(cdna3.VOP3)
VOP3_SDST = _tolerant(cdna3.VOP3_SDST)
VOP3P = _tolerant(cdna3.VOP3P)
VOPC = _tolerant(cdna3.VOPC)
MUBUF = _tolerant(cdna3.MUBUF)
MTBUF = _tolerant(cdna3.MTBUF)


def VOP1_VOP_DPP16(instruction: str) -> tuple[FunctionType | None, str]:
    # gfx11 DPP16 for VOP1 = llvm mnemonic <base>_dpp, DPP32 control — the
    # CDNA3 dpp selectors accept that mnemonic via their base fallback.
    try:
        return cdna3.VOP1_dpp(instruction=instruction + "_dpp")
    except Exception:
        return None, instruction


def VOP2_VOP_DPP16(instruction: str) -> tuple[FunctionType | None, str]:
    # gfx11 DPP16 for VOP2 = llvm mnemonic <base>_dpp, DPP32 control
    try:
        return cdna3.VOP2_VOP_DPP(instruction=instruction + "_dpp")
    except Exception:
        return None, instruction


def VOP3_VOP_DPP16(instruction: str) -> tuple[None, str]:
    # TODO(rdna3.5): VOP3+DPP16 combined encoding (vop3 sel-modifiers + dpp)
    return _not_impl(instruction)


def VOP3P_VOP_DPP16(instruction: str) -> tuple[FunctionType | None, str]:
    # gfx11 DPP16 for VOP3P = llvm mnemonic <base>_dpp (VOP3P base selector
    # accepts it via its fallback)
    try:
        return cdna3.VOP3P(instruction=instruction + "_dpp")
    except Exception:
        return None, instruction


def VOP3_SDST_ENC_VOP_DPP16(instruction: str) -> tuple[None, str]:
    return _not_impl(instruction)


def VOPC_VOP_DPP16(instruction: str) -> tuple[None, str]:
    return _not_impl(instruction)


ENCODINGS: EncodingLUT = {
    'ENC_DS': DS,
    'ENC_EXP': EXP,
    'ENC_FLAT': FLAT,
    'ENC_FLAT_GLOBAL': FLAT_GLBL_SCRATCH,
    'ENC_FLAT_SCRATCH': FLAT_GLBL_SCRATCH,
    'ENC_LDSDIR': ENC_LDSDIR,
    'ENC_MIMG': ENC_MIMG,
    'ENC_MUBUF': MUBUF,
    'ENC_MTBUF': MTBUF,
    'ENC_SOP1': SOP1,
    'SOP1_INST_LITERAL': SOP1,
    'ENC_SOP2': SOP2,
    'SOP2_INST_LITERAL': SOP2,
    'ENC_SOPC': SOPC,
    'SOPC_INST_LITERAL': SOPC,
    'ENC_SOPK': SOPK,
    'SOPK_INST_LITERAL': SOPK,
    'ENC_SOPP': SOPP,
    'ENC_SMEM': SMEM,
    'ENC_VINTERP': ENC_VINTERP,
    'ENC_VOP1': VOP1,
    'VOP1_INST_LITERAL': VOP1,
    'VOP1_VOP_DPP16': VOP1_VOP_DPP16,
    'VOP1_VOP_DPP8': _dpp8,
    'ENC_VOP2': VOP2_BASE,
    'VOP2_INST_LITERAL': VOP2_BASE,
    'VOP2_VOP_DPP16': VOP2_VOP_DPP16,
    'VOP2_VOP_DPP8': _dpp8,
    'ENC_VOP3': VOP3,
    'VOP3_INST_LITERAL': VOP3,
    'VOP3_VOP_DPP16': VOP3_VOP_DPP16,
    'VOP3_VOP_DPP8': _dpp8,
    'VOP3_SDST_ENC': VOP3_SDST,
    'VOP3_SDST_ENC_INST_LITERAL': VOP3_SDST,
    'VOP3_SDST_ENC_VOP_DPP16': VOP3_SDST_ENC_VOP_DPP16,
    'VOP3_SDST_ENC_VOP_DPP8': _dpp8,
    'ENC_VOP3P': VOP3P,
    'VOP3P_INST_LITERAL': VOP3P,
    'VOP3P_VOP_DPP16': VOP3P_VOP_DPP16,
    'VOP3P_VOP_DPP8': _dpp8,
    'ENC_VOPC': VOPC,
    'VOPC_INST_LITERAL': VOPC,
    'VOPC_VOP_DPP16': VOPC_VOP_DPP16,
    'VOPC_VOP_DPP8': _dpp8,
    'MIMG_NSA1': MIMG_NSA1,
    'VOPDXY': VOPDXY,
    'VOPDXY_INST_LITERAL': VOPDXY,
}

EXPORTS: ExportTypes = dict(cdna3.EXPORTS)
EXPORT_REGS: ExportRegisters = cdna3.EXPORT_REGS
