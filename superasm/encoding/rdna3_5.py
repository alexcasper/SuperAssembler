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
from typing import Sequence
import inspect

from . import cdna3
from .cdna3 import (
    OpSel, to_bankmask_mod, to_boundctrl_mod, to_clamp_mod,
    to_neg_hi_mod, to_neg_lo_mod, to_opsel_mod,
    to_div_mod, to_mul_mod, to_quadperm_mod, to_rowhalfmirror_mod,
    to_rowmirror_mod, to_rownewbcast_mod, to_rowror_mod, to_rowshl_mod,
    to_rowshr_mod, to_waverol_mod, to_waveshl_mod, to_waveshr_mod,
)
from ..function import Function
from ..operands import InlineConstValue, Mod, Null, Off, Opr
from ..regs import SReg, UImm16, VReg, Vcc, VccLo, assert_if_length, assert_length, to_opr, to_uimm16
from .generic import EncodingLUT, ExportRegisters, ExportTypes


def _not_impl(instruction: str) -> tuple[None, str]:
    # skip-selector: generator logs "skipping [2]" and continues
    return None, instruction


# gfx11 VINTERP: v_interp_{p10,p2}[_rtz]_{f32,f16_f32} vdst, src0, src1, src2
# Source: RDNA3.5 ISA 15.4.1 (fields) and 12.3 Table 58 (semantics).
# - SRC0/1/2 are VGPR arguments (Table 58). llvm-mc rejects SGPRs and constants.
# - NEG is 3 bits, one per source, given as neg(vN) on the operand. The format
#   has NO ABS field. llvm-mc 20 accepts |vN| but silently drops it (the
#   encoding is byte-identical to the plain form), so the facade refuses abs().
# - wait_exp: WAITEXP[10:8], 0-7. This is the built-in "s_waitcnt EXPcnt <= N"
#   for data produced by LDS_PARAM_LOAD.
# - op_sel[4] ([src0,src1,src2,dst] high-half select) only on the f16 forms,
#   and must be 0 otherwise (ISA). clamp = clamp to [0, 1.0].
# Hazards (ISA 12.2/12.3, NOT enforced here): consumers of LDS_PARAM_LOAD /
# LDS_DIRECT_LOAD results must wait on EXPcnt (wait_exp, or s_waitcnt
# expcnt). Mixed exports and LDS-direct/param loads from one wave may complete
# out of order (both use EXPcnt). VINTERP takes no DPP.
class WaitExpMod(Mod):
    def __init__(self, n: int) -> None:
        assert 0 <= n <= 7, "wait_exp is 3 bits (0-7)"
        super().__init__(f"wait_exp:{n}")


def _vinterp_srcs(instruction: str, *srcs):
    for x in srcs:
        assert isinstance(x, VReg), f"{instruction}: VINTERP sources must be VGPRs (neg(v) allowed)"
        assert type(x).__name__ != "VRegAbs", f"{instruction}: VINTERP has no ABS field (llvm-mc would silently drop it)"


def _vinterp_f32(instruction: str, context: Function, vdst: VReg, src0: VReg, src1: VReg, src2: VReg,
                 wait_exp: int | None = None, clamp: int | None = None) -> VReg:
    _vinterp_srcs(instruction, src0, src1, src2)
    # llvm-mc 20 requires the order: clamp, op_sel, wait_exp
    context.add_inst(instruction, vdst, src0, src1, src2,
                     to_clamp_mod(clamp), WaitExpMod(wait_exp) if wait_exp is not None else None)
    return vdst


def _vinterp_f16(instruction: str, context: Function, vdst: VReg, src0: VReg, src1: VReg, src2: VReg,
                 op_sel: OpSel | None = None, wait_exp: int | None = None, clamp: int | None = None) -> VReg:
    _vinterp_srcs(instruction, src0, src1, src2)
    context.add_inst(instruction, vdst, src0, src1, src2, to_clamp_mod(clamp), to_opsel_mod(op_sel=op_sel, check_cnt=4),
                     WaitExpMod(wait_exp) if wait_exp is not None else None)
    return vdst


def ENC_VINTERP(instruction: str):
    match instruction:
        case "v_interp_p10_f32" | "v_interp_p2_f32":
            return _vinterp_f32, instruction
        case "v_interp_p10_f16_f32" | "v_interp_p2_f16_f32" | "v_interp_p10_rtz_f16_f32" | "v_interp_p2_rtz_f16_f32":
            return _vinterp_f16, instruction
    return _not_impl(instruction)


# gfx11 LDSDIR: lds_param_load vdst, attr<N>.<chan> [wait_vdst:K] and
#               lds_direct_load vdst [wait_vdst:K]
# Source: RDNA3.5 ISA 15 (LDSDIR fields: VDST, ATTR_CHAN[9:8], ATTR[15:10] =
# 0-32, WAIT_VA[19:16] = 0-15) and 12.2 (semantics). There is no offset or
# cache-policy field, so this needs no memory-modifier signature. M0 is read
# implicitly and must be set first (ISA 12.2): for LDS_DIRECT_LOAD,
# M0 = {DataType[18:16], LDS byte address[15:0]} (DWORD aligned); for
# LDS_PARAM_LOAD, M0 = {new_prim_mask[31:16], lds_param_offset[15:0]}.
# LDS_DIRECT_LOAD has no attribute operand (llvm-mc rejects one).
# Hazards (ISA 12.2, NOT enforced): consumers wait on EXPcnt (s_waitcnt
# expcnt, or VINTERP wait_exp). WAR against earlier VALU reads of vdst is
# resolved with wait_vdst (the max outstanding VALU ops). A WAR against an
# earlier VMEM reading vdst needs any VALU or export issued in between.
# LDS_DIRECT_LOAD writes per quad (EXEC per quad). gfx12 renamed these to
# ds_{param,direct}_load with different wait fields, so they do not carry over.
class AttrOpr(Opr):
    def __init__(self, attr: int, chan: str) -> None:
        super().__init__()
        assert 0 <= attr <= 32, "LDS_PARAM_LOAD attr is 0-32 (ISA 15 LDSDIR ATTR)"
        assert chan in ("x", "y", "z", "w"), "attr channel is x/y/z/w"
        self.attr, self.chan = attr, chan

    def eval(self) -> str:
        return f"attr{self.attr}.{self.chan}"


class WaitVdstMod(Mod):
    def __init__(self, n: int) -> None:
        assert 0 <= n <= 15, "wait_vdst is 4 bits (0-15)"
        super().__init__(f"wait_vdst:{n}")


def _lds_param_load(instruction: str, context: Function, vdst: VReg, attr: int, chan: str,
                    wait_vdst: int | None = None) -> VReg:
    assert isinstance(vdst, VReg), f"{instruction}: vdst must be a VGPR"
    context.add_inst(instruction, vdst, AttrOpr(attr, chan), WaitVdstMod(wait_vdst) if wait_vdst is not None else None)
    return vdst


def _lds_direct_load(instruction: str, context: Function, vdst: VReg, wait_vdst: int | None = None) -> VReg:
    assert isinstance(vdst, VReg), f"{instruction}: vdst must be a VGPR"
    context.add_inst(instruction, vdst, WaitVdstMod(wait_vdst) if wait_vdst is not None else None)
    return vdst


def ENC_LDSDIR(instruction: str):
    match instruction:
        case "lds_param_load":
            return _lds_param_load, instruction
        case "lds_direct_load":
            return _lds_direct_load, instruction
    return _not_impl(instruction)


# ── gfx11 MIMG: typed, modifier-aware image signatures (alex-approved) ──
# Source: RDNA3.5 ISA 10 (Table 48, 10.1.1) and 15 (MIMG fields).
# - dim: DIM[4:2] (ISA Table 48): 0 1D, 1 2D, 2 3D, 3 CUBE, 4 1D_ARRAY,
#   5 2D_ARRAY, 6 2D_MSAA, 7 2D_MSAA_ARRAY. Given by name or 0-7, emitted
#   as dim:SQ_RSRC_IMG_<name> (llvm's order matches the ISA).
# - dmask: DMASK[11:8], 1-15. Data VGPRs = popcount(dmask) (halved, rounded
#   up, with d16), +1 with tfe (ISA 10.1.1). gather4*/msaa_load return 4
#   (2 with d16) and need a single-bit dmask. image_get_resinfo/get_lod follow
#   dmask (llvm-mc agrees).
# - unorm: UNRM must be 1 for stores and atomics (ISA). llvm-mc does NOT
#   enforce this, so the facade does.
# - d16: allowed only on the ISA's explicit list (IMAGE_SAMPLE*, IMAGE_GATHER4,
#   IMAGE_MSAA_LOAD, IMAGE_LOAD, IMAGE_LOAD_MIP, IMAGE_STORE, IMAGE_STORE_MIP).
#   llvm-mc also accepts d16 on gather4_* variants. The ISA lists only
#   IMAGE_GATHER4 (no wildcard), so this is OPEN (sunny-geu) and not offered.
# - lwe: NOT offered. ISA 10.1.1 says LWE (sampler ops) writes a status VGPR
#   at DST+1, the same as TFE. llvm-mc 20 sizes the destination from
#   dmask/d16/tfe only, so an lwe-only sample would declare a tuple one VGPR
#   short of what the ISA says is written. This is OPEN (sunny-geu).
# - r128: NOT offered. The ISA has an R128 bit, but llvm-mc 20 rejects gfx11
#   images with a 4-SGPR T#. srsrc is 8 SGPRs and ssamp is 4.
# - vaddr: a VGPR, a contiguous tuple, or (NSA) a list of up to 5 address
#   components, each a VGPR or a contiguous group (ISA: VADDR plus ADDR1-4).
#   A list of contiguous single VGPRs is emitted as a tuple. The address
#   count per op/dim/a16 is checked by llvm-mc ("image address size").
_MIMG_DIMS = ("1D", "2D", "3D", "CUBE", "1D_ARRAY", "2D_ARRAY", "2D_MSAA", "2D_MSAA_ARRAY")
_MIMG_D16_OK = ("image_load", "image_load_mip", "image_store", "image_store_mip", "image_msaa_load", "image_gather4")


class _NsaAddr(Opr):
    def __init__(self, parts) -> None:
        super().__init__()
        self.parts = [to_opr(x) for x in parts]

    def eval(self) -> str:
        return "[" + ", ".join(p.eval() for p in self.parts) + "]"


def _mimg_dim(dim) -> Mod:
    name = _MIMG_DIMS[dim] if isinstance(dim, int) else str(dim).upper().removeprefix("SQ_RSRC_IMG_")
    assert name in _MIMG_DIMS, f"dim must be one of {_MIMG_DIMS} or 0-7 (ISA Table 48)"
    return Mod(f"dim:SQ_RSRC_IMG_{name}")


def _mimg_vaddr(vaddr):
    if isinstance(vaddr, VReg):
        return vaddr
    parts = list(vaddr)
    flat_regs = all(isinstance(x, VReg) for x in parts)
    if flat_regs and all(parts[k + 1].index == parts[k].index + 1 for k in range(len(parts) - 1)):
        return to_opr(parts)  # contiguous: plain tuple, NSA=0
    assert 1 <= len(parts) <= 5, "NSA address: at most 5 components (VADDR + ADDR1-4)"
    return _NsaAddr(parts)


def _mimg_data(instruction, vdata, dmask, d16, tfe, fixed4=False):
    assert isinstance(dmask, int) and 1 <= dmask <= 15, "dmask is 4 bits, 1-15"
    if fixed4:
        assert bin(dmask).count("1") == 1, f"{instruction}: dmask must have exactly one bit set"
        n = 2 if d16 else 4
    else:
        n = bin(dmask).count("1")
        n = (n + 1) // 2 if d16 else n
    n += 1 if tfe else 0
    if n == 1 and isinstance(vdata, VReg):
        return vdata
    assert isinstance(vdata, (list, tuple)) and len(vdata) == n, f"{instruction}: data must be {n} VGPR(s) for dmask/d16/tfe"
    return to_opr(vdata)


def _mimg_mods(instruction, dmask, dim, unorm, glc, slc, dlc, a16, tfe, d16):
    if d16:
        base = instruction
        assert base in _MIMG_D16_OK or base.startswith("image_sample"), f"{instruction}: d16 not allowed (ISA D16 opcode list)"
    # llvm-mc 20 order: dmask dim unorm glc slc dlc a16 tfe d16
    return [Mod(f"dmask:{dmask:#x}"), _mimg_dim(dim), Mod("unorm") if unorm else None,
            Mod("glc") if glc else None, Mod("slc") if slc else None, Mod("dlc") if dlc else None,
            Mod("a16") if a16 else None, Mod("tfe") if tfe else None, Mod("d16") if d16 else None]


def _mimg_srsrc(srsrc):
    assert isinstance(srsrc, (list, tuple)) and len(srsrc) == 8, "gfx11 image T# is 8 SGPRs (r128 is not assemblable)"
    return to_opr(srsrc)


# M1: no sampler: load/load_mip/load_pck(_sgn)/load_mip_pck(_sgn), msaa_load, get_resinfo
def _mimg_load(instruction: str, context: Function, vdata: VReg | Sequence[VReg], vaddr: VReg | Sequence[VReg],
               srsrc: Sequence[SReg], dmask: int, dim: str | int, unorm: int | None = None, glc: int | None = None,
               slc: int | None = None, dlc: int | None = None, a16: int | None = None, tfe: int | None = None,
               d16: int | None = None):
    fixed4 = instruction == "image_msaa_load"
    context.add_inst(instruction, _mimg_data(instruction, vdata, dmask, d16, tfe, fixed4), _mimg_vaddr(vaddr),
                     _mimg_srsrc(srsrc), *_mimg_mods(instruction, dmask, dim, unorm, glc, slc, dlc, a16, tfe, d16))
    return vdata


def _mimg_store(instruction: str, context: Function, vdata: VReg | Sequence[VReg], vaddr: VReg | Sequence[VReg],
                srsrc: Sequence[SReg], dmask: int, dim: str | int, unorm: int = 1, glc: int | None = None,
                slc: int | None = None, dlc: int | None = None, a16: int | None = None, d16: int | None = None):
    assert unorm == 1, f"{instruction}: UNRM must be 1 for image stores (ISA)"
    context.add_inst(instruction, _mimg_data(instruction, vdata, dmask, d16, None), _mimg_vaddr(vaddr),
                     _mimg_srsrc(srsrc), *_mimg_mods(instruction, dmask, dim, 1, glc, slc, dlc, a16, None, d16))


# M2 atomics. ISA 10 (image atomics): DMASK = the number of data DWORDs, and
# only 0x1 (32-bit, non-cmpswap), 0x3 (32-bit cmpswap or 64-bit non-cmpswap)
# or 0xf (64-bit cmpswap) are valid. llvm-mc accepts other masks; the facade
# does not. GLC = return the pre-op value (overwrites vdata). UNRM must be 1.
def _mimg_atomic(instruction: str, context: Function, vdata: VReg | Sequence[VReg], vaddr: VReg | Sequence[VReg],
                 srsrc: Sequence[SReg], dmask: int, dim: str | int, unorm: int = 1, glc: int | None = None,
                 slc: int | None = None, dlc: int | None = None, a16: int | None = None, tfe: int | None = None):
    ok = (0x3, 0xF) if instruction == "image_atomic_cmpswap" else (0x1, 0x3)
    assert dmask in ok, f"{instruction}: dmask must be one of {[hex(x) for x in ok]} (ISA image atomics)"
    assert unorm == 1, f"{instruction}: UNRM must be 1 for image atomics (ISA)"
    context.add_inst(instruction, _mimg_data(instruction, vdata, dmask, None, tfe), _mimg_vaddr(vaddr),
                     _mimg_srsrc(srsrc), *_mimg_mods(instruction, dmask, dim, 1, glc, slc, dlc, a16, tfe, None))
    return vdata


# M3 sampler ops: image_sample*, image_gather4*, image_get_lod. Same as M1,
# plus ssamp (the 4-SGPR S#). gather4* return 4 VGPRs (2 with d16) and need a
# single-bit dmask (the component to gather). sample*/get_lod follow dmask.
# d16 is offered on image_sample* and image_gather4 only, per the ISA D16
# list (OPEN for the other gather4 variants; see the header).
def _mimg_sample(instruction: str, context: Function, vdata: VReg | Sequence[VReg], vaddr: VReg | Sequence[VReg],
                 srsrc: Sequence[SReg], ssamp: Sequence[SReg], dmask: int, dim: str | int, unorm: int | None = None,
                 glc: int | None = None, slc: int | None = None, dlc: int | None = None, a16: int | None = None,
                 tfe: int | None = None, d16: int | None = None):
    assert isinstance(ssamp, (list, tuple)) and len(ssamp) == 4, "ssamp (S#) is 4 SGPRs"
    fixed4 = instruction.startswith("image_gather4")
    context.add_inst(instruction, _mimg_data(instruction, vdata, dmask, d16, tfe, fixed4), _mimg_vaddr(vaddr),
                     _mimg_srsrc(srsrc), to_opr(ssamp),
                     *_mimg_mods(instruction, dmask, dim, unorm, glc, slc, dlc, a16, tfe, d16))
    return vdata


# M4 ray tracing: image_bvh_intersect_ray / image_bvh64_intersect_ray. Per
# RDNA3.5 ISA 10.9 (Table 53 and its restrictions): data is 4 VGPRs; the
# T# is 4 SGPRs (R128=1); DMASK=0xf, UNRM=1, DIM=0, D16/LWE/TFE=0 are all
# fixed, so llvm-mc sets them implicitly and the facade exposes none.
# Address VGPRs: BVH 11 (8 with a16), BVH64 12 (9 with a16), either as one
# contiguous tuple or as NSA groups such as [node, extent, origin[3],
# dir[3], inv_dir[3]]. llvm-mc also rejects glc/slc/dlc here.
def _mimg_bvh(instruction: str, context: Function, vdata: Sequence[VReg], vaddr: Sequence[VReg | Sequence[VReg]],
              srsrc: Sequence[SReg], a16: int | None = None):
    want = (12 if "bvh64" in instruction else 11) - (3 if a16 else 0)
    got = sum(len(x) if isinstance(x, (list, tuple)) else 1 for x in vaddr)
    assert got == want, f"{instruction}: {want} address VGPRs (ISA Table 53), got {got}"
    assert isinstance(vdata, (list, tuple)) and len(vdata) == 4, "BVH returns 4 VGPRs"
    assert isinstance(srsrc, (list, tuple)) and len(srsrc) == 4, "BVH T# is 4 SGPRs (R128=1)"
    flat = [r for x in vaddr for r in (x if isinstance(x, (list, tuple)) else [x])]
    contiguous = all(flat[k + 1].index == flat[k].index + 1 for k in range(len(flat) - 1))
    addr = to_opr(flat) if contiguous else _mimg_vaddr(vaddr)
    context.add_inst(instruction, to_opr(vdata), addr, to_opr(srsrc), Mod("a16") if a16 else None)
    return vdata


_MIMG_LOADS = ("image_load", "image_load_mip", "image_load_pck", "image_load_pck_sgn", "image_load_mip_pck",
               "image_load_mip_pck_sgn", "image_msaa_load", "image_get_resinfo")
_MIMG_STORES = ("image_store", "image_store_mip", "image_store_pck", "image_store_mip_pck")


def ENC_MIMG(instruction: str):
    if instruction in _MIMG_LOADS:
        return _mimg_load, instruction
    if instruction in _MIMG_STORES:
        return _mimg_store, instruction
    if instruction.startswith("image_atomic_"):
        return _mimg_atomic, instruction
    if instruction.startswith(("image_sample", "image_gather4")) or instruction == "image_get_lod":
        return _mimg_sample, instruction
    if instruction in ("image_bvh_intersect_ray", "image_bvh64_intersect_ray"):
        return _mimg_bvh, instruction
    return _not_impl(instruction)


MIMG_NSA1 = ENC_MIMG  # NSA is chosen per call from the vaddr shape; same encoder




# gfx11 EXP: exp <target> vsrc0, vsrc1, vsrc2, vsrc3 [done] [row_en]
# Source: RDNA3.5 ISA chapter 14 + 15 (EXP fields: EN[3:0], TARGET[9:4],
# DONE[11], ROW[13], VSRC0-3). EN is derived from which sources are OFF.
# Targets: mrt0-7 (0-7), mrtz (8), pos0-4 (12-16; pos4 is stereo), prim (20),
# dual_src_blend0/1 (21/22). llvm-mc's TARGET encodings match this table.
# gfx11 has NO compressed-export bit: the gfx9/10 `compr` and `vm` fields
# are gone, and llvm-mc rejects both. A 16-bit ("compressed") export is the same
# instruction with data the shader has pre-packed (e.g. v_cvt_pk_rtz_f16_f32):
# vsrc0 = {G,R} / {y,x}, vsrc1 = {A,B} / {w,z}, vsrc2/3 = OFF. Whether a target
# is 16-bit is pipeline export-format state, not an instruction field (ISA 14).
# Hazards/rules (ISA 14 and 12.2, NOT enforced): each target exported at most
# once; the last pixel/position export needs done; prim export needs done;
# exports and LDS-direct/param loads share EXPcnt and may complete out of order.
_EXP_TARGETS = ({f"mrt{i}" for i in range(8)} | {"mrtz", "prim", "dual_src_blend0", "dual_src_blend1"}
                | {f"pos{i}" for i in range(5)})


class ExpTarget(Opr):
    def __init__(self, name: str) -> None:
        super().__init__()
        assert name in _EXP_TARGETS, f"invalid gfx11 export target {name!r} (valid: {sorted(_EXP_TARGETS)})"
        self.name = name

    def eval(self) -> str:
        return self.name


def _exp(instruction: str, context: Function, target: str, vsrc0: VReg | Off, vsrc1: VReg | Off,
         vsrc2: VReg | Off, vsrc3: VReg | Off, done: int | None = None, row_en: int | None = None) -> None:
    # Annotated str: the generated facade does not import ExpTarget. An ExpTarget
    # object is accepted at runtime too.
    tgt = target if isinstance(target, ExpTarget) else ExpTarget(target)
    for x in (vsrc0, vsrc1, vsrc2, vsrc3):
        assert isinstance(x, (VReg, Off)), f"{instruction}: export sources must be VGPRs or OFF"
    # The target is space-separated from the mnemonic in llvm syntax
    # (`exp mrt0 v0, ...`), and the operand printer joins operands with ", ",
    # so the target rides with the mnemonic.
    context.add_inst(f"{instruction} {tgt.eval()}", vsrc0, vsrc1, vsrc2, vsrc3,
                     Mod("done") if done else None, Mod("row_en") if row_en else None)


def ENC_EXP(instruction: str):
    if instruction in ("exp", "export"):
        return _exp, instruction
    return _not_impl(instruction)


def VOPDXY(instruction: str) -> tuple[None, str]:
    return _not_impl(instruction)


def _dpp8(instruction: str) -> tuple[None, str]:
    # fallback: DPP8 forms whose base family has no dpp8 impl yet
    return _not_impl(instruction)


class Dpp8Mod(Mod):
    """DPP8 control: dpp8:[s0..s7] (8 one-bit-per-lane selection values)."""

    def __init__(self, sel8: Sequence[int]) -> None:
        super().__init__("dpp8")
        assert len(sel8) == 8, f"Dpp8Sel needs 8 values, got {sel8}"
        self.sel8: Sequence[int] = sel8

    def eval(self) -> str:
        return "dpp8:[" + ", ".join(str(v) for v in self.sel8) + "]"


def _vop1_dpp8(instruction: str, context: Function, vdst: VReg, vsrc: VReg,
               dpp8: Sequence[int]) -> VReg:
    # gfx11 DPP8 for VOP1 = llvm mnemonic <base>_dpp + dpp8:[...] modifier
    context.add_inst(instruction, vdst, vsrc, Dpp8Mod(dpp8))
    return vdst


def _vop2_dpp8(instruction: str, context: Function, vdst: VReg, src0: VReg, src1: VReg,
               dpp8: Sequence[int]) -> VReg:
    context.add_inst(instruction, vdst, src0, src1, Dpp8Mod(dpp8))
    return vdst


def _vop3_e64_dpp8(instruction: str, context: Function, vdst: VReg, src0, src1, src2,
                   dpp8: Sequence[int]) -> VReg:
    # VOP3+DPP8: llvm mnemonic <base>_e64_dpp (int-style; no clamp/omod here)
    context.add_inst(instruction, vdst, cdna3.to_opr(src0), cdna3.to_opr(src1),
                     cdna3.to_opr(src2), Dpp8Mod(dpp8))
    return vdst


def _vopc_dpp8_vcc(instruction: str, context: Function, dst: Vcc, src0: VReg, src1: VReg,
                   dpp8: Sequence[int]) -> Vcc:
    context.add_inst(instruction, dst, src0, src1, Dpp8Mod(dpp8))
    return dst


def _vopc_dpp8_exec(instruction: str, context: Function, src0: VReg, src1: VReg,
                    dpp8: Sequence[int]) -> None:
    # v_cmpx_*_dpp8: exec is the implicit destination
    context.add_inst(instruction, src0, src1, Dpp8Mod(dpp8))


def VOP1_VOP_DPP8(instruction: str) -> tuple[FunctionType | None, str]:
    return _vop1_dpp8, instruction + "_dpp"


def VOP2_VOP_DPP8(instruction: str) -> tuple[FunctionType | None, str]:
    return _vop2_dpp8, instruction + "_dpp"


def VOP3_VOP_DPP8(instruction: str) -> tuple[FunctionType | None, str]:
    return _vop3_e64_dpp8, instruction + "_e64_dpp"


def VOP3_SDST_ENC_VOP_DPP8(instruction: str) -> tuple[FunctionType | None, str]:
    return _vop3_e64_dpp8, instruction + "_e64_dpp"


def VOP3P_VOP_DPP8(instruction: str) -> tuple[FunctionType | None, str]:
    return _vop2_dpp8, instruction + "_dpp"


def VOPC_VOP_DPP8(instruction: str) -> tuple[FunctionType | None, str]:
    if instruction.startswith("v_cmpx"):
        return _vopc_dpp8_exec, instruction
    return _vopc_dpp8_vcc, instruction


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
_SOPK_CDNA3 = _tolerant(cdna3.SOPK)


# gfx11 SOPK split-counter waits (no gfx9 equivalent in the CDNA3 tables):
#   s_waitcnt_{vscnt,vmcnt,lgkmcnt,expcnt} sdst, simm16
# llvm form: `s_waitcnt_vscnt null, 0x0` (llvm/test/MC/AMDGPU/gfx11_asm_sopk.s).
# gfx11 llvm-mc rejects any sdst other than null ("src0 must be null"), so the
# facade only takes NULL; the wait is on simm16 alone.
def _sopk_waitcnt_split(instruction: str, context: Function, sdst: Null, simm16: UImm16 | int) -> None:
    assert isinstance(sdst, Null), f"{instruction}: gfx11 requires sdst = null"
    context.add_inst(instruction, sdst, to_uimm16(simm16))


def _sopk_version(instruction: str, context: Function, simm16: UImm16 | int) -> None:
    context.add_inst(instruction, to_uimm16(simm16))


def SOPK(instruction: str):
    match instruction:
        case "s_waitcnt_vscnt" | "s_waitcnt_vmcnt" | "s_waitcnt_lgkmcnt" | "s_waitcnt_expcnt":
            return _sopk_waitcnt_split, instruction
        case "s_version":
            return _sopk_version, instruction
    return _SOPK_CDNA3(instruction)
SOPP = _tolerant(cdna3.SOPP)
SMEM = _tolerant(cdna3.SMEM)
VOP1 = _tolerant(cdna3.VOP1)
VOP2_BASE = _tolerant(cdna3.ENC_VOP2_INST_LITERAL)
VOP3_CDNA3 = _tolerant(cdna3.VOP3)


# Class D: gfx11-new VOP3 ops with no gfx9 name in the CDNA3 VOP3 tables.
# Before this they were reachable only as their DPP8 (_e64_dpp) form. The
# CDNA3 encoders take the mnemonic as a parameter, so each one binds to the
# encoder of a gfx9 sibling with the same operand/modifier shape. Every
# binding is pinned in tests/test_rdna3_5_gaps.py (llvm-mc -mcpu=gfx1150).
_VOP3_GFX11_SIBLING: dict[str, str] = {
    # D1: 32-bit integer
    "v_xor3_b32": "v_or3_b32",
    "v_maxmin_i32": "v_max3_i32", "v_minmax_i32": "v_max3_i32",
    "v_maxmin_u32": "v_max3_u32", "v_minmax_u32": "v_max3_u32",
    "v_add_nc_i32": "v_add_i32", "v_sub_nc_i32": "v_sub_i32",
    # D2: f32 (3-src float with clamp/omod; 2-src f32 -> packed-16 converts)
    "v_maxmin_f32": "v_max3_f32", "v_minmax_f32": "v_max3_f32",
    "v_fma_dx9_zero_f32": "v_fma_f32", "v_mullit_f32": "v_fma_f32",
    "v_cvt_pk_i16_f32": "v_cvt_pknorm_i16_f32", "v_cvt_pk_u16_f32": "v_cvt_pknorm_u16_f32",
    "v_cvt_pk_norm_i16_f32": "v_cvt_pknorm_i16_f32", "v_cvt_pk_norm_u16_f32": "v_cvt_pknorm_u16_f32",
    # D3: 16-bit (fake16 register syntax, the gfx1150 llvm-mc default)
    "v_add_nc_i16": "v_add_i16", "v_sub_nc_i16": "v_add_i16",
    "v_add_nc_u16": "v_add_i16", "v_sub_nc_u16": "v_add_i16",   # op_sel + clamp shape (llvm-mc accepts op_sel on all four)
    "v_and_b16": "v_and_b32", "v_or_b16": "v_and_b32", "v_xor_b16": "v_and_b32",  # no op_sel (llvm-mc: "not a valid operand")
    "v_maxmin_f16": "v_max3_f16", "v_minmax_f16": "v_max3_f16",
    "v_cvt_pk_norm_i16_f16": "v_cvt_pknorm_i16_f16", "v_cvt_pk_norm_u16_f16": "v_cvt_pknorm_u16_f16",
}


# v_cndmask_b32 (VOP3 form) / v_cndmask_b16: vdst, src0, src1, src2 (lane mask).
# The CDNA3 encoder asserts a wave64 SGPR-pair mask, which is the same root
# cause as gap C. In wave32 (gfx1150 native) the mask is one SGPR or vcc_lo.
def _vop3_cndmask(instruction: str, context: Function, vdst: VReg, src0: cdna3.VOP3_SRC32_d578c4,
                  src1: cdna3.VOP3_SRC32_d578c4, src2: SReg | VccLo | Sequence[SReg] | Vcc) -> VReg:
    context.add_inst(instruction, vdst, to_opr(src0), to_opr(src1), _carry(src2))
    return vdst


# v_dot2_f16_f16 / v_dot2_bf16_bf16: vdst, src0(pk), src1(pk), src2, op_sel[4].
# No sibling shape fits: llvm-mc rejects clamp/omod on these.
def _vop3_dot2_16(instruction: str, context: Function, vdst: VReg, src0: cdna3.VOP3_SRC32_d578c4,
                  src1: cdna3.VOP3_SRC32_d578c4, src2: cdna3.VOP3_SRC32_d578c4, op_sel: OpSel | None = None) -> VReg:
    context.add_inst(instruction, vdst, to_opr(src0), to_opr(src1), to_opr(src2), to_opsel_mod(op_sel=op_sel, check_cnt=4))
    return vdst


# v_permlane16_b32 / v_permlanex16_b32: vdst, src0(VGPR), src1, src2, where
# src1/src2 are SGPRs or constants forming the 64-bit lane-select pattern.
# Per the RDNA3.5/RDNA4 ISA, OPSEL is overloaded for V_PERMLANE*:
# OPSEL[0] = FI (fetch inactive) and OPSEL[1] = BOUND_CTRL. The other bits
# are reserved, and ABS/NEG/OMOD must be zero. They are exposed as named fi /
# bound_ctrl and emitted in llvm's op_sel:[fi,bound_ctrl] syntax. llvm-mc
# encodes op_sel:[1,0] as OPSEL bit 0.
def _vop3_permlane16(instruction: str, context: Function, vdst: VReg, src0: VReg,
                     src1: SReg | InlineConstValue | int, src2: SReg | InlineConstValue | int,
                     fi: int | None = None, bound_ctrl: int | None = None) -> VReg:
    assert isinstance(src0, VReg), f"{instruction}: src0 must be a VGPR"
    assert not isinstance(src1, VReg) and not isinstance(src2, VReg), f"{instruction}: src1/src2 must be SGPR or constant"
    op_sel = None if not (fi or bound_ctrl) else [1 if fi else 0, 1 if bound_ctrl else 0]
    context.add_inst(instruction, vdst, src0, to_opr(src1), to_opr(src2), to_opsel_mod(op_sel=op_sel, check_cnt=2))
    return vdst


_VOP3_GFX11_CUSTOM = {
    "v_permlane16_b32": (_vop3_permlane16, "v_permlane16_b32"),
    "v_permlanex16_b32": (_vop3_permlane16, "v_permlanex16_b32"),
    "v_cndmask_b32": (_vop3_cndmask, "v_cndmask_b32_e64"),
    "v_cndmask_b16": (_vop3_cndmask, "v_cndmask_b16"),
    "v_dot2_f16_f16": (_vop3_dot2_16, "v_dot2_f16_f16"),
    "v_dot2_bf16_bf16": (_vop3_dot2_16, "v_dot2_bf16_bf16"),
}


def VOP3(instruction: str):
    custom = _VOP3_GFX11_CUSTOM.get(instruction)
    if custom is not None:
        return custom
    sibling = _VOP3_GFX11_SIBLING.get(instruction)
    if sibling is not None:
        py_func, _ = cdna3.VOP3(instruction=sibling)
        return py_func, instruction
    return VOP3_CDNA3(instruction)
VOP3_SDST_CDNA3 = _tolerant(cdna3.VOP3_SDST)


# gfx11 carry-out/borrow SDST family, wave-agnostic. The CDNA3 encoders
# assert a 64-bit (wave64) sdst. gfx1150 runs natively in wave32, where llvm-mc
# requires a single SGPR / vcc_lo / null and rejects s[N:N+1] ("invalid
# operand"). We accept one register for wave32 or a pair/vcc for wave64.
# The assembler checks the choice against the kernel's wave size.
def _carry(sdst):
    if isinstance(sdst, (list, tuple)):
        assert len(sdst) in (1, 2), f"carry sdst must be 1 (wave32) or 2 (wave64) SGPRs, got {len(sdst)}"
        return to_opr(sdst[0]) if len(sdst) == 1 else to_opr(sdst)
    return to_opr(sdst)


# v_add_co_u32 / v_sub_co_u32 / v_subrev_co_u32 (VOP3-only on gfx11):
#   vdst, sdst(carry-out), src0, src1 [clamp]
def _vop3_sdst_co(instruction: str, context: Function, vdst: VReg, sdst: SReg | VccLo | Null | Sequence[SReg] | Vcc,
                  src0: cdna3.VOP3_SRC32_d578c4, src1: cdna3.VOP3_SRC32_d578c4, clamp: int | None = None):
    context.add_inst(instruction, vdst, _carry(sdst), to_opr(src0), to_opr(src1), to_clamp_mod(clamp))
    return vdst, sdst


# v_add_co_ci_u32_e64 / v_sub_co_ci_u32_e64 / v_subrev_co_ci_u32_e64 (gfx9 v_addc_co_u32):
#   vdst, sdst(carry-out), src0, src1, src2(carry-in) [clamp]
# This is the hi half of a 64-bit add with explicit carry registers. The VOP2
# form v_add_co_ci_u32 (implicit vcc_lo) was already generated.
def _vop3_sdst_co_ci(instruction: str, context: Function, vdst: VReg, sdst: SReg | VccLo | Null | Sequence[SReg] | Vcc,
                     src0: cdna3.VOP3_SRC32_d578c4, src1: cdna3.VOP3_SRC32_d578c4,
                     src2: SReg | VccLo | Sequence[SReg] | Vcc, clamp: int | None = None):
    context.add_inst(instruction, vdst, _carry(sdst), to_opr(src0), to_opr(src1), _carry(src2), to_clamp_mod(clamp))
    return vdst, sdst


# v_mad_u64_u32 / v_mad_i64_i32: vdst[2], sdst, src0, src1, src2[2] [clamp]
def _vop3_sdst_mad64(instruction: str, context: Function, vdst: Sequence[VReg], sdst: SReg | VccLo | Null | Sequence[SReg] | Vcc,
                     src0: cdna3.VOP3_SRC32_d578c4, src1: cdna3.VOP3_SRC32_d578c4,
                     src2: cdna3.VOP3_SRC64_f73668, clamp: int | None = None):
    assert_length(vdst, 2)
    assert_if_length(src2, 2)
    context.add_inst(instruction, to_opr(vdst), _carry(sdst), to_opr(src0), to_opr(src1), to_opr(src2), to_clamp_mod(clamp))
    return vdst, sdst


def VOP3_SDST(instruction: str):
    match instruction:
        case "v_add_co_u32" | "v_sub_co_u32" | "v_subrev_co_u32":
            return _vop3_sdst_co, f"{instruction}_e64"
        case "v_add_co_ci_u32" | "v_sub_co_ci_u32" | "v_subrev_co_ci_u32":
            return _vop3_sdst_co_ci, f"{instruction}_e64"
        case "v_mad_u64_u32" | "v_mad_i64_i32":
            return _vop3_sdst_mad64, instruction
    return VOP3_SDST_CDNA3(instruction)
VOP3P_CDNA3 = _tolerant(cdna3.VOP3P)


# gfx11 WMMA (VOP3P), 16x16x16. Operand shapes and modifier legality come
# from llvm/test/MC/AMDGPU/gfx11_asm_wmma.s:
#   vdst/src2 (C/D): 8 VGPRs in wave32 (gfx1150 native), 4 in wave64.
#   src0/src1 (A/B): f16/bf16 8 VGPRs, iu8 4, iu4 2, same in both wave sizes.
#     VGPR tuples only; inline constants are rejected for A/B.
#   src2 may be an inline constant (1.0 / 1).
#   neg_lo/neg_hi: src0/src1 lanes only ([x,y,0]). For iu8/iu4 they set A/B
#     signedness.
#   op_sel:[0,0,1] only on f16/bf16-output forms (selects the D half).
#   clamp only on the integer forms.
_WMMA_AB_LEN = {"f16": 8, "bf16": 8, "iu8": 4, "iu4": 2}


def _wmma_check(instruction: str, vdst, src0, src1, src2, neg_lo, neg_hi):
    ab = _WMMA_AB_LEN[instruction.rsplit("_", 1)[1]]
    assert isinstance(vdst, Sequence) and len(vdst) in (8, 4), f"{instruction}: vdst must be 8 (wave32) or 4 (wave64) VGPRs"
    assert_length(src0, ab)
    assert_length(src1, ab)
    if isinstance(src2, Sequence):
        assert len(src2) == len(vdst), f"{instruction}: src2 must match vdst length {len(vdst)}"
    for name, n in (("neg_lo", neg_lo), ("neg_hi", neg_hi)):
        assert n is None or (len(n) == 3 and n[2] == 0), f"{instruction}: {name} applies to src0/src1 only ([x,y,0])"


def _wmma_f32(instruction: str, context: Function, vdst: Sequence[VReg], src0: Sequence[VReg], src1: Sequence[VReg],
              src2: Sequence[VReg] | InlineConstValue, neg_lo: OpSel | None = None, neg_hi: OpSel | None = None) -> Sequence[VReg]:
    _wmma_check(instruction, vdst, src0, src1, src2, neg_lo, neg_hi)
    context.add_inst(instruction, to_opr(vdst), to_opr(src0), to_opr(src1), to_opr(src2),
                     to_neg_lo_mod(neg_lo=neg_lo, check_cnt=3), to_neg_hi_mod(neg_hi=neg_hi, check_cnt=3))
    return vdst


def _wmma_f16(instruction: str, context: Function, vdst: Sequence[VReg], src0: Sequence[VReg], src1: Sequence[VReg],
              src2: Sequence[VReg] | InlineConstValue, op_sel: OpSel | None = None,
              neg_lo: OpSel | None = None, neg_hi: OpSel | None = None) -> Sequence[VReg]:
    _wmma_check(instruction, vdst, src0, src1, src2, neg_lo, neg_hi)
    assert op_sel is None or list(op_sel) in ([0, 0, 0], [0, 0, 1]), f"{instruction}: op_sel must be [0,0,0] or [0,0,1]"
    context.add_inst(instruction, to_opr(vdst), to_opr(src0), to_opr(src1), to_opr(src2),
                     to_opsel_mod(op_sel=op_sel, check_cnt=3),
                     to_neg_lo_mod(neg_lo=neg_lo, check_cnt=3), to_neg_hi_mod(neg_hi=neg_hi, check_cnt=3))
    return vdst


def _wmma_int(instruction: str, context: Function, vdst: Sequence[VReg], src0: Sequence[VReg], src1: Sequence[VReg],
              src2: Sequence[VReg] | InlineConstValue, neg_lo: OpSel | None = None, neg_hi: OpSel | None = None,
              clamp: int | None = None) -> Sequence[VReg]:
    _wmma_check(instruction, vdst, src0, src1, src2, neg_lo, neg_hi)
    context.add_inst(instruction, to_opr(vdst), to_opr(src0), to_opr(src1), to_opr(src2),
                     to_neg_lo_mod(neg_lo=neg_lo, check_cnt=3), to_neg_hi_mod(neg_hi=neg_hi, check_cnt=3),
                     to_clamp_mod(clamp))
    return vdst


# D4: gfx11 renamed gfx9 v_mad_mix* to v_fma_mix*. Same VOP3P shape
# (op_sel[3], op_sel_hi[3], clamp, abs/neg sources).
_VOP3P_GFX11_SIBLING: dict[str, str] = {
    "v_fma_mix_f32": "v_mad_mix_f32",
    "v_fma_mixlo_f16": "v_mad_mixlo_f16",
    "v_fma_mixhi_f16": "v_mad_mixhi_f16",
}


def VOP3P(instruction: str):
    sibling = _VOP3P_GFX11_SIBLING.get(instruction)
    if sibling is not None:
        py_func, _ = cdna3.VOP3P(instruction=sibling)
        return py_func, instruction
    match instruction:
        case "v_wmma_f32_16x16x16_f16" | "v_wmma_f32_16x16x16_bf16":
            return _wmma_f32, instruction
        case "v_wmma_f16_16x16x16_f16" | "v_wmma_bf16_16x16x16_bf16":
            return _wmma_f16, instruction
        case "v_wmma_i32_16x16x16_iu8" | "v_wmma_i32_16x16x16_iu4":
            return _wmma_int, instruction
    return VOP3P_CDNA3(instruction)
VOPC = _tolerant(cdna3.VOPC)
MUBUF_CDNA3 = _tolerant(cdna3.MUBUF)


# Typed, modifier-aware gfx11 MUBUF load/store signatures (approved by alex,
# 2026-12-07). The CDNA3 encoders expose gfx940 options (sc0/nt/sc1/lds),
# which gfx11 llvm-mc rejects, and have no glc/slc/dlc. This signature
# follows RDNA3.5 ISA 15 (MUBUF):
#   OFFSET[11:0] unsigned byte offset (0-4095), SLC[12], DLC[13], GLC[14],
#   TFE[53], OFFEN[54], IDXEN[55]. GLC means globally coherent (bypass L0).
#   SLC and DLC together select the L2 policy; DLC=1 means device coherent.
# - vaddr: one VGPR (offen or idxen), a VGPR pair (idxen+offen: index first,
#   then offset), or OFF.
# - offset is range-checked here. llvm-mc 20 accepts offset:4096 but encodes
#   offset 0, a silent truncation, so the facade asserts 0 <= offset <= 4095.
# - tfe (loads only; llvm-mc rejects it on stores) adds one status VGPR, so
#   the destination is N+1 registers.
_MUBUF_FMT_DWORDS = {"x": 1, "xy": 2, "xyz": 3, "xyzw": 4}
_MUBUF_D16_FMT_DWORDS = {"x": 1, "xy": 1, "xyz": 2, "xyzw": 2}
_MUBUF_B_DWORDS = {"b64": 2, "b96": 3, "b128": 4}


def _mubuf_dwords(instruction: str) -> int:
    tail = instruction.rsplit("_", 1)[1]
    if "_d16_format_" in instruction:
        return _MUBUF_D16_FMT_DWORDS[tail]
    if "_format_" in instruction:
        return _MUBUF_FMT_DWORDS[tail]
    return _MUBUF_B_DWORDS.get(tail, 1)


def _mubuf_mods(offen, idxen, offset, glc, slc, dlc, tfe):
    if offset is not None:
        assert 0 <= offset <= 4095, "MUBUF offset is 12-bit unsigned (0-4095); llvm-mc silently truncates larger values"
    # llvm-mc 20 modifier order: idxen, offen, offset, glc, slc, dlc, tfe
    out = [Mod("idxen") if idxen else None, Mod("offen") if offen else None,
           Mod(f"offset:{offset}") if offset else None,
           Mod("glc") if glc else None, Mod("slc") if slc else None, Mod("dlc") if dlc else None,
           Mod("tfe") if tfe else None]
    return out


def _mubuf_check_vaddr(vaddr, offen, idxen):
    if isinstance(vaddr, Off):
        assert not (offen or idxen), "vaddr=OFF cannot be combined with offen/idxen"
        return vaddr
    n = len(vaddr) if isinstance(vaddr, (list, tuple)) else 1
    assert n == (2 if (offen and idxen) else 1), "vaddr: 2 VGPRs for idxen+offen, else 1"
    assert offen or idxen, "a VGPR vaddr needs offen and/or idxen (or pass OFF)"
    return to_opr(vaddr)


def _mubuf_data(vdata, n):
    if n == 1 and isinstance(vdata, VReg):
        return vdata
    assert isinstance(vdata, (list, tuple)) and len(vdata) == n, f"data must be {n} VGPR(s)"
    return to_opr(vdata)


def _make_mubuf(kind: str, n: int):
    if kind == "load":
        def impl(instruction: str, context: Function, vdst: VReg | Sequence[VReg], vaddr: VReg | Sequence[VReg] | Off,
                 srsrc: Sequence[SReg], soffset: SReg | int, offen: int | None = None, idxen: int | None = None,
                 offset: int | None = None, glc: int | None = None, slc: int | None = None, dlc: int | None = None,
                 tfe: int | None = None):
            context.add_inst(instruction, _mubuf_data(vdst, n + (1 if tfe else 0)), _mubuf_check_vaddr(vaddr, offen, idxen),
                             to_opr(srsrc), to_opr(soffset), *_mubuf_mods(offen, idxen, offset, glc, slc, dlc, tfe))
            return vdst
    else:
        def impl(instruction: str, context: Function, vdata: VReg | Sequence[VReg], vaddr: VReg | Sequence[VReg] | Off,
                 srsrc: Sequence[SReg], soffset: SReg | int, offen: int | None = None, idxen: int | None = None,
                 offset: int | None = None, glc: int | None = None, slc: int | None = None, dlc: int | None = None):
            context.add_inst(instruction, _mubuf_data(vdata, n), _mubuf_check_vaddr(vaddr, offen, idxen),
                             to_opr(srsrc), to_opr(soffset), *_mubuf_mods(offen, idxen, offset, glc, slc, dlc, None))
    name = f"_mubuf_{kind}_x{n}"
    impl.__name__ = impl.__qualname__ = name
    globals()[name] = impl
    return impl


for _n in (1, 2, 3, 4):
    _make_mubuf("load", _n)
    _make_mubuf("store", _n)
del _n


# gfx11 MUBUF atomics, with the same typed signature (no tfe; llvm-mc rejects
# it on atomics). Per ISA 15 MUBUF, GLC on an atomic means "return the pre-op
# value to VGPR": the returned value overwrites vdata, and for cmpswap it is the
# first half. Data width: 1 VGPR for 32-bit ops, 2 for 64-bit ops, 2 for
# cmpswap b32/f32 (data + compare), 4 for cmpswap b64. The CDNA3 binding gave
# cmpswap_b64 only 1.
def _mubuf_atomic_dwords(instruction: str) -> int:
    wide = instruction.endswith(("_x2", "_b64", "_u64", "_i64", "_f64"))
    if "cmpswap" in instruction:
        return 4 if wide else 2
    return 2 if wide else 1


def _make_mubuf_atomic(n: int):
    def impl(instruction: str, context: Function, vdata: VReg | Sequence[VReg], vaddr: VReg | Sequence[VReg] | Off,
             srsrc: Sequence[SReg], soffset: SReg | int, offen: int | None = None, idxen: int | None = None,
             offset: int | None = None, glc: int | None = None, slc: int | None = None, dlc: int | None = None):
        context.add_inst(instruction, _mubuf_data(vdata, n), _mubuf_check_vaddr(vaddr, offen, idxen),
                         to_opr(srsrc), to_opr(soffset), *_mubuf_mods(offen, idxen, offset, glc, slc, dlc, None))
        return vdata
    impl.__name__ = impl.__qualname__ = f"_mubuf_atomic_x{n}"
    globals()[impl.__name__] = impl


for _n in (1, 2, 4):
    _make_mubuf_atomic(_n)
del _n


# buffer_gl0_inv / buffer_gl1_inv: MUBUF cache control with no operands and no
# modifiers (llvm-mc rejects glc on them). Per the ISA (16-MUBUF ops 43/44):
# GL0_INV writes back and invalidates the shader L0, and GL1_INV invalidates
# GL1 only. Each "returns ACK to shader". The instruction entries do not say
# which wait counter tracks that ACK, so none is asserted here.
def _mubuf_cache_inv(instruction: str, context: Function) -> None:
    context.add_inst(instruction)


def MUBUF(instruction: str):
    if instruction in ("buffer_gl0_inv", "buffer_gl1_inv"):
        return _mubuf_cache_inv, instruction
    if instruction.startswith("buffer_atomic_"):
        return globals()[f"_mubuf_atomic_x{_mubuf_atomic_dwords(instruction)}"], instruction
    for kind in ("load", "store"):
        if instruction.startswith(f"buffer_{kind}_"):
            return globals()[f"_mubuf_{kind}_x{_mubuf_dwords(instruction)}"], instruction
    return MUBUF_CDNA3(instruction)
MTBUF_CDNA3 = _tolerant(cdna3.MTBUF)


# Typed gfx11 MTBUF (tbuffer_*) signatures: the MUBUF fields plus
# FORMAT[25:19], a 7-bit unified buffer format from the ISA "Buffer Image
# format" table (RDNA3.5 ISA 15 MTBUF). It is taken as the raw field value
# 0-127 and emitted as format:N. llvm-mc rejects 128. When omitted, llvm-mc
# encodes its default (1). The CDNA3 encoders used gfx9 dfmt/nfmt and gfx940
# cache options. No tfe: the ISA has a TFE bit, but llvm-mc 20 rejects tfe on
# every gfx11 tbuffer form, so it cannot be assembled.
def _mtbuf_format(fmt):
    if fmt is None:
        return None
    assert isinstance(fmt, int) and 0 <= fmt <= 127, "MTBUF format is the 7-bit FORMAT field (0-127)"
    return Mod(f"format:{fmt}")


def _make_mtbuf(kind: str, n: int):
    if kind == "load":
        def impl(instruction: str, context: Function, vdst: VReg | Sequence[VReg], vaddr: VReg | Sequence[VReg] | Off,
                 srsrc: Sequence[SReg], soffset: SReg | int, format: int | None = None, offen: int | None = None,
                 idxen: int | None = None, offset: int | None = None, glc: int | None = None, slc: int | None = None,
                 dlc: int | None = None):
            context.add_inst(instruction, _mubuf_data(vdst, n), _mubuf_check_vaddr(vaddr, offen, idxen), to_opr(srsrc),
                             to_opr(soffset), _mtbuf_format(format), *_mubuf_mods(offen, idxen, offset, glc, slc, dlc, None))
            return vdst
    else:
        def impl(instruction: str, context: Function, vdata: VReg | Sequence[VReg], vaddr: VReg | Sequence[VReg] | Off,
                 srsrc: Sequence[SReg], soffset: SReg | int, format: int | None = None, offen: int | None = None,
                 idxen: int | None = None, offset: int | None = None, glc: int | None = None, slc: int | None = None,
                 dlc: int | None = None):
            context.add_inst(instruction, _mubuf_data(vdata, n), _mubuf_check_vaddr(vaddr, offen, idxen), to_opr(srsrc),
                             to_opr(soffset), _mtbuf_format(format), *_mubuf_mods(offen, idxen, offset, glc, slc, dlc, None))
    impl.__name__ = impl.__qualname__ = f"_mtbuf_{kind}_x{n}"
    globals()[impl.__name__] = impl


for _n in (1, 2, 3, 4):
    _make_mtbuf("load", _n)
    _make_mtbuf("store", _n)
del _n


def MTBUF(instruction: str):
    for kind in ("load", "store"):
        if instruction.startswith(f"tbuffer_{kind}_"):
            return globals()[f"_mtbuf_{kind}_x{_mubuf_dwords(instruction)}"], instruction
    return MTBUF_CDNA3(instruction)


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


def _vop3_e64_dpp_2src(instruction: str, context: Function, vdst: VReg, src0, src1,
                       quad_perm=None, row_mirror=None, row_half_mirror=None,
                       row_bcast=None, wave_shl=None, wave_rol=None,
                       wave_shr=None, wave_ror=None, row_shl=None, row_shr=None,
                       row_ror=None, row_newbcast=None, row_mask=None,
                       bank_mask=None, bound_ctrl=None) -> VReg:
    # VOP3+DPP16 (2-src): llvm mnemonic <base>_e64_dpp, dpp16 ctrl modifiers.
    context.add_inst(instruction, vdst, cdna3.to_opr(src0), cdna3.to_opr(src1),
                     to_quadperm_mod(quad_perm), cdna3.to_rowmirror_mod(row_mirror),
                     to_rowhalfmirror_mod(row_half_mirror), cdna3.to_rowbcast_mod(row_bcast),
                     to_waveshl_mod(wave_shl), cdna3.to_waverol_mod(wave_rol),
                     to_waveshr_mod(wave_shr), cdna3.to_waveror_mod(wave_ror),
                     to_rowshl_mod(row_shl), cdna3.to_rowshr_mod(row_shr),
                     to_rowror_mod(row_ror), cdna3.to_rownewbcast_mod(row_newbcast),
                     to_rowmask_mod(row_mask), cdna3.to_bankmask_mod(bank_mask),
                     to_boundctrl_mod(bound_ctrl))
    return vdst


def _vop3_e64_dpp_3src(instruction: str, context: Function, vdst: VReg, src0, src1, src2,
                       clamp: int | None = None, mul: int | None = None,
                       div: int | None = None,
                       quad_perm=None, row_mirror=None, row_half_mirror=None,
                       row_bcast=None, wave_shl=None, wave_rol=None,
                       wave_shr=None, wave_ror=None, row_shl=None, row_shr=None,
                       row_ror=None, row_newbcast=None, row_mask=None,
                       bank_mask=None, bound_ctrl=None) -> VReg:
    # VOP3+DPP16 (3-src, clamp/omod variants): base modifiers passed through.
    context.add_inst(instruction, vdst, cdna3.to_opr(src0), cdna3.to_opr(src1), cdna3.to_opr(src2),
                     to_clamp_mod(clamp), cdna3.to_mul_mod(mul), cdna3.to_div_mod(div),
                     to_quadperm_mod(quad_perm), cdna3.to_rowmirror_mod(row_mirror),
                     to_rowhalfmirror_mod(row_half_mirror), cdna3.to_rowbcast_mod(row_bcast),
                     to_waveshl_mod(wave_shl), cdna3.to_waverol_mod(wave_rol),
                     to_waveshr_mod(wave_shr), cdna3.to_waveror_mod(wave_ror),
                     to_rowshl_mod(row_shl), cdna3.to_rowshr_mod(row_shr),
                     to_rowror_mod(row_ror), cdna3.to_rownewbcast_mod(row_newbcast),
                     to_rowmask_mod(row_mask), cdna3.to_bankmask_mod(bank_mask),
                     to_boundctrl_mod(bound_ctrl))
    return vdst


def VOP3_VOP_DPP16(instruction: str) -> tuple[FunctionType | None, str]:
    """VOP3+DPP16 combined form: llvm mnemonic <base>_e64_dpp. Dispatch on the
    base VOP3 impl's modifier signature (plain / clamp / clamp+omod, 2- or
    3-src); opsel/neg variants are skipped for now."""
    try:
        base_impl, llvm = cdna3.VOP3(instruction=instruction)
    except Exception:
        return None, instruction
    if base_impl is None:
        return None, instruction
    name = getattr(base_impl, "__name__", "")
    n_src = len([p for p in inspect.signature(base_impl).parameters
                 if p.startswith("src")])
    has_omod = "_omod" in name
    has_clamp = "_clamp" in name or has_omod
    if "_opsel" in name or "_neg" in name:
        return None, instruction  # TODO(rdna3.5): opsel/neg VOP3-DPP16 variants
    if n_src == 3:
        if has_omod:
            return _vop3_e64_dpp_3src, llvm + "_e64_dpp"
        if has_clamp:
            return _tolerant(_vop3_e64_dpp_3src), llvm + "_e64_dpp"
        return _vop3_e64_dpp_3src, llvm + "_e64_dpp"
    if n_src == 2:
        return _vop3_e64_dpp_2src, llvm + "_e64_dpp"
    return None, instruction


def _vopc_dpp16_vcc(instruction: str, context: Function, dst: Vcc, src0: VReg, src1: VReg,
                    quad_perm=None, row_mirror=None, row_half_mirror=None,
                    row_bcast=None, wave_shl=None, wave_rol=None,
                    wave_shr=None, wave_ror=None, row_shl=None, row_shr=None,
                    row_ror=None, row_newbcast=None, row_mask=None,
                    bank_mask=None, bound_ctrl=None) -> Vcc:
    # VOPC+DPP16: llvm keeps the base mnemonic (dst is vcc, implied by the
    # mnemonic family); dpp16 ctrl + row/bank masks appended.
    context.add_inst(instruction, dst, src0, src1,
                     to_quadperm_mod(quad_perm), to_rowmirror_mod(row_mirror),
                     cdna3.to_rowhalfmirror_mod(row_half_mirror), cdna3.to_rowbcast_mod(row_bcast),
                     cdna3.to_waveshl_mod(wave_shl), cdna3.to_waverol_mod(wave_rol),
                     cdna3.to_waveshr_mod(wave_shr), cdna3.to_waveror_mod(wave_ror),
                     cdna3.to_rowshl_mod(row_shl), cdna3.to_rowshr_mod(row_shr),
                     cdna3.to_rowror_mod(row_ror), cdna3.to_rownewbcast_mod(row_newbcast),
                     cdna3.to_rowmask_mod(row_mask), cdna3.to_bankmask_mod(bank_mask),
                     cdna3.to_boundctrl_mod(bound_ctrl))
    return dst


def _vopc_dpp16_exec(instruction: str, context: Function, src0: VReg, src1: VReg,
                     quad_perm=None, row_mirror=None, row_half_mirror=None,
                     row_bcast=None, wave_shl=None, wave_rol=None,
                     wave_shr=None, wave_ror=None, row_shl=None, row_shr=None,
                     row_ror=None, row_newbcast=None, row_mask=None,
                     bank_mask=None, bound_ctrl=None) -> None:
    # v_cmpx_*_dpp: exec is the implicit destination (no dst operand).
    context.add_inst(instruction, src0, src1,
                     to_quadperm_mod(quad_perm), to_rowmirror_mod(row_mirror),
                     cdna3.to_rowhalfmirror_mod(row_half_mirror), cdna3.to_rowbcast_mod(row_bcast),
                     cdna3.to_waveshl_mod(wave_shl), cdna3.to_waverol_mod(wave_rol),
                     cdna3.to_waveshr_mod(wave_shr), cdna3.to_waveror_mod(wave_ror),
                     cdna3.to_rowshl_mod(row_shl), cdna3.to_rowshr_mod(row_shr),
                     cdna3.to_rowror_mod(row_ror), cdna3.to_rownewbcast_mod(row_newbcast),
                     cdna3.to_rowmask_mod(row_mask), cdna3.to_bankmask_mod(bank_mask),
                     cdna3.to_boundctrl_mod(bound_ctrl))


def VOPC_VOP_DPP16(instruction: str) -> tuple[FunctionType | None, str]:
    """VOPC+DPP16: llvm keeps the base mnemonic. v_cmpx_* writes exec
    implicitly (no dst operand); other v_cmp_* write vcc (explicit dst)."""
    if instruction.startswith("v_cmpx"):
        return _vopc_dpp16_exec, instruction
    return _vopc_dpp16_vcc, instruction


def VOP3P_VOP_DPP16(instruction: str) -> tuple[FunctionType | None, str]:
    # gfx11 DPP16 for VOP3P = llvm mnemonic <base>_dpp (VOP3P base selector
    # accepts it via its fallback)
    try:
        return cdna3.VOP3P(instruction=instruction + "_dpp")
    except Exception:
        return None, instruction


def VOP3_SDST_ENC_VOP_DPP16(instruction: str) -> tuple[None, str]:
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
    'VOP1_VOP_DPP8': VOP1_VOP_DPP8,
    'ENC_VOP2': VOP2_BASE,
    'VOP2_INST_LITERAL': VOP2_BASE,
    'VOP2_VOP_DPP16': VOP2_VOP_DPP16,
    'VOP2_VOP_DPP8': VOP2_VOP_DPP8,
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
    'ENC_VOPC': VOPC,
    'VOPC_INST_LITERAL': VOPC,
    'VOPC_VOP_DPP16': VOPC_VOP_DPP16,
    'VOPC_VOP_DPP8': VOPC_VOP_DPP8,
    'MIMG_NSA1': MIMG_NSA1,
    'VOPDXY': VOPDXY,
    'VOPDXY_INST_LITERAL': VOPDXY,
}

EXPORTS: ExportTypes = dict(cdna3.EXPORTS)
EXPORT_REGS: ExportRegisters = cdna3.EXPORT_REGS
