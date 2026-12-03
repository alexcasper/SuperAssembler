# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# RDNA4 (gfx1201) encoding module — first pass (branch rdna4).
#
# ISA source: isa/amdgpu_isa_rdna4.xml (machine-readable spec,
# Architecture "AMD RDNA 4", 1264 instructions). Reuses the rdna3.5/CDNA3
# encoder set for the shared scalar/VOP formats. gfx12 renames the memory/
# image/export families to unified V-formats — stubbed as skip-selectors in
# this first pass (named TODOs):
#   ENC_VBUFFER, ENC_VDS, ENC_VDSDIR, ENC_VEXPORT, ENC_VFLAT, ENC_VGLOBAL,
#   ENC_VIMAGE, ENC_VINTERP, ENC_VSAMPLE, ENC_VSCRATCH, VOPDXY, DPP8.
# *_VOP_DPP16 maps onto the CDNA3 DPP32 selectors where the base format
# matches; VOP3-family DPP16/DPP8 combined encoders are the next pass.

from . import rdna3_5
from .generic import EncodingLUT, ExportRegisters, ExportTypes


def _not_impl(instruction: str) -> tuple[None, str]:
    return None, instruction


ENC_VBUFFER = _not_impl      # TODO(rdna4): buffer_* (gfx12 unified MTBUF/MUBUF)
ENC_VDS = _not_impl          # TODO(rdna4): ds_* (gfx11 DS family on gfx12)
ENC_VDSDIR = _not_impl       # TODO(rdna4): ds_load_*_d / ds_store_*_d
ENC_VEXPORT = _not_impl      # TODO(rdna4): exp (gfx12 renamed ENC_EXP)
ENC_VFLAT = _not_impl        # TODO(rdna4): flat_* / scratch_*
ENC_VGLOBAL = _not_impl      # TODO(rdna4): global_load/store_*
ENC_VIMAGE = _not_impl       # TODO(rdna4): image_*
ENC_VINTERP = _not_impl      # TODO(rdna4): v_interp_p* (carried from gfx11)
ENC_VSAMPLE = _not_impl      # TODO(rdna4): sample_* (gfx12 image sampler)
ENC_VSCRATCH = _not_impl     # TODO(rdna4): scratch_load/store_*
VOPDXY = _not_impl           # TODO(rdna4): v_dual_* dual-issue encodings


def _dpp8(instruction: str) -> tuple[None, str]:
    # TODO(rdna4): DPP8 (8-bit dpp_ctrl) — distinct bit layout from DPP32
    return _not_impl(instruction)


def VOP3_VOP_DPP16(instruction: str) -> tuple[None, str]:
    # TODO(rdna4): VOP3+DPP16 combined encoding (vop3 modifiers + dpp16)
    return _not_impl(instruction)


def VOP3_VOP_DPP8(instruction: str) -> tuple[None, str]:
    return _not_impl(instruction)


def VOP3P_VOP_DPP16(instruction: str) -> tuple[None, str]:
    return _not_impl(instruction)


def VOP3P_VOP_DPP8(instruction: str) -> tuple[None, str]:
    return _not_impl(instruction)


def VOP3_SDST_ENC_VOP_DPP16(instruction: str) -> tuple[None, str]:
    return _not_impl(instruction)


def VOP3_SDST_ENC_VOP_DPP8(instruction: str) -> tuple[None, str]:
    return _not_impl(instruction)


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
    'ENC_SOPP': rdna3_5.SOPP,
    'ENC_VOP1': rdna3_5.VOP1,
    'VOP1_INST_LITERAL': rdna3_5.VOP1,
    'VOP1_VOP_DPP16': rdna3_5.VOP1_VOP_DPP16,
    'VOP1_VOP_DPP8': _dpp8,
    'ENC_VOP2': rdna3_5.VOP2_BASE,
    'VOP2_INST_LITERAL': rdna3_5.VOP2_BASE,
    'VOP2_VOP_DPP16': rdna3_5.VOP2_VOP_DPP16,
    'VOP2_VOP_DPP8': _dpp8,
    'ENC_VOP3': rdna3_5.VOP3,
    'VOP3_INST_LITERAL': rdna3_5.VOP3,
    'VOP3_VOP_DPP16': VOP3_VOP_DPP16,
    'VOP3_VOP_DPP8': VOP3_VOP_DPP8,
    'VOP3_SDST_ENC': rdna3_5.VOP3_SDST,
    'VOP3_SDST_ENC_INST_LITERAL': rdna3_5.VOP3_SDST,
    'VOP3_SDST_ENC_VOP_DPP16': VOP3_SDST_ENC_VOP_DPP16,
    'VOP3_SDST_ENC_VOP_DPP8': VOP3_SDST_ENC_VOP_DPP8,
    'ENC_VOP3P': rdna3_5.VOP3P,
    'VOP3P_INST_LITERAL': rdna3_5.VOP3P,
    'VOP3P_VOP_DPP16': VOP3P_VOP_DPP16,
    'VOP3P_VOP_DPP8': VOP3P_VOP_DPP8,
    'ENC_VOPC': rdna3_5.VOPC,
    'VOPC_INST_LITERAL': rdna3_5.VOPC,
    'VOPC_VOP_DPP16': rdna3_5.VOPC_VOP_DPP16,
    'VOPC_VOP_DPP8': _dpp8,
    'VOPDXY': VOPDXY,
    'VOPDXY_INST_LITERAL': VOPDXY,
    # gfx12 unified memory/image/export formats — stubbed first pass
    'ENC_VBUFFER': ENC_VBUFFER,
    'ENC_VDS': ENC_VDS,
    'ENC_VDSDIR': ENC_VDSDIR,
    'ENC_VEXPORT': ENC_VEXPORT,
    'ENC_VFLAT': ENC_VFLAT,
    'ENC_VGLOBAL': ENC_VGLOBAL,
    'ENC_VIMAGE': ENC_VIMAGE,
    'ENC_VINTERP': ENC_VINTERP,
    'ENC_VSAMPLE': ENC_VSAMPLE,
    'ENC_VSCRATCH': ENC_VSCRATCH,
}

EXPORTS: ExportTypes = dict(rdna3_5.EXPORTS)
EXPORT_REGS: ExportRegisters = rdna3_5.EXPORT_REGS
