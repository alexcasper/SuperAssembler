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

from collections.abc import Sequence

from ..function import Function
from ..operands import Mod, Opr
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


# ── gfx12 memory options: offen/idxen/offset/th/scope (alex-approved) ──
# Source: RDNA4 ISA 4 (Tables 13-16, cache controls) and 15 (VBUFFER fields,
# Table 117 FLAT/GLOBAL/SCRATCH fields).
# - scope: SCOPE[51:50]: 0 CU, 1 SE, 2 DEV, 3 SYS. Given by name or 0-3.
# - th: TH[54:52]. Loads use Table 13 (RT NT HT LU NT_RT RT_NT NT_HT; 7 is
#   reserved). Stores use Table 14 (RT NT HT WB NT_RT RT_NT NT_HT NT_WB).
#   Given by ISA code name or 0-7. RT (0) is the default and is not emitted.
#   llvm-mc 20 spells code 3 at SCOPE_SYS as BYPASS (it rejects LU there), so
#   the facade emits that spelling (same bits). llvm-mc 20 has no spelling
#   for store code 3 (WB) below SCOPE_SYS (TH_STORE_WB is rejected; newer
#   LLVM accepts it), so the facade refuses that combination.
# - Atomics (Table 15): TH[0] = return the pre-op value, TH[1] = NT,
#   TH[2] = cascade (scope deferred; only meaningful when not returning).
#   They take nt=/cascade=. TH[0] comes from the form: a FLAT/GLOBAL atomic
#   returns iff vdst is given. llvm-mc 20 accepts th:TH_ATOMIC_RETURN with no
#   vdst and silently encodes VDST=v0, so the facade never lets th and vdst
#   disagree. Buffer atomics share vdata for data and return, so they take
#   ret=.
# - offset: IOFFSET[95:72], 24-bit. VBUFFER: "signed byte; must be
#   non-negative" -> 0..8388607 (llvm-mc also accepts negatives; the facade
#   does not). FLAT/GLOBAL/SCRATCH: signed -> -8388608..8388607.
# - VBUFFER: offen/idxen as on gfx11 (vaddr: VGPR, idxen+offen pair, or OFF),
#   tfe on loads, and format (7-bit FORMAT[61:55]) on tbuffer_*.
_TH_LOAD = ("RT", "NT", "HT", "LU", "NT_RT", "RT_NT", "NT_HT")
_TH_STORE = ("RT", "NT", "HT", "WB", "NT_RT", "RT_NT", "NT_HT", "NT_WB")
_SCOPES = ("CU", "SE", "DEV", "SYS")


def _name_code(table, name):
    return table.index(name) if name in table else None


def _scope_code(scope):
    if scope is None:
        return 0
    code = _name_code(_SCOPES, str(scope).upper().removeprefix("SCOPE_")) if isinstance(scope, str) else scope
    assert isinstance(code, int) and 0 <= code <= 3, f"scope must be one of {_SCOPES} or 0-3"
    return code


def _cpol_mods(instruction, cls, th, scope, nt=None, cascade=None, returning=False):
    sc = _scope_code(scope)
    th_mod = None
    if cls == "atomic":
        assert not (cascade and returning), f"{instruction}: cascade applies only to non-returning atomics (ISA Table 15)"
        if returning:
            # TH=3 (NT|RETURN) is valid per ISA Table 15, but llvm's TH==3 "BYPASS needs
            # SCOPE_SYS" rule also fires on atomics (llvm 20 and llvm-project@0de4a38),
            # so this is unassemblable at SCOPE_SYS.
            assert not (nt and sc == 3), f"{instruction}: llvm-mc cannot assemble returning nt atomics at SCOPE_SYS"
            name = "NT_RETURN" if nt else "RETURN"
        elif cascade:
            name = "CASCADE_NT" if nt else "CASCADE_RT"
        else:
            name = "NT" if nt else None
        th_mod = Mod(f"th:TH_ATOMIC_{name}") if name else None
    elif th is not None:
        table = _TH_LOAD if cls == "load" else _TH_STORE
        code = _name_code(table, str(th).upper().removeprefix(f"TH_{cls.upper()}_")) if isinstance(th, str) else th
        assert isinstance(code, int) and 0 <= code < len(table), \
            f"{instruction}: th must be one of {table} or 0-{len(table) - 1} (ISA Table {13 if cls == 'load' else 14})"
        name = table[code]
        if code == 3:
            if sc == 3:
                name = "BYPASS"  # llvm-mc 20 spelling of TH=3 at SCOPE_SYS
            else:
                assert cls == "load", f"{instruction}: llvm-mc 20 cannot assemble store th=WB below SCOPE_SYS"
        th_mod = Mod(f"th:TH_{cls.upper()}_{name}") if code else None
    return [th_mod, Mod(f"scope:SCOPE_{_SCOPES[sc]}") if sc else None]


def _ioffset(offset, signed):
    if not offset:
        return None
    lo, hi = (-(1 << 23), (1 << 23) - 1) if signed else (0, (1 << 23) - 1)
    assert isinstance(offset, int) and lo <= offset <= hi, f"offset must be in [{lo}, {hi}] (24-bit IOFFSET)"
    return Mod(f"offset:{offset}")


def _mem_class(instruction: str) -> str:
    return "atomic" if "_atomic_" in instruction else ("store" if "_store_" in instruction else "load")


def _make_vmem_typed(fields, family: str, cls: str):
    """Typed gfx12 VMEM emitter: XML operand fields positionally, then the
    memory options as keywords. One per (fields, family, class), registered
    on this module under a deterministic name."""
    name = f"_vmem_{family}_{cls}_" + "_".join(fields)
    impl = globals().get(name)
    if impl is not None:
        return impl
    args = ", ".join(fields)
    conv = ", ".join(f"_opr({f})" for f in fields)
    if family == "vbuffer" or family == "tbuffer":
        kw = ["offen=None", "idxen=None", "offset=None", "th=None", "scope=None"]
        if family == "tbuffer":
            kw.insert(0, "format=None")
        if cls == "load":
            kw.append("tfe=None")
        if cls == "atomic":
            kw = [k for k in kw if not k.startswith("th=")] + ["ret=None", "nt=None", "cascade=None"]
        body = (f"    vaddr = _rdna3_5._mubuf_check_vaddr(vaddr, offen, idxen)\n"
                f"    mods = [_fmt(format) if {family == 'tbuffer'} else None,\n"
                f"            Mod('idxen') if idxen else None, Mod('offen') if offen else None, _ioffset(offset, False)]\n"
                f"    mods += _cpol(instruction, '{cls}', {'None' if cls == 'atomic' else 'th'}, scope"
                + (", nt, cascade, bool(ret)" if cls == "atomic" else "") + ")\n"
                + ("    mods.append(Mod('tfe') if tfe else None)\n" if cls == "load" else "")
                + f"    context.add_inst(instruction, {conv}, *mods)\n")
    else:  # vflat / vglobal / vscratch
        kw = ["offset=None", "th=None", "scope=None"]
        if cls == "atomic":
            kw = ["offset=None", "scope=None", "nt=None", "cascade=None"]
        ret = "vdst is not None" if "vdst" in fields else "False"
        body = (f"    mods = [_ioffset(offset, True)]\n"
                f"    mods += _cpol(instruction, '{cls}', {'None' if cls == 'atomic' else 'th'}, scope"
                + (f", nt, cascade, {ret}" if cls == "atomic" else "") + ")\n"
                + f"    context.add_inst(instruction, {conv}, *mods)\n")
    src = f"def {name}(instruction, context, {args}, {', '.join(kw)}):\n{body}"
    ns: dict = {}
    exec(src, {"Function": Function, "_opr": _opr, "Mod": Mod, "_ioffset": _ioffset, "_cpol": _cpol_mods,
               "_rdna3_5": rdna3_5, "_fmt": rdna3_5._mtbuf_format}, ns)
    impl = ns[name]
    impl.__module__ = __name__
    globals()[name] = impl
    return impl


_TYPED_PREFIXES = {"buffer": "vbuffer", "tbuffer": "tbuffer", "flat": "vflat", "global": "vglobal",
                   "scratch": "vscratch"}


def _typed_family(encoding_name: str, instruction: str):
    if encoding_name not in ("ENC_VBUFFER", "ENC_VFLAT", "ENC_VGLOBAL", "ENC_VSCRATCH", None):
        return None
    return _TYPED_PREFIXES.get(instruction.split("_", 1)[0])


# ── gfx12 VIMAGE / VSAMPLE: typed image signatures (alex-approved) ────
# Source: RDNA4 ISA 10 (field table, 10.9 BVH) and 15 (Tables 113 VIMAGE,
# VSAMPLE). The table-driven emitters had only (vdata, rsrc[, samp]), with no
# address, dmask or dim, so no image access could be authored.
# Differences from the gfx11 MIMG facade (rdna3_5):
# - Address: VADDR0-4 on VIMAGE (5 fields) or VADDR0-3 on VSAMPLE (4). Each
#   field is one VGPR or a consecutive group (ISA 10). Pass a VGPR or a list
#   of components (VGPR or contiguous VGPR list). llvm-mc 20 requires the
#   bracketed form for more than one component and rejects a plain tuple.
# - UNRM and LWE exist only in VSAMPLE. VIMAGE stores/atomics have no UNRM bit.
# - th/scope follow the gfx12 cache-policy rules (Tables 13-15). Image
#   atomics take ret=/nt=/cascade= (vdata carries data and return).
# - T#: 8 SGPRs. llvm-mc 20 rejects a 4-SGPR T# and r128 on gfx1201
#   (OPEN, as on gfx11).
# - lwe: not offered (OPEN, as on gfx11). ISA 10 says LWE writes DST+1, but
#   llvm-mc 20 sizes data from dmask/d16/tfe only.
# - d16: limited to the ISA list (gather4 variants other than GATHER4 are
#   OPEN). Atomic dmask: 0x1/0x3/0xf (ISA 10, image atomics).
# - Modifier order (llvm-mc 20): dmask dim unorm th scope a16 tfe d16.
# - image_bvh8_intersect_ray / image_bvh_dual_intersect_ray are in the RDNA4
#   ISA (10.9), but llvm-mc 20 rejects both as invalid instructions, so they
#   cannot be pinned with this toolchain. Not offered (toolchain-blocked).
def _img_vaddr(vaddr, nfields):
    if isinstance(vaddr, VReg):
        return vaddr
    parts = list(vaddr)
    assert 1 <= len(parts) <= nfields, f"image address: at most {nfields} components (VADDR0-{nfields - 1})"
    for x in parts:
        if isinstance(x, (list, tuple)):
            assert all(x[k + 1].index == x[k].index + 1 for k in range(len(x) - 1)), "address group must be contiguous"
    if len(parts) == 1:
        return to_opr(parts[0])
    return rdna3_5._NsaAddr(parts)


def _img_mods(instruction, cls, dmask, dim, unorm, th, scope, a16, tfe, d16, nt=None, cascade=None, ret=None):
    if d16:
        assert instruction in rdna3_5._MIMG_D16_OK or instruction.startswith("image_sample"), \
            f"{instruction}: d16 not allowed (ISA D16 opcode list)"
    return [Mod(f"dmask:{dmask:#x}"), rdna3_5._mimg_dim(dim), Mod("unorm") if unorm else None,
            *_cpol_mods(instruction, cls, th, scope, nt, cascade, bool(ret)),
            Mod("a16") if a16 else None, Mod("tfe") if tfe else None, Mod("d16") if d16 else None]


def _img_t8(srsrc):
    assert isinstance(srsrc, (list, tuple)) and len(srsrc) == 8, "gfx1201 image T# is 8 SGPRs (r128 not assemblable)"
    return to_opr(srsrc)


def _vimage_load(instruction: str, context: Function, vdata: VReg | Sequence[VReg], vaddr, rsrc: Sequence[SReg],
                 dmask: int, dim: str | int, th: str | int | None = None, scope: str | int | None = None,
                 a16: int | None = None, tfe: int | None = None, d16: int | None = None):
    fixed4 = instruction == "image_msaa_load"
    context.add_inst(instruction, rdna3_5._mimg_data(instruction, vdata, dmask, d16, tfe, fixed4), _img_vaddr(vaddr, 5),
                     _img_t8(rsrc), *_img_mods(instruction, "load", dmask, dim, None, th, scope, a16, tfe, d16))
    return vdata


def _vimage_store(instruction: str, context: Function, vdata: VReg | Sequence[VReg], vaddr, rsrc: Sequence[SReg],
                  dmask: int, dim: str | int, th: str | int | None = None, scope: str | int | None = None,
                  a16: int | None = None, d16: int | None = None):
    context.add_inst(instruction, rdna3_5._mimg_data(instruction, vdata, dmask, d16, None), _img_vaddr(vaddr, 5),
                     _img_t8(rsrc), *_img_mods(instruction, "store", dmask, dim, None, th, scope, a16, None, d16))


def _vimage_atomic(instruction: str, context: Function, vdata: VReg | Sequence[VReg], vaddr, rsrc: Sequence[SReg],
                   dmask: int, dim: str | int, ret: int | None = None, nt: int | None = None,
                   cascade: int | None = None, scope: str | int | None = None, a16: int | None = None,
                   tfe: int | None = None):
    ok = (0x3, 0xF) if instruction == "image_atomic_cmpswap" else (0x1, 0x3)
    assert dmask in ok, f"{instruction}: dmask must be one of {[hex(x) for x in ok]} (ISA image atomics)"
    context.add_inst(instruction, rdna3_5._mimg_data(instruction, vdata, dmask, None, tfe), _img_vaddr(vaddr, 5),
                     _img_t8(rsrc), *_img_mods(instruction, "atomic", dmask, dim, None, None, scope, a16, tfe, None,
                                               nt, cascade, ret))
    return vdata


def _vsample(instruction: str, context: Function, vdata: VReg | Sequence[VReg], vaddr, rsrc: Sequence[SReg],
             samp: Sequence[SReg], dmask: int, dim: str | int, unorm: int | None = None, th: str | int | None = None,
             scope: str | int | None = None, a16: int | None = None, tfe: int | None = None, d16: int | None = None):
    assert isinstance(samp, (list, tuple)) and len(samp) == 4, "S# is 4 SGPRs"
    fixed4 = instruction.startswith("image_gather4")
    context.add_inst(instruction, rdna3_5._mimg_data(instruction, vdata, dmask, d16, tfe, fixed4), _img_vaddr(vaddr, 4),
                     _img_t8(rsrc), to_opr(samp),
                     *_img_mods(instruction, "load", dmask, dim, unorm, th, scope, a16, tfe, d16))
    return vdata


# BVH (ISA 10.9): fixed DMASK/UNRM/R128/D16=0, 4-SGPR T#, no th (llvm-mc rejects it).
# BVH 11 (8 with a16) / BVH64 12 (9 with a16) address VGPRs in up to 5 fields.
def _vimage_bvh(instruction: str, context: Function, vdata: Sequence[VReg], vaddr: Sequence[VReg | Sequence[VReg]],
                rsrc: Sequence[SReg], a16: int | None = None):
    want = (12 if "bvh64" in instruction else 11) - (3 if a16 else 0)
    got = sum(len(x) if isinstance(x, (list, tuple)) else 1 for x in vaddr)
    assert got == want, f"{instruction}: {want} address VGPRs (ISA 10.9), got {got}"
    assert isinstance(vdata, (list, tuple)) and len(vdata) == 4, "BVH returns 4 VGPRs"
    assert isinstance(rsrc, (list, tuple)) and len(rsrc) == 4, "BVH T# is 4 SGPRs (R128=1)"
    context.add_inst(instruction, to_opr(vdata), _img_vaddr(vaddr, 5), to_opr(rsrc), Mod("a16") if a16 else None)
    return vdata


def _image_selector(instruction: str):
    if instruction in ("image_bvh8_intersect_ray", "image_bvh_dual_intersect_ray"):
        return None, instruction  # toolchain-blocked (llvm-mc 20 rejects); see header
    if instruction in ("image_bvh_intersect_ray", "image_bvh64_intersect_ray"):
        return _vimage_bvh, instruction
    if instruction.startswith(("image_sample", "image_gather4")) or instruction == "image_get_lod":
        return _vsample, instruction
    if instruction.startswith("image_atomic_"):
        return _vimage_atomic, instruction
    if instruction.startswith("image_store"):
        return _vimage_store, instruction
    if instruction.startswith(("image_load", "image_msaa_load", "image_get_resinfo")):
        return _vimage_load, instruction
    return None, instruction


# ── gfx12 VDS offsets and VDSDIR waits ─────────────────────────────────
# RDNA4 ISA 12 (DS fields), addressing per 12.x:
# - One-address ops: offset= is the 16-bit unsigned byte offset
#   {OFFSET1,OFFSET0}, 0-65535. LDS_Addr = LDS_BASE + VGPR[ADDR] + offset.
# - *_2addr* ops: offset0=/offset1= are separate 8-bit unsigned fields
#   (0-255), passed raw. The hardware scales each by ADJ = 4 (8/16/32-bit
#   data) or 8 (64-bit), and by a further 64 for *_stride64* (ISA 12).
#   The facade does not pre-scale.
# - VDSDIR ds_param_load/ds_direct_load (ISA 15 Table 107):
#   wait_va_vdst = WAIT_VA[19:16] (0-15, the max VALU ops still outstanding),
#   wait_vm_vsrc = WAIT_VMVSRC[23] (0 = wait for prior VMEM to finish reading
#   source VGPRs, 1 = no wait). When omitted, llvm-mc encodes 0/0, the most
#   conservative wait. These are hazard knobs: documented, not enforced.
def _make_vds_typed(fields, instruction):
    two = "_2addr" in instruction
    name = "_vds_" + ("2addr_" if two else "") + "_".join(fields)
    impl = globals().get(name)
    if impl is not None:
        return impl
    args = ", ".join(fields)
    conv = ", ".join(f"_opr({f})" for f in fields)
    if two:
        kw = "offset0=None, offset1=None"
        body = ("    for o in (offset0, offset1):\n"
                "        assert o is None or (isinstance(o, int) and 0 <= o <= 255), "
                "'2addr offsets are 8-bit unsigned (0-255), scaled by hardware'\n"
                f"    context.add_inst(instruction, {conv}, Mod(f'offset0:{{offset0}}') if offset0 else None, "
                "Mod(f'offset1:{offset1}') if offset1 else None)\n")
    else:
        kw = "offset=None"
        body = ("    assert offset is None or (isinstance(offset, int) and 0 <= offset <= 65535), "
                "'DS offset is 16-bit unsigned (0-65535)'\n"
                f"    context.add_inst(instruction, {conv}, Mod(f'offset:{{offset}}') if offset else None)\n")
    src = f"def {name}(instruction, context, {args}, {kw}):\n{body}"
    ns: dict = {}
    exec(src, {"_opr": _opr, "Mod": Mod}, ns)
    impl = ns[name]
    impl.__module__ = __name__
    globals()[name] = impl
    return impl


def _vdsdir_waits(wait_va_vdst, wait_vm_vsrc):
    assert wait_va_vdst is None or (isinstance(wait_va_vdst, int) and 0 <= wait_va_vdst <= 15), "wait_va_vdst is 0-15"
    assert wait_vm_vsrc in (None, 0, 1), "wait_vm_vsrc is 0 or 1"
    return [Mod(f"wait_va_vdst:{wait_va_vdst}") if wait_va_vdst is not None else None,
            Mod(f"wait_vm_vsrc:{wait_vm_vsrc}") if wait_vm_vsrc is not None else None]


def _ds_param_load(instruction: str, context: Function, vdst: VReg, attr: int, chan: str,
                   wait_va_vdst: int | None = None, wait_vm_vsrc: int | None = None):
    # attr/chan as in the rdna3.5 lds_param_load facade: ATTR[15:10] 0-32, ATTR_CHAN[9:8] x/y/z/w
    context.add_inst(instruction, _opr(vdst), rdna3_5.AttrOpr(attr, chan), *_vdsdir_waits(wait_va_vdst, wait_vm_vsrc))
    return vdst


def _ds_direct_load(instruction: str, context: Function, vdst: VReg, wait_va_vdst: int | None = None,
                    wait_vm_vsrc: int | None = None):
    context.add_inst(instruction, _opr(vdst), *_vdsdir_waits(wait_va_vdst, wait_vm_vsrc))
    return vdst


# RDNA4 ray-tracing LDS stack ops: in the ISA and the vendor-pin gfx12 tests,
# but llvm-mc 20 rejects them as invalid instructions. They cannot be pinned
# with this toolchain, so they are not offered (same wake condition as
# image_bvh8/dual: an llvm-mc at or after the vendor pin).
_DS_TOOLCHAIN_BLOCKED = ("ds_bvh_stack_push4_pop1_rtn_b32", "ds_bvh_stack_push8_pop1_rtn_b32",
                         "ds_bvh_stack_push8_pop2_rtn_b64")


def _vds_selector(instruction: str):
    if instruction in _DS_TOOLCHAIN_BLOCKED:
        return None, instruction
    if instruction in _NO_FIELD_OPS:
        return _NO_FIELD_OPS[instruction], instruction
    fields = RDNA4_V_FIELDS.get(instruction)
    if not fields:
        return None, instruction
    return _make_vds_typed(fields, instruction), instruction


# Cache control (RDNA4 ISA 16.20 GLOBAL ops 43/44/79 and Table 16): no
# operands; acts on the cache levels selected by SCOPE (CU=NOP, SE/DEV act on
# CU$, SYS also acts on L2$). Wait counters per the ISA:
#   global_inv   - LOAD_CNT  (s_wait_loadcnt)
#   global_wb    - STORE_CNT (s_wait_storecnt)
#   global_wbinv - STORE_CNT (s_wait_storecnt)
# Only scope is offered. llvm-mc also accepts th:, but the ISA defines these
# ops by SCOPE alone.
def _vmem_cache_ctl(instruction: str, context: Function, scope: str | int | None = None):
    sc = _scope_code(scope)
    context.add_inst(instruction, Mod(f"scope:SCOPE_{_SCOPES[sc]}") if sc else None)


def _ds_nop(instruction: str, context: Function):
    context.add_inst(instruction)


_NO_FIELD_OPS = {"global_inv": _vmem_cache_ctl, "global_wb": _vmem_cache_ctl, "global_wbinv": _vmem_cache_ctl,
                 "ds_nop": _ds_nop}


def _v_selector(encoding_name: str):
    def sel(instruction: str):
        if instruction in _NO_FIELD_OPS:
            return _NO_FIELD_OPS[instruction], instruction
        fields = RDNA4_V_FIELDS.get(instruction)
        if not fields:
            return None, instruction
        fam = _typed_family(encoding_name, instruction)
        if fam:
            return _make_vmem_typed(fields, fam, _mem_class(instruction)), instruction
        return _make_mem_impl(fields), instruction
    return sel


# Register every emitter at import time so the generated facade resolves them.
for _fields in sorted(set(RDNA4_V_FIELDS.values())):
    _make_mem_impl(_fields)
del _fields
for _inst, _fields in sorted(RDNA4_V_FIELDS.items()):
    _fam = _typed_family(None, _inst)
    if _fam:
        _make_vmem_typed(_fields, _fam, _mem_class(_inst))
del _inst, _fields, _fam


VBUFFER = _v_selector("ENC_VBUFFER")
VDS = _vds_selector
for _inst, _fields in sorted(RDNA4_V_FIELDS.items()):
    if _inst.startswith("ds_") and _inst not in ("ds_param_load", "ds_direct_load"):
        _make_vds_typed(_fields, _inst)
del _inst, _fields
def VDSDIR(instruction: str):
    return {"ds_param_load": _ds_param_load, "ds_direct_load": _ds_direct_load}.get(instruction), instruction
VEXPORT = _v_selector("ENC_VEXPORT")
VFLAT = _v_selector("ENC_VFLAT")
VGLOBAL = _v_selector("ENC_VGLOBAL")
VIMAGE = _image_selector
VINTERP = _v_selector("ENC_VINTERP")
VSAMPLE = _image_selector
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
# ── gfx12 WMMA / SWMMAC (alex-approved item 3) ──────────────────────────
# Source: RDNA4 ISA 7.12 (Tables 41-43, the NEG rules, 7.12.3 sparse
# matrices). Shapes come from Table 43 and match the vendor-pin
# gfx12_asm_wmma_w32/w64 tests.
# Operands (Table 42): src0 = A, src1 = B, vdst = D.
# - WMMA: src2 = C. It may be an inline constant (llvm-mc accepts 1.0, 1,
#   0.5, ...).
# - SWMMAC: src2 = the sparse-index VGPR (one VGPR), and vdst is both C and
#   D (read and accumulate).
# Lengths (wave32 / wave64), as (D, A, B, C|index):
#   16-bit A/B:  A=B=4 / 2. f32 D/C 8 / 4, f16/bf16 D/C 4 / 2 (packed).
#     gfx11 used 8 A/B regs and op_sel for the D half; gfx12 packs instead,
#     and llvm-mc 20 rejects op_sel.
#   8-bit (iu8, fp8/bf8) and iu4 x32: A=B=2 / 1. iu4 x16: A=B=1 / 1.
#   SWMMAC: A as above, B doubled (K=32 dense B), index 1 VGPR.
# The wave size is inferred from which row the operand lengths match.
# NEG (ISA 7.12):
# - f16/bf16: neg_lo/neg_hi[1:0] negate the low/high halves of A/B, and
#   {neg_hi[2], neg_lo[2]} = {ABS, NEG} on C.
# - IU8/IU4: neg_lo[0] = A signed, neg_lo[1] = B signed. neg_lo[2] and
#   neg_hi must be 0. clamp = saturate.
# - FP8/BF8: NEG must be 0 for A/B; C abs/neg via [0,0,1].
# - SWMMAC: src2 is the index, so no C negation. FP8/BF8 SWMMAC takes no
#   neg at all (llvm-mc 20 rejects it).
# index_key (SWMMAC) = OPSEL: selects the index set inside the index VGPR,
# OPSEL[0] in wave32 and OPSEL[1:0] in wave64 (ISA 7.12.3). The ISA gives
# only the general rule ("larger K operate similarly"), so the per-op range
# is llvm-mc 20's acceptance: w32 0-1 (iu4 16x16x64: 0); w64 0-3 (iu4: 0-1).
# Hazards (ISA 7.12.1), documented and NOT enforced: a WMMA whose A/B/index
# overlaps the previous WMMA's D needs 1 V_NOP or an independent VALU in
# between. Reusing D as C stalls unless it is the same WMMA type with no
# abs/neg on C.
_GFX12_WMMA_SHAPES = {
    # op: ((D, A, B, C) wave32, (D, A, B, C) wave64)
    "v_wmma_f32_16x16x16_f16": ((8, 4, 4, 8), (4, 2, 2, 4)),
    "v_wmma_f32_16x16x16_bf16": ((8, 4, 4, 8), (4, 2, 2, 4)),
    "v_wmma_f16_16x16x16_f16": ((4, 4, 4, 4), (2, 2, 2, 2)),
    "v_wmma_bf16_16x16x16_bf16": ((4, 4, 4, 4), (2, 2, 2, 2)),
    "v_wmma_i32_16x16x16_iu8": ((8, 2, 2, 8), (4, 1, 1, 4)),
    "v_wmma_i32_16x16x16_iu4": ((8, 1, 1, 8), (4, 1, 1, 4)),
    "v_wmma_i32_16x16x32_iu4": ((8, 2, 2, 8), (4, 1, 1, 4)),
    "v_wmma_f32_16x16x16_fp8_fp8": ((8, 2, 2, 8), (4, 1, 1, 4)),
    "v_wmma_f32_16x16x16_fp8_bf8": ((8, 2, 2, 8), (4, 1, 1, 4)),
    "v_wmma_f32_16x16x16_bf8_fp8": ((8, 2, 2, 8), (4, 1, 1, 4)),
    "v_wmma_f32_16x16x16_bf8_bf8": ((8, 2, 2, 8), (4, 1, 1, 4)),
    "v_swmmac_f32_16x16x32_f16": ((8, 4, 8, 1), (4, 2, 4, 1)),
    "v_swmmac_f32_16x16x32_bf16": ((8, 4, 8, 1), (4, 2, 4, 1)),
    "v_swmmac_f16_16x16x32_f16": ((4, 4, 8, 1), (2, 2, 4, 1)),
    "v_swmmac_bf16_16x16x32_bf16": ((4, 4, 8, 1), (2, 2, 4, 1)),
    "v_swmmac_i32_16x16x32_iu8": ((8, 2, 4, 1), (4, 1, 2, 1)),
    "v_swmmac_i32_16x16x32_iu4": ((8, 1, 2, 1), (4, 1, 1, 1)),
    "v_swmmac_i32_16x16x64_iu4": ((8, 2, 4, 1), (4, 1, 2, 1)),
    "v_swmmac_f32_16x16x32_fp8_fp8": ((8, 2, 4, 1), (4, 1, 2, 1)),
    "v_swmmac_f32_16x16x32_fp8_bf8": ((8, 2, 4, 1), (4, 1, 2, 1)),
    "v_swmmac_f32_16x16x32_bf8_fp8": ((8, 2, 4, 1), (4, 1, 2, 1)),
    "v_swmmac_f32_16x16x32_bf8_bf8": ((8, 2, 4, 1), (4, 1, 2, 1)),
}


def _wmma_kind(instruction: str) -> str:
    if instruction.endswith(("_iu8", "_iu4")):
        return "int"
    if instruction.endswith(("fp8_fp8", "fp8_bf8", "bf8_fp8", "bf8_bf8")):
        return "f8"
    return "f16"


def _wmma_index_key_max(instruction: str, wave64: bool) -> int:
    if instruction == "v_swmmac_i32_16x16x64_iu4" and not wave64:
        return 0
    if wave64:
        return 1 if instruction.endswith("_iu4") else 3
    return 1


def _len_of(x):
    if isinstance(x, (list, tuple)):
        return len(x)
    return 1 if isinstance(x, VReg) else None  # None: inline constant


def _bits3(name, v):
    if v is None:
        return None
    v = list(v)
    assert len(v) == 3 and all(b in (0, 1) for b in v), f"{name} is [a, b, c] of 0/1"
    return v


def _gfx12_wmma_check(instruction, vdst, src0, src1, src2, neg_lo, neg_hi, index_key):
    rows = _GFX12_WMMA_SHAPES[instruction]
    sparse = instruction.startswith("v_swmmac_")
    got = (_len_of(vdst), _len_of(src0), _len_of(src1), _len_of(src2))
    assert got[1] is not None and got[2] is not None, f"{instruction}: A/B must be VGPRs (no inline constants)"
    if sparse:
        assert got[3] == 1 and isinstance(src2, VReg), f"{instruction}: src2 is the sparse-index VGPR"
    match = [i for i, r in enumerate(rows) if all(g is None or g == e for g, e in zip(got, r))]
    assert match, f"{instruction}: operand lengths {got} match neither wave32 {rows[0]} nor wave64 {rows[1]} (ISA Table 43)"
    wave64 = match[0] == 1
    kind = _wmma_kind(instruction)
    nl, nh = _bits3("neg_lo", neg_lo), _bits3("neg_hi", neg_hi)
    if kind == "int":
        assert nh is None or nh == [0, 0, 0], f"{instruction}: neg_hi must be 0 for IU types (ISA 7.12)"
        assert nl is None or nl[2] == 0, f"{instruction}: neg_lo[2] must be 0 for IU types; [0]/[1] = A/B signed"
    elif kind == "f8":
        for n in (nl, nh):
            assert n is None or n[:2] == [0, 0], f"{instruction}: NEG must be 0 for FP8/BF8 A/B (ISA 7.12)"
            assert not (sparse and n and n[2]), f"{instruction}: no C negation on SWMMAC (src2 is the index)"
    elif sparse:
        for n in (nl, nh):
            assert n is None or n[2] == 0, f"{instruction}: no C negation on SWMMAC (src2 is the index)"
    if index_key is not None:
        assert sparse, f"{instruction}: index_key applies to SWMMAC only"
        hi = _wmma_index_key_max(instruction, wave64)
        assert isinstance(index_key, int) and 0 <= index_key <= hi, \
            f"{instruction}: index_key must be 0-{hi} in wave{64 if wave64 else 32}"
    return nl, nh


def _gfx12_wmma_mods(nl, nh, index_key, clamp):
    def fmt(name, v):
        return Mod(f"{name}:[{v[0]},{v[1]},{v[2]}]") if v and any(v) else None
    return [Mod(f"index_key:{index_key}") if index_key else None, fmt("neg_lo", nl), fmt("neg_hi", nh),
            Mod("clamp") if clamp else None]


def _gfx12_wmma_impl(instruction: str):
    kind = _wmma_kind(instruction)
    sparse = instruction.startswith("v_swmmac_")
    key = f"_g12_{'swmmac' if sparse else 'wmma'}_{kind}"
    if key in globals():
        return globals()[key]
    if kind == "int":
        def impl(instruction: str, context: Function, vdst: Sequence[VReg], src0: Sequence[VReg] | VReg,
                 src1: Sequence[VReg] | VReg, src2, neg_lo: Sequence[int] | None = None,
                 clamp: int | None = None, index_key: int | None = None):
            nl, _ = _gfx12_wmma_check(instruction, vdst, src0, src1, src2, neg_lo, None, index_key)
            context.add_inst(instruction, _opr(vdst), _opr(src0), _opr(src1), _opr(src2),
                             *_gfx12_wmma_mods(nl, None, index_key, clamp))
            return vdst
    elif kind == "f8" and sparse:
        def impl(instruction: str, context: Function, vdst: Sequence[VReg], src0: Sequence[VReg] | VReg,
                 src1: Sequence[VReg] | VReg, src2: VReg, index_key: int | None = None):
            _gfx12_wmma_check(instruction, vdst, src0, src1, src2, None, None, index_key)
            context.add_inst(instruction, _opr(vdst), _opr(src0), _opr(src1), _opr(src2),
                             *_gfx12_wmma_mods(None, None, index_key, None))
            return vdst
    else:
        def impl(instruction: str, context: Function, vdst: Sequence[VReg], src0: Sequence[VReg] | VReg,
                 src1: Sequence[VReg] | VReg, src2, neg_lo: Sequence[int] | None = None,
                 neg_hi: Sequence[int] | None = None, index_key: int | None = None):
            nl, nh = _gfx12_wmma_check(instruction, vdst, src0, src1, src2, neg_lo, neg_hi, index_key)
            context.add_inst(instruction, _opr(vdst), _opr(src0), _opr(src1), _opr(src2),
                             *_gfx12_wmma_mods(nl, nh, index_key, None))
            return vdst
    if not sparse:  # WMMA has no index_key parameter
        import inspect
        sig = inspect.signature(impl)
        params = [p for n, p in sig.parameters.items() if n != "index_key"]
        base = impl

        def impl(*args, **kwargs):  # noqa: F811
            return base(*args, **kwargs)
        impl.__signature__ = sig.replace(parameters=params)
    impl.__name__ = impl.__qualname__ = key
    impl.__module__ = __name__
    globals()[key] = impl
    return impl


for _op in _GFX12_WMMA_SHAPES:
    _gfx12_wmma_impl(_op)
del _op


def VOP3P(instruction: str):
    if instruction in _GFX12_WMMA_SHAPES:
        return _gfx12_wmma_impl(instruction), instruction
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
