# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""g64 INT8 inner dot4 loop fragment for gfx1150 (RDNA 3.5) in wave32.

Authors the bead rec-7wr fragment: one 64-element signed INT8 group per lane,
structured as

    buffer/global loads  ->  v_dot4_i32_i8 x16  ->  s_waitcnt staircase  ->  LDS/global store

    acc[g] = sum_{k=0}^{63} int32(A[g][k]) * int32(B[g][k])

using 16 ``v_dot4_i32_i8`` instructions (each multiplying and accumulating 4 packed signed
8-bit integers per 32-bit dword), then stores each lane's i32 result into LDS via the
facade ``ds_store_b32`` (with an optional LDS readback and nontemporal global store to ``C``).

Operand and memory layout:
    - Wavefront size: 32 lanes (wave32, native gfx1150 execution mode).
    - Group size: 64 signed ``int8`` elements (64 bytes = 16 dwords = 4 x 128-bit loads)
      per lane, stored contiguously as ``A[num_groups, 64]`` and ``B[num_groups, 64]``.
    - Packed dword layout for ``v_dot4_i32_i8`` (``FMT_NUM_PK4_IU8`` / little-endian):
      bits ``[7:0]`` = elem ``4*d+0``, ``[15:8]`` = ``4*d+1``, ``[23:16]`` = ``4*d+2``,
      ``[31:24]`` = ``4*d+3``. On RDNA 3.5, ``v_dot4_i32_i8`` is the all-signed alias of
      ``v_dot4_i32_iu8`` (VOP3P opcode 22).
    - Overflow: ``|acc| <= 64 * 128 * 128 = 1,048,576 << INT32_MAX``, so signed i32
      accumulation never overflows within a 64-element group.
    - LDS staging: ``threads`` x 4-byte i32 slots starting at ``lds_out.start``; lane ``t``
      writes offset ``t * 4`` (bank ``t % 32``), avoiding LDS bank conflicts.

API usage:
    - Uses generated ``RDNA3_5`` signatures from ``superasm.gen.rdna3_5_isa`` for
      ``v_dot4_i32_i8``, scalar/vector ALU, waits, barriers, ``ds_store_b32``,
      ``ds_load_b32``, and plain ``buffer_store_b32`` — all verified to assemble clean with
      ``llvm-mc -mcpu=gfx1150 -filetype=obj`` on the first-pass gfx1150 encoding tables.
    - Uses explicit ``func.add_inst(...)`` escape hatches ONLY for the two things the
      rdna3.5 layer cannot express (each escape is recorded in ``ESCAPE_LOG``):
        1. ``buffer_load_b128`` — the generated method routes through the CDNA3
           ``MUBUF_load_x1`` encoding with ``dst_len=1`` and rejects the 4-VGPR
           destination group a b128 load requires.
        2. ``buffer_store_b32`` with the gfx11 ``glc``/``slc``/``dlc`` cache-policy
           modifiers — the generated gfx11 MUBUF signature is CDNA3-shaped
           (``idxen/offen/offset12/sc0/nt/sc1/lds``) and exposes no ``glc``/``slc``/``dlc``
           parameters, so the nontemporal writeback store must escape.
"""

from typing import Sequence

from superasm.amdhsa import CodeObjectV3, KernelMetadataMapV3
from superasm.analysis.gfx9_func_finalize import _gfx9_finalize_func
from superasm.encoding.cdna3 import to_offen_mod, to_offset12u_mod, to_offset16u_mod
from superasm.gen.rdna3_5_isa import (
    RDNA3_5,
    DbgOptions,
    Function,
    InlineConst,
    SGprWorkGroupID,
    VGprWorkItemID,
    kernel,
    lgkmcnt,
    vmcnt,
)
from superasm.instruction import Instruction
from superasm.operands import Mod
from superasm.regs import SReg, SRegs, VReg, VRegs, to_opr
from superasm.std.gpr_allocator import SGprAllocator, VGprAllocator, sgpr_alloc, vgpr_alloc
from superasm.std.lds_allocator import Lds, LdsAllocator

WAVE_SIZE: int = 32
GROUP_ELEMS: int = 64
ELEMS_PER_DOT4: int = 4
DWORDS_PER_GROUP: int = GROUP_ELEMS // ELEMS_PER_DOT4  # 16 dwords (64 bytes) per lane
CHUNKS_PER_GROUP: int = DWORDS_PER_GROUP // 4          # 4 x 128-bit loads per lane
LDS_SIZE_BYTES: int = 64 * 1024                        # 64 KiB workgroup-addressable LDS on gfx1150
LDS_BANKS: int = 32

# Every func.add_inst escape is appended here (the escape list IS the verdict).
ESCAPE_LOG: list[str] = []


def buffer_load_b128(
    func: Function,
    vdst: Sequence[VReg],
    vaddr: VReg,
    srsrc: Sequence[SReg],
    soffset: SReg,
    offen: int | None = None,
    offset12: int | None = None,
) -> None:
    """[ESCAPE #1: ENC_MUBUF] Load 128 bits (4 dwords) into vdst[0:3].

    Escaped because the generated ``RDNA3_5.buffer_load_b128`` binds to CDNA3
    ``MUBUF_load_x1`` (``dst_len=1``) and asserts out on the 4-VGPR destination
    group this gfx1150 load requires.
    """
    assert len(vdst) == 4 and len(srsrc) == 4
    ESCAPE_LOG.append("buffer_load_b128 (4-VGPR vdst not expressible: facade MUBUF_load_x1 dst_len=1)")
    func.add_inst(
        "buffer_load_b128",
        to_opr(vdst),
        to_opr(vaddr),
        to_opr(srsrc),
        to_opr(soffset),
        to_offen_mod(offen),
        to_offset12u_mod(offset12),
    )


def buffer_store_b32_nt(
    func: Function,
    vdata: VReg,
    vaddr: VReg,
    srsrc: Sequence[SReg],
    soffset: SReg,
    offen: int | None = None,
    offset12: int | None = None,
    glc: int | None = None,
    slc: int | None = None,
    dlc: int | None = None,
) -> None:
    """[ESCAPE #2: ENC_MUBUF] Store 32 bits of vdata with gfx11 glc/slc/dlc cache policy.

    Escaped because the generated gfx11 MUBUF signature is CDNA3-shaped and exposes
    no ``glc``/``slc``/``dlc`` cache-policy modifiers (a plain
    ``RDNA3_5.buffer_store_b32`` IS expressible through the facade).
    """
    assert len(srsrc) == 4
    ESCAPE_LOG.append("buffer_store_b32 glc/slc/dlc (gfx11 cache-policy modifiers not in generated MUBUF signature)")
    func.add_inst(
        "buffer_store_b32",
        to_opr(vdata),
        to_opr(vaddr),
        to_opr(srsrc),
        to_opr(soffset),
        to_offen_mod(offen),
        to_offset12u_mod(offset12),
        Mod("glc") if glc == 1 else None,
        Mod("slc") if slc == 1 else None,
        Mod("dlc") if dlc == 1 else None,
    )


def gfx11_finalize(instructions: list[Instruction], metadata: KernelMetadataMapV3, codeobject: CodeObjectV3) -> None:
    """Sets register counts and wave32 descriptor fields for gfx1150.

    The assembler accepts .amdhsa_accum_offset only for gfx90a+ (CDNA2+), and
    RDNA 3.5 kernels execute in wave32 mode.
    """
    _gfx9_finalize_func(instructions, metadata, codeobject)
    del codeobject["amdhsa_kernel"]["amdhsa_accum_offset"]
    codeobject["amdhsa_kernel"]["amdhsa_wavefront_size32"] = 1
    metadata["wavefront_size"] = WAVE_SIZE


@kernel(
    enable_tid=VGprWorkItemID.X,
    enable_bid=SGprWorkGroupID.X,
    dbg_options=DbgOptions.EmitDwarfDebugLineInfo,
    on_finalize=gfx11_finalize,
)
def g64_dot4_loop_gfx1150(func: Function, waves: int = 1, writeback: bool = True) -> None:
    """Per-lane g64 (64-element) signed INT8 inner dot4 loop using ``v_dot4_i32_i8`` x16 + LDS store.

    Args:
        func: Recording function context provided by ``@kernel``.
        waves: Number of wave32 wavefronts per workgroup (1..32, default 1 = 32 lanes).
        writeback: When True (default), reads each lane's i32 result back from LDS and
            stores it (glc/slc/dlc) to output buffer ``c`` so the kernel is end-to-end
            verifiable on GPU. When False, emits only the compute + ``ds_store_b32``
            fragment.
    """
    threads: int = waves * WAVE_SIZE
    assert 1 <= waves <= 32, f"waves must be in 1..32 for gfx1150 (max 1024 threads/workgroup), got {waves}"
    func.set_workgroup_size(threads)

    I: RDNA3_5 = RDNA3_5(func)
    s: SGprAllocator = sgpr_alloc()
    v: VGprAllocator = vgpr_alloc()
    lds: LdsAllocator = LdsAllocator(size=LDS_SIZE_BYTES, banks=LDS_BANKS)

    # ABI-initialized registers: kernarg pointer in s[0:1], workgroup ID x in s2, workitem ID x in v0.
    kargptr: SRegs = s.alloc(2, align=2, name="kargptr")
    s_bid_x: SReg = s.alloc(name="s_bid_x")
    v_tid: VReg = v.alloc(name="v_tid")

    # Buffer resource descriptors (128-bit SRDs; on gfx11 host sets reserved2 = SQ_OOB_COMPLETE = 3).
    s_A_buf: SRegs = s.alloc(4, align=4, name="s_A_buf")
    s_B_buf: SRegs = s.alloc(4, align=4, name="s_B_buf")
    s_C_buf: SRegs | None = s.alloc(4, align=4, name="s_C_buf") if writeback else None
    func.ld_srsrc("a", s_A_buf, kargptr)
    func.ld_srsrc("b", s_B_buf, kargptr)
    if s_C_buf is not None:
        func.ld_srsrc("c", s_C_buf, kargptr)

    # Workgroup and per-lane byte offsets, overlapped with the SMEM SRD loads above.
    s_in_offset: SReg = s.alloc(name="s_in_offset")  # bid_x * threads * 64
    s_out_offset: SReg | None = s.alloc(name="s_out_offset") if writeback else None  # bid_x * threads * 4
    v_in_addr: VReg = v.alloc(name="v_in_addr")      # v_tid * 64 (start of this lane's 64-byte group)
    v_lds_addr: VReg = v.alloc(name="v_lds_addr")    # v_tid * 4  (lane's i32 slot in LDS and in C)
    v_acc: VReg = v.alloc(name="v_acc")              # signed i32 dot-product accumulator

    I.s_mul_i32(s_in_offset, s_bid_x, threads * GROUP_ELEMS)
    if s_out_offset is not None:
        I.s_mul_i32(s_out_offset, s_bid_x, threads * 4)
    I.v_lshlrev_b32_e64(v_in_addr, InlineConst(6), v_tid)   # v_tid << 6 == v_tid * 64
    I.v_lshlrev_b32_e64(v_lds_addr, InlineConst(2), v_tid)  # v_tid << 2 == v_tid * 4
    I.v_mov_b32_e64(v_acc, InlineConst(0))                  # v_acc = 0

    I.s_waitcnt(lgkmcnt(0))  # s_A_buf, s_B_buf (and s_C_buf) are loaded
    kargptr.free()
    s_bid_x.free()
    v_tid.free()
    del kargptr, s_bid_x, v_tid

    # Reserve one i32 slot per lane in LDS (lane t -> bank t % 32, zero bank conflicts).
    lds_out: Lds = lds.alloc(element_size=4, elements=threads, name="lds_out")

    # Stage 64 int8 elements (16 dwords = 4 x 128-bit loads) of A and B per lane, then dot4-accumulate.
    v_A: VRegs
    v_B: VRegs
    with (
        v.alloc(DWORDS_PER_GROUP, align=4, name="v_A") as v_A,
        v.alloc(DWORDS_PER_GROUP, align=4, name="v_B") as v_B,
    ):
        for chunk in range(CHUNKS_PER_GROUP):
            byte_off: int = chunk * 16
            buffer_load_b128(func, v_A[chunk * 4 : chunk * 4 + 4], v_in_addr, s_A_buf, s_in_offset, offen=1, offset12=byte_off)
            buffer_load_b128(func, v_B[chunk * 4 : chunk * 4 + 4], v_in_addr, s_B_buf, s_in_offset, offen=1, offset12=byte_off)

        # Buffer loads return in issue order: s_waitcnt staircase, one rung per chunk pair
        # (vmcnt 6 -> 4 -> 2 -> 0), so the remaining loads overlap with the VALU dot4 chain.
        for chunk in range(CHUNKS_PER_GROUP):
            remaining_loads: int = (CHUNKS_PER_GROUP - 1 - chunk) * 2
            I.s_waitcnt(vmcnt(remaining_loads))
            for d in range(4):
                I.v_dot4_i32_i8(v_acc, v_A[chunk * 4 + d], v_B[chunk * 4 + d], v_acc)

    # Store each lane's accumulated i32 dot product into LDS (facade: gfx11 ds_store_b32).
    I.ds_store_b32(v_lds_addr, v_acc, offset16=lds_out.start)
    I.s_waitcnt(lgkmcnt(0))
    I.s_barrier()

    if s_C_buf is not None and s_out_offset is not None:
        # Read back from LDS (facade: gfx11 ds_load_b32) and store nontemporally to global C.
        with v.alloc(name="v_out") as v_out:
            I.ds_load_b32(v_out, v_lds_addr, offset16=lds_out.start)
            I.s_waitcnt(lgkmcnt(0))
            buffer_store_b32_nt(
                func,
                v_out,
                v_lds_addr,
                s_C_buf,
                s_out_offset,
                offen=1,
                glc=1,
                slc=1,
                dlc=1,
            )

    func.set_lds_size(lds.max_allocated)
    I.s_endpgm()


if __name__ == "__main__":
    import os

    from superasm.asmfile import AsmFile
    from superasm.kernel import KernelFile

    src_path: str = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
    gen_asm: str = os.path.join(src_path, "samples", "gen_asm", "rdna3_5")
    out_path: str = os.path.join(gen_asm, "g64_dot4_loop_gfx1150.s")
    with open(file=out_path, mode="w+") as asmfile:
        knl = g64_dot4_loop_gfx1150(KernelFile(DbgOptions.EmitDwarfDebugLineInfo), None)
        knl.serialize(output=asmfile)
    print(f"Generated {os.path.realpath(out_path)}")
    for i, escape in enumerate(ESCAPE_LOG, 1):
        print(f"escape[{i}]: {escape}")
