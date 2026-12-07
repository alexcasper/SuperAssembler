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
from superasm.operands import NULL  # noqa: E402
from superasm.regs import SReg, VReg  # noqa: E402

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
        assert e in lines, f"missing {e!r} in emitted asm"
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


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
