// SPDX-License-Identifier: CDDL-1.0
// Copyright (c) 2026 Martin Eastwood
// Part of IyonixVM. See LICENSE and PROVENANCE.md for provenance rules.
// CoreV5TE - VFP (Vector Floating Point) + Advanced SIMD (NEON) coprocessor.
//
// The emulated Risc PC / A7000 is a StrongARM (ARMv4) which never had VFP or
// NEON, but as an emulator we are free to give the virtual machine one: the
// interpreter routes cp10/cp11 coprocessor instructions (which would otherwise
// be undefined) and the unconditional Advanced-SIMD space to the executors
// here, which run them on the host's native IEEE-754 arithmetic. This lets
// VFP/NEON-compiled RISC OS software run.
//
// Re-homed from the author's own VFP/NEON implementation (originally written
// from the ARM ARM against the host arm_neon.h as a bit-exact oracle) into
// CoreV5TE's coprocessor dispatch; relicensed by the author for this codebase.
#pragma once
#include <cstdint>

namespace corev5te {

class ARM;

// VFP register bank. 32 double-precision registers D0-D31, aliased as 64
// single-precision registers S0-S63 (S0-S31 name D0-D15). On a little-endian
// host the uint32 view overlays the uint64 view: s[2n] = low half of d[n].
union VFPRegs {
    uint64_t d[32];
    uint32_t s[64];
};

struct VFP {
    VFPRegs  regs;
    uint32_t fpscr;   // status & control
    uint32_t fpexc;   // exception/enable (bit 30 = EN)
    uint32_t fpsid;   // read-only identification
    uint32_t mvfr0;   // media and VFP feature register 0
    uint32_t mvfr1;   // media and VFP feature register 1
    uint32_t mvfr2;   // media and VFP feature register 2
    int      present; // is the VFP unit enabled/available
};

extern thread_local VFP vfp;   // one bank per emulation thread

// Reset the VFP/NEON unit to power-on state (called from ARM::reset()).
void vfp_reset();

// Execute a cp10/cp11 VFP instruction. Returns 1 if handled, 0 if it should
// raise an undefined-instruction exception.
int vfp_opcode(ARM& c, uint32_t opcode);

// Execute an Advanced-SIMD (NEON) instruction from the unconditional space.
// Returns 1 if handled, 0 otherwise (the caller then treats it as a NOP).
int neon_opcode(ARM& c, uint32_t opcode);

} // namespace corev5te
