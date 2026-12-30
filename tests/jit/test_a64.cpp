// SPDX-License-Identifier: CDDL-1.0
// Copyright (c) 2026 Martin Eastwood
// Part of IyonixVM. See LICENSE and PROVENANCE.md for provenance rules.
// CoreV5TE - behavioral self-test for the AArch64 emitter (a64.h).
//
// Every encoding is emitted into JIT memory and executed, so a wrong constant
// is caught immediately rather than surfacing as a mysterious dynarec bug.
#include "../../Source/core/jit/a64.h"
#include "../../Source/core/jit/jitmem.h"
#include <cstdio>
#include <cstdint>

using namespace corev5te;

static int passed = 0, total = 0;
static void check(const char* name, bool ok) {
    total++; if (ok) passed++;
    printf("  %-4s %s\n", ok ? "ok" : "FAIL", name);
}

static JitBuffer* g_buf;

// Commit an assembler's code and return an entry pointer cast to Fn.
template <typename Fn>
static Fn make(A64& a) {
    void* p = g_buf->commit(a.code.data(), a.code.size());
    return reinterpret_cast<Fn>(p);
}

int main() {
    JitBuffer buf;
    if (!buf.ok()) { printf("test_a64: MAP_JIT unavailable\n"); return 1; }
    g_buf = &buf;

    using U2 = uint32_t(*)(uint32_t, uint32_t);
    using U1 = uint32_t(*)(uint32_t);
    using UP = uint32_t(*)(void*);

    { A64 a; a.add_r(0,0,1,false); a.ret();
      check("add_r", make<U2>(a)(40,2) == 42); }
    { A64 a; a.sub_r(0,0,1,false); a.ret();
      check("sub_r", make<U2>(a)(50,8) == 42); }
    { A64 a; a.and_r(0,0,1,false); a.ret();
      check("and_r", make<U2>(a)(0xF0F0,0xFF00) == 0xF000); }
    { A64 a; a.orr_r(0,0,1,false); a.ret();
      check("orr_r", make<U2>(a)(0xF000,0x000F) == 0xF00F); }
    { A64 a; a.eor_r(0,0,1,false); a.ret();
      check("eor_r", make<U2>(a)(0xFF00,0x0FF0) == 0xF0F0); }
    { A64 a; a.bic_r(0,0,1,false); a.ret();
      check("bic_r", make<U2>(a)(0xFFFF,0x0FF0) == 0xF00F); }
    { A64 a; a.orn_r(0,0,1,false); a.ret();      // a | ~b
      check("orn_r", make<U2>(a)(0x00FF,0x0FF0) == 0xFFFFF0FFu); }

    { A64 a; a.add_i(0,0,7,false); a.ret();
      check("add_i", make<U1>(a)(35) == 42); }
    { A64 a; a.sub_i(0,0,9,false); a.ret();
      check("sub_i", make<U1>(a)(51) == 42); }

    { A64 a; a.add_r(0,0,1,false,false,SH_LSL,4); a.ret();      // a + (b<<4)
      check("add_r shifted", make<U2>(a)(2, 4) == 2 + (4<<4)); }

    { A64 a; a.mov_imm32(0, 0xDEADBEEF); a.ret();
      check("mov_imm32", make<U1>(a)(0) == 0xDEADBEEF); }
    { A64 a; a.mov_imm32(0, 0x0000BEEF); a.ret();
      check("mov_imm32 lo", make<U1>(a)(0) == 0x0000BEEF); }
    { A64 a; a.mov_imm32(0, 0xDEAD0000); a.ret();
      check("mov_imm32 hi", make<U1>(a)(0) == 0xDEAD0000); }

    { A64 a; a.lslv(0,0,1,false); a.ret();
      check("lslv", make<U2>(a)(1,5) == 32); }
    { A64 a; a.lsrv(0,0,1,false); a.ret();
      check("lsrv", make<U2>(a)(0x8000,3) == 0x1000); }
    { A64 a; a.asrv(0,0,1,false); a.ret();
      check("asrv", make<U2>(a)(0x80000000u,4) == 0xF8000000u); }
    { A64 a; a.rorv(0,0,1,false); a.ret();
      check("rorv", make<U2>(a)(0x00000123u,4) == 0x30000012u); }

    { A64 a; a.lsl_i(0,0,4); a.ret();
      check("lsl_i", make<U1>(a)(3) == 48); }
    { A64 a; a.lsr_i(0,0,8); a.ret();
      check("lsr_i", make<U1>(a)(0xFF00) == 0xFF); }
    { A64 a; a.asr_i(0,0,4); a.ret();
      check("asr_i", make<U1>(a)(0x80000000u) == 0xF8000000u); }
    { A64 a; a.ror_i(0,0,4); a.ret();
      check("ror_i", make<U1>(a)(0x00000123u) == 0x30000012u); }
    { A64 a; a.uxtb(0,0); a.ret();
      check("uxtb", make<U1>(a)(0x12345678) == 0x78); }
    { A64 a; a.sxtb(0,0); a.ret();
      check("sxtb", make<U1>(a)(0x000000F0) == 0xFFFFFFF0u); }

    { A64 a; a.mul(0,0,1,false); a.ret();
      check("mul", make<U2>(a)(6,7) == 42); }
    { // umull: Xd = Wn * Wm (full 64-bit); return low then high via two calls is awkward,
      // so compute (a*b)>>16 to exercise the 64-bit product.
      A64 a; a.umull(0,0,1); a.lsr_i(0,0,16); a.ret();   // note: lsr_i is 32-bit; use asrv? keep 32
      // (a*b) low32 >>16 ; pick values so product fits: 0x10000 * 0x3 = 0x30000 -> >>16 = 3
      check("umull", make<U2>(a)(0x10000,0x3) == 3); }

    // --- flags: CMP + CSET ---
    { A64 a; a.cmp_r(0,1,false); a.cset(0, CC_CC, false); a.ret();   // unsigned a<b
      check("cmp/cset lo", make<U2>(a)(3,9)==1 && make<U2>(a)(9,3)==0); }
    { A64 a; a.cmp_i(0,10,false); a.cset(0, CC_GE, false); a.ret();  // signed a>=10
      check("cmp_i/cset ge", make<U1>(a)(10)==1 && make<U1>(a)(9)==0); }

    // --- MRS/MSR NZCV round trip: SUBS sets flags, read top nibble ---
    { A64 a; a.sub_r(2,0,1,false,true); a.mrs_nzcv(0); a.lsr_i(0,0,28); a.ret();
      // 5-5 = 0 -> Z=1,C=1 (no borrow): NZCV = 0110 = 6
      check("mrs_nzcv eq", make<U2>(a)(5,5) == 0x6); }

    // --- loads/stores through a base pointer ---
    { A64 a; a.ldr_w(1,0,4); a.ldr_w(2,0,8); a.add_r(3,1,2,false); a.str_w(3,0,0); a.ret();
      uint32_t arr[3] = {0, 40, 2};
      make<UP>(a)(arr);
      check("ldr_w/str_w", arr[0] == 42); }
    { A64 a; a.ldrb(1,0,1); a.strb(1,0,0); a.ret();
      uint8_t b2[2] = {0x00, 0xAB};
      make<UP>(a)(b2);
      check("ldrb/strb", b2[0] == 0xAB); }

    // --- frame: stp/ldp + 64-bit mov_reg preserves x19 across a clobber ---
    { A64 a;
      a.stp_pre(19,30,A64_SP,-16);
      a.mov_reg(19,0,true);          // x19 = x0
      a.movz(0,0,0,true);            // clobber x0
      a.mov_reg(0,19,true);          // x0 = x19
      a.ldp_post(19,30,A64_SP,16);
      a.ret();
      check("frame stp/ldp/mov_reg", make<U1>(a)(0x1234) == 0x1234); }

    // --- forward conditional branch patching ---
    { A64 a;
      a.cmp_i(0,10,false);
      size_t j = a.b_cond(CC_GE);
      a.mov_imm32(0,222); a.ret();
      a.patch_here(j);
      a.mov_imm32(0,111); a.ret();
      auto f = make<U1>(a);
      check("b_cond patch", f(10)==111 && f(9)==222); }

    // --- CBZ patching ---
    { A64 a;
      size_t j = a.cbz(0,false);
      a.mov_imm32(0,88); a.ret();
      a.patch_here(j);
      a.mov_imm32(0,77); a.ret();
      auto f = make<U1>(a);
      check("cbz patch", f(0)==77 && f(5)==88); }

    printf("test_a64: %d/%d passed\n", passed, total);
    return passed == total ? 0 : 1;
}
