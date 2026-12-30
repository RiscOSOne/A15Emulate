// SPDX-License-Identifier: CDDL-1.0
// Copyright (c) 2026 Martin Eastwood
// Part of IyonixVM. See LICENSE and PROVENANCE.md for provenance rules.
// CoreV5TE - dynarec translator implementation (guest StrongARM -> host ARM64).
//
// Scalar emitter convention outside straight-line register runs:
//   x19 = ARM* (pinned; saved/restored by the block frame)
//   w0  = Rn value      w1 = operand2 value    w2 = result
//   w3  = cpsr scratch  w4 = shifter carry     w5,w6 = flag-assembly temps
// Guest semantics follow the interpreter in arm.cpp exactly (same file is the
// oracle in tests/jit/test_jit.cpp).
#include "jit.h"
#include "../arm/vfp.h"
#include "../arm/arm.h"
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <algorithm>
#include <bitset>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <cstring>

namespace corev5te {

static constexpr unsigned R_ARM = 19;             // x19 = ARM*
static constexpr uint32_t MAXRUN = 256;
static constexpr uint32_t MAXLEN = 64;            // guest instructions per block
// Must match the granule Machine rounds dirty addresses down to.
static constexpr uint32_t kDirtyGranule = 32;

Jit::~Jit()
{
    if (fallback_profile_.empty()) return;
    std::vector<std::pair<uint64_t,uint64_t>> ranked(fallback_profile_.begin(), fallback_profile_.end());
    std::sort(ranked.begin(), ranked.end(), [](auto &a, auto &b) { return a.second>b.second; });
    fprintf(stderr, "JIT fallback profile: guest PC, instruction, executions\n");
    for (size_t i=0; i<ranked.size() && i<64; ++i)
        fprintf(stderr, "  %08x %08x %llu\n", (uint32_t)(ranked[i].first>>32),
                (uint32_t)ranked[i].first, (unsigned long long)ranked[i].second);
}

// Debug bisection mask (CoreV5TE_JITDBG): bit0 disables data-processing codegen, bit1
// disables branch codegen. 3 => compile nothing (pure interpreter via run loop).
static int jit_dbg() { static int v = getenv("CoreV5TE_JITDBG") ? atoi(getenv("CoreV5TE_JITDBG")) : 0; return v; }

static bool is_logical_op(uint32_t op) {
    return op == 0x0 || op == 0x1 || op == 0x8 || op == 0x9 ||
           op == 0xc || op == 0xd || op == 0xe || op == 0xf;
}

static bool is_multiply(uint32_t insn) {
    return (insn & 0x0FC000F0u) == 0x00000090u;
}

// CPSR reads and flags-only writes do not change register banks or execution
// mode. Control-byte and SPSR transfers retain the interpreter's full handling.
static bool emit_simple_psr(A64 &a, uint32_t insn, uint32_t cond, uint32_t pc, uint32_t state)
{
    const bool read = (insn & 0x0fff0fffu) == 0x010f0000u;
    const bool reg = (insn & 0x0ffffff0u) == 0x0128f000u;
    const bool imm = (insn & 0x0ffff000u) == 0x0328f000u;
    if (!read && !reg && !imm) return false;
    const uint32_t rd = (insn>>12)&15;
    if (read && rd==15) return false;
    size_t skip = SIZE_MAX;
    if (cond != CC_AL) {
        a.ldr_w(0,R_ARM,state+64); a.msr_nzcv(0); skip=a.b_cond((Cc)(cond^1));
    }
    a.ldr_w(0,R_ARM,state+64);
    if (read) a.str_w(0,R_ARM,state+rd*4);
    else {
        if (imm) {
            const unsigned rotate = ((insn>>8)&15)*2;
            const uint32_t byte = insn&255;
            a.mov_imm32(1,rotate ? (byte>>rotate)|(byte<<(32-rotate)) : byte);
        } else if ((insn&15)==15) a.mov_imm32(1,pc+8);
        else a.ldr_w(1,R_ARM,state+(insn&15)*4);
        a.lsl_i(0,0,8); a.lsr_i(0,0,8);
        a.lsr_i(1,1,24); a.lsl_i(1,1,24);
        a.orr_r(0,0,1,false); a.str_w(0,R_ARM,state+64);
    }
    if (skip != SIZE_MAX) a.patch_here(skip);
    return true;
}

static bool emit_multiply(A64& a, uint32_t insn, uint32_t cond, uint32_t pc,
                          uint32_t state_off)
{
    const bool accumulate = (insn >> 21) & 1;
    const bool set_flags = (insn >> 20) & 1;
    const int rd = (insn >> 16) & 0xf;
    const int rn = (insn >> 12) & 0xf;
    const int rs = (insn >> 8) & 0xf;
    const int rm = insn & 0xf;
    if (rd == 15 || rn == 15 || rs == 15 || rm == 15) return false;

    size_t skipj = SIZE_MAX;
    if (cond != CC_AL) {
        a.ldr_w(3, R_ARM, state_off + 64);
        a.msr_nzcv(3);
        skipj = a.b_cond((Cc)(cond ^ 1));
    }
    a.ldr_w(0, R_ARM, state_off + 4u * rm);
    a.ldr_w(1, R_ARM, state_off + 4u * rs);
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Sample the accumulator before the write even when it aliases Rd.
    if (accumulate) {
        a.ldr_w(3, R_ARM, state_off + 4u * rn);
        const bool subtract = insn & (1u << 22);
        a.w(subtract ? 0x1b018c02u : 0x1b010c02u); // MSUB/MADD W2,W0,W1,W3
    } else a.mul(2, 0, 1, false);
    if (set_flags) {
        a.lsr_i(5, 2, 31);
        a.cmp_i(2, 0, false);
        a.cset(6, CC_EQ, false);
        a.lsl_i(5, 5, 31);
        a.lsl_i(6, 6, 30);
        a.orr_r(5, 5, 6, false);
        a.ldr_w(6, R_ARM, state_off + 64);
        a.lsl_i(6, 6, 2); a.lsr_i(6, 6, 2); // preserve C and V, clear N/Z
        a.orr_r(6, 6, 5, false);
        a.str_w(6, R_ARM, state_off + 64);
    }
    a.str_w(2, R_ARM, state_off + 4u * rd);
    if (skipj != SIZE_MAX) a.patch_here(skipj);
    (void) pc;
    return true;
}

// ---- operand2: emit value into w1 (+ shifter carry into w4 when need_carry) ----
// Register shifts use the low byte of Rs. Unlike A64 shifts, ARM shifts by
// 32 or more need explicit zero/sign-fill and carry handling.
bool Jit::emit_op2(A64& a, uint32_t insn, bool imm, bool need_carry, uint32_t pc)
{
    if (imm) {
        uint32_t rot = ((insn >> 8) & 0xf) * 2;
        uint32_t base = insn & 0xff;
        uint32_t v = rot ? ((base >> rot) | (base << (32 - rot))) : base;
        a.mov_imm32(1, v);
        if (need_carry) {
            if (rot == 0) { a.ldr_w(4, R_ARM, off_cpsr()); a.ubfm(4, 4, 29, 29); }  // carry = guest C
            else          { a.mov_imm32(4, (v >> 31) & 1); }
        }
        return true;
    }
    uint32_t rm = insn & 0xf;
    if (insn & 16) {
        const uint32_t rs = (insn>>8)&15, type = (insn>>5)&3;
        if (rm == 15) a.mov_imm32(1, pc+12);
        else a.ldr_w(1, R_ARM, off_reg(rm));
        if (rs == 15) a.mov_imm32(7, pc+8);
        else a.ldr_w(7, R_ARM, off_reg(rs));
        a.ubfm(7, 7, 0, 7);
        if (need_carry) { a.ldr_w(4, R_ARM, off_cpsr()); a.ubfm(4,4,29,29); }
        const size_t zero = a.cbz(7, false); // amount zero preserves value and C
        switch (type) {
        case 0:
            if (need_carry) {
                a.mov_imm32(8,32); a.sub_r(8,8,7,false);
                a.lsrv(4,1,8,false); a.ubfm(4,4,0,0);
                a.cmp_i(7,32,false); a.csel(4,4,31,CC_LS,false);
            }
            a.lslv(1,1,7,false);
            a.cmp_i(7,32,false); a.csel(1,1,31,CC_CC,false);
            break;
        case 1:
            if (need_carry) {
                a.sub_i(8,7,1,false); a.lsrv(4,1,8,false); a.ubfm(4,4,0,0);
                a.cmp_i(7,32,false); a.csel(4,4,31,CC_LS,false);
            }
            a.lsrv(1,1,7,false);
            a.cmp_i(7,32,false); a.csel(1,1,31,CC_CC,false);
            break;
        case 2:
            a.mov_imm32(9,31);
            if (need_carry) {
                a.sub_i(8,7,1,false); a.cmp_i(8,31,false);
                a.csel(8,8,9,CC_CC,false); a.lsrv(4,1,8,false); a.ubfm(4,4,0,0);
            }
            a.cmp_i(7,31,false); a.csel(8,7,9,CC_CC,false); a.asrv(1,1,8,false);
            break;
        default:
            a.rorv(1,1,7,false);
            if (need_carry) a.lsr_i(4,1,31);
            break;
        }
        a.patch_here(zero);
        return true;
    }
    uint32_t type = (insn >> 5) & 3, amt = (insn >> 7) & 0x1f;
    if (rm == 15) a.mov_imm32(1, pc + 8);         // r15 reads as pc+8 (constant, not stale r_[15])
    else          a.ldr_w(1, R_ARM, off_reg(rm)); // w1 = Rm

    switch (type) {
    case 0: // LSL
        if (amt == 0) { if (need_carry) { a.ldr_w(4, R_ARM, off_cpsr()); a.ubfm(4, 4, 29, 29); } }
        else { if (need_carry) a.ubfm(4, 1, 32 - amt, 32 - amt); a.lsl_i(1, 1, amt); }
        break;
    case 1: // LSR (#0 encodes #32)
        if (amt == 0) { if (need_carry) a.ubfm(4, 1, 31, 31); a.movz(1, 0, 0, false); }
        else { if (need_carry) a.ubfm(4, 1, amt - 1, amt - 1); a.lsr_i(1, 1, amt); }
        break;
    case 2: // ASR (#0 encodes #32)
        if (amt == 0) { if (need_carry) a.ubfm(4, 1, 31, 31); a.asr_i(1, 1, 31); }
        else { if (need_carry) a.ubfm(4, 1, amt - 1, amt - 1); a.asr_i(1, 1, amt); }
        break;
    default: // ROR (#0 encodes RRX)
        if (amt == 0) {                           // RRX: (C<<31)|(Rm>>1), carry = Rm&1
            if (need_carry) a.ubfm(4, 1, 0, 0);
            a.ldr_w(5, R_ARM, off_cpsr()); a.ubfm(5, 5, 29, 29);
            a.lsl_i(5, 5, 31);
            a.lsr_i(1, 1, 1);
            a.orr_r(1, 1, 5, false);
        } else { if (need_carry) a.ubfm(4, 1, amt - 1, amt - 1); a.ror_i(1, 1, amt); }
        break;
    }
    return true;
}

// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// CMP against zero gives the logical result's N and Z. V and all lower
// bits stay with the guest. An unrotated immediate or LSL #0 preserves C.
void Jit::emit_logical_flags(A64& a, bool shifted_carry)
{
    a.ldr_w(6, R_ARM, off_cpsr());
    a.cmp_i(2, 0, false);
    if (shifted_carry) a.w(0x33030086u); // BFI W6,W4,#29,#1
    a.mrs_nzcv(5);
    a.w(0x330074c5u);                   // BFXIL W5,W6,#0,#30
    a.str_w(5, R_ARM, off_cpsr());
}

bool Jit::emit_dp(A64& a, uint32_t insn, uint32_t cond, uint32_t pc)
{
    (void) pc;
    uint32_t opcode = (insn >> 21) & 0xf;
    bool S = (insn >> 20) & 1;
    int rn = (insn >> 16) & 0xf, rd = (insn >> 12) & 0xf;
    bool imm = (insn >> 25) & 1;

    if (!S && opcode >= 0x8 && opcode <= 0xb) return false;   // MRS/MSR -> fallback
    if (rd == 15 && S) return false; // exception return needs SPSR/bank handling

    bool logical = is_logical_op(opcode);
    const bool same_carry = imm ? !(insn & 0xf00) : !(insn & 0xff0);
    const bool need_carry = S && logical && !same_carry;

    // Conditional execution: evaluate the guest condition, skip the body if false.
    size_t skipj = SIZE_MAX;
    if (cond != CC_AL) {
        a.ldr_w(3, R_ARM, off_cpsr());
        a.msr_nzcv(3);
        skipj = a.b_cond((Cc)(cond ^ 1));
    }

    if (!emit_op2(a, insn, imm, need_carry, pc)) return false;   // (already guarded above)

    bool uses_rn = !(opcode == 0xd || opcode == 0xf);         // MOV/MVN have no Rn
    if (uses_rn) {
        if (rn == 15) a.mov_imm32(0, pc + 8);                 // r15 reads as pc+8 (constant)
        else          a.ldr_w(0, R_ARM, off_reg(rn));
    }

    switch (opcode) {
    case 0x0: a.and_r(2, 0, 1, false); break;                 // AND
    case 0x1: a.eor_r(2, 0, 1, false); break;                 // EOR
    case 0x2: a.sub_r(2, 0, 1, false, S); break;              // SUB
    case 0x3: a.sub_r(2, 1, 0, false, S); break;              // RSB
    case 0x4: a.add_r(2, 0, 1, false, S); break;              // ADD
    case 0x5: a.ldr_w(3, R_ARM, off_cpsr()); a.msr_nzcv(3); a.adc(2, 0, 1, false, S); break; // ADC
    case 0x6: a.ldr_w(3, R_ARM, off_cpsr()); a.msr_nzcv(3); a.sbc(2, 0, 1, false, S); break; // SBC
    case 0x7: a.ldr_w(3, R_ARM, off_cpsr()); a.msr_nzcv(3); a.sbc(2, 1, 0, false, S); break; // RSC
    case 0x8: a.and_r(2, 0, 1, false); break;                 // TST
    case 0x9: a.eor_r(2, 0, 1, false); break;                 // TEQ
    case 0xa: a.sub_r(2, 0, 1, false, true); break;           // CMP
    case 0xb: a.add_r(2, 0, 1, false, true); break;           // CMN
    case 0xc: a.orr_r(2, 0, 1, false); break;                 // ORR
    case 0xd: a.mov_reg(2, 1, false); break;                  // MOV
    case 0xe: a.bic_r(2, 0, 1, false); break;                 // BIC
    case 0xf: a.mvn_reg(2, 1, false); break;                  // MVN
    }

    if (S) {
        if (logical) emit_logical_flags(a, need_carry);
        else {                                                // arithmetic: host NZCV = guest NZCV
            a.mrs_nzcv(5);
            a.ldr_w(6, R_ARM, off_cpsr());
            // Copyright (c) RISC OS Technologies 2026. All rights reserved.
            // BFXIL copies the low 28 guest bits without touching NZCV.
            a.w(0x33006cc5u); // BFXIL W5,W6,#0,#28
            a.str_w(5, R_ARM, off_cpsr());
        }
    }

    bool writes = !(opcode >= 0x8 && opcode <= 0xb);
    if (writes) a.str_w(2, R_ARM, off_reg(rd));
    if (S && cond == CC_AL) {
        live_nzcv_ = a.pos();
        nz_only_ = logical;
    }

    if (skipj != SIZE_MAX) {
        if (rd == 15) {
            const size_t done = a.b();
            a.patch_here(skipj);
            a.mov_imm32(0,pc+4); a.str_w(0,R_ARM,off_reg(15));
            a.patch_here(done);
        } else a.patch_here(skipj);
    }
    return true;
}

// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// Start reading the outgoing link while computing B or BL. X22 still
// names the current block. X9 and X10 are scratch for the entire branch.
// A slot is stable while executing generated code on the guest thread.
// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// An untrained link can safely share the retired-target body check.
// Every executable slot gets two non-null edges before publication.
// This dummy slot has no body and cannot become a predecessor.
static bool empty_slot_links()
{
    static const bool enabled=!getenv("A15_NO_EMPTY_SLOT");
    return enabled;
}
static bool early_link()
{
    static const bool enabled=!getenv("A15_NO_EARLY_LINK");
    return enabled;
}
static void read_link(A64& a)
{
    static_assert(offsetof(Block,next)==0 && offsetof(Block,next_pc)==8 &&
                  offsetof(Block,alternate_pc)==12);
    a.w(0xa9400000u | (10u<<10) | (22u<<5) | 9u); // LDP X9,X10,[X22]
}

void Jit::emit_branch(A64& a, uint32_t insn, uint32_t cond, uint32_t pc)
{
    // Sign-extend the scaled imm24 using unsigned arithmetic.
    const uint32_t off = (((insn & 0xffffffu) ^ 0x800000u) - 0x800000u) * 4u;
    const uint32_t target = pc + 8 + off;
    const bool link = (insn >> 24) & 1;
    // Both outcomes must pass through block accounting and link checks.
    // Only faults may branch straight to the uncharged epilogue.
    // Reuse flags only if no host instruction intervened. The immediate
    // moves below and the link-register load do not modify host flags.
    const bool reads_nz = cond == CC_EQ || cond == CC_NE || cond == CC_MI || cond == CC_PL;
    const bool forward = live_nzcv_ == a.pos() && (!nz_only_ || reads_nz);
    if (early_link()) read_link(a);
    a.mov_imm32(0, target);
    if (link || cond != CC_AL) a.mov_imm32(1, pc + 4);
    if (cond != CC_AL) {
        if (!forward) {
            a.ldr_w(3, R_ARM, off_cpsr());
            a.msr_nzcv(3);
        }
        a.csel(0, 0, 1, Cc(cond), false);
        if (link) {
            a.ldr_w(2, R_ARM, off_reg(14));
            a.csel(1, 1, 2, Cc(cond), false);
        }
    }
    if (link) a.str_w(1, R_ARM, off_reg(14));
    a.str_w(0, R_ARM, off_reg(15));
}

// Trampolines with plain (non-member) addresses the emitter can bake in via blr.
static uint32_t tramp_ld32(ARM* c, uint32_t va, uint32_t rp) { return c->jit_load32(va, rp); }
static uint32_t tramp_ld8 (ARM* c, uint32_t va, uint32_t rp) { return c->jit_load8(va, rp); }
static void     tramp_st32(ARM* c, uint32_t va, uint32_t v, uint32_t rp) { c->jit_store32(va, v, rp); }
static void     tramp_st8 (ARM* c, uint32_t va, uint32_t v, uint32_t rp) { c->jit_store8(va, v, rp); }
static void tramp_pair(ARM* cpu, uint32_t addr, uint32_t insn, uint32_t pc)
{
    cpu->jit_pair(addr,insn,pc);
}
// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// Both arguments are captured before bank switching, including a banked LR.
static void status_exit(ARM* c, uint32_t status, uint32_t target)
{
    // The next chain selects its permissions from the restored mode.
    c->set_cpsr_raw(status);
    c->set_reg(15,target);
}

// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// End the chain after TLB maintenance, a mode change or a system call.
// Execute through the CPU so faults, banked registers and the CP15 queue
// follow the same path as a single step. This exit accounts for the prefix.
static void system_exit(ARM* c, uint32_t insn, uint32_t pc)
{
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Retain both banks only across entry into the guest SWI vector.
    // Host services, TLB maintenance and other assists remain fences.
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // LDMIA sp,{r0-r13,pc}^ loads the outgoing bank before changing mode.
    // A checked RAM read cannot change the mapping. Keep the permission
    // banks separate and fall through for a cold, split or device frame.
    if (insn==0xe8ddbfffu && c->jit_priv()) {
        uint32_t frame[15];
        if (c->vector_ram(c->reg(13),frame,sizeof frame,true)) {
            for (int i=0;i<14;++i) c->set_reg(i,frame[i]);
            status_exit(c,c->spsr(),frame[14]);
            return;
        }
    }
    const auto stamp=c->jit_tlb_stamp(), fcse=c->jit_fcse();
    c->jit_assist(insn,pc);
    if (!c->jit_take_fault()) c->set_reg(15,pc+4);
    if (((insn>>24)&15)!=15 || !c->jit_guest_swi() ||
        stamp!=c->jit_tlb_stamp() || fcse!=c->jit_fcse())
        c->jit_forget_words();
}

static void tramp_assist(ARM* c, uint32_t insn, uint32_t pc) { c->jit_assist(insn, pc); }
// Copyright (c) RISC OS Technologies 2026. All rights reserved.
static uint32_t tramp_span(ARM *cpu,uint32_t load,uint32_t store,unsigned count)
{
    return cpu->jit_copy_span(load,store,count);
}
// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
// Match a fully decoded ARM word loop by data flow, independent of guest
// addresses and register allocation. Do not elide the final scalar trip.
// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
// Recognise a three-plane lookup and clamp loop. Match every instruction,
// including shifts, writeback and the exact flag producer, before batching.
static uint64_t table_row_fields(const uint32_t *w)
{
    auto rn=[&](unsigned i){return w[i]>>16&15;};
    auto rd=[&](unsigned i){return w[i]>>12&15;};
    const unsigned cr=rn(0),out=rn(1),y=rn(2),cb=rn(3),clip=rn(4),end=rn(5);
    const unsigned red=rn(6),gr=rn(10),gb=rn(11),blue=rn(15);
    const unsigned r=rd(0),l=rd(2),b=rd(3),tmp=rd(6);
    unsigned live=0;
    for(unsigned reg:{cr,out,y,cb,clip,end,red,gr,gb,blue,r,l,b,tmp}) live|=1u<<reg;
    if ((live&0x8000) || __builtin_popcount(live)!=14) return 0;
    auto op=[](unsigned bits,unsigned n,unsigned d,unsigned m) {
        return bits|(n<<16)|(d<<12)|m;
    };
    auto next=[&](unsigned p,unsigned v){return op(0xe5f00000,p,v,1);};
    auto table=[&](unsigned p,unsigned v,unsigned i){return op(0xe7900000,p,v,(2<<7)|i);};
    auto pixel=[&](unsigned v,unsigned i){return op(0xe7d00000,l,v,i);};
    auto store=[&](unsigned v,unsigned back){return op(0xe5400000,out,v,back);};
    if (w[0]!=next(cr,r) || w[1]!=op(0xe2800000,out,out,3) ||
        w[2]!=next(y,l) || w[3]!=next(cb,b) ||
        w[4]!=op(0xe0800000,clip,l,l) || w[5]!=op(0xe1500000,end,0,y) ||
        w[6]!=table(red,tmp,r) || w[7]!=op(0xe6bf0070,0,b,b) ||
        w[8]!=pixel(tmp,tmp) || w[9]!=store(tmp,6) ||
        w[10]!=table(gr,tmp,r) || w[11]!=table(gb,r,b) ||
        w[12]!=op(0xe0800000,r,r,tmp) || w[13]!=pixel(r,(16<<7)|(2<<5)|r) ||
        w[14]!=store(r,5) || w[15]!=table(blue,b,b) || w[16]!=pixel(l,b) ||
        w[17]!=store(l,4) || w[18]!=(0x1a000000u|((-20u)&0xffffffu))) return 0;
    uint64_t fields=0;
    for (unsigned reg:{gb,gr,blue,red,clip,end,out,cb,cr,y}) fields=(fields<<4)|reg;
    return fields;
}
static unsigned table_row_prefix(ARM *cpu,uint64_t fields,unsigned budget)
{
    return cpu->jit_table_row(fields,budget);
}

// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
// Decode a 3-byte source row with a loop-invariant pointer slot and
// post-indexed 4-byte destination. Require all seven roles to be distinct.
static unsigned triple_fields(const uint32_t *w)
{
    const unsigned slot=w[0]>>16&15, value=w[0]>>12&15;
    const unsigned addr=w[1]>>12&15, index=w[1]&15, red=w[2]>>12&15;
    const unsigned dst=w[10]>>16&15, end=w[11]&15;
    const unsigned regs=(1u<<slot)|(1u<<value)|(1u<<addr)|(1u<<index)|
                        (1u<<red)|(1u<<dst)|(1u<<end);
    if ((regs&0x8000) || __builtin_popcount(regs)!=7) return 0;
    auto form=[](unsigned op,unsigned n,unsigned d,unsigned arg) {
        return op | (n<<16) | (d<<12) | arg;
    };
    if (w[0]!=form(0xe5900000,slot,value,0) ||
        w[1]!=form(0xe0800000,value,addr,index) ||
        w[2]!=form(0xe7d00000,value,red,index) ||
        w[3]!=form(0xe2800000,index,index,3) ||
        w[4]!=form(0xe5d00000,addr,value,1) ||
        w[5]!=form(0xe5d00000,addr,addr,2) ||
        w[6]!=form(0xe1a00000,0,value,(8<<7)|value) ||
        w[7]!=form(0xe1800000,value,value,(16<<7)|red) ||
        w[8]!=form(0xe1800000,value,value,addr) ||
        w[9]!=form(0xe3800000,value,value,(4<<8)|255) ||
        w[10]!=form(0xe4800000,dst,value,4) ||
        w[11]!=form(0xe1500000,dst,0,end) ||
        w[12]!=(0x1a000000u|((-14u)&0xffffffu))) return 0;
    return 0x2000 | slot | (dst<<4) | (end<<8) | (index<<16);
}

static unsigned rgb_fields(const uint32_t *w)
{
    const unsigned src=w[0]>>16&15, value=w[0]>>12&15;
    const unsigned green=w[1]>>12&15, end=w[2]&15;
    const unsigned red=w[3]>>12&15, dst=w[8]>>16&15;
    const unsigned used=(1u<<src)|(1u<<value)|(1u<<green)|(1u<<end)|(1u<<red)|(1u<<dst);
    if ((used&0x8000) || __builtin_popcount(used)!=6) return 0;
    auto dp=[](unsigned op,unsigned n,unsigned d,unsigned operand){
        return op|(n<<16)|(d<<12)|operand;
    };
    if (w[0]!=dp(0xe4900000,src,value,4) ||          // post-increment load
        w[1]!=dp(0xe2000000,value,green,0xcff) ||    // green byte
        w[2]!=dp(0xe1500000,src,0,end) ||
        w[3]!=dp(0xe1a00000,0,red,(16<<7)|value) ||
        w[4]!=dp(0xe7e00050|(7<<16),0,value,(16<<7)|value) ||
        w[5]!=dp(0xe2000000,red,red,0x8ff) ||
        w[6]!=dp(0xe1800000,value,value,red) ||
        w[7]!=dp(0xe1800000,value,value,green) ||
        w[8]!=dp(0xe5a00000,dst,value,4) ||          // pre-increment store
        w[9]!=(0x1a000000u|((-11u)&0xffffffu))) return 0;
    return src|(dst<<4)|(end<<8);
}
// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// Two pixel loads, then two stores with high bytes forced to 0xff.
// The comparison is against the updated destination, before either store.
static unsigned opaque_fields(const uint32_t *w)
{
    const unsigned src=w[0]>>16&15, lo=w[0]>>12&15, dst=w[1]>>16&15;
    const unsigned end=w[2]&15, hi=w[4]>>12&15;
    const unsigned used=(1u<<src)|(1u<<lo)|(1u<<dst)|(1u<<end)|(1u<<hi);
    if ((used&0x8000) || __builtin_popcount(used)!=5) return 0;
    auto op=[](unsigned bits,unsigned n,unsigned d){ return bits|(n<<16)|(d<<12); };
    if (w[0]!=op(0xe5b00008,src,lo) || w[1]!=op(0xe2800008,dst,dst) ||
        w[2]!=op(0xe1500000|end,dst,0) || w[3]!=op(0xe38004ff,lo,lo) ||
        w[4]!=op(0xe5900004,src,hi) || w[5]!=op(0xe5000008,dst,lo) ||
        w[6]!=op(0xe38004ff,hi,hi) || w[7]!=op(0xe5000004,dst,hi) ||
        w[8]!=0x1afffff6) return 0;
    return 0x1000|src|(dst<<4)|(end<<8);
}
#if defined(__aarch64__)
// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
// Recognise a complete two-coordinate affine transform. No address or
// library identity is assumed. Require the same register assignments and
// evaluation order, including the reloads after intermediate stores.
static bool affine_block(const uint32_t *w)
{
    auto load=[](unsigned d,unsigned r,unsigned bytes=0u){
        return 0xedd00b00u | (r<<16) | (d<<12) | (bytes>>2);
    };
    auto store=[&](unsigned d,unsigned r){return load(d,r) ^ (1u<<20);};
    auto math=[](unsigned op,unsigned d,unsigned n,unsigned m){
        return 0xee400ba0u | (op<<20) | (n<<16) | (d<<12) | m;
    };
    constexpr unsigned mla=0,mul=2,add=3;
    const uint32_t ops[]={
        load(0,2),load(1,0,24),load(5,0,16),load(2,1),load(4,0,8),
        math(mul,1,0,1),load(3,0),math(mul,0,0,5),
        math(mla,1,2,4),math(mla,0,2,3),store(0,1),store(1,2),
        load(1,0,32),load(0,1),math(add,0,0,1),store(0,1),
        load(0,2),load(1,0,40),math(add,0,0,1),store(0,2),0xe12fff1eu
    };
    return std::equal(std::begin(ops),std::end(ops),w);
}

static unsigned affine_point(ARM *cpu)
{
#pragma clang fp contract(off)
    if(!(vfp.fpexc&(1u<<30)))return 0;
    using Cache=ARM::WordCache;
    auto &cache=cpu->jit_words();
    auto lookup=[&](unsigned r,unsigned last,bool store)->uintptr_t {
        const uint32_t va=cpu->reg(r);
        const auto &e=(store?cache.write:cache.read)[Cache::index(va,store)];
        uint64_t epoch=store?cache.write_epoch:cache.epoch;
        if((va&3) || va+last<va || ((va^(va+last))&e.mask) ||
           e.tag!=((epoch<<32)|(va&e.mask)))return 0;
        return e.bias+va;
    };
    const auto matrix=lookup(0,44,false),px=lookup(1,4,false),py=lookup(2,4,false);
    // Check host addresses too. Distinct guest mappings can alias the
    // same memory. Only then can the two temporary stores be eliminated.
    auto overlaps=[](uintptr_t point,uintptr_t start,uintptr_t size) {
        return point<start+size && start<point+sizeof(double);
    };
    if(!matrix || !px || !py || px!=lookup(1,4,true) || py!=lookup(2,4,true) ||
       overlaps(px,matrix,48) || overlaps(py,matrix,48) || overlaps(px,py,8))return 0;
    double a[6],x,y;
    std::memcpy(a,reinterpret_cast<const void*>(matrix),sizeof(a));
    std::memcpy(&x,reinterpret_cast<const void*>(px),8);
    std::memcpy(&y,reinterpret_cast<const void*>(py),8);
    uint64_t status;
    asm volatile("mrs %0, fpsr":"=r"(status),"+w"(x),"+w"(y)::"memory");
    double u=(y*a[2]+x*a[0])+a[4];
    double v=(y*a[3]+x*a[1])+a[5];
    asm volatile("msr fpsr, %0"::"r"(status),"w"(u),"w"(v):"memory");
    // Reject non-finite results before committing either output, leaving
    // NaN payload choices to the original scalar instructions.
    uint64_t ux,uy;
    std::memcpy(&ux,&u,8);std::memcpy(&uy,&v,8);
    if(((ux>>52)&2047)==2047 || ((uy>>52)&2047)==2047)return 0;
    std::memcpy(reinterpret_cast<void*>(px),&u,8);
    std::memcpy(reinterpret_cast<void*>(py),&v,8);
    const double bank[]={v,a[5],x,a[0],a[1],a[2]};
    std::memcpy(vfp.regs.d+16,bank,sizeof(bank));
    return 1;
}

// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
// Match a fixed-point image filter by ARM operations and register roles.
// The loop is independent of the library address and of the image format
// outside the four byte-wide accumulators. Check both branches as well.
static bool sample_loop(const uint32_t *w)
{
    auto dp=[](unsigned op,unsigned n,unsigned d,unsigned rhs) {
        return op | (n<<16) | (d<<12) | rhs;
    };
    auto load=[&](unsigned d,unsigned off){return dp(0xe5900000,9,d,off);};
    auto mla=[&](unsigned d,unsigned channel){return dp(0xe0200091,d,d,channel<<8);};
    auto channel=[&](unsigned shift){return dp(0xe7e0005e,7,8,shift<<7);};
    const uint32_t body[]={
        load(1,112),dp(0xe1a00000,0,10,3|(2<<7)),dp(0xe2400000,1,14,1),
        dp(0xe1500000,1,0,3),dp(0xe1a00000,0,1,2),dp(0xd1a00000,0,10,14|(2<<7)),
        load(14,116),dp(0xe1500000,2,0,14),dp(0xa2400000,14,1,1),
        load(14,128),dp(0xe0000090,14,0,14|(1<<8)),load(1,120),
        dp(0xe0800000,1,1,14|(2<<7)),dp(0xe7900000,1,14,10),
        dp(0xe3a00000,0,1,0x902),dp(0xe3a00000,0,10,0),
        dp(0xe0e00090,10,1,7|(8<<8)),channel(16),
        dp(0xe1a00020,0,1,1|(16<<7)),dp(0xe1800000,1,1,10|(16<<7)),
        mla(0,8),channel(8),mla(5,8),dp(0xe6ef0070,0,8,14),
        dp(0xe1a00020,0,14,14|(24<<7)),mla(4,8),mla(6,14),
        dp(0xe5100000,11,1,60),dp(0xe2800000,3,3,1),dp(0xe1500000,1,0,3),
        0xca000000u | ((0u-35)&0xffffffu)
    };
    return std::equal(std::begin(body),std::end(body),w+3);
}

static unsigned sample_pixels(ARM *cpu,unsigned budget)
{
    if(budget<68)return 0;
    auto &cache=cpu->jit_words();
    using Cache=ARM::WordCache;
    // Never trigger a translation, read a device, or probe outside the
    // active user/privileged cache. A miss has no architectural effects.
    auto read=[&](uint32_t addr,unsigned extra)->const uint8_t * {
        const auto &e=cache.read[Cache::index(addr,false)];
        if((addr&3) || addr+extra<addr || ((addr^(addr+extra))&e.mask) ||
           e.tag!=((uint64_t(cache.epoch)<<32)|(addr&e.mask)))return nullptr;
        return reinterpret_cast<const uint8_t *>(e.bias+addr);
    };
    auto word=[](const uint8_t *p){uint32_t v;std::memcpy(&v,p,4);return v;};
    const auto *desc=read(cpu->reg(9)+112,16);
    const auto *bound=read(cpu->reg(11)-60,0);
    if(!desc || !bound)return 0;
    const unsigned x=cpu->reg(3),y=cpu->reg(2),limit=word(bound);
    const unsigned width=word(desc),height=word(desc+4);
    if((x|y|width|height|limit)&0x80000000u || limit<=x || x>=width || y>=height)return 0;
    const unsigned n=std::min({budget/34,limit-x,width-x,32u});
    if(n<2)return 0;
    const unsigned source=word(desc+8)+4*(y*word(desc+16)+x);
    const auto *pixels=read(source,4*(n-1));
    const auto *weights=read(cpu->reg(12),4*(n-1));
    if(!pixels || !weights)return 0;
    const int64_t factor=int32_t(cpu->reg(7));
    uint32x4_t acc={cpu->reg(4),cpu->reg(5),cpu->reg(0),cpu->reg(6)};
    unsigned done=0,pixel=0;
    int64_t product=0;
    for(;done<n;++done) {
        const int32_t w=int32_t(word(weights+4*done));
        if(!w)break;
        pixel=word(pixels+4*done);
        product=w*factor+32768;
        const auto bytes=vreinterpret_u8_u32(vdup_n_u32(pixel));
        const auto channels=vmovl_u16(vget_low_u16(vmovl_u8(bytes)));
        acc=vmlaq_n_u32(acc,channels,uint32_t(uint64_t(product)>>16));
    }
    if(!done)return 0;
    cpu->set_reg(4,acc[0]);cpu->set_reg(5,acc[1]);cpu->set_reg(0,acc[2]);cpu->set_reg(6,acc[3]);
    cpu->set_reg(1,limit);cpu->set_reg(3,x+done);cpu->set_reg(8,pixel&255);
    cpu->set_reg(10,uint32_t(uint64_t(product)>>32));cpu->set_reg(14,pixel>>24);
    cpu->set_reg(12,cpu->reg(12)+4*done);
    // Both operands of CMP are nonnegative and the index cannot exceed
    // the limit. The header overwrites R8 only on the next iteration.
    cpu->set_cpsr_raw((cpu->cpsr()&0x0fffffffu)|PSR_C|(x+done==limit?PSR_Z:0u));
    if(x+done==limit)cpu->set_reg(15,cpu->reg(15)+34*4);
    return done;
}

#endif
static unsigned rgb_prefix(ARM* c,unsigned fields,unsigned budget)
{
    return c->jit_rgb_prefix(fields,budget);
}

static uint32_t tramp_copy(ARM *cpu,uint32_t load,uint32_t store,unsigned count,uint32_t pc)
{
    return cpu->jit_copy_run(load,store,count,pc)?0:1;
}
static void tramp_block_transfer(ARM* c, uint32_t insn, uint32_t pc) { c->jit_block_transfer(insn, pc); }

// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// x12 points at the active bank plus the displacement. The compare uses
// all 64 bits, including the current generation in the upper half.
static constexpr unsigned R_WORDS = 27;
// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// Compute the base of a checked read or write entry. This only selects
// a candidate; each caller still validates the full tag and permission.
static unsigned cache_bank(A64 &a, bool load, unsigned slot, unsigned va)
{
    using Cache = ARM::WordCache;
    constexpr auto delta = offsetof(Cache,write) - offsetof(Cache,read);
    static_assert(delta % 4096 == 0 && delta / 4096 < 4096);
    a.ubfm(slot,va,Cache::shift,Cache::shift + Cache::index_bits(!load) - 1);
    a.add_r(slot,R_WORDS,slot,true,false,SH_LSL,5);
    if (!load) {
        // ADD Xslot, Xslot, #pages, LSL #12
        a.w(0x91400000u | (unsigned(delta / 4096) << 10) | (slot << 5) | slot);
    }
    return offsetof(Cache,read);
}

static unsigned select_ram(A64 &a, bool load, unsigned va)
{
    using Cache = ARM::WordCache;
    static_assert(sizeof(Cache::Entry) == 32);
    static_assert(offsetof(Cache,read) + offsetof(Cache::Entry,mask) <= 16380);
    const unsigned base = cache_bank(a,load,12,va);
    a.ldr_w(13,R_WORDS,(load ? offsetof(Cache,epoch) : offsetof(Cache,write_epoch)));
    a.ldr_x(9,12,base + offsetof(Cache::Entry,tag));
    a.ldr_w(10,12,base + offsetof(Cache::Entry,mask));
    return base + offsetof(Cache::Entry,bias);
}

// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// One guest CPU. A consecutive unconditional exclusive load, immediate
// arithmetic and exclusive store cannot lose its reservation on plain RAM.
// Require both cached permissions and identical backing before doing work.
// Misses, executable words and devices retain the individual instructions.
static void exclusive_update(A64 &a,ARM &cpu,const uint32_t *w,unsigned state,
                             size_t first,std::vector<size_t> &exits)
{
    const unsigned addr=(w[0]>>16)&15, prev=(w[0]>>12)&15;
    const unsigned next=(w[1]>>12)&15, status=(w[2]>>12)&15;
    const bool byte=w[0]&(1u<<22), sub=(w[1]>>21&15)==2;
    if (addr==15 || prev==15 || next==15 || status==15 ||
        addr==next || addr==prev || addr==status || status==next || status==prev ||
        (w[0]&0xffb00fffu)!=0xe1900f9fu ||
        (w[1]>>16)!=((sub?0xe240u:0xe280u)|prev) || (w[1]&0xf00u) ||
        w[2]!=((byte?0xe1c00f90u:0xe1800f90u)|(addr<<16)|(status<<12)|next)) return;
    A64 p;
    p.ldr_w(1,R_ARM,state+4*addr);
    auto check=[&](bool load,unsigned target) {
        unsigned bias=select_ram(p,load,1);
        p.and_r(11,1,10,false);
        if(byte) { p.lsr_i(11,11,2); p.lsl_i(11,11,2); }
        p.orr_r(11,11,13,true,SH_LSL,32);
        p.cmp_r(9,11,true);
        auto miss=p.b_cond(CC_NE);
        p.ldr_x(target,12,bias);
        return miss;
    };
    auto r=check(true,4), s=check(false,5);
    p.cmp_r(4,5,true);
    auto mismatch=p.b_cond(CC_NE);
    p.add_r(4,4,1,true);
    if (byte) p.ldrb(2,4,0); else p.ldr_w(2,4,0);
    if (sub) p.sub_i(3,2,w[1]&255,false);
    else p.add_i(3,2,w[1]&255,false);
    if (byte) p.strb(3,4,0); else p.str_w(3,4,0);
    if(prev!=next) p.str_w(2,R_ARM,state+4*prev);
    p.str_w(3,R_ARM,state+4*next);
    p.str_w(WZR,R_ARM,state+4*status);
    p.str_w(1,R_ARM,cpu.jit_monitor_off());
    p.strb(WZR,R_ARM,cpu.jit_reserved_off());
    auto done=p.b();
    p.patch_to(done,p.pos()+a.pos()-first);
    p.patch_here(r); p.patch_here(s); p.patch_here(mismatch);
    for(auto &site:exits) if(site>=first) site+=p.pos();
    a.code.insert(a.code.begin()+first,p.code.begin(),p.code.end());
}

// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
// Emit integer SIMD operations only. No host FP rounding or status leaks.
// x14 holds the VFP bank. All exits below rejoin the normal assist on a
// disabled coprocessor, a cold mapping or an unsupported address.
static bool literal_vldr(uint32_t insn)
{
    // VLDR S/D, [PC, +/- imm8*4], pre-indexed without writeback.
    return (insn>>28)!=15 && (insn&0x0f3f0e00u)==0x0d1f0a00u;
}

// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
// Only side-effect-free integer NEON operations, except for cumulative
// saturation. No memory transfers, VFP control writes or floating point.
// Copyright (c) RISC OS Technologies 2026. All rights reserved.
static bool native_media()
{
    static const bool enabled=!getenv("A15_NO_NATIVE_MEDIA");
    return enabled;
}
enum class LaneOp { Other, Invert, AddSat, EqualZero, Widen, RoundNarrow, RoundShift };
static LaneOp lane_op(uint32_t op)
{
    const unsigned d=((op>>12)&15)|((op>>18)&16);
    const unsigned m=(op&15)|((op>>1)&16), n=((op>>16)&15)|((op>>3)&16);
    if ((op&0xffb00f10)==0xf3000010 && (!(op&64) || !((d|m|n)&1))) return LaneOp::AddSat;
    if ((op&0xffbf0f90)==0xf3b10100 && (!(op&64) || !((d|m)&1))) return LaneOp::EqualZero;
    if ((op&0xffb00f50)==0xf3800c00 && !(d&1)) return LaneOp::Widen;
    if ((op&0xffb00f50)==0xf3800400 && !((n|m)&1)) return LaneOp::RoundNarrow;
    if ((op&0xffbf0fd0)==0xf3980250 && !((d|m)&1)) return LaneOp::RoundShift;
    // VMVN Dd,Dm or Qd,Qm. Only the Q form restricts the register parity.
    if ((op&0xffbf0f90)==0xf3b00580 && (!(op&64) || !((d|m)&1)) &&
        native_media()) return LaneOp::Invert;
    return LaneOp::Other;
}

// V0-V7 and V16-V23 mirror the sixteen guest Q registers, leaving
// callee-saved V8-V15 untouched. An overlapping D write changes only its
// own half. Copy high sources before updating either half of the target.
static size_t emit_lane_run(A64& a,const uint32_t* words,unsigned count)
{
    a.mov_imm64(14,reinterpret_cast<uintptr_t>(&corev5te::vfp));
    a.ldr_w(9,14,offsetof(VFP,fpexc));a.ubfm(9,9,30,30);
    const auto disabled=a.cbz(9,false);
    unsigned loaded=0,dirty=0;
    bool saturation=false;
    auto host=[](unsigned q){return q<8?q:q+8;};
    auto read_q=[&](unsigned d){
        const unsigned q=d/2, v=host(q);
        if(!(loaded&(1u<<q)))a.w(0x3dc00000u|(q<<10)|(14<<5)|v);
        loaded|=1u<<q;
        return v;
    };
    auto read_d=[&](unsigned d,unsigned tmp){
        const unsigned v=read_q(d);
        if(!(d&1))return v;
        a.w(0x4e180400u|(v<<5)|tmp); // DUP Vtmp.2D,Vsrc.D[1]
        return tmp;
    };
    for(unsigned i=0;i<count;++i){
        const uint32_t op=words[i];
        const unsigned d=((op>>12)&15)|((op>>18)&16);
        const unsigned m=(op&15)|((op>>1)&16),n=((op>>16)&15)|((op>>3)&16);
        const LaneOp kind=lane_op(op);
        const bool q=op&64;
        const bool full=kind==LaneOp::Widen || kind==LaneOp::RoundShift ||
                        ((kind==LaneOp::EqualZero || kind==LaneOp::AddSat || kind==LaneOp::Invert) && q);
        const unsigned target=host(d/2),result=full?target:26;
        if(kind==LaneOp::AddSat){
            if(!saturation){
                a.w(0xd53b4420u); // MRS X0,FPSR
                a.w(0xd51b443fu); // MSR FPSR,XZR
                saturation=true;
            }
            const unsigned x=q?read_q(n):read_d(n,24);
            const unsigned y=q?read_q(m):read_d(m,25);
            a.w((q?0x6e200c00u:0x2e200c00u)|(y<<16)|(x<<5)|result);
        } else if(kind==LaneOp::Invert){
            const unsigned x=q?read_q(m):read_d(m,24);
            a.w((q?0x6e205800u:0x2e205800u)|(x<<5)|result);
        } else if(kind==LaneOp::EqualZero){
            const unsigned x=q?read_q(m):read_d(m,24);
            a.w((q?0x4e209800u:0x0e209800u)|(x<<5)|result);
        } else if(kind==LaneOp::Widen){
            const unsigned x=read_d(n,24),y=read_d(m,25);
            a.w(0x2e20c000u|(y<<16)|(x<<5)|result);
        } else if(kind==LaneOp::RoundNarrow){
            const unsigned x=read_q(n),y=read_q(m);
            a.w(0x2e204000u|(y<<16)|(x<<5)|result);
        } else if(kind==LaneOp::RoundShift){
            const unsigned x=read_q(m);
            a.w(0x6f182400u|(x<<5)|result);
        } else {
            // A decoder mismatch would silently corrupt guest vector state.
            std::abort();
        }
        if(!full){
            read_q(d);
            a.w((d&1?0x6e180400u:0x6e080400u)|(result<<5)|target);
        }
        loaded|=1u<<(d/2);dirty|=1u<<(d/2);
    }
    if(saturation){
        a.w(0xd53b4421u);a.w(0xd51b4420u); // capture QC and restore host FPSR
        a.ldr_w(2,14,offsetof(VFP,fpscr));a.orr_r(2,2,1,false);
        a.str_w(2,14,offsetof(VFP,fpscr));
    }
    while(dirty){
        const unsigned q=__builtin_ctz(dirty);
        a.w(0x3d800000u|(q<<10)|(14<<5)|host(q));dirty&=dirty-1;
    }
    const auto success=a.b();
    a.patch_here(disabled);
    return success;
}

static size_t vector_hit(A64 &a,uint32_t op,unsigned state,bool memory,uint32_t pc)
{
    const unsigned d=((op>>12)&15)|((op>>18)&16);
    const unsigned m=(op&15)|((op>>1)&16), n=((op>>16)&15)|((op>>3)&16);
    const unsigned rn=(op>>16)&15,rt=(op>>12)&15,rm=op&15;
    const bool neon=(op>>28)==15;
    const bool vmov=!neon && (op&0x0fe00f7f)==0x0e000a10 && rt!=15;
    const bool lane32=!neon && (op&0x0ff00f7f)==0x0e100b10 && rt!=15;
    const bool dup=!neon && (op&0x0ff10f7f)==0x0ee00b10 && rt!=15;
    const LaneOp kind=lane_op(op);
    const bool uqadd=kind==LaneOp::AddSat,eq=kind==LaneOp::EqualZero;
    const bool mul=kind==LaneOp::Widen,narrow=kind==LaneOp::RoundNarrow;
    const bool shift=kind==LaneOp::RoundShift;
    const bool invert=kind==LaneOp::Invert;
    // Double-precision VMLA, VMUL, VADD and VSUB only. Keep fused
    // instructions, single precision and negative multiply on the assist.
    const uint32_t dp=op&0x0fb00f50u;
    const bool arithmetic=!neon && native_media() &&
        (dp==0x0e000b00 || dp==0x0e200b00 || dp==0x0e300b00 || dp==0x0e300b40);
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Scalar conversions used by path coordinates, and VCMP/VCMPE.
    static const bool scalar=!getenv("A15_NO_SCALAR_FP") && native_media();
    const uint32_t unary=op&0x0fbf0e50u;
    const bool fp64=op&256;
    const bool from_int=scalar && !neon && unary==0x0eb80a40 && fp64;
    const bool precision=scalar && !neon && unary==0x0eb70a40 && (op&128);
    const bool compare=scalar && !neon && (unary==0x0eb40a40 ||
        (unary==0x0eb50a40 && !(op&0x2f)));
    const unsigned sd=2*rt+((op>>22)&1),sm=2*rm+((op>>5)&1);
    bool load=false,write=false,rgba=false;
    unsigned bytes=0,offset=0,delta=0,addreg=15;
    if(memory && rn!=15 && (op&0xff100000)==0xf4000000) {
        const unsigned type=(op>>8)&15;
        if(!(op&(1<<23))) {
            rgba=type==0 && !(op&0xc0);
            if(rgba || type==7 || type==10 || type==6 || type==2) {
                bytes=type==7?8:type==10?16:type==6?24:32;
                offset=d*8;
            }
        } else if((type&3)==0 && type<12) {
            bytes=1u<<(type>>2);
            offset=d*8+(((op>>5)&7)&~(bytes-1));
        }
        load=op&(1<<21);
        write=rm!=15;
        if(rm==13)delta=bytes;
        else addreg=rm;
    } else if(memory && !neon && (rn!=15 || literal_vldr(op)) && (op&0x0e000e00)==0x0c000a00 &&
              (op&0x0fe00000)!=0x0c400000) {
        const bool dp=op&256,up=op&(1<<23),pre=op&(1<<24);
        load=op&(1<<20);write=op&(1<<21);
        offset=dp?d*8:4*(2*rt+((op>>22)&1));
        const unsigned amount=(op&255)*4;
        if(pre && !write)bytes=dp?8:4;
        else if(!dp || !(op&1))bytes=amount;
        delta=up?(write||pre?amount:0):0u-amount;
    }
    // ARMv7 VLDM/VSTM can stream up to sixteen double registers.
    // Both ends must hit the same checked slice. The signed unscaled
    // host offsets stay in range because the bank is only 256 bytes.
    if(bytes>128 || offset+bytes>256)bytes=0;
    const bool flags = !neon && (op & 0x0fffffffu)==0x0ef1fa10u;
    if(!flags && !lane32 && !vmov && !dup && !uqadd && !eq && !mul && !narrow && !shift && !invert && !arithmetic && !from_int && !precision && !compare && !bytes)return SIZE_MAX;
    a.mov_imm64(14,reinterpret_cast<uintptr_t>(&corev5te::vfp));
    a.ldr_w(9,14,offsetof(VFP,fpexc));
    a.ubfm(9,9,30,30);
    const auto disabled=a.cbz(9,false);
    size_t miss=SIZE_MAX,cross=SIZE_MAX;
    static_assert(offsetof(VFP,regs)==0 && sizeof(VFPRegs)==256);
    if(flags) {
        a.ldr_w(1,14,offsetof(VFP,fpscr));
        a.ldr_w(2,R_ARM,state+64);
        a.ubfm(2,2,0,27);
        a.lsr_i(1,1,28);
        a.orr_r(2,2,1,false,SH_LSL,28);
        a.str_w(2,R_ARM,state+64);
    } else if(dup) {
        a.ldr_w(1,R_ARM,state+rt*4);
        a.w(0x4e010c20u); // DUP V0.16B,W1
        a.w(0x3d800000u|((n/2)<<10)|(14<<5));
    } else if(lane32) {
        a.ldr_w(1,14,8*n);a.str_w(1,R_ARM,state+rt*4);
    } else if(vmov) {
        const unsigned slot=4*(rn*2+((op>>7)&1));
        if(op&(1<<20)) {a.ldr_w(1,14,slot);a.str_w(1,R_ARM,state+rt*4);}
        else {a.ldr_w(1,R_ARM,state+rt*4);a.str_w(1,14,slot);}
    } else if(from_int) {
        // Every 32-bit integer is exactly representable as a double.
        a.ldr_w(1,14,4*sm);
        a.w(op&128 ? 0x1e620020u : 0x1e630020u); // SCVTF/UCVTF D0,W1
        a.w(0xfd000000u|(d<<10)|(14<<5));
    } else if(precision || compare) {
        // Read sources before writing an aliased S/D result. Restore host
        // exception state even for signalling NaNs and inexact narrowing.
        const unsigned src=compare ? (fp64?d:sd) : (fp64?m:sm);
        const uint32_t read=fp64?0xfd400000u:0xbd400000u;
        a.w(0xd53b4420u); // MRS X0,FPSR
        a.w(read|(src<<10)|(14<<5));
        if(compare) {
            if(rn==4)a.w(read|((fp64?m:sm)<<10)|(14<<5)|1);
            a.w((fp64?0x1e602000u:0x1e202000u)|(rn==4?0x10000u:8u));
            a.w(0xd53b4201u); // MRS X1,NZCV, including unordered
            a.ldr_w(2,14,offsetof(VFP,fpscr));
            a.ubfm(2,2,0,27);
            a.orr_r(2,2,1,false);
            a.str_w(2,14,offsetof(VFP,fpscr));
        } else {
            a.w(fp64?0x1e624000u:0x1e22c000u); // FCVT S0,D0 or D0,S0
            a.w((fp64?0xbd000000u:0xfd000000u)|((fp64?sd:d)<<10)|(14<<5));
        }
        a.w(0xd51b4420u); // MSR FPSR,X0
    } else if(arithmetic) {
        // Match the interpreter's double operations without changing the
        // host FPSR. Load all operands before an overlapping destination.
        a.w(0xd53b4420u); // MRS X0,FPSR
        a.w(0xfd400000u|(n<<10)|(14<<5));
        a.w(0xfd400001u|(m<<10)|(14<<5));
        if(dp==0x0e000b00) a.w(0xfd400002u|(d<<10)|(14<<5));
        if(dp==0x0e000b00 || dp==0x0e200b00) {
            a.w(0x1e610800u); // FMUL D0,D0,D1
            if(dp==0x0e000b00) a.w(0x1e602840u); // FADD D0,D2,D0
        } else a.w(dp==0x0e300b40?0x1e613800u:0x1e612800u);
        // Operand selection for a NaN payload can differ when a compiler
        // commutes a product or sum. Replay before writing any guest state.
        a.w(0x1e602000u); // FCMP D0,D0
        a.w(0xd51b4420u); // MSR FPSR,X0
        miss=a.b_cond(CC_VS);
        a.w(0xfd000000u|(d<<10)|(14<<5));
    } else if(invert) {
        const bool q=op&64;
        const unsigned step=q?2:1;
        a.w((q?0x3dc00000u:0xfd400000u)|((m/step)<<10)|(14<<5));
        a.w(q?0x6e205800u:0x2e205800u);
        a.w((q?0x3d800000u:0xfd000000u)|((d/step)<<10)|(14<<5));
    } else if(uqadd) {
        // Snapshot both inputs before storing an overlapping destination.
        // Transfer only cumulative saturation to the guest, restoring FPSR.
        const bool q=op&64;
        const unsigned step=q?2:1;
        const uint32_t read=q?0x3dc00000u:0xfd400000u;
        a.w(read|((n/step)<<10)|(14<<5));
        a.w(read|((m/step)<<10)|(14<<5)|1);
        a.w(0xd53b4420u); // MRS X0,FPSR
        a.w(0xd51b443fu); // MSR FPSR,XZR
        a.w(q?0x6e210c00u:0x2e210c00u); // UQADD V0,V0,V1
        a.w(0xd53b4421u); // MRS X1,FPSR
        a.w(0xd51b4420u); // MSR FPSR,X0
        a.ldr_w(2,14,offsetof(VFP,fpscr));
        a.orr_r(2,2,1,false);
        a.str_w(2,14,offsetof(VFP,fpscr));
        a.w((q?0x3d800000u:0xfd000000u)|((d/step)<<10)|(14<<5));
    } else if(eq || mul || narrow || shift) {
        const bool q=op&64;
        const bool full=shift || narrow || (eq && q);
        auto read=[&](unsigned r,unsigned v) {
            a.w((full?0x3dc00000u:0xfd400000u)|((r/(full?2:1))<<10)|(14<<5)|v);
        };
        read(mul||narrow?n:m,0);
        if(mul||narrow)read(m,1);
        // CMEQ .8B/.16B, UMULL .8H, RADDHN .8B or URSHR .8H,#8.
        // Both inputs must be read before a possibly overlapping write.
        a.w(eq?(q?0x4e209800u:0x0e209800u):mul?0x2e21c000u:narrow?0x2e214000u:0x6f182400u);
        const bool wide=mul || shift || (eq && q);
        a.w((wide?0x3d800000u:0xfd000000u)|((d/(wide?2:1))<<10)|(14<<5));
    } else {
        if (literal_vldr(op)) a.mov_imm32(0,pc+8);
        else a.ldr_w(0,R_ARM,state+rn*4);
        if(delta>4096)a.sub_i(1,0,0u-delta,false);
        else a.add_i(1,0,neon || write?0:delta,false);
        const unsigned bias=select_ram(a,load,1);
        a.and_r(11,1,10,false);
        if(bytes<4) {
            a.lsr_i(2,11,2);a.lsl_i(2,2,2);
            if(bytes==2){a.ubfm(11,11,0,0);a.orr_r(2,2,11,false);}
            a.mov_reg(11,2,false);
        }
        a.orr_r(11,11,13,true,SH_LSL,32);a.cmp_r(9,11,true);
        miss=a.b_cond(CC_NE);
        // Recheck the last word with the same mask, so a transfer
        // spanning a slice or touching another code word cannot hit.
        if(bytes>4) {
            a.add_i(11,1,bytes-4,false);
            a.and_r(11,11,10,false);a.orr_r(11,11,13,true,SH_LSL,32);
            a.cmp_r(9,11,true);cross=a.b_cond(CC_NE);
        }
        a.ldr_x(9,12,bias);a.add_r(9,9,1,true);
        const unsigned src=load?9:14,dst=load?14:9;
        if(rgba) {
            // VLD4/VST4.8 use four consecutive guest D registers. LD1/ST1
            // pack their low halves contiguously in the guest register bank.
            a.add_i(11,14,offset,true);
            a.w(load?0x0c400120u:0x0c402160u); // LD4 [x9] or LD1 [x11]
            a.w(load?0x0c002160u:0x0c000120u); // ST1 [x11] or ST4 [x9]
        } else for(unsigned i=0;i<bytes;) {
            const unsigned from=i+(load?0:offset),to=i+(load?offset:0);
            if(bytes-i>=16) {
                a.w(0x3cc00000u|(from<<12)|(src<<5));
                a.w(0x3c800000u|(to<<12)|(dst<<5));i+=16;
            } else if(bytes-i>=4) {a.ldr_w(2,src,from);a.str_w(2,dst,to);i+=4;}
            else if(bytes==2) {a.ldrh(2,src,from);a.strh(2,dst,to);i+=2;}
            else {a.ldrb(2,src,from);a.strb(2,dst,to);++i;}
        }
        if(write) {
            if(addreg!=15){a.ldr_w(2,R_ARM,state+addreg*4);a.add_r(0,0,2,false);}
            else if(delta>4096)a.sub_i(0,0,0u-delta,false);
            else a.add_i(0,0,delta,false);
            a.str_w(0,R_ARM,state+rn*4);
        }
    }
    const auto hit=a.b();
    a.patch_here(disabled);
    if(miss!=SIZE_MAX)a.patch_here(miss);
    if(cross!=SIZE_MAX)a.patch_here(cross);
    return hit;
}

// LDR/STR (word + byte), immediate or register-immediate-shift offset. The access
// uses a checked RAM hit or a helper. On abort the helper takes the data abort and
// sets jit_fault_, and the block exits via `exits`. Semantics mirror
// op_single_data_transfer in arm.cpp. w20 = writeback value, w21 = address (both
// callee-saved so they survive the helper call).
bool Jit::emit_ldr_str(A64& a, uint32_t insn, uint32_t cond, uint32_t pc, std::vector<size_t>& exits)
{
    bool reg_off = (insn >> 25) & 1;                 // I bit (1 = register offset, inverse of DP)
    bool P = (insn >> 24) & 1, U = (insn >> 23) & 1, B = (insn >> 22) & 1;
    bool W = (insn >> 21) & 1, L = (insn >> 20) & 1;
    int rn = (insn >> 16) & 0xf, rd = (insn >> 12) & 0xf;

    if (reg_off && ((insn >> 4) & 1)) return false;   // (register-specified shift: undefined here)
    bool rn_pc = (rn == 15);
    if (rn_pc && (!P || W)) return false;             // pc base with writeback -> fallback

    size_t skipj = SIZE_MAX;
    if (cond != CC_AL) {
        a.ldr_w(3, R_ARM, off_cpsr()); a.msr_nzcv(3);
        skipj = a.b_cond((Cc)(cond ^ 1));
    }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Fold immediate and shifted offsets into the address operation.
    // W21 always holds the zero-extended address. W20 survives helper
    // calls for indexed writeback. Keep RRX and ROR on the original path.
    static const bool scaled = !getenv("A15_NO_SCALED_ADDRESS");
    const bool zero_offset = !reg_off && !(insn & 0xfff);
    const unsigned shift=(insn>>5)&3, amount=(insn>>7)&31;
    if (scaled && (!reg_off || shift!=3)) {
        const unsigned dst=P && !W ? 21 : 20;
        if (rn_pc && !reg_off) {
            const uint32_t imm=insn&4095;
            a.mov_imm32(21,U ? pc+8+imm : pc+8-imm);
        } else if (zero_offset) {
            a.ldr_w(21,R_ARM,off_reg(rn));
            if (!P || W) a.mov_reg(20,21,false);
        } else {
            if (rn_pc) a.mov_imm32(21,pc+8);
            else a.ldr_w(21,R_ARM,off_reg(rn));
            if (!reg_off) {
                if (U) a.add_i(dst,21,insn&4095,false);
                else a.sub_i(dst,21,insn&4095,false);
            } else if (shift==1 && !amount) {
                // ARM LSR #32 contributes zero.
                if (dst!=21) a.mov_reg(dst,21,false);
            } else {
                const unsigned rm=insn&15;
                if (rm==15) a.mov_imm32(4,pc+8);
                else a.ldr_w(4,R_ARM,off_reg(rm));
                const unsigned count=shift==2 && !amount ? 31 : amount;
                if (U) a.add_r(dst,21,4,false,false,Sh(shift),count);
                else a.sub_r(dst,21,4,false,false,Sh(shift),count);
            }
            if (P && W) a.mov_reg(21,20,false);
        }
    } else {
        // base -> w0
        if (rn_pc) a.mov_imm32(0, pc + 8); else a.ldr_w(0, R_ARM, off_reg(rn));
        // offset -> w4
        if (!reg_off) {
            if (!zero_offset) a.mov_imm32(4, insn & 0xfff);
        } else {
            uint32_t rm = insn & 0xf, type = (insn >> 5) & 3, amt = (insn >> 7) & 0x1f;
            if (rm == 15) a.mov_imm32(4, pc + 8); else a.ldr_w(4, R_ARM, off_reg(rm));
            switch (type) {
            case 0: if (amt) a.lsl_i(4, 4, amt); break;                              // LSL
            case 1: if (amt) a.lsr_i(4, 4, amt); else a.movz(4, 0, 0, false); break; // LSR (#0 => #32 => 0)
            case 2: a.asr_i(4, 4, amt ? amt : 31); break;                            // ASR (#0 => #32)
            default:                                                                 // ROR / RRX
                if (amt) a.ror_i(4, 4, amt);
                else { a.ldr_w(5, R_ARM, off_cpsr()); a.ubfm(5, 5, 29, 29); a.lsl_i(5, 5, 31); a.lsr_i(4, 4, 1); a.orr_r(4, 4, 5, false); }
                break;
            }
        }
        // wb = base +/- off (w20); addr = P ? wb : base (w21)
        if (zero_offset) {
            if (!P || W) a.mov_reg(20, 0, false);
            a.mov_reg(21, 0, false);
        } else {
            if (U) a.add_r(20, 0, 4, false); else a.sub_r(20, 0, 4, false);
            a.mov_reg(21, P ? 20 : 0, false);
        }
    }

    // Match a checked RAM slice or one word on a mixed code/data page.
    // Use the helper for unaligned addresses and all special mappings.
    static const bool inline_ram = !getenv("CoreV5TE_NO_INLINE_RAM") &&
        !getenv("CoreV5TE_NO_SCALAR_CACHE") && !getenv("CoreV5TE_WWATCH");
    size_t hit = SIZE_MAX, exact = SIZE_MAX;
    if (inline_ram && zero_offset && P && !W && !B && !rn_pc && rd != 15) {
        using Cache = ARM::WordCache;
        a.ldr_x(9,R_WORDS,(L ? offsetof(Cache,last_read) : offsetof(Cache,last_write)));
        a.cmp_r(9,21,true);
        const auto miss = a.b_cond(CC_NE);
        a.ldr_x(9,R_WORDS,(L ? offsetof(Cache,read_ptr) : offsetof(Cache,write_ptr)));
        if (L) a.ldr_w(0,9,0);
        else {
            a.ldr_w(2,R_ARM,off_reg(rd));
            a.str_w(2,9,0);
        }
        exact = a.b();
        a.patch_here(miss);
    }
    if (inline_ram) {
        const unsigned bias = select_ram(a,L,21);
        a.and_r(10, 10, 21, false);
        // Ignore the byte lane only for the tag comparison. Keep the
        // full address in x21 for the actual byte transfer.
        if (B) { a.lsr_i(10, 10, 2); a.lsl_i(10, 10, 2); }
        a.orr_r(10,10,13,true,SH_LSL,32);
        a.cmp_r(9, 10, true);
        const auto miss = a.b_cond(CC_NE);
        a.ldr_x(9,12,bias);
        if (!scaled) a.add_r(9, 9, 21, true);
        if (L) {
            if (scaled) a.w(B ? 0x38756920u : 0xb8756920u); // LDRB/LDR W0,[X9,X21]
            else if (B) a.ldrb(0, 9, 0); else a.ldr_w(0, 9, 0);
        } else {
            if (rd == 15) a.mov_imm32(2, pc + (arch_v7_ ? 8u : 12u));
            else a.ldr_w(2, R_ARM, off_reg(rd));
            if (scaled) a.w(B ? 0x38356922u : 0xb8356922u); // STRB/STR W2,[X9,X21]
            else if (B) a.strb(2, 9, 0); else a.str_w(2, 9, 0);
        }
        hit = a.b();
        a.patch_here(miss);
    }
    const auto guard_chain = [&]() {
        if (!inline_ram) { a.mov_imm32(24, 1); return; }
        a.ldr_w(10, R_WORDS, offsetof(ARM::WordCache, barrier));
        a.orr_r(24, 24, 10, false);
    };
    if (L) {
        a.mov_reg(0, 19, true);                        // x0 = ARM*
        a.mov_reg(1, 21, false);  // helper applies guest alignment rules
        a.mov_imm32(2, pc + 8);
        a.mov_imm64(9, (uint64_t)(B ? (void*) &tramp_ld8 : (void*) &tramp_ld32));
        a.blr(9);                                      // w0 = value, sets jit_fault_
        a.ldr_w(10, R_ARM, off_fault());
        exits.push_back(a.cbnz(10, false));            // abort -> exit block
        guard_chain();
        if (exact != SIZE_MAX) a.patch_here(exact);
        if (hit != SIZE_MAX) a.patch_here(hit);
        if (!P || W) a.str_w(20, R_ARM, off_reg(rn));  // base writeback (before dest: load wins if rn==rd)
        a.str_w(0, R_ARM, off_reg(rd));
    } else {
        // The architecturally visible PC is instruction+12 on ARMv5TE but
        // instruction+8 on ARMv7.  r_[15] cannot be used here: compiled
        // blocks advance it only at their exit, so it can still contain the
        // block's entry PC.  Match ARM::op_single_data_transfer exactly.
        if (rd == 15) a.mov_imm32(2, pc + (arch_v7_ ? 8u : 12u));
        else          a.ldr_w(2, R_ARM, off_reg(rd));
        a.mov_reg(0, 19, true);
        a.mov_reg(1, 21, false);  // helper applies guest alignment rules
        a.mov_imm32(3, pc + 8);
        a.mov_imm64(9, (uint64_t)(B ? (void*) &tramp_st8 : (void*) &tramp_st32));
        a.blr(9);
        a.ldr_w(10, R_ARM, off_fault());
        exits.push_back(a.cbnz(10, false));
        guard_chain();
        if (exact != SIZE_MAX) a.patch_here(exact);
        if (hit != SIZE_MAX) a.patch_here(hit);
        if (!P || W) a.str_w(20, R_ARM, off_reg(rn));
    }

    if (skipj != SIZE_MAX) {
        if (L && rd == 15) {
            const size_t done = a.b();
            a.patch_here(skipj);
            a.mov_imm32(0,pc+4); a.str_w(0,R_ARM,off_reg(15));
            a.patch_here(done);
        } else a.patch_here(skipj);
    }
    return true;
}

// LDM/STM can transfer a checked RAM slice inline, including sparse
// register lists. A miss uses the fault-aware block helper. Writeback
// happens only after all accesses.
//
// Compiled here: S==0 (no user-bank / no CPSR-restore-on-return - both need the
// mode-switch machinery, not worth inlining yet), rn!=15 (deprecated/rare as a
// base), list!=0 (UNPREDICTABLE otherwise). A PC load ends the block, with an
// explicit fallthrough PC when a predicated return is not taken.
// Everything excluded here falls back to the interpreter, so it stays correct.
bool Jit::emit_ldm_stm(A64& a, uint32_t insn, uint32_t cond, uint32_t pc, std::vector<size_t>& exits, bool& ends)
{
    bool S = (insn >> 22) & 1, L = (insn >> 20) & 1;
    int rn = (insn >> 16) & 0xf;
    uint32_t list = insn & 0xffff;
    int n = __builtin_popcount(list);

    if (n == 0 || S || rn == 15) return false;
    // A checked slice cannot fault part way through. On a miss the
    // helper delays a loaded base until all words have succeeded. Leave
    // unpredictable writeback with base in list to the interpreter.
    if (L && (list & (1u << rn)) && (!arch_v7_ || (insn & (1u<<21)))) return false;
    bool has_pc_load = L && (list & 0x8000);

    size_t skipj = SIZE_MAX;
    if (cond != CC_AL) {
        a.ldr_w(3, R_ARM, off_cpsr()); a.msr_nzcv(3);
        skipj = a.b_cond((Cc)(cond ^ 1));
    }
    // The whole register list must fit in one checked RAM slice.
    // Both ends must hit the same aligned slice. A single-word entry
    // (including a mixed code/data page) can never satisfy both tests.
    static const bool inline_bulk = !getenv("CoreV5TE_NO_BULK_TRANSFER") &&
        !getenv("CoreV5TE_NO_INLINE_RAM") && !getenv("CoreV5TE_NO_SCALAR_CACHE") &&
        !getenv("CoreV5TE_WWATCH");
    const bool up = insn & (1u<<23), pre = insn & (1u<<24), wb = insn & (1u<<21);
    size_t hit = SIZE_MAX;
    if (arch_v7_ && inline_bulk && n >= 2 &&
        (!wb || !(list & (1u << rn)))) {
        a.ldr_w(0,R_ARM,off_reg(rn));
        if (up) a.add_i(1,0,pre ? 4 : 0,false);
        else a.sub_i(1,0,n*4-(pre ? 0 : 4),false);
        const unsigned bias = select_ram(a,L,1);
        a.and_r(11,1,10,false);
        a.orr_r(11,11,13,true,SH_LSL,32);
        a.cmp_r(9,11,true);
        const auto miss = a.b_cond(CC_NE);
        a.add_i(11,1,(n-1)*4,false);
        a.and_r(11,11,10,false);
        a.orr_r(11,11,13,true,SH_LSL,32);
        a.cmp_r(9,11,true);
        const auto cross = a.b_cond(CC_NE);
        a.ldr_x(9,12,bias);
        a.add_r(9,9,1,true);
        // Group consecutive registers. Pair copies may start at a
        // four-byte offset, so use the unscaled form for unaligned pairs.
        // Copyright (c) RISC OS Technologies 2026. All rights reserved.
        // APCS saves PC after the other registers. Never pair it with LR
        // on stores: the register file PC may still name the block entry.
        for (unsigned regs=L ? list : (list & 0x7fff), offset=0; regs;) {
            const unsigned r = __builtin_ctz(regs);
            // Consecutive guest registers are contiguous words in the CPU.
            // Q0/Q1 are caller-saved scratch, never guest vector state.
            if (((regs>>r)&15)==15 && off_reg(r)+16<256) {
                const unsigned src=L?9:R_ARM, dst=L?R_ARM:9;
                const unsigned from=L?offset:off_reg(r), to=L?off_reg(r):offset;
                const bool pair=((regs>>r)&255)==255;
                a.w(0x3cc00000u | (from<<12) | (src<<5)); // LDUR Q0
                if(pair) a.w(0x3cc00001u | ((from+16)<<12) | (src<<5));
                a.w(0x3c800000u | (to<<12) | (dst<<5)); // STUR Q0
                if(pair) a.w(0x3c800001u | ((to+16)<<12) | (dst<<5));
                regs &= ~((pair?255u:15u)<<r);
                offset += pair?32:16;
                continue;
            }
            regs &= regs-1;
            if (regs & (1u << (r+1))) {
                regs &= regs-1;
                const unsigned file = off_reg(r);
                const unsigned src = L ? 9 : R_ARM, dst = L ? R_ARM : 9;
                const unsigned from = L ? offset : file, to = L ? file : offset;
                if (from & 7) a.w(0xf8400000u | (from<<12) | (src<<5) | 11); // LDUR
                else a.ldr_x(11,src,from);
                if (to & 7) a.w(0xf8000000u | (to<<12) | (dst<<5) | 11); // STUR
                else a.str_x(11,dst,to);
                offset += 8;
            } else {
                a.ldr_w(11,L ? 9 : R_ARM,L ? offset : off_reg(r));
                a.str_w(11,L ? R_ARM : 9,L ? off_reg(r) : offset);
                offset += 4;
            }
        }
        if (!L && (list & 0x8000)) {
            a.mov_imm32(11,pc+8);
            a.str_w(11,9,(n-1)*4);
        }
        if (wb) {
            if (up) a.add_i(0,0,n*4,false);
            else a.sub_i(0,0,n*4,false);
            a.str_w(0,R_ARM,off_reg(rn));
        }
        hit = a.b();
        a.patch_here(miss);
        a.patch_here(cross);
    }
    a.mov_reg(0, R_ARM, true);
    a.mov_imm32(1, insn);
    a.mov_imm32(2, pc);
    a.mov_imm32(24, 1);
    a.mov_imm64(9, (uint64_t)&tramp_block_transfer);
    a.blr(9);
    a.ldr_w(10, R_ARM, off_fault());
    exits.push_back(a.cbnz(10, false));

    if (hit != SIZE_MAX) a.patch_here(hit);
    if (skipj != SIZE_MAX) {
        if (has_pc_load) {
            const size_t done = a.b();
            a.patch_here(skipj);
            a.mov_imm32(0,pc+4); a.str_w(0,R_ARM,off_reg(15));
            a.patch_here(done);
        } else a.patch_here(skipj);
    }
    ends = has_pc_load;
    return true;
}

bool Jit::emit_insn(A64& a, uint32_t insn, uint32_t pc, std::vector<size_t>& exits, bool& ends)
{
    uint32_t cond = insn >> 28;                               // 0..14 here (0xf filtered by caller)
    uint32_t op = (insn >> 25) & 7;

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // QADD/QSUB/QDADD/QDSUB. Signed overflow reverses the sign of the
    // wrapped result. Use that sign to select the endpoint and set sticky
    // Q without changing guest NZCV or touching the host SIMD status.
    static const bool saturate=!getenv("A15_NO_SAT_MATH");
    if (saturate && arch_v7_ && !jit_dbg() && (insn&0x0f900ff0u)==0x01000050u) {
        const unsigned rm=insn&15, rn=(insn>>16)&15, rd=(insn>>12)&15;
        if (rm==15 || rn==15 || rd==15) return false;
        size_t skip=SIZE_MAX;
        if (cond!=CC_AL) {
            a.ldr_w(3,R_ARM,off_cpsr());
            a.msr_nzcv(3);
            skip=a.b_cond(Cc(cond^1));
        }
        a.ldr_w(0,R_ARM,off_reg(rm));
        a.ldr_w(1,R_ARM,off_reg(rn));
        auto clamp=[&](unsigned reg) {
            const auto fit=a.b_cond(CC_VC);
            a.mov_imm32(2,0x80000000u);
            a.eor_r(reg,2,reg,false,SH_ASR,31);
            a.ldr_w(3,R_ARM,off_cpsr());
            a.orr_r(3,3,2,false,SH_LSR,4);
            a.str_w(3,R_ARM,off_cpsr());
            a.patch_here(fit);
        };
        // Saturate the doubled second operand independently, even when
        // the final addition or subtraction brings it back into range.
        if (insn&(1u<<22)) { a.add_r(1,1,1,false,true); clamp(1); }
        if (insn&(1u<<21)) a.sub_r(0,0,1,false,true);
        else a.add_r(0,0,1,false,true);
        clamp(0);
        a.str_w(0,R_ARM,off_reg(rd));
        if (skip!=SIZE_MAX) a.patch_here(skip);
        return true;
    }

    // The immediate-offset form has no writeback. Check both words
    // before allowing a single host access. Misalignment and crossing
    // a slice always go through the fault-aware pair helper.
    static const bool pairs = !getenv("CoreV5TE_NO_INLINE_RAM") &&
        !getenv("CoreV5TE_NO_SCALAR_CACHE") && !getenv("CoreV5TE_WWATCH");
    if (pairs && arch_v7_ && !jit_dbg() && (insn & 0xff7000d0u) == 0xe14000d0u) {
        const unsigned rn = (insn>>16)&15, rt = (insn>>12)&15;
        if (rn == 15 || (rt & 1) || rt >= 14) return false;
        const unsigned imm = ((insn>>4)&0xf0) | (insn&15);
        const bool load = !(insn & 32);
        a.ldr_w(1,R_ARM,off_reg(rn));
        if (imm) {
            if (insn & (1u<<23)) a.add_i(1,1,imm,false);
            else a.sub_i(1,1,imm,false);
        }
        const unsigned bias = select_ram(a,load,1);
        a.and_r(11,1,10,false);
        a.orr_r(11,11,13,true,SH_LSL,32);
        a.cmp_r(9,11,true);
        const auto miss = a.b_cond(CC_NE);
        a.add_i(11,1,4,false);
        a.and_r(11,11,10,false);
        a.orr_r(11,11,13,true,SH_LSL,32);
        a.cmp_r(9,11,true);
        const auto cross = a.b_cond(CC_NE);
        a.ldr_x(9,12,bias);
        a.add_r(9,9,1,true);
        a.add_i(10,R_ARM,off_reg(rt),true);
        a.ldr_x(11,load ? 9 : 10,0);
        a.str_x(11,load ? 10 : 9,0);
        const auto done = a.b();
        a.patch_here(miss);
        a.patch_here(cross);
        a.mov_reg(0,R_ARM,true);
        a.mov_imm32(2,insn);
        a.mov_imm32(3,pc);
        a.mov_imm32(24,1);
        a.mov_imm64(9,(uint64_t)&tramp_pair);
        a.blr(9);
        a.ldr_w(10,R_ARM,off_fault());
        exits.push_back(a.cbnz(10,false));
        a.patch_here(done);
        return true;
    }
    // Conditional CLZ and byte/halfword extensions reuse their AL emitters.
    // The original CPSR survives both the skipped and the executed path.
    if (arch_v7_ && cond<CC_AL && !(jit_dbg()&1) &&
        ((insn&0x0fff0ff0u)==0x016f0f10u || (insn&0x0fa003f0u)==0x06a00070u)) {
        if ((insn&15)==15 || ((insn>>12)&15)==15) return false;
        a.ldr_w(3,R_ARM,off_cpsr());
        a.msr_nzcv(3);
        const auto skip=a.b_cond(Cc(cond^1));
        if (!emit_insn(a,(insn&0x0fffffffu)|0xe0000000u,pc,exits,ends)) return false;
        a.patch_here(skip);
        return true;
    }
    // ARMv7 bit manipulation with a direct one-instruction host equivalent.
    if (arch_v7_ && cond == CC_AL && !(jit_dbg() & 1)) {
        const unsigned dst = (insn>>12)&15, src = insn&15;
        uint32_t host = 0;
        switch (insn & 0xffff0ff0u) {
        case 0xe6ff0f30: host = 0x5ac00000; break; // RBIT
        case 0xe6bf0fb0: host = 0x5ac00400; break; // REV16
        case 0xe6bf0f30: host = 0x5ac00800; break; // REV
        case 0xe16f0f10: host = 0x5ac01000; break; // CLZ
        }
        if (host && dst != 15 && src != 15) {
            a.ldr_w(0,R_ARM,off_reg(src));
            a.w(host);
            a.str_w(0,R_ARM,off_reg(dst));
            return true;
        }
    }
    // A32 long multiplies with no flag update. Capture all inputs before
    // committing either half so overlapping operands remain well-defined.
    if (arch_v7_ && (insn & 0xff9000f0u)==0xe0800090u && !(jit_dbg() & 1)) {
        unsigned hi=(insn>>16)&15, lo=(insn>>12)&15, rs=(insn>>8)&15, rm=insn&15;
        if (hi==lo || hi==15 || lo==15 || rs==15 || rm==15) return false;
        a.ldr_w(0,R_ARM,off_reg(rm));
        a.ldr_w(1,R_ARM,off_reg(rs));
        if (insn & (1u<<22)) a.smull(2,0,1);
        else a.umull(2,0,1);
        if (insn & (1u<<21)) {
            a.ldr_w(3,R_ARM,off_reg(lo));
            a.ldr_w(4,R_ARM,off_reg(hi));
            a.orr_r(3,3,4,true,SH_LSL,32);
            a.add_r(2,2,3,true);
        }
        a.str_w(2,R_ARM,off_reg(lo));
        a.w(0xd360fc43u); // LSR X3,X2,#32
        a.str_w(3,R_ARM,off_reg(hi));
        return true;
    }
    // WebKit channel extraction: extend a rotated byte/halfword and
    // optionally accumulate, or extract a signed/unsigned bit field.
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    const bool field_op = (insn & 0x0fe00070u)==0x07c00010u ||
                          (insn & 0x0fa00070u)==0x07a00050u;
    if (arch_v7_ && !(jit_dbg() & 1) && op == 3 &&
        (cond == CC_AL || (cond < CC_AL && field_op))) {
        const unsigned rd=(insn>>12)&15, rm=insn&15, rn=(insn>>16)&15;
        static const bool media = !getenv("A15_NO_MEDIA_JIT");
        const unsigned shift = (insn >> 7) & 31;
        const unsigned field = (insn >> 16) & 31;
        // Skip the complete operation on a failed predicate. Check field
        // widths and PC restrictions before emitting the conditional branch.
        auto guard_field = [&]() -> size_t {
            if (cond == CC_AL) return SIZE_MAX;
            a.ldr_w(3,R_ARM,off_cpsr());
            a.msr_nzcv(3);
            return a.b_cond(Cc(cond^1));
        };
        static const bool predicated = !getenv("A15_NO_COND_FIELDS");
        if (cond!=CC_AL && !predicated) return false;
        // Copyright (c) RISC OS Technologies 2026. All rights reserved.
        // PKHBT / PKHTB. Compute shifted halves before writing an alias.
        if(media && rn!=15 && rm!=15 && rd!=15 && (insn&0x0ff00030u)==0x06800010u) {
            const bool top=insn&64;
            a.ldr_w(0,R_ARM,off_reg(rn));
            a.ldr_w(1,R_ARM,off_reg(rm));
            a.orr_r(1,31,1,false,top?SH_ASR:SH_LSL,top&&!shift?31:shift);
            // BFXIL Wdst, Wsrc, #0, #16
            a.w(0x33000000u|(15u<<10)|(top?32u:1u));
            a.str_w(top?0:1,R_ARM,off_reg(rd));
            return true;
        }
        if (media && rd != 15 && (insn & 0x0fe00070u) == 0x07c00010u && field >= shift) {
            // BFI/BFC. Capture the source before replacing any destination bits.
            const auto skip=guard_field();
            a.ldr_w(0,R_ARM,off_reg(rd));
            if (rm != 15) a.ldr_w(1,R_ARM,off_reg(rm));
            const unsigned src = rm == 15 ? 31 : 1;
            a.w(0x33000000u | (((32-shift)&31)<<16) | ((field-shift)<<10) | (src<<5));
            a.str_w(0,R_ARM,off_reg(rd));
            if (skip!=SIZE_MAX) a.patch_here(skip);
            return true;
        }
        if (rd!=15 && rm!=15 && (insn & 0x0fa00070u)==0x07a00050u) {
            const unsigned first=(insn>>7)&31, last=first+((insn>>16)&31);
            if (last>31) return false;
            const auto skip=guard_field();
            a.ldr_w(0,R_ARM,off_reg(rm));
            if (insn & (1u<<22)) a.ubfm(0,0,first,last);
            else a.sbfm(0,0,first,last);
            a.str_w(0,R_ARM,off_reg(rd));
            if (skip!=SIZE_MAX) a.patch_here(skip);
            return true;
        }
        if (cond!=CC_AL) return false;
        if (media && rd != 15 && rm != 15 && (insn & 0x0fa00030u) == 0x06a00010u) {
            // SSAT / USAT both interpret the shifted input as signed.
            const uint32_t upper = (1u << field) - 1;
            a.ldr_w(0,R_ARM,off_reg(rm));
            if (insn & 64) a.asr_i(0,0,shift ? shift : 31);
            else if (shift) a.lsl_i(0,0,shift);
            a.mov_imm32(1,(insn & (1u<<22)) ? 0 : ~upper);
            a.mov_imm32(2,upper);
            a.cmp_r(0,1,false);
            a.csel(3,1,0,CC_LT,false);
            a.cmp_r(3,2,false);
            a.csel(3,2,3,CC_GT,false);
            a.str_w(3,R_ARM,off_reg(rd));
            // Set sticky Q on clipping, preserving NZCV and prior saturation.
            a.ldr_w(4,R_ARM,off_cpsr());
            a.mov_imm32(5,PSR_Q);
            a.cmp_r(3,0,false);
            a.csel(5,5,31,CC_NE,false);
            a.orr_r(4,4,5,false);
            a.str_w(4,R_ARM,off_cpsr());
            return true;
        }
        if (rd!=15 && rm!=15 && (insn & 0x0fa003f0u)==0x06a00070u) {
            const unsigned rotate=((insn>>10)&3)*8;
            const unsigned top=(insn & (1u<<20)) ? 15 : 7;
            a.ldr_w(0,R_ARM,off_reg(rm));
            if (rotate) a.ror_i(0,0,rotate);
            if (insn & (1u<<22)) a.ubfm(0,0,0,top);
            else a.sbfm(0,0,0,top);
            if (rn!=15) {
                a.ldr_w(1,R_ARM,off_reg(rn));
                a.add_r(0,0,1,false);
            }
            a.str_w(0,R_ARM,off_reg(rd));
            return true;
        }
    }
    // ARMv7 wide constants. Leave PC forms to the interpreter.
    if (arch_v7_ && cond != CC_NV && (insn & 0x0fb00000u) == 0x03000000u) {
        const unsigned rd = (insn >> 12) & 15;
        if (rd == 15 || (jit_dbg() & 1)) return false;
        size_t skipped=SIZE_MAX;
        if (cond != CC_AL) {
            a.ldr_w(3,R_ARM,off_cpsr()); a.msr_nzcv(3);
            skipped=a.b_cond((Cc)(cond^1));
        }
        const unsigned imm = ((insn >> 4) & 0xf000) | (insn & 0xfff);
        if (insn & (1u << 22)) {
            a.ldr_w(0, R_ARM, off_reg(rd));
            a.movk(0, imm, 1, false);
        } else a.movz(0, imm, 0, false);
        a.str_w(0, R_ARM, off_reg(rd));
        if (skipped != SIZE_MAX) a.patch_here(skipped);
        return true;
    }
    // BX / BLX register. Capture Rm before writing LR, including BLX LR.
    // A Thumb destination changes mode immediately, even at a budget exit,
    // and must return to the dispatcher instead of following an ARM link.
    if (arch_v7_ && (insn & 0x0fffffd0u) == 0x012fff10u) {
        const unsigned rm = insn & 15;
        if (rm == 15 || (jit_dbg() & 2)) return false;
        size_t skip=SIZE_MAX;
        if (cond!=CC_AL) {
            a.mov_imm32(0,pc+4);
            a.str_w(0,R_ARM,off_reg(15));
            a.ldr_w(3,R_ARM,off_cpsr());
            a.msr_nzcv(3);
            skip=a.b_cond(Cc(cond^1));
        }
        a.ldr_w(0, R_ARM, off_reg(rm));
        if (insn & 0x20) {
            a.mov_imm32(1, pc + 4);
            a.str_w(1, R_ARM, off_reg(14));
        }
        a.ubfm(1, 0, 0, 0);
        a.bic_r(0, 0, 1, false);
        a.str_w(0, R_ARM, off_reg(15));
        const auto arm_target = a.cbz(1, false);
        a.ldr_w(2, R_ARM, off_cpsr());
        a.orr_r(2, 2, 1, false, SH_LSL, 5);
        a.str_w(2, R_ARM, off_cpsr());
        a.mov_imm32(24, 1);
        a.patch_here(arm_target);
        if (skip!=SIZE_MAX) a.patch_here(skip);
        ends = true;
        return true;
    }
    if (op == 0b101) {                                               // B / BL
        if (jit_dbg() & 2) return false;
        emit_branch(a, insn, cond, pc); ends = true; return true;
    }
    if (op == 0b010) {                                               // LDR/STR immediate offset
        if (jit_dbg() & 4) return false;
        const bool compiled = emit_ldr_str(a, insn, cond, pc, exits);
        if (compiled && (insn & (1u<<20)) && ((insn>>12)&15)==15) ends=true;
        return compiled;
    }
    if (op == 0b011) {                                               // LDR/STR register offset (bit4=0)
        if ((insn >> 4) & 1) return false;                           // media/undefined space -> interpreter
        if (jit_dbg() & 4) return false;
        const bool compiled = emit_ldr_str(a, insn, cond, pc, exits);
        if (compiled && (insn & (1u<<20)) && ((insn>>12)&15)==15) ends=true;
        return compiled;
    }
    if (op == 0b000) {
        if (is_multiply(insn) ||
            (arch_v7_ && (insn & 0x0ff000f0u)==0x00600090u)) {
            if (jit_dbg() & 1) return false;
            return emit_multiply(a, insn, cond, pc, state_off_);
        }
        if ((insn & 0x0F8000F0) == 0x00800090) return false;         // (U/S)MULL/MLAL
        if ((insn & 0x0FB00FF0) == 0x01000090) return false;         // SWP/SWPB
        if (((insn >> 4) & 1) && ((insn >> 7) & 1)) return false;    // halfword/signed
        if (jit_dbg() & 1) return false;
        if (emit_simple_psr(a,insn,cond,pc,state_off_)) return true;
        const bool compiled = emit_dp(a, insn, cond, pc);
        if (compiled && ((insn>>12)&15)==15) ends=true;
        return compiled;
    }
    if (op == 0b001) {
        if (jit_dbg() & 1) return false;
        if (emit_simple_psr(a,insn,cond,pc,state_off_)) return true;
        const bool compiled = emit_dp(a, insn, cond, pc);
        if (compiled && ((insn>>12)&15)==15) ends=true;
        return compiled;
    }
    if (op == 0b100) {                                               // LDM/STM
        if (jit_dbg() & 8) return false;
        return emit_ldm_stm(a, insn, cond, pc, exits, ends);
    }
    return false;   // coproc/SWI -> interpreter (grown later)
}

// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// For non-faulting unconditional integer operations, keep r0..r14 in
// w0..w14. No instruction in a run may call out, branch, or change CPSR.
// w15 is scratch. All guest registers are live at either end of a run.
struct RegisterOp {
    enum Kind { And, Eor, Sub, Rsb, Add, Orr=12, Mov, Bic, Mvn, Mul, Load, Store };
    unsigned kind, dst, lhs, rhs;
    uint32_t imm;
    static constexpr unsigned none = 15;

    bool decode(uint32_t word) {
        if ((word & 0xfc100000u) != 0xe0000000u) return false;
        dst = (word >> 12) & 15;
        lhs = (word >> 16) & 15;
        rhs = word & 15;
        if (is_multiply(word)) {
            if ((word & (1u << 21)) || dst != 0) return false;
            kind = Mul;
            dst = lhs;
            lhs = (word >> 8) & 15;
            return dst != none && lhs != none && rhs != none;
        }
        kind = (word >> 21) & 15;
        if (dst == none || (kind > Add && kind < Orr)) return false;
        if (kind == Mov || kind == Mvn) {
            if (lhs != 0) return false;
            lhs = none;
        } else if (lhs == none) return false;
        if (word & (1u << 25)) {
            const unsigned rot = ((word >> 8) & 15) * 2;
            const uint32_t byte = word & 255;
            imm = rot ? ((byte >> rot) | (byte << (32 - rot))) : byte;
            rhs = none;
        } else if ((word & 0xff0) || rhs == none) return false;
        return true;
    }
};

// Pin the operands of a pure ARM countdown loop in W0..W14. Only the
// final trip supplies flags to the outside world. Leave that trip to
// the normal block, including when it finishes a scheduling slice.
static bool emit_countdown(A64 &prefix, const uint32_t *words, unsigned len, unsigned state)
{
    if (len < 5 || len > MAXLEN ||
        words[len-1] != (0x1a000000u | ((0u-len-1) & 0xffffffu))) return false;
    A64 body;
    unsigned inputs=0, writes=0, counter=15;
    auto read = [&](unsigned r) { inputs |= (1u<<r) & ~writes; };
    for (unsigned i=0; i+1<len; ++i) {
        const uint32_t w=words[i];
        const unsigned d=(w>>12)&15, n=(w>>16)&15, m=w&15;
        if (d==15 || d==counter) return false;
        if ((w & 0xfff00fffu)==0xe2500001u && n==d) {
            if (counter!=15 || (writes&(1u<<d))) return false;
            counter=d;
            read(d);
            body.sub_i(d,d,1,false);
        } else if ((w&0xffe00ff0u)==0xe6e00070u && m!=15) {
            read(m);
            if(n!=15) read(n);
            const unsigned out=n==15 ? d : 15;
            if(w&(1u<<20)) body.uxth(out,m); else body.uxtb(out,m);
            if(n!=15) body.add_r(d,n,out,false);
        } else {
            // Unconditional data processing, no flag writes or carry inputs.
            const unsigned op=(w>>21)&15;
            if ((w&0xfc100000u)!=0xe0000000u || n==15) return false;
            if (op!=13 && op!=15) read(n);
            else if(n!=0) return false;
            unsigned src=m, amount=0;
            Sh shift=SH_LSL;
            if(w&(1u<<25)) {
                const unsigned rot=((w>>8)&15)*2;
                const uint32_t byte=w&255;
                const uint32_t value=rot ? (byte>>rot)|(byte<<(32-rot)) : byte;
                if ((op==2 || op==4) && value<4096) {
                    if(op==2) body.sub_i(d,n,value,false);
                    else body.add_i(d,n,value,false);
                    writes|=1u<<d;
                    continue;
                }
                body.mov_imm32(15,value);
                src=15;
            } else {
                if(m==15 || (w&16)) return false;
                read(m);
                amount=(w>>7)&31;
                shift=static_cast<Sh>((w>>5)&3);
                if ((!amount && shift!=SH_LSL) ||
                    (shift==SH_ROR && (op==2 || op==4))) return false;
            }
            switch(op) {
            case 0: body.and_r(d,n,src,false,shift,amount); break;
            case 1: body.eor_r(d,n,src,false,shift,amount); break;
            case 2: body.sub_r(d,n,src,false,false,shift,amount); break;
            case 4: body.add_r(d,n,src,false,false,shift,amount); break;
            case 12: body.orr_r(d,n,src,false,shift,amount); break;
            case 13: body.orr_r(d,31,src,false,shift,amount); break;
            case 14: body.bic_r(d,n,src,false,shift,amount); break;
            case 15: body.orn_r(d,31,src,false,shift,amount); break;
            default: return false;
            }
        }
        writes|=1u<<d;
    }
    if(counter==15) return false;
    for(unsigned r=0; r<15; ++r)
        if((inputs|writes)&(1u<<r)) prefix.ldr_w(r,R_ARM,state+4*r);
    const auto loop=prefix.pos();
    prefix.cmp_i(25,len,false);
    const auto stop=prefix.b_cond(CC_LE);
    prefix.cmp_i(counter,1,false);
    const auto last=prefix.b_cond(CC_EQ);
    prefix.code.insert(prefix.code.end(),body.code.begin(),body.code.end());
    prefix.sub_i(25,25,len,false);
    prefix.add_i(26,26,1,false);
    prefix.patch_to(prefix.b(),loop);
    prefix.patch_here(stop);
    prefix.patch_here(last);
    for(unsigned r=0; r<15; ++r)
        if(writes&(1u<<r)) prefix.str_w(r,R_ARM,state+4*r);
    return true;
}

static void emit_register_run(A64 &a, RegisterOp *ops, unsigned count, uint32_t state)
{
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Every Store here targets the same invariant aligned address. Guards
    // already proved stable ordinary RAM, with no calls or interrupt checks
    // inside the run. Forget a known word on any nonconstant store. Never
    // carry it into another run, including the precise fallback path.
    std::bitset<MAXRUN> redundant;
    // Propagate constants strictly within this run. Folding before
    // liveness lets a later overwrite remove the original calculation.
    if (count >= 2) {
        uint32_t value[16] = {}, known = 1u << RegisterOp::none;
        bool stored=false;
        uint32_t word=0;
        for (unsigned i=0; i<count; ++i) {
            auto &op = ops[i];
            if (op.kind == RegisterOp::Store) {
                if (known & (1u<<op.lhs)) {
                    if (stored && word==value[op.lhs]) redundant.set(i);
                    word=value[op.lhs];
                    stored=true;
                } else stored=false;
                continue;
            }
            const bool fold = (known & (1u << op.lhs)) && (known & (1u << op.rhs));
            known &= ~(1u << op.dst);
            if (!fold) continue;
            const uint32_t x = value[op.lhs];
            const uint32_t y = op.rhs == RegisterOp::none ? op.imm : value[op.rhs];
            uint32_t result;
            switch (op.kind) {
            case RegisterOp::And: result = x & y; break;
            case RegisterOp::Eor: result = x ^ y; break;
            case RegisterOp::Sub: result = x - y; break;
            case RegisterOp::Rsb: result = y - x; break;
            case RegisterOp::Add: result = x + y; break;
            case RegisterOp::Orr: result = x | y; break;
            case RegisterOp::Mov: result = y; break;
            case RegisterOp::Bic: result = x & ~y; break;
            case RegisterOp::Mvn: result = ~y; break;
            case RegisterOp::Mul: result = x * y; break;
            default: continue;
            }
            known |= 1u << op.dst;
            value[op.dst] = result;
            op = {RegisterOp::Mov, op.dst, RegisterOp::none, RegisterOp::none, result};
        }
    }
    // Discard a result only if overwritten before any use within this run.
    uint32_t live = 0x7fff, dirty = 0;
    std::bitset<MAXRUN> keep, discard;
    for (unsigned i = count; i-- > 0;) {
        const auto &op = ops[i];
        if (op.kind == RegisterOp::Store) {
            if (redundant[i]) continue;
            keep.set(i);
            live |= 1u << op.lhs;
            continue;
        }
        if (!(live & (1u << op.dst))) {
            // Issue every guarded RAM read, even if the following operations
            // overwrite its result. WZR leaves the prior host value intact.
            if (op.kind == RegisterOp::Load) { keep.set(i); discard.set(i); }
            continue;
        }
        keep.set(i);
        dirty |= 1u << op.dst;
        live &= ~(1u << op.dst);
        live |= (1u << op.lhs) | (1u << op.rhs);
    }

    uint32_t loaded = 0, constants = 0, values[15];
    for (unsigned i = 0; i < count; ++i) {
        if (!keep[i]) continue;
        if (discard[i]) { a.ldr_w(31,20,0); continue; }
        const auto &op = ops[i];
        const unsigned d = op.dst, n = op.lhs, m = op.rhs;
        for (unsigned r : {n, m}) {
            if (r == RegisterOp::none || (loaded & (1u << r))) continue;
            a.ldr_w(r, R_ARM, state + 4*r);
            loaded |= 1u << r;
        }
        if (op.kind == RegisterOp::Store) { a.str_w(n,21,0); continue; }
        loaded |= 1u << d;
        // Reuse the immediate only while this host register is unchanged.
        if (m==RegisterOp::none && (op.kind==RegisterOp::Mov || op.kind==RegisterOp::Mvn)) {
            const uint32_t v=op.kind==RegisterOp::Mov ? op.imm : ~op.imm;
            if (!(constants & (1u<<d)) || values[d]!=v) a.mov_imm32(d,v);
            constants |= 1u<<d;
            values[d]=v;
            continue;
        }
        constants &= ~(1u<<d);
        if (op.kind == RegisterOp::Load) { a.ldr_w(d,20,0); continue; }
        if (m == RegisterOp::none) {
            a.mov_imm32(m, op.imm);
        }
        switch (op.kind) {
        case RegisterOp::And: a.and_r(d,n,m,false); break;
        case RegisterOp::Eor: a.eor_r(d,n,m,false); break;
        case RegisterOp::Sub: a.sub_r(d,n,m,false); break;
        case RegisterOp::Rsb: a.sub_r(d,m,n,false); break;
        case RegisterOp::Add: a.add_r(d,n,m,false); break;
        case RegisterOp::Orr: a.orr_r(d,n,m,false); break;
        case RegisterOp::Mov: a.mov_reg(d,m,false); break;
        case RegisterOp::Bic: a.bic_r(d,n,m,false); break;
        case RegisterOp::Mvn: a.mvn_reg(d,m,false); break;
        case RegisterOp::Mul: a.mul(d,n,m,false); break;
        }
    }
    while (dirty) {
        const unsigned r = __builtin_ctz(dirty);
        a.str_w(r, R_ARM, state + 4*r);
        dirty &= dirty - 1;
    }
}

// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// One ABI entry and return for all native bodies in this buffer. x28 is
// callee-saved across assists. Successors branch straight to the next body.
void Jit::build_entry()
{
    A64 a;
    a.stp_pre(28,29,A64_SP,-16);
    a.stp_pre(21, LR, A64_SP, -16);      // save x21, x30
    a.stp_pre(R_ARM, 20, A64_SP, -16);   // save x19, x20 (callee-saved: survive helper calls)
    a.mov_reg(R_ARM, 0, true);           // x19 = ARM* (arg0)

    // A native chain shares one frame. All pinned registers survive
    // helper calls. Only the dispatcher enters via the prologue.
    a.stp_pre(22, 23, A64_SP, -16);
    a.stp_pre(24, 25, A64_SP, -16);
    a.stp_pre(26, 27, A64_SP, -16);
    // x27 survives C++ calls. Privilege changes always end a chain.
    a.mov_reg(R_WORDS, 2, true);
    a.mov_reg(23, 1, true); // Chain*
    a.ldr_x(22, 23, offsetof(Chain, last));
    a.ldr_w(25, 23, offsetof(Chain, remaining));
    a.mov_imm32(26, 0);
    a.mov_imm32(24, 0);
    a.ldr_x(9,22,offsetof(Block,body));
    a.w(0x1000005cu); // ADR x28, .+8
    a.br(9);
    a.str_x(22,23,offsetof(Chain,last));
    a.str_w(25,23,offsetof(Chain,remaining));
    a.str_w(26,23,offsetof(Chain,blocks));
    a.ldp_post(26,27,A64_SP,16);
    a.ldp_post(24,25,A64_SP,16);
    a.ldp_post(22,23,A64_SP,16);
    a.ldp_post(R_ARM, 20, A64_SP, 16);   // restore x19, x20
    a.ldp_post(21, LR, A64_SP, 16);      // restore x21, x30
    a.ldp_post(28,29,A64_SP,16);
    a.ret();

    enter_ = reinterpret_cast<decltype(enter_)>(buf_.commit(a.code.data(),a.code.size()));
}

// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
// Generate a transactional fast path for integer blocks with checked reads
// and at most one final memory write. W0-W14
// mirror guest registers, X15-X17 and X20-X21 are scratch. No stack, helper
// calls, device accesses or guest writes until every address is proven.
// A cache miss can therefore restart at the ordinary block's first word.
static bool emit_read_block(A64& p,const uint32_t *words,unsigned len,uint32_t pc,
                            unsigned state,unsigned ordinary_size)
{
    const unsigned branch=words[len-1];
    if ((branch&0x0f000000u)!=0x0a000000u || branch>>28==15) return false;
    using Cache=ARM::WordCache;
    unsigned loaded=0,changed=0,accesses=0,multiplies=0;
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // The only store must be the final memory operation. All other
    // instructions after it are register-only and have no side exits.
    bool flags=false,stored=false;
    size_t misses[12];
    auto use=[&](unsigned r) {
        if (!(loaded&(1u<<r))) p.ldr_w(r,R_ARM,state+r*4);
        loaded|=1u<<r;
    };
    auto write=[&](unsigned r) {
        changed|=1u<<r;
        loaded|=1u<<r;
    };
    for (unsigned i=0;i+1<len;++i) {
        const unsigned w=words[i], n=w>>16&15,d=w>>12&15,m=w&15,s=w>>8&15;
        const unsigned cond=w>>28,op=w>>21&15,shift=w>>7&31;
        if (cond==15 || d==15) return false;
        // Post-indexed LDR/STR with immediate offset, or an ordinary
        // LDR with immediate or positive unshifted register offset.
        const bool post=(w&0xff600000u)==0xe4000000u;
        if (post || (w&0xff700000u)==0xe5100000u || (w&0xfff00ff0u)==0xe7900000u) {
            if(n==15 || accesses>=12 || stored || (post && n==d))return false;
            const bool load=w&(1u<<20);
            if(!load && !accesses)return false;
            use(n);
            if(post)p.mov_reg(15,n,false);
            else if(w&(1u<<25)) {
                if(m==15)return false;
                use(m); p.add_r(15,n,m,false);
            } else if(w&(1u<<23)) p.add_i(15,n,w&4095,false);
            else p.sub_i(15,n,w&4095,false);
            // Compare the full active permission tag, including alignment bits.
            // XOR and CBNZ preserve NZCV for subsequent guest predicates.
            const auto base = cache_bank(p,load,16,15);
            p.ldr_w(17,16,base+offsetof(Cache::Entry,mask));
            p.ldr_w(20,R_WORDS,load?offsetof(Cache,epoch):offsetof(Cache,write_epoch));
            p.ldr_x(21,16,base+offsetof(Cache::Entry,tag));
            p.and_r(17,15,17,false);
            p.orr_r(17,17,20,true,SH_LSL,32);
            p.eor_r(17,17,21,true);
            misses[accesses++]=p.cbnz(17,true);
            p.ldr_x(16,16,base+offsetof(Cache::Entry,bias));
            p.add_r(16,16,15,true);
            if(load) {
                p.ldr_w(d,16,0);
                write(d);
            } else {
                // A mixed code/data page grants just one aligned word.
                // An epoch mismatch or changed word restarts the whole
                // block before this store can become visible.
                use(d);
                p.str_w(d,16,0);
                stored=true;
            }
            if(post) {
                if(w&(1u<<23))p.add_i(n,n,w&4095,false);
                else p.sub_i(n,n,w&4095,false);
                write(n);
            }
        } else if ((w&0xffd000f0u)==0xe0000090u) {
            // MUL and MLA, including an accumulator also used as destination.
            if (n==15 || m==15 || s==15 || (!(w&(1u<<21)) && d)) return false;
            use(m);use(s);
            if(w&(1u<<21)) {
                use(d);
                p.w(0x1b000000u|(s<<16)|(d<<10)|(m<<5)|n);
            } else p.mul(n,m,s,false);
            write(n);++multiplies;
        } else if ((w&0xff9000f0u)==0xe0800090u) {
            if (n==15 || n==d || m==15 || s==15) return false;
            use(m);use(s);
            if (w&(1u<<22)) p.smull(15,m,s); else p.umull(15,m,s);
            if (w&(1u<<21)) {
                use(n);use(d);
                p.orr_r(16,d,n,true,SH_LSL,32);
                p.add_r(15,15,16,true);
            }
            p.mov_reg(d,15,false);
            p.w(0xd360fc00u|(15<<5)|n); // LSR Xn,X15,#32
            write(n);write(d);++multiplies;
        } else if ((w&0xffe00070u)==0xe7e00050u) {
            unsigned last=shift+((w>>16)&31);
            if(m==15 || last>31) return false;
            use(m);p.ubfm(d,m,shift,last);write(d);
        } else if ((w&0xffe00ff0u)==0xe6e00070u) {
            // UXTB/H or UXTAB/H with no rotation. Extract into scratch
            // before an overlapping accumulator or destination changes.
            if(m==15)return false;
            use(m);
            if(n!=15)use(n);
            const unsigned dst=n==15?d:15;
            if(w&(1u<<20))p.uxth(dst,m);else p.uxtb(dst,m);
            if(n!=15)p.add_r(d,n,dst,false);
            write(d);
        } else if ((w&0xfff0fff0u)==0xe1500000u) {
            if(n==15 || m==15) return false;
            use(n);use(m);p.cmp_r(n,m,false);flags=true;
        } else {
            // The first carry consumer needs an unconditional producer
            // in this block. Conditional flag writers and RRX stay scalar.
            const bool set=w&(1u<<20);
            if ((w&0x0c000000u) || (op!=2 && op!=4 && op!=5 && op!=12 && op!=13))return false;
            if (set && (cond!=CC_AL || op==12 || op==13))return false;
            if ((cond!=CC_AL || op==5) && !flags)return false;
            if (op!=13) { if(n==15)return false;use(n); }
            else if(n) return false;
            const unsigned dest=cond==CC_AL?d:16;
            if(cond!=CC_AL)use(d);
            unsigned rhs=m;
            if(w&(1u<<25)) {
                const unsigned rot=(w>>8&15)*2, byte=w&255;
                p.mov_imm32(15,rot?((byte>>rot)|(byte<<(32-rot))):byte);
                rhs=15;
            } else {
                if(m==15 || (w&16))return false;
                use(m);
                const unsigned kind=w>>5&3;
                if(kind) {
                    if(kind!=1 || !shift)return false;
                    p.lsr_i(15,m,shift);rhs=15;
                } else if(shift) { p.lsl_i(15,m,shift);rhs=15; }
            }
            if(op==2)p.sub_r(dest,n,rhs,false,set);
            if(op==4)p.add_r(dest,n,rhs,false,set);
            if(op==5)p.adc(dest,n,rhs,false,set);
            flags|=set;
            if(op==12)p.orr_r(dest,n,rhs,false);
            if(op==13)p.mov_reg(dest,rhs,false);
            if(cond!=CC_AL)p.csel(d,16,d,Cc(cond),false);
            write(d);
        }
    }
    if(!flags || !multiplies || !accesses) return false;
    while(changed) {
        unsigned r=__builtin_ctz(changed);
        p.str_w(r,R_ARM,state+4*r);changed&=changed-1;
    }
    p.mrs_nzcv(15);
    p.ldr_w(16,R_ARM,state+64);
    p.w(0x33006c00u|(16<<5)|15); // BFXIL W15,W16,#0,#28
    p.str_w(15,R_ARM,state+64);
    const unsigned next=pc+4*len;
    const unsigned displacement=(((branch&0xffffffu)^0x800000u)-0x800000u)*4;
    p.mov_imm32(15,next+4+displacement);
    if ((branch>>28)!=CC_AL) {
        p.mov_imm32(16,next);
        p.csel(15,15,16,Cc(branch>>28),false);
    }
    p.str_w(15,R_ARM,state+60);
    const auto done=p.b();
    for(unsigned j=0;j<accesses;j++)p.patch_here(misses[j]);
    p.patch_to(done,p.pos()+ordinary_size);
    return true;
}

void Jit::translate(ARM& cpu, uint32_t pc, Block& out)
{
    // A formerly writable data word may now become executable.
    cpu.jit_forget_writes();
    arch_v7_ = cpu.arch_v7();
    live_nzcv_ = SIZE_MAX;
    A64& a = emitter_;
    a.clear();
    auto& exits = exits_;
    exits.clear();
    uint32_t cur = pc, len = 0;
    bool set_pc = false;
    // Physical pages this block reads its guest instructions from. Recorded as
    // we fetch, because only the CPU can map the virtual address we walk.
    uint32_t page0 = 0, page1 = 0;
    uint32_t va_page0 = pc & ~0xfffu, va_page1 = va_page0;
    uint32_t lo0 = 0, hi0 = 0, lo1 = 0, hi1 = 0;
    bool have_page = false;

    RegisterOp ops[MAXRUN];
    unsigned pending = 0;
    static const bool use_runs = !(jit_dbg() & 1) && !getenv("CoreV5TE_NO_REGISTER_RUNS");
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Keep integer values live across a sequence of loads and stores
    // through one invariant pointer. Prove both permissions before
    // changing any state. All misses use the original precise fault path.
    static const bool guard_ram = !(jit_dbg() & 4) && !getenv("A15_NO_RAM_RUNS") &&
        !getenv("CoreV5TE_NO_INLINE_RAM") && !getenv("CoreV5TE_NO_SCALAR_CACHE") &&
        !getenv("CoreV5TE_WWATCH");
    unsigned base_reg=15, written=0, loads=0, stores=0;
    uint32_t words[MAXRUN], fetched = 0;
    unsigned extension=0;
    size_t extended_done=SIZE_MAX,return_site=SIZE_MAX;
    bool ready_link=false;
    auto commit_run = [&]() {
        if (!pending) return;
        size_t done=SIZE_MAX;
        if (loads+stores >= 2) {
            size_t miss[2]; unsigned checks=0;
            a.ldr_w(1,R_ARM,off_reg(base_reg));
            for (bool read : {true,false}) {
                if (!(read ? loads : stores)) continue;
                const unsigned bias=select_ram(a,read,1);
                a.and_r(11,1,10,false);
                a.orr_r(11,11,13,true,SH_LSL,32);
                a.cmp_r(9,11,true);
                miss[checks++]=a.b_cond(CC_NE);
                a.ldr_x(9,12,bias);
                a.add_r(read?20:21,9,1,true);
            }
            // A short budget still takes the ordinary 64-instruction block.
            // Both versions retain the order of all value changes.
            if (extension) {
                a.cmp_i(25,len+extension,false);
                const auto short_budget=a.b_cond(CC_LT);
                RegisterOp full[MAXRUN];
                std::copy_n(ops,pending+extension,full);
                // Copyright (c) RISC OS Technologies 2026. All rights reserved.
                // A long run has one aligned, invariant RAM address and no
                // device callbacks or scheduling points. Forward a stored
                // word only while the source register still holds it, and
                // only if both checked translations name the same word.
                size_t distinct=SIZE_MAX;
                static const bool forward=!getenv("A15_NO_FORWARD");
                if (forward && loads && stores) {
                    unsigned source=RegisterOp::none;
                    bool used=false;
                    for (unsigned i=0; i<pending+extension; ++i) {
                        auto &op=full[i];
                        if (op.kind==RegisterOp::Store) {
                            source=op.lhs;
                        } else if (op.kind==RegisterOp::Load && source!=RegisterOp::none) {
                            op={RegisterOp::Mov,op.dst,RegisterOp::none,source,0};
                            used=true;
                        } else if (source==op.dst) source=RegisterOp::none;
                    }
                    if (used) {
                        a.cmp_r(20,21,true);
                        distinct=a.b_cond(CC_NE);
                    }
                }
                emit_register_run(a,full,pending+extension,state_off_);
                a.sub_i(25,25,extension,false);
                a.mov_imm32(0,cur+extension*4);
                a.str_w(0,R_ARM,off_reg(15));
                extended_done=a.b();
                if (distinct!=SIZE_MAX) a.patch_here(distinct);
                a.patch_here(short_budget);
            }
            RegisterOp fast[MAXLEN];
            std::copy_n(ops,pending,fast);
            emit_register_run(a,fast,pending,state_off_);
            done=a.b();
            for(unsigned k=0;k<checks;++k) a.patch_here(miss[k]);
        }
        unsigned start=0;
        for(unsigned k=0;k<pending;++k) {
            if(ops[k].kind!=RegisterOp::Store && ops[k].kind!=RegisterOp::Load) continue;
            if(k>start) emit_register_run(a,ops+start,k-start,state_off_);
            const auto index=len-pending+k;
            emit_ldr_str(a,words[index],CC_AL,pc+4*index,exits);
            start=k+1;
        }
        if(start<pending) emit_register_run(a,ops+start,pending-start,state_off_);
        if(done!=SIZE_MAX) a.patch_here(done);
        ++register_runs_;
        pending=written=loads=stores=0;
        base_reg=15;
    };
    // Re-fetch through the current MMU even on a match. This checks access
    // and registers the new physical source words for self-modifying code.
    // Keep a mismatching prefix for the emitter so no fetch is repeated.
    auto& bucket = translations_[((pc >> 2) * 2654435761u) >> (32-translation_bits)];
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    ARM::CodeWindow window;
    auto fetch = [&]() {
        const uint32_t cur = pc + 4 * fetched;
        bool fault = false;
        uint32_t insn = cpu.jit_read_code(cur, fault, &window);
        if (fault) return false;
        if (fetched == 0) {
            out.first_insn = insn;
            out.interpreted_swi = (insn & 0x0f000000u) == 0x0f000000u;
        }
        {
            const uint32_t vpg = cur & ~0xfffu;
            if (fetched == 0) va_page0 = va_page1 = vpg;
            else if (vpg != va_page0) va_page1 = vpg;
            uint32_t pg = cpu.jit_last_code_page();
            uint32_t pa = cpu.jit_last_code_pa();
            if (!have_page) { page0 = page1 = pg; lo0 = pa; hi0 = pa + 4; have_page = true; }
            else if (pg == page0)      { if (pa < lo0) lo0 = pa; if (pa + 4 > hi0) hi0 = pa + 4; }
            else if (pg == page1 && hi1 > lo1) { if (pa < lo1) lo1 = pa; if (pa + 4 > hi1) hi1 = pa + 4; }
            else                       { page1 = pg; lo1 = pa; hi1 = pa + 4; }
        }
        words[fetched++] = insn;
        return true;
    };
    bool readable = true;
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // A cache hit only saves emission. Re-fetch every instruction using the
    // current permissions, including those beyond the old 16-word limit.
    auto matches = [&](const Translation& t) {
        return t.generation == translation_generation_ && t.pc == pc &&
               t.v7 == arch_v7_ && t.cp15 == cpu.has_cp15();
    };
    if (!matches(bucket.recent) && matches(bucket.older))
        std::swap(bucket.recent, bucket.older);
    auto& saved = bucket.recent;
    if (matches(saved)) {
        while (fetched < saved.len) {
            readable = fetch();
            if (!readable || words[fetched-1] != source_[saved.offset + fetched-1]) break;
            // An executable RAM page may have been remapped since the
            // filter was compiled. Do not revalidate speculative words
            // through device reads or a subpage permission boundary.
            if (fetched==3 && saved.len==34 && !window.host &&
                words[0]==0xe49c8004u && words[1]==0xe3580000u && words[2]==0x0a00001au) break;
            if (fetched == saved.len) {
                out.body = saved.body;
                out.guest_len = fetched;
                break;
            }
        }
    }
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Gather consecutive unconditional operations without reading ahead.
    // Flush before all other instructions, including coprocessor writes.
    static const bool lanes=!getenv("CoreV5TE_NO_VECTOR_JIT") &&
        !getenv("CoreV5TE_NO_ASSIST") && !getenv("A15_NO_LANE_RUNS");
    unsigned lane_count=0,tail_end=0;
    size_t tail_hit=SIZE_MAX;
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    unsigned reservation_end=0;
    size_t reservation_start=0;
    auto finish_lanes=[&](){
        if(!lane_count)return;
        const unsigned first=len-lane_count;
        const uint32_t address=pc+first*4;
        size_t hit;
        if(lane_count==1)hit=vector_hit(a,words[first],state_off_,false,address);
        else { hit=emit_lane_run(a,words+first,lane_count);++lane_runs_; }
        // Disabled FPEXC must take the first instruction's undefined
        // exception before any subsequent lane or register is touched.
        a.mov_reg(0,R_ARM,true);a.mov_imm32(1,words[first]);a.mov_imm32(2,address);
        a.mov_imm64(9,reinterpret_cast<uintptr_t>(&tramp_assist));a.blr(9);
        exits.push_back(a.b());
        a.patch_here(hit);
        lane_count=0;
    };
    while (!out.body && len < MAXLEN) {
        if (len == fetched && (!readable || !fetch())) break;
        const uint32_t insn = words[len];
        // Copyright (c) RISC OS Technologies 2026. All rights reserved.
        // Iris preview only. Commit guest state before its FFCodec call or
        // return. A declined callback resumes the original instruction.
        if (iris_video_hook && ((cur==0x5371f7c && insn==0xe311003f && getenv("A15_IRIS_YIELD4")) ||
                                (cur==0x490460c && insn==0xe1510003) || (cur==0xb67804 && insn==0xe92d4ff0) ||
                                (cur==0x13c965c && insn==0xebf0b817) ||
                                (cur==0x13c969c && insn==0xebf0b807) ||
                                (cur==0xb67b70 && insn==0xe3500000) ||
                                (cur==0xb7841c && insn==0xe1c0a1d4) ||
                                (!len && cur==0x48ec094 && insn==0xe92d4ff0) ||
                                (!len && cur==0x5375cc0 && insn==0xe1a0c000) ||
                                (!len && cur==0x53764a8 && insn==0xe3100003) ||
                                (cur==0x454c800 && insn==0xe12fff36) ||
                                (!len && ((cur==0x454c804 && insn==0xe1a06000) ||
                                cur==0xce1c || cur==0x175d4 || cur==0x455e638 || cur==0x47883f0)))) {
            finish_lanes();
            commit_run();
            a.mov_reg(0,R_ARM,true);a.mov_imm32(1,cur);
            a.mov_imm64(9,reinterpret_cast<uintptr_t>(iris_video_hook));a.blr(9);
            exits.push_back(a.cbnz(0,false));
        }
        if (lanes && arch_v7_ && (insn>>28)==15 && !jit_dbg() &&
            lane_op(insn)!=LaneOp::Other) {
            commit_run();
            ++lane_count;++len;cur+=4;continue;
        }
        finish_lanes();
        if (use_runs && guard_ram && arch_v7_ && (insn&0xff600fffu)==0xe5000000u) {
            const unsigned rn=(insn>>16)&15, rt=(insn>>12)&15;
            const bool load=insn&(1u<<20);
            if (rn!=15 && rt!=15 && (!load || rn!=rt)) {
                if ((base_reg!=15 && rn!=base_reg) || (written&(1u<<rn))) commit_run();
                base_reg=rn;
                if(load) {
                    ops[pending++]={RegisterOp::Load,rt,15,15,0};
                    written|=1u<<rt;
                    ++loads;
                } else {
                    ops[pending++]={RegisterOp::Store,15,rt,15,0};
                    ++stores;
                }
                ++len; cur+=4;
                continue;
            }
        }
        RegisterOp decoded{};
        if (use_runs && decoded.decode(insn)) {
            if(decoded.dst==base_reg) commit_run();
            written|=1u<<decoded.dst;
            ops[pending++]=decoded;
            ++len;
            cur += 4;
            continue;
        }
        commit_run();
        // Coalesce unrolled, unconditional LDM/STM copies. Never speculate
        // beyond the current instruction slice. Guard both complete spans
        // before altering registers, then preserve load/store order even
        // for aliases. Cold mappings and faults use the individual emitters.
        static const bool copies=!jit_dbg() && !getenv("CoreV5TE_NO_INLINE_RAM") &&
            !getenv("CoreV5TE_NO_SCALAR_CACHE") && !getenv("CoreV5TE_WWATCH") &&
            !getenv("CoreV5TE_NO_BULK_TRANSFER") && !getenv("CoreV5TE_NO_COPY_RUNS");
        // Copyright (c) RISC OS Technologies 2026. All rights reserved.
        // Predicated VLDMIA pairs followed by matching VSTMIA pairs.
        // Guard the maximum spans before either pointer changes. An
        // inactive lane never reads or writes data. Make both reads before
        // either store to preserve overlapping and physically aliased ranges.
        static const bool tails=!getenv("A15_NO_VECTOR_TAIL") &&
            !getenv("CoreV5TE_NO_VECTOR_RAM") && !getenv("CoreV5TE_NO_ASSIST") &&
            !getenv("CoreV5TE_NO_VECTOR_JIT");
        if(tails && copies && arch_v7_ && tail_hit==SIZE_MAX &&
           (insn&0x0fb00e00u)==0x0cb00a00u && (insn>>28)<14 &&
           len+4<=MAXLEN && (cur&1023)<=1008) {
            bool match=true;
            for(unsigned i=1;match && i<4;++i)match=fetched>len+i || fetch();
            if(match) {
                const auto *w=words+len;
                const unsigned src=(w[0]>>16)&15,dst=(w[2]>>16)&15;
                unsigned start[2],bytes[2];
                match=src!=dst && src<15 && dst<15;
                for(unsigned i=0;i<2;++i) {
                    unsigned op=w[i],rd=(op>>12)&15,hi=(op>>22)&1;
                    bool dp=op&256;
                    start[i]=dp?(rd+16*hi)*8:(2*rd+hi)*4;
                    bytes[i]=(op&255)*4;
                    match=match && (op&0x0fbf0e00u)==(0x0cb00a00u|(src<<16)) &&
                        (op>>28)<14 && w[i+2]==((op&~0x001f0000u)|(dst<<16)) &&
                        (!dp || !(op&1)) && start[i]+bytes[i]<=(dp?256u:128u) &&
                        (bytes[i]==4 || bytes[i]==8 || bytes[i]==16 || bytes[i]==32);
                }
                if(match && (start[0]+bytes[0]<=start[1] || start[1]+bytes[1]<=start[0])) {
                    const unsigned span=bytes[0]+bytes[1];
                    size_t miss[5];
                    a.mov_imm64(14,reinterpret_cast<uintptr_t>(&corev5te::vfp));
                    a.ldr_w(9,14,offsetof(VFP,fpexc));a.ubfm(9,9,30,30);
                    miss[0]=a.cbz(9,false);
                    for(unsigned i=0;i<2;++i) {
                        const unsigned r=i?dst:src;
                        a.ldr_w(i,R_ARM,off_reg(r));
                        unsigned bias=select_ram(a,!i,i);
                        for(unsigned end=0;end<2;++end) {
                            if(end)a.add_i(11,i,span-4,false);
                            a.and_r(11,end?11:i,10,false);
                            a.orr_r(11,11,13,true,SH_LSL,32);
                            a.cmp_r(9,11,true);
                            miss[1+2*i+end]=a.b_cond(CC_NE);
                        }
                        a.ldr_x(9,12,bias);a.add_r(2+i,9,i,true);
                    }
                    a.ldr_w(4,R_ARM,off_cpsr());a.msr_nzcv(4);
                    for(unsigned k=0;k<4;++k) {
                        unsigned i=k&1,ptr=k<2?2:3;
                        auto skip=a.b_cond(Cc((w[i]>>28)^1));
                        for(unsigned j=0;j<bytes[i];j+=16) {
                            unsigned v=2*i+j/16;
                            unsigned enc=bytes[i]==4?0xbc000000u:bytes[i]==8?0xfc000000u:0x3c800000u;
                            if(k<2) {
                                a.w(enc|0x00400000u|(j<<12)|(ptr<<5)|v);
                                a.w(enc|((start[i]+j)<<12)|(14<<5)|v);
                            } else a.w(enc|(j<<12)|(ptr<<5)|v);
                        }
                        if(!i)a.add_i(ptr,ptr,bytes[i],true);
                        a.add_i(ptr-2,ptr-2,bytes[i],false);
                        a.patch_here(skip);
                    }
                    a.str_w(0,R_ARM,off_reg(src));a.str_w(1,R_ARM,off_reg(dst));
                    tail_hit=a.b();tail_end=len+4;
                    for(auto b:miss)a.patch_here(b);
                }
            }
        }
        if(copies && arch_v7_ && (insn&0xfe700000u)==0xe8300000u &&
           (insn&0xffff) && !(insn&0x8000) && len+8<=MAXLEN && (cur&1023)<=992) {
            const unsigned list=insn&65535, first=__builtin_ctz(list);
            const unsigned bytes=__builtin_popcount(list)*4, src=(insn>>16)&15;
            if(off_reg(first)+bytes<=256 && (bytes%16)==0 && (list>>first)==((1u<<(bytes/4))-1) && src!=15 &&
               !(list&(1u<<src)) && (fetched>len+1 || fetch())) {
                const unsigned store=words[len+1], dst=(store>>16)&15;
                bool match=(store&0xfe70ffffu)==(0xe8200000u|list) &&
                           dst!=15 && dst!=src && !(list&(1u<<dst));
                for(unsigned i=2;match && i<8;++i)
                    match=(fetched>len+i || fetch()) && words[len+i]==((i&1)?store:insn);
                if(match) {
                    unsigned pairs=4;
                    while(len+2*pairs+2<=MAXLEN && (cur&1023)+8*(pairs+1)<=1024) {
                        const unsigned i=len+2*pairs;
                        if((fetched<=i && !fetch()) || words[i]!=insn ||
                           (fetched<=i+1 && !fetch()) || words[i+1]!=store)break;
                        ++pairs;
                    }
                    if(pairs>=8) {
                        // Copyright (c) RISC OS Technologies 2026. All rights reserved.
                        // Extend only whole blocks in this instruction slice.
                        // Every fetched word participates in SMC revalidation.
                        static const bool spans=!getenv("A15_NO_COPY_SPANS");
                        if (spans && !len && pairs*2==MAXLEN) {
                            const unsigned limit=MAXRUN-((pc&1023u)>>2);
                            unsigned n=MAXLEN;
                            while(n<limit && (fetched>n || fetch()) &&
                                  words[n]==((n&1)?store:insn)) ++n;
                            n-=n%MAXLEN;
                            if(n>MAXLEN) {
                                extension=n-MAXLEN;
                                a.cmp_i(25,n,false);
                                const auto short_budget=a.b_cond(CC_LT);
                                a.mov_reg(0,R_ARM,true);
                                a.mov_imm32(1,insn);
                                a.mov_imm32(2,store);
                                a.mov_imm32(3,n/2);
                                a.mov_imm64(9,(uint64_t)&tramp_span);
                                a.blr(9);
                                const auto miss=a.cbz(0,false);
                                a.sub_i(25,25,extension,false);
                                a.mov_imm32(0,pc+4*n);
                                a.str_w(0,R_ARM,off_reg(15));
                                extended_done=a.b();
                                a.patch_here(miss);
                                a.patch_here(short_budget);
                            }
                        }
                        copy_runs_+=pairs/4;
                        a.mov_reg(0,R_ARM,true);
                        a.mov_imm32(1,insn);
                        a.mov_imm32(2,store);
                        a.mov_imm32(3,pairs);
                        a.mov_imm32(4,cur);
                        a.mov_imm64(9,(uint64_t)&tramp_copy);
                        a.blr(9);
                        a.orr_r(24,24,0,false);
                        a.ldr_w(10,R_ARM,off_fault());
                        exits.push_back(a.cbnz(10,false));
                        len+=pairs*2;cur+=pairs*8;continue;
                    }
                    ++copy_runs_;
                    constexpr unsigned repeats=4;
                    const unsigned span=bytes*repeats;
                    size_t misses[4];
                    auto guard=[&](unsigned op,unsigned rn,unsigned ptr,unsigned base,bool load) {
                        const bool up=op&(1u<<23),pre=op&(1u<<24);
                        a.ldr_w(base,R_ARM,off_reg(rn));
                        if(up)a.add_i(1,base,pre?4:0,false);
                        else a.sub_i(1,base,span-(pre?0:4),false);
                        const unsigned bias=select_ram(a,load,1);
                        a.and_r(11,1,10,false);
                        a.orr_r(11,11,13,true,SH_LSL,32);
                        a.cmp_r(9,11,true);
                        misses[load?0:2]=a.b_cond(CC_NE);
                        a.add_i(11,1,span-4,false);
                        a.and_r(11,11,10,false);
                        a.orr_r(11,11,13,true,SH_LSL,32);
                        a.cmp_r(9,11,true);
                        misses[load?1:3]=a.b_cond(CC_NE);
                        a.ldr_x(ptr,12,bias);
                        a.add_r(ptr,ptr,1,true);
                        if(up)a.add_i(base,base,span,false);
                        else a.sub_i(base,base,span,false);
                    };
                    guard(insn,src,2,4,true);
                    guard(store,dst,3,5,false);
                    for(unsigned i=0;i<repeats;++i) {
                        const unsigned from=(insn&(1u<<23)?i:repeats-1-i)*bytes;
                        const unsigned to=(store&(1u<<23)?i:repeats-1-i)*bytes;
                        for(unsigned q=0;q<bytes/16;++q)
                            a.w(0x3dc00000u|(((from/16)+q)<<10)|(2<<5)|q);
                        for(unsigned q=0;q<bytes/16;++q)
                            a.w(0x3d800000u|(((to/16)+q)<<10)|(3<<5)|q);
                    }
                    for(unsigned q=0;q<bytes/16;++q)
                        a.w(0x3c800000u|((off_reg(first)+16*q)<<12)|(R_ARM<<5)|q);
                    a.str_w(4,R_ARM,off_reg(src));
                    a.str_w(5,R_ARM,off_reg(dst));
                    const auto done=a.b();
                    for(auto miss:misses)a.patch_here(miss);
                    bool ends=false;
                    for(unsigned i=0;i<8;++i)
                        emit_ldm_stm(a,words[len+i],CC_AL,cur+4*i,exits,ends);
                    a.patch_here(done);
                    len+=8;cur+=32;continue;
                }
            }
        }
        const unsigned cond=insn>>28;
        static const bool assist=!getenv("CoreV5TE_NO_ASSIST");
        if (assist && arch_v7_ && !jit_dbg()) {
            // No split I/D guest caches. Stores already participate in SMC.
            // Only operations modelled as no-ops. Never skip TLB or control writes.
            const auto mcr=insn & ~0xf000u;
            // The single-CPU interpreter treats these SY and ISH barriers as NOPs.
            // CLREX requires an explicit monitor clear. MMU maintenance ends the block.
            if (insn==0xf57ff05bu || insn==0xf57ff04fu || insn==0xf57ff05fu || insn==0xf57ff06fu ||
                insn==0xe320f000u || (insn&0xff70f000u)==0xf550f000u ||
                (insn&0xff70f010u)==0xf750f000u ||
                (cpu.has_cp15() && ((insn>>12)&15)!=15 &&
                 (mcr==0xee070fd1u || mcr==0xee070f3bu || mcr==0xee070f35u || mcr==0xee070f3eu))) {
                ++len; cur+=4; continue;
            }
            static const bool status = !getenv("A15_NO_STATUS_JIT");
            const uint32_t op = insn & 0x0fffffffu;
            // Copyright (c) RISC OS Technologies 2026. All rights reserved.
            // CPS A1. Only defined encodings and implemented mode banks.
            // End the chain even when enabling interrupts without changing mode.
            if (status && (insn & 0xfff1fe20u)==0xf1000000u) {
                const unsigned imod=(insn>>18)&3, mask=insn&0x1c0u;
                const bool change=insn&(1u<<17);
                const unsigned mode=insn&PSR_MODE;
                const bool valid=change ?
                    (mode==MODE_USR || mode==MODE_SYS || mode==MODE_SVC ||
                     mode==MODE_IRQ || mode==MODE_FIQ || mode==MODE_ABT || mode==MODE_UND)
                    : mode==0;
                if (valid && ((imod>=2 && mask) || (!imod && !mask && change))) {
                    a.ldr_w(1,R_ARM,off_cpsr());
                    a.ubfm(3,1,0,4);
                    a.cmp_i(3,MODE_USR,false);
                    const auto user=a.b_cond(CC_EQ);
                    const unsigned clear=(change?PSR_MODE:0u)|(imod==2?mask:0u);
                    const unsigned set=mode|(imod==3?mask:0u);
                    if (clear) { a.mov_imm32(3,clear); a.bic_r(1,1,3,false); }
                    if (set) { a.mov_imm32(3,set); a.orr_r(1,1,3,false); }
                    a.patch_here(user);
                    a.mov_reg(0,R_ARM,true);
                    a.mov_imm32(2,cur+4);
                    a.mov_imm64(9,reinterpret_cast<uintptr_t>(&status_exit));
                    a.blr(9);
                    ++len; cur+=4;
                    a.add_i(26,26,1,false);
                    a.sub_i(25,25,len,false);
                    a.mov_imm32(22,0);
                    a.br(28);
                    set_pc=true; break;
                }
            }
            const bool tlbi=cpu.has_cp15() && mcr==0xee080f73u && ((insn>>12)&15)!=15;
            const bool exceptionReturn=(insn&0xfe508000u)==0xe8508000u &&
                ((insn>>16)&15)!=15;
            // Copyright (c) RISC OS Technologies 2026. All rights reserved.
            // Avoid a second fetch in ARM::step. The normal SWI hook or
            // guest exception still runs, with PC+8 and the original flags.
            static const bool calls=!getenv("A15_NO_CALL_JIT");
            const bool swi=calls && cond!=15 && (op>>24)==15 && !cpu.bus().softload_boot();
            const bool msrFC=calls && cond!=15 && (op&0x0ffffff0u)==0x0129f000u &&
                             (op&15)!=15;
            if (status && (tlbi || exceptionReturn || swi)) {
                size_t skip=SIZE_MAX;
                if (cond<CC_AL) {
                    a.ldr_w(3,R_ARM,off_cpsr());
                    a.msr_nzcv(3);
                    skip=a.b_cond(Cc(cond^1));
                }
                if (swi) {
                    a.mov_imm32(9,1);
                    a.str_w(9,23,offsetof(Chain,called_swi));
                }
                a.mov_reg(0,R_ARM,true);
                a.mov_imm32(1,insn); a.mov_imm32(2,cur);
                a.mov_imm64(9,reinterpret_cast<uintptr_t>(&system_exit));
                a.blr(9);
                a.add_i(26,26,1,false);
                a.sub_i(25,25,len+1,false);
                a.mov_imm32(22,0);
                a.br(28);
                ++len; cur+=4;
                if (skip!=SIZE_MAX) {
                    a.patch_here(skip);
                    continue;
                }
                set_pc=true; break;
            }
            if (status && insn==0xf57ff01fu) {
                a.strb(31,R_ARM,cpu.jit_reserved_off());
                ++len; cur+=4; continue;
            }
            const bool saved = (op & 0x0ffffff0u)==0x016ff000u && (op&15)!=15;
            const bool controlReg = (op & 0x0ffffff0u)==0x0121f000u && (op&15)!=15;
            const bool controlImm = (op & 0x0fffff00u)==0x0321f000u;
            const bool restore = op==0x01b0f00eu;
            if (status && cond!=15 && (saved || controlReg || controlImm || restore || msrFC)) {
                size_t skip=SIZE_MAX;
                if (cond!=CC_AL) {
                    a.ldr_w(3,R_ARM,off_cpsr());
                    a.msr_nzcv(3);
                    skip=a.b_cond(Cc(cond^1));
                }
                if (saved) {
                    // MSR SPSR_fsxc,Rm does not change the live processor mode.
                    a.ldr_w(1,R_ARM,off_reg(op&15));
                    a.str_w(1,R_ARM,off_cpsr()+4);
                } else {
                    if (restore) {
                        a.ldr_w(1,R_ARM,off_cpsr()+4);
                        a.ldr_w(2,R_ARM,off_reg(14));
                    } else {
                        // Only the control byte is writable, and only in privileged modes.
                        a.ldr_w(1,R_ARM,off_cpsr());
                        a.ubfm(3,1,0,4);
                        a.cmp_i(3,MODE_USR,false);
                        const auto user=a.b_cond(CC_EQ);
                        if (controlImm) a.mov_imm32(3,op&255);
                        else a.ldr_w(3,R_ARM,off_reg(op&15));
                        a.w(0x33001c61u); // BFI W1,W3,#0,#8
                        a.patch_here(user);
                        // Copyright (c) RISC OS Technologies 2026. All rights reserved.
                        // CPSR_fc writes the flags byte in both modes. The source
                        // can be banked, so sample it before status_exit changes mode.
                        if (msrFC) {
                            a.ldr_w(3,R_ARM,off_reg(op&15));
                            a.lsr_i(3,3,24);
                            a.w(0x33081c61u); // BFI W1,W3,#24,#8
                        }
                        a.mov_imm32(2,cur+4);
                    }
                    a.mov_reg(0,R_ARM,true);
                    a.mov_imm64(9,reinterpret_cast<uintptr_t>(&status_exit));
                    a.blr(9);
                    // Charge the executed prefix and suppress link training. Recheck
                    // Thumb, IRQs, privilege and mappings before the next fetch.
                    a.add_i(26,26,1,false);
                    a.sub_i(25,25,len+1,false);
                    a.mov_imm32(22,0);
                    a.br(28);
                }
                if (skip!=SIZE_MAX) a.patch_here(skip);
                ++len; cur+=4;
                if (!saved && cond==CC_AL) { set_pc=true; break; }
                continue;
            }
            // Read status without changing mode or interrupt state.
            if ((insn & 0xffbf0fffu)==0xe10f0000u && ((insn>>12)&15)!=15) {
                a.ldr_w(0,R_ARM,off_cpsr()+((insn&(1u<<22))?4:0));
                a.str_w(0,R_ARM,off_reg((insn>>12)&15));
                ++len; cur+=4; continue;
            }
            const bool neon=(insn&0xfe000000u)==0xf2000000u ||
                            (insn&0xff100000u)==0xf4000000u;
            const unsigned cp=(insn>>8)&15;
            const unsigned major=(insn>>24)&15;
            const bool vfp=cond!=15 && (cp==10 || cp==11) &&
                ((major==14 && (((insn>>12)&15)!=15 || (status && op==0x0ef1fa10u))) ||
                 ((major==12 || major==13) && (((insn>>16)&15)!=15 || literal_vldr(insn)) &&
                  (insn&0x0fe00000u)!=0x0c400000u));
            const bool half=cond!=15 && (insn&0x0e000090u)==0x00000090u &&
                ((insn&0x60)==0x20 || ((insn&0x60)!=0 && (insn&(1u<<20)))) &&
                ((insn>>12)&15)!=15 && ((insn>>16)&15)!=15;
            // Copyright (c) RISC OS Technologies 2026. All rights reserved.
            // Keep byte reservations at the exact guest address. A read
            // or write cache entry still describes at least an aligned word.
            static const bool widths=!getenv("A15_NO_BYTE_EXCLUSIVE");
            static const bool doubles=!getenv("A15_NO_DOUBLE_MOVE") &&
                                      !getenv("CoreV5TE_NO_VECTOR_JIT");
            const bool byteExclusive=widths && cond!=15 && ((insn>>16)&15)!=15 &&
                    ((insn>>12)&15)!=15 && ((op&0x0ff00fffu)==0x01d00f9fu ||
                    ((op&0x0ff00ff0u)==0x01c00f90u && (op&15)!=15));
            const bool moveDouble=doubles && cond!=15 && (op&0x0fe00fd0u)==0x0c400b10u &&
                    ((op>>12)&15)!=15 && ((op>>16)&15)!=15;
            const bool exclusive=byteExclusive || (cond!=15 && ((insn&0x0ff00fffu)==0x01900f9fu ||
                    (insn&0x0ff00ff0u)==0x01800f90u) && ((insn>>12)&15)!=15);
            // Only the side-effect-free data fault reads handled by CP15::read.
            const uint32_t faultReg=op&~0xf000u;
            const bool readFault=cpu.has_cp15() && cond!=15 && ((op>>12)&15)!=15 &&
                (faultReg==0x0e160f10u || faultReg==0x0e150f10u || faultReg==0x0e150f11u);
            if (neon || vfp || half || exclusive || readFault || moveDouble) {
                size_t skip=SIZE_MAX;
                if (cond<CC_AL) {
                    a.ldr_w(3,R_ARM,off_cpsr()); a.msr_nzcv(3);
                    skip=a.b_cond((Cc)(cond^1));
                }
                // A halfword can use the checked enclosing word when
                // naturally aligned. Keep odd halfwords on the slow path.
                size_t hit = SIZE_MAX;
                static const bool inline_half = !getenv("CoreV5TE_NO_INLINE_RAM") &&
                    !getenv("CoreV5TE_NO_SCALAR_CACHE") && !getenv("CoreV5TE_WWATCH");
                // An unshifted register offset is safe without writeback.
                const bool regHalf=(insn&0x01600f00u)==0x01000000u && (insn&15)!=15;
                if (inline_half && half && (regHalf || (insn & 0x01600000u) == 0x01400000u)) {
                    const bool load = insn & (1u<<20);
                    const unsigned rt = (insn>>12)&15, sh = (insn>>5)&3;
                    const unsigned imm = ((insn>>4)&0xf0) | (insn&15);
                    a.ldr_w(1,R_ARM,off_reg((insn>>16)&15));
                    if (regHalf) {
                        a.ldr_w(2,R_ARM,off_reg(insn&15));
                        if (insn & (1u<<23)) a.add_r(1,1,2,false);
                        else a.sub_r(1,1,2,false);
                    } else if (imm) {
                        if (insn & (1u<<23)) a.add_i(1,1,imm,false);
                        else a.sub_i(1,1,imm,false);
                    }
                    const unsigned bias = select_ram(a,load,1);
                    a.and_r(11,1,10,false);
                    // Clear the byte lane, retaining bit 0 on halfwords.
                    a.lsr_i(10,11,2);
                    a.lsl_i(10,10,2);
                    if (sh != 2) {
                        a.ubfm(11,11,0,0);
                        a.orr_r(10,10,11,false);
                    }
                    a.orr_r(10,10,13,true,SH_LSL,32);
                    a.cmp_r(9,10,true);
                    const auto miss = a.b_cond(CC_NE);
                    a.ldr_x(9,12,bias);
                    a.add_r(9,9,1,true);
                    if (load) {
                        if (sh == 2) { a.ldrb(0,9,0); a.sxtb(0,0); }
                        else { a.ldrh(0,9,0); if (sh == 3) a.sxth(0,0); }
                        a.str_w(0,R_ARM,off_reg(rt));
                    } else {
                        a.ldr_w(0,R_ARM,off_reg(rt));
                        a.strh(0,9,0);
                    }
                    hit = a.b();
                    a.patch_here(miss);
                }
                // Copyright (c) RISC OS Technologies 2026. All rights reserved.
                // Uniprocessor LDREX/STREX and byte variants. A checked
                // aligned RAM word can hit. Leave failed reservations and
                // all permission, device and SMC cases to op_synch.
                // Copyright (c) RISC OS Technologies 2026. All rights reserved.
                static const bool pair=!getenv("A15_NO_EXCLUSIVE_UPDATE");
                if (pair && exclusive && guard_ram && !jit_dbg() && !cpu.bus().softload_boot() &&
                    (insn&0xffb00fffu)==0xe1900f9fu) {
                    reservation_start=a.pos();
                    reservation_end=len+3;
                }
                if (exclusive && inline_half && ((insn>>16)&15)!=15 &&
                    ((insn&(1u<<20)) || (insn&15)!=15)) {
                    const bool load=insn&(1u<<20);
                    const unsigned rd=(insn>>12)&15;
                    a.ldr_w(1,R_ARM,off_reg((insn>>16)&15));
                    const unsigned bias=select_ram(a,load,1);
                    a.and_r(11,1,10,false);
                    if (byteExclusive) {
                        a.lsr_i(11,11,2); a.lsl_i(11,11,2);
                    }
                    a.orr_r(11,11,13,true,SH_LSL,32);
                    a.cmp_r(9,11,true);
                    const auto miss=a.b_cond(CC_NE);
                    a.ldr_x(9,12,bias); a.add_r(9,9,1,true);
                    size_t invalid=SIZE_MAX, different=SIZE_MAX;
                    if (load) {
                        if (byteExclusive) a.ldrb(0,9,0); else a.ldr_w(0,9,0);
                        a.str_w(1,R_ARM,cpu.jit_monitor_off());
                        a.mov_imm32(2,1);
                        a.strb(2,R_ARM,cpu.jit_reserved_off());
                    } else {
                        a.ldrb(2,R_ARM,cpu.jit_reserved_off());
                        invalid=a.cbz(2,false);
                        a.ldr_w(2,R_ARM,cpu.jit_monitor_off());
                        a.cmp_r(1,2,false); different=a.b_cond(CC_NE);
                        a.ldr_w(2,R_ARM,off_reg(insn&15));
                        if (byteExclusive) a.strb(2,9,0); else a.str_w(2,9,0);
                        a.mov_imm32(0,0);
                        a.strb(0,R_ARM,cpu.jit_reserved_off());
                    }
                    a.str_w(0,R_ARM,off_reg(rd));
                    hit=a.b();
                    if (!load) {a.patch_here(invalid); a.patch_here(different);}
                    a.patch_here(miss);
                }
                // Copyright (c) RISC OS Technologies 2026. All rights reserved.
                // VMOV Dm,Rt,Rt2 and its inverse are bit transfers. Keep
                // the normal lazy-context trap when FPEXC.EN is clear.
                if (moveDouble) {
                    const unsigned lo=(op>>12)&15, hi=(op>>16)&15;
                    const unsigned offset=8*((op&15)|((op>>1)&16));
                    a.mov_imm64(14,reinterpret_cast<uintptr_t>(&corev5te::vfp));
                    a.ldr_w(9,14,offsetof(VFP,fpexc)); a.ubfm(9,9,30,30);
                    const auto disabled=a.cbz(9,false);
                    if (op&(1u<<20)) {
                        a.ldr_w(0,14,offset); a.ldr_w(1,14,offset+4);
                        a.str_w(0,R_ARM,off_reg(lo)); a.str_w(1,R_ARM,off_reg(hi));
                    } else {
                        a.ldr_w(0,R_ARM,off_reg(lo)); a.ldr_w(1,R_ARM,off_reg(hi));
                        a.str_w(0,14,offset); a.str_w(1,14,offset+4);
                    }
                    hit=a.b();
                    a.patch_here(disabled);
                }
                // Resolve the attached CP15 at execution time. A block can
                // outlive a fault and the next abort will have different data.
                // MRC to PC and instruction fault registers are excluded above.
                if (readFault) {
                    a.ldr_x(9,R_ARM,cpu.jit_cp15_off());
                    const auto detached=a.cbz(9,true);
                    a.ldr_w(10,9,cpu.jit_data_fault_off(faultReg==0x0e160f10u));
                    a.str_w(10,R_ARM,off_reg((insn>>12)&15));
                    hit=a.b();
                    a.patch_here(detached);
                }
                static const bool vectors=!getenv("CoreV5TE_NO_VECTOR_JIT");
                static const bool ram=inline_half && !getenv("CoreV5TE_NO_VECTOR_RAM");
                if(vectors && (neon || vfp))
                    hit=vector_hit(a,insn,state_off_,ram,cur);
                a.mov_reg(0,R_ARM,true);
                a.mov_imm32(1,insn);
                a.mov_imm32(2,cur);
                a.mov_imm64(9,(uint64_t)&tramp_assist);
                a.blr(9);
                a.ldr_w(10,R_ARM,off_fault());
                exits.push_back(a.cbnz(10,false));
                if (half || exclusive || (neon && major==4) || (vfp && major!=14))
                    a.mov_imm32(24,1);
                if (hit != SIZE_MAX) a.patch_here(hit);
                if (skip!=SIZE_MAX) a.patch_here(skip);
                ++len; cur+=4;
                if (exclusive && len==reservation_end)
                    exclusive_update(a,cpu,words+len-3,state_off_,reservation_start,exits);
                if(len==tail_end && tail_hit!=SIZE_MAX){a.patch_here(tail_hit);tail_hit=SIZE_MAX;}
                continue;
            }
        }
        if (cond==15) break;

        size_t rollback = a.pos();
        bool ends = false;
        if (!emit_insn(a, insn, cur, exits, ends)) { a.code.resize(rollback); break; }
        len++;
        if (ends) {
            return_site=rollback;
            ready_link=early_link() && (insn&0x0e000000u)==0x0a000000u;
            set_pc = true;
            break;
        }
        cur += 4;
    }

    finish_lanes(); // block length limit or fetch fault
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Reuse a validated pointer across long runs with one invariant address.
    // Stay inside one instruction slice. Do not introduce a new access type,
    // allow a base write, or cross a flag change, branch or system operation.
    // The first 64 instructions remain the fault-aware fallback on a miss.
    static const bool longer = !getenv("A15_NO_LONG_RUNS") && !jit_dbg();
    if (longer && !out.body && guard_ram && pending==MAXLEN && loads+stores>=2) {
        const unsigned limit=MAXRUN-((pc&1023u)>>2);
        unsigned count=len;
        while (count<limit && (count<fetched || (readable && fetch()))) {
            const uint32_t word=words[count];
            RegisterOp next{};
            if ((word&0xff600fffu)==0xe5000000u && ((word>>16)&15)==base_reg) {
                const unsigned rt=(word>>12)&15;
                const bool read=word&(1u<<20);
                if (rt==15 || (read ? (!loads || rt==base_reg) : !stores)) break;
                next=read ? RegisterOp{RegisterOp::Load,rt,15,15,0}
                          : RegisterOp{RegisterOp::Store,15,rt,15,0};
            } else if (!next.decode(word) || next.dst==base_reg) break;
            ops[count++]=next;
        }
        extension=(count/MAXLEN-1)*MAXLEN;
    }
    commit_run(); // also on fetch faults and block length limits
#if defined(__aarch64__)
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Keep the emitted BX for both paths, including Thumb mode changes.
    // A failed probe re-enters the original first instruction.
    static const bool affine=!getenv("A15_NO_AFFINE") && native_media() &&
        !getenv("CoreV5TE_NO_VECTOR_JIT") && !getenv("CoreV5TE_NO_VECTOR_RAM");
    if(affine && len==21 && set_pc && return_site!=SIZE_MAX && !out.body &&
       arch_v7_ && guard_ram && !jit_dbg() && !cpu.bus().softload_boot() &&
       affine_block(words)) {
        A64 p;
        p.mov_reg(0,R_ARM,true);
        p.mov_imm64(9,reinterpret_cast<uintptr_t>(&affine_point));
        p.blr(9);
        const auto success=p.cbnz(0,false);
        p.patch_to(success,p.pos()+return_site);
        for(auto &site:exits)site+=p.pos();
        a.code.insert(a.code.begin(),p.code.begin(),p.code.end());
    }
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Look ahead only in this checked instruction slice. Account for both
    // blocks and retain all source words in the normal invalidation path.
    static const bool samples=!getenv("A15_NO_SAMPLE_LOOP") && !getenv("CoreV5TE_NO_CHAIN") &&
        !getenv("CoreV7_PCRING") && !getenv("CoreV7_NOJIT_LO") && !getenv("CoreV5TE_WWATCH");
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // CMP key,byte / BXEQ lr / LDRB byte,[ptr,#1]! / CMP byte,#0 / BNE.
    // Consume complete iterations from a checked read span. Preserve the
    // original BX for matching values, including instruction set changes.
    static const bool seek=!getenv("A15_NO_BYTE_SEEK") && !getenv("CoreV5TE_NO_SCALAR_CACHE");
    if(seek && samples && !out.body && arch_v7_ && guard_ram && !jit_dbg() &&
       !cpu.bus().softload_boot() && set_pc && len==2 && window.host &&
       (pc&1023)<=1024-20 && (words[0]&0xfff0fff0u)==0xe1500000u &&
       words[1]==0x012fff1eu && extended_done==SIZE_MAX) {
        while(fetched<5 && readable)readable=fetch();
        const unsigned key=words[0]>>16&15, byte=words[0]&15;
        if(fetched>=5 && key<15 && byte<15 && key!=byte &&
           (words[2]&0xfff0ffffu)==(0xe5f00001u|(byte<<12)) &&
           words[3]==(0xe3500000u|(byte<<16)) && words[4]==0x1afffffau) {
            const unsigned ptr=words[2]>>16&15;
            if(ptr<15 && ptr!=key && ptr!=byte) {
                using Cache=ARM::WordCache;
                constexpr auto table=offsetof(Cache,read);
                A64 p;
                p.ldr_w(1,R_ARM,off_reg(key));
                p.ldr_w(3,R_ARM,off_reg(byte));
                p.cmp_r(1,3,false);
                const auto found=p.b_cond(CC_EQ);
                p.cmp_i(25,5,false);
                const auto small=p.b_cond(CC_CC);
                p.ldr_w(0,R_ARM,off_reg(ptr));
                p.add_i(0,0,1,false);
                p.ldr_w(2,R_WORDS,offsetof(Cache,epoch));
                p.ubfm(4,0,Cache::shift,Cache::shift+Cache::index_bits(false)-1);
                p.add_r(4,R_WORDS,4,true,false,SH_LSL,5);
                p.ldr_x(5,4,table+offsetof(Cache::Entry,tag));
                p.ldr_w(7,4,table+offsetof(Cache::Entry,mask));
                p.ldr_x(8,4,table+offsetof(Cache::Entry,bias));
                p.lsr_i(7,7,2); p.lsl_i(7,7,2);
                p.and_r(6,7,0,false);
                p.orr_r(6,6,2,true,SH_LSL,32);
                p.cmp_r(5,6,true);
                const auto miss=p.b_cond(CC_NE);
                p.mov_imm32(9,0xffffffffu);
                p.eor_r(7,7,9,false);
                p.orr_r(7,7,0,false);
                const auto loop=p.pos();
                p.add_r(5,8,0,true);
                p.ldrb(3,5,0);
                p.sub_i(25,25,5,false); p.add_i(26,26,2,false);
                const auto nul=p.cbz(3,false);
                p.cmp_r(1,3,false);
                const auto hit=p.b_cond(CC_EQ);
                p.cmp_r(0,7,false);
                const auto edge=p.b_cond(CC_EQ);
                p.cmp_i(25,5,false);
                const auto stop=p.b_cond(CC_CC);
                p.add_i(0,0,1,false);
                p.patch_to(p.b(),loop);
                for(auto branch:{nul,hit,edge,stop})p.patch_here(branch);
                p.str_w(0,R_ARM,off_reg(ptr)); p.str_w(3,R_ARM,off_reg(byte));
                p.ldr_w(2,R_ARM,off_cpsr());
                p.cmp_i(3,0,false);
                p.mrs_nzcv(5); p.ubfm(2,2,0,27); p.orr_r(2,2,5,false);
                p.str_w(2,R_ARM,off_cpsr());
                p.mov_imm32(5,pc); p.mov_imm32(6,pc+20);
                p.csel(5,5,6,CC_NE,false);
                p.str_w(5,R_ARM,off_reg(15));
                p.add_i(25,25,2,false); p.sub_i(26,26,1,false);
                extended_done=p.b();
                for(auto branch:{found,small,miss})p.patch_here(branch);
                for(auto &site:exits)site+=p.pos();
                a.code.insert(a.code.begin(),p.code.begin(),p.code.end());
                extension=3;
            }
        }
    }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Paired post-increment reads. Accept a leading zero check, an
    // end pointer, or the conditional moves of a byte difference loop.
    static const bool strings=!getenv("A15_NO_STRING_LOOP");
    static const bool compare=!getenv("A15_NO_COMPARE");
    static const bool wide=compare && !getenv("A15_NO_COMPARE_WIDE");
    const bool guard=len==2 && words[1]>>24==0x0a;
    const bool bounded=compare && guard && (words[0]&0xfff0fff0u)==0xe1500000u;
    const bool guarded=guard && (bounded || (words[0]&0xfff0ffffu)==0xe3500000u);
    const bool subtract=compare && len==8 && words[7]==0x0a000001u;
    if(strings && samples && !out.body && arch_v7_ && guard_ram && !jit_dbg() &&
       !cpu.bus().softload_boot() && set_pc && window.host && (guarded || subtract) &&
       (pc&1023)<=1024-(guarded?24:40) && extended_done==SIZE_MAX) {
        const unsigned count=guarded?6:10, first=guarded?2:0;
        while(fetched<count && readable)readable=fetch();
        if(fetched>=count && (words[first]&0xfff00fffu)==0xe4d00001u &&
           (words[first+1]&0xfff00fffu)==0xe4d00001u &&
           words[count-1]==(guarded?0x0afffff9u:0x0afffff5u)) {
            const unsigned x=words[first]>>16&15, y=words[first+1]>>16&15;
            const unsigned u=words[first]>>12&15, v=words[first+1]>>12&15;
            const unsigned d=words[4]>>12&15, result=words[3]>>12&15;
            const unsigned used=(1u<<x)|(1u<<y)|(1u<<u)|(1u<<v);
            // The two conditional moves preserve result on an equal
            // nonzero pair. A zero first byte skips the last CMP and BEQ.
            const unsigned left=words[0]>>16&15, right=words[0]&15;
            const unsigned ptr=(left==x || left==y)?left:right;
            const unsigned limit=ptr==left?right:left;
            const bool shape=bounded ? (ptr==x || ptr==y) && limit!=15 &&
                    !(used&(1u<<limit)) :
                guarded ? u==left :
                d!=15 && result!=15 && d!=result && !(used&((1u<<d)|(1u<<result))) &&
                words[2]==(0xe3500000u|(u<<16)) && words[6]==words[2] &&
                words[3]==(0x01a00000u|(result<<12)|u) &&
                words[4]==(0xe0500000u|(u<<16)|(d<<12)|v) &&
                words[5]==(0x11a00000u|(result<<12)|d);
            const bool reversed=bounded && words[4]==(0xe1500000u|(v<<16)|u);
            if (shape && !(used&0x8000u) && __builtin_popcount(used)==4 &&
                (reversed || words[count-2]==(0xe1500000u|(u<<16)|v))) {
                using Cache=ARM::WordCache;
                constexpr auto table=offsetof(Cache,read);
                A64 p;
                size_t empty=SIZE_MAX;
                if(bounded) {
                    p.ldr_w(14,R_ARM,off_reg(limit));
                    p.ldr_w(15,R_ARM,off_reg(ptr));
                    p.sub_r(14,14,15,false);
                    empty=p.cbz(14,false);
                } else if(guarded) {
                    p.ldr_w(3,R_ARM,off_reg(u));
                    empty=p.cbz(3,false);
                }
                p.cmp_i(25,count,false);
                const auto short_run=p.b_cond(CC_CC);
                p.ldr_w(0,R_ARM,off_reg(x));
                p.ldr_w(1,R_ARM,off_reg(y));
                p.ldr_w(2,R_WORDS,offsetof(Cache,epoch));
                for(unsigned i=0;i<2;++i) {
                    p.ubfm(3+i,i,Cache::shift,Cache::shift+Cache::index_bits(false)-1);
                    p.add_r(3+i,R_WORDS,3+i,true,false,SH_LSL,5);
                    p.ldr_x(5+i,3+i,table+offsetof(Cache::Entry,tag));
                    p.ldr_w(7+i,3+i,table+offsetof(Cache::Entry,mask));
                    p.ldr_x(11+i,3+i,table+offsetof(Cache::Entry,bias));
                }
                // Even a single cached word covers four aligned bytes.
                // Compute each inclusive end from its actual permission mask.
                p.mov_imm32(9,0xffffffffu);
                for(unsigned i=0;i<2;++i) {
                    p.lsr_i(7+i,7+i,2); p.lsl_i(7+i,7+i,2);
                    p.and_r(3+i,7+i,i,false);
                    p.orr_r(3+i,3+i,2,true,SH_LSL,32);
                    p.eor_r(5+i,5+i,3+i,true);
                    p.eor_r(7+i,7+i,9,false);
                    p.orr_r(7+i,7+i,i,false);
                }
                p.orr_r(5,5,6,true);
                const auto miss=p.cbnz(5,true);
                p.ldr_w(2,R_ARM,off_cpsr());
                if(wide) {
                    // Skip equal runs in validated RAM. Leave a complete
                    // scalar iteration for register and NZCV reconstruction.
                    // X7/X8 hold inclusive guest access limits. Do not
                    // compute addr+8, which can overflow on the last page.
                    std::vector<size_t> scalar;
                    if(!bounded) p.mov_imm64(13,0x0101010101010101ull);
                    const auto chunk=p.pos();
                    p.cmp_i(25,9*count,false);
                    scalar.push_back(p.b_cond(CC_CC));
                    if(bounded) {
                        p.cmp_i(14,9,false);
                        scalar.push_back(p.b_cond(CC_CC));
                    }
                    p.sub_r(9,7,0,false);
                    p.sub_r(10,8,1,false);
                    p.cmp_i(9,8,false);
                    scalar.push_back(p.b_cond(CC_CC));
                    p.cmp_i(10,8,false);
                    scalar.push_back(p.b_cond(CC_CC));
                    p.add_r(5,11,0,true); p.add_r(6,12,1,true);
                    p.ldr_x(3,5,0); p.ldr_x(4,6,0);
                    p.eor_r(5,3,4,true);
                    if(!bounded) {
                        // Subtract one per byte. Any zero gives a high
                        // bit that was previously clear. Borrow can only
                        // add further candidates after an existing zero.
                        p.sub_r(6,3,13,true);
                        p.bic_r(6,6,3,true);
                        p.and_r(6,6,13,true,SH_LSL,7);
                        p.orr_r(5,5,6,true);
                    }
                    scalar.push_back(p.cbnz(5,true));
                    p.add_i(0,0,8,false); p.add_i(1,1,8,false);
                    if(bounded) p.sub_i(14,14,8,false);
                    p.sub_i(25,25,8*count,false); p.add_i(26,26,16,false);
                    p.patch_to(p.b(),chunk);
                    for(auto site:scalar)p.patch_here(site);
                }
                const auto loop=p.pos();
                p.add_r(5,11,0,true); p.add_r(6,12,1,true);
                p.ldrb(3,5,0); p.ldrb(4,6,0);
                p.sub_i(25,25,count,false); p.add_i(26,26,2,false);
                p.cmp_r(3,4,false);
                const auto unequal=p.b_cond(CC_NE);
                if(bounded) p.sub_i(14,14,1,false);
                const auto zero=p.cbz(bounded?14:3,false);
                p.cmp_r(0,7,false);
                const auto end_x=p.b_cond(CC_EQ);
                p.cmp_r(1,8,false);
                const auto end_y=p.b_cond(CC_EQ);
                p.cmp_i(25,count,false);
                const auto stop=p.b_cond(CC_CC);
                p.add_i(0,0,1,false); p.add_i(1,1,1,false);
                p.patch_to(p.b(),loop);
                for(auto branch:{unequal,zero,end_x,end_y,stop})p.patch_here(branch);
                p.add_i(0,0,1,false); p.add_i(1,1,1,false);
                p.str_w(0,R_ARM,off_reg(x)); p.str_w(1,R_ARM,off_reg(y));
                p.str_w(3,R_ARM,off_reg(u)); p.str_w(4,R_ARM,off_reg(v));
                if(subtract) {
                    p.sub_r(5,3,4,false);
                    p.str_w(5,R_ARM,off_reg(d));
                    const auto set=p.cbnz(5,false);
                    const auto keep=p.cbnz(3,false);
                    p.patch_here(set);
                    p.str_w(5,R_ARM,off_reg(result));
                    p.patch_here(keep);
                }
                p.cmp_r(reversed?4:3,reversed?3:4,false);
                p.mov_imm32(5,pc); p.mov_imm32(6,pc+count*4);
                p.csel(5,5,6,CC_EQ,false);
                if(subtract) {
                    const auto full=p.cbnz(3,false);
                    // The zero exit ran eight instructions and one block.
                    p.mov_reg(5,6,false);
                    p.add_i(25,25,2,false); p.sub_i(26,26,1,false);
                    p.cmp_i(3,0,false);
                    p.patch_here(full);
                }
                p.mrs_nzcv(7); p.ubfm(2,2,0,27); p.orr_r(2,2,7,false);
                p.str_w(2,R_ARM,off_cpsr());
                p.str_w(5,R_ARM,off_reg(15));
                // The common exit charges the first block.
                p.add_i(25,25,len,false); p.sub_i(26,26,1,false);
                extended_done=p.b();
                if(guarded)p.patch_here(empty);
                p.patch_here(short_run); p.patch_here(miss);
                for(auto &site:exits)site+=p.pos();
                a.code.insert(a.code.begin(),p.code.begin(),p.code.end());
                extension=count-len;
            }
        }
    }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Walk relative offsets while the current position differs from a
    // sentinel and the updated position is below a signed upper bound.
    // Keep only complete iterations within one validated read span.
    static const bool offsets=!getenv("A15_NO_OFFSET_WALK") &&
                              !getenv("CoreV5TE_NO_SCALAR_CACHE");
    if(offsets && samples && !out.body && arch_v7_ && guard_ram && !jit_dbg() &&
       !cpu.bus().softload_boot() && set_pc && len==2 && window.host &&
       (pc&1023)<=1024-24 && (words[0]&0xfff0fff0u)==0xe1500000u &&
       (words[1]>>24)==0x0a && extended_done==SIZE_MAX) {
        while(fetched<6 && readable)readable=fetch();
        if(fetched>=6 && words[5]==0xbafffff9u) {
            const unsigned x=words[0]>>16&15, sentinel=words[0]&15;
            const unsigned index=words[2]&15, delta=words[2]>>12&15, limit=words[4]&15;
            const unsigned regs=(1u<<x)|(1u<<sentinel)|(1u<<index)|(1u<<delta)|(1u<<limit);
            if(!(regs&0x8000u) && __builtin_popcount(regs)==5 &&
               words[2]==(0xe7900000u|(x<<16)|(delta<<12)|index) &&
               words[3]==(0xe0800000u|(x<<16)|(x<<12)|delta) &&
               words[4]==(0xe1500000u|(x<<16)|limit)) {
                using Cache=ARM::WordCache;
                constexpr auto table=offsetof(Cache,read);
                A64 p;
                p.ldr_w(0,R_ARM,off_reg(x));
                p.ldr_w(1,R_ARM,off_reg(sentinel));
                p.cmp_i(25,6,false);
                const auto short_run=p.b_cond(CC_CC);
                p.cmp_r(0,1,false);
                const auto found=p.b_cond(CC_EQ);
                p.ldr_w(2,R_ARM,off_reg(index));
                p.ldr_w(3,R_ARM,off_reg(limit));
                p.add_r(4,0,2,false);
                p.ubfm(5,4,Cache::shift,Cache::shift+Cache::index_bits(false)-1);
                p.add_r(5,R_WORDS,5,true,false,SH_LSL,5);
                p.ldr_w(6,R_WORDS,offsetof(Cache,epoch));
                p.ldr_x(7,5,table+offsetof(Cache::Entry,tag));
                p.ldr_w(8,5,table+offsetof(Cache::Entry,mask));
                p.ldr_x(9,5,table+offsetof(Cache::Entry,bias));
                // Low mask bits enforce aligned word access even if the
                // previous delta or base was not a multiple of four.
                p.and_r(10,4,8,false);
                p.orr_r(10,10,6,true,SH_LSL,32);
                p.cmp_r(10,7,true);
                const auto miss=p.b_cond(CC_NE);
                const auto loop=p.pos();
                p.add_r(11,9,4,true);
                p.ldr_w(12,11,0);
                p.add_i(26,26,2,false);
                p.sub_i(25,25,6,false);
                p.add_r(0,0,12,false);
                p.cmp_r(0,3,false);
                const auto reached=p.b_cond(CC_GE);
                p.cmp_r(0,1,false);
                const auto match=p.b_cond(CC_EQ);
                p.cmp_i(25,6,false);
                const auto stop=p.b_cond(CC_CC);
                p.add_r(4,0,2,false);
                p.and_r(11,4,8,false);
                p.cmp_r(11,7,false);
                p.patch_to(p.b_cond(CC_EQ),loop);
                for(auto branch:{reached,match,stop})p.patch_here(branch);
                p.str_w(0,R_ARM,off_reg(x));
                p.str_w(12,R_ARM,off_reg(delta));
                p.ldr_w(2,R_ARM,off_cpsr());
                p.cmp_r(0,3,false);
                p.mrs_nzcv(7); p.ubfm(2,2,0,27); p.orr_r(2,2,7,false);
                p.str_w(2,R_ARM,off_cpsr());
                p.mov_imm32(5,pc); p.mov_imm32(6,pc+24);
                p.csel(5,5,6,CC_LT,false);
                p.str_w(5,R_ARM,off_reg(15));
                p.add_i(25,25,2,false); p.sub_i(26,26,1,false);
                extended_done=p.b();
                for(auto branch:{short_run,found,miss})p.patch_here(branch);
                for(auto &site:exits)site+=p.pos();
                a.code.insert(a.code.begin(),p.code.begin(),p.code.end());
                extension=4;
            }
        }
    }

    if(samples && !out.body && arch_v7_ && guard_ram && !jit_dbg() && !cpu.bus().softload_boot() &&
       set_pc && len==3 && window.host && (pc&1023)<=1024-136 && words[0]==0xe49c8004u &&
       words[1]==0xe3580000u && words[2]==0x0a00001au) {
        while(fetched<34 && readable)readable=fetch();
        if(fetched>=34 && sample_loop(words)) {
            A64 p;
            p.mov_reg(0,R_ARM,true);
            p.mov_reg(1,25,false);
            p.mov_imm64(9,reinterpret_cast<uintptr_t>(&sample_pixels));
            p.blr(9);
            const auto miss=p.cbz(0,false);
            p.add_r(26,26,0,false,false,SH_LSL,1);
            p.sub_r(25,25,0,false,false,SH_LSL,5);
            p.sub_r(25,25,0,false,false,SH_LSL,1);
            // Common exit charges one block of three instructions.
            p.sub_i(26,26,1,false);
            p.add_i(25,25,3,false);
            extended_done=p.b();
            p.patch_here(miss);
            for(auto &site:exits)site+=p.pos();
            a.code.insert(a.code.begin(),p.code.begin(),p.code.end());
            extension=31;
        }
    }

#endif
    // Even an uncompilable block is cached (as body == nullptr) and must carry its
    // page: the interpreter step it stands for was chosen by reading that page,
    // so a write there has to drop this entry too.
    out.page0 = page0; out.page1 = page1;
    out.va_page0 = va_page0; out.va_page1 = va_page1;
    out.lo0 = lo0; out.hi0 = hi0; out.lo1 = lo1; out.hi1 = hi1;

    if (out.body) return; // revalidated translation, fresh page metadata above
    if (len == 0) { out.body = nullptr; out.guest_len = 0; return; }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Keep a simple register induction loop inside one native block. The
    // optional leading instruction must be a cache-line operation already
    // treated as a no-op by this core. No TLB, memory or control operations.
    // Match only after the normal decoder has validated the whole block,
    // preserving page tracking and the interpreter fallback on a fetch fault.
    static const bool loops = !getenv("A15_NO_INDUCTION") &&
        !getenv("CoreV5TE_NO_CHAIN") && !getenv("CoreV7_PCRING") &&
        !getenv("CoreV7_NOJIT_LO");
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Native bodies enter with remaining instructions in W25. Adjust the
    // accounting and relocate only outstanding exit fixups when prepending.
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    static const bool countdown=!getenv("A15_NO_COUNTDOWN") && !getenv("A15_NO_MEDIA_JIT");
    if (countdown && loops && arch_v7_ && set_pc && !jit_dbg() && use_runs &&
        extended_done==SIZE_MAX && !extension && (words[len-1]>>24)==0x1a) {
        A64 prefix;
        if (emit_countdown(prefix,words,len,state_off_)) {
            for (auto &site:exits) site+=prefix.pos();
            a.code.insert(a.code.begin(),prefix.code.begin(),prefix.code.end());
            ++countdowns_;
        }
    }
    // Two identical STMIA Rn! operations, TEQ Rn,Rm and BNE to the
    // first store. The list must be invariant across both writebacks.
    static const bool stores_ok=!getenv("A15_NO_STORE_PAIRS") &&
        !getenv("CoreV5TE_NO_BULK_TRANSFER");
    if (stores_ok && arch_v7_ && loops && guard_ram && !jit_dbg() && set_pc &&
        len==4 && words[3]==0x1afffffbu && words[0]==words[1] &&
        (words[0]&0xfff08000u)==0xe8a00000u && (words[0]&0x7fff)) {
        const unsigned base=(words[0]>>16)&15, end=words[2]&15;
        if (words[2]==(0xe1300000u|(base<<16)|end) && base!=end &&
            base!=15 && end!=15 && !(words[0]&(1u<<base))) {
            const auto batch=+[](ARM *c,uint32_t fields,unsigned budget) {
                return c->jit_store_prefix(fields,budget);
            };
            A64 prefix;
            prefix.mov_reg(0,R_ARM,true);
            prefix.mov_imm32(1,(words[0]&0xfffff)|(end<<20));
            prefix.mov_reg(2,25,false);
            prefix.mov_imm64(9,reinterpret_cast<uintptr_t>(batch));
            prefix.blr(9);
            prefix.add_r(26,26,0,false);
            prefix.sub_r(25,25,0,false,false,SH_LSL,2);
            for (auto &pos:exits) pos+=prefix.pos();
            a.code.insert(a.code.begin(),prefix.code.begin(),prefix.code.end());
        }
    }
    static const bool color_loops=!getenv("A15_NO_COLOR_LOOPS") &&
        !getenv("CoreV5TE_WWATCH") && !getenv("CoreV5TE_NO_SCALAR_CACHE");
    static const bool opaque=!getenv("A15_NO_OPAQUE");
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    static const bool table_rows=!getenv("A15_NO_TABLE_ROWS");
    if (len==19 && table_rows && set_pc && arch_v7_ && loops && guard_ram && color_loops && !jit_dbg()) {
        if (const uint64_t fields=table_row_fields(words)) {
            A64 prefix;
            prefix.mov_reg(0,R_ARM,true);
            prefix.mov_imm64(1,fields);
            prefix.mov_reg(2,25,false);
            prefix.mov_imm64(9,reinterpret_cast<uintptr_t>(&table_row_prefix));
            prefix.blr(9);
            prefix.add_r(26,26,0,false);
            // Retire nineteen instructions per complete trip.
            prefix.add_r(1,0,0,false,false,SH_LSL,1);
            prefix.sub_r(25,25,0,false,false,SH_LSL,4);
            prefix.sub_r(25,25,1,false);
            for (auto &pos:exits) pos+=prefix.pos();
            a.code.insert(a.code.begin(),prefix.code.begin(),prefix.code.end());
        }
    }
    static const bool triples=!getenv("A15_NO_TRIPLES");
    if ((len==10 || (len==9 && opaque) || (len==13 && triples)) && set_pc && arch_v7_ && loops && guard_ram && color_loops && !jit_dbg()) {
        if (const unsigned fields=len==13 ? triple_fields(words) : len==10 ? rgb_fields(words) : opaque_fields(words)) {
            A64 prefix;
            prefix.mov_reg(0,R_ARM,true);
            prefix.mov_imm32(1,fields);
            prefix.mov_reg(2,25,false);
            prefix.mov_imm64(9,reinterpret_cast<uintptr_t>(&rgb_prefix));
            prefix.blr(9);
            prefix.add_r(26,26,0,false);
            if (len==13) {
                // Charge 13 guest instructions per pixel, including BNE.
                prefix.add_r(1,0,0,false,false,SH_LSL,1);
                prefix.sub_r(25,25,0,false);
                prefix.sub_r(25,25,1,false,false,SH_LSL,2);
            } else {
                prefix.add_r(1,0,0,false,false,SH_LSL,len==10 ? 2 : 3);
                if (len==10) prefix.sub_r(25,25,1,false,false,SH_LSL,1);
                else prefix.sub_r(25,25,1,false,false,SH_LSL,0);
            }
            for (auto &pos:exits) pos+=prefix.pos();
            a.code.insert(a.code.begin(),prefix.code.begin(),prefix.code.end());
        }
    }

    if (loops && arch_v7_ && set_pc && (len==3 || len==4) && !jit_dbg()) {
        const uint32_t op=words[len-3], cmp=words[len-2], branch=words[len-1];
        const unsigned index=(op>>12)&15, step=op&15, limit=cmp&15;
        const unsigned cc=branch>>28;
        const unsigned mcr=words[0]&~0xf000u;
        const bool prefix=len==3 || (cpu.has_cp15() && ((words[0]>>12)&15)!=15 &&
                                      (mcr==0xee070f35u || mcr==0xee070f3eu));
        if (prefix && index!=15 && step!=15 && limit!=15 && step!=index && limit!=index &&
            op==(0xe0800000u|(index<<16)|(index<<12)|step) &&
            cmp==(0xe1500000u|(index<<16)|limit) && cc<CC_AL &&
            (branch&0x0fffffffu)==(0x0affffffu-len)) {
            a.clear(); exits.clear(); ready_link=false;
            a.ldr_w(0,R_ARM,off_reg(index));
            a.ldr_w(1,R_ARM,off_reg(step));
            a.ldr_w(2,R_ARM,off_reg(limit));
            // Copyright (c) RISC OS Technologies 2026. All rights reserved.
            // Advance only through iterations whose branches must be taken.
            // For BNE, the unsigned distance to the limit is cyclic: if the
            // two values are equal, the next possible match is 2^32 away.
            // For BLO the interval must be strictly increasing without wrap.
            // Keep the last iteration in the ordinary path for precise NZCV,
            // non-divisible strides and the instruction budget boundary.
            if (cc==CC_NE || cc==CC_CC) {
                size_t slow=SIZE_MAX;
                if (cc==CC_CC) {
                    a.cmp_r(0,2,false);
                    slow=a.b_cond(CC_CS);
                }
                a.sub_r(3,2,0,false);
                a.sub_i(3,3,1,false);
                // UDIV W3,W3,W1. A zero stride produces zero skipped trips.
                a.w(0x1ac10863u);
                a.sub_i(4,25,1,false);
                if (len==4) a.lsr_i(4,4,2);
                else {
                    a.mov_imm32(5,3);
                    a.w(0x1ac50884u); // UDIV W4,W4,W5
                }
                a.cmp_r(3,4,false);
                a.csel(3,3,4,CC_CC,false);
                a.madd(0,3,1,0,false);
                a.add_r(26,26,3,false);
                if (len==4) a.sub_r(25,25,3,false,false,SH_LSL,2);
                else {
                    a.add_r(4,3,3,false,false,SH_LSL,1);
                    a.sub_r(25,25,4,false);
                }
                if (slow!=SIZE_MAX) a.patch_here(slow);
            }
            const auto again=a.pos();
            a.add_r(0,0,1,false);
            a.cmp_r(0,2,false);
            const auto done=a.b_cond(Cc(cc^1));
            a.cmp_i(25,len,false);
            const auto budget=a.b_cond(CC_LE);
            // Charge each taken iteration here. The ordinary block tail
            // charges the final iteration, including on a budget exit.
            a.sub_i(25,25,len,false);
            a.add_i(26,26,1,false);
            a.patch_to(a.b(),again);
            a.patch_here(budget);
            a.cmp_r(0,2,false);
            a.patch_here(done);
            a.mrs_nzcv(3);
            a.ldr_w(4,R_ARM,off_cpsr());
            a.ubfm(4,4,0,27);
            a.orr_r(4,4,3,false);
            a.str_w(4,R_ARM,off_cpsr());
            a.str_w(0,R_ARM,off_reg(index));
            a.mov_imm32(5,pc);
            a.mov_imm32(6,pc+4*len);
            a.csel(5,5,6,Cc(cc),false);
            a.str_w(5,R_ARM,off_reg(15));
        }
    }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // MOVLS x,x,LSL #1 / CMP x,y,LSR #1 / BLS back. Only the first
    // shift depends on incoming flags. Every taken branch guarantees
    // another shift and a value no greater than 0x7fffffff before it.
    static const bool scale=!getenv("A15_NO_SCALE_LOOP");
    if (loops && scale && arch_v7_ && set_pc && len==3 && !jit_dbg() &&
        words[2]==0x9afffffcu && extended_done==SIZE_MAX) {
        const unsigned x=words[0]&15, y=words[1]&15;
        if (x<15 && y<15 && x!=y &&
            words[0]==(0x91a00080u|(x<<12)|x) &&
            words[1]==(0xe15000a0u|(x<<16)|y)) {
            a.clear(); exits.clear(); ready_link=false;
            a.ldr_w(0,R_ARM,off_reg(x));
            a.ldr_w(1,R_ARM,off_reg(y));
            a.ldr_w(2,R_ARM,off_cpsr());
            a.msr_nzcv(2);
            a.lsl_i(3,0,1);
            a.csel(0,3,0,CC_LS,false);
            a.lsr_i(1,1,1);
            a.cmp_r(0,1,false);
            const auto done=a.b_cond(CC_HI);
            // Zero (including a wrapped first shift) stays zero. Let
            // the normal block exit handle its continuing back edge.
            const auto zero=a.cbz(0,false);
            // Match top bits, then shift once more if still <= y/2.
            a.w(0x5ac01003u); // CLZ W3,W0
            a.w(0x5ac01024u); // CLZ W4,W1
            a.sub_r(3,3,4,false);
            a.lslv(4,0,3,false);
            a.add_i(5,3,1,false);
            a.cmp_r(4,1,false);
            a.csel(3,5,3,CC_LS,false);
            // Reserve the final trip for ordinary block accounting.
            a.sub_i(6,25,1,false);
            a.mov_imm32(7,3);
            a.w(0x1ac708c6u); // UDIV W6,W6,W7
            a.cmp_r(3,6,false);
            a.csel(3,3,6,CC_CC,false);
            a.lslv(0,0,3,false);
            a.add_r(26,26,3,false);
            a.add_r(4,3,3,false,false,SH_LSL,1);
            a.sub_r(25,25,4,false);
            a.patch_here(done);a.patch_here(zero);
            a.cmp_r(0,1,false);
            a.mrs_nzcv(3);
            a.ubfm(2,2,0,27);
            a.orr_r(2,2,3,false);
            a.str_w(2,R_ARM,off_cpsr());
            a.str_w(0,R_ARM,off_reg(x));
            a.mov_imm32(5,pc);
            a.mov_imm32(6,pc+12);
            a.csel(5,5,6,CC_LS,false);
            a.str_w(5,R_ARM,off_reg(15));
        }
    }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // A two-word dividend shifts into a restoring subtraction. The
    // quotient accumulates the comparison carries until its marker exits.
    static const bool carry_div=!getenv("A15_NO_CARRY_DIV");
    if(loops && carry_div && arch_v7_ && set_pc && len==6 && !jit_dbg() &&
       words[5]==0x3afffff9u && extended_done==SIZE_MAX) {
        const unsigned lo=words[0]&15,hi=words[1]&15,den=words[2]&15,q=words[4]&15;
        const auto triple=[](unsigned r){ return (r<<16)|(r<<12)|r; };
        if(lo<15 && hi<15 && den<15 && q<15 && lo!=hi && lo!=den && lo!=q &&
           hi!=den && hi!=q && den!=q &&
           words[0]==(0xe0900000u|triple(lo)) &&
           words[1]==(0xe0a00000u|triple(hi)) &&
           words[2]==(0xe1500000u|(hi<<16)|den) &&
           words[3]==(0x20400000u|(hi<<16)|(hi<<12)|den) &&
           words[4]==(0xe0b00000u|triple(q))) {
            a.clear();exits.clear();ready_link=false;
            a.ldr_w(0,R_ARM,off_reg(lo)); a.ldr_w(1,R_ARM,off_reg(hi));
            a.ldr_w(2,R_ARM,off_reg(den)); a.ldr_w(3,R_ARM,off_reg(q));
            // The first iteration can be part of a preceding block.
            // Count remaining shifts before the marker reaches bit 31.
            // Require a bounded remainder so doubling it cannot wrap.
            const auto empty=a.cbz(3,false);
            a.w(0x5ac01066u); // CLZ W6,W3
            const auto last=a.cbz(6,false);
            a.add_r(7,6,6,false,false,SH_LSL,1);
            a.lsl_i(7,7,1);
            a.cmp_r(25,7,false);
            const auto partial=a.b_cond(CC_LE);
            a.cmp_r(1,2,false);
            const auto overflow=a.b_cond(CC_CS);
            a.mov_imm32(5,0x80000000u);
            const auto low_only=a.cbz(1,false);
            a.cmp_r(2,5,false);
            const auto wide=a.b_cond(CC_HI);
            a.patch_here(low_only);
            a.orr_r(4,0,1,true,SH_LSL,32);
            a.mov_imm32(5,32);
            a.sub_r(5,5,6,false);
            a.lsrv(4,4,5,true);
            a.lslv(5,3,6,false);
            a.w(0x9ac20883u); // UDIV X3,X4,X2
            a.w(0x1b029061u); // MSUB W1,W3,W2,W4
            a.orr_r(3,3,5,false);
            a.lslv(0,0,6,false);
            a.sub_r(25,25,7,false); a.add_r(26,26,6,false);
            for(auto site:{empty,last,partial,overflow,wide})a.patch_here(site);
            // Finish the last round explicitly to obtain all four flags.
            // This also handles arbitrary initial markers and zero divisors.
            const auto again=a.pos();
            a.add_r(0,0,0,false,true);
            a.adc(1,1,1,false);
            a.sub_r(4,1,2,false,true);
            a.csel(1,4,1,CC_CS,false);
            a.adc(3,3,3,false,true);
            const auto done=a.b_cond(CC_CS);
            a.mrs_nzcv(6);
            a.cmp_i(25,6,false);
            const auto stop=a.b_cond(CC_LE);
            a.sub_i(25,25,6,false); a.add_i(26,26,1,false);
            a.patch_to(a.b(),again);
            a.patch_here(done);
            a.mrs_nzcv(6);
            a.mov_imm32(5,pc+24);
            const auto finish=a.b();
            a.patch_here(stop);
            a.mov_imm32(5,pc);
            a.patch_here(finish);
            a.ldr_w(4,R_ARM,off_cpsr()); a.ubfm(4,4,0,27);
            a.orr_r(4,4,6,false); a.str_w(4,R_ARM,off_cpsr());
            a.str_w(0,R_ARM,off_reg(lo)); a.str_w(1,R_ARM,off_reg(hi));
            a.str_w(3,R_ARM,off_reg(q)); a.str_w(5,R_ARM,off_reg(15));
        }
    }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // A restoring remainder loop compares the dividend to a shifted
    // divisor, subtracts when possible, then halves the divisor.
    static const bool divide = !getenv("A15_NO_REMAINDER");
    if (loops && divide && arch_v7_ && set_pc && len==5 && !jit_dbg() &&
        words[4]==0x2afffffau && extended_done==SIZE_MAX) {
        const unsigned value=(words[0]>>16)&15, shifted=words[0]&15, base=words[3]&15;
        if (value<15 && shifted<15 && base<15 && value!=shifted &&
            shifted!=base && value!=base &&
            words[0]==(0xe1500000u|(value<<16)|shifted) &&
            words[1]==(0x20400000u|(value<<16)|(value<<12)|shifted) &&
            words[2]==(0xe1a000a0u|(shifted<<12)|shifted) &&
            words[3]==(0xe1500000u|(shifted<<16)|base)) {
            a.clear(); exits.clear(); ready_link=false;
            a.ldr_w(0,R_ARM,off_reg(value));
            a.ldr_w(1,R_ARM,off_reg(shifted));
            a.ldr_w(2,R_ARM,off_reg(base));
            // Use UDIV only if shifted == base << k without lost bits,
            // value < 2*shifted and all k taken branches fit the budget.
            // The tail accounts for the final comparison and branch.
            const auto zero=a.cbz(2,false);
            a.lsr_i(3,0,1);
            a.cmp_r(3,1,false);
            const auto large=a.b_cond(CC_CS);
            a.w(0x5ac01043u); // CLZ W3,W2
            a.w(0x5ac01024u); // CLZ W4,W1
            a.sub_r(3,3,4,false);
            a.cmp_i(3,31,false);
            const auto invalid=a.b_cond(CC_HI);
            a.lslv(4,2,3,false);
            a.cmp_r(4,1,false);
            const auto uneven=a.b_cond(CC_NE);
            a.add_r(4,3,3,false,false,SH_LSL,2);
            a.cmp_r(25,4,false);
            const auto partial=a.b_cond(CC_LE);
            a.w(0x1ac20805u); // UDIV W5,W0,W2
            a.w(0x1b0280a0u); // MSUB W0,W5,W2,W0
            a.add_r(26,26,3,false);
            a.sub_r(25,25,4,false);
            a.lsr_i(1,2,1);
            const auto finish=a.b();
            for (auto site:{zero,large,invalid,uneven,partial}) a.patch_here(site);
            const auto again=a.pos();
            a.sub_r(3,0,1,false,true);
            a.csel(0,3,0,CC_CS,false);
            a.lsr_i(1,1,1);
            a.cmp_r(1,2,false);
            const auto end=a.b_cond(CC_CC);
            a.cmp_i(25,5,false);
            const auto stop=a.b_cond(CC_LE);
            a.sub_i(25,25,5,false);
            a.add_i(26,26,1,false);
            a.patch_to(a.b(),again);
            a.patch_here(finish);a.patch_here(end);a.patch_here(stop);
            a.cmp_r(1,2,false);
            a.mrs_nzcv(3);
            a.ldr_w(4,R_ARM,off_cpsr());
            a.ubfm(4,4,0,27);
            a.orr_r(4,4,3,false);
            a.str_w(4,R_ARM,off_cpsr());
            a.str_w(0,R_ARM,off_reg(value));
            a.str_w(1,R_ARM,off_reg(shifted));
            a.mov_imm32(5,pc);
            a.mov_imm32(6,pc+20);
            a.csel(5,5,6,CC_CS,false);
            a.str_w(5,R_ARM,off_reg(15));
        }
    }

    if (!set_pc) { a.mov_imm32(0, cur); a.str_w(0, R_ARM, off_reg(15)); }  // fallthrough PC
    if (extended_done!=SIZE_MAX) { a.patch_here(extended_done); ready_link=false; }
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Preserve the entire precise implementation as the miss path. A hit
    // rejoins just before the shared instruction accounting and exit checks.
    static const bool resident=!getenv("A15_NO_RESIDENT") && !getenv("A15_NO_MEDIA_JIT");
    if (resident && guard_ram && arch_v7_ && use_runs && !jit_dbg() &&
        set_pc && !extension && len>=12 && !cpu.bus().softload_boot() &&
        (words[len-1]&0x0f000000u)==0x0a000000u) {
        A64 prefix;
        if (emit_read_block(prefix,words,len,pc,state_off_,a.pos())) {
            for (auto &site:exits) site+=prefix.pos();
            a.code.insert(a.code.begin(),prefix.code.begin(),prefix.code.end());
            ready_link=false; // checked prefix commits the destination from W15
            ++read_blocks_;
        }
    }
    // Fault exits bypass this accounting and charge one in run().
    a.add_i(26,26,1,false);
    a.sub_i(25,25,len,false,true);
    exits.push_back(a.b_cond(CC_LE));
    exits.push_back(a.cbnz(24,false));
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // A guest B or BL back to this exact entry needs no target
    // lookup. Respect device, write, budget and fault exits above. Check
    // the actual PC so both outcomes of a conditional branch stay valid,
    // including when a specialized loop emitter replaced the normal body.
    static const bool direct=!getenv("A15_NO_BACKEDGE") &&
        !getenv("CoreV5TE_NO_CHAIN") && !getenv("CoreV7_PCRING") &&
        !getenv("CoreV7_NOJIT_LO") && !getenv("CoreV5TE_WWATCH");
    if (direct && arch_v7_ && set_pc && !jit_dbg() &&
        (words[len-1]&0x0e000000u)==0x0a000000u && (words[len-1]>>28)!=15 &&
        (words[len-1]&0xffffffu)==((0u-len-1)&0xffffffu)) {
        if (!ready_link) a.ldr_w(11,R_ARM,off_reg(15));
        a.mov_imm32(12,pc);
        a.cmp_r(ready_link ? 0 : 11,12,false);
        a.patch_to(a.b_cond(CC_EQ),0);
    }
    // B and BL store the selected PC from W0. Reuse it only when
    // every non-faulting path ends in the ordinary branch emitter.
    if (!ready_link) {
        read_link(a);
        a.ldr_w(11,R_ARM,off_reg(15));
    }
    const unsigned next_pc=ready_link ? 0 : 11;
    a.cmp_r(10,next_pc,false);
    const auto alternate = a.b_cond(CC_NE);
    const auto linked = a.pos();
    if (!empty_slot_links()) exits.push_back(a.cbz(9,true));
    a.ldr_x(10,9,offsetof(Block,body));
    exits.push_back(a.cbz(10,true));
    a.mov_reg(22,9,true);
    a.br(10);
    a.patch_here(alternate);
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // read_link fetched both guest PCs. On the alternate edge X10 is
    // still intact and the target came from a W register write. Compare
    // its zero-extended value with the upper half of that same pair.
    static const bool packed_target=!getenv("A15_NO_PACKED_TARGET");
    if (packed_target) {
        a.ldr_x(9,22,offsetof(Block,alternate));
        a.sub_r(31,next_pc,10,true,true,SH_LSR,32);
    } else {
        a.ldr_w(10,22,offsetof(Block,alternate_pc));
        a.ldr_x(9,22,offsetof(Block,alternate));
        a.cmp_r(10,next_pc,false);
    }
    a.patch_to(a.b_cond(CC_EQ),linked);

    for (size_t e : exits) a.patch_here(e);
    a.br(28); // Common return path, including faults.

    void* p = buf_.commit(a.code.data(), a.code.size());
    if (!p) { flush(); p = buf_.commit(a.code.data(), a.code.size()); }
    if (!p) { out.body = nullptr; out.guest_len = 0; return; }
    out.body = p;
    len+=extension; // Revalidate every word reachable through the extended path.
    out.guest_len = len;
    // If the arena fills first, keep executing fresh blocks normally.
    // Never wrap an offset while any entry of this generation is live.
    if (len <= source_capacity - source_used_) {
        if (!matches(saved)) bucket.older = saved;
        saved.offset = source_used_;
        saved.generation = translation_generation_;
        saved.pc = pc;
        saved.v7 = arch_v7_;
        saved.cp15 = cpu.has_cp15();
        saved.body = out.body;
        saved.len = len;
        for (unsigned i=0; i<len; ++i) source_[source_used_++] = words[i];
    }
    compiled_++;
}

// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// The full block key occupies 41 bits. A mapping flush retires every
// fast slot at once. Clear storage before the 23-bit stamp repeats.
static uint64_t tagged_key(uint64_t key,uint64_t epoch)
{
    return key | (epoch<<41);
}

Block* Jit::get_block(ARM& cpu, uint32_t pc, bool priv)
{
    uint64_t key = ((uint64_t) (cpu.jit_contextid() & 0xffu) << 33) |
                   ((uint64_t) pc << 1) | (priv ? 1u : 0u);
    Hot &h=hot_[BlockHash{}(key) & (hot_.size()-1)];
    const auto tag=tagged_key(key,epoch_);
    if (h.key == tag && h.block) return h.block;
    auto it = cache_.find(key);
    if (it != cache_.end() && !it->second.retired) {
        h = {tag, &it->second}; return h.block;
    }
    Block blk;
    translate(cpu, pc, blk);
    if (empty_slot_links()) {
        static Block empty;
        blk.next=blk.alternate=&empty;
    }
    // Translation may have flushed the entire map. Look up again here.
    // Refill only after checking fetch permissions and all source words.
    auto res = cache_.insert_or_assign(key, blk);
    if (!res.second) --retired_;
    const auto revoke_noncode = [this](uint32_t lo, uint32_t hi) {
        if (hi <= lo) return;
        for (uint32_t p = lo & ~(kDirtyGranule - 1); p < hi; p += kDirtyGranule)
            noncode_granules_.erase(p);
    };
    revoke_noncode(blk.lo0, blk.hi0);
    revoke_noncode(blk.lo1, blk.hi1);
    // Index AFTER translate: translate may have flushed (buffer full), which
    // clears the index, so indexing earlier would leave a dangling entry.
    page_index_[blk.page0].push_back(key);
    if (blk.page1 != blk.page0) page_index_[blk.page1].push_back(key);
    va_page_index_[blk.va_page0].push_back(key);
    if (blk.va_page1 != blk.va_page0) va_page_index_[blk.va_page1].push_back(key);
    h = {tagged_key(key,epoch_), &res.first->second};
    return h.block;
}

void Jit::erase_block(ARM& cpu, uint64_t key)
{
    Hot &h=hot_[BlockHash{}(key) & (hot_.size()-1)];
    if (h.key == tagged_key(key,epoch_)) h = {};
    auto it = cache_.find(key);
    if (it == cache_.end()) return;
    const Block blk = it->second;
    const auto erase_key = [key](auto& index, uint32_t page) {
        auto it=index.find(page);
        if (it==index.end()) return;
        auto &keys=it->second;
        for (auto &slot : keys) {
            if (slot!=key) continue;
            slot=keys.back();
            keys.pop_back();
            if (keys.empty()) index.erase(it);
            return;
        }
    };
    erase_key(page_index_, blk.page0);
    if (blk.page1 != blk.page0) erase_key(page_index_, blk.page1);
    erase_key(va_page_index_, blk.va_page0);
    if (blk.va_page1 != blk.va_page0) erase_key(va_page_index_, blk.va_page1);
    // A local invalidation must not break chains on unrelated pages.
    // Block pointers remain stable through unordered_map rehash.
    it->second = Block{};
    it->second.retired = true;
    ++retired_;
    blocks_dropped_++;
    if (page_index_.find(blk.page0) == page_index_.end()) cpu.jit_unmark_code_page(blk.page0);
    if (blk.page1 != blk.page0 && page_index_.find(blk.page1) == page_index_.end())
        cpu.jit_unmark_code_page(blk.page1);
}

void Jit::invalidate_addr(ARM& cpu, uint32_t pa)
{
    if (noncode_granules_.find(pa) != noncode_granules_.end()) return;
    // Snapshot the keys before erase_block swaps out entries from both
    // indices. A block that straddles two pages belongs to both lists.
    const uint32_t page = pa & ~0xfffu;
    inval_keys_.clear();
    auto found = page_index_.find(page);
    if (found != page_index_.end()) inval_keys_ = found->second;

    bool any_left = false;
    for (uint64_t key : inval_keys_) {
        auto blk = cache_.find(key);
        if (blk == cache_.end()) continue;
        // ONLY blocks whose own instructions contain the written byte. Dropping
        // every block in the page throws away code that merely shares a page
        // with the write - which is most of them, because the guest writes data
        // next to code constantly (SpriteExtend compiles plotters into the RMA
        // and then writes sprite data around them).
        if (!blk->second.covers(pa, pa + kDirtyGranule)) { any_left = true; continue; }

        erase_block(cpu, key);
    }
    // Every overlapping block was removed, so this granule now has no code.
    // Bound the hint cache; evicting a hint only causes another safe scan.
    if (noncode_granules_.size() >= 65536) noncode_granules_.clear();
    noncode_granules_.insert(pa);
    if (any_left) { pages_inval_++; return; }   // page still holds live code
    // No block is compiled from this page any more, so the bus can stop
    // reporting writes to it. Without this the marked set only ever grows and
    // ordinary data writes near long-dead code keep costing invalidations.
    if (page_index_.find(page) == page_index_.end()) cpu.jit_unmark_code_page(page);
    pages_inval_++;
}

void Jit::invalidate_va(ARM& cpu, uint32_t va)
{
    const uint32_t page = va & ~0xfffu;
    inval_keys_.clear();
    auto found = va_page_index_.find(page);
    if (found != va_page_index_.end()) inval_keys_ = found->second;
    for (uint64_t key : inval_keys_) erase_block(cpu, key);
    pages_inval_++;
}

void Jit::invalidate_mappings()
{
    ++epoch_;
    noncode_granules_.clear();
    if (!(epoch_ & ((1ull<<23)-1))) for (auto &h : hot_) h = {};
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // During early MMU setup a generation can contain only a few dozen
    // blocks. On libc++ clear() zeros the entire reserved bucket array.
    // Erase occupied nodes individually for sparse generations. No node
    // survives either path and both preserve capacity for the desktop.
    static const bool sparse = !getenv("A15_NO_SPARSE_RESET");
    const auto discard = [](auto &map) {
        if (sparse && map.size() <= map.bucket_count() / 256) {
            while (!map.empty()) map.erase(map.begin());
        } else map.clear();
    };
    discard(cache_);
    retired_ = 0;
    discard(page_index_);
    discard(va_page_index_);
}

void Jit::flush()
{
    invalidate_mappings();
    // Retire all code before recycling the buffer. Touch the entire
    // table only on wrap, so no old pointer can become valid again.
    source_used_ = 0;
    if (!++translation_generation_) {
        for (auto& t : translations_) t.recent.generation = t.older.generation = 0;
        translation_generation_ = 1;
    }
    buf_.reset();
    if (buf_.ok()) build_entry();
}

int Jit::run(ARM& cpu, int budget)
{
    if (!have_off_) { state_off_ = cpu.jit_state_off(); have_off_ = true; }
    cpu.jit_begin_words();
    Block *previous = nullptr;
    uint64_t previous_epoch = 0;
    static const bool links = !getenv("CoreV5TE_NO_CHAIN") &&
        !getenv("CoreV7_PCRING") && !getenv("CoreV7_NOJIT_LO");

    // Resolve diagnostic switches once outside the per-block dispatch loop.
    static const bool pcring = getenv("CoreV7_PCRING") != nullptr;
    static const uint32_t njlo = getenv("CoreV7_NOJIT_LO") ? (uint32_t) strtoul(getenv("CoreV7_NOJIT_LO"), nullptr, 16) : 0;
    static const uint32_t njhi = getenv("CoreV7_NOJIT_HI") ? (uint32_t) strtoul(getenv("CoreV7_NOJIT_HI"), nullptr, 16) : 0;
    static const bool profile = getenv("CoreV5TE_JIT_FALLBACK_PROFILE") != nullptr;
    int executed = 0;
    unsigned fallback_checks = 0;
    // Host SWIs (especially accelerated rendering) can do substantial work
    // while retiring a single guest instruction. Let the caller poll devices
    // after 1 ms instead of waiting for a large instruction budget to expire.
    const auto deadline = std::chrono::steady_clock::now()+std::chrono::milliseconds(1);
    while (executed < budget) {
        // A native LDR/LDM into PC can return to a Thumb caller.
        if (cpu.arch_v7() && (cpu.reg(15) & 1)) {
            cpu.set_reg(15, cpu.reg(15) & ~1u);
            cpu.set_cpsr_raw(cpu.cpsr() | PSR_T);
        }
        if (cpu.take_pending_irq()) { previous = nullptr; cpu.jit_forget_words(); executed++; continue; }

        // Thumb fetches through the MMU on every step. Drain pending native
        // code invalidations before the next ARM block, once per short burst.
        // step() still checks IRQs each instruction. Keep PC tracing exact.
        if (!pcring && cpu.arch_v7() && (cpu.cpsr() & PSR_T) && !cpu.jit_priv()) {
            previous = nullptr;
            cpu.jit_forget_words();
            executed += cpu.jit_thumb_run(std::min(64,budget-executed));
            if (std::chrono::steady_clock::now() >= deadline) break;
            continue;
        }
        uint32_t g = cpu.jit_gen(), f = cpu.jit_fcse();
        if (g != last_gen_ || f != last_fcse_) { invalidate_mappings(); cpu.jit_clear_code_pages(); last_gen_ = g; last_fcse_ = f; flushes_gen_++; }
        // A TLB invalidate-by-MVA can replace the mapping at an application
        // slot without changing any physical code page. Remove blocks keyed by
        // precisely that virtual page before executing another cached block.
        tlb_pages_.clear();
        if (cpu.jit_take_tlb_invalidations(tlb_pages_)) {
            for (uint32_t va : tlb_pages_) invalidate_va(cpu, va);
        } else {
            invalidate_mappings(); cpu.jit_clear_code_pages(); flushes_gen_++;
        }
        // A page we compiled from was just written (SMC). Also reset the "hot
        // page" tracking, not just the block cache: without it, a page stays
        // marked forever once anything was ever compiled from it, even long after
        // that block was evicted - so the marked set only grows for the life of
        // the process, and eventually ordinary data writes near old, long-gone
        // code start flushing constantly (measured: ~13x more blocks compiled
        // than executed instructions, and MIPS dropped BELOW the interpreter).
        if (cpu.jit_code_dirty()) {
            dirty_pages_.clear();
            if (cpu.jit_take_dirty_pages(dirty_pages_)) {
                // Normal case: drop only the blocks whose source page changed.
                for (uint32_t a : dirty_pages_) invalidate_addr(cpu, a);
            } else {
                // The bus could not name every page that changed (too many, or
                // it does not track pages at all), so nothing compiled can be
                // trusted.
                flush(); cpu.jit_clear_code_pages(); flushes_smc_++;
            }
        }

        // Bound retained slots under heavy address-space churn. Only
        // release nodes here, between native chains and outside index walks.
        if (retired_ >= 32768) {
            invalidate_mappings();
            cpu.jit_clear_code_pages();
            ++flushes_gen_;
        }
        uint32_t pc = cpu.reg(15);
        // Diagnostic: block-PC ring dumped at exit (CoreV7_PCRING) — captures the
        // loop the guest is stuck in at full JIT speed, no slow interpreter needed.
        // Cache the getenv: this is every JIT dispatch, and a live getenv here
        // was measured at ~55% of Jit::run samples.
        if (pcring) {
            static uint32_t ring[512]; static uint64_t ri = 0;
            ring[ri++ & 511] = pc;
            // Dump inline every 128M block-executions (reliable, unlike atexit).
            // The LAST dump printed captures the loop the guest is stuck in.
            // Trap: dump the ring the moment the guest branches to a given PC
            // (CoreV7_TRAPPC=<hex>) - names who jumped to a bad target.
            static uint32_t trap = getenv("CoreV7_TRAPPC") ? (uint32_t) strtoul(getenv("CoreV7_TRAPPC"), nullptr, 16) : 0;
            static int trapped = 0;
            if (trap && pc == trap && trapped < 3) {
                trapped++;
                fprintf(stderr, "\n== TRAP pc=%08X: preceding blocks ==\n", pc);
                for (uint32_t k = 0; k < 48; k++)
                    fprintf(stderr, " %08X", ring[(uint32_t)((ri - 48 + k) & 511)]);
                fprintf(stderr, "\n"); fflush(stderr);
            }
            if ((ri & 0x7FFFFFFull) == 0) {
                fprintf(stderr, "\n== PC ring @%lluM blocks == cpsr=%08X (I=%d F=%d mode=%02X)\n",
                        (unsigned long long)(ri >> 20), cpu.cpsr(),
                        (cpu.cpsr() >> 7) & 1, (cpu.cpsr() >> 6) & 1, cpu.cpsr() & 0x1f);
                for (uint32_t k = 0; k < 512; k++)
                    fprintf(stderr, " %08X", ring[(uint32_t)((ri - 512 + k) & 511)]);
                fprintf(stderr, "\n"); fflush(stderr);
            }
        }
        // Diagnostic: force the interpreter for a PC window (CoreV7_NOJIT_LO/HI),
        // so exec()-level probes fire there while the rest of the guest stays JITted.
        if ((cpu.arch_v7() && (cpu.cpsr() & PSR_T)) || (njlo && pc >= njlo && pc <= njhi)) {
            previous = nullptr; cpu.jit_forget_words();
            cpu.step(); executed++;
            if ((++fallback_checks&63u)==0 && std::chrono::steady_clock::now() >= deadline) break;
            continue;
        }
        Block* b = get_block(cpu, pc, cpu.jit_priv());
        if (!b || !b->body) {
            if (profile && b) ++fallback_profile_[((uint64_t)pc<<32)|b->first_insn];
            previous = nullptr; cpu.jit_forget_words();
            cpu.step(); executed++;
            if (((b && b->interpreted_swi) || (++fallback_checks&63u)==0) &&
                std::chrono::steady_clock::now() >= deadline) break;
            continue;
        }
        // Only compiled, non-faulting blocks can train a link. They
        // cannot change ASID, mode or interrupt masks. Status exits clear
        // chain.last. Device calls force a return.
        if (links && previous && previous_epoch == epoch_ && previous->body) {
            if (previous->next_pc != pc) {
                previous->alternate = previous->next;
                previous->alternate_pc = previous->next_pc;
            }
            previous->next = b;
            previous->next_pc = pc;
        }
        const int left = budget - executed;
        Chain chain{b, left, 0};
        enter_(&cpu, &chain, &cpu.jit_words());
        const bool fault = cpu.jit_take_fault();
        const unsigned blocks = chain.blocks + unsigned(fault);
        executed_blocks_ += blocks;
        chained_ += blocks - 1;
        executed += left - chain.remaining + int(fault);
        previous = fault ? nullptr : chain.last;
        previous_epoch = epoch_;
        if (fault) cpu.jit_forget_words();
        if (chain.called_swi && std::chrono::steady_clock::now() >= deadline) break;
    }
    return executed;
}

} // namespace corev5te
