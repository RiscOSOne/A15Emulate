// SPDX-License-Identifier: CDDL-1.0
// Copyright (c) 2026 Martin Eastwood
// Part of IyonixVM. See LICENSE and PROVENANCE.md for provenance rules.
// CoreV5TE - AArch64 instruction emitter for the dynarec.
//
// Emits host ARM64 machine code (little-endian 32-bit words) into a growable
// vector, which JitBuffer later commits to executable memory. Only the subset
// the translator needs; grown as coverage grows. Encodings are from the ARM
// Architecture Reference Manual (ARMv8-A, C4 "A64 instruction set encoding").
//
// Register numbers are 0..31. In most data-processing ops 31 = WZR/XZR; in
// load/store and add/sub-immediate base position 31 = SP. `sf` selects 64-bit
// (X) when true, else 32-bit (W). Guest StrongARM registers are 32-bit, so the
// translator uses W-ops for guest maths and X-ops for host pointer arithmetic.
#pragma once
#include <cstdint>
#include <vector>
#include <cstddef>

namespace corev5te {

// Condition codes - identical numbering to the guest ARM cond field (ARMv8 C1.2.4).
enum Cc : uint32_t {
    CC_EQ=0, CC_NE=1, CC_CS=2, CC_CC=3, CC_MI=4, CC_PL=5, CC_VS=6, CC_VC=7,
    CC_HI=8, CC_LS=9, CC_GE=10, CC_LT=11, CC_GT=12, CC_LE=13, CC_AL=14, CC_NV=15,
};
// Shift types for shifted-register operands (LSL/LSR/ASR/ROR).
enum Sh : uint32_t { SH_LSL=0, SH_LSR=1, SH_ASR=2, SH_ROR=3 };

static constexpr unsigned WZR = 31, XZR = 31, A64_SP = 31, LR = 30;

class A64 {
public:
    std::vector<uint32_t> code;

    void clear() { code.clear(); }
    size_t pos() const { return code.size(); }
    void w(uint32_t x) { code.push_back(x); }

    // ---- wide-immediate moves (C4.1.93) ----
    void movz(unsigned rd, uint32_t imm16, unsigned hw, bool sf) {
        w((sf?0x80000000u:0) | 0x52800000u | (hw<<21) | ((imm16&0xffff)<<5) | rd);
    }
    void movk(unsigned rd, uint32_t imm16, unsigned hw, bool sf) {
        w((sf?0x80000000u:0) | 0x72800000u | (hw<<21) | ((imm16&0xffff)<<5) | rd);
    }
    void movn(unsigned rd, uint32_t imm16, unsigned hw, bool sf) {
        w((sf?0x80000000u:0) | 0x12800000u | (hw<<21) | ((imm16&0xffff)<<5) | rd);
    }
    // Materialise a 32-bit constant into Wd with the fewest moves.
    void mov_imm32(unsigned rd, uint32_t v) {
        uint32_t lo = v & 0xffff, hi = v >> 16;
        if (hi == 0)            { movz(rd, lo, 0, false); return; }
        if (lo == 0)            { movz(rd, hi, 1, false); return; }
        if (hi == 0xffff)       { movn(rd, (~v) & 0xffff, 0, false); return; }
        movz(rd, lo, 0, false); movk(rd, hi, 1, false);
    }
    // Materialise a 64-bit constant (host pointers) into Xd.
    void mov_imm64(unsigned rd, uint64_t v) {
        movz(rd, v & 0xffff, 0, true);
        if ((v>>16)&0xffff) movk(rd, (v>>16)&0xffff, 1, true);
        if ((v>>32)&0xffff) movk(rd, (v>>32)&0xffff, 2, true);
        if ((v>>48)&0xffff) movk(rd, (v>>48)&0xffff, 3, true);
    }

    // ---- add/sub immediate (C4.1.90); imm12 unshifted, 0..4095 ----
    void add_i(unsigned rd, unsigned rn, uint32_t imm12, bool sf, bool S=false) {
        w((sf?0x80000000u:0)|(S?0x20000000u:0)|0x11000000u|((imm12&0xfff)<<10)|(rn<<5)|rd);
    }
    void sub_i(unsigned rd, unsigned rn, uint32_t imm12, bool sf, bool S=false) {
        w((sf?0x80000000u:0)|(S?0x20000000u:0)|0x51000000u|((imm12&0xfff)<<10)|(rn<<5)|rd);
    }

    // ---- add/sub shifted register (C4.1.90) ----
    void add_r(unsigned rd, unsigned rn, unsigned rm, bool sf, bool S=false, Sh sh=SH_LSL, unsigned amt=0) {
        w((sf?0x80000000u:0)|(S?0x20000000u:0)|0x0B000000u|(sh<<22)|(rm<<16)|((amt&0x3f)<<10)|(rn<<5)|rd);
    }
    void sub_r(unsigned rd, unsigned rn, unsigned rm, bool sf, bool S=false, Sh sh=SH_LSL, unsigned amt=0) {
        w((sf?0x80000000u:0)|(S?0x20000000u:0)|0x4B000000u|(sh<<22)|(rm<<16)|((amt&0x3f)<<10)|(rn<<5)|rd);
    }
    // ---- add/sub with carry (C4.1.90) ----
    void adc(unsigned rd, unsigned rn, unsigned rm, bool sf, bool S=false) {
        w((sf?0x80000000u:0)|(S?0x20000000u:0)|0x1A000000u|(rm<<16)|(rn<<5)|rd);
    }
    void sbc(unsigned rd, unsigned rn, unsigned rm, bool sf, bool S=false) {
        w((sf?0x80000000u:0)|(S?0x20000000u:0)|0x5A000000u|(rm<<16)|(rn<<5)|rd);
    }

    // ---- logical shifted register (C4.1.90); opc/N select the operation ----
    void logical(unsigned base, unsigned rd, unsigned rn, unsigned rm, bool sf, Sh sh, unsigned amt) {
        w((sf?0x80000000u:0)|base|(sh<<22)|(rm<<16)|((amt&0x3f)<<10)|(rn<<5)|rd);
    }
    void and_r(unsigned rd, unsigned rn, unsigned rm, bool sf, Sh sh=SH_LSL, unsigned amt=0){ logical(0x0A000000u,rd,rn,rm,sf,sh,amt); }
    void bic_r(unsigned rd, unsigned rn, unsigned rm, bool sf, Sh sh=SH_LSL, unsigned amt=0){ logical(0x0A200000u,rd,rn,rm,sf,sh,amt); }
    void orr_r(unsigned rd, unsigned rn, unsigned rm, bool sf, Sh sh=SH_LSL, unsigned amt=0){ logical(0x2A000000u,rd,rn,rm,sf,sh,amt); }
    void orn_r(unsigned rd, unsigned rn, unsigned rm, bool sf, Sh sh=SH_LSL, unsigned amt=0){ logical(0x2A200000u,rd,rn,rm,sf,sh,amt); }
    void eor_r(unsigned rd, unsigned rn, unsigned rm, bool sf, Sh sh=SH_LSL, unsigned amt=0){ logical(0x4A000000u,rd,rn,rm,sf,sh,amt); }
    void ands_r(unsigned rd, unsigned rn, unsigned rm, bool sf, Sh sh=SH_LSL, unsigned amt=0){ logical(0x6A000000u,rd,rn,rm,sf,sh,amt); }

    // ---- variable shifts (C4.1.90 data-processing 2-source) ----
    void shiftv(unsigned sel, unsigned rd, unsigned rn, unsigned rm, bool sf) {
        w((sf?0x80000000u:0)|0x1AC02000u|(rm<<16)|(sel<<10)|(rn<<5)|rd);   // sel: 0 LSLV,1 LSRV,2 ASRV,3 RORV
    }
    void lslv(unsigned rd, unsigned rn, unsigned rm, bool sf){ shiftv(0,rd,rn,rm,sf); }
    void lsrv(unsigned rd, unsigned rn, unsigned rm, bool sf){ shiftv(1,rd,rn,rm,sf); }
    void asrv(unsigned rd, unsigned rn, unsigned rm, bool sf){ shiftv(2,rd,rn,rm,sf); }
    void rorv(unsigned rd, unsigned rn, unsigned rm, bool sf){ shiftv(3,rd,rn,rm,sf); }

    // ---- bitfield / immediate shifts (32-bit; C4.1.91) ----
    void ubfm(unsigned rd, unsigned rn, unsigned immr, unsigned imms) {
        w(0x53000000u|((immr&0x3f)<<16)|((imms&0x3f)<<10)|(rn<<5)|rd);
    }
    void sbfm(unsigned rd, unsigned rn, unsigned immr, unsigned imms) {
        w(0x13000000u|((immr&0x3f)<<16)|((imms&0x3f)<<10)|(rn<<5)|rd);
    }
    void extr(unsigned rd, unsigned rn, unsigned rm, unsigned lsb) {   // 32-bit
        w(0x13800000u|(rm<<16)|((lsb&0x3f)<<10)|(rn<<5)|rd);
    }
    void lsl_i(unsigned rd, unsigned rn, unsigned s){ ubfm(rd,rn,(32-s)&31,31-s); }   // s in 1..31
    void lsr_i(unsigned rd, unsigned rn, unsigned s){ ubfm(rd,rn,s,31); }
    void asr_i(unsigned rd, unsigned rn, unsigned s){ sbfm(rd,rn,s,31); }
    void ror_i(unsigned rd, unsigned rn, unsigned s){ extr(rd,rn,rn,s); }
    void uxtb(unsigned rd, unsigned rn){ ubfm(rd,rn,0,7); }
    void uxth(unsigned rd, unsigned rn){ ubfm(rd,rn,0,15); }
    void sxtb(unsigned rd, unsigned rn){ sbfm(rd,rn,0,7); }
    void sxth(unsigned rd, unsigned rn){ sbfm(rd,rn,0,15); }

    // ---- load/store, unsigned scaled offset (C4.1.66) ----
    void ldr_w(unsigned rt, unsigned rn, uint32_t off){ w(0xB9400000u|((off/4)<<10)|(rn<<5)|rt); }
    void str_w(unsigned rt, unsigned rn, uint32_t off){ w(0xB9000000u|((off/4)<<10)|(rn<<5)|rt); }
    void ldr_x(unsigned rt, unsigned rn, uint32_t off){ w(0xF9400000u|((off/8)<<10)|(rn<<5)|rt); }
    void str_x(unsigned rt, unsigned rn, uint32_t off){ w(0xF9000000u|((off/8)<<10)|(rn<<5)|rt); }
    void ldrb(unsigned rt, unsigned rn, uint32_t off){ w(0x39400000u|(off<<10)|(rn<<5)|rt); }
    void strb(unsigned rt, unsigned rn, uint32_t off){ w(0x39000000u|(off<<10)|(rn<<5)|rt); }
    void ldrh(unsigned rt, unsigned rn, uint32_t off){ w(0x79400000u|((off/2)<<10)|(rn<<5)|rt); }
    void strh(unsigned rt, unsigned rn, uint32_t off){ w(0x79000000u|((off/2)<<10)|(rn<<5)|rt); }

    // ---- pair load/store (64-bit) for the prologue/epilogue frame ----
    void stp_pre(unsigned t1, unsigned t2, unsigned rn, int off){ w(0xA9800000u|(((off/8)&0x7f)<<15)|(t2<<10)|(rn<<5)|t1); }
    void ldp_post(unsigned t1, unsigned t2, unsigned rn, int off){ w(0xA8C00000u|(((off/8)&0x7f)<<15)|(t2<<10)|(rn<<5)|t1); }

    // ---- moves / aliases ----
    void mov_reg(unsigned rd, unsigned rm, bool sf){ orr_r(rd, 31, rm, sf); }   // ORR Rd,ZR,Rm
    void mvn_reg(unsigned rd, unsigned rm, bool sf){ orn_r(rd, 31, rm, sf); }
    void cmp_r(unsigned rn, unsigned rm, bool sf){ sub_r(31, rn, rm, sf, true); }
    void cmp_i(unsigned rn, uint32_t imm12, bool sf){ sub_i(31, rn, imm12, sf, true); }
    void tst_r(unsigned rn, unsigned rm, bool sf){ ands_r(31, rn, rm, sf); }

    // ---- NZCV transfer (C5.2) ----
    void mrs_nzcv(unsigned rt){ w(0xD53B4200u | rt); }   // rt <- NZCV
    void msr_nzcv(unsigned rt){ w(0xD51B4200u | rt); }   // NZCV <- rt

    // ---- conditional select (C4.1.90) ----
    void csel(unsigned rd, unsigned rn, unsigned rm, Cc cc, bool sf){
        w((sf?0x80000000u:0)|0x1A800000u|(rm<<16)|(cc<<12)|(rn<<5)|rd);
    }
    void csinc(unsigned rd, unsigned rn, unsigned rm, Cc cc, bool sf){
        w((sf?0x80000000u:0)|0x1A800400u|(rm<<16)|(cc<<12)|(rn<<5)|rd);
    }
    void cset(unsigned rd, Cc cc, bool sf){ csinc(rd, 31, 31, (Cc)(cc^1), sf); }   // Rd = cond ? 1 : 0

    // ---- multiply (C4.1.90 3-source) ----
    void madd(unsigned rd, unsigned rn, unsigned rm, unsigned ra, bool sf){
        w((sf?0x80000000u:0)|0x1B000000u|(rm<<16)|(ra<<10)|(rn<<5)|rd);
    }
    void mul(unsigned rd, unsigned rn, unsigned rm, bool sf){ madd(rd,rn,rm,31,sf); }
    void umull(unsigned rd, unsigned rn, unsigned rm){ w(0x9BA00000u|(rm<<16)|(31u<<10)|(rn<<5)|rd); }   // Xd = Wn*Wm
    void smull(unsigned rd, unsigned rn, unsigned rm){ w(0x9B200000u|(rm<<16)|(31u<<10)|(rn<<5)|rd); }

    // ---- branches ----
    void ret(){ w(0xD65F03C0u); }
    void br(unsigned rn){ w(0xD61F0000u|(rn<<5)); }
    void blr(unsigned rn){ w(0xD63F0000u|(rn<<5)); }
    // Forward branches are emitted with a zero displacement and patched later.
    size_t b(unsigned cc_or_al=CC_AL){ size_t at=pos(); (void)cc_or_al; w(0x14000000u); return at; }   // unconditional B (patch)
    size_t b_cond(Cc cc){ size_t at=pos(); w(0x54000000u | cc); return at; }
    size_t cbz(unsigned rt, bool sf){ size_t at=pos(); w((sf?0x80000000u:0)|0x34000000u|rt); return at; }
    size_t cbnz(unsigned rt, bool sf){ size_t at=pos(); w((sf?0x80000000u:0)|0x35000000u|rt); return at; }

    // Patch a previously-emitted B/B.cond/CBZ so it targets `target` (word index).
    void patch_to(size_t at, size_t target){
        int32_t rel = (int32_t)(target - at);       // in words
        uint32_t insn = code[at];
        if ((insn & 0x7c000000u) == 0x14000000u) {   // B / BL (imm26)
            code[at] = (insn & 0xfc000000u) | ((uint32_t)rel & 0x03ffffffu);
        } else {                                     // B.cond / CBZ / CBNZ (imm19 at [23:5])
            code[at] = (insn & 0xff00001fu) | (((uint32_t)rel & 0x7ffffu) << 5);
        }
    }
    void patch_here(size_t at){ patch_to(at, pos()); }
};

} // namespace corev5te
