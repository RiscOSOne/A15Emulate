// SPDX-License-Identifier: CDDL-1.0
// Copyright (c) 2026 Martin Eastwood
// Part of IyonixVM. See LICENSE and PROVENANCE.md for provenance rules.
// CoreV5TE - dynarec differential test.
//
// The interpreter (arm.cpp) is the oracle: every program runs on a pure-
// interpreter CPU and on a JIT-driven CPU over identical flat memory, and the
// full register/CPSR state must match. Programs end in `B .` (0xEAFFFFFE) so
// both engines settle at the same PC and extra budget cannot change state.
// A fuzzer emits hundreds of random data-processing instructions in one program
// (state fingerprints forward), which is the real stress test.
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <vector>
#include "../../Source/core/arm/arm.h"
#include "../../Source/core/arm/cp15.h"
#include "../../Source/core/arm/mmu.h"
#include "../../Source/core/jit/jit.h"

using namespace corev5te;

struct FlatRam : Bus {
    std::vector<uint8_t> m;
    explicit FlatRam(size_t sz) : m(sz, 0) {}
    uint32_t mask(uint32_t a) { return a & (uint32_t)(m.size() - 1); }
    uint32_t read32(uint32_t a, Access* = nullptr) override { uint32_t v; memcpy(&v, &m[mask(a)], 4); return v; }
    uint16_t read16(uint32_t a, Access* = nullptr) override { uint16_t v; memcpy(&v, &m[mask(a)], 2); return v; }
    uint8_t  read8 (uint32_t a, Access* = nullptr) override { return m[mask(a)]; }
    void write32(uint32_t a, uint32_t v, Access* = nullptr) override { memcpy(&m[mask(a)], &v, 4); }
    void write16(uint32_t a, uint16_t v, Access* = nullptr) override { memcpy(&m[mask(a)], &v, 2); }
    void write8 (uint32_t a, uint8_t v, Access* = nullptr) override { m[mask(a)] = v; }
    const uint8_t* host_ptr(uint32_t phys) override { return m.data() + mask(phys); }
};

static int passed = 0, total = 0;

static const uint32_t CODE = 0x8000;
static const uint32_t B_SELF = 0xEAFFFFFEu;   // B .

// Load `code` (+ trailing B .) into `ram`, seed r0..r14, PC = CODE.
static void setup(FlatRam& ram, ARM& cpu, const std::vector<uint32_t>& code) {
    cpu.reset();
    for (size_t i = 0; i < code.size(); i++) ram.write32(CODE + 4 * i, code[i]);
    ram.write32(CODE + 4 * code.size(), B_SELF);
    for (int i = 0; i < 15; i++) cpu.set_reg(i, 0x00010000u * (i + 1) + 0x2b);
    cpu.set_reg(15, CODE);
}

// Run the same program on interpreter and JIT; compare all state.
static void diff(const char* name, const std::vector<uint32_t>& code) {
    total++;
    const int BUDGET = 40 * (int)code.size() + 4000;

    FlatRam ri(1u << 20); ARM ci(ri); setup(ri, ci, code);
    for (int i = 0; i < BUDGET; i++) ci.step();

    FlatRam rj(1u << 20); ARM cj(rj); setup(rj, cj, code);
    Jit jit;
    if (!jit.ok()) { printf("  FAIL %-22s (MAP_JIT unavailable)\n", name); return; }
    int done = 0;
    while (done < BUDGET) done += jit.run(cj, BUDGET - done);

    bool ok = (ci.cpsr() == cj.cpsr());
    for (int i = 0; i < 16; i++) if (ci.reg(i) != cj.reg(i)) ok = false;
    if (ok) { passed++; printf("  ok   %-22s (blocks=%llu)\n", name, (unsigned long long)jit.blocks_compiled()); }
    else {
        printf("  FAIL %-22s\n", name);
        for (int i = 0; i < 16; i++)
            if (ci.reg(i) != cj.reg(i)) printf("        r%-2d int=%08x jit=%08x\n", i, ci.reg(i), cj.reg(i));
        if (ci.cpsr() != cj.cpsr()) printf("        cpsr int=%08x jit=%08x\n", ci.cpsr(), cj.cpsr());
    }
}

// As diff(), but selects the ARMv7 execution rule before either engine runs.
static void diff_v7(const char* name, const std::vector<uint32_t>& code) {
    total++;
    const int BUDGET = 40 * (int)code.size() + 4000;

    FlatRam ri(1u << 20); ARM ci(ri); ci.set_arch_v7(true); setup(ri, ci, code);
    for (int i = 0; i < BUDGET; i++) ci.step();

    FlatRam rj(1u << 20); ARM cj(rj); cj.set_arch_v7(true); setup(rj, cj, code);
    Jit jit;
    if (!jit.ok()) { printf("  FAIL %-22s (MAP_JIT unavailable)\n", name); return; }
    int done = 0;
    while (done < BUDGET) done += jit.run(cj, BUDGET - done);

    bool ok = (ci.cpsr() == cj.cpsr());
    for (int i = 0; i < 16; i++) if (ci.reg(i) != cj.reg(i)) ok = false;
    if (ok) { passed++; printf("  ok   %-22s (blocks=%llu)\n", name, (unsigned long long)jit.blocks_compiled()); }
    else {
        printf("  FAIL %-22s\n", name);
        for (int i = 0; i < 16; i++)
            if (ci.reg(i) != cj.reg(i)) printf("        r%-2d int=%08x jit=%08x\n", i, ci.reg(i), cj.reg(i));
        if (ci.cpsr() != cj.cpsr()) printf("        cpsr int=%08x jit=%08x\n", ci.cpsr(), cj.cpsr());
    }
}

// Verified instruction encoders (ARM ARM A3/A5), used instead of hand-typed hex
// for anything beyond the simplest forms: a rotated 8-bit immediate has no
// unique textual encoding, and getting it wrong by hand produces a *different
// but still valid* instruction that silently tests the wrong thing (this bit
// several early drafts of this file - e.g. a mistyped rotate field turned
// "MOV sp,#0x10040" into "MOV sp,#0x10000", and a copy-pasted STM/LDM template
// left P or W set to the wrong addressing-mode bit). Building the immediate by
// exhaustive search over the 16 rotate positions removes the whole error class.
namespace enc {
    static uint32_t rot_imm(uint32_t val, uint32_t& imm8, uint32_t& rot4) {
        for (uint32_t r = 0; r < 16; r++) {
            uint32_t rot = r * 2;
            uint32_t rol = rot ? ((val << rot) | (val >> (32 - rot))) : val;
            if (rol <= 0xffu) { imm8 = rol; rot4 = r; return 1; }
        }
        fprintf(stderr, "enc: 0x%08x is not a representable ARM rotated-immediate\n", val);
        abort();
    }
    static uint32_t dp_imm(uint32_t opcode, int rd, int rn, uint32_t val, bool S, uint32_t cond) {
        uint32_t imm8, rot4; rot_imm(val, imm8, rot4);
        return (cond << 28) | (1u << 25) | (opcode << 21) | ((S ? 1u : 0) << 20)
             | ((uint32_t)(rn & 0xf) << 16) | ((uint32_t)(rd & 0xf) << 12) | (rot4 << 8) | imm8;
    }
    static uint32_t mov(int rd, uint32_t val, bool S = false, uint32_t cond = 0xE) { return dp_imm(0xD, rd, 0, val, S, cond); }
    static uint32_t orr_imm(int rd, int rn, uint32_t val, uint32_t cond = 0xE) { return dp_imm(0xC, rd, rn, val, false, cond); }
    static uint32_t add_imm(int rd, int rn, uint32_t val, uint32_t cond = 0xE) { return dp_imm(0x4, rd, rn, val, false, cond); }
    // LDR/STR, immediate offset, pre-indexed (P=1). off must be 0..4095.
    static uint32_t str_imm(int rd, int rn, uint32_t off, bool W = false, bool byte = false, uint32_t cond = 0xE) {
        return (cond << 28) | (1u << 26) | (1u << 24) | (1u << 23) | ((byte ? 1u : 0) << 22)
             | ((W ? 1u : 0) << 21) | ((uint32_t)(rn & 0xf) << 16) | ((uint32_t)(rd & 0xf) << 12) | (off & 0xfffu);
    }
    static uint32_t ldr_imm(int rd, int rn, uint32_t off, bool W = false, bool byte = false, uint32_t cond = 0xE) {
        return str_imm(rd, rn, off, W, byte, cond) | (1u << 20);
    }
    // Block data transfer (LDM/STM). P/U/S/W per the ARM ARM addressing-mode bits.
    static uint32_t block(bool load, int rn, uint32_t list, bool P, bool U, bool S, bool W, uint32_t cond = 0xE) {
        return (cond << 28) | (0x4u << 25) | ((P ? 1u : 0) << 24) | ((U ? 1u : 0) << 23) | ((S ? 1u : 0) << 22)
             | ((W ? 1u : 0) << 21) | ((load ? 1u : 0) << 20) | ((uint32_t)(rn & 0xf) << 16) | (list & 0xffffu);
    }
    static uint32_t stmdb_wb(int rn, uint32_t list, uint32_t cond = 0xE) { return block(false, rn, list, true, false, false, true, cond); }  // STMFD rn!,{list}
    static uint32_t ldmia_wb(int rn, uint32_t list, bool S = false, uint32_t cond = 0xE) { return block(true, rn, list, false, true, S, true, cond); }  // LDMFD rn!,{list}
    static uint32_t mrs(int rd, bool spsr = false, uint32_t cond = 0xE) {
        return (cond << 28) | (1u << 24) | ((spsr ? 1u : 0) << 22) | (0xFu << 16) | ((uint32_t)(rd & 0xf) << 12);
    }
    static uint32_t msr_reg(int rm, uint32_t fields, bool spsr = false, uint32_t cond = 0xE) {
        return (cond << 28) | (1u << 24) | (1u << 21) | ((spsr ? 1u : 0) << 22) | ((fields & 0xf) << 16) | (uint32_t)(rm & 0xf);
    }
} // namespace enc

// Deterministic LCG so runs are reproducible.
struct Lcg { uint32_t s; uint32_t operator()() { s = s * 1103515245u + 12345u; return s >> 8; } };

// A random data-processing instruction inside the JIT's compiled subset.
static uint32_t rnd_dp(Lcg& g, uint32_t maxrd = 15) {
    uint32_t cond = (g() % 4 == 0) ? (g() % 14) : 0xEu;   // ~25% predicated
    uint32_t opcode = g() % 16, S = g() % 2;
    if (opcode >= 8 && opcode <= 11) S = 1;               // opcodes 8-11 with S=0 are MRS/MSR
    uint32_t rn = g() % 16, rd = g() % maxrd;              // rn may be r15 (pc)
    uint32_t insn = (cond << 28) | (opcode << 21) | (S << 20) | (rn << 16) | (rd << 12);
    if (g() % 2) insn |= (1u << 25) | ((g() % 16) << 8) | (g() % 256);          // rotated immediate
    else if (g()%2) insn |= ((g()%4)<<5) | ((g()%16)<<8) | (g()%16) | 16;      // register shift, including PC operands
    else         insn |= ((g() % 4) << 5) | ((g() % 32) << 7) | (g() % 16);     // reg (may be r15), imm shift
    return insn;
}

// A random LDR/STR: simple offset addressing (no writeback) through a fixed safe
// base (r12), small offset, dest 0..11. Stays in a data window clear of the code,
// so it never triggers the (headless-untested) self-modifying-code path.
static uint32_t rnd_mem(Lcg& g) {
    uint32_t L = g() % 2, B = g() % 2, U = g() % 2;
    uint32_t rd = g() % 12, off = g() % 256;
    return (0xEu << 28) | (1u << 26) | (1u << 24) | (U << 23) | (B << 22) | (L << 20)
         | (12u << 16) | (rd << 12) | off;               // P=1,W=0 offset addressing, base r12
}

// A random LDM/STM (S=0 only - the natively-compiled path; S=1 is covered by a
// dedicated hand test since it always falls back to the interpreter): random
// P/U/W and a random 1-6 register list drawn from r0-r11, through the fixed
// safe base r12. r12 itself and r15 are never in the transferred list, so this
// never touches the base register mid-transfer (that's the dedicated
// "rn-in-list" test) and never branches (that's the dedicated "pc-in-list"
// test) - this fuzzer's job is stress-testing the unrolled address/writeback
// arithmetic across many addressing-mode and register-count combinations.
static uint32_t rnd_block(Lcg& g) {
    bool L = g() % 2, P = g() % 2, U = g() % 2, W = g() % 2;
    uint32_t list = 0;
    int n = 1 + (int)(g() % 6);
    for (int k = 0; k < n; k++) list |= (1u << (g() % 12));
    return enc::block(L, 12, list, P, U, false, W);
}

static void register_shift_boundaries()
{
    struct Case { unsigned type, amount; uint32_t result; unsigned carry; };
    const Case cases[] = {
        {0,0,0x80000001,1},{0,1,2,1},{0,31,0x80000000,0},{0,32,0,1},
        {0,33,0,0},{0,255,0,0},{0,256,0x80000001,1},
        {1,0,0x80000001,1},{1,1,0x40000000,1},{1,31,1,0},{1,32,0,1},
        {1,33,0,0},{1,255,0,0},{1,256,0x80000001,1},
        {2,0,0x80000001,1},{2,1,0xc0000000,1},{2,31,0xffffffff,0},{2,32,0xffffffff,1},
        {2,33,0xffffffff,1},{2,255,0xffffffff,1},{2,256,0x80000001,1},
        {3,0,0x80000001,1},{3,1,0xc0000000,1},{3,31,3,0},{3,32,0x80000001,1},
        {3,33,0xc0000000,1},{3,255,3,0},{3,256,0x80000001,1}
    };
    for (auto &c : cases) {
        ++total;
        FlatRam ram(1u<<20); ARM cpu(ram); Jit jit;
        // MOVS r3,r1,<type> r2. Expected values above include the ARM rules
        // for zero, >=32 and only the low eight bits of the shift amount.
        const uint32_t insn = 0xe1b03011u | (2u<<8) | (c.type<<5);
        setup(ram, cpu, {insn});
        cpu.set_reg(1, 0x80000001); cpu.set_reg(2, c.amount);
        cpu.set_cpsr_raw(MODE_SVC|PSR_C|PSR_V);
        jit.run(cpu, 1);
        const uint32_t flags = (c.result&0x80000000) | (!c.result ? PSR_Z : 0) |
                               (c.carry ? PSR_C : 0) | PSR_V | MODE_SVC;
        const bool ok = jit.blocks_compiled() && cpu.reg(3)==c.result && cpu.cpsr()==flags;
        if (ok) ++passed;
        printf("  %s register shift type=%u amount=%u result=%08x flags=%08x compiled=%llu\n",
               ok ? "ok  " : "FAIL", c.type, c.amount, cpu.reg(3), cpu.cpsr(),
               (unsigned long long)jit.blocks_compiled());
    }
}

int main() {
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Exercise bit 7 independently of the halfword selection and ASR #32.
    for (unsigned top:{0u,1u}) for(unsigned shift=0;shift<32;shift++)
    for(unsigned rd:{3u,4u,5u}) {
        const uint32_t insn=0xe6850013u|(rd<<12)|(shift<<7)|(top<<6);
        const uint32_t a=0x888409f2,b=shift?0x09f26280u:0x89f26280u;
        const uint32_t want=top?((a&0xffff0000u)|(uint32_t(int64_t(int32_t(b))>>(shift?shift:32))&65535)):
                                ((a&65535)|((b<<shift)&0xffff0000u));
        FlatRam ram(1u<<20); ARM cpu(ram); Jit jit;
        auto init=[&](){setup(ram,cpu,{insn});cpu.set_arch_v7(true);cpu.set_reg(5,a);cpu.set_reg(3,b);};
        init();cpu.step();const auto interp=cpu.reg(rd);
        init();jit.run(cpu,1);
        ++total;
        if(interp==want && cpu.reg(rd)==want && jit.blocks_compiled())++passed;
        else printf("FAIL pack %08x interp=%08x jit=%08x expected=%08x\n",insn,interp,cpu.reg(rd),want);
    }
    register_shift_boundaries();
    for (uint32_t insn : {0xe10f4000u,0xe128f003u,0xe328f480u,0x1128f003u}) {
        ++total;
        FlatRam ram(1u<<20); ARM cpu(ram); Jit jit;
        setup(ram,cpu,{insn});
        const uint32_t old = MODE_SVC|PSR_Z|PSR_V|0x08000000;
        cpu.set_cpsr_raw(old); cpu.set_reg(3,0xa9000000);
        jit.run(cpu,1);
        const uint32_t expected = insn==0xe128f003 ? 0xa9000013 :
                                  insn==0xe328f480 ? 0x80000013 : old;
        const bool ok = jit.blocks_compiled() && cpu.cpsr()==expected &&
                        (insn!=0xe10f4000 || cpu.reg(4)==old);
        if(ok) ++passed;
        printf("  %s compiled CPSR flags/read %08x\n",ok ? "ok  " : "FAIL",insn);
    }
    for (bool load_pc : {false,true}) for (bool taken : {false,true}) {
        ++total;
        FlatRam ram(1u<<20); ARM cpu(ram); Jit jit;
        // MOVNE pc,r3 or LDRNE pc,[r3]: both outcomes must end the block
        // with the right PC, including the untaken fallthrough.
        setup(ram,cpu,{load_pc ? 0x1593f000u : 0x11a0f003u});
        cpu.set_reg(3,load_pc ? 0x10000 : CODE+0x100);
        ram.write32(0x10000,CODE+0x100); ram.write32(CODE+0x100,B_SELF);
        cpu.set_cpsr_raw(MODE_SVC | (taken ? 0 : PSR_Z));
        jit.run(cpu,1);
        const bool ok = jit.blocks_compiled() && cpu.reg(15)==(taken ? CODE+0x100 : CODE+4);
        if (ok) ++passed;
        printf("  %s conditional %s PC %s\n",ok ? "ok  " : "FAIL",load_pc ? "LDR" : "MOV",taken ? "taken" : "untaken");
    }
    for (bool taken : {false, true}) {
        ++total;
        FlatRam ram(1u<<20); ARM cpu(ram); Jit jit;
        setup(ram,cpu,{0x18bd8002u}); // LDMNEIA sp!,{r1,pc}
        ram.write32(0x10000,0x12345678); ram.write32(0x10004,CODE+0x100);
        ram.write32(CODE+0x100,B_SELF);
        cpu.set_reg(13,0x10000); cpu.set_reg(1,0xabcdef01);
        cpu.set_cpsr_raw(MODE_SVC | (taken ? 0 : PSR_Z));
        jit.run(cpu,1);
        const bool ok = jit.blocks_compiled() &&
            cpu.reg(1)==(taken ? 0x12345678u : 0xabcdef01u) &&
            cpu.reg(13)==(taken ? 0x10008u : 0x10000u) &&
            cpu.reg(15)==(taken ? CODE+0x100 : CODE+4);
        if (ok) ++passed;
        printf("  %s conditional LDM return %s\n",ok ? "ok  " : "FAIL",taken ? "taken" : "untaken");
    }
    // --- hand programs ---
    diff("alu immediates", {
        0xE3A0000A,   // MOV  r0,#10
        0xE2800005,   // ADD  r0,r0,#5      -> 15
        0xE3A01003,   // MOV  r1,#3
        0xE0402001,   // SUB  r2,r0,r1      -> 12
        0xE1A03102,   // LSL  r3,r2,#2      -> 48
        0xE1833001,   // ORR  r3,r3,r1      -> 49
        0xE1E04003,   // MVN  r4,r3         -> ~49
        0xE20450FF,   // AND  r5,r4,#0xFF
    });

    diff("countdown loop", {
        0xE3A0000A,   // MOV  r0,#10
        0xE3A01000,   // MOV  r1,#0
        0xE0811000,   // ADD  r1,r1,r0
        0xE2500001,   // SUBS r0,r0,#1
        0x1AFFFFFC,   // BNE  loop (-4)     -> r1 = 55, r0 = 0
    });

    diff("r15 operand (pc-rel)", {
        0xE28F0004,   // ADD  r0,pc,#4      (r0 = pc+8+4)
        0xE1A0100F,   // MOV  r1,pc         (r1 = pc+8)
        0xE28F2A01,   // ADD  r2,pc,#0x1000
        0xE0413000,   // SUB  r3,r1,r0
        0xE08F4001,   // ADD  r4,pc,r1
    });

    diff("predicated", {
        0xE3500005,   // CMP  r0,#5
        0x03A0100F,   // MOVEQ r1,#15
        0x13A0100A,   // MOVNE r1,#10
        0xC2811064,   // ADDGT r1,r1,#100
        0xE2900001,   // ADDS r0,r0,#1
    });

    diff("shifts + carry", {
        0xE3A000FF,   // MOV  r0,#0xFF
        0xE1B01820,   // MOVS r1,r0,LSR #16    (0 -> Z=1,C=0)
        0xE1A02060,   // RRX-ish: MOV r2,r0,RRX (ROR #0)
        0xE0A03000,   // ADC  r3,r0,r0
        0xE0C54006,   // SBC  r4,r5,r6
        0xE1B06061,   // MOVS r6,r1,RRX
    });

    // --- native LDR/STR: addressing modes (deterministic, safe data window) ---
    diff("ldr/str modes", {
        0xE3A00801,   // MOV  r0,#0x10000      (data base, clear of code)
        0xE3A0102A,   // MOV  r1,#42
        0xE5801040,   // STR  r1,[r0,#0x40]
        0xE5902040,   // LDR  r2,[r0,#0x40]    -> 42
        0xE5C01050,   // STRB r1,[r0,#0x50]
        0xE5D03050,   // LDRB r3,[r0,#0x50]    -> 42
        0xE4804004,   // STR  r4,[r0],#4       (post-index writeback)
        0xE5205008,   // STR  r5,[r0,#-8]!     (pre-index writeback, down)
        0xE4903004,   // LDR  r3,[r0],#4       (post-index load)
        0xE7806001,   // STR  r6,[r0,r1]       (register offset)
        0xE7907001,   // LDR  r7,[r0,r1]       -> r6
        0xE7808101,   // STR  r8,[r0,r1,LSL #2](scaled register offset)
    });

    // RISC OS's ARMv7 kernel uses STR pc as a call-return slot.  This must
    // store the current instruction+8, not the JIT block's stale r15 value
    // (nor ARMv5's instruction+12 value).
    diff_v7("v7 str pc", {
        enc::mov(0, 0x10000),
        enc::str_imm(15, 0, 0),
        enc::ldr_imm(1, 0, 0),
    });
    diff_v7("v7 stm pc", {
        enc::mov(0, 0x10000),
        enc::block(false, 0, 1u << 15, /*P*/false,/*U*/true,false,/*W*/false),
        enc::ldr_imm(1, 0, 0),
    });

    // --- native LDM/STM: all four addressing modes + writeback ---
    // Built via enc:: (see its header comment for why: a hand-typed rotated
    // immediate or a hand-typed P/U/S/W nibble is easy to get subtly wrong while
    // still assembling to a *valid* instruction, which would silently test the
    // wrong thing instead of failing to build.)
    diff("stm/ldm IA", {
        enc::mov(13, 0x40000),                                       // sp = 0x40000
        enc::mov(0,1), enc::mov(1,2), enc::mov(2,3), enc::mov(3,4),  // r0..r3 = 1,2,3,4
        enc::block(false,13,0xF, /*P*/false,/*U*/true,false,/*W*/true),  // STMIA sp!,{r0-r3}
        enc::mov(0,0), enc::mov(1,0), enc::mov(2,0), enc::mov(3,0),  // clear r0..r3
        enc::mov(13, 0x40000),
        enc::ldmia_wb(13, 0xF),                                       // LDMIA sp!,{r0-r3} -> 1,2,3,4
    });
    diff("stm/ldm IB", {
        enc::mov(13, 0x40000),
        enc::mov(0,5), enc::mov(1,6), enc::mov(2,7),
        enc::block(false,13,0x7, /*P*/true,/*U*/true,false,/*W*/true),   // STMIB sp!,{r0-r2}
        enc::mov(0,0), enc::mov(1,0), enc::mov(2,0),
        enc::mov(13, 0x40000),
        enc::block(true,13,0x7, /*P*/true,/*U*/true,false,/*W*/true),    // LDMIB sp!,{r0-r2} -> 5,6,7
    });
    diff("stm/ldm DB (real stack push/pop)", {
        enc::mov(13, 0x80000),                                       // sp (a separate "stack" region)
        enc::mov(0,9), enc::mov(1,10), enc::mov(2,11), enc::mov(3,12),
        enc::stmdb_wb(13, 0xF),                                       // STMFD sp!,{r0-r3}  (push)
        enc::mov(0,0), enc::mov(1,0), enc::mov(2,0), enc::mov(3,0),
        enc::ldmia_wb(13, 0xF),                                       // LDMFD sp!,{r0-r3}  (matching pop)
    });
    diff("stm/ldm DA", {
        enc::mov(13, 0x40000),
        enc::mov(0,13), enc::mov(1,14),
        enc::block(false,13,0x3, /*P*/false,/*U*/false,false,/*W*/true), // STMDA sp!,{r0-r1}
        enc::mov(0,0), enc::mov(1,0),
        enc::mov(13, 0x40000),
        enc::block(true,13,0x3, /*P*/false,/*U*/false,false,/*W*/true),  // LDMDA sp!,{r0-r1} -> 13,14
    });
    // Base register is itself in the list: writeback must win over the loaded
    // value (the interpreter applies writeback AFTER the whole transfer loop).
    diff("ldm rn-in-list writeback-wins", {
        enc::mov(13, 0x40000),          // sp = rn = r13
        enc::mov(0, 0x63),              // poison word
        enc::str_imm(0, 13, 0),         // STR r0,[sp]        (mem[sp] = 0x63)
        enc::ldmia_wb(13, (1u<<0)|(1u<<13)),   // LDMIA sp!,{r0,sp}: loads r0=0x63, "loads" sp
                                                // from mem[sp+4] (=0, never used), but writeback
                                                // must set final sp = old_sp+8, not the load.
    });
    // PC in the list, S=0 (the common APCS/AAPCS function-return idiom): this
    // ends the block, and both engines must land at the identical target.
    {
        constexpr uint32_t PC_REL4 = 4 * 4 - 8;   // ADD Rd,pc,#N landing exactly 4 words ahead
        diff("ldm pc-in-list (return idiom)", {
            enc::mov(13, 0x40000),                    // sp
            enc::mov(4, 0),                           // r4 = 0
            enc::add_imm(14, 15, PC_REL4),            // lr = &landing pad (4 words from here)
            enc::stmdb_wb(13, (1u<<4)|(1u<<14)),       // STMFD sp!,{r4,lr}   (prologue)
            enc::mov(4, 7),                            // clobber r4 in the "body"
            enc::ldmia_wb(13, (1u<<4)|(1u<<15)),       // LDMFD sp!,{r4,pc}   (epilogue) -> r4=0, branch
            enc::mov(9, 0),                             // <- landing pad (exactly 4 words after the ADD)
            enc::mov(9, 1),
        });
    }
    // S-bit (^): must still fall back correctly to the interpreter, e.g. a plain
    // LDM with r15 + S=1 restoring CPSR from SPSR (exception-return idiom), and
    // the JIT must resume translating cleanly at the new PC afterward.
    {
        constexpr uint32_t PC_REL4 = 4 * 4 - 8;
        diff("ldm S-bit fallback (exception return)", {
            enc::mrs(0, false),                        // r0 = cpsr
            enc::orr_imm(0, 0, 0x80),                  // r0 |= I (mask IRQ; mode bits untouched)
            enc::msr_reg(0, 0xF, true),                // spsr = r0
            enc::mov(13, 0x40000),                      // sp
            enc::mov(11, 42),                           // fp = 42
            enc::add_imm(14, 15, PC_REL4),              // lr = &landing pad
            enc::stmdb_wb(13, (1u<<11)|(1u<<14)),        // STMFD sp!,{fp,lr}
            enc::mov(11, 0),                             // clobber fp
            enc::ldmia_wb(13, (1u<<11)|(1u<<15), true),  // LDMFD sp!,{fp,pc}^ : fp<-42, cpsr<-spsr, branch
            enc::mov(9, 0),                               // <- landing pad
            enc::mov(9, 1),
        });
    }

    // memcpy loop: copy 8 words src->dst with post-increment + countdown branch.
    diff("memcpy loop", {
        0xE3A00801,   // MOV  r0,#0x10000      (src)
        0xE3A01802,   // MOV  r1,#0x20000      (dst)
        0xE3A02008,   // MOV  r2,#8            (count)
        0xE4903004,   // LDR  r3,[r0],#4
        0xE4813004,   // STR  r3,[r1],#4
        0xE2522001,   // SUBS r2,r2,#1
        0x1AFFFFFB,   // BNE  loop (-5)
    });

    // --- fallback path: multiply interleaved with ALU ---
    diff("fallback ldr/str/mul", {
        0xE3A00C01,   // MOV  r0,#0x100
        0xE3A0102A,   // MOV  r1,#42
        0xE5801000,   // STR  r1,[r0]
        0xE5902000,   // LDR  r2,[r0]
        0xE2823001,   // ADD  r3,r2,#1
        0xE0040392,   // MUL  r4,r2,r3
        0xE0834004,   // ADD  r4,r3,r4
    });

    // --- fuzz: long random data-processing sequences ---
    for (int t = 0; t < 6; t++) {
        Lcg g{ (uint32_t)(0xC0FFEE + t * 2654435761u) };
        std::vector<uint32_t> prog;
        for (int i = 0; i < 250; i++) prog.push_back(rnd_dp(g));
        char nm[32]; snprintf(nm, sizeof nm, "fuzz dp #%d", t);
        diff(nm, prog);
    }

    // --- fuzz: ALU + LDR/STR interleaved (dest kept <=11 so the r12 base stays safe) ---
    for (int t = 0; t < 6; t++) {
        Lcg g{ (uint32_t)(0xBEEF01 + t * 40503u) };
        std::vector<uint32_t> prog;
        prog.push_back(0xE3A0C801);   // MOV r12,#0x10000  (safe base for all accesses)
        for (int i = 0; i < 250; i++) prog.push_back((g() % 3 == 0) ? rnd_mem(g) : rnd_dp(g, 12));
        char nm[32]; snprintf(nm, sizeof nm, "fuzz mem+dp #%d", t);
        diff(nm, prog);
    }

    // --- fuzz: ALU + LDM/STM interleaved (random addressing mode/register-count
    // combinations through a fixed safe base r12, ~2000 bytes of writeback
    // headroom on each side - see rnd_block's comment for what stays fixed). ---
    for (int t = 0; t < 6; t++) {
        Lcg g{ (uint32_t)(0x5EED01 + t * 2246822519u) };
        std::vector<uint32_t> prog;
        prog.push_back(enc::mov(12, 0x50000));
        for (int i = 0; i < 250; i++) prog.push_back((g() % 3 == 0) ? rnd_block(g) : rnd_dp(g, 12));
        char nm[32]; snprintf(nm, sizeof nm, "fuzz ldm/stm+dp #%d", t);
        diff(nm, prog);
    }

    printf("test_jit: %d/%d passed\n", passed, total);
    return passed == total ? 0 : 1;
}
