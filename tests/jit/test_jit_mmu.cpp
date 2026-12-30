// SPDX-License-Identifier: CDDL-1.0
// Copyright (c) 2026 Martin Eastwood
// Part of IyonixVM. See LICENSE and PROVENANCE.md for provenance rules.
// CoreV5TE - MMU-backed JIT differential test (abort-handling codegen).
//
// Every other JIT differential test (tests/jit/test_jit.cpp) runs over a flat,
// MMU-less FlatRam bus (ARM's mmu_ == nullptr), so mem_read/write can NEVER
// return Access::Abort there - the abort-handling path in the JIT (the "call
// helper -> check jit_fault_ -> cbnz -> exit block" pattern in Jit::emit_ldr_str
// and Jit::emit_ldm_stm, and ARM::jit_load32/jit_load8/jit_store32/jit_store8 in
// arm.cpp) has never been exercised by a controlled differential comparison.
// This file wires up a real MMU + CP15 + page table so both engines can
// actually take data aborts, and checks not just "interpreter == JIT" but each
// engine independently against the architecturally-expected state (mode, the
// ABT-bank r14/spsr, the abort vector).
//
// Memory map (all sections 1 MB, identity-mapped VA==PA, domain 0 = client):
//   0x000000-0x0FFFFF  code + vectors           AP=3 (rw)
//   0x100000-0x1FFFFF  "safe" data               AP=3 (rw)
//   0x200000-0x2FFFFF  "faulting" data            AP=0 (no access at all,
//                                                       since S=R=0)
// A "B ." is planted at the data-abort vector (0x10) so that once a scenario's
// instruction faults, BOTH engines settle into an identical, stable fixed point
// (mode=ABT, pc=0x10) instead of executing whatever garbage happens to follow
// in guest memory - this lets a single generous budget stand in for "run to
// completion" the same way tests/jit/test_jit.cpp's diff() does with `B .`.
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <cstdlib>
#include <vector>
#include "../../Source/core/arm/arm.h"
#include "../../Source/core/arm/cp15.h"
#include "../../Source/core/arm/mmu.h"
#include "../../Source/core/jit/jit.h"

using namespace corev5te;

struct FlatRam : Bus {
    std::vector<uint8_t> m;
    unsigned host_reads = 0, host_writes = 0;
    explicit FlatRam(size_t sz) : m(sz, 0) {}
    uint32_t mask(uint32_t a) { return a & (uint32_t)(m.size() - 1); }
    uint32_t read32(uint32_t a, Access* = nullptr) override { uint32_t v; memcpy(&v, &m[mask(a)], 4); return v; }
    uint16_t read16(uint32_t a, Access* = nullptr) override { uint16_t v; memcpy(&v, &m[mask(a)], 2); return v; }
    uint8_t  read8 (uint32_t a, Access* = nullptr) override { return m[mask(a)]; }
    void write32(uint32_t a, uint32_t v, Access* = nullptr) override { memcpy(&m[mask(a)], &v, 4); }
    void write16(uint32_t a, uint16_t v, Access* = nullptr) override { memcpy(&m[mask(a)], &v, 2); }
    void write8 (uint32_t a, uint8_t v, Access* = nullptr) override { m[mask(a)] = v; }
    const uint8_t* host_ptr(uint32_t phys) override { ++host_reads; return m.data() + mask(phys); }
    uint8_t* host_ptr_mut(uint32_t phys) override { ++host_writes; return m.data() + mask(phys); }
};

static int passed = 0, total = 0;

static const uint32_t CODE  = 0x001000;
static const uint32_t SAFE  = 0x100000;   // section 1 base: AP=3
static const uint32_t FAULT = 0x200000;   // section 2 base: AP=0 (client domain, S=R=0 -> no access)
static const uint32_t TTB   = 0x300000;   // page-table physical base (own section, never mapped as VA)
static const uint32_t POISON = 0xA5A5A5A5u;

// ---- verified instruction encoders (ARM ARM A3/A5) -----------------------
// Copied/adapted from tests/jit/test_jit.cpp's enc:: namespace: hand-typed hex
// instruction words are exactly what caused several silent bugs earlier in
// this session (a wrong rotate field or P/U/S/W bit still assembles to a
// *valid* instruction, just the wrong one). Every encoding below is built the
// same verified way, plus two new small encoders (b_rel, swi_insn) that are
// self-checked against known-good constants in verify_encoders() below.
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
    // Unconditional branch whose target is `delta_words` words from THIS
    // instruction (delta=0 -> self/"B ."; delta=1 -> the very next word - a
    // no-op jump used only to force a JIT block boundary right before it).
    // Derivation: target = (this+8) + (sign_extend24(imm24)<<2), and we want
    // target = this + 4*delta, so sign_extend24(imm24) = delta - 2.
    static uint32_t b_rel(int delta_words, uint32_t cond = 0xE) {
        int32_t se = delta_words - 2;
        uint32_t imm24 = (uint32_t) se & 0xFFFFFFu;
        return (cond << 28) | (0x5u << 25) | imm24;
    }
    static uint32_t swi_insn(uint32_t cond = 0xE) { return (cond << 28) | (0xFu << 24); }  // SWI #0
} // namespace enc

// Sanity-check the two new encoders against known-good constants used
// elsewhere in the repo (B_SELF = 0xEAFFFFFE in tests/jit/test_jit.cpp; SWI #0
// = 0xEF000000 used directly in tests/arm/test_arm.cpp), instead of trusting
// the arithmetic by inspection.
static void verify_encoders() {
    if (enc::b_rel(0) != 0xEAFFFFFEu) { fprintf(stderr, "b_rel(0) encoder is wrong: got %08x\n", enc::b_rel(0)); abort(); }
    if (enc::b_rel(1) != 0xEAFFFFFFu) { fprintf(stderr, "b_rel(1) encoder is wrong: got %08x\n", enc::b_rel(1)); abort(); }
    if (enc::swi_insn() != 0xEF000000u) { fprintf(stderr, "swi_insn() encoder is wrong: got %08x\n", enc::swi_insn()); abort(); }
}

// ---- world: one full CPU + MMU + CP15 + physical RAM -----------------------
struct World {
    FlatRam ram;
    CP15 cp15;
    MMU mmu;
    ARM cpu;
    explicit World(size_t sz) : ram(sz), mmu(ram, cp15), cpu(ram) {
        cpu.set_cp15(&cp15);
        cpu.set_mmu(&mmu);
    }
};

// Section descriptor: 1 MB, domain 0, per the recipe in tests/arm/test_arm.cpp
// ("MMU translation (direct)" / "CPU load through the MMU"): a 1 MB section
// descriptor word is (pa_base & 0xFFF00000)|(AP<<10)|0x2; domain-client + AP=0
// makes ANY access (read or write) into that section raise a permission fault
// (since S=R=0 in the control register we set below); domain-client + AP=3
// grants full access.
static void write_section(FlatRam& ram, uint32_t va_1mb_index, uint32_t pa_base, uint32_t ap) {
    ram.write32(TTB + va_1mb_index * 4, (pa_base & 0xFFF00000u) | (ap << 10) | 0x2u);
}

static void mmu_setup(World& w) {
    write_section(w.ram, CODE  >> 20, 0x000000, 3);   // code + vectors: rw
    write_section(w.ram, SAFE  >> 20, SAFE,     3);   // safe data: rw
    write_section(w.ram, FAULT >> 20, FAULT,    0);   // faulting data: no access

    w.cpu.reset();
    w.cp15.write(0, 2, 0, 0, TTB);   // TTB
    w.cp15.write(0, 3, 0, 0, 0x1);   // domain 0 = client
    w.cp15.write(0, 1, 0, 0, 0x71);  // MMU on, S=R=0 (so AP=0 means "no access", not "ROM")

    w.ram.write32(VEC_DABT, enc::b_rel(0));   // "B ." at the data-abort vector: both engines
                                               // converge to a stable (mode=ABT, pc=VEC_DABT)
                                               // fixed point once a scenario's instruction aborts.
}

struct RegSeed { int idx; uint32_t val; };
struct MemSeed { uint32_t addr; uint32_t val; };

static void load(World& w, const std::vector<uint32_t>& code,
                  std::initializer_list<RegSeed> seeds,
                  std::initializer_list<MemSeed> mem_seeds) {
    mmu_setup(w);
    for (size_t i = 0; i < code.size(); i++) w.ram.write32(CODE + 4 * (uint32_t) i, code[i]);
    for (int i = 0; i < 15; i++) w.cpu.set_reg(i, POISON);
    for (auto& s : seeds) w.cpu.set_reg(s.idx, s.val);
    for (auto& m : mem_seeds) w.ram.write32(m.addr, m.val);
    w.cpu.set_reg(15, CODE);
}

static void run_interp(World& w, int budget) { for (int i = 0; i < budget; i++) w.cpu.step(); }

static void scalar_mapping_cache()
{
    total++;
    World w(1u<<22);
    mmu_setup(w);
    bool ok = true;
    for (uint32_t i=0; i<100; ++i) {
        w.cpu.jit_store32(SAFE+0x100, i, CODE+8);
        ok &= w.cpu.jit_load32(SAFE+0x100, CODE+8) == i;
    }
    ok &= w.ram.host_reads < 4 && w.ram.host_writes < 4;
    if (!ok) printf("    repeated data pointer lookups: read=%u write=%u\n", w.ram.host_reads, w.ram.host_writes);
    // A TLB invalidation must retire the cached host pointer as well.
    w.ram.write32(FAULT+0x100, 0x789abcde);
    write_section(w.ram, SAFE>>20, FAULT, 3);
    w.cp15.write(0,8,7,0,0);
    ok &= w.cpu.jit_load32(SAFE+0x100, CODE+8) == 0x789abcde;
    w.cpu.jit_store32(SAFE+0x100, 0x12345678, CODE+8);
    ok &= w.ram.read32(FAULT+0x100) == 0x12345678 && w.ram.read32(SAFE+0x100) == 99;
    w.cp15.write(0,3,0,0,0); // revoke the domain after a warm cache
    w.cpu.jit_load32(SAFE+0x100, CODE+8);
    ok &= w.cpu.mode() == MODE_ABT && (w.cp15.fsr()&15)==13 && w.cp15.far()==SAFE+0x100;
    // Privileged-only mappings cannot leak through a cached user access.
    mmu_setup(w);
    write_section(w.ram, SAFE>>20, SAFE, 1);
    w.cp15.write(0,8,7,0,0);
    ok &= w.cpu.jit_load32(SAFE+0x100, CODE+8) == 99;
    w.cpu.set_cpsr_raw(MODE_USR);
    w.cpu.jit_load32(SAFE+0x100, CODE+8);
    ok &= w.cpu.mode() == MODE_ABT && (w.cp15.fsr()&15)==13;
    if (ok) { ++passed; printf("  ok   scalar pointer cache, remap and permissions\n"); }
    else printf("  FAIL scalar pointer cache, remap and permissions\n");
}

// Returns false if MAP_JIT is unavailable (caller reports and bails on this scenario).
static bool run_jit(World& w, int budget) {
    Jit jit;
    if (!jit.ok()) return false;
    int done = 0;
    while (done < budget) done += jit.run(w.cpu, budget - done);
    return true;
}

// idx 0-15 = r0-r15, 16 = cpsr, 17 = spsr, 18 = mode().
struct RegCheck { int idx; uint32_t want; const char* label; };
struct MemCheck { uint32_t addr; uint32_t want; const char* label; };

static uint32_t get_check_val(ARM& cpu, int idx) {
    if (idx <= 15) return cpu.reg(idx);
    if (idx == 16) return cpu.cpsr();
    if (idx == 17) return cpu.spsr();
    return cpu.mode();
}

// Runs `code` on a pure-interpreter world and a JIT-driven world, then:
//  1. checks every named RegCheck/MemCheck against BOTH engines independently
//     (so a bug shared by both engines can't hide behind cross-engine
//     agreement), and
//  2. cross-diffs the FULL r0-r15/cpsr/spsr state between the two engines as
//     an additional net for anything not explicitly asserted.
static void run_scenario(const char* name,
                          const std::vector<uint32_t>& code,
                          std::initializer_list<RegSeed> seeds,
                          std::initializer_list<MemSeed> mem_seeds,
                          std::initializer_list<RegCheck> reg_checks,
                          std::initializer_list<MemCheck> mem_checks,
                          int budget = 64)
{
    total++;
    bool ok = true;

    World wi(1u << 22); load(wi, code, seeds, mem_seeds); run_interp(wi, budget);
    World wj(1u << 22); load(wj, code, seeds, mem_seeds);
    if (!run_jit(wj, budget)) { printf("  FAIL %-40s (MAP_JIT unavailable)\n", name); return; }

    for (auto& c : reg_checks) {
        uint32_t vi = get_check_val(wi.cpu, c.idx), vj = get_check_val(wj.cpu, c.idx);
        if (vi != c.want) { ok = false; printf("    %-30s int=%08x want=%08x  <-- interp mismatch\n", c.label, vi, c.want); }
        if (vj != c.want) { ok = false; printf("    %-30s jit =%08x want=%08x  <-- jit mismatch\n", c.label, vj, c.want); }
    }
    for (auto& m : mem_checks) {
        uint32_t vi = wi.ram.read32(m.addr), vj = wj.ram.read32(m.addr);
        if (vi != m.want) { ok = false; printf("    %-30s int=%08x want=%08x  <-- interp mismatch\n", m.label, vi, m.want); }
        if (vj != m.want) { ok = false; printf("    %-30s jit =%08x want=%08x  <-- jit mismatch\n", m.label, vj, m.want); }
    }

    for (int i = 0; i < 16; i++)
        if (wi.cpu.reg(i) != wj.cpu.reg(i)) { ok = false; printf("    DIFF r%-2d int=%08x jit=%08x\n", i, wi.cpu.reg(i), wj.cpu.reg(i)); }
    if (wi.cpu.cpsr() != wj.cpu.cpsr()) { ok = false; printf("    DIFF cpsr int=%08x jit=%08x\n", wi.cpu.cpsr(), wj.cpu.cpsr()); }
    if (wi.cpu.spsr() != wj.cpu.spsr()) { ok = false; printf("    DIFF spsr int=%08x jit=%08x\n", wi.cpu.spsr(), wj.cpu.spsr()); }

    if (ok) { passed++; printf("  ok   %-40s\n", name); }
    else    { printf("  FAIL %-40s\n", name); }
}

// ---- fault status / fault address reporting ------------------------------
//
// RISC OS 5 does not merely "take an abort" - it DISPATCHES on CP15's fault
// status and fault address. Kernel/s/AMBControl/memmap's AMB_LazyFixUp maps a
// lazily-allocated application-slot page only if FSR[3:0] == 7 (page
// translation) and FAR is inside the current slot; anything else falls through
// to "Internal error: abort on data transfer at &X". So an FSR of the wrong
// class, or an FAR that is not the faulting address, does not show up as a
// wrong number anywhere - it shows up as a machine that dies on perfectly
// ordinary lazy page faults. Nothing else in the suite pins these down.
//
// Each case below builds the descriptor that produces exactly one fault class
// and asserts the encoded (domain << 4) | status, plus FAR == the faulting VA,
// on BOTH engines.
static void fault_status_scenarios()
{
    // Own address map, so the page-table shapes here cannot disturb the
    // section-only map the scenarios above rely on.
    static const uint32_t F_CODE  = 0x001000;
    static const uint32_t F_SAFE  = 0x100000;   // section, AP=3, domain 0
    static const uint32_t F_PERM  = 0x200000;   // section, AP=0, domain 0 -> section permission
    static const uint32_t F_TTB   = 0x300000;   // L1 table (16 KB)
    static const uint32_t F_PT2   = 0x304000;   // L2 coarse table (1 KB), domain 1
    static const uint32_t F_GAP   = 0x400000;   // L1 descriptor 0 -> section translation
    static const uint32_t F_CRS   = 0x500000;   // via the coarse table

    struct Case { const char* label; uint32_t va; uint32_t want_fsr; };
    const Case cases[] = {
        // Section translation: no L1 descriptor at all. The ARM ARM leaves the
        // domain field UNPREDICTABLE here (there is no descriptor to read it
        // from), so it is reported as 0.
        { "section translation (FSR &05)", F_GAP + 0x40,  0x05 },
        // Page translation - the ONE code AMB_LazyFixUp accepts. Domain 1
        // comes from the L1 coarse descriptor and must appear in FSR[7:4].
        { "page translation    (FSR &17)", F_CRS + 0x1004, 0x17 },
        // Section permission: descriptor present, AP=0 with S=R=0.
        { "section permission  (FSR &0D)", F_PERM + 0x8,  0x0D },
        // Page permission: L2 descriptor present, AP=0.
        { "page permission     (FSR &1F)", F_CRS + 0x2008, 0x1F },
    };

    for (const auto& c : cases) {
        total++;
        bool ok = true;
        for (int engine = 0; engine < 2; engine++) {
            World w(1u << 23);
            w.ram.write32(F_TTB + (F_CODE >> 20) * 4, (0x000000u) | (3u << 10) | 0x2u);
            w.ram.write32(F_TTB + (F_SAFE >> 20) * 4, (F_SAFE)    | (3u << 10) | 0x2u);
            w.ram.write32(F_TTB + (F_PERM >> 20) * 4, (F_PERM)    | (0u << 10) | 0x2u);
            w.ram.write32(F_TTB + (F_GAP  >> 20) * 4, 0);                        // absent
            w.ram.write32(F_TTB + (F_CRS  >> 20) * 4, (F_PT2 & 0xFFFFFC00u) | (1u << 5) | 0x1u);
            // L2: page 0 present (AP=3 in all four sub-pages), page 1 absent,
            // page 2 present but AP=0.
            const uint32_t ap3 = (3u << 10) | (3u << 8) | (3u << 6) | (3u << 4);
            w.ram.write32(F_PT2 + 0 * 4, (F_SAFE & 0xFFFFF000u) | ap3 | 0x2u);
            w.ram.write32(F_PT2 + 1 * 4, 0);
            w.ram.write32(F_PT2 + 2 * 4, (F_SAFE & 0xFFFFF000u) | 0x2u);

            w.cpu.reset();
            w.cp15.write(0, 2, 0, 0, F_TTB);   // TTB
            w.cp15.write(0, 3, 0, 0, 0x5);     // domains 0 and 1 = client
            w.cp15.write(0, 1, 0, 0, 0x71);    // MMU on, S=R=0
            w.ram.write32(VEC_DABT, enc::b_rel(0));

            w.ram.write32(F_CODE + 0, enc::ldr_imm(1, 0, 0));   // LDR r1,[r0]
            w.ram.write32(F_CODE + 4, enc::swi_insn());          // canary
            for (int i = 0; i < 15; i++) w.cpu.set_reg(i, POISON);
            w.cpu.set_reg(0, c.va);
            w.cpu.set_reg(15, F_CODE);

            if (engine == 0) run_interp(w, 32);
            else if (!run_jit(w, 32)) { printf("  FAIL %-40s (MAP_JIT unavailable)\n", c.label); return; }

            const char* who = engine == 0 ? "int" : "jit";
            if (w.cpu.mode() != MODE_ABT) {
                ok = false; printf("    %-30s %s mode=%02x want=%02x\n", c.label, who, w.cpu.mode(), MODE_ABT);
            }
            if (w.cp15.fsr() != c.want_fsr) {
                ok = false; printf("    %-30s %s fsr=%08x want=%08x\n", c.label, who, w.cp15.fsr(), c.want_fsr);
            }
            if (w.cp15.far() != c.va) {
                ok = false; printf("    %-30s %s far=%08x want=%08x\n", c.label, who, w.cp15.far(), c.va);
            }
        }
        if (ok) { passed++; printf("  ok   %-40s\n", c.label); }
        else    { printf("  FAIL %-40s\n", c.label); }
    }
}

// A by-MVA TLB invalidate is not self-modifying code: the physical memory can
// stay untouched while a virtual application slot is remapped underneath it.
// This pins the JIT contract directly. The raw bus writes deliberately bypass
// its SMC tracker; only CP15's MVA notification may evict the stale block.
static void tlbi_mva_evicts_virtual_block()
{
    total++;
    World w(1u << 22);
    w.cp15.set_arch_v7(true);
    w.cpu.reset();
    w.ram.write32(CODE + 0, enc::mov(0, 1));
    w.ram.write32(CODE + 4, enc::b_rel(0));
    w.cpu.set_reg(15, CODE);

    Jit jit;
    if (!jit.ok()) { printf("  FAIL %-40s (MAP_JIT unavailable)\n", "TLBI MVA evicts virtual block"); return; }
    jit.run(w.cpu, 4);
    const uint64_t flushes_before = jit.flushes_gen();

    // Simulate a newly mapped page at the same virtual address.
    w.ram.write32(CODE + 0, enc::mov(0, 2));
    w.cp15.write(0, 8, 5, 1, CODE);  // TLBIMVA: one MVA, not a global flush
    w.cpu.set_reg(0, 0);
    w.cpu.set_reg(15, CODE);
    jit.run(w.cpu, 4);

    const bool ok = w.cpu.reg(0) == 2 && jit.pages_invalidated() != 0 &&
                    jit.flushes_gen() == flushes_before;
    if (ok) { passed++; printf("  ok   %-40s\n", "TLBI MVA evicts virtual block"); }
    else {
        printf("  FAIL %-40s r0=%08x pages=%llu flushes=%llu/%llu\n",
               "TLBI MVA evicts virtual block", w.cpu.reg(0),
               (unsigned long long)jit.pages_invalidated(),
               (unsigned long long)jit.flushes_gen(),
               (unsigned long long)flushes_before);
    }
}

int main() {
    // Run the WHOLE file with the abort tracer live. It is not decoration: the
    // tracer reads guest memory (the faulting instruction, and at level 2 the
    // bytes around r11/r12/sp) through the MMU, and a read that faults calls
    // MMU::raise, which overwrites the very FSR/FAR the kernel is about to
    // dispatch on. That really happened - with the level-2 dumps enabled,
    // HostFS3 page-probe aborts that had been recovered by AMB_LazyFixUp
    // started dying as "Internal error: abort on data transfer" instead, i.e.
    // the debugging tool changed the bug. take_exception now snapshots and
    // restores the pair; with the tracer on for every scenario here, losing
    // that restore turns the fault-status checks below red.
#ifdef _WIN32
    _putenv_s("CoreV5TE_ABTRACE","2");
#else
    setenv("CoreV5TE_ABTRACE", "2", 1);
#endif
    // Its output goes to stderr and would bury the results; every line this
    // test reports is on stdout, so silencing fd 2 loses nothing.
    fflush(stderr);
    if (FILE* devnull = freopen("/dev/null", "w", stderr)) (void) devnull;

    verify_encoders();
    scalar_mapping_cache();
    fault_status_scenarios();
    tlbi_mva_evicts_virtual_block();

    const uint32_t RESET_CPSR = MODE_SVC | PSR_I | PSR_F;   // 0xD3: cpsr at reset, unchanged up to the fault in every scenario below

    // Exercise direct loads AND stores behind an enabled MMU, including
    // decrement-before addressing and writeback. Fault scenarios below still
    // require partial transfers across a boundary to use per-word accesses.
    run_scenario("bulk copy through enabled MMU",
        {enc::block(true, 9, 0x1e, false, true, false, true),
         enc::block(false, 10, 0x1e, true, false, false, true), enc::b_rel(0)},
        {{9, SAFE+0x100}, {10, SAFE+0x210}},
        {{SAFE+0x100, 0x12345678}, {SAFE+0x104, 0xabcdef01},
         {SAFE+0x108, 0x76543210}, {SAFE+0x10c, 0x10fedcba}},
        {{9, SAFE+0x110, "load writeback"}, {10, SAFE+0x200, "store writeback"},
         {18, MODE_SVC, "no data abort"}},
        {{SAFE+0x200, 0x12345678, "first word"}, {SAFE+0x204, 0xabcdef01, "second word"},
         {SAFE+0x208, 0x76543210, "third word"}, {SAFE+0x20c, 0x10fedcba, "last word"}});

    // ---- Scenario 1: plain LDR that faults --------------------------------
    // LDR r1,[r0,#0x10]! into the no-access section. Destination (r1) and base
    // (r0, despite W=1) must both be untouched: op_single_data_transfer checks
    // the abort BEFORE either write_reg(rn,wb) or write_reg(rd,val), and
    // Jit::emit_ldr_str's cbnz-on-fault exits before its matching str_w's.
    {
        std::vector<uint32_t> code;
        size_t idx_fault = code.size(); code.push_back(enc::ldr_imm(1, 0, 0x10, /*W*/true));
        code.push_back(enc::swi_insn());   // canary: must never be reached
        uint32_t ret_pc = CODE + 4 * (uint32_t) idx_fault + 8;

        run_scenario("ldr fault: dest+base untouched", code,
            { {0, FAULT} },
            {},
            { {1, POISON, "r1 (dest) untouched"},
              {0, FAULT,  "r0 (base) untouched (no wb)"},
              {18, MODE_ABT, "mode == ABT"},
              {14, ret_pc, "r14_abt == fault_pc+8"},
              {17, RESET_CPSR, "spsr_abt == old cpsr"},
              {15, (uint32_t) VEC_DABT, "pc settled at abort vector"} },
            {});
    }

    // ---- Scenario 2: plain STR that faults ---------------------------------
    {
        std::vector<uint32_t> code;
        size_t idx_fault = code.size(); code.push_back(enc::str_imm(2, 0, 0x20, /*W*/true));
        code.push_back(enc::swi_insn());
        uint32_t ret_pc = CODE + 4 * (uint32_t) idx_fault + 8;
        const uint32_t target = FAULT + 0x20;

        run_scenario("str fault: base untouched, mem untouched", code,
            { {0, FAULT}, {2, 0x77} },
            { {target, 0xFEEDFACEu} },
            { {0, FAULT, "r0 (base) untouched (no wb)"},
              {18, MODE_ABT, "mode == ABT"},
              {14, ret_pc, "r14_abt == fault_pc+8"},
              {17, RESET_CPSR, "spsr_abt == old cpsr"},
              {15, (uint32_t) VEC_DABT, "pc settled at abort vector"} },
            { {target, 0xFEEDFACEu, "mem[target] never written"} });
    }

    // ---- Scenario 3: LDM straddling the safe/faulting boundary ------------
    // IA, base = SAFE_end-16, 5 registers {r1-r5}: r1..r4 land in the safe
    // section (loaded correctly), r5's transfer lands exactly at FAULT and
    // aborts. Confirms partial loads survive, the faulting dest is untouched,
    // and writeback (W=1) does NOT happen even though it's requested -
    // op_block_data_transfer's `if (W) write_reg(rn,wb)` is AFTER the loop and
    // is skipped by the early `return` on abort; Jit::emit_ldm_stm's writeback
    // str_w is likewise after every per-register exit branch.
    // A b_rel(1) trampoline precedes the LDM so it is the FIRST instruction of
    // its own JIT block (translate() ends the previous block at the branch).
    {
        const uint32_t base = SAFE + 0x100000 - 0x10;   // 0x1FFFF0: last 4 safe words + first faulting word
        std::vector<uint32_t> code;
        code.push_back(enc::b_rel(1));
        size_t idx_fault = code.size(); code.push_back(enc::block(true, 0, 0x3E /*r1-r5*/, false, true, false, true));
        code.push_back(enc::swi_insn());   // canary
        uint32_t ret_pc = CODE + 4 * (uint32_t) idx_fault + 8;

        run_scenario("ldm straddling fault: partial load, no wb", code,
            { {0, base} },
            { {base + 0,  0x11}, {base + 4,  0x22}, {base + 8,  0x33}, {base + 12, 0x44} },
            { {1, 0x11, "r1 loaded (before fault)"},
              {2, 0x22, "r2 loaded (before fault)"},
              {3, 0x33, "r3 loaded (before fault)"},
              {4, 0x44, "r4 loaded (before fault)"},
              {5, POISON, "r5 (faulting dest) untouched"},
              {0, base, "r0 (base) untouched (wb skipped on abort)"},
              {18, MODE_ABT, "mode == ABT"},
              {14, ret_pc, "r14_abt == fault_pc+8"},
              {17, RESET_CPSR, "spsr_abt == old cpsr"},
              {15, (uint32_t) VEC_DABT, "pc settled at abort vector"} },
            {});
    }

    // ---- Scenario 3b: the base register is ALSO in the register list --------
    // ARMv5/XScale uses the BASE RESTORED abort model, and RISC OS probes for
    // it (CPUFlag_BaseRestored) before enabling lazy application-space mapping.
    // With laziness on, faulting on an unmapped slot page is routine: the
    // handler maps the page and RESTARTS the instruction. That restart only
    // works if the base still holds an address - so a base that was itself
    // loaded before the abort must be put back, or the retry reads from
    // transferred data. Scenario 3 above keeps the base OUT of the list, which
    // is why this went unnoticed until !Paint died in
    // `LDMNEIA R5,{R5,R6}` walking a sprite palette across a page boundary.
    {
        const uint32_t base = SAFE + 0x100000 - 0x4;    // last safe word, then FAULT
        std::vector<uint32_t> code;
        code.push_back(enc::b_rel(1));
        size_t idx_fault = code.size();
        // LDMIA r0, {r0, r1} - base r0 is the FIRST register loaded.
        code.push_back(enc::block(true, 0, 0x3 /*r0,r1*/, false, true, false, false));
        code.push_back(enc::swi_insn());   // canary
        uint32_t ret_pc = CODE + 4 * (uint32_t) idx_fault + 8;

        run_scenario("ldm with base in list: base restored on abort", code,
            { {0, base} },
            { {base, 0xDEADBEEF} },          // r0 loads this, then r1 faults
            { {0, base, "r0 (base, and loaded) RESTORED for the retry"},
              {18, MODE_ABT, "mode == ABT"},
              {14, ret_pc, "r14_abt == fault_pc+8"},
              {15, (uint32_t) VEC_DABT, "pc settled at abort vector"} },
            {});
    }

    // ---- Scenario 4: same LDM, but with trailing instructions in the SAME
    // JIT block that must NOT execute -----------------------------------------
    // Proves a mid-transfer abort abandons the REST of the compiled block
    // (Jit::emit_ldm_stm's per-register cbnz jumps straight to the block
    // epilogue), not just the current guest instruction: two more compilable
    // instructions (MOV r9,#99 / MOV r10,#88) sit right after the faulting
    // LDM in the same translated function and must leave r9/r10 untouched.
    {
        const uint32_t base = SAFE + 0x100000 - 0x10;
        std::vector<uint32_t> code;
        code.push_back(enc::b_rel(1));
        size_t idx_fault = code.size(); code.push_back(enc::block(true, 0, 0x3E, false, true, false, true));
        code.push_back(enc::mov(9, 99));    // must NOT execute
        code.push_back(enc::mov(10, 88));   // must NOT execute
        code.push_back(enc::swi_insn());    // canary
        uint32_t ret_pc = CODE + 4 * (uint32_t) idx_fault + 8;

        run_scenario("ldm fault mid-block: trailing insns skipped", code,
            { {0, base} },
            { {base + 0, 0x11}, {base + 4, 0x22}, {base + 8, 0x33}, {base + 12, 0x44} },
            { {1, 0x11, "r1 loaded (before fault)"},
              {2, 0x22, "r2 loaded (before fault)"},
              {3, 0x33, "r3 loaded (before fault)"},
              {4, 0x44, "r4 loaded (before fault)"},
              {5, POISON, "r5 (faulting dest) untouched"},
              {0, base, "r0 (base) untouched (wb skipped)"},
              {9, POISON, "r9 untouched (trailing MOV skipped)"},
              {10, POISON, "r10 untouched (trailing MOV skipped)"},
              {18, MODE_ABT, "mode == ABT"},
              {14, ret_pc, "r14_abt == fault_pc+8"},
              {17, RESET_CPSR, "spsr_abt == old cpsr"},
              {15, (uint32_t) VEC_DABT, "pc settled at abort vector"} },
            {});
    }

    // ---- Scenario 5: STM straddling the boundary, mid-block abort ---------
    // Store-side analogue of #3/#4: r1..r4's stores to the safe section must
    // actually land in memory (both engines' memory contents compared, not
    // just registers), r5's store into the faulting section must never reach
    // the bus at all (ARM::mem_write32 checks the MMU abort BEFORE calling
    // bus_.write32), no writeback, and a trailing MOV r11 in the same block
    // must not execute.
    {
        const uint32_t base = SAFE + 0x100000 - 0x10;
        const uint32_t fault_addr = base + 16;   // == FAULT (0x200000)
        std::vector<uint32_t> code;
        code.push_back(enc::b_rel(1));
        size_t idx_fault = code.size(); code.push_back(enc::block(false, 0, 0x3E, false, true, false, true));
        code.push_back(enc::mov(11, 77));   // must NOT execute
        code.push_back(enc::swi_insn());    // canary
        uint32_t ret_pc = CODE + 4 * (uint32_t) idx_fault + 8;

        run_scenario("stm fault mid-block: partial store, no wb", code,
            { {0, base}, {1, 0xAAAAAAAAu}, {2, 0xBBBBBBBBu}, {3, 0xCCCCCCCCu}, {4, 0xDDDDDDDDu}, {5, 0xEEEEEEEEu} },
            { {base + 0, 0xFEEDFACEu}, {base + 4, 0xFEEDFACEu}, {base + 8, 0xFEEDFACEu}, {base + 12, 0xFEEDFACEu},
              {fault_addr, 0xBAADF00Du} },
            { {0, base, "r0 (base) untouched (wb skipped)"},
              {11, POISON, "r11 untouched (trailing MOV skipped)"},
              {18, MODE_ABT, "mode == ABT"},
              {14, ret_pc, "r14_abt == fault_pc+8"},
              {17, RESET_CPSR, "spsr_abt == old cpsr"},
              {15, (uint32_t) VEC_DABT, "pc settled at abort vector"} },
            { {base + 0, 0xAAAAAAAAu, "mem[base+0] written before fault"},
              {base + 4, 0xBBBBBBBBu, "mem[base+4] written before fault"},
              {base + 8, 0xCCCCCCCCu, "mem[base+8] written before fault"},
              {base + 12, 0xDDDDDDDDu, "mem[base+12] written before fault"},
              {fault_addr, 0xBAADF00Du, "mem[fault_addr] never written"} });
    }

    printf("test_jit_mmu: %d/%d passed\n", passed, total);
    return passed == total ? 0 : 1;
}
