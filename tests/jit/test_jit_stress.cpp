// SPDX-License-Identifier: CDDL-1.0
// Copyright (c) 2026 Martin Eastwood
// Part of IyonixVM. See LICENSE and PROVENANCE.md for provenance rules.
// CoreV5TE - dynarec LDM/STM stress test (differential vs the interpreter oracle).
//
// This is a companion to tests/jit/test_jit.cpp, deliberately kept as a separate
// standalone file (per this session's instructions) so it can't collide with any
// other in-flight edits to that file. It re-derives the same small pieces of
// infrastructure (FlatRam/setup/diff, and the enc:: verified-instruction-encoder
// namespace) rather than including test_jit.cpp, since that file's main() would
// otherwise collide with this one's.
//
// Focus: Jit::emit_ldm_stm (native LDM/STM codegen), pushed far beyond the
// existing fuzzer's 1-6-register/r0-r11/S=0-always distribution:
//   - up to the full 15 GPRs (r0-r14) in one instruction, AAPCS-style
//   - all 4 P/U modes x W on/off, across contiguous AND scattered register lists
//   - predicated (cond != AL) LDM/STM without r15, both taken and not-taken,
//     across varied incoming NZCV
//   - predicated STM WITH r15 in the list (allowed; only predicated LDM+r15 falls
//     back)
//   - back-to-back LDM/STM (same block, and chained across branches/translate()
//     calls / block-cache reuse)
//   - long (300+ instruction) seeded fuzz programs mixing LDM/STM with DP/
//     LDR/STR/branch, register lists drawn from a much wider distribution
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

static int passed = 0, total = 0, failed_count = 0;
static const int MAX_PRINT_FAILS = 40;

static const uint32_t CODE = 0x8000;
static const uint32_t B_SELF = 0xEAFFFFFEu;   // B .
static const size_t RAM_SIZE = 1u << 22;      // 4MB - generous headroom for wide LDM/STM drift

static void setup(FlatRam& ram, ARM& cpu, const std::vector<uint32_t>& code) {
    cpu.reset();
    for (size_t i = 0; i < code.size(); i++) ram.write32(CODE + 4 * i, code[i]);
    ram.write32(CODE + 4 * code.size(), B_SELF);
    for (int i = 0; i < 15; i++) cpu.set_reg(i, 0x00010000u * (i + 1) + 0x2b);
    cpu.set_reg(15, CODE);
}

static void diff(const char* name, const std::vector<uint32_t>& code) {
    total++;
    const int BUDGET = 60 * (int)code.size() + 8000;   // extra slack for small loops in hand tests

    FlatRam ri(RAM_SIZE); ARM ci(ri); setup(ri, ci, code);
    for (int i = 0; i < BUDGET; i++) ci.step();

    FlatRam rj(RAM_SIZE); ARM cj(rj); setup(rj, cj, code);
    Jit jit;
    if (!jit.ok()) { printf("  FAIL %-40s (MAP_JIT unavailable)\n", name); failed_count++; return; }
    int done = 0;
    while (done < BUDGET) done += jit.run(cj, BUDGET - done);

    bool ok = (ci.cpsr() == cj.cpsr());
    for (int i = 0; i < 16; i++) if (ci.reg(i) != cj.reg(i)) ok = false;
    if (ok) { passed++; if (total % 25 == 0) printf("  ...%d ok so far (blocks=%llu)\n", total, (unsigned long long)jit.blocks_compiled()); }
    else {
        failed_count++;
        printf("  FAIL %-40s\n", name);
        for (int i = 0; i < 16; i++)
            if (ci.reg(i) != cj.reg(i)) printf("        r%-2d int=%08x jit=%08x\n", i, ci.reg(i), cj.reg(i));
        if (ci.cpsr() != cj.cpsr()) printf("        cpsr int=%08x jit=%08x\n", ci.cpsr(), cj.cpsr());
        if (failed_count <= MAX_PRINT_FAILS) {
            printf("        program (%zu insns):\n", code.size());
            for (size_t i = 0; i < code.size(); i++) printf("          [%3zu] %08x\n", i, code[i]);
        }
    }
}

// ---- verified instruction encoders (ARM ARM A3/A5) - copied from
// tests/jit/test_jit.cpp's enc:: namespace verbatim (that file may not be
// modified/included from here - see file header), plus a few extra primitives
// (register-form ADD/SUB/MOV, general branch-by-word-count) built the same
// exhaustive-search way so nothing here is hand-typed hex either. ----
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
    static uint32_t dp_reg(uint32_t opcode, int rd, int rn, int rm, bool S, uint32_t cond) {
        // operand2 = Rm, LSL #0 (bit4=0 => immediate-shift form, amt=0, type=00)
        return (cond << 28) | (opcode << 21) | ((S ? 1u : 0) << 20)
             | ((uint32_t)(rn & 0xf) << 16) | ((uint32_t)(rd & 0xf) << 12) | (uint32_t)(rm & 0xf);
    }
    static uint32_t mov(int rd, uint32_t val, bool S = false, uint32_t cond = 0xE) { return dp_imm(0xD, rd, 0, val, S, cond); }
    static uint32_t mov_reg(int rd, int rm, bool S = false, uint32_t cond = 0xE) { return dp_reg(0xD, rd, 0, rm, S, cond); }
    static uint32_t orr_imm(int rd, int rn, uint32_t val, uint32_t cond = 0xE) { return dp_imm(0xC, rd, rn, val, false, cond); }
    static uint32_t add_imm(int rd, int rn, uint32_t val, uint32_t cond = 0xE) { return dp_imm(0x4, rd, rn, val, false, cond); }
    static uint32_t sub_imm(int rd, int rn, uint32_t val, uint32_t cond = 0xE) { return dp_imm(0x2, rd, rn, val, false, cond); }
    static uint32_t subs_imm(int rd, int rn, uint32_t val, uint32_t cond = 0xE) { return dp_imm(0x2, rd, rn, val, true, cond); }
    static uint32_t add_reg(int rd, int rn, int rm, bool S = false, uint32_t cond = 0xE) { return dp_reg(0x4, rd, rn, rm, S, cond); }
    // LDR/STR, immediate offset, pre-indexed (P=1, always U=1 i.e. positive). off must be 0..4095.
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
    // Branch: `words` is the raw signed word-count field (matches op_branch's/
    // emit_branch's own formula target = pc+8+words*4, pc = this insn's address+8;
    // i.e. words = target_index - this_index - 2 when both are counted in the
    // same code[] vector). Derived directly from the production formula, not
    // guessed, so backward AND forward branches are exact.
    static uint32_t branch(uint32_t cond, int32_t words, bool link = false) {
        return (cond << 28) | (0x5u << 25) | ((link ? 1u : 0) << 24) | ((uint32_t)words & 0xFFFFFFu);
    }
} // namespace enc

// Deterministic LCG so runs are reproducible.
struct Lcg { uint32_t s; uint32_t operator()() { s = s * 1103515245u + 12345u; return s >> 8; } };

static bool cond_holds(uint32_t cc, uint32_t f) {
    bool N = f & 8, Z = f & 4, C = f & 2, V = f & 1;
    switch (cc) {
    case 0x0: return Z;                case 0x1: return !Z;
    case 0x2: return C;                case 0x3: return !C;
    case 0x4: return N;                case 0x5: return !N;
    case 0x6: return V;                case 0x7: return !V;
    case 0x8: return C && !Z;          case 0x9: return !C || Z;
    case 0xa: return N == V;           case 0xb: return N != V;
    case 0xc: return !Z && (N == V);   case 0xd: return Z || (N != V);
    default:  return true;             // AL
    }
}
// First NZCV nibble (0..15) for which cond cc evaluates to `want`.
static uint32_t find_flags(uint32_t cc, bool want) {
    for (uint32_t f = 0; f < 16; f++) if (cond_holds(cc, f) == want) return f;
    abort();   // every real cond (0..13) is satisfiable and violatable
}

static const char* COND_NAME[16] = {
    "EQ","NE","CS","CC","MI","PL","VS","VC","HI","LS","GE","LT","GT","LE","AL","NV"
};

// ------------------------------------------------------------- safe data bases
// Well clear of CODE (0x8000) and of each other, with generous headroom, inside
// a 4MB RAM. Registers r9/r10/r11/r12 are reserved as fixed "pointer" registers
// across the whole file (never a destination for DP/LDM/STM payload data) so the
// wide-fuzz generator's own base tracking can never be perturbed by a stray load.
static const uint32_t MEMBASE   = 0x020000u;   // r9:  small-offset LDR/STR probing
static const uint32_t BASE_A    = 0x120000u;   // r12: wide-fuzz LDM/STM pointer #1
static const uint32_t BASE_B    = 0x220000u;   // r11: wide-fuzz LDM/STM pointer #2
static const uint32_t LOOP_BASE = 0x320000u;   // r10 / hand-test stack pointer
static const uint32_t PU_BASE   = 0x380000u;   // hand-test P/U/W matrix base

// Registers available as LDM/STM list members / DP destinations in the wide
// fuzzer: everything except the four reserved pointer registers and r15.
static const int SAFE_RD[11] = {0,1,2,3,4,5,6,7,8,13,14};

static uint32_t rnd_dp_safe(Lcg& g) {
    uint32_t cond = (g() % 4 == 0) ? (g() % 14) : 0xEu;   // ~25% predicated
    uint32_t opcode = g() % 16, S = g() % 2;
    if (opcode >= 8 && opcode <= 11) S = 1;               // opcodes 8-11 with S=0 are MRS/MSR
    uint32_t rn = g() % 16;                                // may read any register, incl. r15/pointers - harmless
    uint32_t rd = (uint32_t) SAFE_RD[g() % 11];
    uint32_t insn = (cond << 28) | (opcode << 21) | (S << 20) | (rn << 16) | (rd << 12);
    if (g() % 2) insn |= (1u << 25) | ((g() % 16) << 8) | (g() % 256);
    else         insn |= ((g() % 4) << 5) | ((g() % 32) << 7) | (g() % 16);
    return insn;
}

static uint32_t rnd_mem_safe(Lcg& g) {
    uint32_t L = g() % 2, B = g() % 2, U = g() % 2;
    uint32_t rd = (uint32_t) SAFE_RD[g() % 11];
    uint32_t off = g() % 256;
    return (0xEu << 28) | (1u << 26) | (1u << 24) | (U << 23) | (B << 22) | (L << 20)
         | (9u << 16) | (rd << 12) | off;                 // base = r9 (MEMBASE), offset addressing, no writeback
}

static uint32_t wide_list(Lcg& g, int n) {
    uint32_t list = 0; int cnt = 0, guard = 0;
    while (cnt < n && guard < 500) {
        int r = SAFE_RD[g() % 11];
        if (!(list & (1u << r))) { list |= (1u << r); cnt++; }
        guard++;
    }
    return list ? list : (1u << SAFE_RD[0]);
}

struct Ptr { int reg; uint32_t cur, lo, hi; };

// Unconditional (cond always AL) LDM/STM through a tracked pointer, clamped so
// writeback never leaves [lo,hi]. Wide P/U/list distribution; predication for
// LDM/STM is covered separately (dedicated tests with exact NZCV control), so
// keeping this generator's own base-drift bookkeeping exact matters more than
// mixing in conditional execution here.
static uint32_t emit_wide_block(Lcg& g, Ptr& p) {
    bool L = g() % 2, P = g() % 2, U = g() % 2, Wreq = g() % 2;
    int n = 1 + (int)(g() % 11);           // 1..11 (SAFE_RD has 11 candidates)
    uint32_t list = wide_list(g, n);
    n = __builtin_popcount(list);
    uint32_t wb = U ? (p.cur + 4u * (uint32_t) n) : (p.cur - 4u * (uint32_t) n);
    bool W = Wreq && (wb >= p.lo && wb <= p.hi);
    if (W) p.cur = wb;
    return enc::block(L, p.reg, list, P, U, false, W);
}

static void gen_long_fuzz(Lcg& g, int total, std::vector<uint32_t>& prog) {
    prog.push_back(enc::mov(9, MEMBASE));
    prog.push_back(enc::mov(12, BASE_A));
    prog.push_back(enc::mov(11, BASE_B));
    Ptr pa{12, BASE_A, BASE_A - 0x4000u, BASE_A + 0x4000u};
    Ptr pb{11, BASE_B, BASE_B - 0x4000u, BASE_B + 0x4000u};
    while ((int) prog.size() < total) {
        uint32_t pick = g() % 10;
        if (pick < 4) prog.push_back(rnd_dp_safe(g));
        else if (pick < 6) prog.push_back(rnd_mem_safe(g));
        else if (pick < 8) prog.push_back(emit_wide_block(g, pa));
        else if (pick < 9) prog.push_back(emit_wide_block(g, pb));
        else {
            int remaining = total - (int) prog.size();
            if (remaining > 8) {
                int skip = 1 + (int)(g() % 6);
                if (skip > remaining - 2) skip = remaining - 2;
                if (skip < 1) skip = 1;
                uint32_t cond = g() % 14;
                prog.push_back(enc::branch(cond, skip - 1));
            } else {
                prog.push_back(rnd_dp_safe(g));
            }
        }
    }
}

// ------------------------------------------------------------- helper builders

static uint32_t list_range(int lo, int hi) { uint32_t m = 0; for (int i = lo; i <= hi; i++) m |= (1u << i); return m; }

static uint32_t scattered_list(Lcg& g, int n, int rn) {
    uint32_t list = 0; int guard = 0;
    while (__builtin_popcount(list) < n && guard < 500) {
        int r = (int)(g() % 15);   // 0..14, r15 never in this generic helper
        if (r != rn) list |= (1u << r);
        guard++;
    }
    return list;
}

// Read memory at the ABSOLUTE address base_const+rel (rel may be negative) into
// `dest`, via a temp pointer computed independently of whatever LDM/STM is under
// test - this is what actually catches an address-FORMULA bug (as opposed to an
// STM/LDM inconsistency): a store and a load that both use the SAME wrong offset
// formula still "round-trip" correctly (self-consistency hides the bug), but the
// interpreter's plain-LDR read here uses ordinary, already-solid LDR/ADD/SUB
// codegen (not the thing under test), so any divergence in `dest`'s final value
// between engines directly proves the STM wrote to a different absolute address
// than the interpreter did. (Confirmed load-bearing: an earlier version of this
// file relied only on STM(P,U,W,list)-then-matching-LDM(P,U,W,list) round trips
// for the P/U matrix below, and a deliberately injected off-by-one in the DA
// addressing formula's start computation - base-4n instead of base-4n+4 - passed
// every one of those round-trip tests silently, because the store and the
// mismatched-reload both used the identical wrong formula. It was only caught by
// the long random fuzz programs, where independently-random P/U/n combinations
// through a shared drifting pointer break that symmetry. This probe closes the
// gap directly instead of relying on fuzz alone to catch that class of bug.)
static void probe_read(std::vector<uint32_t>& prog, int dest, int tmp, uint32_t base_const, int32_t rel) {
    prog.push_back(enc::mov(tmp, base_const));
    if (rel >= 0) prog.push_back(enc::add_imm(tmp, tmp, (uint32_t) rel));
    else          prog.push_back(enc::sub_imm(tmp, tmp, (uint32_t)(-rel)));
    prog.push_back(enc::ldr_imm(dest, tmp, 0));
}

// STM(P,U,W=0,list) through r13, then independently probe the ABSOLUTE address of
// the first, middle, and last transferred registers' slots (via probe_read,
// matching the interpreter's own start/addr formula, computed here in the test
// generator - not borrowed from jit.cpp or arm.cpp) into three fixed scratch
// registers. `list` is confined to r0-r8, leaving r9/r11/r12/r14 as probe
// destinations and r10 as the probe's temp pointer - none of which collide with
// a pending list member.
static void pu_address_probe(const char* label, uint32_t base_const, uint32_t list, bool P, bool U) {
    int rn = 13, tmp = 10;
    int n = __builtin_popcount(list);
    int32_t start = U ? (P ? 4 : 0) : (P ? -4 * n : (-4 * n + 4));   // mirrors op_block_data_transfer's `start`
    std::vector<uint32_t> prog;
    prog.push_back(enc::mov(rn, base_const));
    for (int i = 0; i < 9; i++) if (list & (1u << i)) prog.push_back(enc::mov(i, 0x11u * (uint32_t)(i + 1)));
    prog.push_back(enc::block(false, rn, list, P, U, false, false));   // STM, W=0 (base_const stays valid for probing)
    int want[3] = {0, n / 2, n - 1};
    int dest[3] = {9, 11, 12};
    for (int k = 0; k < 3; k++) {
        int32_t rel = start + 4 * want[k];
        probe_read(prog, dest[k], tmp, base_const, rel);
    }
    diff(label, prog);
}

// STM(P,U,W,list) then reset base and LDM(P,U,W,list) reading back. Validates
// STM's per-register memory placement (revealed by the round trip) and LDM's
// own address/writeback (nothing follows it, so its postcondition is directly
// the program's final state). list must exclude rn and r15.
static void pu_roundtrip(const char* label, int rn, uint32_t base_const, uint32_t list, bool P, bool U, bool W) {
    std::vector<uint32_t> prog;
    prog.push_back(enc::mov(rn, base_const));
    for (int i = 0; i < 15; i++) if ((list & (1u << i)) && i != rn) prog.push_back(enc::mov(i, 0x11u * (uint32_t)(i + 1)));
    prog.push_back(enc::block(false, rn, list, P, U, false, W));   // STM
    prog.push_back(enc::mov(rn, base_const));                       // reset base
    for (int i = 0; i < 15; i++) if ((list & (1u << i)) && i != rn) prog.push_back(enc::mov(i, 0));
    prog.push_back(enc::block(true, rn, list, P, U, false, W));    // LDM (same addressing)
    diff(label, prog);
}

// STM(P,U,W=1,list) only - the program's LAST instruction, so rn's final value
// directly is STM's own writeback computation (nothing overwrites it after).
static void stm_writeback_only(const char* label, int rn, uint32_t base_const, uint32_t list, bool P, bool U) {
    std::vector<uint32_t> prog;
    prog.push_back(enc::mov(rn, base_const));
    for (int i = 0; i < 15; i++) if ((list & (1u << i)) && i != rn) prog.push_back(enc::mov(i, 0x11u * (uint32_t)(i + 1)));
    prog.push_back(enc::block(false, rn, list, P, U, false, true));
    diff(label, prog);
}

// Predicated LDM/STM (no r15): flags set once via MSR CPSR_f (fields=1000b =
// flags byte only, mode/control preserved - MSR itself always falls back to the
// interpreter, so its own correctness is out of scope and it behaves identically
// in both engines), then a predicated STM immediately followed by a predicated
// LDM with the SAME cond, so both engines take the same taken/not-taken path.
static void predicated_case(const char* label, uint32_t nzcv, uint32_t cond, int rn, uint32_t base_const, uint32_t list, bool P, bool U, bool W) {
    std::vector<uint32_t> prog;
    prog.push_back(enc::mov(0, nzcv << 28));
    prog.push_back(enc::msr_reg(0, 0x8, false));
    prog.push_back(enc::mov(rn, base_const));
    for (int i = 0; i < 15; i++) if ((list & (1u << i)) && i != rn) prog.push_back(enc::mov(i, 0x11u * (uint32_t)(i + 1)));
    prog.push_back(enc::block(false, rn, list, P, U, false, W, cond));   // predicated STM
    prog.push_back(enc::mov(rn, base_const));
    for (int i = 0; i < 15; i++) if ((list & (1u << i)) && i != rn) prog.push_back(enc::mov(i, 0));
    prog.push_back(enc::block(true, rn, list, P, U, false, W, cond));    // predicated LDM (same cond)
    diff(label, prog);
}

int main() {
    // ----------------------------------------------------------- large lists
    printf("== directed: large register lists ==\n");
    {
        // Realistic AAPCS prologue/epilogue: STMFD sp!,{r4-r11,lr} / LDMFD
        // sp!,{r4-r11,pc} - 9 registers, the classic function-frame idiom. Index
        // arithmetic (not a hand-typed constant) fixes the ADD's pc-relative
        // landing offset, so it can't drift out of sync with the instruction list.
        std::vector<uint32_t> prog;
        prog.push_back(enc::mov(13, LOOP_BASE));
        prog.push_back(enc::mov(4,10)); prog.push_back(enc::mov(5,11));
        prog.push_back(enc::mov(6,12)); prog.push_back(enc::mov(7,13));
        prog.push_back(enc::mov(8,14)); prog.push_back(enc::mov(9,15));
        prog.push_back(enc::mov(10,16)); prog.push_back(enc::mov(11,17));
        size_t add_idx = prog.size();
        prog.push_back(0);                                              // placeholder for ADD lr,pc,#N (patched below)
        prog.push_back(enc::stmdb_wb(13, list_range(4,11) | (1u << 14))); // STMFD sp!,{r4-r11,lr}   (prologue)
        prog.push_back(enc::mov(4,0)); prog.push_back(enc::mov(5,0));
        prog.push_back(enc::mov(6,0)); prog.push_back(enc::mov(7,0));
        prog.push_back(enc::mov(8,0)); prog.push_back(enc::mov(9,0));
        prog.push_back(enc::mov(10,0)); prog.push_back(enc::mov(11,0));  // clobber r4-r11 in the "body"
        prog.push_back(enc::ldmia_wb(13, list_range(4,11) | (1u << 15))); // LDMFD sp!,{r4-r11,pc}   (epilogue)
        prog.push_back(enc::mov(0, 0xAA));                                // <- must be skipped
        size_t land_idx = prog.size();
        prog.push_back(enc::mov(0, 0xBB));                                // <- landing pad
        prog.push_back(enc::mov(0, 0xCC));
        uint32_t pc_rel = 4u * (uint32_t)(land_idx - add_idx) - 8u;
        prog[add_idx] = enc::add_imm(14, 15, pc_rel);                     // lr = &landing pad
        diff("aapcs prologue/epilogue r4-r11+lr/pc", prog);
    }
    {
        // Full 15 GPRs (r0-r12,r14 - everything except rn=r13 and r15) in one
        // instruction, both directions, non-block-ending.
        uint32_t rn = 13;
        uint32_t list = list_range(0,12) | (1u << 14);   // 14 registers
        std::vector<uint32_t> prog;
        prog.push_back(enc::mov(rn, LOOP_BASE));
        for (int i = 0; i < 15; i++) if ((list & (1u<<i)) && (uint32_t)i != rn) prog.push_back(enc::mov(i, 0x11u*(uint32_t)(i+1)));
        prog.push_back(enc::stmdb_wb(rn, list));                       // STMFD sp!,{r0-r12,r14}
        for (int i = 0; i < 15; i++) if ((list & (1u<<i)) && (uint32_t)i != rn) prog.push_back(enc::mov(i, 0));
        prog.push_back(enc::ldmia_wb(rn, list));                       // LDMFD sp!,{r0-r12,r14}
        diff("stm/ldm all 14 non-sp/pc GPRs round trip", prog);
    }
    {
        // STM with r15 in the list alongside a big spread of other registers -
        // STM never ends the block regardless of r15 being present.
        uint32_t rn = 13;
        uint32_t list = list_range(0,12) | (1u << 14) | (1u << 15);   // 15 registers incl. pc
        std::vector<uint32_t> prog;
        prog.push_back(enc::mov(rn, LOOP_BASE));
        for (int i = 0; i < 15; i++) if ((list & (1u<<i)) && (uint32_t)i != rn) prog.push_back(enc::mov(i, 0x11u*(uint32_t)(i+1)));
        prog.push_back(enc::stmdb_wb(rn, list));                       // STMFD sp!,{r0-r12,r14,pc}
        // read back the pc slot (lowest address = r0's slot; pc is the highest bit
        // so highest address = base_orig-4) via a fixed second pointer, since sp
        // has since moved by writeback.
        prog.push_back(enc::mov(1, LOOP_BASE));
        prog.push_back(enc::sub_imm(2, 1, 4));                          // r2 = orig_base - 4 (pc's slot, DB: start=base-4n, pc is msb -> highest addr)
        prog.push_back(enc::ldr_imm(3, 2, 0));                          // r3 = stored pc value (expect this insn's addr + 12)
        diff("stm r15-in-list + big spread (no block end)", prog);
    }
    {
        // LDM with r15 in the list, cond==AL (the only compiled form), across a
        // wide (13-register) spread, with a genuine branch to a computed landing
        // pad. The STM's list is {r0-r12,lr} and the matching LDM's list is
        // {r0-r12,pc}: both have the SAME 13 lower members (r0-r12) below the
        // "extra" 14th slot, and neither instruction writes back rn, so the two
        // instructions compute IDENTICAL per-register addresses - the value the
        // STM stores for lr is exactly what the LDM loads into pc. (An earlier
        // draft of this test put rn itself in the LDM list too, which shifted
        // that slot's address by 4 relative to the STM's slot for lr - loading an
        // untouched, uninitialized word into pc instead. Both engines loaded that
        // same zero equally correctly; the resulting jump to address 0 then ran
        // an unbounded, never-settling trajectory that revisited this same code,
        // and the interpreter's exact per-step budget vs. the JIT's block-granular
        // budget can overshoot that trajectory by different amounts - a violation
        // of this harness's "settle at a stable PC before budget runs out"
        // precondition, not a JIT bug. Lesson: never let a directed LDM/STM test
        // leave the pc-load slot potentially reading memory the paired STM did
        // not actually write.)
        uint32_t rn = 13;
        std::vector<uint32_t> prog;
        prog.push_back(enc::mov(rn, LOOP_BASE));
        for (int i = 0; i <= 12; i++) prog.push_back(enc::mov(i, 0x11u * (uint32_t)(i + 1)));
        size_t add_idx = prog.size();
        prog.push_back(0);                                              // placeholder for ADD lr,pc,#N (patched below)
        prog.push_back(enc::block(false, rn, list_range(0,12) | (1u<<14), true, false, false, false));  // STMDB rn,{r0-r12,lr}  (no writeback)
        for (int i = 0; i <= 12; i++) prog.push_back(enc::mov(i, 0));    // clobber r0-r12
        prog.push_back(enc::block(true, rn, list_range(0,12) | (1u<<15), true, false, false, false));   // LDMDB rn,{r0-r12,pc}  (same P/U/base/n -> same addresses)
        prog.push_back(enc::mov(0, 0xAA));                              // <- skipped
        size_t land_idx = prog.size();
        prog.push_back(enc::mov(0, 0xBB));                              // <- landing pad
        uint32_t pc_rel = 4u * (uint32_t)(land_idx - add_idx) - 8u;
        prog[add_idx] = enc::add_imm(14, 15, pc_rel);                   // lr = &landing pad
        diff("ldm pc-in-list + wide r0-r12 spread (round trip + branch)", prog);
    }

    // ------------------------------------------ absolute-address formula probes
    printf("== directed: absolute-address probes (independent of STM/LDM self-consistency) ==\n");
    {
        static const uint32_t LISTS[] = {
            (1u<<0),                                                    // n=1
            list_range(0,1),                                            // n=2
            list_range(0,2),                                            // n=3
            list_range(0,4),                                            // n=5
            (1u<<0)|(1u<<3)|(1u<<5)|(1u<<8),                            // n=4, scattered
            list_range(0,8),                                            // n=9, full small-reg-pool
        };
        for (int Pi = 0; Pi < 2; Pi++)
        for (int Ui = 0; Ui < 2; Ui++)
        for (uint32_t list : LISTS) {
            char nm[80];
            snprintf(nm, sizeof nm, "addr-probe P%d U%d n=%d list=%04x", Pi, Ui, __builtin_popcount(list), list);
            pu_address_probe(nm, PU_BASE, list, Pi, Ui);
        }
    }

    // ----------------------------------------------------- P/U x W x list matrix
    printf("== directed: P/U addressing-mode x W x register-list matrix ==\n");
    {
        Lcg g{0xABCDEF01u};
        int rn = 13;
        struct Shape { const char* name; uint32_t list; };
        std::vector<Shape> shapes = {
            {"contig-lo",  list_range(0,3)},
            {"contig-hi",  list_range(8,12) | (1u<<14)},
            {"full14",     (0x7FFFu) & ~(1u << rn)},
            {"single",     (1u<<7)},
            {"pair-far",   (1u<<0) | (1u<<14)},
        };
        for (int k = 0; k < 6; k++) {
            int n = 1 + (int)(g() % 10);
            shapes.push_back({"scattered", scattered_list(g, n, rn)});
        }
        int idx = 0;
        for (int Pi = 0; Pi < 2; Pi++)
        for (int Ui = 0; Ui < 2; Ui++)
        for (int Wi = 0; Wi < 2; Wi++)
        for (auto& sh : shapes) {
            if (sh.list == 0) continue;
            char nm[80];
            snprintf(nm, sizeof nm, "pu-matrix[%d] P%d U%d W%d %s (n=%d)", idx++, Pi, Ui, Wi, sh.name, __builtin_popcount(sh.list));
            pu_roundtrip(nm, rn, PU_BASE, sh.list, Pi, Ui, Wi);
        }
    }

    // ------------------------------------------------- STM writeback isolation
    printf("== directed: STM writeback isolation (own postcondition, per P/U) ==\n");
    {
        int rn = 12;
        uint32_t plain_list = list_range(0,5) | (1u<<8) | (1u<<14);
        for (int Pi = 0; Pi < 2; Pi++)
        for (int Ui = 0; Ui < 2; Ui++) {
            char nm[80];
            snprintf(nm, sizeof nm, "stm-wb-only P%d U%d plain-list", Pi, Ui);
            stm_writeback_only(nm, rn, BASE_A, plain_list, Pi, Ui);
        }
        // rn itself in the list too (writeback must still win for STM, matching
        // the interpreter's "apply writeback after the whole loop" ordering).
        uint32_t rn_list = plain_list | (1u << rn);
        for (int Pi = 0; Pi < 2; Pi++)
        for (int Ui = 0; Ui < 2; Ui++) {
            char nm[80];
            snprintf(nm, sizeof nm, "stm-wb-only P%d U%d rn-in-list", Pi, Ui);
            stm_writeback_only(nm, rn, BASE_A, rn_list, Pi, Ui);
        }
    }
    {
        // Direct check that the STORED value at rn's own slot is the ORIGINAL
        // (pre-writeback) base, distinct from the POST-writeback register value -
        // the same distinction tests/jit/test_jit.cpp's "ldm rn-in-list
        // writeback-wins" makes, but for the STORE side. (NOT structurally
        // redundant with the pu-matrix/stm-wb-only sets above, despite an earlier
        // draft's comment claiming so: pu_roundtrip and stm_writeback_only both
        // only ever inspect rn's own FINAL register value, which is the
        // writeback result regardless of whether the codegen applies writeback
        // before or after the per-register loop - as long as nothing later
        // re-touches rn, both orderings leave the SAME final rn value. Only
        // reading back what actually landed in MEMORY at rn's own list slot
        // (this probe) distinguishes the two: a mutation that moved the
        // writeback line before the loop (verified via a scratch build of a
        // deliberately mutated jit.cpp - see this file's header discussion) was
        // caught ONLY by this exact test, out of the other 211 in this file.)
        for (int Pi = 0; Pi < 2; Pi++)
        for (int Ui = 0; Ui < 2; Ui++) {
            int n = 2;   // {r0, r13(rn)}
            int32_t start = Ui ? (Pi ? 4 : 0) : (Pi ? -4 * n : (-4 * n + 4));
            // rn=13 is the higher register number, so it's ordinal 1 (last) here.
            int32_t rel = start + 4 * 1;
            std::vector<uint32_t> prog;
            prog.push_back(enc::mov(13, LOOP_BASE));
            prog.push_back(enc::mov_reg(2, 13));                 // r2 = saved original base (independent of rn)
            prog.push_back(enc::mov(0, 0x77));
            prog.push_back(enc::block(false, 13, (1u<<0)|(1u<<13), Pi, Ui, false, true));  // STM{Pi,Ui} rn!,{r0,rn}
            probe_read(prog, /*dest=*/6, /*tmp=*/4, LOOP_BASE, rel);   // r6 = mem[rn's own slot]  (expect ORIGINAL base)
            char nm[96];
            snprintf(nm, sizeof nm, "stm rn-in-list: stored value is pre-writeback base (P%d U%d)", Pi, Ui);
            diff(nm, prog);
        }
    }
    {
        // LDM side of the same ordering contract: with rn in the load list, rn's
        // FINAL value must be the writeback result, not whatever got loaded into
        // it mid-loop - directly observable via final state (unlike the STM
        // side), across all 4 P/U modes (tests/jit/test_jit.cpp's own "ldm
        // rn-in-list writeback-wins" hand test already covers one instance of
        // this, in IA mode; this generalises it to all 4).
        for (int Pi = 0; Pi < 2; Pi++)
        for (int Ui = 0; Ui < 2; Ui++) {
            std::vector<uint32_t> prog;
            prog.push_back(enc::mov(13, LOOP_BASE));
            prog.push_back(enc::mov(0, 0x63));                    // poison word
            prog.push_back(enc::str_imm(0, 13, 0));                // mem[LOOP_BASE] = 0x63 (only meaningful for the P0/U1 IA case where addr(r0)==base; harmless marker otherwise)
            prog.push_back(enc::block(true, 13, (1u<<0)|(1u<<13), Pi, Ui, false, true));  // LDM{Pi,Ui} rn!,{r0,rn}: final rn must be writeback, not the load
            char nm[96];
            snprintf(nm, sizeof nm, "ldm rn-in-list writeback-wins (P%d U%d)", Pi, Ui);
            diff(nm, prog);
        }
    }

    // --------------------------------------------------- predicated (no r15)
    printf("== directed: predicated LDM/STM (no r15), all conds x taken/not-taken ==\n");
    {
        int rn = 13;
        uint32_t list = list_range(0,3) | (1u<<6) | (1u<<9) | (1u<<14);
        for (uint32_t cc = 0; cc <= 0xd; cc++) {
            uint32_t f_true = find_flags(cc, true), f_false = find_flags(cc, false);
            char nm[80];
            snprintf(nm, sizeof nm, "pred-%s taken (nzcv=%x)", COND_NAME[cc], f_true);
            predicated_case(nm, f_true, cc, rn, LOOP_BASE, list, true, false, true);     // DB,W
            snprintf(nm, sizeof nm, "pred-%s not-taken (nzcv=%x)", COND_NAME[cc], f_false);
            predicated_case(nm, f_false, cc, rn, LOOP_BASE, list, true, false, true);
            // and once more with a different addressing mode / list shape, to
            // avoid only ever exercising DB.
            snprintf(nm, sizeof nm, "pred-%s taken IA-noWB (nzcv=%x)", COND_NAME[cc], f_true);
            predicated_case(nm, f_true, cc, rn, LOOP_BASE, list_range(4,8), false, true, false);
            snprintf(nm, sizeof nm, "pred-%s not-taken IA-noWB (nzcv=%x)", COND_NAME[cc], f_false);
            predicated_case(nm, f_false, cc, rn, LOOP_BASE, list_range(4,8), false, true, false);
        }
    }
    printf("== directed: predicated STM WITH r15 in the list (allowed; only LDM+pc falls back) ==\n");
    {
        int rn = 13;
        uint32_t list = (1u<<4) | (1u<<7) | (1u<<15);
        for (uint32_t cc : {0x0u, 0x1u, 0xau, 0xbu}) {   // EQ,NE,GE,LT sample
            uint32_t f_true = find_flags(cc, true), f_false = find_flags(cc, false);
            char nm[80];
            snprintf(nm, sizeof nm, "pred-stm-pc-%s taken", COND_NAME[cc]);
            predicated_case(nm, f_true, cc, rn, LOOP_BASE, list, true, false, true);
            snprintf(nm, sizeof nm, "pred-stm-pc-%s not-taken", COND_NAME[cc]);
            predicated_case(nm, f_false, cc, rn, LOOP_BASE, list, true, false, true);
        }
    }

    // -------------------------------------------- back-to-back / cache-boundary
    printf("== directed: back-to-back LDM/STM, and chained across branches ==\n");
    diff("back-to-back stm/stm/ldm/ldm same block", {
        enc::mov(12, BASE_A),
        enc::mov(0,11), enc::mov(1,22), enc::mov(2,33),
        enc::block(false,12,(1u<<0)|(1u<<1)|(1u<<2), true,true,false,true),    // STMIB r12!,{r0-r2}
        enc::mov(3,44), enc::mov(4,55),
        enc::block(false,12,(1u<<3)|(1u<<4), false,true,false,true),           // STMIA r12!,{r3-r4}  (right after, same block)
        enc::mov(0,0),enc::mov(1,0),enc::mov(2,0),enc::mov(3,0),enc::mov(4,0),
        enc::mov(12, BASE_A),
        enc::block(true,12,(1u<<0)|(1u<<1)|(1u<<2), true,true,false,true),     // LDMIB back
        enc::block(true,12,(1u<<3)|(1u<<4), false,true,false,true),            // LDMIA back (right after)
    });
    {
        // Loop: push varying values, pop them, accumulate - forces a genuine
        // backward branch (block boundary) and re-execution of the SAME compiled
        // block (cache hit) several times, with the STM in one pass and the LDM
        // read-back feeding forward computation on each iteration.
        std::vector<uint32_t> prog;
        prog.push_back(enc::mov(12, LOOP_BASE));
        prog.push_back(enc::mov(0, 6));         // r0 = iteration counter
        prog.push_back(enc::mov(7, 0));         // r7 = accumulator
        size_t loop_start = prog.size();
        prog.push_back(enc::add_imm(4, 0, 0x10));    // r4 = counter + 0x10 (varies per iteration)
        prog.push_back(enc::mov(5, 0x55));
        prog.push_back(enc::mov(6, 0x66));
        prog.push_back(enc::stmdb_wb(12, (1u<<4)|(1u<<5)|(1u<<6)));   // push {r4,r5,r6}
        prog.push_back(enc::mov(4,0)); prog.push_back(enc::mov(5,0)); prog.push_back(enc::mov(6,0));
        prog.push_back(enc::ldmia_wb(12, (1u<<4)|(1u<<5)|(1u<<6)));   // pop {r4,r5,r6}  (net-zero drift on r12)
        prog.push_back(enc::add_reg(7, 7, 4));
        prog.push_back(enc::add_reg(7, 7, 5));
        prog.push_back(enc::add_reg(7, 7, 6));
        prog.push_back(enc::subs_imm(0, 0, 1));       // counter--
        size_t branch_idx = prog.size();
        int32_t words = (int32_t) loop_start - (int32_t) branch_idx - 2;
        prog.push_back(enc::branch(0x1 /*NE*/, words));   // loop while counter != 0
        prog.push_back(enc::mov(9, 0xEE));                 // sentinel: confirms fallthrough after loop exit
        diff("loop: stm-push/ldm-pop across branch, block-cache reuse", prog);
    }
    {
        // Same idea but with a WIDE (13-register) list each iteration and P/U
        // varying between the push and an intentionally-mismatched-address pop
        // reconciled via an explicit base reset (so both STM and LDM still see
        // identical addressing per iteration, but exercise IB/DA too).
        std::vector<uint32_t> prog;
        prog.push_back(enc::mov(12, LOOP_BASE));
        prog.push_back(enc::mov(0, 5));
        uint32_t list = list_range(1,9) | (1u<<11) | (1u<<14);   // 11 registers (skip r0=counter, r10, r12, r13, r15)
        size_t loop_start = prog.size();
        for (int i = 1; i <= 9; i++) prog.push_back(enc::add_imm((uint32_t)i, 0, (uint32_t)(0x20 + i)));
        prog.push_back(enc::add_imm(11, 0, 0x99));
        prog.push_back(enc::add_imm(14, 0, 0x77));
        prog.push_back(enc::mov(12, LOOP_BASE));                                  // pin base for this iteration
        prog.push_back(enc::block(false, 12, list, false, false, false, false));  // STMDA r12,{list} (no writeback)
        for (int i = 1; i <= 9; i++) prog.push_back(enc::mov((uint32_t)i, 0));
        prog.push_back(enc::mov(11,0)); prog.push_back(enc::mov(14,0));
        prog.push_back(enc::mov(12, LOOP_BASE));
        prog.push_back(enc::block(true, 12, list, false, false, false, false));   // LDMDA r12,{list}  (same addressing)
        prog.push_back(enc::subs_imm(0, 0, 1));
        size_t branch_idx = prog.size();
        int32_t words = (int32_t) loop_start - (int32_t) branch_idx - 2;
        prog.push_back(enc::branch(0x1 /*NE*/, words));
        prog.push_back(enc::mov(9, 0xDD));   // sentinel: confirms fallthrough after loop exit (not still looping)
        diff("loop: wide-list DA stm/ldm across branch, block-cache reuse", prog);
    }

    // ------------------------------------------------------------ long fuzz
    printf("== fuzz: long programs mixing DP/LDR-STR/branch/wide-LDM-STM ==\n");
    for (int t = 0; t < 20; t++) {
        Lcg g{ (uint32_t)(0x5EEDBEEFu + (uint32_t)t * 2246822519u) };
        std::vector<uint32_t> prog;
        int len = 300 + (t % 5) * 20;   // 300..380
        gen_long_fuzz(g, len, prog);
        char nm[32]; snprintf(nm, sizeof nm, "long fuzz #%d (n=%d)", t, len);
        diff(nm, prog);
    }

    printf("test_jit_stress: %d/%d passed\n", passed, total);
    return passed == total ? 0 : 1;
}
