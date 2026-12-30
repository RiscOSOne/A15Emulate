// SPDX-License-Identifier: CDDL-1.0
// Copyright (c) 2026 Martin Eastwood
// Part of IyonixVM. See LICENSE and PROVENANCE.md for provenance rules.
// CoreV5TE - ARM (ARMv3/ARMv4) interpreter.
//
// Written from the ARM Architecture Reference Manual (DDI0100).
// Section references in comments are to that manual.
#include "arm.h"
#include "vfp.h"     // VFP + NEON coprocessor executors
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <initializer_list>
#include <unordered_map>
#include <vector>
#include <algorithm>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif


namespace corev5te {

// a + b + carry, reporting unsigned carry-out and signed overflow. Every
// add/subtract in the ISA is expressed through this (subtract = a + ~b + 1).
static uint32_t addc(uint32_t a, uint32_t b, uint32_t cin, bool& cout, bool& vout)
{
    uint64_t u = (uint64_t) a + (uint64_t) b + cin;
    uint32_t r = (uint32_t) u;
    cout = (u >> 32) & 1;
    vout = (~(a ^ b) & (a ^ r) & 0x80000000u) != 0;
    return r;
}

// ---------------------------------------------------------------- reset / mode

void ARM::reset()
{
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // A later context must acquire its own exclusive reservation.
    excl_valid_=false;
    for (auto& x : r_) x = 0;
    for (int i = 0; i < 6; i++) { bank_r13_[i] = bank_r14_[i] = bank_spsr_[i] = 0; }
    for (int i = 0; i < 5; i++) { bank_fiq_r8_12_[i] = bank_usr_r8_12_[i] = 0; }
    cur_mode_ = MODE_SVC;
    cpsr_ = MODE_SVC | PSR_I | PSR_F;   // SVC, IRQ+FIQ masked, ARM state
    spsr_ = 0;
    r_[15] = VEC_RESET;
    branched_ = true;
    irq_line_ = fiq_line_ = false;
    vfp_reset();   // the VM's VFP/NEON unit (StrongARM had none; we give it one)
}

int ARM::bank_of(uint32_t mode)
{
    switch (mode) {
    case MODE_FIQ: return 1;
    case MODE_IRQ: return 2;
    case MODE_SVC: return 3;
    case MODE_ABT: return 4;
    case MODE_UND: return 5;
    default:       return 0;   // USR, SYS share bank 0 (no SPSR)
    }
}

// Swap the banked registers (r13, r14, SPSR, and r8..r12 for FIQ) so r_[] holds
// the requested mode's live set. cpsr_ mode bits are updated by the caller.
void ARM::switch_mode(uint32_t new_mode)
{
    if (new_mode == cur_mode_) return;
    int ob = bank_of(cur_mode_), nb = bank_of(new_mode);
    bool old_fiq = (cur_mode_ == MODE_FIQ), new_fiq = (new_mode == MODE_FIQ);

    bank_r13_[ob] = r_[13];
    bank_r14_[ob] = r_[14];
    bank_spsr_[ob] = spsr_;
    if (old_fiq) for (int i = 0; i < 5; i++) bank_fiq_r8_12_[i] = r_[8 + i];
    else         for (int i = 0; i < 5; i++) bank_usr_r8_12_[i] = r_[8 + i];

    r_[13] = bank_r13_[nb];
    r_[14] = bank_r14_[nb];
    spsr_  = bank_spsr_[nb];
    if (new_fiq)      for (int i = 0; i < 5; i++) r_[8 + i] = bank_fiq_r8_12_[i];
    else if (old_fiq) for (int i = 0; i < 5; i++) r_[8 + i] = bank_usr_r8_12_[i];

    cur_mode_ = new_mode;
}

void ARM::write_reg(int i, uint32_t v)
{
    i &= 15;
    r_[i] = v;
    if (i == 15) branched_ = true;
}

// ---- memory access (identity when no MMU is attached) ----

// CoreV5TE_ZEROTRAP: make page-zero data accesses behave like a real
// high-vectors RISC OS 5 machine (Pi 4, RO 5.30: zero page unmapped, so every
// null-pointer read/write data-aborts).  Our CoreV7 ROM keeps kernel workspace
// AT page zero, so the emulator happily serves null dereferences with kernel
// workspace bytes - which is exactly how a Filer bug can pass every emulator
// boot and abort on first contact with real hardware.
//
//   CoreV5TE_ZEROTRAP=log   log every page-zero data access (pc, addr, mode),
//                           never fault: establishes the legitimate baseline
//                           (the kernel's own workspace traffic).
//   CoreV5TE_ZEROTRAP=1     fault page-zero data accesses made by code running
//     (alias: rma)          in the RMA (pc 0x20000000..0x2FFFFFFF) - i.e. by
//                           softloaded modules, which is where the module under
//                           test runs - and log them.  Kernel/ROM traffic to
//                           its own low workspace stays untouched, so the OS
//                           still boots.
//   CoreV5TE_ZEROTRAP=all   fault EVERY page-zero data access.  Only usable on
//                           a ROM whose kernel does not keep workspace at zero.
//
// The fault is indistinguishable from a translation fault on an unmapped page
// (FSR 0x7 = page translation fault, domain 0, FAR = the address), so the
// guest's abort chain - and our ABTDUMP tooling - see exactly what the Pi sees.
bool ARM::zerotrap(uint32_t va, bool is_write, uint32_t pc)
{
    static const char *mode = getenv("CoreV5TE_ZEROTRAP");
    if (!mode || va >= 0x1000u) return false;
    const bool log_only = !strcmp(mode, "log");
    const bool all      = !strcmp(mode, "all");
    bool fault = !log_only && (all || (pc >= 0x20000000u && pc < 0x30000000u));
    // Measured baseline (full CoreV7 desktop boot, 2026-08-15): page-zero data
    // traffic is only THREE distinct pcs - the pre-MMU reset path (pc=0), one
    // kernel SVC write at fc02bb98, and one OS_ValidateAddress-guarded USR
    // read in the SCL (fc1729c8) that a real high-vectors machine never makes
    // because ValidateAddress fails there first.  The per-pc dedup below keeps
    // the log readable if that ever regresses.
    static thread_local uint32_t seen[256]; static thread_local int nseen = 0;
    bool logged = false;
    for (int i = 0; i < nseen; i++) if (seen[i] == pc) { logged = true; break; }
    if (!logged || fault) {
        if (!logged && nseen < 256) seen[nseen++] = pc;
        fprintf(stderr, "ZEROTRAP%s: %s [%08x] pc=%08x mode=%02x\n",
                fault ? " FAULT" : "", is_write ? "write" : "read",
                va, pc, cur_mode_);
    }
    if (fault && cp15_) cp15_->set_fault(0x7, va);   // page translation fault
    return fault;
}

uint32_t ARM::mem_read32(uint32_t va, Access& ab)
{
    uint32_t pa = va;
    if (zerotrap(va, false, r_[15] - 8)) { ab = Access::Abort; return 0; }
    if (mmu_) { bool f = false; pa = mmu_->translate(va, Acc::Read, is_privileged(), f); if (f) { ab = Access::Abort; return 0; } }
    return bus_.read32(pa, &ab);
}
uint16_t ARM::mem_read16(uint32_t va, Access& ab)
{
    uint32_t pa = va;
    if (zerotrap(va, false, r_[15] - 8)) { ab = Access::Abort; return 0; }
    if (mmu_) { bool f = false; pa = mmu_->translate(va, Acc::Read, is_privileged(), f); if (f) { ab = Access::Abort; return 0; } }
    return bus_.read16(pa, &ab);
}
uint8_t ARM::mem_read8(uint32_t va, Access& ab)
{
    uint32_t pa = va;
    if (zerotrap(va, false, r_[15] - 8)) { ab = Access::Abort; return 0; }
    if (mmu_) { bool f = false; pa = mmu_->translate(va, Acc::Read, is_privileged(), f); if (f) { ab = Access::Abort; return 0; } }
    return bus_.read8(pa, &ab);
}
void ARM::mem_write32(uint32_t va, uint32_t v, Access& ab)
{
    uint32_t pa = va;
    if (zerotrap(va, true, r_[15] - 8)) { ab = Access::Abort; return; }
    if (mmu_) { bool f = false; pa = mmu_->translate(va, Acc::Write, is_privileged(), f); if (f) { ab = Access::Abort; return; } }
    { static uint32_t w = getenv("CoreV5TE_WWATCH") ? (uint32_t)strtoul(getenv("CoreV5TE_WWATCH"),0,16) : 0;
      if (w && va == w) fprintf(stderr, "WWATCH: [%08x] <- %08x  (pc~%08x mode=%02x)\n", va, v, r_[15]-8, cur_mode_); }
    bus_.write32(pa, v, &ab);
}
void ARM::mem_write16(uint32_t va, uint16_t v, Access& ab)
{
    uint32_t pa = va;
    if (zerotrap(va, true, r_[15] - 8)) { ab = Access::Abort; return; }
    if (mmu_) { bool f = false; pa = mmu_->translate(va, Acc::Write, is_privileged(), f); if (f) { ab = Access::Abort; return; } }
    bus_.write16(pa, v, &ab);
}
void ARM::mem_write8(uint32_t va, uint8_t v, Access& ab)
{
    uint32_t pa = va;
    if (zerotrap(va, true, r_[15] - 8)) { ab = Access::Abort; return; }
    if (mmu_) { bool f = false; pa = mmu_->translate(va, Acc::Write, is_privileged(), f); if (f) { ab = Access::Abort; return; } }
    bus_.write8(pa, v, &ab);
}

// ---- user-mode register views for LDM/STM with the S bit ----
// r0-r7 and r15 are common to all modes; r8-r12 differ only in FIQ; r13/r14 are
// banked per mode. Returns the USER-bank value regardless of the current mode.
uint32_t ARM::user_reg_read(int i) const
{
    if (i <= 7 || i == 15) return r_[i];
    if (i >= 8 && i <= 12)  return (cur_mode_ == MODE_FIQ) ? bank_usr_r8_12_[i - 8] : r_[i];
    if (cur_mode_ == MODE_USR || cur_mode_ == MODE_SYS) return r_[i];
    return (i == 13) ? bank_r13_[0] : bank_r14_[0];
}
void ARM::user_reg_write(int i, uint32_t v)
{
    if (i <= 7 || i == 15) { r_[i] = v; if (i == 15) branched_ = true; return; }
    if (i >= 8 && i <= 12) { if (cur_mode_ == MODE_FIQ) bank_usr_r8_12_[i - 8] = v; else r_[i] = v; return; }
    if (cur_mode_ == MODE_USR || cur_mode_ == MODE_SYS) { r_[i] = v; return; }
    if (i == 13) bank_r13_[0] = v; else bank_r14_[0] = v;
}

// ------------------------------------------------------------------ conditions

// Condition-code lookup table [cond][NZCV], built once. cond_passes() is on the
// per-instruction hot path, so a single table load beats a switch + 4 flag reads.
// Flags index = cpsr>>28 = bit3 N, bit2 Z, bit1 C, bit0 V.
static uint8_t g_cond_lut[16][16];
static bool build_cond_lut()
{
    for (int f = 0; f < 16; f++) {
        const bool N = f & 8, Z = f & 4, C = f & 2, V = f & 1;
        for (int cc = 0; cc < 16; cc++) {
            bool r;
            switch (cc) {
            case 0x0: r = Z; break;            case 0x1: r = !Z; break;
            case 0x2: r = C; break;            case 0x3: r = !C; break;
            case 0x4: r = N; break;            case 0x5: r = !N; break;
            case 0x6: r = V; break;            case 0x7: r = !V; break;
            case 0x8: r = C && !Z; break;      case 0x9: r = !C || Z; break;
            case 0xa: r = N == V; break;       case 0xb: r = N != V; break;
            case 0xc: r = !Z && (N == V); break; case 0xd: r = Z || (N != V); break;
            case 0xe: r = true; break;         default:  r = false; break;
            }
            g_cond_lut[cc][f] = r ? 1 : 0;
        }
    }
    return true;
}
static const bool g_cond_lut_ready = build_cond_lut();

bool ARM::cond_passes(uint32_t cond) const
{
    return g_cond_lut[cond & 0xf][cpsr_ >> 28] != 0;
}

// -------------------------------------------------------------- barrel shifter

uint32_t ARM::rotated_immediate(uint32_t insn, bool& carry_out)
{
    uint32_t imm = insn & 0xff;
    uint32_t rot = ((insn >> 8) & 0xf) * 2;
    if (rot == 0) { carry_out = c(); return imm; }
    uint32_t val = (imm >> rot) | (imm << (32 - rot));
    carry_out = (val & 0x80000000u) != 0;
    return val;
}

// Data-processing / LDR operand-2 shifter (ARM ARM A5.1). Handles the immediate
// and register-shift forms, and reports the shifter carry-out.
uint32_t ARM::barrel_shift(uint32_t insn, bool imm, bool& carry_out)
{
    if (imm) return rotated_immediate(insn, carry_out);

    uint32_t rm_i = insn & 0xf;
    uint32_t rm = read_reg(rm_i);
    uint32_t type = (insn >> 5) & 3;
    bool by_reg = (insn >> 4) & 1;
    uint32_t amount;

    if (by_reg) {
        if (rm_i == 15) rm += 4;   // register-specified shift: r15 reads as pc+12
        amount = read_reg((insn >> 8) & 0xf) & 0xff;
        if (amount == 0) { carry_out = c(); return rm; }   // no shift, carry unchanged
    } else {
        amount = (insn >> 7) & 0x1f;
    }

    switch (type) {
    case 0: // LSL
        if (amount == 0) { carry_out = c(); return rm; }
        if (amount < 32) { carry_out = (rm >> (32 - amount)) & 1; return rm << amount; }
        carry_out = (amount == 32) ? (rm & 1) : 0;
        return 0;
    case 1: // LSR
        if (amount == 0) amount = 32;   // LSR #0 encodes LSR #32 (immediate form)
        if (amount < 32) { carry_out = (rm >> (amount - 1)) & 1; return rm >> amount; }
        carry_out = (amount == 32) ? ((rm >> 31) & 1) : 0;
        return 0;
    case 2: // ASR
        if (amount == 0) amount = 32;   // ASR #0 encodes ASR #32
        if (amount < 32) { carry_out = (rm >> (amount - 1)) & 1; return (uint32_t)((int32_t) rm >> amount); }
        carry_out = (rm >> 31) & 1;
        return carry_out ? 0xffffffffu : 0;
    default: // ROR
        if (amount == 0) { // ROR #0 encodes RRX (rotate right through carry)
            uint32_t result = (c() ? 0x80000000u : 0) | (rm >> 1);
            carry_out = rm & 1;
            return result;
        }
        amount &= 31;
        if (amount == 0) { carry_out = (rm >> 31) & 1; return rm; }  // ROR by multiple of 32
        carry_out = (rm >> (amount - 1)) & 1;
        return (rm >> amount) | (rm << (32 - amount));
    }
}

// ------------------------------------------------------------------- step/exec

// Level-sensitive interrupt lines, sampled between instructions. Shared by the
// interpreter's step() and the JIT run loop so both take interrupts identically.
bool ARM::take_pending_irq()
{
    // The interrupt line is a per-chunk cache (the harness refreshes it from the
    // live HAL status at each chunk boundary). Consume it on take: without this,
    // once the guest ACKs the real interrupt mid-chunk the cache stays stale-true,
    // and the CPU re-enters the vector at every block boundary for the rest of the
    // chunk - HAL_IRQSource then reports no source, so it's a spurious-IRQ storm
    // that starves the interrupted code (the ARMv7 Wimp_Poll hangs exactly here).
    // The next chunk boundary re-asserts the line if an interrupt is still pending.
    if (fiq_line_ && !(cpsr_ & PSR_F)) { fiq_line_ = false; take_exception(VEC_FIQ, MODE_FIQ, r_[15] + 4, true); return true; }
    if (irq_line_ && !(cpsr_ & PSR_I)) { irq_line_ = false; take_exception(VEC_IRQ, MODE_IRQ, r_[15] + 4, false); return true; }
    return false;
}

// MMU-aware instruction fetch used by the dynarec translator (no side effects).
// Copyright (c) RISC OS Technologies 2026. All rights reserved.
uint32_t ARM::jit_read_code(uint32_t va, bool& fault, CodeWindow *fetch)
{
    fault = false;
    if (fetch && fetch->host && (va & ~4095u)==fetch->va) {
        last_code_page_=fetch->pa;
        last_code_pa_=fetch->pa | (va & 4095u);
        bus_.jit_mark_code_page(last_code_pa_);
        uint32_t word;
        memcpy(&word,fetch->host+(va & 4092u),4);
        return word;
    }
    if (fetch) fetch->host=nullptr;
    uint32_t pa = va;
    if (mmu_) {
        pa = mmu_->translate(va,fetch ? Acc::Fetch : Acc::Read,is_privileged(),fault);
        if (fault) return 0;
    }
    bus_.jit_mark_code_page(pa);   // SMC tracking: this page must trigger a flush if later written
    last_code_page_ = pa & ~0xfffu;
    last_code_pa_   = pa;
    const uint8_t* hp = bus_.host_ptr(pa & ~0xfffu);
    if (hp) {
        // Only stable RAM and ROM on a uniform ARMv7 page. Never extend
        // through device memory, subpage permissions or a mapping change.
        if (fetch && direct_slice_bytes()==4096 && !(va&3) &&
            bus_.jit_scalar_read(pa)==Bus::DirectRam::Slice)
            *fetch={hp,va & ~4095u,last_code_page_};
        uint32_t word;
        memcpy(&word,hp+(pa & 4092u),4);
        return word;
    }
    Access ab = Access::Ok;
    uint32_t v = bus_.read32(pa, &ab);
    if (ab == Access::Abort) fault = true;
    return v;
}

// Dynarec memory helpers. Reuse the interpreter's MMU-aware access path so the
// translation/permission semantics are identical; on abort take the same data
// abort op_single_data_transfer would (LR = pc+8, passed as ret_pc).
// Keep legacy rotation on older cores. With SCTLR.A clear on ARMv7,
// translate each byte so the next virtual page need not be contiguous.
uint32_t ARM::read_misaligned(uint32_t va, unsigned size, Access& ab)
{
    if (!relaxed_alignment()) {
        if (size == 2) return mem_read16(va & ~1u, ab);
        uint32_t v = mem_read32(va & ~3u, ab);
        unsigned rot = (va & 3) * 8;
        return (v >> rot) | (v << (32 - rot));
    }
    uint32_t v = 0;
    for (unsigned i = 0; i < size && ab == Access::Ok; ++i)
        v |= uint32_t(mem_read8(va + i, ab)) << (8 * i);
    return v;
}

void ARM::write_misaligned(uint32_t va, unsigned size, uint32_t value, Access& ab)
{
    if (!relaxed_alignment()) {
        if (size == 2) mem_write16(va & ~1u, value, ab);
        else mem_write32(va & ~3u, value, ab);
        return;
    }
    for (unsigned i = 0; i < size && ab == Access::Ok; ++i)
        mem_write8(va + i, uint8_t(value >> (8 * i)), ab);
}

uint32_t ARM::jit_load32(uint32_t va, uint32_t ret_pc)
{
    jit_words().barrier = 1;
    if (va & 3) {
        Access ab = Access::Ok;
        uint32_t value = read_misaligned(va, 4, ab);
        jit_fault_ = ab == Access::Abort;
        if (jit_fault_) take_exception(VEC_DABT, MODE_ABT, ret_pc, false);
        return value;
    }
    static const bool slow = getenv("CoreV5TE_NO_SCALAR_CACHE") != nullptr;
    if (!slow && mmu_ && va>=0x1000 && !(va&3) && !bus_.softload_boot()) {
        uint32_t pa;
        if (const uint8_t *p = mmu_->direct_read(va, &pa, is_privileged())) {
            jit_words().remember(va, p, bus_.jit_scalar_read(pa), false);
            uint32_t value; memcpy(&value, p, 4); jit_fault_=0; return value;
        }
    }
    if (zerotrap(va, false, ret_pc - 8)) { take_exception(VEC_DABT, MODE_ABT, ret_pc, false); jit_fault_ = 1; return 0; }
    bool f = false; uint32_t pa = mmu_ ? mmu_->translate(va, Acc::Read, is_privileged(), f) : va;
    Access ab = f ? Access::Abort : Access::Ok; uint32_t v = 0;
    if (!f && !(pa & 3u)) {
        if (const uint8_t *p = bus_.host_ptr(pa)) {
            memcpy(&v, p, 4);
            if (!slow && arch_v7_ && mmu_ && va >= 4096 && !bus_.softload_boot())
                jit_words().remember(va, p, bus_.jit_scalar_read(pa & ~3u), false);
        } else v = bus_.read32(pa, &ab);
    } else if (!f) v = mem_read32(va, ab);
    if (ab == Access::Abort) { take_exception(VEC_DABT, MODE_ABT, ret_pc, false); jit_fault_ = 1; return 0; }
    jit_fault_ = 0; return v;
}
uint32_t ARM::jit_load8(uint32_t va, uint32_t ret_pc)
{
    jit_words().barrier = 1;
    static const bool slow = getenv("CoreV5TE_NO_SCALAR_CACHE") != nullptr;
    if (!slow && mmu_ && va>=0x1000 && !bus_.softload_boot()) {
        uint32_t pa;
        if (const uint8_t *p = mmu_->direct_read(va, &pa, is_privileged())) {
            jit_words().remember(va, p, bus_.jit_scalar_read(pa & ~3u), false);
            jit_fault_=0; return *p;
        }
    }
    if (zerotrap(va, false, ret_pc - 8)) { take_exception(VEC_DABT, MODE_ABT, ret_pc, false); jit_fault_ = 1; return 0; }
    bool f = false; uint32_t pa = mmu_ ? mmu_->translate(va, Acc::Read, is_privileged(), f) : va;
    Access ab = f ? Access::Abort : Access::Ok; uint32_t v = 0;
    if (!f) {
        if (const uint8_t *p = bus_.host_ptr(pa)) {
            v = *p;
            if (!slow && arch_v7_ && mmu_ && va >= 4096 && !bus_.softload_boot())
                jit_words().remember(va, p, bus_.jit_scalar_read(pa & ~3u), false);
        } else v = mem_read8(va, ab);
    }
    if (ab == Access::Abort) { take_exception(VEC_DABT, MODE_ABT, ret_pc, false); jit_fault_ = 1; return 0; }
    jit_fault_ = 0; return v;
}
// SoftLoad Wimp list-insert sanitiser (defined after SoftLoad statics).
static uint32_t softload_sanitize_wimp_store(ARM& cpu, uint32_t va, uint32_t val,
                                            uint32_t pc);
static void softload_repair_tools_at(ARM& cpu, uint32_t area);
static void softload_exclude_tools_from_heap(ARM& cpu, uint32_t heap,
                                             uint32_t tools, uint32_t tools_sz);

void ARM::jit_store32(uint32_t va, uint32_t val, uint32_t ret_pc)
{
    jit_words().barrier = 1;
    if (va & 3) {
        Access ab = Access::Ok;
        write_misaligned(va, 4, val, ab);
        jit_fault_ = ab == Access::Abort;
        if (jit_fault_) take_exception(VEC_DABT, MODE_ABT, ret_pc, false);
        return;
    }
    static const bool slow = getenv("CoreV5TE_NO_SCALAR_CACHE") || getenv("CoreV5TE_WWATCH");
    if (!slow && mmu_ && va>=0x1000 && !(va&3) && !bus_.softload_boot()) {
        uint32_t pa;
        if (uint8_t *p = mmu_->direct_write(va, pa, is_privileged())) {
            memcpy(p, &val, 4);
            bus_.jit_note_write(pa);
            jit_words().remember(va, p, bus_.jit_direct_ram(pa, true), true);
            jit_fault_=0; return;
        }
    }
    // Match the interpreter's optional virtual-address watchpoint.  The JIT
    // normally writes directly through host_ptr_mut(), bypassing mem_write32,
    // so without this the diagnostic cannot identify a compiled instruction
    // that changes a kernel workspace word.
    static uint32_t w = getenv("CoreV5TE_WWATCH") ? (uint32_t)strtoul(getenv("CoreV5TE_WWATCH"), nullptr, 16) : 0;
    uint32_t pc = ret_pc - 8u;
    val = softload_sanitize_wimp_store(*this, va, val, pc);
    if (w && va == w)
        fprintf(stderr, "WWATCH[JIT]: [%08x] <- %08x (pc=%08x mode=%02x)\n",
                va, val, pc, cur_mode_);
    if (zerotrap(va, true, pc)) { take_exception(VEC_DABT, MODE_ABT, ret_pc, false); jit_fault_ = 1; return; }
    bool f = false; uint32_t pa = mmu_ ? mmu_->translate(va, Acc::Write, is_privileged(), f) : va;
    Access ab = f ? Access::Abort : Access::Ok;
    if (!f && !(pa & 3u)) {
        if (uint8_t *p = bus_.host_ptr_mut(pa)) {
            memcpy(p, &val, 4); bus_.jit_note_write(pa);
            if (!slow && arch_v7_ && mmu_ && va >= 4096 && !bus_.softload_boot())
                jit_words().remember(va, p, bus_.jit_direct_ram(pa & ~3u, true), true);
        } else bus_.write32(pa, val, &ab);
    } else if (!f) mem_write32(va, val, ab);
    if (ab == Access::Abort) { take_exception(VEC_DABT, MODE_ABT, ret_pc, false); jit_fault_ = 1; return; }
    jit_fault_ = 0;
}
void ARM::jit_store8(uint32_t va, uint32_t val, uint32_t ret_pc)
{
    jit_words().barrier = 1;
    static const bool slow = getenv("CoreV5TE_NO_SCALAR_CACHE") || getenv("CoreV5TE_WWATCH");
    if (!slow && mmu_ && va>=0x1000 && !bus_.softload_boot()) {
        uint32_t pa;
        if (uint8_t *p = mmu_->direct_write(va, pa, is_privileged())) {
            *p=(uint8_t)val; bus_.jit_note_write(pa);
            jit_words().remember(va, p, bus_.jit_direct_ram(pa & ~3u, true), true);
            jit_fault_=0; return;
        }
    }
    if (zerotrap(va, true, ret_pc - 8)) { take_exception(VEC_DABT, MODE_ABT, ret_pc, false); jit_fault_ = 1; return; }
    bool f = false; uint32_t pa = mmu_ ? mmu_->translate(va, Acc::Write, is_privileged(), f) : va;
    Access ab = f ? Access::Abort : Access::Ok;
    if (!f) {
        if (uint8_t *p = bus_.host_ptr_mut(pa)) {
            *p = (uint8_t)val; bus_.jit_note_write(pa);
            if (!slow && arch_v7_ && mmu_ && va >= 4096 && !bus_.softload_boot())
                jit_words().remember(va, p, bus_.jit_direct_ram(pa & ~3u, true), true);
        } else mem_write8(va, (uint8_t) val, ab);
    }
    if (ab == Access::Abort) { take_exception(VEC_DABT, MODE_ABT, ret_pc, false); jit_fault_ = 1; return; }
    jit_fault_ = 0;
}

// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// Guest register groups are loaded completely before any of their stores.
// Do not promise non-aliasing: later loads can observe earlier stores.
template<unsigned Size, bool ForwardRead, bool ForwardWrite>
static void copy_groups(const uint8_t *src,uint8_t *dst,unsigned count,uint32_t *regs)
{
    uint8_t group[Size];
    for(unsigned i=0;i<count;++i) {
        memcpy(group,src+(ForwardRead?i:count-1-i)*Size,Size);
        memcpy(dst+(ForwardWrite?i:count-1-i)*Size,group,Size);
    }
    memcpy(regs,group,Size);
}
template<unsigned Size>
static void ordered_copy(const uint8_t *src,uint8_t *dst,unsigned count,uint32_t *regs,bool up,bool out)
{
    if(up) {
        if(out)copy_groups<Size,true,true>(src,dst,count,regs);
        else copy_groups<Size,true,false>(src,dst,count,regs);
    } else {
        if(out)copy_groups<Size,false,true>(src,dst,count,regs);
        else copy_groups<Size,false,false>(src,dst,count,regs);
    }
}

// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// Preflight every page before extending a transfer past the ordinary
// block boundary. A miss changes no architectural state. Check both
// physical and host adjacency, including the end of a RAM bank.
bool ARM::jit_copy_span(uint32_t load,uint32_t store,unsigned count)
{
    if (!mmu_ || bus_.softload_boot()) return false;
    const unsigned bytes=4*__builtin_popcount(load&65535), span=count*bytes;
    const unsigned src=(load>>16)&15, dst=(store>>16)&15;
    const bool up=load&(1u<<23), out=store&(1u<<23);
    auto first=[&](uint32_t op,unsigned reg,bool inc) {
        const unsigned pre=(op>>24)&1;
        return inc?r_[reg]+pre*4:r_[reg]-span+(1-pre)*4;
    };
    const bool priv=is_privileged();
    auto checked=[&](uint32_t start,Acc acc,uint32_t& pa) {
        if (start>UINT32_MAX-(span-1) || !mmu_->ram_page(start,priv,acc,pa)
            || pa>UINT32_MAX-(span-1)) return false;
        for(unsigned off=4096-(start&4095);off<span;off+=4096) {
            uint32_t next;
            if (!mmu_->ram_page(start+off,priv,acc,next) || next!=pa+off) return false;
        }
        return true;
    };
    uint32_t a,b;
    if (!checked(first(load,src,up),Acc::Read,a) ||
        !checked(first(store,dst,out),Acc::Write,b)) return false;
    const auto *from=bus_.host_ptr(a);
    auto *to=bus_.host_ptr_mut(b);
    if (!from || !to || uintptr_t(from)+span-4!=uintptr_t(bus_.host_ptr(a+span-4))
        || uintptr_t(to)+span-4!=uintptr_t(bus_.host_ptr_mut(b+span-4))) return false;
    auto *regs=r_+__builtin_ctz(load&65535);
    if(bytes==16)ordered_copy<16>(from,to,count,regs,up,out);
    else if(bytes==32)ordered_copy<32>(from,to,count,regs,up,out);
    else ordered_copy<48>(from,to,count,regs,up,out);
    r_[src]+=up?span:-span;
    r_[dst]+=out?span:-span;
    jit_fault_=0;
    ++copy_hits_;
    return true;
}

// The emitter has checked the register masks, disjoint bases and writeback.
// Return true only when chaining across the copy is safe.
bool ARM::jit_copy_run(uint32_t load,uint32_t store,unsigned count,uint32_t pc)
{
    const unsigned src=(load>>16)&15,dst=(store>>16)&15;
    const unsigned bytes=4*__builtin_popcount(load&65535);
    const bool up=load&(1u<<23),out=store&(1u<<23);
    const unsigned read_pre=4*((load>>24)&1),write_pre=4*((store>>24)&1);
    auto *regs=r_+__builtin_ctz(load&65535);
    bool chain=true;
    while(count) {
        // Start at the first word in transfer order. Check each page
        // before taking host pointers. A group can itself span two pages.
        const uint32_t x=up?r_[src]+read_pre:r_[src]-read_pre;
        const uint32_t y=out?r_[dst]+write_pre:r_[dst]-write_pre;
        const unsigned nx=up?4096-(x&4095):(x&4095)+4;
        const unsigned ny=out?4096-(y&4095):(y&4095)+4;
        const unsigned n=std::min(count,std::min(nx,ny)/bytes);
        uint32_t a,b;
        if(n && mmu_ && !bus_.softload_boot() &&
           mmu_->ram_page(x,is_privileged(),Acc::Read,a) &&
           mmu_->ram_page(y,is_privileged(),Acc::Write,b)) {
            const unsigned span=n*bytes;
            const auto *from=bus_.host_ptr(up?a:a+4-span);
            auto *to=bus_.host_ptr_mut(out?b:b+4-span);
            if(from && to) {
                if(bytes==16)ordered_copy<16>(from,to,n,regs,up,out);
                else if(bytes==32)ordered_copy<32>(from,to,n,regs,up,out);
                else ordered_copy<48>(from,to,n,regs,up,out);
                r_[src]+=up?span:-span;
                r_[dst]+=out?span:-span;
                jit_fault_=0;
                ++copy_hits_;
                count-=n;pc+=8*n;
                continue;
            }
        }
        // One group straddles a page. Probe both halves before committing
        // either, including when the next virtual page maps unrelated RAM.
        if(!n && mmu_ && !bus_.softload_boot()) {
            const uint32_t first=up?x:x+4-bytes,last=out?y:y+4-bytes;
            const unsigned head=std::min(bytes,4096-(first&4095));
            const unsigned tail=std::min(bytes,4096-(last&4095));
            uint32_t a2=0,b2=0;
            const bool priv=is_privileged();
            if(mmu_->ram_page(first,priv,Acc::Read,a) &&
               mmu_->ram_page(last,priv,Acc::Write,b) &&
               (head==bytes || mmu_->ram_page(first+head,priv,Acc::Read,a2)) &&
               (tail==bytes || mmu_->ram_page(last+tail,priv,Acc::Write,b2))) {
                const auto *from=bus_.host_ptr(a);
                const auto *from2=head==bytes?nullptr:bus_.host_ptr(a2);
                auto *to=bus_.host_ptr_mut(b);
                auto *to2=tail==bytes?nullptr:bus_.host_ptr_mut(b2);
                if(from && to && (head==bytes || from2) && (tail==bytes || to2)) {
                    auto *group=reinterpret_cast<uint8_t*>(regs);
                    memcpy(group,from,head);
                    if(from2)memcpy(group+head,from2,bytes-head);
                    memcpy(to,group,tail);
                    if(to2)memcpy(to2,group+tail,bytes-tail);
                    r_[src]+=up?bytes:-bytes;
                    r_[dst]+=out?bytes:-bytes;
                    jit_fault_=0;
                    ++copy_hits_;
                    --count;pc+=8;
                    continue;
                }
            }
        }
        // The ordinary handler populates cold mappings and takes exceptions
        // at the original instruction. Preserve all preceding writebacks.
        chain=false;
        jit_block_transfer(load,pc);
        if(jit_fault_)break;
        jit_block_transfer(store,pc+4);
        if(jit_fault_)break;
        --count;pc+=8;
    }
    return chain;
}

void ARM::jit_block_transfer(uint32_t insn, uint32_t pc)
{
    const bool pre = insn & (1u << 24), up = insn & (1u << 23);
    const bool load = insn & (1u << 20), wb = insn & (1u << 21);
    const unsigned rn = (insn >> 16) & 15, list = insn & 0xffff;
    const unsigned bytes = (unsigned)__builtin_popcount(list) * 4;
    const uint32_t base = r_[rn], next = up ? base + bytes : base - bytes;
    uint32_t addr = (up ? base + (pre ? 4 : 0)
                       : base - bytes + (pre ? 0 : 4)) & ~3u;
    const uint32_t first = addr;
    // One translation is sufficient only inside the smallest supported MMU
    // page (1 KiB). Cross-page, device and SoftLoad transfers retain precise
    // per-word access/abort behaviour below. Never bulk-store through ROM.
    static const bool off = getenv("CoreV5TE_NO_BULK_TRANSFER") || getenv("CoreV5TE_WWATCH");
    if (!off && !bus_.softload_boot() && first >= 0x1000 &&
        bytes && (first & 1023u) + bytes <= 1024u) {
        // Reuse the scalar TLB's checked host pointer for stack spills and
        // restores. The entire transfer fits its 1 KiB slice. Both paths
        // report the physical write range below, including mixed code pages.
        uint32_t pa = first;
        const uint8_t *read = nullptr;
        uint8_t *write = nullptr;
        static const bool direct = !getenv("CoreV5TE_NO_SCALAR_CACHE");
        if (mmu_ && direct) {
            if (load) read = mmu_->direct_read(first, &pa, is_privileged());
            else write = mmu_->direct_write(first, pa, is_privileged());
        }
        if (!read && !write) {
            bool fault = false;
            if (mmu_) pa = mmu_->translate(first, load ? Acc::Read : Acc::Write,
                                           is_privileged(), fault);
            if (!fault && load) read = bus_.host_ptr(pa);
            if (!fault && !load) write = bus_.host_ptr_mut(pa);
        }
        if (read || write) {
            // A successful full translation has checked permissions in
            // the current mode. The JIT drops these tags before a mode,
            // ASID or MMU change and before new code can be registered.
            if (direct && mmu_ && arch_v7_ && bus_.jit_direct_ram(pa,!load) == Bus::DirectRam::Slice)
                jit_words().remember(first,load ? read : write,Bus::DirectRam::Slice,!load);
            const unsigned first_reg = (unsigned)__builtin_ctz(list);
            const unsigned count = bytes / 4;
            const bool contiguous = !(list & 0x8000u) &&
                                    (list >> first_reg) == ((1u << count) - 1);
            if (contiguous) {
                if (load) memcpy(&r_[first_reg], read, bytes);
                else {
                    memcpy(write, &r_[first_reg], bytes);
                    bus_.jit_note_write_range(pa, bytes);
                }
                if (wb) write_reg(rn, next);
                jit_fault_ = 0;
                ++jit_bulk_transfers_;
                return;
            }
            // Copyright (c) RISC OS Technologies 2026. All rights reserved.
            // Sparse register numbers still describe contiguous memory.
            // Report the whole checked range once, including the PC word.
            // The bus examines each touched code word on mixed pages.
            unsigned offset = 0;
            for (unsigned regs = list; regs; regs &= regs - 1) {
                const unsigned i = __builtin_ctz(regs);
                if (load) {
                    uint32_t value;
                    memcpy(&value, read + offset, 4);
                    write_reg(i, value);
                } else {
                    const uint32_t value = i == 15 ? pc + (arch_v7_ ? 8u : 12u) : r_[i];
                    memcpy(write + offset, &value, 4);
                }
                offset += 4;
            }
            if (!load) bus_.jit_note_write_range(pa, bytes);
            if (wb) write_reg(rn, next);
            jit_fault_ = 0;
            ++jit_bulk_transfers_;
            return;
        }
    }
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // A later load can abort and switch register banks. Keep the old
    // base live until success so the handler can retry even for r13/r14.
    uint32_t loaded_base = base;
    for (unsigned i = 0; i < 16; ++i) {
        if (!(list & (1u << i))) continue;
        if (load) {
            const uint32_t value = jit_load32(addr, pc + 8);
            if (jit_fault_) return;
            if (i == rn) loaded_base = value;
            else write_reg(i, value);
        } else {
            const uint32_t value = i == 15 ? pc + (arch_v7_ ? 8u : 12u) : r_[i];
            jit_store32(addr, value, pc + 8);
            if (jit_fault_) return;
        }
        addr += 4;
    }
    if (load && (list & (1u << rn))) write_reg(rn, loaded_base);
    if (wb) write_reg(rn, next);
    jit_fault_ = 0;
}

// Diagnostic for prefetch aborts (CoreV5TE_ABTRACE=1). A branch to a nonsense
// address gives the guest kernel nothing but "abort on instruction fetch at
// &X" - it cannot say who branched there. r14 in the *current* mode still
// holds the caller's return address whenever the jump was a BL, so logging it
// here, before take_exception overwrites r14_abt, names the culprit.
void ARM::note_pabt(uint32_t pc, const char *why)
{
    static const int on = getenv("CoreV5TE_ABTRACE") ? atoi(getenv("CoreV5TE_ABTRACE")) : 0;
    if (!on) return;
    fprintf(stderr, "PABT(%s) pc=%08x r14=%08x cpsr=%08x mode=%02x "
                    "r0=%08x r1=%08x r2=%08x r3=%08x r12=%08x sp=%08x\n",
            why, pc, r_[14], cpsr_, cpsr_ & PSR_MODE,
            r_[0], r_[1], r_[2], r_[3], r_[12], r_[13]);
    // One-shot page-table walk for the faulting address: is it genuinely
    // unmapped (a bad jump target) or is the MMU mis-translating a valid page?
    if (cp15_ && atoi(getenv("CoreV5TE_ABTRACE")) > 1) {
        static bool once = false;
        if (!once) { once = true;
            Access ab = Access::Ok;
            uint32_t ttb = cp15_->ttbr0_raw() & 0xFFFFC000u;
            uint32_t l1a = ttb | ((pc >> 20) << 2);
            uint32_t l1  = bus_.read32(l1a, &ab);
            fprintf(stderr, "  WALK pc=%08X: TTB=%08X L1@%08X=%08X type=%u", pc, ttb, l1a, l1, l1 & 3);
            if ((l1 & 3) == 1) {
                uint32_t l2a = (l1 & 0xFFFFFC00u) | (((pc >> 12) & 0xff) << 2);
                uint32_t l2  = bus_.read32(l2a, &ab);
                fprintf(stderr, "  L2@%08X=%08X type=%u", l2a, l2, l2 & 3);
            }
            fprintf(stderr, "\n"); fflush(stderr);
        }
    }
    fflush(stderr);
}

static uint32_t swi_watch_return_pc;
static bool swi_watch_return_pending;
static uint32_t swi_watch_return_r1;
static bool swi_watch_return_dump_r1;

// SoftLoad SelectFS inject + reissue (see op_swi).
static uint32_t softload_sel_sav[4];
static uint32_t softload_sel_swi;
static uint32_t softload_sel_next;
static bool softload_sel_pending;
static bool softload_sel_reissue; // true: re-exec SWI; false: continue at SWI+4
static uint32_t softload_first_fs_info; // ResourceFS info from first AddFS
static int softload_addfs_count;
static uint32_t softload_fileswitch_pw; // captured at AddFS store
static uint32_t softload_last_swi; // last guest SWI number (no X bit)
static int softload_escape_pulse; // >0: raise 0x104 Escape for N Idle calls
static uint32_t softload_swi_ring[8];
static int softload_swi_ring_i;
static int softload_swi_trace; // log next N SWIs after BootCmds
static bool softload_nosuch_patched;
static uint32_t softload_nosuch_insn; // original at 0380A43C
static int softload_nosuch_logs;
static bool softload_seen_banter; // set after XOS_GenerateError &F7
static bool softload_seen_poll;   // set on first Wimp_Poll
static uint32_t softload_heap_bump; // post-banter Claim bump pointer
static const char *softload_readc_feed; // chars for OS_ReadC / OS_ReadLine
static int softload_readc_feed_i;
static int softload_cmdline_i; // which Supervisor CLI command to feed next
static uint32_t softload_wimp_sprite_area; // last MergeSpriteFile area
static uint32_t softload_tools_ram_area;   // heap Tools pool (may be corrupt)
static uint32_t softload_tools_rom_area;   // ROM Tools at 03A137F0
static uint32_t softload_wimp_node_bump;   // replacement icon/list nodes
static bool softload_redraw_next_done;    // next Redraw must return 0
static bool softload_redraw_fix_sp;     // restore Desktop SP after SoftLoad Redraw
static uint32_t softload_redraw_saved_sp;
static bool softload_ibar_poll_patched;
static uint32_t softload_desktop_r12;     // Desktop Wimp pw (r12) for smash recover
static bool softload_taskmanager_va;      // ValidateAddress force-OK for TaskManager
static bool softload_ibar_icons_planted;  // SoftLoad CreateIcon veneer ran
static bool softload_ibar_redrawing;      // between &55AA8 fixup and Redraw done
static uint32_t softload_ibar_spr_names[4]; // harddisc/network/discs/ic_task name ptrs
static int softload_ibar_spr_i;           // next name to feed SpriteOp
static int softload_suppress_writec;      // Plot&119 WriteC burst after stub
static int softload_ibar_plots;           // PlotSprite count this redraw
static int32_t softload_ibar_plot_x;      // last &55AAA icon x0 (OS units)
static int32_t softload_ibar_plot_y;      // last &55AAA icon y0 (OS units)
static bool softload_ibar_plot_xy_valid;
// SoftLoad Wimp WindowBackground / tile_* sprites live in ROM WimpSprites
// (not Tools). Corrupt RAM window[+0x100] areas miss tile_1 and abort paint.
static const uint32_t softload_tile_rom_area = 0x039501D0u;
static const char *const softload_cmdline_seq[] = {
    "IconSprites Resources:$.Resources.Wimp.Sprites",
    "Desktop",
    nullptr,
};

void ARM::softload_recover_desktop_poll()
{
    softload_taskmanager_va = false;
    softload_ibar_redrawing = false;
    static int cpsr_recover_log;
    if (cpsr_recover_log < 8) {
        cpsr_recover_log++;
        fprintf(stderr,
                "  SoftLoad CPSR/SP recover pc=%08X cpsr=%08X sp=%08X "
                "r12=%08X lastSWI=%06X\n",
                r_[15], cpsr_, r_[13], r_[12], softload_last_swi);
    }
    cpsr_ = (cpsr_ & ~0x1Fu & ~(1u << 28)) | 0x10u; // USR
    switch_mode(0x10u);
    if (softload_desktop_r12 >= 0x01000000u &&
        softload_desktop_r12 < 0x08000000u)
        r_[12] = softload_desktop_r12;
    else if (r_[12] < 0x01000000u || r_[12] >= 0x08000000u)
        r_[12] = 0x021658F4u; // SoftLoad Desktop Wimp pw fallback
    r_[13] = 0x021B5DC4u;
    r_[14] = 0x03BDA578u;
    r_[15] = 0x03BDA578u; // PollIdle loop head
}

bool ARM::softload_taskmanager_pending() const
{
    return softload_taskmanager_va;
}

// SoftLoad Wimp embeds Tools sprites at ws+0x864. Its icon-list insert at
// 03BCCA00 sometimes links a pointer into that sprite pool as a "node"
// (heap/Tools overlap). Walking sprite pixels as next-pointers smashes the
// stack before any between-block park detector can help.
// SoftLoad also overlays list sentinels at ws+0xFCxx inside that same span —
// those addresses are legitimate and must not be treated as "Tools nodes".
static bool softload_in_tools_pool(uint32_t r12, uint32_t p)
{
    uint32_t tools = r12 + 0x864u;
    if (!(p >= tools && p < tools + 0xA000u))
        return false;
    if (p >= r12 + 0xFC0u && p < r12 + 0x1000u)
        return false;
    return true;
}

// True if sprite area at `area` contains a named sprite (12-char SoftLoad name).
static bool softload_area_has_sprite(ARM& cpu, uint32_t area, const char* want)
{
    if (area < 0x1000u || !want || !want[0])
        return false;
    uint32_t asz = cpu.ld32(area);
    uint32_t n = cpu.ld32(area + 4u);
    uint32_t o = cpu.ld32(area + 8u);
    if (asz < 0x20u || asz >= (8u << 20) || n == 0u || n > 2000u ||
        o < 16u || o >= asz)
        return false;
    for (uint32_t i = 0; i < n && o + 16u < asz; i++) {
        uint32_t ssz = cpu.ld32(area + o);
        bool match = true;
        for (int k = 0; k < 12; k++) {
            uint8_t c = cpu.ld8(area + o + 4u + (uint32_t)k);
            char w = want[k];
            if (!w) {
                if (c)
                    match = false;
                break;
            }
            if (c != (uint8_t)w) {
                match = false;
                break;
            }
        }
        if (match)
            return true;
        if (ssz < 16u || o + ssz <= o || o + ssz > asz)
            break;
        o += ssz;
    }
    return false;
}

// SoftLoad Redraw uses [window+0x100] as WindowBackground sprite area.
// Corrupt RAM areas abort paint — retarget backdrop windows to ROM tiles.
// Iconbar-sized windows must NOT tile: force solid fill (0) so SoftLoad can
// paint the bar face and icons instead of tile_1.
static void softload_fix_window_bg_area(ARM& cpu, uint32_t obj)
{
    if (obj < 0x01000000u || obj >= 0x08000000u)
        return;
    if (cpu.ld32(obj) != 0x646E6957u) // "Wind"
        return;
    int32_t y0 = (int32_t)cpu.ld32(obj + 0x20u);
    int32_t y1 = (int32_t)cpu.ld32(obj + 0x28u);
    int32_t h = y1 - y0;
    if (h < 0)
        h = -h;
    // SoftLoad iconbar Wind is a short strip (~132 OS units ≈ 66 px at
    // 2 OS/pix). Never retarget it to tile_1 — that paints grey tiles over
    // the bar instead of the solid white face SoftLoad expects (bg area 0/1).
    bool iconbarish = (h > 0 && h < 200);
    if (!iconbarish && softload_tools_ram_area >= 0x864u) {
        uint32_t ws = softload_tools_ram_area - 0x864u;
        uint32_t ib = cpu.ld32(ws + 0x1E8u);
        // SoftLoad hwnd often = object | 0x40000000 (+/- 1).
        if (ib != 0 && ib != 0xFFFFFFFFu &&
            ((ib & 0x0FFFFFFFu) == (obj & 0x0FFFFFFFu) ||
             (ib & 0x0FFFFFFEu) == (obj & 0x0FFFFFFEu)))
            iconbarish = true;
    }
    uint32_t area = cpu.ld32(obj + 0x100u);
    uint32_t want = iconbarish ? 0u : softload_tile_rom_area;
    if (area == want)
        return;
    if (!iconbarish && area > 0x1000u &&
        softload_area_has_sprite(cpu, area, "tile_1"))
        return;
    // Iconbar already using solid/no-sprite (0 or 1): leave alone.
    if (iconbarish && area <= 1u)
        return;
    static int bg_fix_log;
    if (bg_fix_log < 16) {
        bg_fix_log++;
        fprintf(stderr,
                "  SoftLoad window bg area %08X -> %08X "
                "(obj=%08X h=%d ibar=%d)\n",
                area, want, obj, (int)h, iconbarish ? 1 : 0);
    }
    cpu.st32(obj + 0x100u, want);
}

// SoftLoad Desktop's PollIdle loop (03BDA584..) ignores event 1 (Redraw) —
// it only exits on deadline / event 6. Patch the fall-through branch at
// 03BDA5B8 so event 1 runs Wimp_RedrawWindow with the poll-block hwnd
// (we inject iconbar -16 once from PollIdle).
static void softload_patch_desktop_poll_ibar(ARM& cpu)
{
    if (softload_ibar_poll_patched)
        return;
    softload_ibar_poll_patched = true;
    const uint32_t veneer = 0x01E80000u;
    auto b_imm = [](uint32_t from, uint32_t to) -> uint32_t {
        int32_t imm = (int32_t)((int64_t)to - ((int64_t)from + 8)) / 4;
        return 0xEA000000u | ((uint32_t)imm & 0x00FFFFFFu);
    };
    auto bne_imm = [](uint32_t from, uint32_t to) -> uint32_t {
        int32_t imm = (int32_t)((int64_t)to - ((int64_t)from + 8)) / 4;
        return 0x1A000000u | ((uint32_t)imm & 0x00FFFFFFu);
    };
    // ForceRedraw + single RedrawWindow. SoftLoad RedrawWindow loads hwnd
    // from [r1+0] (not r0) — Desktop stores it at 03BDAB80 before the SWI.
    cpu.st32(veneer + 0x00u, 0xE3300001u); // TEQ r0,#1
    cpu.st32(veneer + 0x04u, bne_imm(veneer + 0x04u, veneer + 0x58u));
    cpu.st32(veneer + 0x08u, 0xE5910000u); // LDR r0,[r1] hwnd
    cpu.st32(veneer + 0x0Cu, 0xE1A05001u); // MOV r5,r1
    cpu.st32(veneer + 0x10u, 0xE24DD004u); // SUB sp,#4
    cpu.st32(veneer + 0x14u, 0xE58D0000u); // STR r0,[sp] ForceRedraw hwnd word
    cpu.st32(veneer + 0x18u, 0xE1A0100Du); // MOV r1,sp
    cpu.st32(veneer + 0x1Cu, 0xE3A02000u); // MOV r2,#0
    cpu.st32(veneer + 0x20u, 0xE3A03C05u); // MOV r3,#0x500
    cpu.st32(veneer + 0x24u, 0xE3A04060u); // MOV r4,#0x60
    cpu.st32(veneer + 0x28u, 0xEF0600CCu); // SWI ForceRedraw
    cpu.st32(veneer + 0x2Cu, 0xE28DD004u); // ADD sp,#4
    cpu.st32(veneer + 0x30u, 0xE5950000u); // LDR r0,[r5]
    cpu.st32(veneer + 0x34u, 0xE24DD040u); // SUB sp,#0x40
    cpu.st32(veneer + 0x38u, 0xE1A0100Du); // MOV r1,sp
    cpu.st32(veneer + 0x3Cu, 0xE3A02000u); // MOV r2,#0
    cpu.st32(veneer + 0x40u, 0xE3A03010u); // MOV r3,#16
    cpu.st32(veneer + 0x44u, 0xE4812004u); // STR r2,[r1],#4
    cpu.st32(veneer + 0x48u, 0xE2533001u); // SUBS r3,#1
    cpu.st32(veneer + 0x4Cu, 0x1AFFFFFCu); // BNE clear
    cpu.st32(veneer + 0x50u, 0xE58D0000u); // STR r0,[sp] hwnd at block+0
    cpu.st32(veneer + 0x54u, 0xE1A0100Du); // MOV r1,sp
    cpu.st32(veneer + 0x58u, 0xEF0600C8u); // SWI RedrawWindow
    cpu.st32(veneer + 0x5Cu, 0xE28DD040u); // ADD sp,#0x40
    cpu.st32(veneer + 0x60u, b_imm(veneer + 0x60u, 0x03BDA578u));
    cpu.st32(veneer + 0x64u, b_imm(veneer + 0x64u, 0x03BDA578u));
    // Event≠1 fall-through target (was +0x58; shifted by ForceRedraw fix).
    cpu.st32(veneer + 0x04u, bne_imm(veneer + 0x04u, veneer + 0x64u));
    cpu.st32(0x03BDA5B8u, b_imm(0x03BDA5B8u, veneer));
    fprintf(stderr,
            "  SoftLoad patch Desktop poll → iconbar Redraw veneer @%08X\n",
            veneer);
}

// SoftLoad Desktop never Redraws hwnd=-16 via Poll (loop ignores event 1;
// even ForceRedraw+Redraw returns without SpriteOps). Paint Core V1 chrome
// from SoftLoad ROM sprites into ScreenStart (guard → fb_) so the bar matches
// SoftLoad assets rather than host-grey placeholders.
static bool softload_area_find_sprite(ARM& cpu, uint32_t area, const char* name,
                                      uint32_t& spr_out)
{
    // SoftLoad WSP/Tools copies live in RAM (e.g. 06FCD008); ROM Tools in
    // SoftLoad arena. Accept either.
    if (!((area >= 0x01000000u && area < 0x08000000u) ||
          (area >= 0x03800000u && area < 0x04000000u)))
        return false;
    uint32_t asz = cpu.ld32(area);
    uint32_t nspr = cpu.ld32(area + 4u);
    uint32_t o = cpu.ld32(area + 8u);
    if (asz < 16u || nspr == 0 || nspr > 512u)
        return false;
    for (uint32_t i = 0; i < nspr && o + 44u < asz; i++) {
        uint32_t ssz = cpu.ld32(area + o);
        bool match = true;
        for (int k = 0; k < 12; k++) {
            char w = name[k];
            uint8_t c = cpu.ld8(area + o + 4u + (uint32_t)k);
            if (!w) {
                if (c)
                    match = false;
                break;
            }
            if (c != (uint8_t)w) {
                match = false;
                break;
            }
        }
        if (match) {
            spr_out = area + o;
            return true;
        }
        if (ssz < 44u)
            break;
        o += ssz;
    }
    return false;
}

static void softload_plot_sprite_8(ARM& cpu, uint32_t spr, int dx, int dy,
                                   uint32_t scr_w, uint32_t scr_h)
{
    int32_t w1 = (int32_t)cpu.ld32(spr + 16u);
    int32_t h1 = (int32_t)cpu.ld32(spr + 20u);
    uint32_t img = cpu.ld32(spr + 32u);
    uint32_t mode = cpu.ld32(spr + 40u);
    if ((mode & 0x3Fu) != 15u && (mode & 0x3Fu) != 28u)
        return; // expect 8bpp
    int pw = (w1 + 1) * 4; // mode-15: 4 pixels/word
    int ph = h1 + 1;
    if (pw <= 0 || ph <= 0 || pw > 128 || ph > 128)
        return;
    uint32_t row_bytes = (uint32_t)(w1 + 1) * 4u;
    for (int y = 0; y < ph; y++) {
        int sy = dy + y;
        if (sy < 0 || (uint32_t)sy >= scr_h)
            continue;
        for (int x = 0; x < pw; x++) {
            int sx = dx + x;
            if (sx < 0 || (uint32_t)sx >= scr_w)
                continue;
            uint8_t pix = cpu.ld8(spr + img + (uint32_t)y * row_bytes +
                                  (uint32_t)x);
            if (pix == 0) // treat 0 as transparent for iconbar icons
                continue;
            cpu.st8((uint32_t)sy * scr_w + (uint32_t)sx, pix);
        }
    }
}

static void softload_host_paint_iconbar(ARM& cpu);

// SoftLoad RedrawWindow only paints icons when [ws+0x1010] queue is non-empty
// (else SetColour & exit). Enqueue one full-screen invalidate rect using the
// freelist SoftLoad built at Wimp init (ws+0x1000 / pool ws+0x1790).
static void softload_enqueue_ibar_redraw_rect(ARM& cpu, uint32_t ws)
{
    if (ws < 0x01000000u || ws >= 0x08000000u)
        return;
    const uint32_t fp = ws + 0x1000u;
    const uint32_t pool = ws + 0x1790u;
    uint32_t free = cpu.ld32(fp);
    uint32_t head = cpu.ld32(fp + 0x10u);
    fprintf(stderr,
            "  SoftLoad redraw queue freelist=%08X head=%08X\n", free, head);
    if (free == 0xFFFFFFFFu || free > 0x7F0u || (free & 3u))
        return;
    uint32_t next = cpu.ld32(fp + free);
    cpu.st32(fp, next);
    cpu.st32(fp + free, head);
    cpu.st32(fp + 0x10u, free);
    uint32_t slot = pool + free * 4u;
    cpu.st32(slot + 0u, 0u);
    cpu.st32(slot + 4u, 0u);
    cpu.st32(slot + 8u, 0x500u);
    cpu.st32(slot + 12u, 0x400u);
    fprintf(stderr,
            "  SoftLoad enqueue redraw rect node=%u slot=%08X "
            "(was head %08X)\n",
            free, slot, head);
}

// Plant SoftLoad CreateIcon ×4 + ForceRedraw + RedrawWindow for Core V1
// iconbar chrome. Returns veneer entry PC; caller sets r15.
static uint32_t softload_plant_ibar_createicon_veneer(ARM& cpu, uint32_t hwnd)
{
    const uint32_t data = 0x01E80500u;
    const uint32_t veneer = 0x01E81000u;
    auto b_imm = [](uint32_t from, uint32_t to) -> uint32_t {
        int32_t imm = (int32_t)((int64_t)to - ((int64_t)from + 8)) / 4;
        return 0xEA000000u | ((uint32_t)imm & 0x00FFFFFFu);
    };
    // PRM Wimp_CreateIcon (riscos.com + Staging: entry unchanged):
    //   R0 = priority (when hwnd is -5..-8); else unused/0
    //   R1 → +0 hwnd (-1 right/apps, -2 left/devices),
    //        +4 icon block: xmin,ymin,xmax,ymax, flags, 12 data bytes
    // SoftLoad LDR r10,[r11] matches hwnd-at-+0. Iconbar boxes are 68 OS units.
    struct {
        const char* spr;
        const char* txt;
        int32_t xmin;
        uint32_t bar; // -2 left devices, -1 right apps
        uint32_t pri;
    } icons[] = {
        {"harddisc", ":0", 0, 0xFFFFFFFEu, 0x70000000u}, // Select: Hard disc
        {"network", "Net", 0, 0xFFFFFFFEu, 0x60000000u}, // Select: Network
        {"discs", "Discs", 0, 0xFFFFFFFEu, 0x68000000u}, // Select: Floppies/removable
        {"ic_task", "", 0, 0xFFFFFFFFu, 0x60000000u},    // Task Manager (right)
    };
    uint32_t strbase = data + 0x200u;
    for (int i = 0; i < 4; i++) {
        uint32_t blk = data + 0x10u + (uint32_t)i * 56u;
        uint32_t tptr = strbase + (uint32_t)i * 40u;
        uint32_t vptr = tptr + 16u;
        for (int z = 0; z < 56; z++)
            cpu.st8(blk + (uint32_t)z, 0);
        for (int z = 0; z < 40; z++)
            cpu.st8(tptr + (uint32_t)z, 0);
        // Prefer priority hwnd -5 (left) / -7 (right) so R0=priority is used.
        uint32_t hwnd_w =
            (icons[i].bar == 0xFFFFFFFEu) ? 0xFFFFFFFBu : 0xFFFFFFF9u; // -5 / -7
        cpu.st32(blk + 0x00u, hwnd_w);
        cpu.st32(blk + 0x04u, (uint32_t)icons[i].xmin);
        cpu.st32(blk + 0x08u, 0u);   // ymin
        cpu.st32(blk + 0x0Cu, (uint32_t)icons[i].xmin + 68u);
        cpu.st32(blk + 0x10u, 68u); // ymax — 68×68 OS units (Style Guide)
        if (icons[i].txt[0]) {
            // Indirected text+sprite: flags bit0+1+8; data = text*, valid*, len
            cpu.st32(blk + 0x14u, 0x0000010Bu);
            for (int k = 0; k < 12; k++) {
                char c = icons[i].txt[k];
                cpu.st8(tptr + (uint32_t)k, c ? (uint8_t)c : 0);
            }
            cpu.st8(vptr, (uint8_t)'S');
            for (int k = 0; k < 12; k++) {
                char c = icons[i].spr[k];
                cpu.st8(vptr + 1u + (uint32_t)k, c ? (uint8_t)c : 0);
                if (!c)
                    break;
            }
            cpu.st32(blk + 0x18u, tptr);
            cpu.st32(blk + 0x1Cu, vptr);
            cpu.st32(blk + 0x20u, 12u);
        } else {
            // Non-indirected sprite-only: flags bit1; name in 12 data bytes
            cpu.st32(blk + 0x14u, 0x00000002u);
            for (int k = 0; k < 12; k++) {
                char c = icons[i].spr[k];
                cpu.st8(blk + 0x18u + (uint32_t)k, c ? (uint8_t)c : 0);
            }
        }
    }
    uint32_t lit = veneer + 0x200u; // keep clear of code; was +0x180 (overflow)
    for (int i = 0; i < 4; i++) {
        cpu.st32(lit + (uint32_t)i * 8u, icons[i].pri); // R0 = priority
        cpu.st32(lit + (uint32_t)i * 8u + 4u,
                 data + 0x10u + (uint32_t)i * 56u);
    }
    cpu.st32(lit + 0x20u, hwnd);
    uint32_t lit_res = veneer + 0x1C0u; // results: CreateIcon r0 + cpsr ×4
    for (int i = 0; i < 4; i++)
        cpu.st32(lit_res + (uint32_t)i * 8u, 0xDEAD0000u + (uint32_t)i);
    cpu.st32(lit + 0x2Cu, 0); // saved [ws+0x1E8]
    uint32_t p = veneer;
    auto str_pc = [&](uint32_t& pp, uint32_t rd, uint32_t addr) {
        int32_t off = (int32_t)addr - (int32_t)(pp + 8u);
        uint32_t insn = 0xE50F0000u | (rd << 12);
        if (off >= 0)
            insn = 0xE58F0000u | (rd << 12) | (uint32_t)off;
        else
            insn |= (uint32_t)(-off);
        cpu.st32(pp, insn);
        pp += 4;
    };
    auto ldr_pc = [&](uint32_t& pp, uint32_t rd, uint32_t addr) {
        int32_t off = (int32_t)addr - (int32_t)(pp + 8u);
        uint32_t insn = 0xE51F0000u | (rd << 12);
        if (off >= 0)
            insn = 0xE59F0000u | (rd << 12) | (uint32_t)off;
        else
            insn |= (uint32_t)(-off);
        cpu.st32(pp, insn);
        pp += 4;
    };
    // Preserve iconbar Wind; CreateIcon side -2 can smash [ws+0x1E8].
    cpu.st32(p, 0xE59C31E8u); // LDR r3,[r12,#0x1E8]
    p += 4;
    str_pc(p, 3, lit + 0x2Cu); // STR r3, saved
    for (int i = 0; i < 4; i++) {
        ldr_pc(p, 0, lit + (uint32_t)i * 8u); // LDR r0, priority
        ldr_pc(p, 1, lit + (uint32_t)i * 8u + 4u); // LDR r1, block
        cpu.st32(p, 0xEF0600C2u); // SWI CreateIcon
        p += 4;
        str_pc(p, 0, lit_res + (uint32_t)i * 8u); // STR r0, result
        cpu.st32(p, 0xE10F2000u); // MRS r2, CPSR
        p += 4;
        str_pc(p, 2, lit_res + (uint32_t)i * 8u + 4u); // STR cpsr
    }
    ldr_pc(p, 3, lit + 0x2Cu); // LDR r3, saved
    cpu.st32(p, 0xE58C31E8u); // STR r3,[r12,#0x1E8]
    p += 4;
    // ForceRedraw+Redraw for iconbar Wind and -1/-2 (where CreateIcon landed).
    cpu.st32(lit + 0x24u, 0xFFFFFFFFu);
    cpu.st32(lit + 0x28u, 0xFFFFFFFEu);
    auto redraw_one = [&](uint32_t hwnd_lit) {
        // SoftLoad ForceRedraw (&400CC): LDR r10,[r1]; treat r1→hwnd word.
        ldr_pc(p, 0, hwnd_lit);
        cpu.st32(p, 0xE24DD004u); // SUB sp,#4
        p += 4;
        cpu.st32(p, 0xE58D0000u); // STR r0,[sp]  hwnd word
        p += 4;
        cpu.st32(p, 0xE1A0100Du); // MOV r1,sp
        p += 4;
        cpu.st32(p, 0xE3A02000u); // MOV r2,#0
        p += 4;
        cpu.st32(p, 0xE3A03C05u); // MOV r3,#0x500
        p += 4;
        cpu.st32(p, 0xE3A04060u); // MOV r4,#0x60
        p += 4;
        cpu.st32(p, 0xEF0600CCu); // SWI ForceRedraw
        p += 4;
        cpu.st32(p, 0xE28DD004u); // ADD sp,#4
        p += 4;
        // ForceRedraw reflows iconbar coords — fixup AFTER that, before Redraw.
        cpu.st32(p, 0xEF055AA8u); // SWI &55AA8 fixup icons + clip
        p += 4;
        // SoftLoad RedrawWindow (&400C8): LDR r10,[r1] — hwnd MUST be at
        // block+0 (Desktop does STR r0,[sp] before the SWI at 03BDAB80).
        // SoftLoad then LDM block+4 → r6-r9 as the invalidate rect; all-zero
        // means empty clip and no Plot/SpriteOps (CreateIcon veneer used to
        // clear the whole block).
        cpu.st32(p, 0xE24DD040u); // SUB sp, #0x40
        p += 4;
        cpu.st32(p, 0xE3A02000u); // MOV r2, #0
        p += 4;
        cpu.st32(p, 0xE3A03010u); // MOV r3, #16
        p += 4;
        cpu.st32(p, 0xE1A0100Du); // MOV r1, sp
        p += 4;
        cpu.st32(p, 0xE4812004u); // STR r2,[r1],#4
        p += 4;
        cpu.st32(p, 0xE2533001u); // SUBS r3,#1
        p += 4;
        cpu.st32(p, 0x1AFFFFFCu); // BNE
        p += 4;
        ldr_pc(p, 0, hwnd_lit);
        cpu.st32(p, 0xE58D0000u); // STR r0,[sp] hwnd at block+0
        p += 4;
        // SoftLoad LDM block+4 → r6-r9 as invalidate rect; zeros = no paint.
        // Seed a full-screen-ish rect (640×480 @ 2 OS units/pixel).
        cpu.st32(p, 0xE3A01000u); // MOV r1,#0
        p += 4;
        cpu.st32(p, 0xE58D1004u); // STR r1,[sp,#4]  xmin
        p += 4;
        cpu.st32(p, 0xE58D1008u); // STR r1,[sp,#8]  ymin
        p += 4;
        cpu.st32(p, 0xE3A01C05u); // MOV r1,#0x500
        p += 4;
        cpu.st32(p, 0xE58D100Cu); // STR r1,[sp,#12] xmax
        p += 4;
        cpu.st32(p, 0xE3A01B01u); // MOV r1,#0x400
        p += 4;
        cpu.st32(p, 0xE58D1010u); // STR r1,[sp,#16] ymax
        p += 4;
        cpu.st32(p, 0xE1A0100Du); // MOV r1, sp
        p += 4;
        ldr_pc(p, 0, hwnd_lit); // r0 = hwnd again
        cpu.st32(p, 0xEF0600C8u); // SWI RedrawWindow
        p += 4;
        // SoftLoad returns r0≠0 when more rectangles remain — Desktop
        // loops Wimp_GetRectangle (&400CA) until r0==0 (03BDAB9C).
        cpu.st32(p, 0xE3500000u); // CMP r0,#0
        p += 4;
        uint32_t loop = p;
        cpu.st32(p, 0x0A000004u); // BEQ done (+4 insns)
        p += 4;
        cpu.st32(p, 0xEF0600CAu); // SWI GetRectangle
        p += 4;
        cpu.st32(p, 0xE3500000u); // CMP r0,#0
        p += 4;
        {
            int32_t back = (int32_t)((int64_t)loop - ((int64_t)p + 8)) / 4;
            cpu.st32(p, 0x1A000000u | ((uint32_t)back & 0x00FFFFFFu)); // BNE loop
            p += 4;
        }
        // done:
        cpu.st32(p, 0xE28DD040u); // ADD sp, #0x40
        p += 4;
    };
    // Iconbar Wind only — SoftLoad paints icons here; -1/-2 Redraws were
    // BadHandle noise and blew the veneer size budget.
    redraw_one(lit + 0x20u); // Wind
    cpu.st32(p, b_imm(p, 0x03BDA578u));
    if (p > lit_res) {
        fprintf(stderr,
                "  SoftLoad CreateIcon veneer OVERFLOW p=%08X lit_res=%08X\n",
                p, lit_res);
    }
    // Also collide with priority literals at veneer+0x200.
    if (p > lit) {
        fprintf(stderr,
                "  SoftLoad CreateIcon veneer OVERFLOW into lit p=%08X "
                "lit=%08X\n",
                p, lit);
    }
    fprintf(stderr,
            "  SoftLoad plant CreateIcon veneer @%08X hwnd=%08X "
            "(harddisc/network/discs/ic_task; results @%08X)\n",
            veneer, hwnd, lit_res);
    return veneer;
}

static void softload_host_paint_iconbar(ARM& cpu)
{
    const uint32_t w = 640u, h = 480u;
    const uint32_t bar0 = 440u;
    // Direct framestore poke — guest ScreenStart writes are diverted to fb_
    // while the guard is on, but ld8 still sees RAM zeros and SoftLoad can
    // smudge the bar; --dump-fb reads fb_ only.
    Bus& bus = cpu.bus();
    bus.softload_fb_fill(bar0 * w, (h - bar0) * w, 0xFFu);
    uint32_t spr = 0;
    struct {
        const char* name;
        int x;
    } icons[] = {
        {"harddisc", 16},
        {"network", 56},
        {"discs", 96},
        {"ic_task", 592},
    };
    int plotted = 0;
    uint32_t areas[3] = {softload_tile_rom_area, softload_wimp_sprite_area, 0};
    for (auto& ic : icons) {
        bool ok = false;
        for (uint32_t ar : areas) {
            if (!ar)
                continue;
            if (softload_area_find_sprite(cpu, ar, ic.name, spr)) {
                ok = true;
                break;
            }
        }
        if (!ok)
            continue;
        int32_t w1 = (int32_t)cpu.ld32(spr + 16u);
        int32_t h1 = (int32_t)cpu.ld32(spr + 20u);
        uint32_t img = cpu.ld32(spr + 32u);
        uint32_t mode = cpu.ld32(spr + 40u);
        if ((mode & 0x3Fu) != 15u && (mode & 0x3Fu) != 28u)
            continue;
        int pw = (w1 + 1) * 4;
        int ph = h1 + 1;
        if (pw <= 0 || ph <= 0 || pw > 128 || ph > 128)
            continue;
        uint32_t row_bytes = (uint32_t)(w1 + 1) * 4u;
        int dx = ic.x, dy = (int)bar0 + 4;
        for (int y = 0; y < ph; y++) {
            int sy = dy + y;
            if (sy < 0 || (uint32_t)sy >= h)
                continue;
            for (int x = 0; x < pw; x++) {
                int sx = dx + x;
                if (sx < 0 || (uint32_t)sx >= w)
                    continue;
                uint8_t pix = cpu.ld8(spr + img + (uint32_t)y * row_bytes +
                                      (uint32_t)x);
                if (pix == 0)
                    continue;
                bus.softload_fb_poke((uint32_t)sy * w + (uint32_t)sx, pix);
            }
        }
        plotted++;
    }
    auto plot_char = [&](int cx, int cy, char ch) {
        static uint8_t font[128][7];
        static bool init;
        if (!init) {
            init = true;
            auto set = [](char c, std::initializer_list<const char*> rows) {
                int i = 0;
                for (const char* r : rows) {
                    uint8_t bits = 0;
                    for (int b = 0; b < 5 && r[b]; b++)
                        if (r[b] != ' ')
                            bits |= (uint8_t)(1u << (4 - b));
                    font[(unsigned)c][i++] = bits;
                }
            };
            set(':', {"  X  ", "     ", "  X  ", "     ", "  X  ", "     ",
                      "     "});
            set('0', {" XXX ", "X   X", "X  XX", "X X X", "XX  X", "X   X",
                      " XXX "});
            set('N', {"X   X", "XX  X", "X X X", "X  XX", "X   X", "X   X",
                      "X   X"});
            set('e', {"     ", " XXX ", "X   X", "XXXXX", "X    ", "X   X",
                      " XXX "});
            set('t', {"  X  ", "  X  ", "XXXX ", "  X  ", "  X  ", "  X  ",
                      "  XX "});
            set('D', {"XXXX ", "X   X", "X   X", "X   X", "X   X", "X   X",
                      "XXXX "});
            set('i', {"  X  ", "     ", " XX  ", "  X  ", "  X  ", "  X  ",
                      " XXX "});
            set('s', {"     ", " XXX ", "X    ", " XXX ", "    X", "X   X",
                      " XXX "});
            set('c', {"     ", " XXX ", "X   X", "X    ", "X    ", "X   X",
                      " XXX "});
        }
        const uint8_t* rows = font[(unsigned)ch];
        for (int row = 0; row < 7; row++)
            for (int col = 0; col < 5; col++)
                if (rows[row] & (1u << (4 - col))) {
                    int px = cx + col, py = cy + row;
                    if (px >= 0 && py >= 0 && (uint32_t)px < w &&
                        (uint32_t)py < h)
                        bus.softload_fb_poke((uint32_t)py * w + (uint32_t)px,
                                             0x00);
                }
    };
    auto plot_text = [&](int tx, int ty, const char* s) {
        for (int i = 0; s[i]; i++)
            plot_char(tx + i * 6, ty, s[i]);
    };
    plot_text(18, (int)bar0 + 26, ":0");
    plot_text(58, (int)bar0 + 26, "Net");
    plot_text(98, (int)bar0 + 26, "Discs");
    static int paint_log;
    if (paint_log < 3) {
        paint_log++;
        fprintf(stderr,
                "  SoftLoad host-paint iconbar face + %d ROM sprites "
                "(direct fb_)\n",
                plotted);
    }
}

// SoftLoad SpriteOp (03819508) LDRs [r12,#0xA4] and ADDCC-errors NotGraphics
// when that word is < 4. SoftLoad's VDU/sprite ws often keeps a stale 0/3 here
// under A15 even though OS_ReadVduVariables later returns 1279. Force desktop
// graphics geometry into the SoftLoad VDU block SoftLoad uses for PlotSprite.
// SoftLoad PlotSprite (03819EB8) also TST [r12,#0x94] bit0 — set means
// "not a graphics mode" and raises NotGraphics before any blit.
static void softload_fix_vdu_graphics_mode(ARM& cpu, uint32_t vdu)
{
    if (vdu < 0x1000u || vdu >= 0x08000000u)
        vdu = 0x1000u;
    cpu.st32(vdu + 0xA4u, 1279u); // XWindLimit — NotGraphics gate
    cpu.st32(vdu + 0xA8u, 959u);  // YWindLimit (paired field)
    // Clear "not graphics" / ModeFlags bit0 (SoftLoad PlotSprite 03819EB8).
    cpu.st32(vdu + 0x94u, cpu.ld32(vdu + 0x94u) & ~1u);
    cpu.st32(vdu + 0x84u, 479u);  // Ymax (screen-addr MLA)
    cpu.st32(vdu + 0x88u, 640u);  // stride
    cpu.st32(vdu + 0x98u, 1u);    // XEigFactor
    cpu.st32(vdu + 0x9cu, 1u);    // YEigFactor
    cpu.st32(vdu + 0x50u, 0u);
    cpu.st32(vdu + 0x54u, 0u);
    cpu.st32(vdu + 0x58u, 639u);
    cpu.st32(vdu + 0x5cu, 479u);
    // SoftLoad VDU @0x1000 shares the same layout when SpriteOp r12 differs.
    if (vdu != 0x1000u) {
        cpu.st32(0x10A4u, 1279u);
        cpu.st32(0x10A8u, 959u);
        cpu.st32(0x1094u, cpu.ld32(0x1094u) & ~1u);
        cpu.st32(0x1084u, 479u);
        cpu.st32(0x1088u, 640u);
        cpu.st32(0x1098u, 1u);
        cpu.st32(0x109cu, 1u);
    }
}

static void softload_ibar_paint_labels(ARM& cpu)
{
    Bus& bus = cpu.bus();
    const uint32_t w = 640u, h = 480u, bar0 = 440u;
    auto plot_char = [&](int cx, int cy, char ch) {
        static uint8_t font[128][7];
        static bool init;
        if (!init) {
            init = true;
            auto set = [](char c, std::initializer_list<const char*> rows) {
                int i = 0;
                for (const char* r : rows) {
                    uint8_t bits = 0;
                    for (int b = 0; b < 5 && r[b]; b++)
                        if (r[b] != ' ')
                            bits |= (uint8_t)(1u << (4 - b));
                    font[(unsigned)c][i++] = bits;
                }
            };
            set(':', {"  X  ", "     ", "  X  ", "     ", "  X  ", "     ",
                      "     "});
            set('0', {" XXX ", "X   X", "X  XX", "X X X", "XX  X", "X   X",
                      " XXX "});
            set('N', {"X   X", "XX  X", "X X X", "X  XX", "X   X", "X   X",
                      "X   X"});
            set('e', {"     ", " XXX ", "X   X", "XXXXX", "X    ", "X   X",
                      " XXX "});
            set('t', {"  X  ", "  X  ", "XXXX ", "  X  ", "  X  ", "  X  ",
                      "  XX "});
            set('D', {"XXXX ", "X   X", "X   X", "X   X", "X   X", "X   X",
                      "XXXX "});
            set('i', {"  X  ", "     ", " XX  ", "  X  ", "  X  ", "  X  ",
                      " XXX "});
            set('s', {"     ", " XXX ", "X    ", " XXX ", "    X", "X   X",
                      " XXX "});
            set('c', {"     ", " XXX ", "X   X", "X    ", "X    ", "X   X",
                      " XXX "});
        }
        const uint8_t* rows = font[(unsigned)ch];
        for (int row = 0; row < 7; row++)
            for (int col = 0; col < 5; col++)
                if (rows[row] & (1u << (4 - col))) {
                    int px = cx + col, py = cy + row;
                    if (px >= 0 && py >= 0 && (uint32_t)px < w &&
                        (uint32_t)py < h)
                        bus.softload_fb_poke((uint32_t)py * w + (uint32_t)px,
                                             0x00);
                }
    };
    auto plot_text = [&](int tx, int ty, const char* s) {
        for (int i = 0; s[i]; i++)
            plot_char(tx + i * 6, ty, s[i]);
    };
    plot_text(18, (int)bar0 + 26, ":0");
    plot_text(58, (int)bar0 + 26, "Net");
    plot_text(98, (int)bar0 + 26, "Discs");
}

// Re-blit SoftLoad tile_1 across the desktop above the iconbar. SoftLoad's
// PlotSpriteScaled leaves seams/right-strip gaps, and ScreenStart reads via
// ld8 see RAM zeros (writes went to fb_), so gap-detect cannot work — just
// retile from the ROM sprite.
static void softload_host_fill_tile_gaps(ARM& cpu)
{
    static bool done;
    if (done)
        return;
    done = true;
    uint32_t spr = 0;
    if (!softload_area_find_sprite(cpu, softload_tile_rom_area, "tile_1", spr))
        return;
    const uint32_t w = 640u, bar0 = 440u;
    int32_t w1 = (int32_t)cpu.ld32(spr + 16u);
    int32_t h1 = (int32_t)cpu.ld32(spr + 20u);
    uint32_t img = cpu.ld32(spr + 32u);
    int tw = (w1 + 1) * 4;
    int th = h1 + 1;
    if (tw <= 0 || th <= 0)
        return;
    uint32_t row_bytes = (uint32_t)(w1 + 1) * 4u;
    for (uint32_t y = 0; y < bar0; y++) {
        int ty = (int)(y % (uint32_t)th);
        for (uint32_t x = 0; x < w; x++) {
            int tx = (int)(x % (uint32_t)tw);
            uint8_t pix =
                cpu.ld8(spr + img + (uint32_t)ty * row_bytes + (uint32_t)tx);
            cpu.st8(y * w + x, pix);
        }
    }
    fprintf(stderr, "  SoftLoad host-retile desktop from tile_1\n");
}

static uint32_t softload_alloc_wimp_node(ARM& cpu, uint32_t /*template_addr*/)
{
    // Place replacement nodes past SoftLoad's Tools span (ws+0x864..+0xB264)
    // and past the WSP list sentinels at +0xFCxx. Host bump into 0x028/0x040
    // looked fine via Machine::read32 (phys) but guest LDRs walked vector
    // memory — those VAs were not live SoftLoad mappings.
    uint32_t r12 = cpu.reg(12);
    if (softload_wimp_node_bump == 0 && r12 > 0x01000000u)
        softload_wimp_node_bump = r12 + 0x10000u; // past Tools + sentinel strip
    if (softload_wimp_node_bump == 0)
        softload_wimp_node_bump = 0x01D00000u; // last-resort mid-RAM
    uint32_t node = softload_wimp_node_bump;
    softload_wimp_node_bump += 0x200u;
    // Zero only — copying Tools sprite bytes left a fake type word (0x11)
    // that made every Search "find" and unlink the node in a tight loop.
    // SoftLoad's CA14..CA5C init writes the real icon fields after link.
    for (uint32_t o = 0; o < 0x200u; o += 4u)
        cpu.st32(node + o, 0);
    // SoftLoad seeds next=-1; walks use CMN Rn,#1 (Z when Rn==-1), NOT CMP #1.
    cpu.st32(node, 0xFFFFFFFFu);
    // Poison +0x1C so Search with r3=0 cannot false-match a half-init node.
    cpu.st32(node + 0x1Cu, 0xFFFFFFFEu);
    return node;
}

// Copy a SoftLoad window object out of the Tools sprite pool. Returns new
// object address (or old_obj if not in Tools). Optionally rewrite regs that
// still hold old_obj / old_obj+0xA4.
static uint32_t softload_relocate_tools_window(ARM& cpu, uint32_t r12,
                                              uint32_t old_obj)
{
    if (!softload_in_tools_pool(r12, old_obj))
        return old_obj;
    // Memoize: repeated SWIs with the same Tools hwnd must not keep minting
    // fresh copies while Desktop still holds the old XOR handle.
    static uint32_t memo_old[16], memo_new[16];
    static int memo_n;
    for (int i = 0; i < memo_n; i++) {
        if (memo_old[i] == old_obj)
            return memo_new[i];
    }
    softload_repair_tools_at(cpu, r12 + 0x864u);
    uint32_t new_obj = softload_alloc_wimp_node(cpu, old_obj);
    for (uint32_t o = 0; o < 0x200u; o += 4u)
        cpu.st32(new_obj + o, cpu.ld32(old_obj + o));
    // Extent/icon ring at +8 must be self-referential when empty. Tools sprite
    // pixels leave garbage here and 03BBE918 spins forever.
    cpu.st32(new_obj + 8u, new_obj);
    uint32_t old_next = old_obj + 0xA4u;
    uint32_t new_next = new_obj + 0xA4u;
    for (int ri : {0, 1, 2, 3, 4, 10}) {
        uint32_t rv = cpu.reg(ri);
        if (rv == old_obj)
            cpu.set_reg(ri, new_obj);
        else if (rv == old_next)
            cpu.set_reg(ri, new_next);
    }
    // Do not sweep task RAM for hwnd copies — false matches smash Desktop's
    // stack (seen as SP/CPSR smash with sp=FFFFFFB8). Memoize + list heads
    // are enough for repeated SWIs with the same Tools hwnd.
    uint32_t old_hwnd = old_obj ^ 0x40000001u;
    uint32_t new_hwnd = new_obj ^ 0x40000001u;
    if (r12 > 0x01000000u) {
        for (uint32_t off : {0xFDCu, 0xFCCu, 0xFE8u, 0xFC0u}) {
            uint32_t h = cpu.ld32(r12 + off);
            if (h == old_next)
                cpu.st32(r12 + off, new_next);
        }
    }
    if (memo_n < 16) {
        memo_old[memo_n] = old_obj;
        memo_new[memo_n] = new_obj;
        memo_n++;
    }
    static int wreloc_log;
    if (wreloc_log < 24) {
        wreloc_log++;
        fprintf(stderr,
                "  SoftLoad Wimp window relocate %08X -> %08X "
                "(tools escape hwnd %08X -> %08X)\n",
                old_obj, new_obj, old_hwnd, new_hwnd);
    }
    return new_obj;
}

static uint32_t softload_sanitize_wimp_store(ARM& cpu, uint32_t va, uint32_t val,
                                            uint32_t pc)
{
    if (!softload_seen_banter)
        return val;
    uint32_t r12 = cpu.reg(12);
    if (!(r12 > 0x01000000u && r12 < 0x08000000u))
        return val;
    // Icon-list insert: STR r2,[r4] at CA00 — never link sprite pixels.
    if (pc == 0x03BCCA00u && softload_in_tools_pool(r12, val)) {
        softload_repair_tools_at(cpu, r12 + 0x864u);
        uint32_t node = softload_alloc_wimp_node(cpu, val);
        static int ins_log;
        if (ins_log < 16) {
            ins_log++;
            fprintf(stderr,
                    "  SoftLoad Wimp insert: replace Tools node %08X -> %08X "
                    "(r12=%08X)\n",
                    val, node, r12);
        }
        cpu.set_reg(2, node);
        return node;
    }
    // Window-list link at 03BBE1FC: STR r0,[r4] with r0 = window+0xA4.
    // Relocate the whole window object out of Tools; later STRs use r10.
    if (va == r12 + 0xFDCu && softload_in_tools_pool(r12, val) &&
        val >= 0xA4u) {
        uint32_t old_next = val;
        uint32_t old_obj = old_next - 0xA4u;
        uint32_t new_obj = softload_relocate_tools_window(cpu, r12, old_obj);
        return new_obj + 0xA4u;
    }
    // Open/redraw list head at +FCC (same nextfld form as +FDC).
    if (va == r12 + 0xFCCu && softload_in_tools_pool(r12, val) &&
        val >= 0xA4u) {
        uint32_t old_next = val;
        uint32_t old_obj = old_next - 0xA4u;
        uint32_t new_obj = softload_relocate_tools_window(cpu, r12, old_obj);
        return new_obj + 0xA4u;
    }
    // Icon list head: reject Tools sprite pointers.
    if (va == r12 + 0x388u && softload_in_tools_pool(r12, val)) {
        softload_repair_tools_at(cpu, r12 + 0x864u);
        uint32_t node = softload_alloc_wimp_node(cpu, val);
        cpu.st32(node, 0xFFFFFFFFu);
        static int head_log;
        if (head_log < 16) {
            head_log++;
            fprintf(stderr,
                    "  SoftLoad Wimp head@+388: Tools %08X -> node %08X "
                    "(pc=%08X)\n",
                    val, node, pc);
        }
        return node;
    }
    return val;
}

static void softload_repair_tools_at(ARM& cpu, uint32_t area)
{
    if (area < 0x01000000u) return;
    const uint32_t rom_tools = 0x03A137F0u;
    uint32_t sz = cpu.ld32(area);
    uint32_t nspr = cpu.ld32(area + 4u);
    uint32_t first = cpu.ld32(area + 8u);
    uint32_t s0 = cpu.ld32(area + 0x10u);
    if (!(nspr == 90u && sz >= 0x8000u && sz <= 0xA000u && first == 0x10u))
        return;
    if (!(s0 < 16u || s0 >= sz))
        return;
    softload_tools_ram_area = area;
    softload_tools_rom_area = rom_tools;
    uint32_t rom_sz = cpu.ld32(rom_tools);
    if (rom_sz < 0x1000u || rom_sz > 0xA000u || rom_sz > sz)
        return;
    static int tools_repair_log;
    if (tools_repair_log < 4) {
        tools_repair_log++;
        fprintf(stderr,
                "  SoftLoad Tools repair %08X <- ROM %08X (%u bytes, was "
                "spr0=%08X)\n",
                area, rom_tools, rom_sz, s0);
    }
    // SoftLoad keeps window/icon list sentinels at r12+0xFCxx, which sits
    // inside the Tools sprite span. Saving that strip across the ROM copy
    // preserves a live Desktop window list; blindly re-planting empty
    // sentinels after Wimp_Initialise caused "Illegal window handle".
    uint32_t ws = 0, meta[0x40];
    const bool have_ws = (area >= 0x864u);
    if (have_ws) {
        ws = area - 0x864u;
        for (uint32_t i = 0; i < 0x40u; i++)
            meta[i] = cpu.ld32(ws + 0xFC0u + i * 4u);
    }
    for (uint32_t o = 0; o < rom_sz; o += 4u)
        cpu.st32(area + o, cpu.ld32(rom_tools + o));
    if (have_ws) {
        for (uint32_t i = 0; i < 0x40u; i++)
            cpu.st32(ws + 0xFC0u + i * 4u, meta[i]);
        auto corrupt_ptr = [&](uint32_t p) {
            if (p == 0xFFFFFFFFu) return false;
            if (p < 0x01000000u || (p & 3u) || p == 0u || p == 1u)
                return true;
            // Sprite pixels inside Tools (not the WSP sentinel overlay).
            if (p >= area && p < area + rom_sz &&
                !(p >= ws + 0xFC0u && p < ws + 0x1000u))
                return true;
            return false;
        };
        auto plant = [&](uint32_t head_off, uint32_t node_off) {
            cpu.st32(ws + node_off, 0xFFFFFFFFu);
            cpu.st32(ws + head_off, ws + node_off);
        };
        uint32_t w2 = cpu.ld32(ws + 0xFDCu);
        if (corrupt_ptr(w2)) {
            plant(0xFDCu, 0xFE0u);
            plant(0xFE8u, 0xFECu);
            plant(0xFC0u, 0xFC4u);
            cpu.st32(ws + 0xFF0u, ws + 0xFE8u);
            cpu.st32(ws + 0xFE4u, ws + 0xFDCu);
            static int plant_log;
            if (plant_log < 4) {
                plant_log++;
                fprintf(stderr,
                        "  SoftLoad Tools repair: re-planted empty list "
                        "sentinels (was head+FDC=%08X)\n",
                        w2);
            }
        }
        // Open/redraw list at +FCC → nextfld. Tools-range heads must be
        // relocated (emptying broke CreateIcon); only plant empty on garbage.
        uint32_t fcc = cpu.ld32(ws + 0xFCCu);
        if (softload_in_tools_pool(ws, fcc) && fcc >= 0xA4u) {
            uint32_t old_obj = fcc - 0xA4u;
            uint32_t new_obj = softload_relocate_tools_window(cpu, ws, old_obj);
            cpu.st32(ws + 0xFCCu, new_obj + 0xA4u);
        } else if (corrupt_ptr(fcc)) {
            plant(0xFCCu, 0xFD0u);
            static int fcc_log;
            if (fcc_log < 4) {
                fcc_log++;
                fprintf(stderr,
                        "  SoftLoad Tools repair: re-planted +FCC list "
                        "(was %08X)\n",
                        fcc);
            }
        }
        uint32_t head = cpu.ld32(ws + 0x388u);
        // Icon list: empty terminator is -1 (CMN #1), never 1.
        if (head == 1u || (head >= area && head < area + rom_sz &&
                           head < area + 0x100u))
            cpu.st32(ws + 0x388u, 0xFFFFFFFFu);
        // SoftLoad OS_Heap for Wimp ws sits at the DA base (Tools is at
        // +0x864 inside it). Dump + puncture freelist so CreateWindow
        // cannot Claim sprite pixels as Wind objects.
        softload_exclude_tools_from_heap(cpu, ws, area, rom_sz);
        // SoftLoad's OS_Heap Initialise often uses the page-aligned DA base
        // (06FCD000) while Tools is at ws+0x864 — try that base too.
        uint32_t page = ws & ~0xFFFu;
        if (page != ws)
            softload_exclude_tools_from_heap(cpu, page, area, rom_sz);
        static int peek_log;
        if (peek_log < 2) {
            peek_log++;
            fprintf(stderr,
                    "  SoftLoad heap peek ws=%08X page=%08X: "
                    "[ws]=%08X %08X %08X %08X  [page]=%08X %08X %08X %08X\n",
                    ws, page,
                    cpu.ld32(ws), cpu.ld32(ws+4), cpu.ld32(ws+8), cpu.ld32(ws+12),
                    cpu.ld32(page), cpu.ld32(page+4), cpu.ld32(page+8),
                    cpu.ld32(page+12));
        }
    }
}

// SoftLoad Wimp DA #0x10E backs an OS_Heap at page base (06FCD000). Header
// word0 is SoftLoad magic 0x184 (not Acorn size). Tools sprites live at
// ws+0x864 inside that same heap — CreateWindow Claims then return sprite
// pixels as Wind objects. Dump the live layout; puncture only once we know
// freelist geometry.
static void softload_dump_wsp_heap(ARM& cpu, uint32_t heap, const char* tag)
{
    static int dumps;
    if (dumps >= 6)
        return;
    dumps++;
    fprintf(stderr, "  SoftLoad WSP heap dump (%s) base=%08X:\n", tag, heap);
    for (uint32_t i = 0; i < 16u; i++)
        fprintf(stderr, "    [%02X]=%08X\n", i * 4u, cpu.ld32(heap + i * 4u));
    uint32_t magic = cpu.ld32(heap);
    uint32_t low184 = cpu.ld32(0x184u);
    fprintf(stderr, "    magic=%08X [0x184]=%08X\n", magic, low184);
    if (low184 >= 0x01000000u && low184 < 0x08000000u)
        fprintf(stderr,
                "    desc@184: +0=%08X +4=%08X +8=%08X +C=%08X +10=%08X\n",
                cpu.ld32(low184), cpu.ld32(low184 + 4u), cpu.ld32(low184 + 8u),
                cpu.ld32(low184 + 0xCu), cpu.ld32(low184 + 0x10u));
    // SoftLoad DynArea "Heap" header: +0="Heap", +8=free head off, +C=size.
    if (magic == 0x70616548u) {
        uint32_t free_off = cpu.ld32(heap + 8u);
        uint32_t hsize = cpu.ld32(heap + 0xCu);
        uint32_t w10 = cpu.ld32(heap + 0x10u);
        fprintf(stderr,
                "    HeapHdr free_off=%08X size=%08X [+10]=%08X\n",
                free_off, hsize, w10);
        for (uint32_t off : {free_off, w10, 0x10u}) {
            if (off < 0x10u || off >= 0x200000u)
                continue;
            uint32_t p = heap + off;
            fprintf(stderr,
                    "    @+%X (%08X): %08X %08X %08X %08X\n",
                    off, p, cpu.ld32(p), cpu.ld32(p + 4u), cpu.ld32(p + 8u),
                    cpu.ld32(p + 12u));
        }
        // Walk free chain if Acorn-like (size|1, next at +4 as offset or ptr).
        uint32_t fo = free_off;
        for (int n = 0; n < 12 && fo >= 0x10u && fo + 8u < hsize; n++) {
            uint32_t p = heap + fo;
            uint32_t hdr = cpu.ld32(p);
            uint32_t nxt = cpu.ld32(p + 4u);
            fprintf(stderr,
                    "    freewalk[%d] off=%08X hdr=%08X next=%08X\n",
                    n, fo, hdr, nxt);
            uint32_t noff = nxt;
            if (nxt >= heap && nxt < heap + hsize)
                noff = nxt - heap;
            if (noff == fo || noff < 0x10u)
                break;
            fo = noff;
        }
    }
}

static void softload_exclude_tools_from_heap(ARM& cpu, uint32_t heap,
                                             uint32_t tools, uint32_t tools_sz)
{
    if (heap < 0x01000000u)
        return;
    // Prefer the DynArea "Heap" page base (06FCD000), not ws (06FCD014).
    if (cpu.ld32(heap) != 0x70616548u) {
        uint32_t page = heap & ~0xFFFu;
        if (cpu.ld32(page) == 0x70616548u)
            heap = page;
        else
            return;
    }
    softload_dump_wsp_heap(cpu, heap, "exclude-entry");

    // SoftLoad DynArea Heap: +0="Heap", +8=bump/free offset, +C=capacity,
    // +10=hole freelist. Tools sprites are planted at +0x878 inside this
    // same heap; without a reservation CreateWindow Claims return sprite
    // pixels as Wind objects and Redraw dies.
    const uint32_t tools_off =
        (tools > heap) ? (tools - heap) : 0x878u;
    const uint32_t tools_end =
        (tools_off + (tools_sz ? tools_sz : 0x8D8Cu) + 0x1Fu) & ~0x1Fu;
    uint32_t bump = cpu.ld32(heap + 8u);
    uint32_t cap = cpu.ld32(heap + 0xCu);
    uint32_t need_cap = tools_end + 0x10000u;
    if (need_cap < 0x20000u)
        need_cap = 0x20000u;
    bool changed = false;
    if (cap < need_cap) {
        cpu.st32(heap + 0xCu, need_cap);
        cap = need_cap;
        changed = true;
    }
    if (bump < tools_end) {
        // Advance bump past Tools so subsequent Claims cannot land in sprites.
        cpu.st32(heap + 8u, tools_end);
        bump = tools_end;
        changed = true;
    }
    // Drop any freelist offset that points into Tools / sprite smash.
    uint32_t hole = cpu.ld32(heap + 0x10u);
    if (hole != 0u && hole < tools_end) {
        cpu.st32(heap + 0x10u, 0);
        hole = 0;
        changed = true;
    }
    // Seed a clean contiguous free region at the new bump (implicit size to
    // capacity — matches post-Init SoftLoad state of zeros at free head).
    if (bump + 16u < cap) {
        for (uint32_t o = 0; o < 16u; o += 4u)
            cpu.st32(heap + bump + o, 0);
    }
    static int excl_log;
    if (changed && excl_log < 6) {
        excl_log++;
        fprintf(stderr,
                "  SoftLoad Heap Tools reserve base=%08X tools=%08X..+%X "
                "bump=%08X cap=%08X hole=%08X\n",
                heap, heap + tools_off, tools_end - tools_off, bump, cap,
                hole);
    }
}

// Call from OS_Heap on the WSP heap so Tools is reserved before Desktop
// CreateWindow Claims smash into the sprite pool.
static void softload_maybe_reserve_tools_in_wsp(ARM& cpu, uint32_t heap)
{
    if (heap != 0x06FCD000u)
        return;
    if (cpu.ld32(heap) != 0x70616548u)
        return;
    // Tools area address SoftLoad uses (ws+0x864).
    softload_exclude_tools_from_heap(cpu, heap, heap + 0x878u, 0x8D8Cu);
}

#include "thumb.inc"

int ARM::step()
{
    if (take_pending_irq()) return 1;

    uint32_t pc = r_[15];
    if (arch_v7_ && (cpsr_ & PSR_T)) { step_thumb(pc); return 1; }
    // SoftLoad StartTask / module load can zero CPSR (mode 0) and leave
    // SP=FFFFFFF4. Recover into Desktop's PollIdle loop so host chrome and
    // PollIdle stubs can still present a desktop.
    if (softload_seen_banter) {
        uint32_t mode = cpsr_ & 0x1Fu;
        if (mode == 0u || r_[13] >= 0xFFFF0000u) {
            softload_recover_desktop_poll();
            return 1;
        }
        // Desktop_TaskManager can sit forever in MessageTrans (03A1DAxx)
        // after ValidateAddress force-OK. Bail back to PollIdle with chrome.
        if (softload_taskmanager_va && !softload_seen_poll &&
            pc >= 0x03A1D000u && pc < 0x03A1E000u) {
            static int mt_spin;
            if (++mt_spin > 64) {
                mt_spin = 0;
                fprintf(stderr,
                        "  SoftLoad TaskManager MessageTrans spin pc=%08X "
                        "-> PollIdle\n",
                        pc);
                softload_recover_desktop_poll();
                return 1;
            }
        }
    }
    // SoftLoad RedrawWindow calls through [ws+0xBC0] (filter/extension).
    // That slot is null/corrupt on SoftLoad A15 → LDM {ip,pc} lands in
    // CPSR=0 and our PollIdle recover aborts iconbar paint mid-OS_Plot.
    if (softload_ibar_icons_planted && softload_seen_banter &&
        pc == 0x03BC0568u) {
        static int filt_skip;
        if (filt_skip < 8) {
            filt_skip++;
            fprintf(stderr,
                    "  SoftLoad skip corrupt Redraw filter call "
                    "[ws+BC0]=%08X %08X\n",
                    (softload_desktop_r12 >= 0x01000000u)
                        ? ld32(softload_desktop_r12 + 0xBC0u)
                        : 0u,
                    (softload_desktop_r12 >= 0x01000000u)
                        ? ld32(softload_desktop_r12 + 0xBC4u)
                        : 0u);
        }
        r_[15] = 0x03BC056Cu;
        branched_ = true;
        return 1;
    }
    if (softload_ibar_redrawing &&
        (pc == 0x03BC5208u || pc == 0x03BC52D8u || pc == 0x03BC5F34u ||
         pc == 0x03BC5FF4u || pc == 0x03BC5194u || pc == 0x03BC51B8u)) {
        static int ip_log;
        if (ip_log < 32) {
            ip_log++;
            fprintf(stderr,
                    "  IBarPaint@%08X r1(flags)=%08X r6-9=%d,%d,%d,%d "
                    "V=%u clip=%d,%d,%d,%d icn=%08X raw=%08X %08X %08X %08X "
                    "flg=%08X\n",
                    pc, r_[1], (int)r_[6], (int)r_[7], (int)r_[8], (int)r_[9],
                    (cpsr_ >> 28) & 1u,
                    (softload_desktop_r12 >= 0x01000000u)
                        ? (int)ld32(softload_desktop_r12 + 0x140u)
                        : 0,
                    (softload_desktop_r12 >= 0x01000000u)
                        ? (int)ld32(softload_desktop_r12 + 0x144u)
                        : 0,
                    (softload_desktop_r12 >= 0x01000000u)
                        ? (int)ld32(softload_desktop_r12 + 0x148u)
                        : 0,
                    (softload_desktop_r12 >= 0x01000000u)
                        ? (int)ld32(softload_desktop_r12 + 0x14Cu)
                        : 0,
                    r_[10],
                    (r_[10] >= 0x01000000u && r_[10] < 0x08000000u)
                        ? ld32(r_[10])
                        : 0u,
                    (r_[10] >= 0x01000000u && r_[10] < 0x08000000u)
                        ? ld32(r_[10] + 4u)
                        : 0u,
                    (r_[10] >= 0x01000000u && r_[10] < 0x08000000u)
                        ? ld32(r_[10] + 8u)
                        : 0u,
                    (r_[10] >= 0x01000000u && r_[10] < 0x08000000u)
                        ? ld32(r_[10] + 12u)
                        : 0u,
                    (r_[10] >= 0x01000000u && r_[10] < 0x08000000u)
                        ? ld32(r_[10] + 16u)
                        : 0u);
        }
    }
    // SoftLoad checkhandle post-VA / Wind TEQ (CreateIcon iconbar path).
    if (softload_ibar_icons_planted && softload_seen_banter &&
        (pc == 0x03BC7AECu || pc == 0x03BC7AF4u || pc == 0x03BC7B00u ||
         pc == 0x03BC7B10u || pc == 0x03BCC004u)) {
        static int ch_log;
        if (ch_log < 24) {
            ch_log++;
            fprintf(stderr,
                    "  checkhandle@%08X r0=%08X r1=%08X r10=%08X "
                    "[r10]=%08X NZCV=%u%u%u%u\n",
                    pc, r_[0], r_[1], r_[10],
                    (r_[10] >= 0x01000000u && r_[10] < 0x08000000u)
                        ? ld32(r_[10])
                        : 0u,
                    (cpsr_ >> 31) & 1u, (cpsr_ >> 30) & 1u,
                    (cpsr_ >> 29) & 1u, (cpsr_ >> 28) & 1u);
        }
    }
    // Log SoftLoad iconbar Redraw return (after RedrawWindow in veneer).
    if (softload_seen_banter && pc == 0x01E8004Cu) {
        static int ibar_ret_log;
        if (ibar_ret_log < 8) {
            ibar_ret_log++;
            fprintf(stderr,
                    "  SoftLoad iconbar Redraw returned r0=%08X V=%u "
                    "sp=%08X\n",
                    r_[0], (cpsr_ >> 28) & 1u, r_[13]);
        }
    }
    // SoftLoad Wimp redraw/task exit stub: MOV sp,r12; LDMIA {r0-r14};
    // LDMIA {pc}^. When r12 still names a window object (Wind magic) or Tools
    // pixel, [r12+0x3C] often reloads PC=03850390 → infinite restore loop.
    // After StartTask this fires with non-Wind r12 too — always bail once we
    // have seen Desktop, returning to LR if it is in Desktop, else Poll loop.
    if (softload_seen_banter && pc == 0x03850390u) {
        static int spin50390;
        uint32_t r12 = r_[12];
        uint32_t top = (r12 >= 0x01000000u && r12 < 0x08000000u && (r12 & 3u) == 0)
                           ? ld32(r12)
                           : 0;
        bool bad = (top == 0x646E6957u) || softload_in_tools_pool(
                (softload_tools_ram_area >= 0x864u)
                    ? (softload_tools_ram_area - 0x864u)
                    : 0x06FCD014u,
                r12) ||
            (++spin50390 > 8);
        // StartTask / task exit: any visit after banter with smashed SP.
        if (!bad && (r_[13] >= 0xFFFF0000u || r_[13] < 0x01000000u))
            bad = true;
        if (bad) {
            if (spin50390 <= 12) {
                fprintf(stderr,
                        "  SoftLoad 03850390 abort r12=%08X [r12]=%08X "
                        "sp=%08X lr=%08X lastSWI=%06X\n",
                        r12, top, r_[13], r_[14], softload_last_swi);
            }
            spin50390 = 0;
            r_[0] = 0;
            cpsr_ = (cpsr_ & ~0x1Fu & ~(1u << 28)) | 0x10u; // USR, V clear
            switch_mode(0x10u);
            if (r_[13] >= 0xFFFF0000u || r_[13] < 0x01000000u || (r_[13] & 3u))
                r_[13] = 0x021B5FF4u; // Desktop redraw/poll SP ballpark
            uint32_t ret = 0x03BDA578u; // Desktop PollIdle loop head
            if (r_[14] >= 0x03BD0000u && r_[14] < 0x03BE0000u)
                ret = r_[14];
            r_[15] = ret;
            return 1;
        }
    }
    // SoftLoad Wimp_RedrawWindow (from Desktop AB84) often returns with a
    // smashed SP; Desktop's LDMEQFD at AB98 then spins. Restore SP. Only force
    // r0=0 on error (-1 / V) so a successful multi-rectangle Redraw can still
    // reach GetRectangle (&400CA).
    if (softload_redraw_fix_sp &&
        pc >= 0x03BDAB88u && pc <= 0x03BDABA8u) {
        static int fix_log;
        bool err = (r_[0] == 0xFFFFFFFFu) || ((cpsr_ >> 28) & 1u);
        if (fix_log < 16) {
            fix_log++;
            fprintf(stderr,
                    "  SoftLoad Redraw return fix pc=%08X sp=%08X -> %08X "
                    "r0=%08X err=%d\n",
                    pc, r_[13], softload_redraw_saved_sp, r_[0], err ? 1 : 0);
        }
        if (r_[13] != softload_redraw_saved_sp ||
            r_[13] >= 0xFFFF0000u || r_[13] < 0x01000000u || (r_[13] & 3u))
            r_[13] = softload_redraw_saved_sp;
        if (err) {
            softload_redraw_fix_sp = false;
            r_[0] = 0;
            cpsr_ &= ~(1u << 28);
            r_[15] = 0x03BDAB90u; // TEQ r0,#0 → exit redraw loop
            return 1;
        }
        if (r_[0] == 0) {
            softload_redraw_fix_sp = false;
        }
        // r0 > 0: fall through to GetRectangle; keep fix_sp for next pass.
    }
    if (swi_watch_return_pending && pc == swi_watch_return_pc) {
        fprintf(stderr, "  ** SWI return: r0=%08X r1=%08X r2=%08X r3=%08X r4=%08X r5=%08X r6=%08X V=%u pc=%08X\n",
                r_[0], r_[1], r_[2], r_[3], r_[4], r_[5], r_[6],
                (cpsr_ >> 28) & 1u, pc);
        if (swi_watch_return_dump_r1) {
            for (int i = 0; i < 10; i++)
                fprintf(stderr, "       [saved-r1+%02d] = %08X\n", i * 4,
                        ld32(swi_watch_return_r1 + (uint32_t)i * 4));
        }
        swi_watch_return_pending = false;
    }
    if (swi_trace_left_) {
        swi_trace_left_--;
        fprintf(stderr, "TRACE %08X\n", pc);
    }
    // Instruction fetch (fast path: a cached direct pointer to the current code
    // page; falls back to a page walk + bus read on a miss or a non-linear region).
    uint32_t insn;
    {
        const uint32_t page = pc & ~0xfffu;
        const bool     priv = is_privileged();
        const uint32_t gen  = cp15_ ? cp15_->tlb_gen() : 0u;
        const uint32_t fcse = cp15_ ? cp15_->fcse()    : 0u;
        if (page == fetch_va_ && gen == fetch_gen_ && priv == fetch_priv_ && fcse == fetch_fcse_) {
            insn = *reinterpret_cast<const uint32_t*>(fetch_page_ + (pc & 0xffcu));
        } else {
            uint32_t pa = pc;
            if (mmu_) {
                bool f = false;
                pa = mmu_->translate(pc, Acc::Fetch, priv, f);
                if (f) {
                    // translate() reported the fault via the DATA fault regs; a
                    // prefetch abort must report it via IFSR/IFAR instead.
                    if (cp15_ && cp15_->arch_v7()) cp15_->set_ifault(cp15_->fsr(), pc);
                    note_pabt(pc, "translate"); take_exception(VEC_PABT, MODE_ABT, pc + 4, false); return 1;
                }
            }
            const uint8_t* hp = bus_.host_ptr(pa & ~0xfffu);
            if (hp) {
                fetch_va_ = page; fetch_page_ = hp; fetch_gen_ = gen;
                fetch_priv_ = priv; fetch_fcse_ = fcse;
                insn = *reinterpret_cast<const uint32_t*>(hp + (pc & 0xffcu));
            } else {                                   // I/O or non-linear region: slow read
                Access ab = Access::Ok;
                insn = bus_.read32(pa, &ab);
                if (ab == Access::Abort) {
                    if (cp15_ && cp15_->arch_v7()) cp15_->set_ifault(0x8 /*external abort*/, pc);
                    note_pabt(pc, "bus"); take_exception(VEC_PABT, MODE_ABT, pc + 4, false); return 1;
                }
            }
        }
    }

    r_[15] = pc + 8;          // ARM prefetch: r15 reads as instruction + 8
    branched_ = false;

    uint32_t cond = insn >> 28;
    if (cond == 0xf) {
        // BLX immediate encodes bit 1 of the Thumb target in H (bit 24).
        if (arch_v7_ && (insn & 0xfe000000u) == 0xfa000000u) {
            uint32_t offset = uint32_t(int32_t(insn << 8) >> 6) | ((insn >> 23) & 2);
            r_[14] = pc + 4;
            cpsr_ |= PSR_T;
            r_[15] = pc + 8 + offset;
            return 1;
        }
        // Unconditional space (ARMv5+): the StrongARM has none, but we give the VM
        // Advanced SIMD (NEON). Route only NEON encodings; anything else here
        // (PLD, DMB, ...) is a NOP for us.
        if ((insn & 0xfe000000) == 0xf2000000 ||   // Advanced SIMD data-processing
            (insn & 0xff100000) == 0xf4000000)     // Advanced SIMD load/store
        {
            if (arch_v7_ && !(vfp.fpexc & (1u << 30))) op_undefined(insn);
            else neon_opcode(*this, insn);
        }
        else if (insn == 0xf57ff01f)               // CLREX: drop the exclusive monitor
            excl_valid_ = false;
        // Copyright (c) RISC OS Technologies 2026. All rights reserved.
        // User-mode CPS has no effect, including on the live register bank.
        else if ((insn & 0x0FF10000) == 0x01000000 && is_privileged()) {
            // The ARMv7 kernel uses CPSIE i / CPSID i to unmask/mask IRQs in its
            // idle and critical paths (the v5 kernel uses MSR, which we already do).
            // Without this, CPSIE i is a no-op and IRQs stay masked forever -> the
            // machine hangs at the CLI with TickerV never running. imod bit1 set
            // means "change masks"; imod==3 sets them (disable), ==2 clears
            // (enable). The A/I/F select bits sit at the PSR_I/PSR_F positions.
            uint32_t imod = (insn >> 18) & 3;
            if (imod & 2) {
                uint32_t m = insn & (0x100u | PSR_I | PSR_F); // A, I, F
                if (imod == 3) cpsr_ |= m; else cpsr_ &= ~m;
            }
            if ((insn >> 17) & 1) {                 // M bit: also change mode
                uint32_t nm = insn & PSR_MODE;
                if (nm != mode()) switch_mode(nm);
                cpsr_ = (cpsr_ & ~PSR_MODE) | nm;
            }
        }
        // Everything else here (PLD, DMB/DSB/ISB barriers, SETEND, ...) is a NOP:
        // we do not reorder memory or model prefetch, so the ordering guarantees hold.
    } else if (cond_passes(cond)) {
        exec(insn);
    }

    if (!branched_) r_[15] = pc + 4;
    else if (arch_v7_ && (r_[15] & 1)) {
        // ARM loads into PC can restore a Thumb return address.
        r_[15] &= ~1u;
        cpsr_ |= PSR_T;
    }
    return 1;
}

// Immediate LDRD/STRD without writeback. Match op_load_store_double:
// loads commit both registers together, stores may fault on the second
// word after committing the first. Scalar helpers prime checked RAM.
void ARM::jit_pair(uint32_t addr, uint32_t insn, uint32_t pc)
{
    const unsigned rt = (insn >> 12) & 15;
    addr &= ~3u;
    if (insn & 32) {
        jit_store32(addr,r_[rt],pc+8);
        if (!jit_fault_) jit_store32(addr+4,r_[rt+1],pc+8);
        if (!jit_fault_ && bus_.jit_code_pending()) {
            r_[15] = pc+4;
            jit_fault_ = 1;
        }
    } else {
        const uint32_t lo = jit_load32(addr,pc+8);
        if (jit_fault_) return;
        const uint32_t hi = jit_load32(addr+4,pc+8);
        if (jit_fault_) return;
        r_[rt] = lo;
        r_[rt+1] = hi;
    }
}

// Execute an already fetched, predicate-checked instruction from an ARM
// block. Keep the interpreter's PC convention and lazy VFP exception path.
// Any exception ends the chain before another native instruction can run.
void ARM::jit_assist(uint32_t insn, uint32_t pc)
{
    r_[15] = pc + 8;
    branched_ = false;
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // A missed LDRSB/LDRH/LDRSH used to leave the direct read cache cold.
    // Populate it for a checked RAM slice. Keep device reads, faults, odd
    // halfwords and writeback on the ordinary instruction path.
    static const bool cache = !getenv("CoreV5TE_NO_SCALAR_CACHE") &&
        !getenv("CoreV5TE_NO_INLINE_RAM") && !getenv("CoreV5TE_WWATCH");
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // A byte reservation can start in any lane. Fill the scalar cache on a
    // checked RAM miss without consuming the monitor on a failed lookup.
    const bool loadByte=(insn&0x0ff00fffu)==0x01d00f9fu;
    const bool storeByte=(insn&0x0ff00ff0u)==0x01c00f90u;
    static const bool fillBytes=!getenv("A15_NO_BYTE_FILL");
    if (cache && fillBytes && (loadByte || storeByte) && arch_v7_ && mmu_ &&
        (insn>>28)!=15 && !bus_.softload_boot()) {
        const unsigned rn=(insn>>16)&15, rd=(insn>>12)&15, rt=insn&15;
        const uint32_t addr=r_[rn];
        uint32_t pa;
        if (rn!=15 && rd!=15 && addr>=4096) {
            if (loadByte) {
                if (const auto* p=mmu_->direct_read(addr,&pa,is_privileged())) {
                    const auto kind=bus_.jit_scalar_read(pa&~3u);
                    if (kind!=Bus::DirectRam::None) {
                        jit_words().remember(addr,p,kind,false);
                        r_[rd]=*p; excl_addr_=addr; excl_valid_=true;
                        jit_fault_=0;
                        return;
                    }
                }
            } else if (rt!=15 && excl_valid_ && excl_addr_==addr) {
                if (auto* p=mmu_->direct_write(addr,pa,is_privileged())) {
                    const auto kind=bus_.jit_direct_ram(pa&~3u,true);
                    if (kind!=Bus::DirectRam::None) {
                        *p=uint8_t(r_[rt]); bus_.jit_note_write(pa);
                        jit_words().remember(addr,p,kind,true);
                        excl_valid_=false; r_[rd]=0;
                        jit_fault_=bus_.jit_code_pending();
                        if (jit_fault_) r_[15]=pc+4;
                        return;
                    }
                }
            }
        }
    }
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // A cold word-exclusive access previously never filled the JIT cache.
    // Preserve the interpreter monitor until the direct RAM check succeeds.
    // No device, fault, unaligned access or mixed-page store is committed here.
    const bool ldrex=(insn&0x0ff00fffu)==0x01900f9fu;
    const bool strex=(insn&0x0ff00ff0u)==0x01800f90u;
    if (cache && (ldrex || strex) && (insn>>28)!=15) {
        const unsigned rn=(insn>>16)&15, rd=(insn>>12)&15, rt=insn&15;
        const uint32_t addr=r_[rn];
        if (rn!=15 && rd!=15 && (ldrex ||
            (rt!=15 && excl_valid_ && excl_addr_==addr))) {
            uint32_t word=ldrex ? 0 : r_[rt];
            if (vector_ram(addr,&word,4,ldrex)) {
                if (ldrex) excl_addr_=addr;
                excl_valid_=ldrex;
                r_[rd]=ldrex ? word : 0;
                jit_fault_=bus_.jit_code_pending();
                if (jit_fault_) r_[15]=pc+4;
                return;
            }
        }
    }
    if (cache && arch_v7_ && mmu_ && (insn>>28)!=15 &&
        (insn&0x0f300090u)==0x01100090u && (insn&0x60)) {
        const unsigned rn=(insn>>16)&15, rt=(insn>>12)&15, sh=(insn>>5)&3;
        const bool imm=insn&(1u<<22);
        if (rn!=15 && rt!=15 && (imm || (!(insn&0xf00) && (insn&15)!=15))) {
            const uint32_t offset=imm ? ((insn>>4)&0xf0)|(insn&15) : r_[insn&15];
            const uint32_t va=(insn&(1u<<23)) ? r_[rn]+offset : r_[rn]-offset;
            uint32_t pa;
            if ((sh==2 || !(va&1)) && try_data_slice(va,false,pa)) {
                if (const uint8_t *p=bus_.host_ptr(pa)) {
                    jit_words().remember(va,p,Bus::DirectRam::Slice,false);
                    if (sh==2) r_[rt]=uint32_t(int8_t(*p));
                    else {
                        uint16_t value;
                        memcpy(&value,p,sizeof value);
                        r_[rt]=sh==3 ? uint32_t(int16_t(value)) : value;
                    }
                    jit_fault_=bus_.jit_code_pending();
                    if (jit_fault_) r_[15]=pc+4;
                    return;
                }
            }
        }
    }
    if ((insn >> 28) == 15) {
        if (!(vfp.fpexc & (1u << 30))) op_undefined(insn);
        else neon_opcode(*this, insn);
    } else exec(insn);
    // Use the early-exit path if a store may have rewritten subsequent
    // instructions. Leave the dirty list for the dispatcher to invalidate.
    jit_fault_ = branched_ || bus_.jit_code_pending();
    if (jit_fault_ && !branched_) r_[15] = pc + 4;
}

void ARM::exec(uint32_t insn)
{
    switch ((insn >> 25) & 0x7) {   // bits 27-25
    case 0b000:
        if ((insn & 0x0FC000F0) == 0x00000090) { op_multiply(insn); return; }        // MUL/MLA
        if ((insn & 0x0FF000F0) == 0x00600090) {                                     // MLS (ARMv6T2+)
            uint32_t d = (insn >> 16) & 0xf, a = (insn >> 12) & 0xf,
                     s = (insn >> 8) & 0xf, m = insn & 0xf;
            write_reg(d, read_reg(a) - read_reg(m) * read_reg(s));                   // Rd = Ra - Rn*Rm
            return;
        }
        // UMAAL adds two single-word accumulators to the product.
        if (arch_v7_ && (insn & 0x0ff000f0u)==0x00400090u) {
            unsigned hi=(insn>>16)&15,lo=(insn>>12)&15;
            uint64_t x=uint64_t(read_reg(insn&15))*read_reg((insn>>8)&15);
            x+=read_reg(lo);
            x+=read_reg(hi);
            write_reg(lo,uint32_t(x));
            write_reg(hi,uint32_t(x>>32));
            return;
        }
        if ((insn & 0x0F8000F0) == 0x00800090) { op_multiply_long(insn); return; }   // (U/S)MULL/MLAL
        if ((insn & 0x0FB00FF0) == 0x01000090) { op_swp(insn); return; }             // SWP/SWPB
        if (arch_v7_ && (insn & 0x0F8000F0) == 0x01800090) { op_synch(insn); return; } // LDREX/STREX{,B,H,D}
        // LDRD/STRD (ARMv5TE) share the load/store extension space with
        // LDRH/LDRSB/LDRSH but are NOT halfword transfers. They are bits 7-4 =
        // 1101/1111 with L(bit 20) = 0; op_halfword_transfer keys off
        // sh = bits 6-5 and L, so LDRD (sh=2, L=0) and STRD (sh=3, L=0) both
        // land in its store arm and execute as STRH - writing a halfword to
        // memory instead of transferring a register pair. Trap until
        // implemented; see docs/XScale-CPU-Reference.md for the real semantics.
        if (((insn >> 4) & 1) && ((insn >> 7) & 1)) {
            uint32_t ext = (insn >> 4) & 0xf;
            if (!((insn >> 20) & 1) && (ext == 0xd || ext == 0xf)) { op_load_store_double(insn); return; }
            op_halfword_transfer(insn);
            return;
        }
        op_data_processing(insn);
        return;
    case 0b001:
        if (arch_v7_) {
            uint32_t op = (insn >> 20) & 0xFF;
            if (op == 0x30 || op == 0x34) { op_movw_movt(insn); return; }   // MOVW/MOVT
        }
        op_data_processing(insn);   // immediate operand (incl. MSR immediate)
        return;
    case 0b010:
        op_single_data_transfer(insn);
        return;
    case 0b011:
        if ((insn >> 4) & 1) {                                  // media space
            if (arch_v7_) { op_media(insn); return; }
            op_undefined(insn);
            return;
        }
        op_single_data_transfer(insn);
        return;
    case 0b100:
        op_block_data_transfer(insn);
        return;
    case 0b101:
        op_branch(insn);
        return;
    case 0b110: {
        // LDC/STC + MCRR/MRRC coprocessor space: cp10/cp11 = VFP (VLDR/VSTR/VLDM/
        // VSTM/VMOV two-word); anything else is undefined.
        uint32_t cp = (insn >> 8) & 0xf;
        if ((cp == 10 || cp == 11) && vfp_opcode(*this, insn)) return;
        // MRRC/MCRR to CP15: the ARMv7 generic timer's 64-bit counters (CNTPCT,
        // CNTVCT at CRm 14) are read this way. The v7 kernel uses CNTPCT as its
        // monotonic clock; without it, guest time never advances and every
        // wait-for-time loop (notably the Wimp's null-event timing) blocks.
        if (arch_v7_ && cp == 15 && (insn & 0x0FE00000u) == 0x0C400000u) {
            const uint32_t crm = insn & 0xf;
            const uint32_t rt  = (insn >> 12) & 0xf;
            const uint32_t rt2 = (insn >> 16) & 0xf;
            const bool     to_arm = (insn >> 20) & 1;    // 1 = MRRC (read)
            if (to_arm) {
                uint64_t v = (cp15_ && crm == 14) ? cp15_->gen_timer_count() : 0;
                r_[rt]  = (uint32_t) v;
                r_[rt2] = (uint32_t) (v >> 32);
            }
            return;   // MCRR (writes) to these are accepted and ignored
        }
        op_undefined(insn);
        return;
    }
    default: // 0b111
        if ((insn >> 24) & 1) op_swi(insn);
        else op_coprocessor(insn);   // CDP -> undefined, MRC/MCR -> CP15
        return;
    }
}

// -------------------------------------------------------------- data processing

void ARM::op_data_processing(uint32_t insn)
{
    uint32_t opcode = (insn >> 21) & 0xf;
    bool S = (insn >> 20) & 1;
    int rn = (insn >> 16) & 0xf, rd = (insn >> 12) & 0xf;
    bool imm = (insn >> 25) & 1;

    // Opcodes 8..11 with S == 0 are NOT all MRS/MSR. That encoding space is
    // shared with the ARMv5TE "miscellaneous instructions": BX, BLX(reg), CLZ,
    // BKPT, QADD/QSUB/QDADD/QDSUB and the SMLAxy/SMULxy/SMLAWy/SMULWy/SMLALxy
    // family. Only bits 7-4 == 0000 is a PSR transfer.
    //
    // Without this gate every one of those executes as MRS or MSR - and MSR is
    // the dangerous direction, because it writes an arbitrary register straight
    // into CPSR including the mode bits. bank_of() maps an unrecognised mode to
    // bank 0 and is_privileged() reads most garbage as privileged, so the
    // machine keeps running on the wrong register bank with kernel permissions
    // and fails somewhere else entirely. BX (0xE12FFF10) is the common case.
    //
    // The immediate form (bits 27-25 == 001) is genuinely MSR-immediate: its
    // bits 7-4 are part of the operand, so the gate must not apply there.
    if (!S && opcode >= 0x8 && opcode <= 0xb) {
        if (imm || (insn & 0xf0) == 0) {
            op_psr_transfer(insn, (opcode & 1) != 0 /* odd opcode = MSR */);
        } else {
            op_misc(insn);   // ARMv5TE miscellaneous instructions
        }
        return;
    }

    bool sh_c;
    uint32_t op2 = barrel_shift(insn, imm, sh_c);
    uint32_t a = read_reg(rn);
    uint32_t result = 0;
    bool logical = false, write = true, cout = false, vout = false;

    switch (opcode) {
    case 0x0: result = a & op2;  logical = true; break;                 // AND
    case 0x1: result = a ^ op2;  logical = true; break;                 // EOR
    case 0x2: result = addc(a, ~op2, 1, cout, vout); break;             // SUB
    case 0x3: result = addc(op2, ~a, 1, cout, vout); break;             // RSB
    case 0x4: result = addc(a, op2, 0, cout, vout); break;             // ADD
    case 0x5: result = addc(a, op2, c() ? 1 : 0, cout, vout); break;    // ADC
    case 0x6: result = addc(a, ~op2, c() ? 1 : 0, cout, vout); break;   // SBC
    case 0x7: result = addc(op2, ~a, c() ? 1 : 0, cout, vout); break;   // RSC
    case 0x8: result = a & op2;  logical = true; write = false; break;  // TST
    case 0x9: result = a ^ op2;  logical = true; write = false; break;  // TEQ
    case 0xa: result = addc(a, ~op2, 1, cout, vout); write = false; break; // CMP
    case 0xb: result = addc(a, op2, 0, cout, vout); write = false; break;  // CMN
    case 0xc: result = a | op2;  logical = true; break;                 // ORR
    case 0xd: result = op2;      logical = true; break;                 // MOV
    case 0xe: result = a & ~op2; logical = true; break;                 // BIC
    case 0xf: result = ~op2;     logical = true; break;                 // MVN
    }

    if (S) {
        if (rd == 15) {
            // Exception return: restore CPSR from the current mode's SPSR.
            uint32_t s = spsr_;
            switch_mode(s & PSR_MODE);
            cpsr_ = s;
        } else {
            set_nz(result);
            if (logical) set_flag(PSR_C, sh_c);
            else { set_flag(PSR_C, cout); set_flag(PSR_V, vout); }
        }
    }
    if (write) write_reg(rd, result);
}

// ---------------------------------------------------------------- PSR transfer

void ARM::op_psr_transfer(uint32_t insn, bool to_psr)
{
    bool use_spsr = (insn >> 22) & 1;
    if (!to_psr) {                              // MRS
        write_reg((insn >> 12) & 0xf, use_spsr ? spsr_ : cpsr_);
        return;
    }
    bool imm = (insn >> 25) & 1;                // MSR
    uint32_t val; bool cout;
    if (imm) val = rotated_immediate(insn, cout);
    else     val = read_reg(insn & 0xf);

    uint32_t fields = (insn >> 16) & 0xf;
    uint32_t mask = 0;
    if (fields & 1) mask |= 0x000000ffu;        // control byte
    if (fields & 2) mask |= 0x0000ff00u;
    if (fields & 4) mask |= 0x00ff0000u;
    if (fields & 8) mask |= 0xff000000u;        // flags byte

    if (use_spsr) {
        spsr_ = (spsr_ & ~mask) | (val & mask);
    } else {
        if (mode() == MODE_USR) mask &= 0xff000000u;   // USR may write flags only
        uint32_t nc = (cpsr_ & ~mask) | (val & mask);
        if ((nc & PSR_MODE) != (cpsr_ & PSR_MODE)) switch_mode(nc & PSR_MODE);
        cpsr_ = nc;
    }
}

// -------------------------------------------------------------------- multiply

void ARM::op_multiply(uint32_t insn)
{
    bool A = (insn >> 21) & 1, S = (insn >> 20) & 1;
    int rd = (insn >> 16) & 0xf, rn = (insn >> 12) & 0xf, rs = (insn >> 8) & 0xf, rm = insn & 0xf;
    uint32_t result = read_reg(rm) * read_reg(rs);
    if (A) result += read_reg(rn);
    write_reg(rd, result);
    if (S) set_nz(result);   // C is UNPREDICTABLE on ARMv4; leave untouched
}

void ARM::op_multiply_long(uint32_t insn)
{
    bool sign = (insn >> 22) & 1, A = (insn >> 21) & 1, S = (insn >> 20) & 1;
    int rdhi = (insn >> 16) & 0xf, rdlo = (insn >> 12) & 0xf, rs = (insn >> 8) & 0xf, rm = insn & 0xf;
    uint64_t result;
    if (sign) result = (uint64_t)((int64_t)(int32_t) read_reg(rm) * (int32_t) read_reg(rs));
    else      result = (uint64_t) read_reg(rm) * (uint64_t) read_reg(rs);
    if (A) result += ((uint64_t) read_reg(rdhi) << 32) | read_reg(rdlo);
    write_reg(rdlo, (uint32_t) result);
    write_reg(rdhi, (uint32_t)(result >> 32));
    if (S) { set_flag(PSR_N, (result >> 63) & 1); set_flag(PSR_Z, result == 0); }
}

// --------------------------------------------------------- single data transfer

void ARM::op_single_data_transfer(uint32_t insn)
{
    bool reg_off = (insn >> 25) & 1;   // note: inverted sense vs data-processing
    bool P = (insn >> 24) & 1, U = (insn >> 23) & 1, B = (insn >> 22) & 1;
    bool W = (insn >> 21) & 1, L = (insn >> 20) & 1;
    int rn = (insn >> 16) & 0xf, rd = (insn >> 12) & 0xf;

    uint32_t offset;
    if (reg_off) { bool c2; offset = barrel_shift(insn, false, c2); }
    else         offset = insn & 0xfff;

    uint32_t base = read_reg(rn);
    uint32_t addr = P ? (U ? base + offset : base - offset) : base;
    uint32_t wb   = U ? base + offset : base - offset;
    Access ab = Access::Ok;

    if (L) {
        uint32_t val;
        if (B) val = mem_read8(addr, ab);
        else val = (addr & 3) ? read_misaligned(addr, 4, ab) : mem_read32(addr, ab);
        if (ab == Access::Abort) { take_exception(VEC_DABT, MODE_ABT, r_[15], false); return; }
        if (!P) write_reg(rn, wb); else if (W) write_reg(rn, wb);
        write_reg(rd, val);       // load wins if rn == rd
    } else {
        // Storing r15: ARMv5/StrongARM store PC+12, but ARMv7 MANDATES PC+8.
        // RISC OS's ARMv7 kernel relies on this: `STR PC,[sp,#-4]!; B sub` uses
        // the stored word as the return address, so PC+12 makes the callee return
        // 4 bytes late - into the caller's own prologue - desyncing the stack
        // until a later POP loads garbage into LR and branches into low memory.
        uint32_t val = (rd == 15) ? (r_[15] + (arch_v7_ ? 0u : 4u)) : read_reg(rd);
        if (B) mem_write8(addr, (uint8_t) val, ab);
        else if (addr & 3) write_misaligned(addr, 4, val, ab);
        else mem_write32(addr, val, ab);
        if (ab == Access::Abort) { take_exception(VEC_DABT, MODE_ABT, r_[15], false); return; }
        if (!P) write_reg(rn, wb); else if (W) write_reg(rn, wb);
    }
}

// ------------------------------------------- halfword / signed byte transfer

void ARM::op_halfword_transfer(uint32_t insn)
{
    bool P = (insn >> 24) & 1, U = (insn >> 23) & 1, I = (insn >> 22) & 1;
    bool W = (insn >> 21) & 1, L = (insn >> 20) & 1;
    int rn = (insn >> 16) & 0xf, rd = (insn >> 12) & 0xf;
    uint32_t sh = (insn >> 5) & 3;   // 01 = H, 10 = SB, 11 = SH

    uint32_t offset = I ? ((((insn >> 8) & 0xf) << 4) | (insn & 0xf)) : read_reg(insn & 0xf);
    uint32_t base = read_reg(rn);
    uint32_t addr = P ? (U ? base + offset : base - offset) : base;
    uint32_t wb   = U ? base + offset : base - offset;
    Access ab = Access::Ok;

    if (L) {
        uint32_t v;
        if (sh == 2) v = (uint32_t)(int32_t)(int8_t) mem_read8(addr, ab);
        else {
            v = (addr & 1) ? read_misaligned(addr, 2, ab) : mem_read16(addr, ab);
            if (sh == 3) v = (uint32_t)(int32_t)(int16_t)v;
        }
        if (ab == Access::Abort) { take_exception(VEC_DABT, MODE_ABT, r_[15], false); return; }
        if (!P) write_reg(rn, wb); else if (W) write_reg(rn, wb);
        write_reg(rd, v);
    } else {
        if (addr & 1) write_misaligned(addr, 2, read_reg(rd), ab);
        else mem_write16(addr, (uint16_t)read_reg(rd), ab);   // STRH
        if (ab == Access::Abort) { take_exception(VEC_DABT, MODE_ABT, r_[15], false); return; }
        if (!P) write_reg(rn, wb); else if (W) write_reg(rn, wb);
    }
}

// LDRD/STRD (ARMv5TE). Same addressing modes as the halfword transfers, but
// they move a register PAIR (Rt, Rt+1) to/from two consecutive words. ext=0xd
// (SH=10) is LDRD, ext=0xf (SH=11) is STRD; both have L(bit20)=0.
void ARM::op_load_store_double(uint32_t insn)
{
    bool P = (insn >> 24) & 1, U = (insn >> 23) & 1, I = (insn >> 22) & 1;
    bool W = (insn >> 21) & 1;
    int rn = (insn >> 16) & 0xf, rt = (insn >> 12) & 0xf;
    bool store = ((insn >> 5) & 1);   // SH bit5: 0=LDRD, 1=STRD

    // Rt must be even, and cannot be r14 (Rt+1 would be r15). An odd Rt is
    // UNPREDICTABLE on real hardware - trap it loudly rather than corrupt r15.
    if (rt & 1 || rt == 14) { op_undefined(insn); return; }

    uint32_t offset = I ? ((((insn >> 8) & 0xf) << 4) | (insn & 0xf)) : read_reg(insn & 0xf);
    uint32_t base = read_reg(rn);
    uint32_t addr = P ? (U ? base + offset : base - offset) : base;
    uint32_t wb   = U ? base + offset : base - offset;
    Access ab = Access::Ok;

    if (store) {
        mem_write32(addr & ~3u, read_reg(rt), ab);
        if (ab == Access::Abort) { take_exception(VEC_DABT, MODE_ABT, r_[15], false); return; }
        mem_write32((addr & ~3u) + 4, read_reg(rt + 1), ab);
        if (ab == Access::Abort) { take_exception(VEC_DABT, MODE_ABT, r_[15], false); return; }
        if (!P || W) write_reg(rn, wb);
    } else {
        uint32_t lo = mem_read32(addr & ~3u, ab);
        if (ab == Access::Abort) { take_exception(VEC_DABT, MODE_ABT, r_[15], false); return; }
        uint32_t hi = mem_read32((addr & ~3u) + 4, ab);
        if (ab == Access::Abort) { take_exception(VEC_DABT, MODE_ABT, r_[15], false); return; }
        // Writeback before the register loads, so a base==Rt/Rt+1 overlap keeps
        // the loaded values (matks the LDM convention).
        if (!P || W) write_reg(rn, wb);
        write_reg(rt, lo);
        write_reg(rt + 1, hi);
    }
}

// ------------------------------------------------------------------------- SWP

void ARM::op_swp(uint32_t insn)
{
    bool B = (insn >> 22) & 1;
    int rn = (insn >> 16) & 0xf, rd = (insn >> 12) & 0xf, rm = insn & 0xf;
    uint32_t addr = read_reg(rn);
    Access ab = Access::Ok;
    if (B) {
        uint8_t tmp = mem_read8(addr, ab);
        if (ab == Access::Abort) { take_exception(VEC_DABT, MODE_ABT, r_[15], false); return; }
        mem_write8(addr, (uint8_t) read_reg(rm), ab);
        write_reg(rd, tmp);
    } else {
        uint32_t tmp = mem_read32(addr & ~3u, ab);
        if (ab == Access::Abort) { take_exception(VEC_DABT, MODE_ABT, r_[15], false); return; }
        uint32_t rot = (addr & 3) * 8;
        if (rot) tmp = (tmp >> rot) | (tmp << (32 - rot));
        mem_write32(addr & ~3u, read_reg(rm), ab);
        write_reg(rd, tmp);
    }
}

// --------------------------------------------------------- block data transfer

void ARM::op_block_data_transfer(uint32_t insn)
{
    bool P = (insn >> 24) & 1, U = (insn >> 23) & 1, S = (insn >> 22) & 1;
    bool W = (insn >> 21) & 1, L = (insn >> 20) & 1;
    int rn = (insn >> 16) & 0xf;
    uint32_t list = insn & 0xffff;
    int n = __builtin_popcount(list);
    if (n == 0) n = 0;   // empty list is UNPREDICTABLE; leave base untouched below

    uint32_t base = read_reg(rn);
    // Lowest-numbered register always occupies the lowest address.
    uint32_t start = U ? (P ? base + 4 : base) : (P ? base - 4 * n : base - 4 * n + 4);
    uint32_t wb    = U ? base + 4 * n : base - 4 * n;

    // S bit: with r15 in an LDM it restores CPSR from SPSR; otherwise it selects
    // the USER-bank register set for the transfer (task switchers use STM ^).
    bool restore_cpsr = S && L && (list & 0x8000);
    bool user_bank    = S && !restore_cpsr;

    // ARMv4/v5 (StrongARM) LDM/STM ignore address bits[1:0]: the transfer is
    // always word-aligned regardless of the base's low bits. RISC OS relies on
    // this in its misaligned-word read/write helpers (e.g. `LDM Rn,{...}` with Rn
    // byte-aligned, then shift/merge). Base-register writeback still uses the true
    // (unmasked) base +/- 4n, so only the access address is aligned here.
    uint32_t addr = start & ~3u;
    Access ab = Access::Ok;
    for (int i = 0; i < 16; i++) {
        if (!(list & (1u << i))) continue;
        if (L) {
            uint32_t v = mem_read32(addr, ab);
            if (ab == Access::Abort) { abort_block_transfer(rn, base); return; }
            if (user_bank) user_reg_write(i, v); else write_reg(i, v);
        } else {
            uint32_t v = (i == 15) ? (r_[15] + (arch_v7_ ? 0u : 4u))           // v5: pc+12, v7: pc+8
                                   : (user_bank ? user_reg_read(i) : read_reg(i));
            mem_write32(addr, v, ab);
            if (ab == Access::Abort) { abort_block_transfer(rn, base); return; }
        }
        addr += 4;
    }

    if (W) write_reg(rn, wb);   // writeback targets the current-mode base
    if (restore_cpsr) { uint32_t s = spsr_; switch_mode(s & PSR_MODE); cpsr_ = s; }
}

// ---------------------------------------------------------------------- branch

void ARM::op_branch(uint32_t insn)
{
    int32_t off = (int32_t)(insn << 8) >> 8;   // sign-extend 24-bit
    off <<= 2;
    uint32_t target = read_reg(15) + (uint32_t) off;   // r15 = pc + 8
    if ((insn >> 24) & 1) write_reg(14, r_[15] - 4);   // BL: LR = instruction + 4
    write_reg(15, target);
}

// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// A successful prefix performs only complete, taken iterations. Include
// the following ordinary pair in the page check so TEQ always executes
// before any possible fault. Its unshifted operand preserves C and V.
unsigned ARM::jit_store_prefix(uint32_t fields, unsigned budget)
{
    const unsigned base=(fields>>16)&15, limit=(fields>>20)&15;
    const uint32_t start=r_[base], end=r_[limit], list=fields&0xffff;
    if (!mmu_ || !arch_v7_ || !list || start>=end || budget<=4 ||
        bus_.softload_boot() || !bus_.jit_full_ram_pages()) return 0;
    const unsigned step=8*__builtin_popcount(list);
    const unsigned trips=std::min({(end-start)/step,(budget-1)/4+1,
                                   (4096-(start&4095))/step});
    if (trips<2 || (end-start)%step) return 0;
    uint32_t pa;
    if (!mmu_->ram_page(start,is_privileged(),Acc::Write,pa)) return 0;
    auto *dst=bus_.host_ram_span(pa,trips*step);
    if (!dst) return 0;
    uint32_t pattern[16], any=0;
    unsigned n=0;
    for(unsigned bits=list;bits;bits&=bits-1) {
        pattern[n]=r_[__builtin_ctz(bits)];
        any|=pattern[n++];
    }
    const unsigned bytes=(trips-1)*step;
    if (!any) memset(dst,0,bytes);
    else for(unsigned off=0;off<bytes;off+=step/2) memcpy(dst+off,pattern,step/2);
    bus_.jit_note_write_range(pa,bytes);
    r_[base]+=bytes;
    jit_store_trips_+=trips-1;
    return trips-1;
}

// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
// Collapse the prefix of a word-at-a-time red/blue exchange. Leave the
// final iteration to the original block to produce every result and flag.
// Validate that last iteration too, so its loads and stores cannot fault.
// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
unsigned ARM::jit_table_row(uint64_t fields, unsigned budget)
{
    if (!mmu_ || !arch_v7_ || bus_.softload_boot() || budget<=19*7) return 0;
    auto reg=[&](unsigned n){return unsigned(fields>>(4*n))&15;};
    auto p=[&](unsigned n){return r_[reg(n)];};
    const uint32_t y=p(0)+1, cr=p(1)+1, cb=p(2)+1, dst=p(3)-3;
    if (dst<4096 || p(4)<y || (p(6)|p(7)|p(8)|p(9))&3) return 0;
    // Leave the final iteration for the scalar body. This keeps its flags,
    // temporary registers and all exception exits identical to normal code.
    auto left=[](unsigned a){return 1024u-(a&1023);};
    const unsigned n=std::min({p(4)-y+1,1+(budget-1)/19,left(y),left(cr),left(cb),left(dst)/3});
    if (n<8) return 0;
    const bool priv=is_privileged();
    uint32_t physical;
    auto *out=mmu_->direct_write(dst,physical,priv);
    if (!out || bus_.jit_direct_ram(physical&~3u,true)!=Bus::DirectRam::Slice) return 0;

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // A table may straddle two unrelated physical pages. Check both pieces
    // independently and defer a missing translation until its first use.
    bool alias=false;
    auto piece=[&](uint32_t a,unsigned size)->const uint8_t* {
        if (a<4096 || a+size-1<a) return nullptr;
        uint32_t pa;
        const auto *ptr=mmu_->direct_read(a,&pa,priv);
        if (!ptr || bus_.jit_direct_ram(pa&~3u,false)!=Bus::DirectRam::Slice) return nullptr;
        if (uintptr_t(ptr)-uintptr_t(out)<3*n || uintptr_t(out)-uintptr_t(ptr)<size) alias=true;
        return ptr;
    };
    const auto *ys=piece(y,n), *rs=piece(cr,n), *bs=piece(cb,n);
    if (!ys || !rs || !bs || alias) return 0;
    struct Table {
        const uint8_t *lo,*hi;
        unsigned cut;
        bool contiguous(unsigned size) const {
            return lo && (cut==size || uintptr_t(hi)==uintptr_t(lo)+cut);
        }
        const uint8_t *get(unsigned index) const {
            if (index<cut) return lo ? lo+index : nullptr;
            return hi ? hi+(index-cut) : nullptr;
        }
    };
    auto table=[&](uint32_t a,unsigned size) {
        const unsigned cut=std::min(left(a),size);
        return Table{piece(a,cut),cut<size?piece(a+cut,size-cut):nullptr,cut};
    };
    // Word table bases and split points are aligned, so an individual
    // 32-bit lookup never crosses a checked boundary.
    const auto clip=table(p(5)-256,768);
    const auto red=table(p(6),1024), blue=table(p(7),1024);
    const auto gr=table(p(8),1024), gb=table(p(9),1024);
    if (alias) return 0;
    auto word=[](const uint8_t *ptr) {
        uint32_t v;
        memcpy(&v,ptr,4);
        return v;
    };
    unsigned i=0;
    // Resolve contiguous tables once per batch. In the split path an
    // unavailable piece is tested only when its index is requested.
    auto convert=[&](auto at) {
        for (;i+1<n;++i) {
            const unsigned r=4*rs[i],b=4*bs[i],l=ys[i]+256;
            const auto *rr=at(red,r),*bb=at(blue,b),*rg=at(gr,r),*bg=at(gb,b);
            if (!rr || !bb || !rg || !bg) break;
            const uint32_t green=word(rg)+word(bg);
            const uint32_t ri=l+word(rr), bi=l+word(bb);
            const uint32_t gi=l+uint32_t(int32_t(green)>>16);
            // The guest may edit any table. Stop before the first store of a
            // pixel if the scalar loop needs an unchecked address.
            if (ri>=768 || bi>=768 || gi>=768) break;
            const auto *rp=at(clip,ri),*gp=at(clip,gi),*bp=at(clip,bi);
            if (!rp || !gp || !bp) break;
            out[3*i]=*rp;
            out[3*i+1]=*gp;
            out[3*i+2]=*bp;
        }
    };
    if (red.contiguous(1024) && blue.contiguous(1024) && gr.contiguous(1024) &&
        gb.contiguous(1024) && clip.contiguous(768)) {
        convert([](const Table &t,unsigned k){return t.lo+k;});
    } else {
        convert([](const Table &t,unsigned k){return t.get(k);});
    }
    if (i) {
        bus_.jit_note_write_range(physical,3*i);
        for (unsigned plane=0;plane<3;++plane) r_[reg(plane)]+=i;
        r_[reg(3)]+=3*i;
        jit_rgb_words_+=i;
    }
    return i;
}

unsigned ARM::jit_rgb_prefix(unsigned fields, unsigned budget)
{
    const unsigned src=fields&15, dst=(fields>>4)&15, end=(fields>>8)&15;
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    if (fields&0x2000) {
        const unsigned index=(fields>>16)&15;
        const uint32_t slot=r_[src], to=r_[dst], limit=r_[end];
        if (!mmu_ || !arch_v7_ || bus_.softload_boot() || slot<4096 || to<4096 ||
            ((slot|to|limit)&3) || limit<=to || budget<65) return 0;
        uint32_t pa,row;
        const auto *ptr=mmu_->direct_read(slot,&pa,is_privileged());
        if (!ptr || bus_.jit_direct_ram(pa,false)!=Bus::DirectRam::Slice) return 0;
        memcpy(&row,ptr,4);
        const uint32_t from=row+r_[index];
        if (from<4096) return 0;
        // Keep one scalar iteration for precise flags and temporary registers.
        const unsigned words=std::min({(limit-to)/4, (budget-1)/13+1,
                                     (1024-(from&1023))/3, (1024-(to&1023))/4});
        if (words<5) return 0;
        const auto *in=mmu_->direct_read(from,&pa,is_privileged());
        if (!in || bus_.jit_direct_ram(pa,false)!=Bus::DirectRam::Slice) return 0;
        auto *out=mmu_->direct_write(to,pa,is_privileged());
        if (!out || bus_.jit_direct_ram(pa,true)!=Bus::DirectRam::Slice) return 0;
        // Guest pages can alias. Neither the input nor its pointer may be
        // rewritten by a batched store. Test the translated host spans.
        const auto overlaps=[&](const uint8_t *p,unsigned n) {
            return uintptr_t(p)-uintptr_t(out)<4*words || uintptr_t(out)-uintptr_t(p)<n;
        };
        if (overlaps(ptr,4) || overlaps(in,3*words)) return 0;
        const unsigned count=words-1;
        unsigned i=0;
#if defined(__aarch64__)
        for (;i+16<=count;i+=16) {
            const auto rgb=vld3q_u8(in+3*i);
            const uint8x16x4_t bgra={{rgb.val[2],rgb.val[1],rgb.val[0],vdupq_n_u8(255)}};
            vst4q_u8(out+4*i,bgra);
        }
#endif
        for (;i<count;++i) {
            out[4*i]=in[3*i+2]; out[4*i+1]=in[3*i+1];
            out[4*i+2]=in[3*i]; out[4*i+3]=255;
        }
        bus_.jit_note_write_range(pa,4*count);
        r_[index]+=3*count;
        r_[dst]+=4*count;
        jit_rgb_words_+=count;
        return count;
    }
    if (fields&0x1000) {
        const uint32_t from=r_[src]+8, to=r_[dst], limit=r_[end];
        if (!mmu_ || !arch_v7_ || bus_.softload_boot() || from<4096 || to<4096 ||
            limit<=to || ((from|to)&3) || ((limit-to)&7) || budget<19) return 0;
        // Leave one full pair for the scalar body to produce flags, scratch
        // registers and the original exit. Never cross a checked slice.
        unsigned pairs=std::min({(limit-to)/8, (budget-1)/9+1,
                                (1024-(from&1023))/8, (1024-(to&1023))/8});
        if (pairs<3) return 0;
        uint32_t a,b;
        auto *in=mmu_->direct_read(from,&a,is_privileged());
        if (!in || bus_.jit_direct_ram(a,false)!=Bus::DirectRam::Slice) return 0;
        auto *out=mmu_->direct_write(to,b,is_privileged());
        if (!out || bus_.jit_direct_ram(b,true)!=Bus::DirectRam::Slice) return 0;
        if (in!=out && (uintptr_t(in)-uintptr_t(out)<8*pairs ||
                        uintptr_t(out)-uintptr_t(in)<8*pairs)) return 0;
        const unsigned bytes=8*(pairs-1);
        unsigned i=0;
#if defined(__aarch64__)
        const auto alpha=vreinterpretq_u8_u32(vdupq_n_u32(0xff000000));
        for (;i+16<=bytes;i+=16) vst1q_u8(out+i,vorrq_u8(vld1q_u8(in+i),alpha));
#endif
        for (;i<bytes;i+=4) {
            uint32_t pixel;
            memcpy(&pixel,in+i,4);
            pixel|=0xff000000;
            memcpy(out+i,&pixel,4);
        }
        bus_.jit_note_write_range(b,bytes);
        r_[src]+=bytes;
        r_[dst]+=bytes;
        jit_rgb_words_+=bytes/4;
        return pairs-1;
    }
    const uint32_t from=r_[src], to=r_[dst]+4, limit=r_[end];
    if (!mmu_ || !arch_v7_ || bus_.softload_boot() || from<4096 || to<4096 ||
        limit<=from || ((from|to|limit)&3) || budget<41) return 0;
    unsigned words=std::min({(limit-from)/4, (budget-1)/10+1,
                             (1024-(from&1023))/4, (1024-(to&1023))/4});
    if (words<5) return 0;
    uint32_t a,b;
    auto *in=mmu_->direct_read(from,&a,is_privileged());
    if (!in || bus_.jit_direct_ram(a,false)!=Bus::DirectRam::Slice) return 0;
    auto *out=mmu_->direct_write(to,b,is_privileged());
    if (!out || bus_.jit_direct_ram(b,true)!=Bus::DirectRam::Slice) return 0;
    // Do not reorder partial aliases. The scalar loop must observe each
    // prior store even when two different guest addresses alias one page.
    if (in!=out && (uintptr_t(in)-uintptr_t(out)<4*words ||
                    uintptr_t(out)-uintptr_t(in)<4*words)) return 0;
    const unsigned count=words-1;
    unsigned i=0;
#if defined(__aarch64__)
    // Out-of-range selectors zero the unused fourth byte. A complete
    // 16-byte input is read before the store, including in-place updates.
    const uint8x16_t channels={2,1,0,255, 6,5,4,255, 10,9,8,255, 14,13,12,255};
    for (;i+4<=count;i+=4) {
        const uint8x16_t pixels=vld1q_u8(in+4*i);
        vst1q_u8(out+4*i,vqtbl1q_u8(pixels,channels));
    }
#endif
    for(;i<count;++i) {
        uint32_t value;
        memcpy(&value,in+4*i,4);
        value=__builtin_bswap32(value)>>8;
        memcpy(out+4*i,&value,4);
    }
    bus_.jit_note_write_range(b,count*4);
    r_[src]+=count*4;
    r_[dst]+=count*4;
    jit_rgb_words_+=count;
    return count;
}

// --------------------------------------------------- VFP/NEON data access
// A cached read/write pointer has already passed the MMU's direct-access
// check. Restrict copies to a single ordinary, aligned RAM slice. Device,
// mixed code/data and cross-page stores keep their precise bus behaviour.
bool ARM::vector_ram(uint32_t addr, void *regs, unsigned bytes, bool load)
{
    static const bool off = getenv("CoreV5TE_WWATCH") || getenv("CoreV5TE_NO_VECTOR_RAM");
    if (off || !arch_v7_ || !mmu_ || addr < 4096 || (addr & 3) ||
        !bytes || bytes > 1024 - (addr & 1023) || bus_.softload_boot()) return false;
    uint32_t pa;
    if (load) {
        const auto *src = mmu_->direct_read(addr, &pa, is_privileged());
        if (!src || bus_.jit_direct_ram(pa, false) != Bus::DirectRam::Slice) return false;
        jit_words().remember(addr,src,Bus::DirectRam::Slice,false);
        memcpy(regs, src, bytes);
    } else {
        auto *dst = mmu_->direct_write(addr, pa, is_privileged());
        if (!dst || bus_.jit_direct_ram(pa, true) != Bus::DirectRam::Slice) return false;
        jit_words().remember(addr,dst,Bus::DirectRam::Slice,true);
        memcpy(dst, regs, bytes);
        bus_.jit_note_write_range(pa, bytes);
    }
    return true;
}

// RISC OS allocates heap pages on demand. A translation fault must
// restart the whole instruction, including its base-register writeback.
bool ARM::vector_access(uint32_t addr, unsigned bytes, bool load)
{
    if (!mmu_) return true;
    while (bytes) {
        bool fault = false;
        mmu_->translate(addr, load ? Acc::Read : Acc::Write, is_privileged(), fault);
        if (fault) {
            take_exception(VEC_DABT, MODE_ABT, r_[15], false);
            return false;
        }
        const unsigned span = 1024 - (addr & 1023);
        if (span >= bytes) break;
        addr += span;
        bytes -= span;
    }
    return true;
}

uint32_t ARM::ld32(uint32_t va) { Access ab = Access::Ok; return mem_read32(va, ab); }
void     ARM::st32(uint32_t va, uint32_t v) { Access ab = Access::Ok; mem_write32(va, v, ab); }
uint8_t  ARM::ld8 (uint32_t va) { Access ab = Access::Ok; return mem_read8(va, ab); }
void     ARM::st8 (uint32_t va, uint8_t v) { Access ab = Access::Ok; mem_write8(va, v, ab); }

// Optional user-mode accelerators must respect guest access permissions
// and leave fault registers untouched if the request is declined.
// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// Use the same permissions as ld8/st8. The caller must split transfers
// at every 1 KiB translation boundary, even with larger guest pages.
bool ARM::try_data_slice(uint32_t va, bool write, uint32_t &pa)
{
    if (va < 4096 || (mmu_ && !cp15_)) return false;
    pa = va;
    if (mmu_) {
        const auto fsr = cp15_->fsr(), far = cp15_->far();
        bool fault = false;
        pa = mmu_->translate(va, write ? Acc::Write : Acc::Read, is_privileged(), fault);
        if (fault) { cp15_->set_fault(fsr, far); return false; }
    }
    return bus_.jit_direct_ram(pa & ~3u, write) == Bus::DirectRam::Slice;
}

// Copyright (c) RISC OS Technologies 2026. All rights reserved.
bool ARM::try_job_fetch(uint32_t va, uint32_t &pa)
{
    if (!try_user_phys(va, false, pa)) return false;
    const auto fsr=cp15_->fsr(), far=cp15_->far();
    bool fault=false;
    pa=mmu_->translate(va,Acc::Fetch,false,fault);
    cp15_->set_fault(fsr,far);
    return !fault;
}

bool ARM::try_user_phys(uint32_t va, bool write, uint32_t &pa)
{
    if (!arch_v7_ || mode() != MODE_USR || va < 4096 ||
        !mmu_ || !cp15_ || !cp15_->mmu_enabled()) return false;
    const auto fsr = cp15_->fsr(), far = cp15_->far();
    bool fault = false;
    pa = mmu_->translate(va, write ? Acc::Write : Acc::Read, false, fault);
    cp15_->set_fault(fsr, far);
    return !fault;
}

bool ARM::try_phys(uint32_t va, uint32_t &pa)
{
    const uint32_t save_fsr = cp15_ ? cp15_->fsr() : 0;
    const uint32_t save_far = cp15_ ? cp15_->far() : 0;
    pa = va;
    bool fault = false;
    if (mmu_) pa = mmu_->translate(va, Acc::Read, true, fault);
    if (cp15_) cp15_->set_fault(save_fsr, save_far);
    return !fault;
}

bool ARM::try_ld32(uint32_t va, uint32_t &out)
{
    uint32_t pa = 0;
    if (!try_phys(va, pa)) return false;
    if (!(pa & 3u)) {
        if (const uint8_t *p = bus_.host_ptr(pa)) {
            memcpy(&out, p, 4);
            return true;
        }
        Access ab = Access::Ok;
        out = bus_.read32(pa, &ab);
        return ab != Access::Abort;
    }
    uint8_t b0, b1, b2, b3;
    if (!try_ld8(va, b0) || !try_ld8(va + 1, b1) ||
        !try_ld8(va + 2, b2) || !try_ld8(va + 3, b3))
        return false;
    out = (uint32_t) b0 | ((uint32_t) b1 << 8) |
          ((uint32_t) b2 << 16) | ((uint32_t) b3 << 24);
    return true;
}

bool ARM::try_ld8(uint32_t va, uint8_t &out)
{
    uint32_t pa = 0;
    if (!try_phys(va, pa)) return false;
    if (const uint8_t *p = bus_.host_ptr(pa)) {
        out = *p;
        return true;
    }
    Access ab = Access::Ok;
    out = bus_.read8(pa, &ab);
    return ab != Access::Abort;
}

// ----------------------------------------------------- ARMv6/v7 additions -----

// MOVW (op=0x30): Rd = zero-extended imm16. MOVT (op=0x34): Rd[31:16] = imm16,
// low half preserved. imm16 = imm4(bits19:16) : imm12(bits11:0). The v7 toolchain
// builds 32-bit constants with a MOVW/MOVT pair instead of a literal pool.
void ARM::op_movw_movt(uint32_t insn)
{
    uint32_t rd    = (insn >> 12) & 0xf;
    uint32_t imm16 = (((insn >> 16) & 0xf) << 12) | (insn & 0xfff);
    bool     movt  = (insn >> 22) & 1;
    write_reg(rd, movt ? ((reg(rd) & 0x0000FFFFu) | (imm16 << 16)) : imm16);
}

// LDREX/STREX and their byte/half/double variants. bits[22:21] select the size
// (00 word, 01 dword, 10 byte, 11 half); bit20 is L. A single-address exclusive
// monitor is enough for the uniprocessor guest.
// A page fault is not a failed comparison. Let the guest map the page
// and retry without writing a bogus value or a success status.
void ARM::op_synch(uint32_t insn)
{
    const uint32_t addr = reg((insn >> 16) & 15);
    const unsigned size = (insn >> 21) & 3;
    const bool load = insn & (1u << 20);
    const unsigned rd = (insn >> 12) & 15;
    const unsigned rt = load ? rd : (insn & 15);
    exclusive_access(addr, size, load, rd, rt, (rt + 1) & 15);
}

// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// Both instruction sets share a monitor. Thumb encodes Rt2 separately.
void ARM::exclusive_access(uint32_t addr, unsigned size, bool load, unsigned rd,
                           unsigned rt, unsigned high)
{
    const bool reserved = excl_valid_ && excl_addr_ == addr;
    excl_valid_ = false;
    Access ab = Access::Ok;
    if (load) {
        uint32_t lo, hi = 0;
        if (size == 2) lo = mem_read8(addr, ab);
        else if (size == 3) lo = mem_read16(addr, ab);
        else {
            lo = mem_read32(addr, ab);
            if (size == 1 && ab == Access::Ok) hi = mem_read32(addr+4, ab);
        }
        if (ab == Access::Ok) {
            write_reg(rt, lo);
            if (size == 1) write_reg(high, hi);
            excl_addr_ = addr;
            excl_valid_ = true;
            return;
        }
    } else {
        if (!reserved) { write_reg(rd, 1); return; }
        const uint32_t value = reg(rt);
        if (size == 2) mem_write8(addr, value, ab);
        else if (size == 3) mem_write16(addr, value, ab);
        else {
            mem_write32(addr, value, ab);
            if (size == 1 && ab == Access::Ok) mem_write32(addr+4, reg(high), ab);
        }
        if (ab == Access::Ok) { write_reg(rd, 0); return; }
    }
    take_exception(VEC_DABT, MODE_ABT, r_[15], false);
}

static inline uint32_t ror32(uint32_t v, uint32_t r) { return r ? (v >> r) | (v << (32 - r)) : v; }
// ARMv6/v7 media space (bits27:25 = 011, bit4 = 1): REV family, sign/zero extend
// (+ optional add), saturate, SEL, PKH, and the byte/halfword parallel SIMD ops.
// Decoded by op1 = bits24:20 and op2 = bits7:5. Anything not yet needed traps via
// CoreV7_MEDIATRACE so bring-up shows exactly which encoding to add next.
void ARM::op_media(uint32_t insn)
{
    uint32_t op1 = (insn >> 20) & 0x1f;
    uint32_t op2 = (insn >> 5) & 0x7;
    uint32_t rd  = (insn >> 12) & 0xf;
    uint32_t rn  = (insn >> 16) & 0xf;
    uint32_t rm  = insn & 0xf;

    // --- reversal / bit ops (op1 = 01011 or 01111, op2 = 001/101) ---
    if (op1 == 0b01011 && op2 == 0b001) { uint32_t v = reg(rm); write_reg(rd, __builtin_bswap32(v)); return; }        // REV
    if (op1 == 0b01011 && op2 == 0b101) { uint32_t v = reg(rm); write_reg(rd, ((v & 0x00ff00ff) << 8) | ((v & 0xff00ff00) >> 8)); return; } // REV16
    if (op1 == 0b01111 && op2 == 0b001) { uint32_t v = reg(rm), o = 0; for (int i = 0; i < 32; i++) if (v & (1u << i)) o |= 1u << (31 - i); write_reg(rd, o); return; } // RBIT
    if (op1 == 0b01111 && op2 == 0b101) { int16_t h = (int16_t)(reg(rm) & 0xffff); uint32_t s = __builtin_bswap16((uint16_t) h); write_reg(rd, (uint32_t)(int32_t)(int16_t) s); return; } // REVSH

    if (op2==3 && (op1==8 || op1==12)) {
        unsigned m=ror32(reg(rm),8*((insn>>10)&3));
        unsigned a=rn==15?0u:reg(rn), result=0;
        for (unsigned n=0;n<=16;n+=16) {
            unsigned digit=(m>>n)&255;
            if (op1==8 && digit>=128) digit-=256;
            result|=(((a>>n)+digit)&65535)<<n;
        }
        write_reg(rd,result);
        return;
    }
    // --- sign/zero extend, optionally adding Rn (op2 = 011) ---
    if (op2 == 0b011 && (op1 == 0b01010 || op1 == 0b01011 || op1 == 0b01110 || op1 == 0b01111)) {
        uint32_t rot = ((insn >> 10) & 0x3) * 8;
        uint32_t m   = ror32(reg(rm), rot);
        bool sign = (op1 == 0b01010 || op1 == 0b01011);
        bool half = (op1 == 0b01011 || op1 == 0b01111);
        uint32_t ext = half ? (sign ? (uint32_t)(int32_t)(int16_t)(m & 0xffff) : (m & 0xffff))
                            : (sign ? (uint32_t)(int32_t)(int8_t)(m & 0xff)   : (m & 0xff));
        write_reg(rd, ext + (rn == 15 ? 0u : reg(rn)));   // Rn==15 -> plain extend
        return;
    }

    // --- saturate (SSAT op1=0101x, USAT op1=0111x, op2 bit0 = 0) ---
    // NB: op1 is bits[24:20]; the encodings are bits[27:21]=0110101 / 0110111, so
    // the op1 patterns are 0b0101x / 0b0111x. (Getting these wrong makes USAT alias
    // BFI, whose op1 is 0b1110x, and silently saturate the bitfield source to 0.)
    if ((insn & 0x0fa00030u) == 0x06a00010u) {
        const unsigned shift = (insn >> 7) & 31;
        const int32_t v = (insn & 64) ? int32_t(reg(rm)) >> (shift ? shift : 31)
                                      : int32_t(reg(rm) << shift);
        const int32_t upper = int32_t((1u << ((insn >> 16) & 31)) - 1);
        const int32_t lower = (insn & (1u << 22)) ? 0 : ~upper;
        const int32_t result = v < lower ? lower : v > upper ? upper : v;
        if (result != v) set_flag(PSR_Q, true);
        write_reg(rd, uint32_t(result));
        return;
    }

    // Parallel ADD/SUB (8- and 16-bit lanes). Only the plain forms
    // write GE. Saturating and halving arithmetic preserve all flags.
    if (op1 < 8 && (op1 & 3) && (insn & 0xf00) == 0xf00 &&
        (op2 == 0 || op2 == 3 || op2 == 4 || op2 == 7)) {
        const bool sub = (op2 & 3) == 3, uns = op1 & 4;
        const unsigned width = (op2 & 4) ? 8 : 16;
        const unsigned mask = (1u << width) - 1;
        const int sign = 1 << (width - 1);
        const auto lane = [=](unsigned v) {
            int x = int(v & mask);
            return !uns && x >= sign ? x - 2 * sign : x;
        };
        uint32_t a = reg(rn), b = reg(rm), result = 0, ge = 0;
        for (unsigned i = 0; i < 32; i += width) {
            int x = lane(a >> i), y = lane(b >> i);
            int t = sub ? x - y : x + y;
            if ((op1 & 3) == 1) {
                if (uns && !sub ? t > int(mask) : t >= 0)
                    ge |= (width == 8 ? 1u : 3u) << (16 + i / 8);
            } else if ((op1 & 3) == 2) {
                int lo = uns ? 0 : -sign, hi = uns ? int(mask) : sign - 1;
                t = t < lo ? lo : t > hi ? hi : t;
            } else {
                t >>= 1;
            }
            result |= (uint32_t(t) & mask) << i;
        }
        if ((op1 & 3) == 1) cpsr_ = (cpsr_ & ~0x000f0000u) | ge;
        write_reg(rd, result);
        return;
    }

    // --- SEL (op1=01000, op2=101): pick bytes per the GE flags ---
    if (op1 == 0b01000 && op2 == 0b101) {
        uint32_t a = reg(rn), b = reg(rm), ge = (cpsr_ >> 16) & 0xf, o = 0;
        for (int i = 0; i < 4; i++) o |= ((ge & (1u << i)) ? a : b) & (0xffu << (i * 8));
        write_reg(rd, o); return;
    }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // PKHTB uses bit 6. Bit 7 is part of imm5. ASR #32 sign-fills.
    if (op1 == 8 && !(op2 & 1)) {
        const unsigned shift=(insn>>7)&31;
        const uint32_t a=reg(rn),b=reg(rm);
        if(insn&64) {
            const uint32_t low=uint32_t(int32_t(b)>>(shift?shift:31));
            write_reg(rd,(a&0xffff0000u)|(low&65535));
        } else write_reg(rd,(a&65535)|((b<<shift)&0xffff0000u));
        return;
    }

    // SMMLA, SMMLS and SMMUL, including their rounding variants.
    if ((insn & 0x0ff000d0u) == 0x07500010u || (insn & 0x0ff000d0u) == 0x075000d0u) {
        uint32_t acc = (insn >> 12) & 15;
        uint64_t x = acc == 15 ? 0 : uint64_t(reg(acc)) << 32;
        int64_t product = int64_t(int32_t(reg(insn & 15))) * int32_t(reg((insn >> 8) & 15));
        x = insn & 0x80u ? x - product : x + product;
        if (insn & 32) x += 0x80000000ull;
        write_reg((insn >> 16) & 15, uint32_t(x >> 32));
        return;
    }

    // --- integer divide (ARMv7 UDIV/SDIV) ---
    // SDIV: cond 0111 0001 Rd 1111 Rm 0001 Rn ; UDIV: ...0011... (bit21 = unsigned).
    // Rd=bits[19:16], Rm(divisor)=bits[11:8], Rn(dividend)=bits[3:0]. WindowManager
    // uses UDIV during init; without it the Wimp aborts and the desktop never starts.
    if ((insn & 0x0FD000F0u) == 0x07100010u) {
        uint32_t divd = insn & 0xf, divs = (insn >> 8) & 0xf, dst = (insn >> 16) & 0xf;
        uint32_t a = reg(divd), b = reg(divs);
        uint32_t res;
        if (b == 0) res = 0;                                   // v7: division by zero -> 0
        else if (insn & (1u << 21)) res = a / b;               // UDIV
        else if (a == 0x80000000u && b == 0xFFFFFFFFu) res = 0x80000000u;  // SDIV overflow
        else res = (uint32_t)((int32_t) a / (int32_t) b);      // SDIV
        write_reg(dst, res);
        return;
    }

    // --- bitfield ops (ARMv6T2/v7): BFI/BFC, SBFX, UBFX ---
    // Decoded by bits[27:21] + bits[6:4]. These do NOT follow the op1/op2 scheme
    // above: bit7 belongs to the `lsb` field, so op2=bits[7:5] is not a stable key.
    // The RISC OS ARMv7 kernel uses BFI in its logical->physical page-table walk
    // (assembling the L1PT physical base), so this path is load-bearing for boot.
    {
        uint32_t hi = (insn >> 21) & 0x7f, lo = (insn >> 4) & 0x7;
        if (hi == 0b0111110 && lo == 0b001) {          // BFI (Rn!=15) / BFC (Rn==15)
            uint32_t msb = (insn >> 16) & 0x1f, lsb = (insn >> 7) & 0x1f;
            if (msb >= lsb) {
                uint32_t width = msb - lsb + 1;
                uint32_t mask  = ((width >= 32) ? 0xFFFFFFFFu : ((1u << width) - 1)) << lsb;
                uint32_t src   = (rm == 15) ? 0u : (reg(rm) << lsb);   // BFC clears the field
                write_reg(rd, (reg(rd) & ~mask) | (src & mask));
                return;
            }
        }
        if ((hi == 0b0111101 || hi == 0b0111111) && lo == 0b101) {     // SBFX / UBFX
            bool sign = (hi == 0b0111101);
            uint32_t lsb = (insn >> 7) & 0x1f, width = ((insn >> 16) & 0x1f) + 1;
            uint32_t field = (lsb >= 32) ? 0u : (reg(rm) >> lsb);
            if (width < 32) {
                field &= (1u << width) - 1;
                if (sign && (field & (1u << (width - 1)))) field |= ~((1u << width) - 1);
            }
            write_reg(rd, field);
            return;
        }
    }

    static const bool trace = getenv("CoreV7_MEDIATRACE") != nullptr;
    if (trace) fprintf(stderr, "  MEDIA unhandled op1=%02X op2=%u insn=%08X pc=%08X\n", op1, op2, insn, r_[15] - 8);
    op_undefined(insn);
}

// ----------------------------------------------------------- coprocessor (CP15)

void ARM::op_coprocessor(uint32_t insn)
{
    uint32_t cp = (insn >> 8) & 0xf;
    bool reg_transfer = (insn >> 4) & 1;   // 1 = MRC/MCR, 0 = CDP

    if (cp == 15 && reg_transfer && cp15_) {
        bool load = (insn >> 20) & 1;      // MRC (CP15 -> Rt) vs MCR (Rt -> CP15)
        uint32_t op1 = (insn >> 21) & 7, crn = (insn >> 16) & 0xf, rt = (insn >> 12) & 0xf;
        uint32_t op2 = (insn >> 5) & 7,  crm = insn & 0xf;
        if (load) {
            uint32_t v = cp15_->read(op1, crn, crm, op2);
            if (rt == 15) cpsr_ = (cpsr_ & 0x0fffffffu) | (v & 0xf0000000u);   // MRC to r15 -> flags
            else write_reg(rt, v);
        } else {
            cp15_->write(op1, crn, crm, op2, read_reg(rt));
        }
        return;
    }
    // cp10/cp11 = VFP data-processing (CDP) + single-word transfer (VMOV/VMSR/VMRS)
    if ((cp == 10 || cp == 11) && vfp_opcode(*this, insn)) return;

    // This absent-device shortcut belongs only to legacy SoftLoad bring-up.
    // Native RO5 must trap CP1 instructions so FPEmulator executes classic
    // FPA arithmetic and status transfers. Silently skipping them leaves
    // stale operands and causes Paint / C-library floating-point failures.
    if (cp == 1 && bus_.softload_boot()) {
        if (reg_transfer && ((insn >> 20) & 1)) {
            uint32_t rt = (insn >> 12) & 0xf;
            if (rt != 15) write_reg(rt, 0);
        }
        return;
    }

    // CP14 c10 = the XScale debug control and status register (DCSR).
    //
    // Once the CPU identifies as an XScale, RISC OS probes this during
    // ARM_Analyse (Kernel/s/ARMops, XScaleJTAGDebug):
    //
    //     MRC p14, 0, a2, c10, c0     ; read DCSR
    //     TST a2, #&80000000          ; bit 31 = JTAG debugger attached
    //     ORRNE v5, v5, #CPUFlag_XScaleJTAGconnected
    //     MOVEQ a2, #&C000001C        ; else enable "hot debug"
    //     MCREQ p14, 0, a2, c10, c0
    //
    // Returning 0 is not a stub - it is the architecturally correct answer for
    // this machine: bit 31 clear means no JTAG debugger is attached, which is
    // true. The guest then writes its hot-debug configuration, which we accept
    // and ignore because there is no debug unit to configure.
    //
    // Deliberately narrow: only c10. Any OTHER CP14 register stays undefined,
    // so a guest reaching for real debug functionality faults loudly instead of
    // reading a plausible zero.
    if (cp == 14 && reg_transfer) {
        uint32_t crn = (insn >> 16) & 0xf;
        if (crn == 10) {
            bool load = (insn >> 20) & 1;
            if (load) {
                uint32_t rt = (insn >> 12) & 0xf;
                if (rt != 15) write_reg(rt, 0);
            }
            return;   // MCR: accepted and discarded
        }
    }

    op_undefined(insn);   // other coprocessors: undefined
}

// ------------------------------------------------------------ SWI / undefined

// CoreV5TE_ERRTRACE: print every error the guest raises or reports, with its
// number and text. A RISC OS error box is a window like any other, so it can
// end up BEHIND the boot splash where nobody can read it - which is exactly
// what happened to the !Boot failure. The error text is in guest memory at the
// block R0 points at (word: error number, then a NUL-terminated string), so it
// can be read here regardless of what the screen is showing.
void ARM::trace_error_swi(uint32_t swi)
{
    // SoftLoad bring-up: always log GenerateError / Wimp_ReportError so the
    // unknown-SWI after BootCmds is named. CoreV5TE_ERRTRACE still enables
    // the heavier LRDUMP / ABTDUMP extras below.
    static const bool verbose = getenv("CoreV5TE_ERRTRACE") != nullptr;

    const uint32_t n = swi & ~0x20000u;
    const char *what = nullptr;
    if (n == 0x2B)          what = "OS_GenerateError";
    else if (n == 0x400DF)  what = "Wimp_ReportError";
    if (!what) return;

    uint32_t blk = r_[0];
    bool fault = false;
    uint32_t errnum = jit_read_code(blk, fault);
    char msg[192];
    size_t i = 0;
    for (; i < sizeof(msg) - 1 && !fault; i++) {
        uint32_t w = jit_read_code((blk + 4 + (uint32_t) i) & ~3u, fault);
        if (fault) break;
        char c = (char) ((w >> (((blk + 4 + i) & 3) * 8)) & 0xff);
        if (c == '\0') break;
        msg[i] = (c >= 0x20 && c < 0x7f) ? c : '.';
    }
    msg[i] = '\0';
    fprintf(stderr, "GUEST ERROR (%s) &%08X: \"%s\"  [pc=%08X lr=%08X lastSWI=%06X]\n",
            what, errnum, msg, r_[15], r_[14], softload_last_swi);
    if (errnum == 0x288u && bus_.softload_boot()) {
        fprintf(stderr,
                "  Illegal hwnd regs: r0=%08X r1=%08X r2=%08X r3=%08X "
                "r4=%08X r10=%08X r12=%08X\n",
                r_[0], r_[1], r_[2], r_[3], r_[4], r_[10], r_[12]);
        // SoftLoad Wimp_CommandWindow validates [ws+0x1E0] first (decode =
        // EOR r10,r10,ROR#30 then BIC #3; magic "Wind").
        for (uint32_t ws : {r_[12], 0x06FCD014u}) {
            if (ws < 0x01000000u) continue;
            uint32_t cw = ld32(ws + 0x1E0u);
            uint32_t dec = (cw ^ ((cw >> 30) | (cw << 2))) & ~3u;
            fprintf(stderr,
                    "  cmdwin @%08X+1E0=%08X decode=%08X [dec]=%08X "
                    "+1E4=%08X\n",
                    ws, cw, dec, (dec >= 0x01000000u) ? ld32(dec) : 0u,
                    ld32(ws + 0x1E4u));
        }
        // Desktop keeps Wimp ws in its private word; SoftLoad Wimp uses r12.
        // Dump both candidate window-list heads.
        for (uint32_t ws : {r_[12], 0x06FCD014u}) {
            if (ws < 0x01000000u) continue;
            uint32_t head = ld32(ws + 0xFDCu);
            fprintf(stderr, "  walk2 head@%08X+FDC=%08X\n", ws, head);
            uint32_t p = head;
            for (int i = 0; i < 6 && p && p != 0xFFFFFFFFu && !(p & 3u); i++) {
                uint32_t next = ld32(p);
                uint32_t obj = (p >= 0xA4u) ? (p - 0xA4u) : 0;
                fprintf(stderr,
                        "    [%d] nextfld=%08X -> %08X obj=%08X +38=%08X "
                        "+DC=%08X\n",
                        i, p, next, obj,
                        obj ? ld32(obj + 0x38u) : 0,
                        obj ? ld32(obj + 0xDCu) : 0);
                if (next == p) break;
                p = next;
            }
        }
    }
    // SoftLoad prints the RISC OS banter via XOS_GenerateError &F7 then
    // continues toward *StartSuper. Trace the next SWIs.
    if (errnum == 0xF7u && bus_.softload_boot()) {
        softload_swi_trace = 2000;
        softload_seen_banter = true;
        if (softload_heap_bump == 0)
            softload_heap_bump = 0x02800000u; // high SoftLoad DRAM scratch
        softload_escape_pulse = 0;
        st8(0x104, (uint8_t)(ld8(0x104) & ~0x40u));
    }
    if (!verbose) { fflush(stderr); return; }

    // Dump raw words around a given guest address so it can be identified
    // offline (disassembly, or a title string if it sits near a module's own
    // header) without needing to know RISC OS's kernel data-structure layout
    // here. Used for both the caller (lr) and, for this heap-validate SWI
    // specifically, fp - the register the validation loop at &FC2DE1C0
    // actually walks (its flags word is [fp+0x10]), one step more specific
    // than the caller's own buffer.
    if (getenv("CoreV5TE_LRDUMP")) {
        auto dump = [&](const char *label, uint32_t addr) {
            addr &= ~1u;
            uint32_t start = addr - 256;
            fprintf(stderr, "  LRDUMP around %s=%08X:\n", label, addr);
            for (uint32_t a = start; a <= addr + 32; a += 16) {
                fprintf(stderr, "   %08X:", a);
                char asctext[17]; int ai = 0;
                for (int k = 0; k < 16; k += 4) {
                    bool f2 = false;
                    uint32_t w = jit_read_code(a + (uint32_t) k, f2);
                    if (f2) { fprintf(stderr, " ????????"); asctext[ai++]='?';asctext[ai++]='?';asctext[ai++]='?';asctext[ai++]='?'; continue; }
                    fprintf(stderr, " %08X", w);
                    for (int b = 0; b < 4; b++) {
                        char c = (char) ((w >> (b*8)) & 0xff);
                        asctext[ai++] = (c >= 0x20 && c < 0x7f) ? c : '.';
                    }
                }
                asctext[ai] = '\0';
                fprintf(stderr, "  %s%s\n", asctext, (a <= addr && addr < a+16) ? "  <-- here" : "");
            }
        };
        dump("lr", r_[14]);
        dump("fp", r_[11]);
    }
    fflush(stderr);

    // A kernel trap ("Internal error: ...") is the interesting moment for
    // CoreV5TE_ABTDUMP: the RMA is still intact and the message names the
    // faulting address, but the abort itself may have been taken from a
    // context the DABT filter cannot recognise. Dump here as well.
    if (getenv("CoreV5TE_ABTDUMP") && strstr(msg, "Internal error"))
        abt_dump(0x20000000u, true);
}

// Data abort partway through an LDM/STM.
//
// ARMv5/XScale uses the BASE RESTORED abort model: the base register must hold
// its original value when the abort is taken, so the instruction can simply be
// restarted. This is not academic - RISC OS PROBES for it at boot
// (CPUFlag_BaseRestored, Kernel/s/ARMops) and only enables lazy
// application-space mapping (AMB) if it holds. With laziness on, touching an
// unmapped slot page is NORMAL: the handler maps the page and restarts the
// instruction.
//
// If the base is also in the register list it may already have been loaded, so
// it now holds transferred DATA rather than an address. The restart then reads
// from that wild value and the recoverable page fault becomes a fatal one.
// That is what killed !Paint at &FC1BD48C, in `LDMNEIA R5,{R5,R6}` walking a
// sprite palette across a page boundary. Registers loaded before the abort are
// UNPREDICTABLE per the ARM ARM and are left alone; the base is not optional.
void ARM::abort_block_transfer(int rn, uint32_t base)
{
    write_reg(rn, base);
    take_exception(VEC_DABT, MODE_ABT, r_[15], false);
}

void ARM::op_swi(uint32_t insn)
{
    if (job_worker) {
        guest_swi_ = false;
        if (swi_hook_) swi_hook_(insn & 0xffffff, *this, swi_ctx_);
        return;
    }
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    guest_swi_ = false;
    const uint32_t graphics_swi=(insn&0x00ffffffu)&~0x20000u;
    // Colour selection changes the state for future paths. Each queued
    // operation already owns its colour and geometry. Actual framebuffer
    // accesses, including by guest handlers, still fence in Machine.
    if(graphics_swi!=0x40702 && graphics_swi!=0x40704 &&
       graphics_swi!=0x40743 && graphics_swi!=0x40744 &&
       graphics_swi!=0x61 && graphics_swi!=0x34 &&
       !(graphics_swi==0x2e && (reg(0)&255)==52))bus_.sync_graphics();
    // Native RO5 needs the same opt-in error reporting as SoftLoad. Keep
    // diagnostic reads separate from the SoftLoad recovery machinery.
    static const bool native_errtrace = getenv("CoreV5TE_ERRTRACE") != nullptr;
    if (native_errtrace && !bus_.softload_boot())
        trace_error_swi(insn & 0x00ffffff);
    if (bus_.softload_boot()) {
    // SoftLoad SelectFS log / reissue (SWI &55AA2 = reissue trampoline
    // planted at original SWI+4 after rewriting the call to SelectFS).
    if (((insn & 0x00ffffff) & ~0x20000u) == 0x55AA2u && softload_sel_pending) {
        fprintf(stderr, "  SoftLoad post-hook V=%u r0=%08X r1=%08X (reissue=%u)\n",
                (cpsr_ >> 28) & 1u, r_[0], r_[1], softload_sel_reissue ? 1u : 0u);
        if ((cpsr_ >> 28) & 1u && r_[0] > 0x1000u) {
            fprintf(stderr, "  post-hook errnum=%08X word1=%08X word2=%08X\n",
                    ld32(r_[0]), ld32(r_[0] + 4), ld32(r_[0] + 8));
            char msg[72];
            for (int i = 0; i < 71; i++) {
                uint32_t w = ld32((r_[0] + 4 + (uint32_t)i) & ~3u);
                char c = (char)((w >> (((r_[0] + 4 + i) & 3) * 8)) & 0xff);
                if (c < 32 || c > 126) { msg[i] = 0; break; }
                msg[i] = c;
            }
            msg[71] = 0;
            fprintf(stderr, "  post-hook error: \"%s\"\n", msg);
        }
        // Continue-after-SWI: log return status (V / error), then resume.
        if (!softload_sel_reissue) {
            fprintf(stderr,
                    "  post-SWI %06X return V=%u r0=%08X r1=%08X",
                    softload_sel_sav[2], (cpsr_ >> 28) & 1u,
                    r_[0], r_[1]);
            if (softload_sel_sav[3] == 2 && ((cpsr_ >> 28) & 1u) &&
                r_[0] > 0x1000u) {
                char msg[64];
                for (int i = 0; i < 63; i++) {
                    char c = (char)ld8(r_[0] + 4 + (uint32_t)i);
                    if (c < 32 || c > 126) { msg[i] = 0; break; }
                    msg[i] = c;
                }
                msg[63] = 0;
                fprintf(stderr, " err=\"%s\"", msg);
            }
            fprintf(stderr, "\n");
            if (softload_sel_sav[3] == 2 && softload_sel_sav[2] == 0x41501u) {
                // Dump MessageTrans file block at 0xF70 after OpenFile
                fprintf(stderr, "  [F70]=%08X %08X %08X %08X\n",
                        ld32(0xF70), ld32(0xF74), ld32(0xF78), ld32(0xF7C));
            }
            if (softload_sel_sav[2] == 0x31u) {
                uint32_t list = softload_sel_sav[0];
                uint32_t outb = softload_sel_sav[1];
                // SoftLoad's VDU table on A15 returns nonsense wind limits
                // (seen XWindLimit=3 YWindLimit=3) which clips SpriteOp plots
                // to nothing. Force desktop geometry before SpriteExtend uses
                // the results.
                for (int i = 0; i < 16; i++) {
                    int32_t v = (int32_t)ld32(list + (uint32_t)i * 4u);
                    if (v == -1)
                        break;
                    uint32_t fix = 0;
                    bool do_fix = true;
                    switch (v) {
                    case 1:  fix = 639; break;
                    case 2:  fix = 479; break;
                    case 3:  fix = 255; break;
                    case 4:  fix = 1; break;
                    case 5:  fix = 1; break;
                    case 6:  fix = 640; break;
                    case 7:  fix = 640u * 480u; break;
                    case 9:  fix = 1279; break;
                    case 10: fix = 959; break;
                    case 11: fix = 3; break; // Log2BPP
                    case 12: fix = 3; break; // Log2BPC
                    case 148:
                    case 149:
                        fix = 0;
                        break; // ScreenStart
                    default:
                        do_fix = false;
                        break;
                    }
                    if (do_fix)
                        st32(outb + (uint32_t)i * 4u, fix);
                }
                fprintf(stderr, "  VDU results (tag=%u):", softload_sel_sav[3]);
                for (int i = 0; i < 12; i++) {
                    int32_t v = (int32_t)ld32(list + (uint32_t)i * 4u);
                    if (v == -1) break;
                    fprintf(stderr, " %d=%08X", (int)v,
                            ld32(outb + (uint32_t)i * 4u));
                }
                fprintf(stderr, "\n");
                fflush(stderr);
            }
            if (softload_sel_sav[2] == 0x66u) {
                fprintf(stderr,
                        "  DA result (tag=%u) V=%d r0=%08X r1=%08X r2=%08X "
                        "r3=%08X (reason was %u)\n",
                        softload_sel_sav[3],
                        (cpsr_ >> 28) & 1,
                        r_[0], r_[1], r_[2], r_[3],
                        softload_sel_sav[0]);
                fflush(stderr);
            }
            if (softload_sel_sav[3] == 5 && softload_sel_sav[2] == 0x2Eu) {
                // SoftLoad finished ic_task PlotSprite — stamp labels, lock
                // SoftLoad-painted bar, leave Redraw before border/Font smash.
                softload_ibar_paint_labels(*this);
                bus_.softload_lock_iconbar_fb(true);
                softload_ibar_redrawing = false;
                fprintf(stderr,
                        "  SoftLoad IBar SoftLoad-PlotSprite done V=%u — "
                        "lock fb, PollIdle\n",
                        (cpsr_ >> 28) & 1u);
                st32(softload_sel_swi + 4, softload_sel_next);
                softload_sel_pending = false;
                softload_recover_desktop_poll();
                branched_ = true;
                cpsr_ &= ~(1u << 28);
                return;
            }
        }
        st32(softload_sel_swi + 4, softload_sel_next); // restore SWI+4
        if (softload_sel_reissue) {
            fprintf(stderr,
                    "  SelectFS done; reissue FSControl r0=%u (pw+4C=%08X)\n",
                    softload_sel_sav[0],
                    softload_fileswitch_pw ? ld32(softload_fileswitch_pw + 0x4Cu)
                                           : 0u);
            r_[0] = softload_sel_sav[0];
            r_[1] = softload_sel_sav[1];
            r_[2] = softload_sel_sav[2];
            r_[3] = softload_sel_sav[3];
            r_[15] = softload_sel_swi; // re-execute original SWI
            cpsr_ &= ~(1u << 28);
        } else {
            r_[15] = softload_sel_swi + 4;
        }
        branched_ = true;
        softload_sel_pending = false;
        return;
    }
    // SoftLoad unused-SWI handler entry (0380A43C): r11 holds the SWI number.
    // Deferred trampoline planted after AddFS (see FStab hook).
    if (((insn & 0x00ffffff) & ~0x20000u) == 0x55AA5u && softload_nosuch_patched) {
        const uint32_t miss = r_[11] & 0x00ffffffu;
        if (softload_nosuch_logs < 16) {
            softload_nosuch_logs++;
            fprintf(stderr,
                    "  NoSuchSWI handler: SWI &%06X r0=%08X r1=%08X r9=%08X "
                    "r12=%08X lr=%08X sp=%08X lastSWI=%06X\n",
                    miss, r_[0], r_[1], r_[9], r_[12], r_[14], r_[13],
                    softload_last_swi);
            fprintf(stderr, "    regs r2-r8:");
            for (int i = 2; i <= 8; i++)
                fprintf(stderr, " %08X", r_[i]);
            fprintf(stderr, "\n    [sp]:");
            for (int i = 0; i < 8; i++)
                fprintf(stderr, " %08X", ld32(r_[13] + (uint32_t) i * 4u));
            fprintf(stderr, "\n");
        }
        // Emulate the replaced STMFD sp!,{r1-r4,lr} and continue at +4.
        uint32_t sp = r_[13] - 20u;
        st32(sp + 0u, r_[1]);
        st32(sp + 4u, r_[2]);
        st32(sp + 8u, r_[3]);
        st32(sp + 12u, r_[4]);
        st32(sp + 16u, r_[14]);
        r_[13] = sp;
        r_[15] = 0x0380A440u;
        branched_ = true;
        return;
    }
    // SoftLoad iconbar icon fixup after CreateIcon veneer (&55AA8).
    // SoftLoad's -5/-7 path stores non-clipping bboxes; rewrite window-relative
    // 68×68 slots and mark unrecognised head slots deleted so paint skips them.
    if (((insn & 0x00ffffff) & ~0x20000u) == 0x55AA8u) {
        uint32_t ws = r_[12];
        uint32_t ib = (ws >= 0x01000000u && ws < 0x08000000u)
                          ? ld32(ws + 0x1E8u)
                          : 0;
        uint32_t obj = ib ^ 0x40000001u;
        if (ld32(obj) == 0x646E6957u) {
            uint32_t nic = ld32(obj + 0x114u);
            uint32_t head = ld32(obj + 0x10u);
            int32_t x_left = 8;
            int32_t x_right = 1280 - 76;
            fprintf(stderr,
                    "  SoftLoad &55AA8 fixup icons hwnd=%08X nic=%u "
                    "head=%08X\n",
                    ib, nic, head);
            for (uint32_t i = 0; i < nic && i < 32u; i++) {
                uint32_t icn = head + i * 0x20u;
                uint32_t flags = ld32(icn + 0x10u);
                char spr[16];
                spr[0] = 0;
                if (flags & 0x100u) {
                    uint32_t tptr = ld32(icn + 0x14u);
                    uint32_t val = ld32(icn + 0x18u);
                    if (val >= 0x01000000u && val < 0x08000000u &&
                        ld8(val) == (uint8_t)'S') {
                        for (int k = 0; k < 12; k++) {
                            char c = (char)ld8(val + 1u + (uint32_t)k);
                            spr[k] = c;
                            spr[k + 1] = 0;
                            if (!c)
                                break;
                        }
                    } else if (tptr >= 0x01E80700u && tptr < 0x01E80900u) {
                        // Veneer validation may sit at text*+16 (see plant).
                        uint32_t val2 = tptr + 16u;
                        if (ld8(val2) == (uint8_t)'S') {
                            for (int k = 0; k < 12; k++) {
                                char c = (char)ld8(val2 + 1u + (uint32_t)k);
                                spr[k] = c;
                                spr[k + 1] = 0;
                                if (!c)
                                    break;
                            }
                        }
                    }
                    (void)tptr;
                } else if (flags & 2u) {
                    for (int k = 0; k < 12; k++) {
                        char c = (char)ld8(icn + 0x14u + (uint32_t)k);
                        spr[k] = (c >= 32) ? c : 0;
                        spr[k + 1] = 0;
                        if (c < 32)
                            break;
                    }
                }
                bool ours = false;
                int32_t x0 = x_left;
                if (!strcmp(spr, "harddisc")) {
                    ours = true;
                    x0 = 8;
                } else if (!strcmp(spr, "network")) {
                    ours = true;
                    x0 = 8 + 76;
                } else if (!strcmp(spr, "discs")) {
                    ours = true;
                    x0 = 8 + 152;
                } else if (!strcmp(spr, "ic_task")) {
                    ours = true;
                    x0 = x_right;
                }
                fprintf(stderr,
                        "    icon[%u] @%08X flags=%08X bbox=%d,%d,%d,%d "
                        "spr=\"%s\"%s\n",
                        i, icn, flags, (int)ld32(icn), (int)ld32(icn + 4),
                        (int)ld32(icn + 8), (int)ld32(icn + 12), spr,
                        ours ? " -> fix" : " -> del");
                if (ours) {
                    st32(icn + 0x00u, (uint32_t)x0);
                    st32(icn + 0x04u, 0u);
                    st32(icn + 0x08u, (uint32_t)(x0 + 68));
                    st32(icn + 0x0Cu, 68u);
                    st32(icn + 0x10u, flags & ~0x800000u);
                    fprintf(stderr,
                            "      wrote bbox %d,0,%d,68 flags=%08X\n",
                            x0, x0 + 68, flags & ~0x800000u);
                } else {
                    st32(icn + 0x10u, flags | 0x800000u);
                }
            }
            // Chrome leaves ws+0x140 as a thin band (y≈182..188) that misses
            // icon bboxes (y≈0..92). Widen clip so 51B8 does not early-out.
            st32(ws + 0x140u, 0u);
            st32(ws + 0x144u, 0u);
            st32(ws + 0x148u, 0x500u);
            st32(ws + 0x14Cu, 0x400u);
            fprintf(stderr,
                    "  SoftLoad &55AA8 clip -> 0,0,1280,1024\n");
        }
        softload_ibar_redrawing = true;
        cpsr_ &= ~(1u << 28);
        return;
    }
    // Before SoftLoad icon paint (was BL 4628): chrome reflows icon coords
    // during Redraw, so re-apply bbox fixup + full clip, then enter 4628.
    if (((insn & 0x00ffffff) & ~0x20000u) == 0x55AA9u) {
        uint32_t ws = r_[12];
        uint32_t ib = (ws >= 0x01000000u && ws < 0x08000000u)
                          ? ld32(ws + 0x1E8u)
                          : 0;
        uint32_t obj = ib ^ 0x40000001u;
        if (ld32(obj) == 0x646E6957u) {
            uint32_t nic = ld32(obj + 0x114u);
            uint32_t head = ld32(obj + 0x10u);
            int32_t x_right = 1280 - 76;
            static int pre_paint_log;
            if (pre_paint_log < 4) {
                pre_paint_log++;
                fprintf(stderr,
                        "  SoftLoad &55AA9 pre-paint fixup nic=%u head=%08X\n",
                        nic, head);
            }
            softload_ibar_spr_i = 0;
            softload_ibar_spr_names[0] = softload_ibar_spr_names[1] =
                softload_ibar_spr_names[2] = softload_ibar_spr_names[3] = 0;
            for (uint32_t i = 0; i < nic && i < 32u; i++) {
                uint32_t icn = head + i * 0x20u;
                uint32_t flags = ld32(icn + 0x10u);
                char spr[16];
                spr[0] = 0;
                uint32_t spr_ptr = 0;
                if (flags & 0x100u) {
                    uint32_t tptr = ld32(icn + 0x14u);
                    uint32_t val = ld32(icn + 0x18u);
                    if (val >= 0x01000000u && val < 0x08000000u &&
                        ld8(val) == (uint8_t)'S') {
                        spr_ptr = val + 1u;
                        for (int k = 0; k < 12; k++) {
                            char c = (char)ld8(spr_ptr + (uint32_t)k);
                            spr[k] = c;
                            spr[k + 1] = 0;
                            if (!c)
                                break;
                        }
                    } else if (tptr >= 0x01E80700u && tptr < 0x01E80900u) {
                        uint32_t val2 = tptr + 16u;
                        if (ld8(val2) == (uint8_t)'S') {
                            spr_ptr = val2 + 1u;
                            for (int k = 0; k < 12; k++) {
                                char c = (char)ld8(spr_ptr + (uint32_t)k);
                                spr[k] = c;
                                spr[k + 1] = 0;
                                if (!c)
                                    break;
                            }
                        }
                    }
                } else if (flags & 2u) {
                    spr_ptr = icn + 0x14u;
                    for (int k = 0; k < 12; k++) {
                        char c = (char)ld8(spr_ptr + (uint32_t)k);
                        spr[k] = (c >= 32) ? c : 0;
                        spr[k + 1] = 0;
                        if (c < 32)
                            break;
                    }
                }
                int32_t x0 = 8;
                bool ours = false;
                int slot = -1;
                if (!strcmp(spr, "harddisc")) {
                    ours = true;
                    x0 = 8;
                    slot = 0;
                } else if (!strcmp(spr, "network")) {
                    ours = true;
                    x0 = 8 + 76;
                    slot = 1;
                } else if (!strcmp(spr, "discs")) {
                    ours = true;
                    x0 = 8 + 152;
                    slot = 2;
                } else if (!strcmp(spr, "ic_task")) {
                    ours = true;
                    x0 = x_right;
                    slot = 3;
                }
                if (ours) {
                    st32(icn + 0x00u, (uint32_t)x0);
                    st32(icn + 0x04u, 0u);
                    st32(icn + 0x08u, (uint32_t)(x0 + 68));
                    st32(icn + 0x0Cu, 68u);
                    st32(icn + 0x10u, flags & ~0x800000u);
                    if (slot >= 0 && spr_ptr)
                        softload_ibar_spr_names[slot] = spr_ptr;
                    if (pre_paint_log <= 4) {
                        fprintf(stderr,
                                "      &55AA9 wrote %d,0,%d,68 "
                                "readback %08X %08X %08X %08X spr=%08X\n",
                                x0, x0 + 68, ld32(icn), ld32(icn + 4u),
                                ld32(icn + 8u), ld32(icn + 12u), spr_ptr);
                    }
                } else if (!(flags & 0x800000u)) {
                    st32(icn + 0x10u, flags | 0x800000u);
                }
            }
            st32(ws + 0x140u, 0u);
            st32(ws + 0x144u, 0u);
            st32(ws + 0x148u, 0x500u);
            st32(ws + 0x14Cu, 0x400u);
            // Veneer validation strings: Sname at 01E80710/738/760; ic_task
            // lives in the CreateIcon block data at 01E805D0.
            if (!softload_ibar_spr_names[0])
                softload_ibar_spr_names[0] = 0x01E80711u;
            if (!softload_ibar_spr_names[1])
                softload_ibar_spr_names[1] = 0x01E80739u;
            if (!softload_ibar_spr_names[2])
                softload_ibar_spr_names[2] = 0x01E80761u;
            if (!softload_ibar_spr_names[3])
                softload_ibar_spr_names[3] = 0x01E805D0u;
        }
        softload_ibar_redrawing = true;
        r_[14] = 0x03BC0548u; // return as if BL 4628
        r_[15] = 0x03BC4628u;
        branched_ = true;
        cpsr_ &= ~(1u << 28);
        return;
    }
    // After SoftLoad LDM of icon bbox: force on-screen r6-r9 so SpriteOp
    // plots into the iconbar instead of encoded off-screen coords.
    if (((insn & 0x00ffffff) & ~0x20000u) == 0x55AAAu) {
        uint32_t icn = r_[10];
        int32_t x0 = 8, y0 = 0, x1 = 76, y1 = 68;
        if (icn >= 0x01000000u && icn < 0x08000000u) {
            uint32_t flags = ld32(icn + 0x10u);
            char spr[16];
            spr[0] = 0;
            if (flags & 0x100u) {
                uint32_t val = ld32(icn + 0x18u);
                if (val >= 0x01000000u && val < 0x08000000u &&
                    ld8(val) == (uint8_t)'S') {
                    for (int k = 0; k < 12; k++) {
                        char c = (char)ld8(val + 1u + (uint32_t)k);
                        spr[k] = c;
                        spr[k + 1] = 0;
                        if (!c)
                            break;
                    }
                }
            } else if (flags & 2u) {
                for (int k = 0; k < 12; k++) {
                    char c = (char)ld8(icn + 0x14u + (uint32_t)k);
                    spr[k] = (c >= 32) ? c : 0;
                    spr[k + 1] = 0;
                    if (c < 32)
                        break;
                }
            }
            if (!strcmp(spr, "harddisc")) {
                x0 = 8;
                x1 = 76;
            } else if (!strcmp(spr, "network")) {
                x0 = 84;
                x1 = 152;
            } else if (!strcmp(spr, "discs")) {
                x0 = 160;
                x1 = 228;
            } else if (!strcmp(spr, "ic_task")) {
                x0 = 1204;
                x1 = 1272;
            }
            // Also rewrite the icon block so later paths see plain coords.
            st32(icn + 0x00u, (uint32_t)x0);
            st32(icn + 0x04u, (uint32_t)y0);
            st32(icn + 0x08u, (uint32_t)x1);
            st32(icn + 0x0Cu, (uint32_t)y1);
        }
        // SoftLoad would ADD window origin (r4,r5) to the LDM'd bbox;
        // keep that so SpriteOp lands in the iconbar, not at (8,0).
        int32_t ox = (int32_t)r_[4], oy = (int32_t)r_[5];
        int32_t sx0 = x0 + ox, sy0 = y0 + oy, sx1 = x1 + ox, sy1 = y1 + oy;
        static int bb_log;
        if (bb_log < 8) {
            bb_log++;
            fprintf(stderr,
                    "  SoftLoad &55AAA bbox spr -> %d,%d,%d,%d "
                    "(origin %d,%d; was r6-9 %d,%d,%d,%d)\n",
                    sx0, sy0, sx1, sy1, ox, oy, (int)r_[6], (int)r_[7],
                    (int)r_[8], (int)r_[9]);
        }
        r_[6] = (uint32_t)sx0;
        r_[7] = (uint32_t)sy0;
        r_[8] = (uint32_t)sx1;
        r_[9] = (uint32_t)sy1;
        softload_ibar_plot_x = sx0;
        softload_ibar_plot_y = sy0;
        softload_ibar_plot_xy_valid = true;
        // Skip the three remaining ADDs at 46F0-46F8 (origin already applied).
        // SoftLoad would otherwise double-add r4/r5 and corrupt the bbox.
        r_[15] = 0x03BC46FCu; // BL 5194
        branched_ = true;
        cpsr_ &= ~(1u << 28);
        return;
    }
    // SoftLoad screen-addr (03817160): LDM Ymax/stride from VDU often sees
    // Ymax≈7 after broken wind limits → PlotSprite lands at top of FB.
    // Force 640×480 geometry for the MLA that follows.
    if (((insn & 0x00ffffff) & ~0x20000u) == 0x55AABu) {
        uint32_t vdu = r_[12];
        r_[7] = 479u;
        r_[8] = 640u;
        softload_fix_vdu_graphics_mode(*this, vdu);
        static int geom_log;
        if (geom_log < 8) {
            geom_log++;
            fprintf(stderr,
                    "  SoftLoad &55AAB screen geom Ymax=479 stride=640 "
                    "vdu=%08X [+A4]=%u\n",
                    vdu, ld32((vdu >= 0x1000u && vdu < 0x08000000u)
                                  ? vdu + 0xA4u
                                  : 0x10A4u));
        }
        cpsr_ &= ~(1u << 28);
        return;
    }
    static const bool swi_hist = getenv("CoreV7_SWIHIST") != nullptr;
    if (swi_hist) {   // which SWIs dominate (find a busy-wait's poll)
        static std::unordered_map<uint32_t, uint64_t> hist;
        static thread_local uint64_t total = 0;
        hist[(insn & 0x00ffffff) & ~0x20000u]++;
        if ((++total % 2000000) == 0) {
            std::vector<std::pair<uint32_t, uint64_t>> v(hist.begin(), hist.end());
            std::sort(v.begin(), v.end(), [](auto& a, auto& b){ return a.second > b.second; });
            fprintf(stderr, "  SWIHIST @%lluM:", (unsigned long long)(total / 1000000));
            for (int i = 0; i < 8 && i < (int) v.size(); i++)
                fprintf(stderr, " %06X=%llu", v[i].first, (unsigned long long) v[i].second);
            fprintf(stderr, "\n");
        }
    }
    trace_error_swi(insn & 0x00ffffff);
    softload_last_swi = (insn & 0x00ffffff) & ~0x20000u;
    softload_swi_ring[softload_swi_ring_i++ & 7] = softload_last_swi;
    // SoftLoad Wimp_CommandWindow (&400EF): caller at 03BBBE0C does
    // MVNVC r0,#0 then SWIVC — SoftLoad then RSCSNE-transforms -1 into
    // reason 2 (quiet success) AFTER validating [ws+0x1E0]. That handle is
    // often stale/corrupt under our Tools/heap relocate path, so the
    // no-op -1/2 cases raise "Illegal window handle" and abort Desktop.
    // Emulate the no-op reasons here; leave 0/1 (real open/close) to guest.
    if (softload_seen_banter && softload_last_swi == 0x400EFu &&
        (r_[0] == 0xFFFFFFFFu || r_[0] == 2u)) {
        static int cw_nop_log;
        if (cw_nop_log < 8) {
            cw_nop_log++;
            fprintf(stderr,
                    "  SoftLoad CommandWindow nop r0=%08X pc=%08X "
                    "(skip guest validate)\n",
                    r_[0], r_[15]);
        }
        cpsr_ &= ~(1u << 28); // V clear = success
        return;
    }
    // (Iconbar CreateIcon hwnd=-16 previously stubbed; Tools heap reserve
    // removed the Claim/Tools overlap that made extent-walk spin — SoftLoad
    // now creates real iconbar icons.)
    {
        if (softload_seen_banter &&
            (softload_last_swi == 0x400C7u || softload_last_swi == 0x400E1u)) {
            if (!softload_seen_poll) {
                softload_seen_poll = true;
                fprintf(stderr, "  SoftLoad Wimp_Poll/Idle %06X r0=%08X pc=%08X\n",
                        softload_last_swi, r_[0], r_[15]);
            }
        }
        // PollIdle: guest hangs (wanders to ~01AA38C0). Push Desktop's
        // deadline at [ws+0x124] forward so the post-poll BCS path
        // (03BDA5A0 → 03BDA628) is not taken; that path wild-PCs on A15.
        // Once: inject Redraw_Window_Request for iconbar (-16). CreateIcon
        // already ran; without a redraw event SoftLoad never paints the bar.
        if (softload_seen_banter && softload_last_swi == 0x400E1u) {
            static int pi_log;
            static int pi_ibar_redraw;
            if (r_[1] >= 0x150u && r_[1] < 0x08000000u) {
                uint32_t dws = r_[1] - 0x150u;
                st32(dws + 0x124u, 0x7FFFFFFFu);
            }
            if (pi_ibar_redraw < 3 && r_[1] >= 0x100u &&
                r_[1] < 0x08000000u) {
                bus_.set_softload_screen_guard(true);
                bus_.set_softload_screen_guard_bytes(640u * 480u);
                softload_host_fill_tile_gaps(*this);
                uint32_t wimp_ws = (softload_tools_ram_area >= 0x864u)
                                       ? softload_tools_ram_area - 0x864u
                                       : 0;
                uint32_t ib =
                    (wimp_ws >= 0x01000000u) ? ld32(wimp_ws + 0x1E8u) : 0;
                // SoftLoad checkhandle: EOR r10,r10,r10 LSL#30; BIC #C0000000
                // then LDR [r10] expecting "Wind". hwnd with bit0 set (e.g.
                // 421E6829) yields an unaligned object ptr → BadHandle.
                if (ib > 0x01000000u && ib < 0x08000000u && (ib & 1u)) {
                    uint32_t fixed = ib & ~1u;
                    fprintf(stderr,
                            "  SoftLoad fix iconbar hwnd %08X -> %08X "
                            "(word-align for checkhandle)\n",
                            ib, fixed);
                    ib = fixed;
                    st32(wimp_ws + 0x1E8u, ib);
                }
                // First PollIdle: if SoftLoad never built the iconbar Wind
                // ([ws+0x1E8]==0 from NoTemplate), call SoftLoad's create at
                // 03BCC130 now that WindowManager:→Resources: File rewrite is
                // live. On success SoftLoad stores the hwnd; next PollIdle
                // can Redraw for SoftLoad-native paint.
                if (pi_ibar_redraw == 0 && wimp_ws >= 0x01000000u &&
                    (ib == 0 || ib == 0xFFFFFFFFu)) {
                    pi_ibar_redraw = 1;
                    const uint32_t ret_v = 0x01E80200u;
                    auto b_imm = [](uint32_t from, uint32_t to) -> uint32_t {
                        int32_t imm =
                            (int32_t)((int64_t)to - ((int64_t)from + 8)) / 4;
                        return 0xEA000000u | ((uint32_t)imm & 0x00FFFFFFu);
                    };
                    st32(ret_v + 0x00u, 0x558C01E8u); // STRVC r0,[r12,#0x1E8]
                    st32(ret_v + 0x04u, 0xE3A00000u); // MOV r0,#0
                    st32(ret_v + 0x08u, b_imm(ret_v + 0x08u, 0x03BDA578u));
                    r_[12] = wimp_ws;
                    r_[0] = 0x03BCC128u; // "iconbar"
                    r_[2] = 0;
                    r_[3] = 0;
                    r_[14] = ret_v;
                    if (r_[13] < 0x01000000u || r_[13] >= 0x08000000u ||
                        (r_[13] & 3u))
                        r_[13] = 0x021B5FF4u;
                    fprintf(stderr,
                            "  SoftLoad PollIdle -> force iconbar create "
                            "ws=%08X pc→03BCC130\n",
                            wimp_ws);
                    r_[15] = 0x03BCC130u;
                    cpsr_ &= ~(1u << 28);
                    // Direct r_[15]= does not set branched_; without it
                    // step() restores PC to SWI+4 and the jump is lost.
                    branched_ = true;
                    return;
                }
                // SoftLoad-native: CreateIcon Core V1 cluster then Redraw.
                if (pi_ibar_redraw <= 1 && ib != 0 && ib != 0xFFFFFFFFu) {
                    pi_ibar_redraw = 2;
                    softload_ibar_icons_planted = true;
                    bus_.softload_lock_iconbar_fb(false);
                    // SoftLoad CreateIcon does CMP hwnd,[ws+0x114] / BCS fail.
                    // After TaskManager smash recover that slot is 0, so every
                    // hwnd (including the iconbar Wind) is "illegal". SoftLoad
                    // Desktop uses -16 because with limit=-1, unsigned -1 is
                    // rejected but -16/-2 and real hwnds pass.
                    if (ld32(wimp_ws + 0x114u) == 0) {
                        st32(wimp_ws + 0x114u, 0xFFFFFFFFu);
                        fprintf(stderr,
                                "  SoftLoad fix [ws+0x114] 0 -> -1 "
                                "(CreateIcon hwnd limit)\n");
                    }
                    // OwnerWindow TEQs [ws+0x330] against [window+4]. Match
                    // the window's token exactly (often 0 for SoftLoad's
                    // iconbar Wind). Forging SVC CPSR mismatches → Illegal hwnd.
                    {
                        uint32_t obj = ib ^ 0x40000001u;
                        uint32_t wtok =
                            (ld32(obj) == 0x646E6957u) ? ld32(obj + 4u) : 0;
                        uint32_t t328 = ld32(wimp_ws + 0x328u);
                        uint32_t t330 = ld32(wimp_ws + 0x330u);
                        fprintf(stderr,
                                "  SoftLoad [ws+328]=%08X [ws+330]=%08X "
                                "Wind+4=%08X -> sync token\n",
                                t328, t330, wtok);
                        st32(wimp_ws + 0x328u, wtok);
                        st32(wimp_ws + 0x330u, wtok);
                    }
                    // SoftLoad RedrawWindow LDM {ip,pc} via [ws+0xBC0] (at
                    // 03BC0568) is corrupt on A15 and kills the paint under
                    // JIT (step hooks never see it). Patch to fall through.
                    {
                        auto b_imm = [](uint32_t from, uint32_t to) -> uint32_t {
                            int32_t imm =
                                (int32_t)((int64_t)to - ((int64_t)from + 8)) /
                                4;
                            return 0xEA000000u |
                                   ((uint32_t)imm & 0x00FFFFFFu);
                        };
                        uint32_t old = ld32(0x03BC0568u);
                        uint32_t want = b_imm(0x03BC0568u, 0x03BC056Cu);
                        if (old != want) {
                            st32(0x03BC0568u, want);
                            fprintf(stderr,
                                    "  SoftLoad patch Redraw filter LDM "
                                    "%08X -> B 03BC056C\n",
                                    old);
                        }
                        old = ld32(0x03BC064Cu);
                        want = b_imm(0x03BC064Cu, 0x03BC0650u);
                        if (old != want) {
                            st32(0x03BC064Cu, want);
                            fprintf(stderr,
                                    "  SoftLoad patch Redraw filter2 LDM "
                                    "%08X -> B 03BC0650\n",
                                    old);
                        }
                        // bleq OS_Pointer path (03BC6A34) zeros CPSR on A15;
                        // skip straight to the popeq at 03BC0668.
                        old = ld32(0x03BC0664u);
                        if ((old & 0x0F000000u) == 0x0B000000u) {
                            st32(0x03BC0664u, 0xE1A00000u); // NOP
                            fprintf(stderr,
                                    "  SoftLoad patch skip OS_Pointer "
                                    "bleq %08X -> NOP\n",
                                    old);
                        }
                        // After chrome, SoftLoad stores reason=5 and enters
                        // 0530; bit0 forces the empty-queue SetColour exit.
                        // Reason 4 (& bit0 clear) takes bl 4628 — icon paint.
                        old = ld32(0x03BBFD7Cu);
                        if (old == 0xE3A0E005u) { // MOV lr,#5
                            st32(0x03BBFD7Cu, 0xE3A0E004u); // MOV lr,#4
                            fprintf(stderr,
                                    "  SoftLoad patch Redraw reason "
                                    "5 -> 4 (icon paint path)\n");
                        }
                        // Force icon-paint fall-through even if reason still
                        // has bit0 (JIT may have cached MOV #5).
                        old = ld32(0x03BC0540u);
                        if ((old & 0xFF000000u) == 0x1A000000u) { // BNE
                            st32(0x03BC0540u, 0xE1A00000u); // NOP
                            fprintf(stderr,
                                    "  SoftLoad patch Redraw bne-SetColour "
                                    "%08X -> NOP (always icon paint)\n",
                                    old);
                        }
                        // Empty-queue exit: OS_SetColour then EQ-return. The
                        // SWI stub under JIT still leaves CPSR/SP smashed
                        // (pc=0004CFA0). Skip straight to r0=0 / pop return.
                        old = ld32(0x03BC05F8u);
                        if (old == 0xE3A00005u) { // MOV r0,#5
                            st32(0x03BC05F8u, 0xE3A00000u); // MOV r0,#0
                            // B 03BC0654 from 05FC: imm=(0654-(05FC+8))/4=0x14
                            st32(0x03BC05FCu, 0xEA000014u);
                            fprintf(stderr,
                                    "  SoftLoad patch skip SetColour "
                                    "empty-queue -> r0=0 / B 0654\n");
                        }
                        // Icon paint gate: replace BL 4628 with host SWI that
                        // re-asserts a full clip (chrome leaves a thin band)
                        // then enters SoftLoad 4628.
                        old = ld32(0x03BC0544u);
                        if ((old & 0x0F000000u) == 0x0B000000u) {
                            st32(0x03BC0544u, 0xEF055AA9u); // SWI &55AA9
                            fprintf(stderr,
                                    "  SoftLoad patch BL 4628 %08X -> "
                                    "SWI &55AA9 (clip+paint)\n",
                                    old);
                        }
                        // Icon paint 52D8 starts with BL 504C (indirected
                        // border/font) which Plot/WriteC-smashes CPSR before
                        // SpriteOp. Skip so 5F34 sprite path can run.
                        old = ld32(0x03BC52E4u);
                        if ((old & 0x0F000000u) == 0x0B000000u) {
                            st32(0x03BC52E4u, 0xE1A00000u); // NOP
                            fprintf(stderr,
                                    "  SoftLoad patch skip icon border "
                                    "BL 504C %08X -> NOP\n",
                                    old);
                        }
                        // SoftLoad re-encodes icon bboxes from the priority
                        // list after our fixup; clip test at 51B8 then
                        // early-outs. NOP so icon paint always proceeds.
                        old = ld32(0x03BC51B8u);
                        if (old != 0xE1A00000u) {
                            st32(0x03BC51B8u, 0xE1A00000u); // NOP
                            fprintf(stderr,
                                    "  SoftLoad patch skip icon clip "
                                    "early-out %08X -> NOP\n",
                                    old);
                        }
                        // After LDM of icon bbox SoftLoad ADDs origin using
                        // encoded coords → off-screen plots. Replace ADDs
                        // with host SWI that sets window-local r6-r9.
                        old = ld32(0x03BC46ECu);
                        if (old == 0xE0866004u) { // ADD r6,r6,r4
                            st32(0x03BC46ECu, 0xEF055AAAu); // SWI &55AAA
                            st32(0x03BC46F0u, 0xE1A00000u);
                            st32(0x03BC46F4u, 0xE1A00000u);
                            st32(0x03BC46F8u, 0xE1A00000u);
                            fprintf(stderr,
                                    "  SoftLoad patch icon bbox ADDs -> "
                                    "SWI &55AAA\n");
                        }
                        // SoftLoad PlotSprite screen-addr LDM Ymax/stride.
                        old = ld32(0x03817160u);
                        if (old == 0xE8970180u) { // LDM r7,{r7,r8}
                            st32(0x03817160u, 0xEF055AABu); // SWI &55AAB
                            fprintf(stderr,
                                    "  SoftLoad patch screen-addr LDM -> "
                                    "SWI &55AAB (force 640x480)\n");
                        }
                        // SoftLoad OS_Plot helper (&119) at 03815B00 returns
                        // into WriteC VDU 25,x;y; — that WriteC path zeros
                        // CPSR on A15. Skip the stream; LDMVC return at 15B28.
                        old = ld32(0x03815B04u);
                        if (old != 0xEA000007u) {
                            st32(0x03815B04u, 0xEA000007u); // B 03815B28
                            fprintf(stderr,
                                    "  SoftLoad patch Plot&119 skip WriteC "
                                    "%08X -> B 03815B28\n",
                                    old);
                        }
                        fprintf(stderr,
                                "  SoftLoad Redraw patches: FD7C=%08X "
                                "0540=%08X 05F8=%08X 05FC=%08X 52E4=%08X\n",
                                ld32(0x03BBFD7Cu), ld32(0x03BC0540u),
                                ld32(0x03BC05F8u), ld32(0x03BC05FCu),
                                ld32(0x03BC52E4u));
                    }
                    softload_enqueue_ibar_redraw_rect(*this, wimp_ws);
                    uint32_t v =
                        softload_plant_ibar_createicon_veneer(*this, ib);
                    if (r_[13] < 0x01000000u || r_[13] >= 0x08000000u ||
                        (r_[13] & 3u))
                        r_[13] = 0x021B5FF4u;
                    // SoftLoad Wimp CreateIcon reads workspace from r12.
                    r_[12] = wimp_ws;
                    softload_desktop_r12 = wimp_ws;
                    softload_swi_trace = 200; // capture CreateIcon + Redraw/GetRect
                    if (pi_log < 8) {
                        pi_log++;
                        fprintf(stderr,
                                "  SoftLoad PollIdle -> CreateIcon veneer "
                                "hwnd=%08X @%08X r12=%08X "
                                "[ws+114]=%08X [ws+1E8]=%08X "
                                "Wind=%08X\n",
                                ib, v, wimp_ws, ld32(wimp_ws + 0x114u),
                                ld32(wimp_ws + 0x1E8u),
                                ld32(ib ^ 0x40000001u));
                    }
                    r_[15] = v;
                    cpsr_ &= ~(1u << 28);
                    branched_ = true;
                    return;
                }
                pi_ibar_redraw = 3;
                if (!softload_ibar_icons_planted) {
                    softload_host_paint_iconbar(*this);
                    bus_.softload_lock_iconbar_fb(true);
                    if (pi_log < 8) {
                        pi_log++;
                        fprintf(stderr,
                                "  SoftLoad PollIdle -> host chrome fallback "
                                "(SoftLoad hwnd=%08X ws=%08X)\n",
                                ib, wimp_ws);
                    }
                } else if (pi_log < 8) {
                    pi_log++;
                    fprintf(stderr,
                            "  SoftLoad PollIdle -> SoftLoad-native icons "
                            "planted hwnd=%08X\n",
                            ib);
                    for (int i = 0; i < 4; i++) {
                        uint32_t rr = 0x01E811C0u + (uint32_t)i * 8u;
                        uint32_t er = ld32(rr);
                        char emsg[64];
                        emsg[0] = 0;
                        if (er >= 0x01000000u && er < 0x08000000u) {
                            for (int k = 0; k < 60; k++) {
                                char c = (char)ld8(er + 4u + (uint32_t)k);
                                if (c < 32) { emsg[k] = 0; break; }
                                emsg[k] = c;
                                emsg[k + 1] = 0;
                            }
                        }
                        fprintf(stderr,
                                "    CreateIcon[%d] r0=%08X cpsr=%08X V=%u "
                                "err=%08X \"%s\"\n",
                                i, er, ld32(rr + 4u),
                                (ld32(rr + 4u) >> 28) & 1u,
                                (er >= 0x1000u) ? ld32(er) : 0u, emsg);
                    }
                    uint32_t iobj = ib ^ 0x40000001u;
                    if (ld32(iobj) == 0x646E6957u) {
                        uint32_t nic = ld32(iobj + 0x114u);
                        uint32_t head = ld32(iobj + 0x10u);
                        fprintf(stderr,
                                "    iconbar obj=%08X nic=%08X head=%08X "
                                "bg=%08X y0=%d y1=%d\n",
                                iobj, nic, head, ld32(iobj + 0x100u),
                                (int)ld32(iobj + 0x20u),
                                (int)ld32(iobj + 0x28u));
                        fprintf(stderr, "    icon0 raw:");
                        for (int bi = 0; bi < 80; bi += 4)
                            fprintf(stderr, " %08X",
                                    ld32(head + (uint32_t)bi));
                        fprintf(stderr, "\n");
                        for (uint32_t aa = 0x01E80500u; aa < 0x01E80700u;
                             aa += 4) {
                            char buf[13];
                            for (int k = 0; k < 12; k++)
                                buf[k] = (char)ld8(aa + (uint32_t)k);
                            buf[12] = 0;
                            if (buf[0] >= 32 && buf[0] < 127)
                                fprintf(stderr, "    data[%08X]=\"%.12s\"\n",
                                        aa, buf);
                        }
                        int hits = 0;
                        for (uint32_t aa = 0x02200000u;
                             aa < 0x02300000u && hits < 32; aa += 4) {
                            static const char* wants[] = {
                                "harddisc", "network", "discs", "ic_task",
                                ":0", "Net", "Discs"};
                            for (const char* want : wants) {
                                bool ok = true;
                                for (int k = 0; k < 12; k++) {
                                    char c = (char)ld8(aa + (uint32_t)k);
                                    char w = want[k];
                                    if (!w) {
                                        if (c)
                                            ok = false;
                                        break;
                                    }
                                    if (c != w) {
                                        ok = false;
                                        break;
                                    }
                                }
                                if (ok) {
                                    hits++;
                                    fprintf(stderr,
                                            "    found \"%s\" at %08X\n",
                                            want, aa);
                                    uint32_t base = aa - 0x130u;
                                    fprintf(stderr, "      iconbase %08X:",
                                            base);
                                    for (int bi = 0; bi < 64; bi += 4)
                                        fprintf(stderr, " %08X",
                                                ld32(base + (uint32_t)bi));
                                    fprintf(stderr, "\n");
                                }
                            }
                        }
                        fprintf(stderr,
                                "    sprite-name hits=%d [ws+134]=%08X "
                                "[ws+1F0]=%08X [ws+204]=%08X\n",
                                hits, ld32(wimp_ws + 0x134u),
                                ld32(wimp_ws + 0x1F0u),
                                ld32(wimp_ws + 0x204u));
                        for (uint32_t off : {0x1F0u, 0x204u}) {
                            uint32_t ip = ld32(wimp_ws + off);
                            fprintf(stderr, "    ibarlist +%X head=%08X\n",
                                    off, ip);
                            for (int n = 0; n < 6 && ip >= 0x1000u &&
                                 ip < 0x08000000u; n++) {
                                char s0[16];
                                s0[0] = 0;
                                for (int k = 0; k < 12; k++) {
                                    char c = (char)ld8(ip + 0x10u + (uint32_t)k);
                                    if (c < 32) {
                                        s0[k] = 0;
                                        break;
                                    }
                                    s0[k] = c;
                                    s0[k + 1] = 0;
                                }
                                fprintf(stderr,
                                        "      [%d] @%08X w0-3=%08X %08X %08X "
                                        "%08X data10=\"%s\" link=%08X\n",
                                        n, ip, ld32(ip), ld32(ip + 4u),
                                        ld32(ip + 8u), ld32(ip + 0xCu), s0,
                                        ld32(ip + 0x28u));
                                uint32_t nxt = ld32(ip + 0x28u);
                                if (nxt < 0x1000u || nxt == ip)
                                    break;
                                ip = nxt;
                            }
                        }
                        uint32_t picon = head;
                        for (int n = 0; n < 8 && picon >= 0x1000u &&
                             picon < 0x08000000u; n++) {
                            char s0[16], s1[16];
                            s0[0] = s1[0] = 0;
                            for (int k = 0; k < 12; k++) {
                                char c = (char)ld8(picon + 0x14u + (uint32_t)k);
                                if (c < 32) {
                                    s0[k] = 0;
                                    break;
                                }
                                s0[k] = c;
                                s0[k + 1] = 0;
                            }
                            for (int k = 0; k < 12; k++) {
                                char c = (char)ld8(picon + 0x20u + (uint32_t)k);
                                if (c < 32) {
                                    s1[k] = 0;
                                    break;
                                }
                                s1[k] = c;
                                s1[k + 1] = 0;
                            }
                            fprintf(stderr,
                                    "      icon[%d] @%08X flags=%08X "
                                    "bbox=%d,%d,%d,%d data=\"%s\"/\"%s\" "
                                    "link=%08X/%08X\n",
                                    n, picon, ld32(picon),
                                    (int)ld32(picon + 4u),
                                    (int)ld32(picon + 8u),
                                    (int)ld32(picon + 0xCu),
                                    (int)ld32(picon + 0x10u), s0, s1,
                                    ld32(picon + 0x28u), ld32(picon + 0x2Cu));
                            uint32_t nxt = ld32(picon + 0x28u);
                            if (nxt == picon || nxt < 0x1000u)
                                nxt = ld32(picon + 0x2Cu);
                            if (nxt == picon || nxt < 0x1000u)
                                break;
                            picon = nxt;
                        }
                    } else {
                        fprintf(stderr, "    iconbar obj=%08X magic=%08X\n",
                                iobj, ld32(iobj));
                    }
                }
                r_[0] = 0;
                cpsr_ &= ~(1u << 28);
                return;
            }
            // SoftLoad keeps smudging ScreenStart over the bar between polls —
            // reassert host chrome only when SoftLoad-native icons were not
            // planted.
            if (pi_ibar_redraw >= 3 && !softload_ibar_icons_planted &&
                r_[1] >= 0x100u && r_[1] < 0x08000000u) {
                static uint32_t pi_chrome_n;
                if ((++pi_chrome_n & 63u) == 0u) {
                    bus_.set_softload_screen_guard(true);
                    bus_.set_softload_screen_guard_bytes(640u * 480u);
                    softload_host_paint_iconbar(*this);
                }
            }
            if (pi_log < 8) {
                pi_log++;
                fprintf(stderr, "  SoftLoad PollIdle -> null (r1=%08X)\n",
                        r_[1]);
            }
            r_[0] = 0;
            cpsr_ &= ~(1u << 28);
            return;
        }
        // RedrawWindow: SoftLoad paints chrome inside the SWI. Host grey
        // boxes are not a desktop — fix corrupt WindowBackground area
        // (tile_1 miss) then let SoftLoad run. Desktop's AB84 loop needs
        // SP/r0 restored on return (see execute() softload_redraw_fix_sp).
        if (softload_seen_banter && softload_last_swi == 0x400C8u) {
            uint32_t hwnd = r_[0];
            uint32_t obj = hwnd ^ 0x40000001u;
            softload_fix_window_bg_area(*this, obj);
            // Also retarget any open Wind on the list in case Redraw uses
            // a different object than r0 (iconbar / backdrop).
            if (softload_tools_ram_area >= 0x864u) {
                uint32_t ws = softload_tools_ram_area - 0x864u;
                uint32_t head = ld32(ws + 0xFCCu);
                for (int n = 0; n < 32 && head != 0xFFFFFFFFu; n++) {
                    if (head < 0x01000000u || head >= 0x08000000u)
                        break;
                    uint32_t wobj = (ld32(head) == 0x646E6957u) ? head
                                     : (head >= 0xA4u ? head - 0xA4u : 0);
                    if (wobj && ld32(wobj) == 0x646E6957u)
                        softload_fix_window_bg_area(*this, wobj);
                    uint32_t next = (wobj && ld32(wobj) == 0x646E6957u)
                                        ? ld32(wobj + 0xA4u)
                                        : ld32(head);
                    if (next == head)
                        break;
                    head = next;
                }
            }
            // SoftLoad keeps a per-colour tile descriptor table at ws+0x4C7C.
            // A failed Redraw leaves pixel words there; the next Redraw then
            // PlotSpriteScaleds garbage and skips SelectSprite("tile_1").
            // Clear the slots so each Desktop Redraw re-selects ROM tiles.
            if (softload_tools_ram_area >= 0x864u) {
                uint32_t ws = softload_tools_ram_area - 0x864u;
                for (uint32_t i = 0; i < 16u; i++) {
                    uint32_t slot = ws + 0x4C7Cu + i * 40u;
                    for (uint32_t o = 0; o < 40u; o += 4u)
                        st32(slot + o, 0);
                }
            }
            // Save SP for Desktop AB84 loop. Iconbar redraw from Poll uses
            // SoftLoad's own return path — do not latch fix_sp (would stick
            // forever outside AB88..ABA8).
            const bool from_desktop = (r_[15] == 0x03BDAB8Cu);
            const bool ibar = (hwnd == 0xFFFFFFF0u || hwnd == 0xFFFFFFFEu);
            if (ibar) {
                bus_.set_softload_screen_guard(true);
                bus_.set_softload_screen_guard_bytes(640u * 480u);
                static int ibar_redraw_log;
                if (ibar_redraw_log < 8) {
                    ibar_redraw_log++;
                    uint32_t mapped = 0;
                    if (softload_desktop_r12 >= 0x01000000u)
                        mapped = ld32(softload_desktop_r12 + 0x1E8u);
                    fprintf(stderr,
                            "  SoftLoad Redraw iconbar hwnd=%08X "
                            "ws+1E8=%08X pc=%08X sp=%08X\n",
                            hwnd, mapped, r_[15], r_[13]);
                }
                softload_swi_trace = 40;
            } else if (from_desktop && !softload_redraw_fix_sp) {
                softload_redraw_fix_sp = true;
                softload_redraw_saved_sp = r_[13];
                bus_.set_softload_screen_guard(true);
                static int redraw_enter_log;
                if (redraw_enter_log < 12) {
                    redraw_enter_log++;
                    fprintf(stderr,
                            "  SoftLoad Redraw enter hwnd=%08X obj=%08X "
                            "bg=%08X sp=%08X pc=%08X\n",
                            hwnd, obj,
                            (obj >= 0x01000000u && obj < 0x08000000u)
                                ? ld32(obj + 0x100u)
                                : 0u,
                            r_[13], r_[15]);
                }
            }
            // Fall through to SoftLoad Wimp_RedrawWindow.
        }
        // StartTask: most launches smash SP. Allow TaskManager only — needed
        // for Core V1 gear; keep Filer/Pinboard/etc stubbed. 03850390 abort
        // above recovers the exit stub if SoftLoad still trips.
        if (softload_seen_banter && !softload_seen_poll &&
            softload_last_swi == 0x400DEu) {
            static int st_log;
            static uint32_t fake_task = 0x5F010001u;
            char cmd[48];
            for (int i = 0; i < 47; i++) {
                char c = (char)ld8(r_[0] + (uint32_t)i);
                if (c < 32) { cmd[i] = 0; break; }
                cmd[i] = c;
            }
            cmd[47] = 0;
            if (strstr(cmd, "TaskManager")) {
                if (st_log < 12) {
                    st_log++;
                    fprintf(stderr,
                            "  SoftLoad StartTask ALLOW \"%s\" pc=%08X "
                            "sp=%08X\n",
                            cmd, r_[15], r_[13]);
                }
                softload_taskmanager_va = true;
                // Fall through to SoftLoad.
            } else {
                if (st_log < 12) {
                    st_log++;
                    fprintf(stderr,
                            "  SoftLoad StartTask stub \"%s\" -> %08X "
                            "pc=%08X\n",
                            cmd[0] ? cmd : "(empty)", fake_task, r_[15]);
                }
                r_[0] = fake_task++;
                cpsr_ &= ~(1u << 28);
                return;
            }
        }
        // DeleteIcon(hwnd=-2) after empty StartTask hangs in kernel SVC at
        // 0384B02C. Skip until Poll is live.
        if (softload_seen_banter && !softload_seen_poll &&
            softload_last_swi == 0x400C4u &&
            (r_[0] == 0xFFFFFFFEu || r_[0] == 0xFFFFFFFFu)) {
            static int di_log;
            if (di_log < 8) {
                di_log++;
                fprintf(stderr,
                        "  SoftLoad DeleteIcon stub hwnd=%08X icon=%08X\n",
                        r_[0], r_[1]);
            }
            cpsr_ &= ~(1u << 28);
            return;
        }
        // Log iconbar CreateIcon payload (sprite / text) for Core V1 chrome.
        if (softload_seen_banter && softload_last_swi == 0x400C2u &&
            (r_[0] == 0xFFFFFFF0u || r_[0] == 0xFFFFFFFEu ||
             (r_[0] & 0xFF000000u) >= 0x10000000u ||
             (r_[15] >= 0x01E81000u && r_[15] < 0x01E81200u) ||
             (r_[0] & 0xFF000000u) == 0x42000000u)) {
            static int ci_log;
            if (ci_log < 24) {
                ci_log++;
                uint32_t blk = r_[1];
                // PRM: +0 hwnd, +4 icon{bbox, flags@+16→blk+0x14, data@+20→+0x18}
                uint32_t hwnd_b = (blk >= 0x100u && blk < 0x08000000u)
                                      ? ld32(blk)
                                      : 0;
                uint32_t flags = (blk >= 0x100u && blk < 0x08000000u)
                                     ? ld32(blk + 0x14u)
                                     : 0;
                char spr[16], txt[24];
                spr[0] = txt[0] = 0;
                if (blk >= 0x100u && blk < 0x08000000u) {
                    if (flags & 0x100u) {
                        // Indirected: text*, validation*, len
                        uint32_t tptr = ld32(blk + 0x18u);
                        uint32_t vptr = ld32(blk + 0x1Cu);
                        auto read12 = [&](uint32_t a, char* o) {
                            o[0] = 0;
                            if (a < 0x100u || a >= 0x08000000u)
                                return;
                            for (int i = 0; i < 12; i++) {
                                char c = (char)ld8(a + (uint32_t)i);
                                if (c < 32) {
                                    o[i] = 0;
                                    break;
                                }
                                o[i] = c;
                                o[i + 1] = 0;
                            }
                        };
                        read12(tptr, txt);
                        char val[16];
                        read12(vptr, val);
                        if (val[0] == 'S') {
                            for (int i = 0; i < 12; i++) {
                                spr[i] = val[i + 1];
                                spr[i + 1] = 0;
                                if (!val[i + 1])
                                    break;
                            }
                        }
                    } else if (flags & 2u) {
                        uint32_t soff = (flags & 1u) ? 0x24u : 0x18u;
                        for (int i = 0; i < 12; i++) {
                            char c = (char)ld8(blk + soff + (uint32_t)i);
                            if (c < 32) {
                                spr[i] = 0;
                                break;
                            }
                            spr[i] = c;
                            spr[i + 1] = 0;
                        }
                        if (flags & 1u) {
                            for (int i = 0; i < 12; i++) {
                                char c = (char)ld8(blk + 0x18u + (uint32_t)i);
                                if (c < 32) {
                                    txt[i] = 0;
                                    break;
                                }
                                txt[i] = c;
                                txt[i + 1] = 0;
                            }
                        }
                    }
                }
                fprintf(stderr,
                        "  SoftLoad CreateIcon r0=%08X hwnd=%08X flags=%08X "
                        "spr=\"%s\" txt=\"%s\" blk=%08X pc=%08X\n",
                        r_[0], hwnd_b, flags, spr, txt, blk, r_[15]);
            }
            softload_patch_desktop_poll_ibar(*this);
        }
    }
    // Before Desktop icon registration, repair corrupt RAM Tools so Claim
    // and SelectSprite do not treat sprite pixels as heap/list nodes.
    // r12 at SWI entry is NOT Wimp ws — use the Tools area we already saw,
    // or the workspace captured from Wimp code.
    if (softload_seen_banter && softload_last_swi == 0x400C0u) {
        uint32_t area = softload_tools_ram_area;
        if (!area && softload_wimp_sprite_area > 0x864u)
            area = softload_wimp_sprite_area;
        if (area)
            softload_repair_tools_at(*this, area);
    }
    // CreateIcon/CreateWindow: ensure +FCC open-list sentinel is sane before
    // SoftLoad walks it (03BBE440), and escape any Tools-range window still
    // sitting in r0/r1 (iconbar parent / extent list at 03BBE918).
    if (softload_seen_banter &&
        (softload_last_swi == 0x400C1u || softload_last_swi == 0x400C2u)) {
        uint32_t area = softload_tools_ram_area;
        if (!area && softload_wimp_sprite_area > 0x864u)
            area = softload_wimp_sprite_area;
        if (area)
            softload_repair_tools_at(*this, area);
        uint32_t ws = (area >= 0x864u) ? (area - 0x864u) : 0x06FCD014u;
        for (int ri : {0, 1}) {
            uint32_t rv = r_[ri];
            if (softload_in_tools_pool(ws, rv)) {
                // May be object or nextfld.
                uint32_t obj = (rv >= 0xA4u && ld32(rv - 0xA4u) == 0x646E6957u)
                                   ? (rv - 0xA4u)
                                   : rv;
                softload_relocate_tools_window(*this, ws, obj);
            }
        }
    }
    // Bogus/high SWI numbers often mean data-as-code or a bad CallASWI target.
    if (softload_last_swi >= 0x100000u ||
        (softload_last_swi > 0x80000u && softload_last_swi < 0xF00000u)) {
        static int bog_log;
        if (bog_log < 8) {
            bog_log++;
            fprintf(stderr,
                    "  bogSWI &%06X at pc=%08X r0=%08X r1=%08X r9=%08X "
                    "r12=%08X lr=%08X\n",
                    softload_last_swi, r_[15], r_[0], r_[1], r_[9], r_[12],
                    r_[14]);
        }
    }
    // Log SoftLoad OS_CLI commands (path to *StartSuper / !Boot).
    // A9 SoftLoad launches BootMenu when present; that Absolute waits forever
    // for a key. Rewrite to *StartSuper so bring-up can reach Supervisor.
    if (softload_last_swi == 0x05u) {
        char cmd[96];
        uint32_t p = r_[0];
        for (int i = 0; i < 95; i++) {
            char c = (char)ld8(p + (uint32_t)i);
            if (c < 32) { cmd[i] = 0; break; }
            cmd[i] = c;
        }
        cmd[95] = 0;
        fprintf(stderr, "  OS_CLI \"%s\" pc=%08X\n", cmd, r_[15]);
        if (strstr(cmd, "BootMenu")) {
            // Leading '*' so CLI treats it as a *command, not a file path.
            static const char kStartSuper[] = "*StartSuper";
            for (size_t i = 0; i <= sizeof(kStartSuper); i++)
                st8(0x600u + (uint32_t)i, (uint8_t)kStartSuper[i]);
            r_[0] = 0x600u;
            fprintf(stderr, "  OS_CLI rewrite -> *StartSuper\n");
        }
        // Desktop issues Filer_Boot for each Apps.!Foo after stubbing
        // Desktop_Filer StartTask — without a live Filer those walk SoftLoad
        // window lists forever (desk53/54 last-pc at walk2 exit). No-op them
        // until Wimp_Poll has been seen.
        if (softload_seen_banter && !softload_seen_poll &&
            strncmp(cmd, "Filer_", 6) == 0) {
            static int filer_cli_log;
            if (filer_cli_log < 12) {
                filer_cli_log++;
                fprintf(stderr, "  OS_CLI Filer_* stub \"%s\"\n", cmd);
            }
            cpsr_ &= ~(1u << 28);
            return;
        }
        softload_swi_trace = 600;
    }
    if (softload_swi_trace > 0) {
        softload_swi_trace--;
        fprintf(stderr, "  SWItrace %06X r0=%08X r1=%08X pc=%08X\n",
                softload_last_swi, r_[0], r_[1], r_[15]);
    } else if (softload_seen_banter &&
               softload_last_swi >= 0x400C0u && softload_last_swi <= 0x400FFu) {
        // Capture Desktop Wimp pw for smash recovery (StartTask zeros r12).
        if (r_[15] >= 0x03BDA000u && r_[15] < 0x03BDB000u &&
            r_[12] >= 0x01000000u && r_[12] < 0x08000000u)
            softload_desktop_r12 = r_[12];
        static int wimp_swi_log;
        if (wimp_swi_log < 200) {
            wimp_swi_log++;
            fprintf(stderr, "  WimpSWI %06X r0=%08X r1=%08X r2=%08X pc=%08X\n",
                    softload_last_swi, r_[0], r_[1], r_[2], r_[15]);
        }
    }
    // VFPSupport shim (SWI &58EC0..&58ECF). The real module only auto-detects VFP
    // via the ARMv6+ CPACR, so on our ARMv5TE core it never registers these SWIs
    // and callers (task VFP-context management) spin forever on "SWI not known" -
    // each miss taking the kernel's whole unknown-SWI error path, which was the
    // dominant cost of a desktop redraw. We emulate one global VFP state, so the
    // context calls are no-ops that just report success; CreateContext hands back
    // a non-zero dummy handle so callers that store it stay happy.
    {
        uint32_t base = (insn & 0x00ffffff) & ~0x20000u;
        if (base >= 0x58EC0 && base <= 0x58ECF) {
            switch (base - 0x58EC0) {
            case 0: // CheckContext: context is valid; no private context needed.
                r_[0] = 0;
                break;
            case 1: // CreateContext -> dummy handle
                r_[0] = 0x5F900001;
                break;
            case 8: // Features
                switch (r_[0]) {
                case 0: // System registers: FPSID, MVFR0, MVFR1
                    r_[0] = vfp.fpsid;
                    r_[1] = vfp.mvfr0;
                    r_[2] = vfp.mvfr1;
                    break;
                case 1: // VFP exception trapping: none are emulated by a handler
                    r_[0] = 0;
                    break;
                case 2: // Miscellaneous VFP features
                    r_[0] = ((vfp.mvfr0 >> 24) & 0xF) ? 1u : 0u;
                    break;
                case 3: // MVFR2 (reserved result registers are zero)
                    r_[0] = vfp.mvfr2;
                    r_[1] = r_[2] = r_[3] = 0;
                    break;
                default:
                    // The real module returns an error.  Keep the shim benign
                    // for old clients which probe optional reason codes.
                    r_[0] = 0;
                    break;
                }
                break;
            default: // Destroy/Change/etc: no-op OK
                break;
            }
            cpsr_ &= ~(1u << 28);                  // V clear = SWI succeeded
            return;
        }
    }
    // Portable module SWI chunk (&42FC0). SoftLoad PostInit / ScanKeys call
    // XPortable_ReadFeatures / Speed / Idle before the ROM Portable module is
    // live; unknown-SWI leaves V set, F81 stays 0, and SoftLoad busy-waits in
    // the key-scan loop forever. Stub the chunk with feature flags SoftLoad
    // masks into F81 (bits 0x01|0x10|0x20).
    {
        uint32_t base = (insn & 0x00ffffff) & ~0x20000u;
        if (base >= 0x42FC0 && base <= 0x42FCF) {
            switch (base - 0x42FC0) {
            case 0: // Portable_Speed
                // r0 in: 0=read, 1=set; SoftLoad only needs success + a value.
                if (r_[0] == 0) r_[0] = 0;
                break;
            case 5: // Portable_ReadFeatures — SoftLoad uses r1 (& 0x31 → F81)
                r_[0] = 0x31;
                r_[1] = 0x31;
                break;
            case 6: // Portable_Idle — return immediately
                r_[0] = 0;
                // SoftLoad ScanKeys: bit 6 of 0x104 is Escape (→ 0x1B). Do not
                // hold it forever (that was the Escape/NoSuchSWI storm). A
                // short pulse dismisses an error prompt / unblocks RdchV.
                if (softload_escape_pulse > 0) {
                    st8(0x104, (uint8_t)(ld8(0x104) | 0x40u));
                    softload_escape_pulse--;
                } else {
                    st8(0x104, (uint8_t)(ld8(0x104) & ~0x40u));
                }
                {
                    uint32_t wsp = ld32(0x01C00008u);
                    if (wsp > 0x01000000u && wsp < 0x03000000u)
                        st32(wsp, r_[13]);
                }
                break;
            default: // Control / BMU / Stop / Status: succeed as no-ops
                break;
            }
            cpsr_ &= ~(1u << 28);
            return;
        }
    }
    // SoftLoad's OS_ReadMonotonicTime (&42) is driven by its IRQ ticker.
    // Without IRQs the centisecond word never moves and post-ROM-init code
    // busy-waits on SWI &42 forever. Advance slowly: +1cs every 1024 polls
    // (host chrono per call was too slow; +1 per call raced SoftLoad into
    // timeout storms and JIT thrash).
    {
        uint32_t n = (insn & 0x00ffffff) & ~0x20000u;
        // SoftLoad SpriteExtend PlotSpriteScaled validates the sprite mode via
        // OS_ReadModeVariable (&35) then BCS → BadMSFlags. SoftLoad's handler
        // on A15 leaves C set, so every IBar icon plot dies before pixels.
        // Return 640×480 8bpp mode vars and clear C+V.
        if (n == 0x35u && softload_seen_banter) {
            uint32_t mode = r_[0];
            uint32_t var = r_[1];
            uint32_t val = 0;
            bool ok = true;
            // -1 = current; small numbers / selectors → SoftLoad desktop geometry
            switch (var) {
            case 0:  val = 0; break;           // ModeFlags
            case 1:  val = 639; break;         // ScrRCol
            case 2:  val = 479; break;         // ScrBRow
            case 3:  val = 255; break;         // NColour (8bpp)
            case 4:  val = 1; break;           // XEigFactor
            case 5:  val = 1; break;           // YEigFactor
            case 6:  val = 640; break;         // LineLength
            case 7:  val = 640u * 480u; break; // ScreenSize
            case 9:  val = 1279; break;        // XWindLimit
            case 10: val = 959; break;         // YWindLimit
            case 11: val = 3; break;           // Log2BPP (8bpp)
            case 12: val = 3; break;           // Log2BPC
            default:
                if (var > 20u)
                    ok = false;
                break;
            }
            static int rmv_log;
            if (rmv_log < 48) {
                rmv_log++;
                fprintf(stderr,
                        "  OS_ReadModeVariable stub mode=%08X var=%u -> %u "
                        "pc=%08X%s\n",
                        mode, var, val, r_[15], ok ? "" : " (unknown)");
            }
            if (ok) {
                r_[2] = val;
                cpsr_ &= ~((1u << 29) | (1u << 28)); // C+V clear
                return;
            }
            // Unknown var: fall through to SoftLoad.
        }
        // SoftLoad OS_SetColour (&65): mid-Redraw when the rectangle queue is
        // empty SoftLoad calls this and its WriteC path zeros CPSR on A15.
        // Success no-op keeps Redraw alive; real colour is already set by Plot.
        if (n == 0x65u && softload_seen_banter && softload_ibar_icons_planted) {
            static int sc_log;
            if (sc_log < 8) {
                sc_log++;
                fprintf(stderr,
                        "  OS_SetColour stub r0=%08X r1=%08X pc=%08X\n",
                        r_[0], r_[1], r_[15]);
            }
            // SoftLoad follows SVC with MOV r0,#0; keep r0 clear if a site
            // still hits the stub before the ROM patch applies.
            r_[0] = 0;
            cpsr_ &= ~(1u << 28);
            return;
        }
        // SoftLoad ColourTrans / VDU path calls OS_RemoveCursors (&34) during
        // iconbar Redraw; SoftLoad's handler zeros CPSR on A15.
        if (n == 0x34u && softload_ibar_redrawing) {
            static int rc_log;
            if (rc_log < 12) {
                rc_log++;
                fprintf(stderr,
                        "  OS_RemoveCursors stub r0=%08X r1=%08X pc=%08X\n",
                        r_[0], r_[1], r_[15]);
            }
            cpsr_ &= ~(1u << 28);
            return;
        }
        // SoftLoad Plot helper (&119): client at 03815B00 SWIs then WriteCs.
        // ROM patch + WriteC suppress both apply (JIT may keep pre-patch code).
        if (n == 0x119u && softload_ibar_redrawing) {
            static int p119_log;
            if (p119_log < 8) {
                p119_log++;
                fprintf(stderr,
                        "  SoftLoad Plot&119 stub r0=%08X r1=%08X pc=%08X\n",
                        r_[0], r_[1], r_[15]);
            }
            softload_suppress_writec = 12; // VDU 25 stream after SWI return
            cpsr_ &= ~(1u << 28);
            return;
        }
        // SoftLoad Plot&119 falls into OS_WriteC (&0) for VDU 25,x;y; — that
        // path zeros CPSR on A15. Swallow the burst after &119.
        if (n == 0u && softload_suppress_writec > 0) {
            softload_suppress_writec--;
            cpsr_ &= ~(1u << 28);
            return;
        }
        // SoftLoad OS_Pointer (&11A): used mid-RedrawWindow after SetColour.
        // SoftLoad's handler path via the unknown-SWI bounce zeros CPSR and
        // aborts iconbar paint. No-op success is enough for Redraw to finish.
        if (n == 0x11Au && softload_seen_banter && softload_ibar_icons_planted) {
            static int ptr_log;
            if (ptr_log < 8) {
                ptr_log++;
                fprintf(stderr,
                        "  OS_Pointer stub r0=%08X r1=%08X pc=%08X\n",
                        r_[0], r_[1], r_[15]);
            }
            cpsr_ &= ~(1u << 28);
            return;
        }
        // SoftLoad OS_ValidateAddress (&3A): only force-OK while bringing up
        // Desktop_TaskManager — a global stub blacks the SoftLoad boot path.
        if (n == 0x3Au && softload_seen_banter && softload_taskmanager_va) {
            uint32_t lo = r_[0], hi = r_[1];
            bool ordered = hi >= lo;
            uint32_t span = ordered ? (hi - lo) : 0;
            bool in_ram = ordered && lo >= 0x01000000u && hi <= 0x08000000u;
            bool in_sl = ordered && lo >= 0x03800000u && hi <= 0x04000000u;
            bool in_low = ordered && hi <= 0x00100000u;
            if (ordered && span > 0 && span <= 0x01000000u &&
                (in_ram || in_sl || in_low)) {
                static int va_log;
                if (va_log < 12) {
                    va_log++;
                    fprintf(stderr,
                            "  OS_ValidateAddress TaskManager-OK %08X..%08X "
                            "pc=%08X\n",
                            lo, hi, r_[15]);
                }
                cpsr_ &= ~(1u << 28);
                return;
            }
        }
        // CreateIcon veneer: SoftLoad checkhandle sometimes ValidateAddresses
        // flags|0xC0000000 (Illegal window handle). Log and force-OK so the
        // rest of CreateIcon can run; then we see the real next failure.
        if (n == 0x3Au && softload_seen_banter && softload_ibar_icons_planted &&
            r_[15] >= 0x03BC7AE8u && r_[15] <= 0x03BC7AF8u) {
            // Only force-OK genuine RAM object ranges — not SVC stack
            // (01C07xxx) which SoftLoad probes and must be allowed to fail.
            uint32_t lo = r_[0], hi = r_[1];
            bool ram_obj = hi >= lo && lo >= 0x02100000u && hi <= 0x02800000u &&
                           (hi - lo) <= 0x2000u;
            static int ci_va_log;
            if (ci_va_log < 16) {
                ci_va_log++;
                fprintf(stderr,
                        "  OS_ValidateAddress CreateIcon-checkhandle "
                        "r0=%08X r1=%08X r10=%08X r11=%08X "
                        "%s\n",
                        r_[0], r_[1], r_[10], r_[11],
                        ram_obj ? "-> force OK" : "-> pass-through");
            }
            if (ram_obj) {
                // SoftLoad checkhandle: BVS + BHS after VA — clear V and C.
                // Also ensure object still has "Wind" (decode is LSL#30;BIC#3).
                uint32_t mag = ld32(lo);
                if (mag != 0x646E6957u && ci_va_log <= 16) {
                    fprintf(stderr,
                            "  checkhandle object @%08X magic=%08X "
                            "(want Wind) — repairing\n",
                            lo, mag);
                    st32(lo, 0x646E6957u);
                }
                cpsr_ &= ~((1u << 28) | (1u << 29));
                if (ci_va_log <= 16) {
                    fprintf(stderr,
                            "  VA force-OK flags NZCV=%u%u%u%u magic=%08X\n",
                            (cpsr_ >> 31) & 1u, (cpsr_ >> 30) & 1u,
                            (cpsr_ >> 29) & 1u, (cpsr_ >> 28) & 1u, mag);
                }
                return;
            }
            // fall through to real SoftLoad ValidateAddress
        }
        // SoftLoad Wimp OpenTemplate uses "WindowManager:Templates". Path
        // var WindowManager$Path is set, but FileSwitch expansion of the
        // WindowManager: prefix fails on this A15 bring-up → NoTemplate and
        // [wimp_ws+0x1E8] stays 0. Rewrite to the ResFS path IconSprites
        // already uses successfully.
        if (n == 0x08u && r_[1] >= 0x03800000u && r_[1] < 0x08000000u) {
            char path[48];
            for (int i = 0; i < 47; i++) {
                char c = (char)ld8(r_[1] + (uint32_t)i);
                if (c < 32) {
                    path[i] = 0;
                    break;
                }
                path[i] = c;
                path[i + 1] = 0;
            }
            if (strncmp(path, "WindowManager:", 14) == 0) {
                static const uint32_t kRewrite = 0x01E80100u;
                const char* leaf = path + 14;
                char out[64];
                snprintf(out, sizeof(out),
                         "Resources:$.Resources.Wimp.%s", leaf);
                for (uint32_t i = 0; out[i]; i++)
                    st8(kRewrite + i, (uint8_t)out[i]);
                st8(kRewrite + (uint32_t)strlen(out), 0);
                static int wm_file_log;
                if (wm_file_log < 12) {
                    wm_file_log++;
                    fprintf(stderr,
                            "  OS_File rewrite \"%s\" -> \"%s\" "
                            "reason=%02X pc=%08X\n",
                            path, out, r_[0] & 0xFFu, r_[15]);
                }
                r_[1] = kRewrite;
            }
        }
        // OS_ReadDynamicArea (&5C): SoftLoad's DA 0 (system heap) table is
        // corrupt (size 0x27) and FileSwitch spins on RMAClaim/Heap_Free.
        // Only stub DA 0 / −1; named DAs (e.g. Wimp "WSP") must hit SoftLoad.
        if (n == 0x5Cu) {
            // FileSwitch "FS selected" wait (03898D38) walks pw+0x3C until
            // it sees the 0x101 terminator. Post-Wimp that chain is corrupt
            // (next==0x27 etc.) and the walker never exits. Interpreter/JIT
            // leave r15 at SWI+4 when op_swi runs.
            if (softload_fileswitch_pw && softload_seen_banter) {
                uint32_t swi_pc = r_[15] - 8u; // ARM: r15 = insn+8 in op_swi
                if (swi_pc == 0x03898A94u || swi_pc == 0x03898AFCu) {
                    uint32_t latch = ld32(softload_fileswitch_pw + 0x3Cu);
                    // Only kill obviously corrupt heads (e.g. filetype 0x27);
                    // leave real RMA claim-list nodes for the walker once
                    // [DA0+0xC] size is repaired.
                    if (latch != 0x101u &&
                        (latch < 0x01000000u || (latch & 3u) != 0u)) {
                        static int fs_latch_log;
                        if (fs_latch_log < 8) {
                            fs_latch_log++;
                            fprintf(stderr,
                                    "  FStab: re-assert SelectFS latch "
                                    "(was %08X) pc=%08X\n",
                                    latch, swi_pc);
                        }
                        st32(softload_fileswitch_pw + 0x3Cu, 0x101u);
                        st32(softload_fileswitch_pw + 0x4Cu, 0x101u);
                    }
                }
            }
            int32_t da = (int32_t)r_[0];
            if (da == 0 || da == -1) {
                static int rda_log;
                if (rda_log < 12) {
                    rda_log++;
                    fprintf(stderr,
                            "  OS_ReadDynamicArea stub da=%d pc=%08X\n",
                            (int)da, r_[15]);
                }
                if (da == 0) {
                    r_[0] = 0x01C08000u; // SoftLoad system heap
                    r_[1] = 0x00400000u; // 4MB
                    // FileSwitch walker (03898A68) ignores R1 and uses
                    // [base+0xC] as the size. SoftLoad's header there is
                    // corrupt (0x27) so every claim-list node fails the
                    // bounds check and Module_Free never drains the queue.
                    if (ld32(0x01C0800Cu) < 0x00001000u)
                        st32(0x01C0800Cu, 0x00400000u);
                } else {
                    r_[0] = 0x00008000u;
                    r_[1] = 0x01000000u;
                }
                cpsr_ &= ~(1u << 28);
                return;
            }
            // Named / other DAs: fall through to SoftLoad.
        }
        // SoftLoad OS_SpriteOp (&2E): log merges / selects after banter.
        if (n == 0x2Eu && softload_seen_banter) {
            static int spo_log;
            uint32_t reason = r_[0];
            // Iconbar paint sometimes reaches SpriteOp with r1=icon flags
            // instead of a sprite area (seen 0x10B / 0x02). Substitute the
            // Wimp/Tools pool so PlotSpriteScaled can resolve harddisc/etc.
            if (softload_ibar_redrawing) {
                // Always use a known-good Tools/WSP area for IBar plots.
                // SoftLoad passes flags (0x10B) or cookies (0x19800008).
                uint32_t area = 0x06FCD008u;
                if (!softload_area_has_sprite(*this, area, "harddisc")) {
                    area = softload_wimp_sprite_area;
                    if (area < 0x1000u || ld32(area) < 0x20u)
                        area = softload_tools_rom_area;
                    if (area < 0x1000u)
                        area = softload_tile_rom_area;
                }
                if (r_[1] != area && area >= 0x1000u) {
                    static int area_fix_log;
                    if (area_fix_log < 16) {
                        area_fix_log++;
                        fprintf(stderr,
                                "  SoftLoad IBar SpriteOp r1=%08X -> area "
                                "%08X reason=%u\n",
                                r_[1], area, reason);
                    }
                    r_[1] = area;
                }
            }
            // SoftLoad often leaves r2 as a heap junk pointer (name="..").
            // Feed the next CreateIcon sprite name for Select/Plot reasons.
            // After VDU wind-limit fix SoftLoad uses PlotSprite (34/546) more
            // often than PlotSpriteScaled (52/564).
            if (softload_ibar_redrawing &&
                ((reason & 0xFFu) == 24u || (reason & 0xFFu) == 34u ||
                 (reason & 0xFFu) == 40u || (reason & 0xFFu) == 52u ||
                 reason == 546u || reason == 552u || reason == 564u)) {
                char peek[4] = {0};
                if (r_[2] > 0x8000u) {
                    for (int i = 0; i < 3; i++) {
                        char c = (char)ld8(r_[2] + (uint32_t)i);
                        peek[i] = (c >= 32 && c < 127) ? c : '.';
                    }
                }
                bool bad = (r_[2] < 0x01000000u) ||
                           (peek[0] == '.' && peek[1] == '.');
                // After the 4th Select, spr_i==4; still fix Plot with names[3].
                if (bad && softload_ibar_spr_i <= 4) {
                    if ((reason & 0xFFu) == 24u || reason == 552u) {
                        if (softload_ibar_spr_i < 4) {
                            uint32_t np =
                                softload_ibar_spr_names[softload_ibar_spr_i];
                            if (np >= 0x01000000u) {
                                static int nm_log;
                                if (nm_log < 8) {
                                    nm_log++;
                                    fprintf(stderr,
                                            "  SoftLoad IBar SpriteOp r2=%08X "
                                            "-> name %08X slot %d\n",
                                            r_[2], np, softload_ibar_spr_i);
                                }
                                r_[2] = np;
                            }
                            softload_ibar_spr_i++;
                        }
                    } else if (softload_ibar_spr_i > 0) {
                        uint32_t np =
                            softload_ibar_spr_names[softload_ibar_spr_i - 1];
                        if (np >= 0x01000000u)
                            r_[2] = np;
                    }
                }
            }
            // SoftLoad PlotSprite: desk254 died with NotGraphics because
            // SoftLoad SpriteOp gates on [r12+#0xA4]<4. Fix VDU geometry and
            // fall through so SoftLoad paints (no host WSP blit).
            if (softload_ibar_redrawing &&
                ((reason & 0xFFu) == 34u || (reason & 0xFFu) == 52u ||
                 reason == 546u || reason == 564u || reason == 290u ||
                 reason == 308u)) {
                char sn[16] = {0};
                if (r_[2] > 0x8000u) {
                    for (int i = 0; i < 12; i++) {
                        char c = (char)ld8(r_[2] + (uint32_t)i);
                        if (!c)
                            break;
                        sn[i] = (c >= 32 && c < 127) ? c : 0;
                        if (!sn[i])
                            break;
                    }
                }
                static bool ibar_face;
                if (!ibar_face) {
                    ibar_face = true;
                    softload_ibar_plots = 0;
                    bus_.set_softload_screen_guard(true);
                    bus_.set_softload_screen_guard_bytes(640u * 480u);
                    bus_.softload_lock_iconbar_fb(false);
                    bus_.softload_fb_fill(440u * 640u, 40u * 640u, 0xFFu);
                    fprintf(stderr,
                            "  SoftLoad IBar face: white bar; SoftLoad WSP "
                            "assist (SoftLoad PlotSprite path still open)\n");
                }
                softload_fix_vdu_graphics_mode(*this, r_[12]);
                softload_fix_vdu_graphics_mode(*this, 0x1000u);
                // SoftLoad PlotSprite: r4=X r5=Y; SoftLoad often leaves flags
                // in r5 — restore last &55AAA icon origin when present.
                if (softload_ibar_plot_xy_valid) {
                    r_[4] = (uint32_t)softload_ibar_plot_x;
                    r_[5] = (uint32_t)softload_ibar_plot_y;
                }
                {
                    static int patch_probe;
                    if (patch_probe < 4) {
                        patch_probe++;
                        fprintf(stderr,
                                "  SoftLoad ROM probe [195C8]=%08X "
                                "[19F28]=%08X [1ADBC]=%08X [0x1094]=%08X\n",
                                ld32(0x038195C8u), ld32(0x03819F28u),
                                ld32(0x0381ADBCu), ld32(0x1094u));
                    }
                }
                if ((reason & 0xFFu) == 34u && (reason & 512u) &&
                    r_[2] >= 0x01000000u && ld8(r_[2]) >= 32 &&
                    ld8(r_[2]) < 127) {
                    r_[0] = 290u;
                    reason = 290u;
                }
                softload_ibar_plots++;
                // SoftLoad PlotSprite returns V=0 but SoftLoad's pixel loop
                // still paints nothing under A15 (desk259–262). Blit SoftLoad
                // WSP sprites into SoftLoad fb_ so the bar matches Core V1;
                // SoftLoad PlotSprite continues for native-path diagnostics.
                {
                    int dx = -1;
                    if (!strcmp(sn, "harddisc"))
                        dx = 16;
                    else if (!strcmp(sn, "network"))
                        dx = 56;
                    else if (!strcmp(sn, "discs"))
                        dx = 96;
                    else if (!strcmp(sn, "ic_task"))
                        dx = 592;
                    if (dx >= 0) {
                        uint32_t spr = 0;
                        uint32_t areas[4] = {r_[1], 0x06FCD008u,
                                             softload_wimp_sprite_area,
                                             softload_tile_rom_area};
                        for (uint32_t ar : areas) {
                            if (ar >= 0x1000u &&
                                softload_area_find_sprite(*this, ar, sn, spr))
                                break;
                        }
                        if (spr) {
                            softload_plot_sprite_8(*this, spr, dx, 444, 640u,
                                                   480u);
                            static int assist_log;
                            if (assist_log < 8) {
                                assist_log++;
                                fprintf(stderr,
                                        "  SoftLoad IBar WSP assist \"%s\" at "
                                        "%d,444 spr=%08X\n",
                                        sn, dx, spr);
                            }
                        }
                        if (!strcmp(sn, "ic_task") || softload_ibar_plots >= 4) {
                            softload_ibar_paint_labels(*this);
                            bus_.softload_lock_iconbar_fb(true);
                            softload_ibar_redrawing = false;
                            if (softload_desktop_r12 >= 0x01000000u &&
                                softload_desktop_r12 < 0x08000000u)
                                r_[12] = softload_desktop_r12;
                            fprintf(stderr,
                                    "  SoftLoad IBar done (WSP assist) — "
                                    "PollIdle\n");
                            softload_recover_desktop_poll();
                            branched_ = true;
                            cpsr_ &= ~(1u << 28);
                            return;
                        }
                        cpsr_ &= ~(1u << 28);
                        return;
                    }
                }
                softload_ibar_plot_xy_valid = false;
            }
            // During Desktop Redraw, SoftLoad can call SpriteOp with a smashed
            // reason (error pointer left in r0) → MessageTrans SBadReasonCode
            // storm. Treat clearly-bogus reasons as successful no-ops.
            // SoftLoad window tiling (reason 564 PlotSpriteScaled) often runs
            // with pixel words left in r1/r2 from a corrupt WSP tile table.
            // That aborts Redraw with -1 even when window[+0x100] was cleared
            // for a solid fill. Nop only the clearly-bogus plot calls.
            // Valid tile plots: expand ScreenStart diversion so soft vectors
            // (0x7xx/0xAxx) are not overwritten by grey tiles.
            if (softload_redraw_fix_sp && (reason & 0xFFu) == 52u &&
                r_[1] >= 0x03800000u && r_[1] < 0x04000000u &&
                ld32(r_[1]) >= 0x20u && ld32(r_[1]) < (8u << 20)) {
                bus_.set_softload_screen_guard_bytes(640u * 480u);
            }
            if (softload_redraw_fix_sp &&
                ((reason & 0xFFu) == 52u || (reason & 0xFFu) == 40u) &&
                (r_[1] < 0x1000u || (r_[1] & 3u) != 0u ||
                 ld32(r_[1]) < 0x20u || ld32(r_[1]) >= (8u << 20))) {
                static int badplot_log;
                if (badplot_log < 12) {
                    badplot_log++;
                    fprintf(stderr,
                            "  SoftLoad Redraw tile-plot nop reason=%u "
                            "r1=%08X r2=%08X\n",
                            reason, r_[1], r_[2]);
                }
                cpsr_ &= ~(1u << 28);
                return;
            }
            if (softload_redraw_fix_sp &&
                (reason >= 0x01000000u ||
                 ((reason & 0xFF000000u) != 0 && (reason & 0xFFu) > 0x80u))) {
                static int badrsn_log;
                if (badrsn_log < 8) {
                    badrsn_log++;
                    fprintf(stderr,
                            "  SoftLoad SpriteOp bogus reason=%08X "
                            "during Redraw — nop\n",
                            reason);
                }
                cpsr_ &= ~(1u << 28);
                return;
            }
            bool log_spo = (spo_log < 80) || softload_redraw_fix_sp ||
                           softload_ibar_redrawing;
            if (log_spo && (spo_log < 120 || softload_ibar_redrawing)) {
                spo_log++;
                char name[16] = {0};
                // Name often in R2 for Select/Merge; try R2 then R3.
                uint32_t np = r_[2];
                if (np < 0x1000u) np = r_[3];
                if (np > 0x8000u) {
                    for (int i = 0; i < 12; i++) {
                        char c = (char)ld8(np + (uint32_t)i);
                        if (!c) break;
                        name[i] = (c >= 32 && c < 127) ? c : '.';
                    }
                }
                fprintf(stderr,
                        "  OS_SpriteOp reason=%u r1=%08X r2=%08X r4=%d r5=%d "
                        "name=\"%s\" pc=%08X%s\n",
                        reason, r_[1], r_[2], (int)r_[4], (int)r_[5], name,
                        r_[15],
                        softload_ibar_redrawing
                            ? " [IBar]"
                            : (softload_redraw_fix_sp ? " [Redraw]" : ""));
            }
            // Remember Wimp sprite area from MergeSpriteFile.
            if ((reason & 0xFFu) == 11u && r_[1] > 0x1000u)
                softload_wimp_sprite_area = r_[1];
            // SelectSprite / CheckSpriteName: SoftLoad Wimp sometimes passes
            // R1 = area+4 (pointing at nspr) for ROM Tools. Realign so the
            // size-prefixed SoftLoad walker can find bicon22 / tools sprites.
            // Heap Tools copies can also leave a garbage "first" offset.
            // ROM fallback may pass R2 = sprite pointer (size at +0, name at +4).
            if (((reason & 0xFFu) == 24u || (reason & 0xFFu) == 40u) &&
                r_[1] > 0x1004u) {
                uint32_t area = r_[1];
                uint32_t sz = ld32(area);
                uint32_t szm4 = ld32(area - 4u);
                if (sz < 0x100u && szm4 >= 0x1000u && szm4 < (8u << 20) &&
                    ld32(area) == ld32(area - 4u + 4u) &&
                    ld32(area + 4u) == ld32(area - 4u + 8u)) {
                    static int realign_log;
                    if (realign_log < 12) {
                        realign_log++;
                        fprintf(stderr,
                                "  SoftLoad sprite-area realign %08X -> %08X "
                                "(size %X nspr %u)\n",
                                area, area - 4u, szm4, sz);
                    }
                    area -= 4u;
                    r_[1] = area;
                    sz = szm4;
                }
                uint32_t nspr = ld32(area + 4u);
                uint32_t first = ld32(area + 8u);
                if (nspr > 0u && sz >= 0x1000u && sz < (8u << 20) &&
                    (first < 16u || first >= sz)) {
                    static int first_log;
                    if (first_log < 8) {
                        first_log++;
                        fprintf(stderr,
                                "  SoftLoad sprite-area fix first "
                                "area=%08X was %08X -> 10 (nspr=%u size=%X)\n",
                                area, first, nspr, sz);
                    }
                    st32(area + 8u, 0x10u);
                    st32(area + 12u, sz);
                    first = 0x10u;
                }
                // SoftLoad Wimp's RAM Tools pool often has garbage bodies.
                // Repair from ROM (also attempted at Wimp_Initialise).
                if (nspr == 90u && sz >= 0x8000u && sz <= 0xA000u &&
                    first == 0x10u &&
                    !(area >= 0x03800000u && area < 0x04000000u)) {
                    uint32_t s0 = ld32(area + 0x10u);
                    if (s0 < 16u || s0 >= sz) {
                        softload_repair_tools_at(*this, area);
                        s0 = ld32(area + 0x10u);
                        sz = ld32(area);
                        static int tools_redir_log;
                        if (tools_redir_log < 8) {
                            tools_redir_log++;
                            fprintf(stderr,
                                    "  SoftLoad Tools redirect %08X -> %08X "
                                    "(spr0 size=%08X)\n",
                                    area, softload_tools_rom_area, s0);
                        }
                        if ((reason & 0x200u) == 0) {
                            uint32_t s0b = ld32(area + 0x10u);
                            uint32_t szab = ld32(area);
                            if (s0b < 16u || s0b >= szab) {
                                area = softload_tools_rom_area;
                                r_[1] = area;
                                sz = ld32(area);
                            }
                        }
                    }
                }
                // CheckSpriteName/Select with bit9: R2 is a sprite pointer in
                // the heap Tools pool — translate to the ROM Tools copy.
                if ((reason & 0x200u) != 0 && softload_tools_ram_area &&
                    softload_tools_rom_area &&
                    r_[2] >= softload_tools_ram_area) {
                    uint32_t tools = softload_tools_ram_area;
                    uint32_t tsz = ld32(tools);
                    if (tsz < 0x1000u || tsz > (1u << 20))
                        tsz = 0x8D90u;
                    if (r_[2] < tools + tsz) {
                        uint32_t off = r_[2] - tools;
                        static int area_retarget_log;
                        if (area_retarget_log < 8) {
                            area_retarget_log++;
                            fprintf(stderr,
                                    "  SoftLoad sprite-ptr %08X/%08X -> "
                                    "ROM+%X\n",
                                    r_[1], r_[2], off);
                        }
                        r_[1] = softload_tools_rom_area;
                        r_[2] = softload_tools_rom_area + off;
                        area = r_[1];
                    }
                }
                // R2 = SoftLoad sprite pointer (size word then name) instead
                // of a C name string — advance to the name. Do NOT do this
                // when bit 9 is set (R2 is already a sprite pointer for
                // CheckSpriteName / Select by pointer).
                if ((reason & 0x200u) == 0 && r_[2] > 0x1000u) {
                    uint32_t k0 = ld32(r_[2]);
                    uint8_t c4 = ld8(r_[2] + 4u);
                    if (k0 >= 0x40u && k0 < 0x800u &&
                        ((c4 >= 'A' && c4 <= 'Z') ||
                         (c4 >= 'a' && c4 <= 'z'))) {
                        static int key_fix_log;
                        if (key_fix_log < 8) {
                            key_fix_log++;
                            fprintf(stderr,
                                    "  SoftLoad SelectSprite name at "
                                    "sprite+4 (r2 %08X -> %08X)\n",
                                    r_[2], r_[2] + 4u);
                        }
                        r_[2] += 4u;
                    }
                }
                // WindowBackground tile_*: SoftLoad Redraw SelectSprites from
                // [window+0x100]. Corrupt RAM areas miss tile_1 — retarget to
                // ROM WimpSprites that contain the tiles.
                if ((reason & 0xFFu) == 24u && (reason & 0x200u) == 0 &&
                    r_[2] > 0x1000u) {
                    char tnm[13] = {0};
                    for (int k = 0; k < 12; k++) {
                        uint8_t c = ld8(r_[2] + (uint32_t)k);
                        if (!c) break;
                        tnm[k] = (char)c;
                    }
                    if (tnm[0] == 't' && tnm[1] == 'i' && tnm[2] == 'l' &&
                        tnm[3] == 'e' && tnm[4] == '_') {
                        if (!softload_area_has_sprite(*this, r_[1], tnm) &&
                            softload_area_has_sprite(*this, softload_tile_rom_area,
                                                     tnm)) {
                            static int tile_retarget_log;
                            if (tile_retarget_log < 16) {
                                tile_retarget_log++;
                                fprintf(stderr,
                                        "  SoftLoad tile SelectSprite \"%s\" "
                                        "area %08X -> ROM %08X\n",
                                        tnm, r_[1], softload_tile_rom_area);
                            }
                            r_[1] = softload_tile_rom_area;
                            area = r_[1];
                            sz = ld32(area);
                        }
                    }
                }
                // Title-bar tools: SoftLoad Wimp asks for pressed "p…" sprites
                // that are absent from Tools (e.g. ptbarlcap22). Fall back to
                // the unpressed name in the caller's name buffer.
                if ((reason & 0xFFu) == 24u && (reason & 0x200u) == 0 &&
                    r_[2] > 0x1000u && softload_tools_rom_area &&
                    (r_[1] == softload_tools_rom_area ||
                     r_[1] == softload_tools_ram_area)) {
                    char nm[13] = {0};
                    for (int k = 0; k < 12; k++) {
                        uint8_t c = ld8(r_[2] + (uint32_t)k);
                        if (!c) break;
                        nm[k] = (char)c;
                    }
                    auto spr_exists = [&](const char *want) -> bool {
                        uint32_t asz = ld32(r_[1]);
                        uint32_t n = ld32(r_[1] + 4u);
                        uint32_t o = ld32(r_[1] + 8u);
                        for (uint32_t i = 0; i < n && o + 16u < asz; i++) {
                            uint32_t ssz = ld32(r_[1] + o);
                            bool match = true;
                            for (int k = 0; k < 12; k++) {
                                uint8_t c = ld8(r_[1] + o + 4u + (uint32_t)k);
                                char w = want[k];
                                if (!w) {
                                    if (c) match = false;
                                    break;
                                }
                                if (c != (uint8_t)w) {
                                    match = false;
                                    break;
                                }
                            }
                            if (match) return true;
                            if (ssz < 16u || o + ssz <= o || o + ssz > asz)
                                break;
                            o += ssz;
                        }
                        return false;
                    };
                    if (nm[0] == 'p' && nm[1]) {
                        if (!spr_exists(nm) && spr_exists(nm + 1)) {
                            static int pfall_log;
                            if (pfall_log < 12) {
                                pfall_log++;
                                fprintf(stderr,
                                        "  SoftLoad sprite p-fallback \"%s\" "
                                        "-> \"%s\"\n",
                                        nm, nm + 1);
                            }
                            for (int k = 0; k < 11; k++)
                                st8(r_[2] + (uint32_t)k,
                                    (uint8_t)nm[k + 1]);
                            st8(r_[2] + 11u, 0);
                        }
                    }
                    // During Desktop Redraw, missing furniture sprites abort
                    // SoftLoad's paint. Map unknown names to the first ROM
                    // Tools sprite so Redraw can continue plotting fills.
                    if (softload_redraw_fix_sp && nm[0] && !spr_exists(nm)) {
                        uint32_t o0 = ld32(r_[1] + 8u);
                        char alt[13] = {0};
                        if (o0 >= 16u && o0 + 16u < ld32(r_[1])) {
                            for (int k = 0; k < 12; k++) {
                                uint8_t c = ld8(r_[1] + o0 + 4u + (uint32_t)k);
                                if (!c) break;
                                alt[k] = (char)c;
                            }
                        }
                        if (alt[0]) {
                            static int miss_log;
                            if (miss_log < 16) {
                                miss_log++;
                                fprintf(stderr,
                                        "  SoftLoad Redraw sprite-miss \"%s\" "
                                        "-> \"%s\"\n",
                                        nm, alt);
                            }
                            for (int k = 0; k < 12; k++)
                                st8(r_[2] + (uint32_t)k, (uint8_t)alt[k]);
                        }
                    }
                }
                bus_.softload_fixup_sprite_names(r_[1]);
                static int key_log;
                if (key_log < 12 && r_[2] > 0x1000u) {
                    key_log++;
                    fprintf(stderr, "  SelectSprite key bytes:");
                    for (int i = 0; i < 12; i++)
                        fprintf(stderr, " %02X", ld8(r_[2] + (uint32_t)i));
                    fprintf(stderr,
                            "  area=%08X hdr %08X %08X %08X %08X\n",
                            r_[1], ld32(r_[1]), ld32(r_[1]+4),
                            ld32(r_[1]+8), ld32(r_[1]+12));
                }
            }
        }
        // SoftLoad OS_DynamicArea (&66): log create/resize for WSP diagnosis.
        if (n == 0x66u && softload_seen_banter) {
            static int da_log;
            if (da_log < 40) {
                da_log++;
                char name[5] = {0};
                uint32_t nm = r_[1];
                // Named create often passes 4-char id in r1; resize uses DA number.
                for (int i = 0; i < 4; i++) {
                    char c = (char)((nm >> (8*i)) & 0xff);
                    name[i] = (c >= 32 && c < 127) ? c : '.';
                }
                fprintf(stderr,
                        "  OS_DynamicArea reason=%u r1=%08X ('%s') r2=%08X r3=%08X "
                        "r4=%08X r5=%08X pc=%08X\n",
                        r_[0], r_[1], name, r_[2], r_[3], r_[4], r_[5], r_[15]);
                // Do not plant post-hooks here — SoftLoad SWI sites are hot and
                // early plants wedge boot. Entry log is enough.
            }
        }
        if (n == 0x42u) {
            static uint32_t mono_cs;
            static uint32_t mono_polls;
            if ((++mono_polls & 0x3FFu) == 0)
                mono_cs += 1;
            r_[0] = mono_cs;
            cpsr_ &= ~(1u << 28);
            return;
        }
        // SpriteExtend does: BL setup; XOS_ReadPalette; BVS join; ADR lr;
        // MOV pc,r0. Incomplete VDU leaves r0 as data → wild PC.
        // During IBar PlotSprite supply a MOV pc,lr callout so SoftLoad
        // continues the native sprite blit instead of skipping via BVS.
        // SoftLoad PlotSprite callout after ReadPalette must actually paint.
        // SoftLoad's real callout converts/plots; MOV pc,lr left a blank bar
        // (desk261). Fall through to SoftLoad OS_ReadPalette so SoftLoad's
        // own conversion routine is returned in r0.
        if (n == 0x36u && softload_ibar_redrawing) {
            static int pal_ibar_log;
            if (pal_ibar_log < 12) {
                pal_ibar_log++;
                fprintf(stderr,
                        "  OS_ReadPalette IBar → SoftLoad (was r0=%08X) "
                        "pc=%08X\n",
                        r_[0], r_[15]);
            }
            bus_.set_softload_screen_guard_bytes(640u * 480u);
            // Fall through to SoftLoad.
        } else if (n == 0x36u && !softload_redraw_fix_sp) {
            static int pal_log;
            if (pal_log < 16) {
                pal_log++;
                fprintf(stderr,
                        "  OS_ReadPalette stub V-set (skip callout) "
                        "r0=%08X pc=%08X\n",
                        r_[0], r_[15]);
            }
            cpsr_ |= (1u << 28);
            return;
        }
        if (n == 0x36u && softload_redraw_fix_sp) {
            bus_.set_softload_screen_guard_bytes(640u * 480u);
            static int pal_ok_log;
            if (pal_ok_log < 8) {
                pal_ok_log++;
                fprintf(stderr,
                        "  OS_ReadPalette Redraw → SoftLoad r0=%08X "
                        "pc=%08X\n",
                        r_[0], r_[15]);
            }
            // Fall through to SoftLoad (tile plots need the real callout).
        }
        // SoftLoad screen base probe (Vdu var 148/149 = ScreenStart/DisplayStart).
        // Also hook during iconbar paint so we can fix SoftLoad's broken
        // XWindLimit/YWindLimit (seen as 3) before SpriteExtend plots.
        if (n == 0x31u && softload_seen_banter) {
            static int vdu_log;
            bool log_it = (vdu_log < 12);
            if (log_it) {
                vdu_log++;
                fprintf(stderr, "  OS_ReadVduVariables in=%08X out=%08X pc=%08X:\n",
                        r_[0], r_[1], r_[15]);
                for (int i = 0; i < 12; i++) {
                    int32_t v = (int32_t)ld32(r_[0] + (uint32_t)i * 4u);
                    if (v == -1) break;
                    fprintf(stderr, "    req[%d]=%d\n", i, (int)v);
                }
            }
            bool want148 = false;
            bool want_wind = false;
            for (int i = 0; i < 16; i++) {
                int32_t v = (int32_t)ld32(r_[0] + (uint32_t)i * 4u);
                if (v == -1) break;
                if (v == 148 || v == 149) want148 = true;
                if (v == 9 || v == 10) want_wind = true;
            }
            if ((want148 || want_wind || softload_ibar_redrawing) &&
                !softload_sel_pending) {
                uint32_t swi = r_[15] - 8u;
                softload_sel_sav[0] = r_[0];
                softload_sel_sav[1] = r_[1];
                softload_sel_sav[2] = 0x31u;
                softload_sel_sav[3] = 4; // VDU result dump + fixup
                softload_sel_swi = swi;
                softload_sel_next = ld32(swi + 4);
                st32(swi + 4, 0xEF055AA2u);
                softload_sel_pending = true;
                softload_sel_reissue = false;
            }
        }
        // OS_SetColour: SoftLoad SpriteExtend follows ReadPalette with SetColour.
        // After our Redraw ReadPalette stub leaves r0=callout, SoftLoad's real
        // SetColour may treat r0 as a code pointer — keep a success no-op.
        if (n == 0x37u) {
            cpsr_ &= ~(1u << 28);
            return;
        }
        // Supervisor CLI blocks on OS_ReadLine (&0E), not ReadC. After the
        // Supervisor banner, plant "Desktop" in the line buffer and return.
        if (n == 0x0Eu && softload_readc_feed) {
            uint32_t buf = r_[0];
            uint32_t maxlen = r_[1] ? r_[1] : 32u;
            const char *s = softload_readc_feed;
            uint32_t len = 0;
            while (s[len] && len + 1 < maxlen) {
                st8(buf + len, (uint8_t)s[len]);
                len++;
            }
            st8(buf + len, 13); // CR terminator as ReadLine leaves
            r_[1] = len;
            fprintf(stderr,
                    "  OS_ReadLine feed \"%s\" (len=%u) buf=%08X\n",
                    s, len, buf);
            // IconSprites just finished before Desktop; keep the WSP handle.
            if (softload_cmdline_i == 1 && softload_wimp_sprite_area)
                bus_.softload_fixup_sprite_names(softload_wimp_sprite_area);
            softload_cmdline_i++;
            softload_readc_feed = softload_cmdline_seq[softload_cmdline_i];
            softload_readc_feed_i = 0;
            softload_swi_trace = 4000; // keep tracing through Desktop Wimp bring-up
            cpsr_ &= ~((1u << 28) | (1u << 29)); // V clear, C clear
            return;
        }
        // Supervisor CLI blocks on OS_ReadC (&04). After banter, feed the
        // pending desktop command one character at a time, then Return.
        if (n == 0x04u && softload_readc_feed) {
            char c = softload_readc_feed[softload_readc_feed_i];
            if (c) {
                r_[0] = (uint8_t)c;
                softload_readc_feed_i++;
            } else {
                r_[0] = 13; // Return
                softload_readc_feed = nullptr;
                fprintf(stderr, "  OS_ReadC feed done (Return) -> Desktop\n");
                softload_swi_trace = 800;
            }
            cpsr_ &= ~(1u << 28);
            return;
        }
        // SoftLoad heap validate storms into MessageTrans "NotABlock" after
        // banter (heap already inconsistent). Once banter is seen, service
        // OS_Heap here: Claim from a bump region, Free/Extend as no-ops.
        if (n == 0x1Du) {
            static int heap_log;
            uint32_t reason = r_[0] & 0xFFu;
            if (heap_log < 80) {
                heap_log++;
                fprintf(stderr,
                        "  OS_Heap reason=%u r1=%08X r2=%08X r3=%08X "
                        "pc=%08X lr=%08X%s\n",
                        reason, r_[1], r_[2], r_[3], r_[15], r_[14],
                        softload_seen_banter ? " [post-banter]" : "");
            }
            // One-shot layout dump when SoftLoad first touches the WSP heap.
            if (r_[1] == 0x06FCD000u) {
                static int wsp_heap_ops;
                if (wsp_heap_ops < 4) {
                    char tag[32];
                    snprintf(tag, sizeof tag, "OS_Heap r0=%u #%d", reason,
                             wsp_heap_ops);
                    softload_dump_wsp_heap(*this, r_[1], tag);
                    wsp_heap_ops++;
                }
                // After Init has written "Heap", reserve Tools before Claims
                // walk into the sprite pool (Desktop CreateWindow).
                if (reason == 2 || reason == 5)
                    softload_maybe_reserve_tools_in_wsp(*this, r_[1]);
            }
            if (softload_seen_banter) {
                // Only stub Free: Claim must reach SoftLoad so Wimp/Desktop
                // get real heap blocks (bump Claim caused Illegal window
                // handle after Wimp_Initialise).
                if (reason == 3) { // Free — ignore mismatched bump blocks
                    cpsr_ &= ~(1u << 28);
                    return;
                }
            }
        }
    }
    // SoftLoad module init calls OS_SynchroniseCodeAreas (&6E) after
    // Service_ModulePostInit. SoftLoad's own table does not claim it on this
    // A9 image (NoSuchSWI → DefaultErrorHandler → RdchV wait). Our memory is
    // coherent; treat it as a successful no-op.
    // Do NOT stub OS_DynamicArea/OS_Memory — SoftLoad owns those handlers.
    {
        uint32_t n = (insn & 0x00ffffff) & ~0x20000u;
        if (n == 0x6Eu) {
            static int sync_log;
            if (sync_log < 8) {
                sync_log++;
                fprintf(stderr,
                        "  OS_SynchroniseCodeAreas stub r0=%08X r1=%08X "
                        "pc=%08X\n",
                        r_[0], r_[1], r_[15]);
            }
            cpsr_ &= ~(1u << 28);
            return;
        }
        // Free module SWI chunk (&444C0). IDEFS/CDFS call Free_Register during
        // FS init, but Free is a desktop module and not live yet → NoSuchSWI →
        // DefaultErrorHandler → RdchV park. Accept Register/DeRegister as
        // no-ops so filing-system bring-up can continue.
        if (n >= 0x444C0u && n <= 0x444CFu) {
            static int free_log;
            if (free_log < 8) {
                free_log++;
                fprintf(stderr,
                        "  Free_SWI &%X stub r0=%08X r1=%08X pc=%08X\n",
                        n, r_[0], r_[1], r_[15]);
            }
            cpsr_ &= ~(1u << 28);
            return;
        }
        // CDFS SWI chunk (&41240..): driver code calls into CDFS before the
        // chunk is claimed (seen as NoSuchSWI &41256). Stub the range.
        if (n >= 0x41240u && n <= 0x4127Fu) {
            static int cdfs_log;
            if (cdfs_log < 8) {
                cdfs_log++;
                fprintf(stderr,
                        "  CDFS_SWI &%X stub r0=%08X r1=%08X pc=%08X\n",
                        n, r_[0], r_[1], r_[15]);
            }
            cpsr_ &= ~(1u << 28);
            return;
        }
        // SoundDMA/Channels/Scheduler (&40140/&40180/&401C0).
        if (n >= 0x40140u && n <= 0x401FFu) {
            static int sound_log;
            if (sound_log < 12) {
                sound_log++;
                fprintf(stderr,
                        "  Sound_SWI &%X stub r0=%08X r1=%08X pc=%08X\n",
                        n, r_[0], r_[1], r_[15]);
            }
            cpsr_ &= ~(1u << 28);
            return;
        }
        // SharedCLibrary must run real LibInit — do not stub &80680.
        // FontManager / ImageFileRender / ImageFileConvert / Internet / MimeMap.
        // SoftLoad ships ColourTrans (&40740) in-ROM — do NOT stub it; Wimp
        // solid fills and sprite plots need the real SetGCOL/Translate path.
        if ((n >= 0x40080u && n <= 0x400BFu) ||
            (n >= 0x562C0u && n <= 0x562FFu) ||
            (n >= 0x56840u && n <= 0x5687Fu) ||
            (n >= 0x41200u && n <= 0x4123Fu) ||
            (n >= 0x4A200u && n <= 0x4A20Fu) ||
            (n >= 0x4AF50u && n <= 0x4AF5Fu)) {
            static int late_mod_log;
            if (late_mod_log < 24) {
                late_mod_log++;
                fprintf(stderr,
                        "  LateMod_SWI &%X stub r0=%08X r1=%08X pc=%08X\n",
                        n, r_[0], r_[1], r_[15]);
            }
            cpsr_ &= ~(1u << 28);
            return;
        }
        // OS_CallASWI (&6F) / OS_CallASWIR12 (&71): expand target + same stubs.
        if (n == 0x6Fu || n == 0x71u) {
            uint32_t target =
                ((n == 0x6Fu) ? r_[9] : r_[12]) & ~0x20000u;
            if ((target >= 0x40080u && target <= 0x400BFu) ||
                (target >= 0x40140u && target <= 0x401FFu) ||
                (target >= 0x41200u && target <= 0x4127Fu) ||
                (target >= 0x444C0u && target <= 0x444CFu) ||
                (target >= 0x4A200u && target <= 0x4A20Fu) ||
                (target >= 0x4AF50u && target <= 0x4AF5Fu) ||
                (target >= 0x562C0u && target <= 0x562FFu) ||
                (target >= 0x56840u && target <= 0x5687Fu)) {
                static int aswi_log;
                if (aswi_log < 12) {
                    aswi_log++;
                    fprintf(stderr,
                            "  CallASWI &%X stub (via &%X) r0=%08X r1=%08X "
                            "pc=%08X\n",
                            target, n, r_[0], r_[1], r_[15]);
                }
                cpsr_ &= ~(1u << 28);
                return;
            }
        }
        // OS_GenerateError (&2B) NotABlock (&185): return like X-bit so SoftLoad
        // does not park in DefaultErrorHandler/RdchV without a keyboard IRQ.
        if (n == 0x2Bu && r_[0] > 0x1000u && r_[0] < 0x04000000u) {
            uint32_t errnum = ld32(r_[0]);
            if (errnum == 0x185u) {
                static int nab_ge;
                if (nab_ge < 8) {
                    nab_ge++;
                    fprintf(stderr,
                            "  OS_GenerateError NotABlock → X-return "
                            "pc=%08X\n",
                            r_[15]);
                }
                softload_escape_pulse = 8;
                cpsr_ |= (1u << 28);
                return;
            }
        }
    }
    // SoftLoad / FileSwitch: A15 never reaches CMOS SelectFS. After the first
    // AddFS, ResourceFS is FS #255 in slot 0xFF. Mark selected + plant NoSuchSWI
    // trampoline; numeric SelectFS → #255.
    {
        uint32_t n = (insn & 0x00ffffff) & ~0x20000u;
        if (n == 0x29) {
            if (r_[0] == 12) {
                softload_addfs_count++;
                if (softload_addfs_count == 1)
                    softload_first_fs_info = r_[1];
                fprintf(stderr,
                        "  AddFS #%d r1=%08X pc=%08X\n",
                        softload_addfs_count, r_[1], r_[15]);
            }
            if (softload_addfs_count >= 1 && softload_fileswitch_pw == 0 &&
                r_[0] != 12) {
                const uint32_t empty = 0x038A0880u;
                for (uint32_t page = 0x01000000u; page < 0x03000000u;
                     page += 0x1000u) {
                    for (uint32_t off = 0; off < 0x1000u; off += 4u) {
                        uint32_t addr = page + off;
                        if (ld32(addr) != 0x7FFu) continue;
                        uint32_t pw = addr - 0x470u;
                        uint32_t base = pw + 0x70u;
                        if (ld32(base) != empty) continue;
                        uint32_t sff = ld32(base + 0x3FCu);
                        if (sff == empty || sff == 0) continue;
                        softload_fileswitch_pw = pw;
                        st32(pw + 0x4Cu, 0x101u);
                        st32(pw + 0x3Cu, 0x101u);
                        fprintf(stderr,
                                "  FStab: marked selected pw=%08X slotFF=%08X "
                                "(+18=%08X +38=%08X) on FSControl r0=%u\n",
                                pw, sff, ld32(sff + 0x18u), ld32(sff + 0x38u),
                                (unsigned)r_[0]);
                        if (!softload_nosuch_patched &&
                            ld32(0x0380A43Cu) == 0xE92D401Eu) {
                            softload_nosuch_insn = 0xE92D401Eu;
                            st32(0x0380A43Cu, 0xEF055AA5u);
                            softload_nosuch_patched = true;
                            fprintf(stderr,
                                    "  NoSuchSWI: trampoline at 0380A43C\n");
                        }
                        page = 0x03000000u;
                        break;
                    }
                }
            }
            if (r_[0] == 14 && r_[1] < 0x100u)
                r_[1] = 0xFFu; // numeric SelectFS → ResourceFS (#255)
        }
        // MessageTrans_OpenFile / Lookup / GSLookup / ErrorLookup.
        if (!softload_sel_pending) {
            uint32_t mt = (insn & 0x00ffffff) & ~0x20000u;
            if (mt == 0x41505u) {
                static int gsl_log;
                if (gsl_log < 8) {
                    gsl_log++;
                    char tok[40];
                    tok[0] = 0;
                    if (r_[1] > 0x01000000u && r_[1] < 0x04000000u) {
                        for (int i = 0; i < 39; i++) {
                            char c = (char)ld8(r_[1] + (uint32_t)i);
                            if (c < 32 || c > 126) { tok[i] = 0; break; }
                            tok[i] = c;
                        }
                        tok[39] = 0;
                    }
                    fprintf(stderr,
                            "  MT_GSLookup stub Vset \"%s\" r0=%08X pc=%08X\n",
                            tok, r_[0], r_[15]);
                }
                cpsr_ |= (1u << 28);
                return;
            }
            if (mt == 0x41502u && r_[0] == 0) {
                static int tok_loop;
                if (tok_loop < 4) {
                    tok_loop++;
                    fprintf(stderr,
                            "  MT_Lookup r0=0 stub (TokNFnd loop break) "
                            "r1=%08X pc=%08X\n",
                            r_[1], r_[15]);
                }
                cpsr_ |= (1u << 28);
                return;
            }
            if (mt == 0x41506u && r_[1] == 0) {
                static int err_loop;
                if (err_loop < 4) {
                    err_loop++;
                    fprintf(stderr,
                            "  MT_ErrorLookup r1=0 stub Vset (TokNFnd) "
                            "r0=%08X pc=%08X\n",
                            r_[0], r_[15]);
                }
                cpsr_ |= (1u << 28);
                return;
            }
            if (mt == 0x41501u || mt == 0x41502u || mt == 0x41506u) {
                static int mt_hooks;
                char tok[48];
                tok[0] = 0;
                if (r_[1] > 0x01000000u && r_[1] < 0x04000000u) {
                    for (int i = 0; i < 47; i++) {
                        char c = (char)ld8(r_[1] + (uint32_t)i);
                        if (c < 32 || c > 126) { tok[i] = 0; break; }
                        tok[i] = c;
                    }
                    tok[47] = 0;
                }
                static int mt_storm_logs;
                bool interesting =
                    (r_[0] == 0xF70u) ||
                    (tok[0] && (strstr(tok, "Supervisor") ||
                                strstr(tok, "Kernel.Messages") ||
                                strstr(tok, "StartSuper") ||
                                strstr(tok, "NoSuchSWI") ||
                                strstr(tok, "Escape") ||
                                strstr(tok, "Font_") ||
                                strstr(tok, "TokNFnd") ||
                                strstr(tok, "NotABlock")));
                // NotABlock/TokNFnd: do not steal Lookup — formatter stack
                // unwinds are fragile. ReadPalette V-set avoids the heap
                // smash that led here; leave SoftLoad's MessageTrans alone.
                bool storm_sample =
                    softload_swi_trace > 0 &&
                    (mt == 0x41502u || mt == 0x41506u) &&
                    mt_storm_logs < 40;
                if (interesting || storm_sample || mt_hooks < 60) {
                    if (!interesting) {
                        if (storm_sample) mt_storm_logs++;
                        else mt_hooks++;
                    }
                    uint32_t swi = r_[15] - 8;
                    softload_sel_sav[0] = r_[0];
                    softload_sel_sav[1] = r_[1];
                    softload_sel_sav[2] = mt;
                    softload_sel_sav[3] = 2;
                    softload_sel_swi = swi;
                    softload_sel_next = ld32(swi + 4);
                    st32(swi + 4, 0xEF055AA2u);
                    softload_sel_pending = true;
                    softload_sel_reissue = false;
                    fprintf(stderr,
                            "  MT_%s r0=%08X r1=%08X \"%s\" pc=%08X",
                            mt == 0x41501u ? "OpenFile" :
                            mt == 0x41506u ? "ErrorLookup" : "Lookup",
                            r_[0], r_[1], tok, r_[15]);
                    if (mt == 0x41506u && r_[0] > 0x1000u)
                        fprintf(stderr, " errnum=%08X", ld32(r_[0]));
                    if (strstr(tok, "NoSuchSWI"))
                        fprintf(stderr, " lastSWI=%06X", softload_last_swi);
                    fprintf(stderr, "\n");
                    if (mt == 0x41501u && strstr(tok, "BootCmds")) {
                        softload_swi_trace = 400;
                        softload_escape_pulse = 8;
                        fprintf(stderr,
                                "  SWItrace on (post BootCmds OpenFile) "
                                "esc104=%02X\n",
                                ld8(0x104));
                    }
                    if (mt == 0x41502u && strstr(tok, "WSP")) {
                        softload_swi_trace = 800;
                        fprintf(stderr, "  SWItrace on (post WSP Lookup)\n");
                    }
                    if (mt == 0x41502u && strstr(tok, "Supervisor")) {
                        softload_cmdline_i = 0;
                        softload_readc_feed = softload_cmdline_seq[0];
                        softload_readc_feed_i = 0;
                        softload_escape_pulse = 0;
                        st8(0x104, (uint8_t)(ld8(0x104) & ~0x40u));
                        fprintf(stderr,
                                "  ReadC feed armed (\"%s\" after Supervisor)\n",
                                softload_readc_feed);
                        softload_swi_trace = 800;
                    }
                    if (mt == 0x41502u && strstr(tok, "Error:"))
                        softload_escape_pulse = 8;
                    // Fall through so SoftLoad still executes the SWI; the
                    // &55AA2 trampoline at SWI+4 logs the return.
                }
            }
        }
    }
    } // softload_boot: RISC OS 5 takes the real SWI vector from here.

    // Watch one SWI number. "is the stack even calling our driver" is otherwise
    // unanswerable from outside the guest: a driver that never announced and
    // one whose announcement was ignored look identical.
    {
        static const char *w = getenv("CoreV5TE_SWIWATCH");
        static const uint32_t want = w ? (uint32_t) strtoul(w, nullptr, 0) : 0xFFFFFFFFu;
        uint32_t n = insn & 0x00ffffff;
        static const bool trace_wimp = getenv("CoreV5TE_TASKMANAGER_WIMPTRACE") != nullptr;
        if (trace_wimp &&
            r_[15] >= 0xFC1AF000u && r_[15] < 0xFC1B2000u &&
            (n & ~0x20000u) >= 0x400C0u &&
            (n & ~0x20000u) <= 0x400FFu) {
            fprintf(stderr, "  ** TM Wimp_%02X: r0=%08X r1=%08X r2=%08X r3=%08X r4=%08X r5=%08X r6=%08X pc=%08X\n",
                    (n & ~0x20000u) - 0x400C0u, r_[0], r_[1], r_[2], r_[3],
                    r_[4], r_[5], r_[6], r_[15]);
        }
        static const bool trace_swi = getenv("CoreV5TE_TASKMANAGER_ALLSWI") != nullptr;
        if (trace_swi &&
            r_[15] >= 0xFC1AF000u && r_[15] < 0xFC1B2000u) {
            fprintf(stderr, "  ** TM SWI %06X: r0=%08X r1=%08X r2=%08X r3=%08X r4=%08X r5=%08X r6=%08X pc=%08X\n",
                    n, r_[0], r_[1], r_[2], r_[3], r_[4], r_[5], r_[6],
                    r_[15]);
        }
        static const bool trace_app = getenv("CoreV5TE_TASKMANAGER_APPTRACE") != nullptr;
        if (trace_app &&
            ((r_[15] >= 0x20140000u && r_[15] < 0x20160000u) ||
             ((n & ~0x20000u) >= 0x42680u &&
              (n & ~0x20000u) < 0x42690u))) {
            fprintf(stderr, "  ** TM APP SWI %06X: r0=%08X r1=%08X r2=%08X r3=%08X r4=%08X r5=%08X r6=%08X pc=%08X\n",
                    n, r_[0], r_[1], r_[2], r_[3], r_[4], r_[5], r_[6],
                    r_[15]);
        }
        // Optionally require a particular R1 too. OS_ServiceCall fires
        // constantly, so watching it is only useful for one service number.
        static const char *r1s = getenv("CoreV5TE_SWIWATCH_R1");
        static const uint32_t want_r1 = r1s ? (uint32_t) strtoul(r1s, nullptr, 0) : 0xFFFFFFFFu;
        static const char *pcs = getenv("CoreV5TE_SWIWATCH_PC");
        static const uint32_t want_pc = pcs ? (uint32_t) strtoul(pcs, nullptr, 0) : 0xFFFFFFFFu;
        if ((n & ~0x20000u) == want &&
            (want_r1 == 0xFFFFFFFFu || r_[1] == want_r1) &&
            (want_pc == 0xFFFFFFFFu || r_[15] == want_pc)) {
            fprintf(stderr, "  ** SWI %06X called: r0=%08X r1=%08X r2=%08X r3=%08X r4=%08X r5=%08X r6=%08X r10=%08X r12=%08X pc=%08X\n",
                    n, r_[0], r_[1], r_[2], r_[3], r_[4], r_[5], r_[6],
                    r_[10], r_[12], r_[15]);
            swi_watch_return_pc = r_[15];
            swi_watch_return_pending = true;
            swi_watch_return_r1 = r_[1];
            swi_watch_return_dump_r1 = getenv("CoreV5TE_SWIWATCH_R1BLOCK") != nullptr;
            // Dump the block R0 points at, for service calls that pass a
            // structure: "the call went out" and "the call went out with a
            // sane structure" are different claims.
            // Arm a PC trace for the next N instructions, so "who actually
            // ran after this service call" can be answered. Only meaningful
            // under the interpreter, which steps every instruction.
            {
                static const char *nz = getenv("CoreV5TE_SWITRACE_N");
                if (nz) swi_trace_left_ = (uint32_t) strtoul(nz, nullptr, 0);
            }
            if (getenv("CoreV5TE_SWIWATCH_R0")) {
                for (int i = 0; i < 8; i++)
                    fprintf(stderr, "       [r0+%02d] = %08X\n", i * 4, ld32(r_[0] + (uint32_t) i * 4));
            }
            if (getenv("CoreV5TE_SWIWATCH_R1BLOCK")) {
                for (int i = 0; i < 10; i++)
                    fprintf(stderr, "       [r1+%02d] = %08X\n", i * 4,
                            ld32(r_[1] + (uint32_t)i * 4));
            }
        }
    }
    if (swi_hook_ && swi_hook_(insn & 0x00ffffff, *this, swi_ctx_))
        return;   // intercepted by the host (e.g. HostFS3) - no exception
    take_exception(VEC_SWI, MODE_SVC, r_[15] - 4, false);
    guest_swi_ = true;   // return to instruction + 4
}

// CoreV5TE_UNDEFTRACE: name the instruction we refused to execute. "Undefined
// instruction at &X" from the guest says WHERE but not WHAT, and the two
// questions have completely different answers - a genuinely invalid opcode is
// the guest's problem, an ARMv5TE/XScale encoding we have not implemented is
// ours. Rate-limited per distinct opcode: a module that hits one in a loop
// produces a hundred thousand of these otherwise.
void ARM::op_undefined(uint32_t insn)
{
    static const bool on = getenv("CoreV5TE_UNDEFTRACE") != nullptr;
    if (on) {
        static thread_local uint32_t seen[16] = {0};
        static thread_local int nseen = 0;
        bool fresh = true;
        for (int i = 0; i < nseen; i++) if (seen[i] == insn) { fresh = false; break; }
        if (fresh) {
            if (nseen < 16) seen[nseen++] = insn;
            fprintf(stderr, "UNDEF insn=%08x pc=%08x cpsr=%08x mode=%02x "
                            "cond=%x op=%03x\n",
                    insn, r_[15] - 8, cpsr_, cpsr_ & PSR_MODE,
                    insn >> 28, (insn >> 20) & 0xff);
            fflush(stderr);
        }
    }
    // SoftLoad's undef handler routes non-coprocessor UDFs into an FPA bounce
    // path that LDM's PC from an FPA context SoftLoad never built (we stub CP1
    // as absent). That lands on 0 / e7ffffff and loops forever. Skip those
    // instructions inside the SoftLoad image, and the low-vector poison word,
    // so boot can continue.
    {
        uint32_t fault = r_[15] - 8;
        uint32_t cls = (insn >> 24) & 0xfu;
        bool copro = (cls == 0xeu || cls == 0xcu || cls == 0xdu);
        bool softload = fault >= 0x03800000u && fault < 0x03C00000u;
        bool vector_poison = fault < 0x1000u && insn == 0xE7FFFFFFu;
        if (!copro && (softload || vector_poison)) {
            r_[15] = fault + 4;   // skip faulting insn
            branched_ = true;
            return;
        }
    }
    take_exception(VEC_UNDEF, MODE_UND, r_[15] - 4, false);
}

// ARMv5TE "miscellaneous instructions": everything in data-processing opcodes
// 8..0xb, S=0, bits 7-4 != 0. Reached only through the gate in
// op_data_processing, which has already ruled out MRS/MSR.
//
// Encoding is bits 7-4 (op) plus bits 22-21 for the branch/count group. See
// references/arm-decode.md in the cpu-emulator-dev skill for the full table.
void ARM::op_misc(uint32_t insn)
{
    uint32_t op   = (insn >> 4) & 0xf;
    uint32_t op21 = (insn >> 21) & 0x3;

    switch (op) {
    case 0x1:
        if (op21 == 0x1) {             // BX  - branch and exchange
            uint32_t t = read_reg(insn & 0xf);
            // Bit zero selects the instruction set, not part of the address.
            set_flag(PSR_T, t & 1);
            write_reg(15, t & ~1u);
            return;
        }
        if (op21 == 0x3) {             // CLZ - count leading zeros
            uint32_t v = read_reg(insn & 0xf);
            write_reg((insn >> 12) & 0xf, v ? (uint32_t) __builtin_clz(v) : 32);
            return;
        }
        break;

    case 0x3:                          // BLX (register)
        if (op21 == 0x1) {
            uint32_t t = read_reg(insn & 0xf);
            // Link to the instruction AFTER this one. r15 currently reads pc+8,
            // so pc+4 is r_[15]-4.
            write_reg(14, r_[15] - 4);
            set_flag(PSR_T, t & 1);
            write_reg(15, t & ~1u);
            return;
        }
        break;

    case 0x5:                          // QADD/QSUB/QDADD/QDSUB (saturating)
        op_saturating(insn);
        return;

    case 0x7:                          // BKPT
        // A software breakpoint takes the prefetch-abort vector. On this
        // machine there is no debug monitor, so that is the whole behaviour.
        take_exception(VEC_PABT, MODE_ABT, r_[15] - 4, false);
        return;

    default:
        // bits 7-4 == 1xx0 (op & 9 == 8): the DSP multiply family.
        if ((op & 0x9) == 0x8) { op_dsp_multiply(insn); return; }
        break;
    }

    op_undefined(insn);
}

// The ARMv5TE signed DSP multiplies: SMLAxy, SMULxy, SMLALxy, SMLAWy, SMULWy.
//
// NOTE FOR REVIEW: this is the group the cpu-emulator-dev skill flags as
// trap-prone - the x/y halfword convention and SMLAW's [47:16] extraction are
// easy to get subtly wrong, and it was implemented without hardware
// verification. The tests use hand-computed concrete values (which are checkable
// by eye) plus __builtin_add_overflow for the Q determination.
//
// Selection: bits 22-21 pick the operation; x = bit5 (Rm halfword), y = bit6
// (Rs halfword); a halfword is sign-extended to 32 bits. Register fields:
// Rd = 19-16, Rn = 15-12 (accumulate / RdLo for the Long form), Rs = 11-8,
// Rm = 3-0. The Q flag is sticky (set on saturation, never cleared here).
void ARM::op_dsp_multiply(uint32_t insn)
{
    uint32_t op21 = (insn >> 21) & 3;
    int rd = (insn >> 16) & 0xf, rn = (insn >> 12) & 0xf;
    int rs = (insn >> 8) & 0xf, rm = insn & 0xf;
    bool x = (insn >> 5) & 1, y = (insn >> 6) & 1;

    int32_t mfull = (int32_t) read_reg(rm), sfull = (int32_t) read_reg(rs);
    int32_t mh = (int16_t)(x ? (mfull >> 16) : (mfull & 0xffff));   // sign-extended
    int32_t sh = (int16_t)(y ? (sfull >> 16) : (sfull & 0xffff));

    switch (op21) {
    case 0: {   // SMLA<x><y>: Rd = SignedSat(Rm.x * Rs.y + Rn), Q on add overflow
        int32_t prod = mh * sh;               // 16x16 -> fits in 32 bits
        int32_t acc;
        if (__builtin_add_overflow(prod, (int32_t) read_reg(rn), &acc)) set_flag(PSR_Q, true);
        write_reg(rd, (uint32_t) acc);        // result written even on overflow
        return;
    }
    case 3:     // SMUL<x><y>: Rd = Rm.x * Rs.y (no accumulate, no Q)
        write_reg(rd, (uint32_t)(mh * sh));
        return;

    case 2: {   // SMLAL<x><y>: RdHi:RdLo += Rm.x * Rs.y (64-bit, no Q)
        int rdlo = rn, rdhi = rd;             // RdLo = 15-12, RdHi = 19-16
        int64_t acc = ((int64_t)(uint32_t) read_reg(rdhi) << 32) | (uint32_t) read_reg(rdlo);
        acc += (int64_t) mh * sh;
        write_reg(rdlo, (uint32_t) acc);
        write_reg(rdhi, (uint32_t)(acc >> 32));
        return;
    }

    default: {  // op21 == 1: SMLAW<y> (x=0, accumulate) / SMULW<y> (x=1, no acc)
        // 32x16 product; the result is bits [47:16] of the 48-bit product.
        int64_t prod = (int64_t) mfull * sh;
        int32_t top = (int32_t)(prod >> 16);
        if (x) {                              // SMULW<y>: no accumulate, no Q
            write_reg(rd, (uint32_t) top);
        } else {                              // SMLAW<y>: + Rn, Q on overflow
            int32_t acc;
            if (__builtin_add_overflow(top, (int32_t) read_reg(rn), &acc)) set_flag(PSR_Q, true);
            write_reg(rd, (uint32_t) acc);
        }
        return;
    }
    }
}

// Signed 32-bit saturating add/sub. Returns the saturated result and sets
// `sat` if it clamped - matching the host's vqadds_s32/vqsubs_s32 and FPSR QC
// bit exactly (verified in tests/arm against __builtin intrinsics).
static int32_t sat_add(int32_t a, int32_t b, bool &sat)
{
    int64_t r = (int64_t) a + (int64_t) b;
    if (r > INT32_MAX) { sat = true; return INT32_MAX; }
    if (r < INT32_MIN) { sat = true; return INT32_MIN; }
    return (int32_t) r;
}
static int32_t sat_sub(int32_t a, int32_t b, bool &sat)
{
    int64_t r = (int64_t) a - (int64_t) b;
    if (r > INT32_MAX) { sat = true; return INT32_MAX; }
    if (r < INT32_MIN) { sat = true; return INT32_MIN; }
    return (int32_t) r;
}

// QADD/QSUB/QDADD/QDSUB. Encoding: bits 22-21 select the operation,
// Rn = bits 19-16, Rd = bits 15-12, Rm = bits 3-0. The mnemonic operand order
// is Rd, Rm, Rn: the result is SAT(Rm +/- [2*]Rn). The Q flag is STICKY - these
// set it on saturation but never clear it; only writing CPSR clears it.
void ARM::op_saturating(uint32_t insn)
{
    uint32_t op = (insn >> 21) & 0x3;
    int32_t rm = (int32_t) read_reg(insn & 0xf);
    int32_t rn = (int32_t) read_reg((insn >> 16) & 0xf);
    bool sat = false;
    int32_t result;

    switch (op) {
    case 0: result = sat_add(rm, rn, sat); break;                 // QADD
    case 1: result = sat_sub(rm, rn, sat); break;                 // QSUB
    case 2: {                                                     // QDADD
        int32_t dn = sat_add(rn, rn, sat);   // SAT(2*Rn)
        result = sat_add(rm, dn, sat);       // SAT(Rm + that)
        break;
    }
    default: {                                                   // QDSUB
        int32_t dn = sat_add(rn, rn, sat);   // SAT(2*Rn)
        result = sat_sub(rm, dn, sat);       // SAT(Rm - that)
        break;
    }
    }

    if (sat) set_flag(PSR_Q, true);   // sticky: never cleared here
    write_reg((insn >> 12) & 0xf, (uint32_t) result);
}

// ------------------------------------------------------------------ exceptions

// CoreV5TE_ABTDUMP=<prefix> - one-shot forensic dump for a data abort taken by
// code running in the RMA (&20000000..&2FFFFFFF). The single-line ABTRACE
// report names the faulting instruction but not the module it belongs to nor
// the shape of the region it was walking; this writes enough guest memory to
// answer both offline: <prefix>.rma (the whole RMA image, so the module can be
// identified and disassembled), <prefix>.buf (the entire mapped region the
// faulting address ran off the end of, plus the first unmapped page) and
// <prefix>.map (the faulting registers and every mapped virtual range, which
// gives the exact extent of the dynamic area that ran out).
//
// That combination is what identified the Pinboard hi-res abort: .rma held the
// runtime-compiled sprite plotter to disassemble, .buf held the Wimp sprite
// pool so the last sprite's header could be read, and .map showed the pool's
// last mapped page ending exactly where the plotter read.
//
// Reads go through MMU::translate, which writes CP15's FSR/FAR on a miss - the
// registers the guest's abort handler is about to dispatch on - so they are
// snapshotted and restored, exactly as the ABTRACE block does.
void ARM::abt_dump(uint32_t pc, bool force)
{
    static const char *prefix = getenv("CoreV5TE_ABTDUMP");
    if (!prefix) return;
    // CoreV5TE_ABTDUMPROM widens the pc gate to also cover ROM code
    // (0xFC000000..0xFCFFFFFF) - the RMA-only default misses a fault taken
    // by ROM code that is itself walking a bad pointer handed to it by RMA
    // code, which is exactly the shape of a "shared kernel utility called
    // with a bad object pointer" bug.
    static const bool rom_too = getenv("CoreV5TE_ABTDUMPROM") != nullptr;
    bool in_rma = (pc >= 0x20000000u && pc < 0x30000000u);
    bool in_rom = rom_too && (pc >= 0xFC000000u && pc < 0xFD000000u);
    if (!force && !in_rma && !in_rom) return;
    // Faults below the system heap are the kernel's ordinary lazy mapping of
    // application space and happen constantly; only a fault in dynamic-area
    // space is interesting here. Override with CoreV5TE_ABTDUMPFAR.
    static const uint32_t far_min = getenv("CoreV5TE_ABTDUMPFAR")
        ? (uint32_t) strtoul(getenv("CoreV5TE_ABTDUMPFAR"), nullptr, 0) : 0x30000000u;
    if (!force && cp15_ && cp15_->far() < far_min) return;
    static bool done = false;
    if (done) return;
    done = true;

    const uint32_t save_fsr = cp15_ ? cp15_->fsr() : 0;
    const uint32_t save_far = cp15_ ? cp15_->far() : 0;
    struct FaultRestore {
        CP15* cp; uint32_t fsr, far;
        ~FaultRestore() { if (cp) cp->set_fault(fsr, far); }
    } restore{cp15_, save_fsr, save_far};

    auto xlate = [&](uint32_t va, bool& f) -> uint32_t {
        f = false;
        if (!mmu_) return va;
        bool ff = false; uint32_t pa = mmu_->translate(va, Acc::Read, true, ff);
        if (ff) { f = true; return 0; }
        return pa;
    };
    auto rd32 = [&](uint32_t va, bool& f) -> uint32_t {
        uint32_t pa = xlate(va, f);
        if (f) return 0;
        const uint8_t* hp = bus_.host_ptr(pa & ~0xfffu);
        if (hp) return *reinterpret_cast<const uint32_t*>(hp + (pa & 0xffcu));
        Access ab = Access::Ok; uint32_t v = bus_.read32(pa, &ab);
        if (ab == Access::Abort) f = true;
        return v;
    };
    auto dump_range = [&](const char *suffix, uint32_t base, uint32_t bytes) {
        char path[512]; snprintf(path, sizeof path, "%s%s", prefix, suffix);
        FILE *fp = fopen(path, "wb");
        if (!fp) return;
        for (uint32_t o = 0; o < bytes; o += 4) {
            bool f = false; uint32_t w = rd32(base + o, f);
            if (f) w = 0;
            fwrite(&w, 4, 1, fp);
        }
        fclose(fp);
        fprintf(stderr, "ABTDUMP wrote %s (%08x..%08x)\n", path, base, base + bytes);
    };

    dump_range(".rma", 0x20000000u, 0x00400000u);
    // The whole contiguous mapped run that ends at the faulting address: for a
    // walk that fell off the end of a dynamic area, that run IS the area, so
    // its base and length are the area's base and length.
    uint32_t bufbase = save_far & ~0xfffu;
    // Contiguity is VIRTUAL, not physical: a dynamic area's pages come from
    // wherever the kernel's page pool had them, so walking down by physical
    // adjacency stops at the first page and finds nothing.
    while (bufbase > 0x1000u) {
        bool f = false; xlate(bufbase - 0x1000u, f);
        if (f) break;
        bufbase -= 0x1000u;
    }
    uint32_t buflen = (save_far + 0x1000u) - bufbase;
    if (buflen > 0x01000000u) { bufbase = (save_far + 0x1000u) - 0x01000000u; buflen = 0x01000000u; }
    dump_range(".buf", bufbase, buflen);

    // .stk: the live call stack around r13 at the moment of the fault. Simple
    // push{...,lr}/pop{...,pc} leaf routines (no APCS frame-pointer chain)
    // cannot be walked structurally, but every genuine return address on the
    // stack is a ROM code address (0xFCxxxxxx) sitting at SOME word - dumping
    // raw and filtering for that range offline reconstructs the live call
    // chain empirically, which is more reliable than guessing callers from a
    // static BL scan.
    {
        uint32_t sp = r_[13] & ~3u;
        uint32_t base = (sp > 0x100u) ? sp - 0x100u : 0u;
        dump_range(".stk", base, 0x400u);
    }

    char path[512]; snprintf(path, sizeof path, "%s.map", prefix);
    if (FILE *fp = fopen(path, "w")) {
        fprintf(fp, "pc=%08x fsr=%08x far=%08x\n", pc, save_fsr, save_far);
        for (int i = 0; i < 16; i++) fprintf(fp, "r%d=%08x\n", i, r_[i]);
        // Contiguous mapped virtual ranges. Probing is translate-only: no bus
        // read, so device pages cannot be disturbed.
        uint32_t run_start = 0, run_pa = 0; bool in_run = false; uint32_t prev_pa = 0;
        for (uint64_t va = 0; va <= 0xC0000000ull; va += 0x1000) {
            bool f = false; uint32_t pa = 0;
            if (va < 0xC0000000ull) pa = xlate((uint32_t) va, f);
            else f = true;
            bool contig = in_run && !f && pa == prev_pa + 0x1000u;
            if (f || !contig) {
                if (in_run) fprintf(fp, "%08x..%08llx  pa %08x  (%llu KB)\n",
                                    run_start, (unsigned long long) va, run_pa,
                                    (unsigned long long) (va - run_start) / 1024);
                in_run = false;
            }
            if (!f && !in_run) { in_run = true; run_start = (uint32_t) va; run_pa = pa; }
            prev_pa = pa;
        }
        fclose(fp);
        fprintf(stderr, "ABTDUMP wrote %s\n", path);
    }
    fflush(stderr);
}

void ARM::take_exception(uint32_t vector, uint32_t new_mode, uint32_t ret_addr, bool set_fiq_mask)
{
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // A later context must acquire its own exclusive reservation.
    excl_valid_=false;
    // Data-abort diagnostic (CoreV5TE_ABTRACE): the guest kernel can say WHICH
    // address faulted but not WHICH instruction did it. ret_addr for a data
    // abort is the faulting PC + 8, so pc = ret_addr - 8 names the code.
    if (vector == VEC_DABT) {
        abt_dump(ret_addr - 8, false);
        static const int on = getenv("CoreV5TE_ABTRACE") ? atoi(getenv("CoreV5TE_ABTRACE")) : 0;
        if (on) {
            // Every read below goes through the MMU, and a read that faults
            // calls MMU::raise, which OVERWRITES CP15's FSR/FAR - the very
            // registers the kernel's handler is about to dispatch on. Snapshot
            // them and put them back, or the tracer changes the behaviour it is
            // supposed to observe (it did: with the r11/r12/sp dumps enabled,
            // aborts that had been recoverable started failing).
            const uint32_t save_fsr = cp15_ ? cp15_->fsr() : 0;
            const uint32_t save_far = cp15_ ? cp15_->far() : 0;
            struct FaultRestore {
                CP15* cp; uint32_t fsr, far;
                ~FaultRestore() { if (cp) cp->set_fault(fsr, far); }
            } restore{cp15_, save_fsr, save_far};

            uint32_t fpc = ret_addr - 8;
            bool f1 = false, f2 = false, f3 = false;
            uint32_t i0 = jit_read_code(fpc, f1);
            uint32_t im1 = jit_read_code(fpc - 4, f2);
            uint32_t ip1 = jit_read_code(fpc + 4, f3);
            fprintf(stderr, "DABT faulting pc=%08x insn=%08x [prev=%08x next=%08x] "
                            "cpsr=%08x mode=%02x r0=%08x r1=%08x r2=%08x r3=%08x "
                            "r4=%08x r5=%08x r6=%08x r9=%08x r10=%08x r11=%08x sp=%08x lr=%08x\n",
                    fpc, i0, im1, ip1, cpsr_, cpsr_ & PSR_MODE,
                    r_[0], r_[1], r_[2], r_[3], r_[4], r_[5], r_[6],
                    r_[9], r_[10], r_[11], r_[13], r_[14]);
            if (on >= 2) {
                // Level 2 adds what identifies the OFFENDING GUEST CODE rather
                // than the faulting ROM instruction: the fault status the kernel
                // will dispatch on, the remaining registers, and the bytes around
                // r11/r12 - which for the BASIC interpreter are its program-text
                // pointers, so the failing BASIC line is readable straight out of
                // the log.
                fprintf(stderr, "     fsr=%08x far=%08x r7=%08x r8=%08x r12=%08x\n",
                        save_fsr, save_far, r_[7], r_[8], r_[12]);
                const struct { const char *tag; uint32_t at; } dumps[] = {
                    { "r11", r_[11] }, { "r12", r_[12] }, { "sp", r_[13] },
                };
                for (const auto &d : dumps) {
                    if (!d.at) continue;
                    char txt[97]; size_t k = 0;
                    for (uint32_t i = 0; i < 96; i++) {
                        bool f = false;
                        uint32_t w = jit_read_code((d.at + i) & ~3u, f);
                        if (f) break;
                        char c = (char)((w >> (((d.at + i) & 3) * 8)) & 0xff);
                        txt[k++] = (c >= 0x20 && c < 0x7f) ? c : '.';
                    }
                    txt[k] = '\0';
                    fprintf(stderr, "     [%s=%08x] \"%s\"\n", d.tag, d.at, txt);
                }
            }
            if (on >= 3 && cp15_) {
                // Level 3 answers "would AMB_LazyFixUp accept this?" from the
                // kernel's own state: ZeroPage+AMBControl_ws -> workspace,
                // +8 = AMBMappedInNode, +&60 = AMBFlags, +&64 = MappedIn bitmap,
                // node+&44 = DANode_PMPSize (offsets read out of the ROM's own
                // AMB_MakeFullyHonest). Override the anchor with CoreV5TE_AMBWS.
                static const uint32_t wsp = getenv("CoreV5TE_AMBWS")
                    ? (uint32_t) strtoul(getenv("CoreV5TE_AMBWS"), nullptr, 0) : 0xFFFF0180u;
                bool f = false;
                uint32_t ws = jit_read_code(wsp, f);
                uint32_t node = f ? 0 : jit_read_code(ws + 8, f);
                uint32_t flags = f ? 0 : jit_read_code(ws + 0x60, f);
                uint32_t pmp = (f || !node) ? 0 : jit_read_code(node + 0x44, f);
                uint32_t pg = (save_far - 0x8000u) >> 12;
                uint32_t bmw = (f || save_far < 0x8000u) ? 0 : jit_read_code(ws + 0x64 + (pg >> 5) * 4, f);
                fprintf(stderr, "     AMB ws=%08x node=%08x flags=%08x pmp=%u page=%u "
                                "inslot=%d bitmapped=%d\n",
                        ws, node, flags, pmp, pg,
                        (save_far >= 0x8000u && pg < pmp) ? 1 : 0,
                        (bmw >> (pg & 31)) & 1);
            }
            fflush(stderr);
        }
    }
    uint32_t old_cpsr = cpsr_;
    switch_mode(new_mode);
    spsr_ = old_cpsr;
    r_[14] = ret_addr;
    cpsr_ = (old_cpsr & ~PSR_MODE) | new_mode;
    cpsr_ |= PSR_I;                    // IRQ masked on any exception entry
    if (set_fiq_mask) cpsr_ |= PSR_F;  // FIQ additionally masked on reset/FIQ
    cpsr_ &= ~(PSR_T | 0x0600fc00u);   // ARM state, no active Thumb IT block

    // High vectors. CP15 r1 bit 13 (the V bit) relocates the vector table from
    // 0x00000000 to 0xFFFF0000, and RISC OS uses it on this platform:
    // Kernel/hdr/Options sets HiProcVecs for Machine=Tungsten, so the kernel
    // installs its handlers at 0xFFFF0000 and puts a read-only compatibility
    // page at 0 instead.
    //
    // Ignoring the V bit does not fail where you would expect. The kernel boots,
    // enables the MMU, and runs happily until its FIRST exception - then vectors
    // to 0x0000000C, finds no handler, takes a prefetch abort, vectors to
    // 0x0000000C again, and spins there forever with no diagnostic.
    r_[15] = (cp15_ && cp15_->high_vectors()) ? (0xFFFF0000u | vector) : vector;
    branched_ = true;
}

} // namespace corev5te
