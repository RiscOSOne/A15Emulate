// SPDX-License-Identifier: CDDL-1.0
// Copyright (c) 2026 Martin Eastwood
// Part of IyonixVM. See LICENSE and PROVENANCE.md for provenance rules.
// CoreV5TE - ARM (ARMv3/ARMv4) processor core.
//
// Models the StrongARM SA-110 class CPU used by the Risc PC / A7000: 32-bit
// ARM instruction set, seven processor modes with banked registers, the CPSR,
// exceptions, and the coprocessor interface (CP15 hooks come later).
//
// Written from the ARM Architecture Reference Manual (DDI0100).
#pragma once
#include <cstdlib>
#include <cstdint>
#include "../bus/bus.h"
#include "mmu.h"     // MMU, CP15, Acc

namespace corev5te {

// CPSR[4:0] processor modes.
enum Mode : uint32_t {
    MODE_USR = 0x10, MODE_FIQ = 0x11, MODE_IRQ = 0x12, MODE_SVC = 0x13,
    MODE_ABT = 0x17, MODE_UND = 0x1b, MODE_SYS = 0x1f,
};

// CPSR flag / control bits.
enum : uint32_t {
    PSR_N = 1u << 31, PSR_Z = 1u << 30, PSR_C = 1u << 29, PSR_V = 1u << 28,
    PSR_Q = 1u << 27,   // ARMv5TE cumulative saturation flag (sticky)
    PSR_I = 1u << 7,  PSR_F = 1u << 6,  PSR_T = 1u << 5,  PSR_MODE = 0x1f,
};

// Exception vector addresses (low vectors; high-vector remap comes with CP15).
enum Vector : uint32_t {
    VEC_RESET = 0x00, VEC_UNDEF = 0x04, VEC_SWI = 0x08, VEC_PABT = 0x0c,
    VEC_DABT = 0x10, VEC_ADDR26 = 0x14, VEC_IRQ = 0x18, VEC_FIQ = 0x1c,
};

class ARM;
inline thread_local bool (*iris_video_hook)(ARM*,uint32_t)=nullptr;
class ARM {
public:
    explicit ARM(Bus& bus) : bus_(bus) { reset(); }

    Bus& bus() { return bus_; }
    const Bus& bus() const { return bus_; }

    // Power-on / hard reset: enter SVC, mask interrupts, PC = reset vector.
    void reset();

    // Execute a single instruction (or take a pending exception). Returns an
    // approximate cycle count (refined once timing matters).
    int step();

    // --- register / state access (for tests, the shell and later CP15) ---
    uint32_t reg(int i) const { return r_[i & 15]; }
    void     set_reg(int i, uint32_t v) { r_[i & 15] = v; }
    uint32_t cpsr() const { return cpsr_; }
    void     set_cpsr_raw(uint32_t v) { switch_mode(v & PSR_MODE); cpsr_ = v; }
    uint32_t spsr() const { return spsr_; }
    void     set_spsr_raw(uint32_t v) { spsr_ = v; }
    uint32_t mode() const { return cpsr_ & PSR_MODE; }

    // External interrupt lines (level-sensitive; the IOMD drives these later).
    void set_irq(bool active) { irq_line_ = active; }
    void set_fiq(bool active) { fiq_line_ = active; }

    // Optional MMU + CP15. Without them the CPU addresses the bus flat (used by
    // the CPU unit tests); with them, accesses translate and MRC/MCR reach CP15.
    void set_cp15(CP15* c) { cp15_ = c; if (c) c->set_arch_v7(arch_v7_); }
    void set_mmu(MMU* m)   { mmu_ = m; }

    // Model an ARMv7-A (Cortex-A15) core rather than the default ARMv5TE XScale:
    // enables MOVW/MOVT, LDREX/STREX, the media instructions, and the v7 CP15
    // surface. Set once at machine construction, before the guest runs.
    void set_arch_v7(bool v) { arch_v7_ = v; if (cp15_) cp15_->set_arch_v7(v); }
    bool arch_v7() const { return arch_v7_; }

    // SWI intercept: called on every SWI with (swi_number, this, ctx). If it
    // returns true the SWI is considered handled by the host (e.g. HostFS3) and
    // the SWI exception is NOT taken. Lets a reserved SWI chunk trap to the host.
    void set_swi_hook(bool (*fn)(uint32_t, ARM&, void*), void* ctx) { swi_hook_ = fn; swi_ctx_ = ctx; }

    // Privileged, abort-free guest peeks for host SWI accelerators. A miss
    // restores CP15 FSR/FAR so declining a plot cannot poison the guest abort
    // state. Always walks as privileged: the hook runs before the SWI
    // exception, often still in USR, but SpriteExtend would run in SVC.
    bool try_data_slice(uint32_t va, bool write, uint32_t &pa);
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    bool job_worker = false;
    bool try_job_fetch(uint32_t va, uint32_t &pa);
    bool try_user_phys(uint32_t va, bool write, uint32_t &pa);
    bool try_phys(uint32_t va, uint32_t &pa);
    bool try_ld32(uint32_t va, uint32_t &out);
    bool try_ld8 (uint32_t va, uint8_t  &out);

    bool has_cp15() const { return cp15_ != nullptr; }
    void jit_pair(uint32_t addr, uint32_t insn, uint32_t pc);
    void jit_assist(uint32_t insn, uint32_t pc);
    // Check every MMU slice before vector transfers change registers or memory.
    // False requests the normal fault-aware transfer without modifying data.
    bool vector_ram(uint32_t addr, void *regs, unsigned bytes, bool load);
    bool vector_access(uint32_t addr, unsigned bytes, bool load);
    // Guest memory helpers also used by host SWI handlers.
    uint32_t ld32(uint32_t va);
    void     st32(uint32_t va, uint32_t v);
    uint8_t  ld8 (uint32_t va);
    void     st8 (uint32_t va, uint8_t v);

    // ---- dynarec (JIT) support ----
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Read and write permissions are independent. Keep a small bank of
    // checked translations so an access to the stack does not evict an
    // unrelated image buffer. The high half of each tag is its lifetime.
    struct WordCache {
        static constexpr unsigned bits = 8;
        static constexpr unsigned shift = 12;
        uint32_t slice_mask = ~1020u;
        static constexpr unsigned count = 1u << bits;
        struct Entry {
            uint64_t tag = 0;
            uintptr_t bias = 0;
            uint32_t mask = 0;
            uint32_t reserved[3] = {};
        };
        uint32_t barrier = 1;
        uint32_t epoch = 1, write_epoch = 1;
        // Exact aligned addresses avoid indexing for repeated pointer accesses.
        // A zero-extended guest address cannot match the invalid tag.
        uint64_t last_read = UINT64_MAX, last_write = UINT64_MAX;
        uintptr_t read_ptr = 0, write_ptr = 0;
        // Copyright (c) RISC OS Technologies 2026. All rights reserved.
        // Reads remain at a short displacement. The emitter adds the size
        // of the read table to a store's indexed base, in units of 4 KiB.
        // Keep writes to buffers a MiB apart in separate translation slots.
        static constexpr unsigned read_bits = 13;
        static constexpr unsigned write_bits = 11;
        Entry read[1u << read_bits], write[1u << write_bits];
        static unsigned index_bits(bool store) {
            static const unsigned active = std::getenv("A15_NO_READ_BANK") ? bits :
                std::getenv("A15_SMALL_READS") ? 10u : read_bits;
            static const unsigned writes = std::getenv("A15_SMALL_WRITES") ? bits : write_bits;
            return store ? writes : active;
        }
        static unsigned index(uint32_t addr, bool store) {
            return (addr >> shift) & ((1u << index_bits(store)) - 1);
        }

        // Translation promotes data to code. Only writes must be
        // rechecked for code tracking. Mapping and mode changes still
        // retire both directions, including exact-address shortcuts.
        void forget_writes() {
            last_write = UINT64_MAX;
            if (++write_epoch) return;
            for (auto &e : write) e.tag = 0;
            write_epoch = 1;
        }
        void forget() {
            forget_writes();
            last_read = UINT64_MAX;
            if (++epoch) return;
            for (auto &e : read) e.tag = 0;
            epoch = 1;
        }
        void remember(uint32_t va, const uint8_t *ptr, Bus::DirectRam kind, bool store) {
            if (kind == Bus::DirectRam::None) return;
            if (!(va & 3)) {
                (store ? last_write : last_read) = va;
                (store ? write_ptr : read_ptr) = reinterpret_cast<uintptr_t>(ptr);
            }
            auto &e = (store ? write : read)[index(va,store)];
            // Copyright (c) RISC OS Technologies 2026. All rights reserved.
            // Retain the low alignment bits and the full translation epoch.
            e.mask = kind == Bus::DirectRam::Slice ? slice_mask :
                     kind == Bus::DirectRam::Region ? ~252u : ~0u;
            e.bias = reinterpret_cast<uintptr_t>(ptr) - va;
            e.tag = (uint64_t(store ? write_epoch : epoch) << 32) | (va & ~3u & e.mask);
            if (kind == Bus::DirectRam::Slice) barrier = 0;
        }
    };
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // A guest exception changes the active permissions. Keep user and
    // privileged pointers disjoint, even for an exact address match.
    WordCache &jit_words() { return words_[is_privileged()]; }
    void jit_forget_writes() { for (auto &bank:words_) bank.forget_writes(); }
    void jit_forget_words() { for (auto &bank:words_) bank.forget(); }
    bool jit_guest_swi() const { return guest_swi_; }
    uint32_t jit_tlb_stamp() const { return cp15_ ? cp15_->tlb_gen() : 0; }
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Shared limit for JIT and HostFS direct RAM accesses.
    unsigned direct_slice_bytes() const {
        return arch_v7_ && cp15_ && cp15_->arch_v7() && mmu_ &&
               bus_.jit_full_ram_pages() ? 4096u : 1024u;
    }
    void jit_begin_words() {
        jit_forget_words();
        // ARMv7 short descriptors have uniform permissions over at least
        // 4 KiB. ARMv5 may use 1 KiB subpages, even on a page-aligned bus.
        const auto mask=~(direct_slice_bytes()-4u);
        for (auto &bank:words_) bank.slice_mask=mask;
    }
    // Byte offset of the register file (r_[0]) from `this`: an emitted block keeps
    // `this` in a host register and reaches guest state at r_off + 4*i, cpsr at
    // r_off+64, spsr at r_off+68 (declaration order below is relied on).
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    uint32_t jit_cp15_off() const {
        return uint32_t(reinterpret_cast<const char*>(&cp15_) -
                        reinterpret_cast<const char*>(this));
    }
    uint32_t jit_data_fault_off(bool address) const {
        return cp15_->jit_data_fault_off(address);
    }
    uint32_t jit_monitor_off() const { return uint32_t((const char*)&excl_addr_ - (const char*)this); }
    uint32_t jit_reserved_off() const { return uint32_t((const char*)&excl_valid_ - (const char*)this); }
    uint32_t jit_state_off() const { return (uint32_t)((const char*)&r_ - (const char*)this); }
    // Translation-cache keying: global MMU changes flush the JIT wholesale;
    // invalidate-by-MVA operations are drained page-by-page below.
    uint32_t jit_gen()  const { return cp15_ ? cp15_->code_gen() : 0u; }
    uint32_t jit_fcse() const { return cp15_ ? cp15_->fcse()    : 0u; }
    uint32_t jit_contextid() const { return cp15_ ? cp15_->contextid() : 0u; }
    bool     jit_priv() const { return is_privileged(); }
    // One checked operation for the S==0 LDM/STM forms compiled by the JIT.
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    bool jit_copy_span(uint32_t load,uint32_t store,unsigned count);
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    unsigned jit_store_prefix(uint32_t fields, unsigned budget);
    uint64_t jit_store_trips() const { return jit_store_trips_; }
    unsigned jit_table_row(uint64_t fields, unsigned budget);
    unsigned jit_rgb_prefix(unsigned fields, unsigned budget);
    uint64_t jit_rgb_words() const { return jit_rgb_words_; }
    bool jit_copy_run(uint32_t load,uint32_t store,unsigned count,uint32_t pc);
    uint64_t jit_copy_hits() const { return copy_hits_; }
    void jit_block_transfer(uint32_t insn, uint32_t pc);
    uint64_t jit_bulk_transfers() const { return jit_bulk_transfers_; }
    // Sample the interrupt lines at an instruction boundary (as step() does at its
    // top); enters the handler and returns true if one is taken.
    bool take_pending_irq();
    // Read-and-clear: has a page the JIT has compiled code from been written to
    // since the last check? Thin proxy to the bus (Machine tracks it; a flat test
    // bus that never overrides jit_code_dirty_and_clear() always reports false).
    bool jit_code_dirty() { return bus_.jit_code_dirty_and_clear(); }
    // Must be called whenever the JIT discards its whole cache - see the Bus
    // comment on jit_reset_code_pages() for why (otherwise the "hot" page set
    // only ever grows for the life of the process).
    void jit_clear_code_pages() { bus_.jit_reset_code_pages(); }
    // Page-granular SMC: which marked pages were written. False means the bus
    // could not list them all and the caller must flush everything.
    bool jit_take_dirty_pages(std::vector<uint32_t> &pages) { return bus_.jit_take_dirty_pages(pages); }
    bool jit_take_tlb_invalidations(std::vector<uint32_t> &pages) {
        return !cp15_ || !cp15_->has_tlb_invalidations() || cp15_->take_tlb_invalidations(pages);
    }
    // The last block compiled from this page is gone; stop tracking it.
    void jit_unmark_code_page(uint32_t phys) { bus_.jit_unmark_code_page(phys); }
    // SoftLoad StartTask can zero CPSR/SP; bounce back to Desktop PollIdle.
    void softload_recover_desktop_poll();
    // True while Desktop_TaskManager StartTask is in flight (ValidateAddress
    // force-OK window / MessageTrans spin bail).
    bool softload_taskmanager_pending() const;
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // The translator owns a fresh window for one block. Debugger and
    // diagnostic data reads use the default read permission instead.
    struct CodeWindow {
        const uint8_t *host = nullptr;
        uint32_t va = 0, pa = 0;
    };
    int jit_thumb_run(int budget);
    uint32_t jit_read_code(uint32_t va, bool& fault, CodeWindow *fetch=nullptr);
    // Physical page the most recent jit_read_code() fetched from. The translator
    // records this per block so an SMC write can invalidate just the blocks whose
    // source page changed; only the CPU knows the mapping, since the translator
    // walks virtual addresses.
    uint32_t jit_last_code_page() const { return last_code_page_; }
    // Full physical address of that fetch, not just its page. The translator
    // records the byte range each block occupies so an SMC write can be tested
    // against it: invalidating a whole 4KB page throws away every block that
    // merely SHARES a page with the written byte.
    uint32_t jit_last_code_pa() const { return last_code_pa_; }
    // Memory access from an emitted block: perform the guest access through the
    // MMU; on abort take a precise data abort (LR = ret_pc = faulting pc+8) and set
    // jit_fault_ so the block exits without writeback/dest-write. ret_pc constant.
    uint32_t jit_load32(uint32_t va, uint32_t ret_pc);
    uint32_t jit_load8 (uint32_t va, uint32_t ret_pc);
    void     jit_store32(uint32_t va, uint32_t val, uint32_t ret_pc);
    void     jit_store8 (uint32_t va, uint32_t val, uint32_t ret_pc);
    // Read-and-clear jit_fault_: a block that took a data abort mid-transfer sets
    // it and exits early (skipping the rest of that block's compiled guest
    // instructions), so the caller can't charge the block's full guest_len to the
    // instruction budget - see the comment at its Jit::run call site.
    bool jit_take_fault() { bool f = jit_fault_; jit_fault_ = 0; return f; }

private:
    // ---- register banking ----
    // Six banks: USR/SYS share bank 0 (no SPSR); FIQ/IRQ/SVC/ABT/UND are 1..5.
    static int  bank_of(uint32_t mode);
    void        switch_mode(uint32_t new_mode);

    // ---- flags ----
    bool n() const { return cpsr_ & PSR_N; }
    bool z() const { return cpsr_ & PSR_Z; }
    bool c() const { return cpsr_ & PSR_C; }
    bool v() const { return cpsr_ & PSR_V; }
    void set_flag(uint32_t bit, bool on) { cpsr_ = on ? (cpsr_ | bit) : (cpsr_ & ~bit); }
    void set_nz(uint32_t result) { set_flag(PSR_N, result & 0x80000000u); set_flag(PSR_Z, result == 0); }
    bool cond_passes(uint32_t cond) const;

    // ---- addressing / operands ----
    uint32_t barrel_shift(uint32_t insn, bool imm, bool& carry_out);
    uint32_t rotated_immediate(uint32_t insn, bool& carry_out);

    // ---- instruction groups ----
    void exec(uint32_t insn);
    void step_thumb(uint32_t pc, CodeWindow* window=nullptr);
    void op_data_processing(uint32_t insn);
    void op_psr_transfer(uint32_t insn, bool to_psr);
    void op_multiply(uint32_t insn);
    void op_multiply_long(uint32_t insn);
    void op_single_data_transfer(uint32_t insn);
    void op_halfword_transfer(uint32_t insn);
    void op_swp(uint32_t insn);
    void op_block_data_transfer(uint32_t insn);
    void op_branch(uint32_t insn);
    void op_coprocessor(uint32_t insn);   // MRC/MCR (CP15); others -> undefined
    void op_swi(uint32_t insn);
    void op_undefined(uint32_t insn);
    void op_misc(uint32_t insn);        // ARMv5TE misc space: BX/BLX/CLZ/BKPT/QADD/SMLAxy
    void op_saturating(uint32_t insn);  // QADD/QSUB/QDADD/QDSUB
    void op_load_store_double(uint32_t insn);  // LDRD/STRD
    void op_dsp_multiply(uint32_t insn);  // SMLAxy/SMULxy/SMLALxy/SMLAWy/SMULWy
    // ---- ARMv6/v7 ----
    void op_movw_movt(uint32_t insn);   // MOVW/MOVT: 16-bit immediate loads
    void exclusive_access(uint32_t addr, unsigned size, bool load, unsigned status, unsigned data, unsigned high);
    void op_synch(uint32_t insn);       // LDREX/STREX (+B/H/D)
    void op_media(uint32_t insn);       // v6/v7 media: REV, (S/U)XTB.., SSAT, SEL, PKH, SIMD

    // ---- memory access (routes through the MMU when present) ----
    bool is_privileged() const { return (cpsr_ & PSR_MODE) != MODE_USR; }
    bool relaxed_alignment() const { return arch_v7_ && cp15_ && !cp15_->align_faults(); }
    uint32_t read_misaligned(uint32_t va, unsigned size, Access& ab);
    void write_misaligned(uint32_t va, unsigned size, uint32_t value, Access& ab);
    uint32_t mem_read32(uint32_t va, Access& ab);
    uint16_t mem_read16(uint32_t va, Access& ab);
    uint8_t  mem_read8 (uint32_t va, Access& ab);
    void mem_write32(uint32_t va, uint32_t v, Access& ab);
    void mem_write16(uint32_t va, uint16_t v, Access& ab);
    void mem_write8 (uint32_t va, uint8_t v, Access& ab);

    // ---- user-bank register views (for LDM/STM with the S bit, no r15) ----
    uint32_t user_reg_read(int i) const;
    void     user_reg_write(int i, uint32_t v);

    // ---- exceptions ----
    void take_exception(uint32_t vector, uint32_t new_mode, uint32_t ret_addr, bool set_fiq_mask);
    // CoreV5TE_ZEROTRAP diagnostic: page-zero (0x0-0xFFF) data-access trap.
    // Returns true when the access must be treated as a data abort (the caller
    // raises it exactly as it would a translation fault).  `pc` is the address
    // of the accessing instruction (interpreter: r15-8; JIT: ret_pc-8).
    bool zerotrap(uint32_t va, bool is_write, uint32_t pc);
    void note_pabt(uint32_t pc, const char *why);   // CoreV5TE_ABTRACE diagnostic
    void abt_dump(uint32_t pc, bool force);         // CoreV5TE_ABTDUMP diagnostic
    void trace_error_swi(uint32_t swi);             // CoreV5TE_ERRTRACE diagnostic
    void abort_block_transfer(int rn, uint32_t base);  // base-restored abort model

    // ---- pc helpers (ARM prefetch: r15 reads as instruction+8) ----
    void write_reg(int i, uint32_t v);      // routes r15 writes through the pipeline flush
    uint32_t read_reg(int i) const { return r_[i & 15]; }

    Bus& bus_;

    uint32_t r_[16] = {0};      // current-mode view; r_[15] = PC
    uint32_t cpsr_ = 0;
    uint32_t spsr_ = 0;         // SPSR of the current mode (invalid in USR/SYS)
    uint32_t jit_fault_ = 0;    // dynarec: set by jit_load/store on a data abort (offset r_+72)

    // Saved banked state for the mode we are NOT currently in.
    uint32_t bank_r13_[6] = {0};
    uint32_t bank_r14_[6] = {0};
    uint32_t bank_spsr_[6] = {0};
    uint32_t bank_fiq_r8_12_[5] = {0};   // FIQ's private r8..r12
    uint32_t bank_usr_r8_12_[5] = {0};   // r8..r12 for every non-FIQ mode

    uint32_t cur_mode_ = MODE_SVC;   // mode whose banked registers are live in r_[]

    CP15* cp15_ = nullptr;
    MMU*  mmu_ = nullptr;

    bool arch_v7_ = false;   // ARMv7-A (Cortex-A15) vs default ARMv5TE (XScale)

    // Exclusive monitor for LDREX/STREX. A single global (non-address-checked
    // beyond the tagged address) monitor is sufficient for a uniprocessor guest:
    // LDREX tags, STREX succeeds iff still tagged and clears it, CLREX/exceptions
    // clear it. Good enough for RISC OS's uniprocessor synchronisation.
    uint32_t excl_addr_  = 0;
    bool     excl_valid_ = false;

    // Instruction-fetch fast path: a direct host pointer to the current code page,
    // so sequential fetches skip the MMU walk and the bus dispatch entirely. Keyed
    // on the page VA + translation generation + privilege + FCSE PID; the pointer
    // is into live memory, so self-modifying code stays correct without a flush.
    uint32_t       fetch_va_   = 1;        // 1 never equals a 4KB-aligned page base
    const uint8_t* fetch_page_ = nullptr;
    uint32_t       fetch_gen_  = 0;
    uint32_t       fetch_fcse_ = 0;
    bool           fetch_priv_ = false;

    bool (*swi_hook_)(uint32_t, ARM&, void*) = nullptr;
    uint32_t swi_trace_left_ = 0;   // PCs still to log after a watched SWI
    void* swi_ctx_ = nullptr;

    bool branched_ = false;    // set when an instruction writes r15
    bool irq_line_ = false, fiq_line_ = false;
    uint32_t last_code_page_ = 0;   // see jit_last_code_page()
    uint64_t copy_hits_ = 0;
    uint64_t jit_store_trips_ = 0;
    uint64_t jit_rgb_words_ = 0;
    uint64_t jit_bulk_transfers_ = 0;
    WordCache words_[2];
    bool guest_swi_ = false;
    uint32_t last_code_pa_   = 0;
};

} // namespace corev5te
