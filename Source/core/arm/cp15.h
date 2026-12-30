// SPDX-License-Identifier: CDDL-1.0
// Copyright (c) 2026 Martin Eastwood
// Part of IyonixVM. See LICENSE and PROVENANCE.md for provenance rules.
// CoreV5TE - CP15 system control coprocessor (ARM610 / SA-110 class).
//
// Holds the MMU control state the RiscPC's RISC OS programs: MMU enable, the
// translation-table base, domain access control, the FCSE process ID, and the
// fault status/address registers. Accessed by the CPU via MRC/MCR; read by the
// MMU during translation.
//
// Register semantics from the ARM ARM (DDI0100) CP15 chapter.
#pragma once
#include <array>
#include <cstdint>
#include <vector>

namespace corev5te {

class CP15 {
public:
    // Processor ID reported in register 0 (SA-110 StrongARM, from its datasheet).
    // CPU identity. Machine setup may override these.
    //
    // Intel XScale 80321, A-0 stepping, 400 MHz. The authoritative table is in
    // the 80321 SpecUpdate (p.12), NOT the databook - the databook's Table 234
    // contradicts its own surrounding prose and gets the stepping nibbles wrong.
    //   A-0 400MHz 0x69052420   A-0 600MHz 0x69052430
    //   B-0 400MHz 0x69052C21   B-1 400MHz 0x69052C22
    // The RISC OS kernel matches on (id & 0xFFFFF700) == 0x69052400.
    uint32_t id = 0x69052420;

    // Cache Type Register (CRn 0, op2 1). 32 kB, 32-way, 8-word lines, Harvard,
    // cache class 5 (WB_Cal_LD - "clean by allocating data", no clean-by-index,
    // which is why XScale has no set/index cache ops in CRn 7).
    //
    // This is what RISC OS dispatches its cache-maintenance routines on. Get it
    // wrong and the kernel runs the wrong core's cache code; get it absent and
    // it runs whatever the main ID happens to decode as.
    uint32_t cache_type = 0x0B1AA1AA;

    void reset();

    // Select the CPU architecture the CP15 (and, via arch_v7(), the CPU decode)
    // models. Default is the ARMv5TE XScale 80321 above. Switching to v7 swaps in
    // an ARM Cortex-A15 identity + the ARMv7 CP15 surface (ID feature registers,
    // CPACR, cache hierarchy, VMSAv7 translation registers) that the OMAP5 kernel
    // probes. Set once at machine construction, before the guest runs.
    void set_arch_v7(bool v);
    bool arch_v7() const { return v7_; }

    // MRC/MCR access. crn/crm/op1/op2 are the coprocessor register selectors.
    uint32_t read(uint32_t op1, uint32_t crn, uint32_t crm, uint32_t op2) const;
    void     write(uint32_t op1, uint32_t crn, uint32_t crm, uint32_t op2, uint32_t val);

    // SoftLoad-on-A15 bring-up: if non-zero, the first SCTLR write that sets M
    // while TTBR0 is still 0 installs this physical L1 base (and a usable DACR)
    // before the control register update. Avoids patching SoftLoad text.
    void set_ttbr_fixup(uint32_t phys_l1) { ttbr_fixup_ = phys_l1; }

    // Coprocessor Access Control: bits 20-23 gate CP10/CP11 (VFP/NEON). VFPSupport
    // reads this to decide VFP is present; the CPU checks it before VFP/NEON ops.
    uint32_t cpacr() const { return cpacr_; }

    // --- state the MMU consults ---
    bool     mmu_enabled()  const { return control_ & 0x1; }
    bool     align_faults() const { return control_ & 0x2; }
    bool     sys_prot()     const { return (control_ >> 8) & 1; }   // S bit
    bool     rom_prot()     const { return (control_ >> 9) & 1; }   // R bit
    bool     high_vectors() const { return (control_ >> 13) & 1; }  // V bit
    uint32_t ttb()   const { return ttb_ & 0xFFFFC000u; }
    uint32_t dac()   const { return dac_; }

    // --- VMSAv7 translation-register accessors (used by the v7 MMU walk) ---
    uint32_t ttbr0_raw() const { return ttb_; }     // full TTBR0 (masking depends on TTBCR.N)
    uint32_t ttbr1()     const { return ttbr1_; }
    uint32_t ttbcr()     const { return ttbcr_; }
    bool     tex_remap() const { return v7_ && (control_ & (1u << 28)); }  // SCTLR.TRE
    bool     access_flag() const { return v7_ && (control_ & (1u << 29)); } // SCTLR.AFE
    uint32_t fcse()  const { return fcse_ & 0xFE000000u; }          // PID already <<25
    uint32_t contextid() const { return contextid_; }

    void set_fault(uint32_t fsr, uint32_t far) { fsr_ = fsr; far_ = far; }
    // --- ARMv7 Generic Timer (CP15 c14) ---
    // A free-running counter the v7 kernel uses for monotonic time. Driven from
    // the host clock so it advances even while the guest spins. CNTFRQ reports
    // this rate; CNTPCT is the count (read 64-bit via MRRC p15,0,Rt,Rt2,c14).
    static constexpr uint32_t kGenTimerHz = 1000000;   // 1 MHz, i.e. microseconds
    uint64_t gen_timer_count() const;
    uint32_t cntkctl() const { return cntkctl_; }

    // Instruction (prefetch) abort: v7 reports these in IFSR (c5,c0,1) / IFAR
    // (c6,c0,2), separate from the data DFSR/DFAR. The prefetch-abort handler
    // reads IFAR to find the faulting address; without it, it cannot resolve
    // the fault and returns to the same address, looping forever.
    void set_ifault(uint32_t ifsr, uint32_t ifar) { ifsr_ = ifsr; ifar_ = ifar; }
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // These two data fault registers are plain reads without side effects.
    uint32_t jit_data_fault_off(bool address) const {
        const auto *field = address ? &far_ : &fsr_;
        return uint32_t(reinterpret_cast<const char*>(field) -
                        reinterpret_cast<const char*>(this));
    }
    uint32_t far() const { return far_; }
    uint32_t fsr() const { return fsr_; }

    // Bumped whenever a write changes address translation or permission checking
    // (MMU enable, TTB, DACR, or an explicit TLB-invalidate op). The MMU's TLB
    // flushes itself when this changes, and it also gates the JIT's block cache
    // (Jit::run flushes on any change) since a compiled block's memory codegen is
    // only valid for the translation/permissions in effect when it was compiled.
    // FCSE (c13) does NOT bump it: the MMU's TLB is keyed on the post-FCSE
    // address, so a PID change alone doesn't invalidate any entry; the JIT tracks
    // FCSE separately (Jit::jit_fcse()) for the same reason.
    uint32_t tlb_gen() const { return uint32_t(tlb_gen_); }
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // An ARMv7 invalidation names a point, but a cached descriptor can
    // cover up to 16 MiB. Stamp each enclosing size when that point is
    // invalidated. A hash collision only causes an extra walk. A table,
    // domain or context change always supersedes these local stamps.
    static uint32_t page_hash(uint32_t mva) { return (mva>>12)^(mva>>20); }
    uint64_t mapping_gen(uint32_t mva, uint32_t mask) const {
        if (!v7_) return tlb_gen_;
        uint64_t stamp;
        if (mask==4095) stamp=invalidated_[page_hash(mva)&1023];
        else if (mask==65535) stamp=large_[((mva>>16)^(mva>>24))&511];
        else if (mask==0xfffff) stamp=section_[((mva>>20)^(mva>>28))&511];
        else if (mask==0xffffff) stamp=super_[mva>>24];
        else return tlb_gen_;
        return global_gen_>stamp ? global_gen_ : stamp;
    }

    // Generation for changes that invalidate all compiled code. Individual
    // invalidate-by-MVA operations are delivered through the bounded queue
    // below, allowing the JIT to discard only blocks from the affected virtual
    // pages. Anything that has no single MVA (ASID/all-TLB invalidations) bumps
    // this generation and therefore remains conservatively global.
    uint32_t code_gen() const { return code_gen_; }

    // Read and clear queued TLB invalidate-by-MVA pages. False means the queue
    // overflowed, so a consumer must discard every derived cache it maintains.
    // The CPU and JIT run on one thread, hence a small non-atomic ring is enough.
    bool has_tlb_invalidations() const {
        return tlb_invalidate_overflow_ || tlb_invalidate_tail_ != tlb_invalidate_head_;
    }
    bool take_tlb_invalidations(std::vector<uint32_t>& pages);

private:
    bool     v7_ = false;             // ARMv7-A (Cortex-A15) vs ARMv5TE (XScale)
    uint32_t control_ = 0x00000070;   // reset: MMU off, the SBO bits set
    uint32_t ttb_  = 0;
    uint32_t dac_  = 0;
    uint32_t ttbr_fixup_ = 0;         // see set_ttbr_fixup()
    uint32_t fsr_  = 0;               // v7: DFSR
    uint32_t far_  = 0;               // v7: DFAR
    uint32_t fcse_ = 0;
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    uint64_t tlb_gen_ = 0, global_gen_ = 0;
    std::array<uint64_t,1024> invalidated_{};
    std::array<uint64_t,512> large_{},section_{};
    std::array<uint64_t,256> super_{};
    uint32_t code_gen_ = 0;   // see code_gen()
    static constexpr size_t kTlbInvalidateQueue = 256;
    std::array<uint32_t, kTlbInvalidateQueue> tlb_invalidate_{};
    size_t tlb_invalidate_head_ = 0, tlb_invalidate_tail_ = 0;
    bool tlb_invalidate_overflow_ = false;

    void queue_tlb_invalidate(uint32_t mva);

    // --- ARMv7-only registers (unused when v7_ is false) ---
    uint32_t cpacr_    = 0;           // c1,c0,2  coprocessor access control
    uint32_t ifsr_     = 0;           // c5,c0,1  instruction fault status
    uint32_t ifar_     = 0;           // c6,c0,2  instruction fault address
    uint32_t ttbr1_    = 0;           // c2,c0,1  translation table base 1
    uint32_t ttbcr_    = 0;           // c2,c0,2  translation table base control
    uint32_t prrr_     = 0;           // c10,c2,0 primary region remap
    uint32_t nmrr_     = 0;           // c10,c2,1 normal memory remap
    uint32_t csselr_   = 0;           // c0,c0,0 (op1 2) cache size selection
    uint32_t contextid_ = 0;          // c13,c0,1 context ID (ASID + PROCID)
    uint32_t cntkctl_  = 0;           // c14,c1,0 generic-timer kernel control
    uint32_t tpidrurw_ = 0, tpidruro_ = 0, tpidrprw_ = 0;  // c13 thread-ID regs
};

} // namespace corev5te
