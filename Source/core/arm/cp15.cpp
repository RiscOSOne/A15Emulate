// SPDX-License-Identifier: CDDL-1.0
// Copyright (c) 2026 Martin Eastwood
// Part of IyonixVM. See LICENSE and PROVENANCE.md for provenance rules.
// CoreV5TE / CoreV7 - CP15 implementation. See cp15.h.
#include "cp15.h"
#include <cstdio>
#include <cstdlib>
#include <chrono>

namespace corev5te {

// ARM Cortex-A15 (r2p1) identity + feature registers, from the Cortex-A15 TRM
// (ARM DDI 0438). These are what an ARMv7-A kernel reads to decide the
// architecture version, MMU type (VMSAv7), and available instructions.
namespace {
constexpr uint32_t A15_MIDR    = 0x412FC0F1;   // ARM, variant r2, Cortex-A15, rev 1
constexpr uint32_t A15_CTR     = 0x8444C004;   // v7 cache-type format
constexpr uint32_t A15_CLIDR   = 0x0A200023;   // L1 I+D, L2 unified; LoC/LoU
constexpr uint32_t A15_MPIDR   = 0x80000000;   // MP-ext present, single core, affinity 0
constexpr uint32_t A15_ID_PFR0 = 0x00001131;
constexpr uint32_t A15_ID_PFR1 = 0x00011011;
constexpr uint32_t A15_ID_DFR0 = 0x02010555;
constexpr uint32_t A15_ID_AFR0 = 0x00000000;
constexpr uint32_t A15_ID_MMFR0 = 0x10201105;  // VMSAv7, ...
constexpr uint32_t A15_ID_MMFR1 = 0x20000000;
constexpr uint32_t A15_ID_MMFR2 = 0x01240000;
constexpr uint32_t A15_ID_MMFR3 = 0x02102211;
constexpr uint32_t A15_ID_ISAR0 = 0x02101110;
constexpr uint32_t A15_ID_ISAR1 = 0x13112111;
constexpr uint32_t A15_ID_ISAR2 = 0x21232041;
constexpr uint32_t A15_ID_ISAR3 = 0x11112131;
constexpr uint32_t A15_ID_ISAR4 = 0x10011142;
constexpr uint32_t A15_ID_ISAR5 = 0x00000000;
}

void CP15::set_arch_v7(bool v)
{
    v7_ = v;
    if (v) {
        id = A15_MIDR;
        cache_type = A15_CTR;   // c0,c0,1 now returns the v7 CTR format
    }
}

// Free-running ARMv7 generic-timer count, in kGenTimerHz ticks (1 MHz), taken
// from the host monotonic clock. Driving it from the host rather than from
// executed instructions means guest time keeps advancing while the guest spins
// on it - which is exactly what a wait-for-time loop needs in order to end.
uint64_t CP15::gen_timer_count() const
{
    using namespace std::chrono;
    static const auto base = steady_clock::now();
    return (uint64_t) duration_cast<microseconds>(steady_clock::now() - base).count();
}

void CP15::reset()
{
    // SCTLR reset. v7 leaves the RES1 bits set and everything else (MMU, caches,
    // alignment, TEX-remap) off for the kernel to program.
    control_ = v7_ ? 0x00C50078u : 0x00000070u;
    ttb_ = dac_ = fsr_ = far_ = fcse_ = 0;
    cpacr_ = ifsr_ = ifar_ = ttbr1_ = ttbcr_ = prrr_ = nmrr_ = csselr_ = 0;
    contextid_ = tpidrurw_ = tpidruro_ = tpidrprw_ = 0;
    global_gen_ = ++tlb_gen_;
    tlb_invalidate_head_ = tlb_invalidate_tail_ = 0;
    tlb_invalidate_overflow_ = false;
}

void CP15::queue_tlb_invalidate(uint32_t mva)
{
    if (tlb_invalidate_overflow_) return;
    const size_t next = (tlb_invalidate_head_ + 1) % kTlbInvalidateQueue;
    if (next == tlb_invalidate_tail_) {
        // Do not overwrite an unread page: losing one invalidate could retain
        // executable code from a previous application slot occupant.
        tlb_invalidate_overflow_ = true;
        tlb_invalidate_head_ = tlb_invalidate_tail_ = 0;
        return;
    }
    tlb_invalidate_[tlb_invalidate_head_] = mva & ~0xfffu;
    tlb_invalidate_head_ = next;
}

bool CP15::take_tlb_invalidations(std::vector<uint32_t>& pages)
{
    pages.clear();
    if (tlb_invalidate_overflow_) {
        tlb_invalidate_overflow_ = false;
        tlb_invalidate_head_ = tlb_invalidate_tail_ = 0;
        return false;
    }
    while (tlb_invalidate_tail_ != tlb_invalidate_head_) {
        pages.push_back(tlb_invalidate_[tlb_invalidate_tail_]);
        tlb_invalidate_tail_ = (tlb_invalidate_tail_ + 1) % kTlbInvalidateQueue;
    }
    return true;
}

// A CCSIDR value describing the cache selected by CSSELR. We do not model a real
// cache, but the kernel reads the geometry to build its set/way clean loops, so
// return a self-consistent 32 KB / 2-way / 64-byte-line descriptor for every
// level (the maintenance ops themselves are no-ops here).
static uint32_t ccsidr_for(uint32_t /*csselr*/)
{
    // LineSize=log2(64/4)-2=2 (b010), Assoc-1=1, NumSets-1 = 32768/(64*2)-1 = 255.
    return (255u << 13) | (1u << 3) | 2u | (1u << 31) /*WT*/;
}

uint32_t CP15::read(uint32_t op1, uint32_t crn, uint32_t crm, uint32_t op2) const
{
    // op1/crm/op2 are NOT decoration. CRn 0 alone holds the main ID, the cache
    // type register, and (on later cores) the whole cache-level hierarchy and the
    // ID feature registers, all distinguished by op1/crm/op2. Decoding on crn
    // alone returned the main ID for every one of them - and RISC OS selects its
    // cache-maintenance routines from the CACHE TYPE register, not the ID.
    switch (crn) {
    case 0:
        if (op1 == 0 && crm == 0) {
            if (op2 == 0) return id;           // Main ID (MIDR)
            if (op2 == 1) return cache_type;   // Cache Type (CTR)
            if (!v7_) return 0;
            if (op2 == 2) return 0;            // TCMTR
            if (op2 == 3) return 0;            // TLBTR
            if (op2 == 5) return A15_MPIDR;    // MPIDR
            if (op2 == 6) return id;           // REVIDR
            return 0;
        }
        if (!v7_) return 0;
        if (op1 == 0 && crm == 1) {            // ID_* processor feature registers
            switch (op2) {
            case 0: return A15_ID_PFR0;
            case 1: return A15_ID_PFR1;
            case 2: return A15_ID_DFR0;
            case 3: return A15_ID_AFR0;
            case 4: return A15_ID_MMFR0;
            case 5: return A15_ID_MMFR1;
            case 6: return A15_ID_MMFR2;
            case 7: return A15_ID_MMFR3;
            }
        }
        if (op1 == 0 && crm == 2) {            // ID_ISAR0-5
            switch (op2) {
            case 0: return A15_ID_ISAR0;
            case 1: return A15_ID_ISAR1;
            case 2: return A15_ID_ISAR2;
            case 3: return A15_ID_ISAR3;
            case 4: return A15_ID_ISAR4;
            case 5: return A15_ID_ISAR5;
            }
        }
        if (op1 == 1 && crm == 0 && op2 == 0) return ccsidr_for(csselr_); // CCSIDR
        if (op1 == 1 && crm == 0 && op2 == 1) return A15_CLIDR;           // CLIDR
        if (op1 == 2 && crm == 0 && op2 == 0) return csselr_;             // CSSELR
        return 0;

    case 1:
        if (!v7_) return control_;
        if (op2 == 0) return control_;   // SCTLR
        if (op2 == 2) return cpacr_;     // CPACR
        return 0;

    case 2:
        if (!v7_) return ttb_;
        if (op2 == 0) return ttb_;       // TTBR0
        if (op2 == 1) return ttbr1_;     // TTBR1
        if (op2 == 2) return ttbcr_;     // TTBCR
        return 0;

    case 3:  return dac_;                // DACR

    case 5:
        if (v7_ && op2 == 1) return ifsr_;   // IFSR
        return fsr_;                          // DFSR

    case 6:
        if (v7_ && op2 == 2) return ifar_;   // IFAR
        return far_;                          // DFAR

    // ARMv7 Generic Timer (c14). The OMAP5 kernel reads CNTFRQ/CNTPCT for
    // monotonic time; leaving these unimplemented freezes the guest's clock, so
    // the Wimp never issues null events and every task blocks in its first
    // Wimp_Poll. CNTPCT is normally read 64-bit via MRRC, but the low half is
    // also reachable here, and CNTFRQ must report the tick rate we count at.
    case 14:
        if (v7_) {
            if (crm == 0 && op2 == 0) return kGenTimerHz;          // CNTFRQ
            if (crm == 1 && op2 == 0) return cntkctl_;             // CNTKCTL
            if (crm == 2 && op2 == 0) return (uint32_t) gen_timer_count(); // CNTP_TVAL-ish
            return (uint32_t) gen_timer_count();
        }
        return 0;

    case 10:
        if (v7_ && crm == 2 && op2 == 0) return prrr_;   // PRRR
        if (v7_ && crm == 2 && op2 == 1) return nmrr_;   // NMRR
        return 0;

    case 13:
        if (v7_) {
            if (op2 == 1) return contextid_;
            if (op2 == 2) return tpidrurw_;
            if (op2 == 3) return tpidruro_;
            if (op2 == 4) return tpidrprw_;
        }
        return fcse_;

    default: return 0;
    }
}

void CP15::write(uint32_t op1, uint32_t crn, uint32_t crm, uint32_t op2, uint32_t val)
{
    static const bool trc = getenv("CoreV7_CP15TRACE") != nullptr;
    if (trc && (crn == 1 || crn == 2 || crn == 3 || crn == 8 || crn == 10)) {
        const char* nm = "?";
        if (crn==1 && op2==0) nm="SCTLR"; else if (crn==1 && op2==2) nm="CPACR";
        else if (crn==2 && op2==0) nm="TTBR0"; else if (crn==2 && op2==1) nm="TTBR1";
        else if (crn==2 && op2==2) nm="TTBCR"; else if (crn==3) nm="DACR";
        else if (crn==8) nm="TLBIALL"; else if (crn==10) nm="MEMREMAP";
        fprintf(stderr, "CP15w %-7s c%u,c%u,%u = %08X\n", nm, crn, crm, op2, val);
    }
    switch (crn) {
    case 0:
        if (v7_ && op1 == 2 && crm == 0 && op2 == 0) csselr_ = val;  // CSSELR
        break;

    case 1:
        if (!v7_) { control_ = val; global_gen_ = ++tlb_gen_; code_gen_++; break; }
        if (op2 == 0) {
            // SoftLoad A15: page tables were never built; install identity L1.
            if (ttbr_fixup_ && (val & 1u) && !(control_ & 1u) &&
                (ttb_ & 0xFFFFC000u) == 0) {
                ttb_ = ttbr_fixup_;
                // SoftLoad left DACR=4 (domain0=NoAccess); domain-0 sections
                // need Client. Match the F74C path's dac=5.
                dac_ = 5;
                if (trc)
                    fprintf(stderr, "CP15w TTBR0   fixup = %08X (DACR=5) before SCTLR.M\n",
                            ttb_);
            }
            control_ = val; global_gen_ = ++tlb_gen_; code_gen_++;
        }   // SCTLR (MMU enable etc.)
        else if (op2 == 2) cpacr_ = val & 0x00F00000u; // CPACR: CP10/CP11 access
        break;

    case 2:
        if (!v7_) { ttb_ = val; global_gen_ = ++tlb_gen_; code_gen_++; break; }
        if (op2 == 0) { ttb_ = val; global_gen_ = ++tlb_gen_; code_gen_++; }       // TTBR0
        else if (op2 == 1) { ttbr1_ = val; global_gen_ = ++tlb_gen_; code_gen_++; }// TTBR1
        else if (op2 == 2) { ttbcr_ = val; global_gen_ = ++tlb_gen_; code_gen_++; }// TTBCR
        break;

    case 3:  dac_ = val; global_gen_ = ++tlb_gen_; code_gen_++; break;             // DACR

    case 5:
        if (v7_ && op2 == 1) ifsr_ = val; else fsr_ = val;
        break;
    case 6:
        if (v7_ && op2 == 2) ifar_ = val; else far_ = val;
        break;

    case 7:  break;   // cache maintenance ops - no data cache modelled

    // TLB maintenance. MMU entries are generation-tagged, so all forms cheaply
    // invalidate its lookup cache. ARMv7 MVA forms identify one virtual page;
    // retain that identity for the JIT rather than treating an application-slot
    // remap as either harmless or a whole-cache flush. ASID/all forms do not
    // identify a page and stay conservatively global.
    case 8:
        if (v7_ && (op2 == 1 || op2 == 3)) {
            // Record the invalidation even if the separate JIT queue fills.
            // Copyright (c) RISC OS Technologies 2026. All rights reserved.
            const auto stamp=++tlb_gen_;
            invalidated_[page_hash(val)&1023]=stamp;
            large_[((val>>16)^(val>>24))&511]=stamp;
            section_[((val>>20)^(val>>28))&511]=stamp;
            super_[val>>24]=stamp;
            queue_tlb_invalidate(val);
        } else {
            global_gen_ = ++tlb_gen_;
            code_gen_++;
        }
        break;

    case 10:
        if (v7_ && crm == 2 && op2 == 0) { prrr_ = val; global_gen_ = ++tlb_gen_; }   // PRRR
        else if (v7_ && crm == 2 && op2 == 1) { nmrr_ = val; global_gen_ = ++tlb_gen_; } // NMRR
        break;

    case 13:
        if (v7_) {
            if (op2 == 1) { contextid_ = val; global_gen_ = ++tlb_gen_; }  // ASID selects a separate JIT key
            else if (op2 == 2) tpidrurw_ = val;
            else if (op2 == 3) tpidruro_ = val;
            else if (op2 == 4) tpidrprw_ = val;
        } else {
            fcse_ = val;   // FCSE: TLB keyed on post-FCSE addr
        }
        break;

    default: break;   // ID and unimplemented registers ignore writes
    }
}

} // namespace corev5te
