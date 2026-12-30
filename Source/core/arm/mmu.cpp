// SPDX-License-Identifier: CDDL-1.0
// Copyright (c) 2026 Martin Eastwood
// Part of IyonixVM. See LICENSE and PROVENANCE.md for provenance rules.
// CoreV5TE - ARM MMU implementation. See mmu.h.
#include <cstdio>
#include <cstdlib>
#include "mmu.h"

namespace corev5te {

// Fault status codes (FSR[3:0]) for the aborts we generate.
enum {
    FSR_SECTION_TRANSLATION = 0x5,
    FSR_PAGE_TRANSLATION    = 0x7,
    FSR_SECTION_PERMISSION  = 0xd,
    FSR_PAGE_PERMISSION     = 0xf,
};

void MMU::raise(uint32_t mva, uint32_t domain, uint32_t code, bool& fault, Acc acc)
{
    static const bool log_faults = getenv("CoreV5TE_FAULTLOG") != nullptr;
    if (log_faults) { static long n=0; if (n++<20)
        fprintf(stderr, "MMU fault mva=%08x domain=%u code=%x acc=%d\n", mva, domain, code, (int) acc); }
    uint32_t fsr = (domain << 4) | code;
    // VMSAv7 DFSR adds WnR (bit 11): was the aborting access a write? RISC OS's
    // v7 data-abort handler needs this to decide what to do about the fault -
    // notably for lazily mapping a task's application memory on first touch.
    // Reporting every abort as a read leaves those fixups unable to proceed.
    if (cp15_.arch_v7() && acc == Acc::Write) fsr |= (1u << 11);
    cp15_.set_fault(fsr, mva);
    fault = true;
}

// Access-permission check for a "client" domain. AP + the S/R control bits give
// separate privileged/user read & write rights (ARM ARM, "Access permissions").
bool MMU::check_perm(uint32_t domain, uint32_t ap, bool priv, Acc acc)
{
    uint32_t dac = (cp15_.dac() >> (domain * 2)) & 3;
    if (dac == 0 || dac == 2) return false;   // no-access / reserved -> fault
    if (dac == 3) return true;                // manager -> unchecked

    bool write = (acc == Acc::Write);
    bool read_ok, write_ok;
    switch (ap) {
    case 0: {   // governed by S and R
        bool S = cp15_.sys_prot(), R = cp15_.rom_prot();
        if (!S && !R)      { read_ok = false;         write_ok = false; }
        else if (S && !R)  { read_ok = priv;          write_ok = false; }
        else if (!S && R)  { read_ok = true;          write_ok = false; }
        else               { read_ok = false;         write_ok = false; }  // reserved
        break;
    }
    case 1:  read_ok = priv;  write_ok = priv;  break;   // priv RW, user none
    case 2:  read_ok = true;  write_ok = priv;  break;   // priv RW, user RO
    default: read_ok = true;  write_ok = true;  break;   // ap==3: RW all
    }
    return write ? write_ok : read_ok;
}

uint32_t MMU::fcse_pid() const { return cp15_.fcse(); }

// VMSAv7 permission check. Domain gates first (DACR); a manager domain permits
// everything, a client domain then consults the AP model. Two AP models exist:
// the traditional AP[2:0] (SCTLR.AFE=0) and the simplified access-flag model
// (AFE=1, where AP[0] is the Access Flag and AP[2:1] give the permission).
bool MMU::check_perm_v7(uint32_t domain, uint32_t ap, bool priv, Acc acc, bool xn)
{
    uint32_t dac = (cp15_.dac() >> (domain * 2)) & 3;
    if (dac == 0 || dac == 2) return false;       // no-access / reserved
    if (dac == 3) return true;                     // manager: unchecked (XN ignored)
    if (acc == Acc::Fetch && xn) return false;     // client domain honours execute-never

    bool write = (acc == Acc::Write);
    bool read_ok, write_ok;

    if (cp15_.access_flag()) {                      // AFE=1: AP[0]=AF, perm from AP[2:1]
        if (!(ap & 1)) return false;                // Access Flag clear -> AF fault
        switch ((ap >> 1) & 3) {
        case 0: read_ok = priv; write_ok = priv; break;      // priv RW, user none
        case 1: read_ok = true; write_ok = true; break;      // RW all
        case 2: read_ok = priv; write_ok = false; break;     // priv RO, user none
        default: read_ok = true; write_ok = false; break;    // RO all
        }
    } else {                                        // AFE=0: full AP[2:0] model
        switch (ap & 7) {
        case 1: read_ok = priv; write_ok = priv; break;      // priv RW, user none
        case 2: read_ok = true; write_ok = priv; break;      // priv RW, user RO
        case 3: read_ok = true; write_ok = true; break;      // RW all
        case 5: read_ok = priv; write_ok = false; break;     // priv RO, user none
        case 6:
        case 7: read_ok = true; write_ok = false; break;     // RO all
        default: read_ok = false; write_ok = false; break;   // 0 (no access) / 4 (reserved)
        }
    }
    return write ? write_ok : read_ok;
}

// ARMv7 short-descriptor two-level walk (VMSAv6/v7): sections/supersections at
// L1, large/small pages at L2, AP[2:0] + XN + domains, TTBR0/TTBR1 split by
// TTBCR.N. TEX-remap and cache attributes are ignored (we model no cache).
uint32_t MMU::translate_v7(uint32_t va, Acc acc, bool priv, bool& fault)
{
    fault = false;
    uint32_t mva = va;   // no FCSE relocation on ARMv6+
    if (!cp15_.mmu_enabled()) return mva;

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Mix high address bits so ROM, modules and application slots with
    // the same low page number do not evict one another on every switch.
    TlbEntry& e = tlb_[CP15::page_hash(mva) & kTlbMask];
    if (e.gen == cp15_.mapping_gen(mva,e.offmask) && (mva & ~e.offmask) == e.tag) {
        if (!check_perm_v7(e.domain, e.ap, priv, acc, e.xn)) {
            raise(mva, e.domain, e.offmask >= 0x000FFFFFu ? FSR_SECTION_PERMISSION
                                                          : FSR_PAGE_PERMISSION, fault, acc);
            return 0;
        }
        return e.pa_base | (mva & e.offmask);
    }

    // L1 descriptor: choose TTBR0 or TTBR1 per TTBCR.N.
    uint32_t n = cp15_.ttbcr() & 7;
    uint32_t l1_addr;
    if (n == 0 || (mva >> (32 - n)) == 0) {
        uint32_t base = cp15_.ttbr0_raw() & (0xFFFFFFFFu << (14 - n));
        l1_addr = base | (((mva << n) >> (20 + n)) << 2);    // index = MVA[31-N:20]
    } else {
        l1_addr = (cp15_.ttbr1() & 0xFFFFC000u) | ((mva >> 20) << 2);
    }
    uint32_t l1 = phys_.read32(l1_addr);
    uint32_t type = l1 & 3;
    if (type == 0 || type == 3) { raise(mva, 0, FSR_SECTION_TRANSLATION, fault, acc); return 0; }

    uint32_t pa_base, offmask, ap, domain = 0; bool xn;
    if (type == 2) {                        // section (1 MB) or supersection (16 MB)
        ap = ((l1 >> 10) & 3) | (((l1 >> 15) & 1) << 2);   // AP[1:0]=b11:10, AP[2]=b15
        xn = (l1 >> 4) & 1;
        if (l1 & (1u << 18)) {              // supersection
            offmask = 0x00FFFFFFu;
            pa_base = l1 & 0xFF000000u;     // (extended PA bits above 32 discarded)
        } else {
            offmask = 0x000FFFFFu;
            pa_base = l1 & 0xFFF00000u;
            domain  = (l1 >> 5) & 0xf;
        }
    } else {                               // type 1: page table -> L2
        domain = (l1 >> 5) & 0xf;
        uint32_t l2_addr = (l1 & 0xFFFFFC00u) | (((mva >> 12) & 0xff) << 2);
        uint32_t l2 = phys_.read32(l2_addr);
        uint32_t ptype = l2 & 3;
        if (ptype == 0) { raise(mva, domain, FSR_PAGE_TRANSLATION, fault, acc); return 0; }
        ap = ((l2 >> 4) & 3) | (((l2 >> 9) & 1) << 2);      // AP[1:0]=b5:4, AP[2]=b9
        if (ptype == 1) {                  // large page (64 KB)
            offmask = 0x0000FFFFu;
            pa_base = l2 & 0xFFFF0000u;
            xn = (l2 >> 15) & 1;
        } else {                           // small page (4 KB): ptype 2 or 3
            offmask = 0x00000FFFu;
            pa_base = l2 & 0xFFFFF000u;
            xn = l2 & 1;
        }
    }

    e.direct_tag = UINT32_MAX; e.read_host = nullptr; e.write_host = nullptr;
    e.tag = mva & ~offmask; e.pa_base = pa_base; e.offmask = offmask;
    e.ap = (uint8_t) ap; e.domain = (uint8_t) domain; e.xn = xn; e.gen = cp15_.mapping_gen(mva,e.offmask);

    if (!check_perm_v7(domain, ap, priv, acc, xn)) {
        raise(mva, domain, offmask >= 0x000FFFFFu ? FSR_SECTION_PERMISSION
                                                  : FSR_PAGE_PERMISSION, fault, acc);
        return 0;
    }
    return pa_base | (mva & offmask);
}

uint32_t MMU::translate(uint32_t va, Acc acc, bool priv, bool& fault)
{
    if (cp15_.arch_v7()) return translate_v7(va, acc, priv, fault);
    fault = false;

    // Fast Context Switch: addresses below 32 MiB are relocated by the PID.
    uint32_t mva = (va < 0x02000000u) ? (va + cp15_.fcse()) : va;

    if (!cp15_.mmu_enabled()) return mva;   // flat mapping when the MMU is off

    // TLB hit: recover the mapping without walking the page tables. The gen check
    // is the O(1) flush - a stale gen means the entry was invalidated. Permissions
    // are re-checked live (DACR/S/R can change without a flush). Entries are held
    // at AP granularity (1 KB / 16 KB / 1 MB), so a single stored AP is exact.
    TlbEntry& e = tlb_[(mva >> 10) & kTlbMask];
    if (e.gen == cp15_.mapping_gen(mva,e.offmask) && (mva & ~e.offmask) == e.tag) {
        if (!check_perm(e.domain, e.ap, priv, acc)) {
            raise(mva, e.domain, e.offmask == 0x000FFFFFu ? FSR_SECTION_PERMISSION
                                                          : FSR_PAGE_PERMISSION, fault);
            return 0;
        }
        return e.pa_base | (mva & e.offmask);
    }

    // Miss: walk the two-level page tables, then cache the result.
    uint32_t l1_addr = cp15_.ttb() | ((mva >> 20) << 2);
    uint32_t l1 = phys_.read32(l1_addr);
    uint32_t type = l1 & 3;
    uint32_t domain = (l1 >> 5) & 0xf;

    if (type == 0) { raise(mva, 0, FSR_SECTION_TRANSLATION, fault); return 0; }

    uint32_t pa_base, offmask, ap;
    if (type == 2) {               // 1 MB section: single AP
        pa_base = l1 & 0xFFF00000u;
        offmask = 0x000FFFFFu;
        ap = (l1 >> 10) & 3;
    } else {
        // Second-level table (coarse: type 1, fine: type 3).
        uint32_t l2_addr = (type == 1) ? ((l1 & 0xFFFFFC00u) | (((mva >> 12) & 0xff) << 2))
                                       : ((l1 & 0xFFFFF000u) | (((mva >> 10) & 0x3ff) << 2));
        uint32_t l2 = phys_.read32(l2_addr);
        uint32_t ptype = l2 & 3;
        if (ptype == 0) { raise(mva, domain, FSR_PAGE_TRANSLATION, fault, acc); return 0; }

        if (ptype == 1) {          // 64 KB large page: cache the 16 KB AP sub-page
            offmask = 0x00003FFFu;
            pa_base = (l2 & 0xFFFF0000u) | (mva & 0x0000C000u);
            ap = (l2 >> (4 + ((mva >> 14) & 3) * 2)) & 3;
        } else if (ptype == 2) {   // 4 KB small page: cache the 1 KB AP sub-page
            offmask = 0x000003FFu;
            pa_base = (l2 & 0xFFFFF000u) | (mva & 0x00000C00u);
            ap = (l2 >> (4 + ((mva >> 10) & 3) * 2)) & 3;
        } else {                   // 1 KB tiny page (fine table): single AP
            offmask = 0x000003FFu;
            pa_base = l2 & 0xFFFFFC00u;
            ap = (l2 >> 4) & 3;
        }
    }

    // Cache the (valid) translation, then apply this access's permission check.
    e.direct_tag = UINT32_MAX; e.read_host = nullptr; e.write_host = nullptr;
    e.tag = mva & ~offmask;
    e.pa_base = pa_base;
    e.offmask = offmask;
    e.ap = (uint8_t) ap;
    e.domain = (uint8_t) domain;
    e.gen = cp15_.mapping_gen(mva,e.offmask);

    if (!check_perm(domain, ap, priv, acc)) {
        raise(mva, domain, offmask == 0x000FFFFFu ? FSR_SECTION_PERMISSION
                                                  : FSR_PAGE_PERMISSION, fault);
        return 0;
    }
    return pa_base | (mva & offmask);
}

} // namespace corev5te
