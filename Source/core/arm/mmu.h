// SPDX-License-Identifier: CDDL-1.0
// Copyright (c) 2026 Martin Eastwood
// Part of IyonixVM. See LICENSE and PROVENANCE.md for provenance rules.
// CoreV5TE - ARM MMU (ARM610 / SA-110 class, ARMv4 page tables).
//
// Sits between the CPU and the physical bus: applies the FCSE PID relocation,
// walks the two-level page tables from physical memory, checks domain + access
// permissions, and reports aborts (setting CP15 fault status/address). When the
// MMU is disabled the mapping is flat (identity, after FCSE).
//
// Descriptor formats and the AP/domain rules are from the ARM ARM (DDI0100)
// memory-management chapter.
#pragma once
#include <cstdint>
#include "cp15.h"
#include "../bus/bus.h"

namespace corev5te {

enum class Acc { Read, Write, Fetch };

class MMU {
public:
    MMU(Bus& phys, CP15& cp15) : phys_(phys), cp15_(cp15) {}

    // Translate a virtual address. On success returns the physical address and
    // leaves `fault` false; on a translation/permission fault sets `fault` and
    // records CP15 FSR/FAR, and the return value is unspecified.
    uint32_t translate(uint32_t va, Acc acc, bool priv, bool& fault);

    // FCSE process-ID relocation currently in effect (0 if none). Diagnostic.
    uint32_t fcse_pid() const;

    // Probe existing data translations only. No walks, device pointers or
    // fault register changes on a miss. A store cannot touch a code page.
    bool ram_page(uint32_t va,bool priv,Acc access,uint32_t &pa) {
        if(va<4096 || (va&3))return false;
        const auto *e=direct_entry(va,pa,priv,access);
        return e && e->offmask>=4095 &&
               phys_.jit_direct_ram(pa,access==Acc::Write)==Bus::DirectRam::Slice;
    }

    // Checked direct pointers for ordinary data accesses. A miss retains the
    // normal translation/fault path; device and read-only stores never qualify.
    const uint8_t *direct_read(uint32_t va, uint32_t *physical = nullptr, bool priv = false);
    uint8_t *direct_write(uint32_t va, uint32_t &pa, bool priv = false);

private:
    bool check_perm(uint32_t domain, uint32_t ap, bool priv, Acc acc);
    // VMSAv7 AP[2:0] permission model. Returns false -> permission fault.
    bool check_perm_v7(uint32_t domain, uint32_t ap, bool priv, Acc acc, bool xn);
    // ARMv7 short-descriptor two-level walk (VMSAv6/v7). Selected by CP15.arch_v7.
    uint32_t translate_v7(uint32_t va, Acc acc, bool priv, bool& fault);
    void raise(uint32_t mva, uint32_t domain, uint32_t code, bool& fault, Acc acc = Acc::Read);

    // Translation cache (direct-mapped TLB). A guest load/store or fetch would
    // otherwise walk the two-level page tables (2-3 physical reads) every time;
    // caching the modified-VA -> physical-page mapping turns the steady state into
    // a single indexed lookup. Keyed on the post-FCSE address so process switches
    // (FCSE PID changes) do not need a flush. Permissions are checked live.
    // DACR changes flush all entries. Check the mapping generation
    // (MMU enable/disable, TTB write, explicit TLB-invalidate op).
    struct TlbEntry {
        uint32_t tag = 0;         // mva & ~offmask (page base)
        uint32_t pa_base = 0;     // physical page base
        uint32_t offmask = 0;     // within-page offset mask (page size - 1)
        // Copyright (c) RISC OS Technologies 2026. All rights reserved.
        // Permissions already checked for this direct mapping. Four bits
        // distinguish user/supervisor and read/write. The page-table walk
        // resets direct_tag, so even a recycled mapping starts cold.
        uint8_t checked = 0;
        uint64_t gen = UINT64_MAX; // invalid until a descriptor has been read
        uint8_t  ap = 0;          // v5: AP[1:0]; v7: AP[2:0]
        uint8_t  domain = 0;
        bool     volatile_host = false;
        bool     xn = false;      // v7: execute-never (fetch faults)
        uint32_t direct_tag = UINT32_MAX;
        const uint8_t *read_host = nullptr;
        uint8_t *write_host = nullptr;
    };
    TlbEntry *direct_entry(uint32_t va, uint32_t &pa, bool priv, Acc access);
    static constexpr uint32_t kTlbBits = 12;                 // 4096 entries
    static constexpr uint32_t kTlbSize = 1u << kTlbBits;
    static constexpr uint32_t kTlbMask = kTlbSize - 1;
    // A global flush advances the generation for every mapping. On v7
    // a single MVA operation can preserve unrelated descriptors.
    TlbEntry tlb_[kTlbSize];

    Bus&  phys_;
    CP15& cp15_;
};

// Copyright (c) RISC OS Technologies 2026. All rights reserved.
inline MMU::TlbEntry *MMU::direct_entry(uint32_t va, uint32_t &pa, bool priv, Acc access)
{
    if (!cp15_.mmu_enabled()) return nullptr;
    const uint32_t mva = !cp15_.arch_v7() && va<0x02000000u ? va+cp15_.fcse() : va;
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    const auto index=cp15_.arch_v7()?CP15::page_hash(mva):(mva>>10);
    TlbEntry &e = tlb_[index&kTlbMask];
    if (e.gen != cp15_.mapping_gen(mva,e.offmask)) return nullptr;
    // V7 short descriptors have uniform permissions across at least
    // 4 KiB. V5 can have separate 1 KiB subpage permissions. Host pointers
    // span a physical page, but volatile framebuffers must synchronize
    // on every access. All permission-affecting CP15 writes advance gen.
    const uint32_t tag = mva & ~(cp15_.arch_v7() ? 4095u : 1023u);
    const unsigned bit = 1u << (unsigned(priv)*2 + unsigned(access==Acc::Write));
    pa = e.pa_base | (mva & e.offmask);
    // A direct tag covers at most one descriptor. A hit therefore
    // implies the descriptor tag matches, including for section entries.
    if (e.direct_tag == tag && (e.checked & bit)) return &e;
    if ((mva & ~e.offmask) != e.tag) return nullptr;
    const uint32_t domain = (cp15_.dac()>>(e.domain*2))&3;
    // AP=3 permits both data accesses for both v5 and either v7 AP model.
    // A hit in a restricted ARMv7 mapping must still check the actual
    // mode and direction. A miss leaves fault reporting to translate().
    if (domain != 3 && !(domain == 1 && e.ap == 3) &&
        (!cp15_.arch_v7() || !check_perm_v7(e.domain,e.ap,priv,access,e.xn)))
        return nullptr;
    if (e.direct_tag != tag) {
        e.direct_tag = tag;
        e.checked = 0;
        e.read_host = nullptr; e.write_host = nullptr;
        e.volatile_host = phys_.volatile_host_pointer(pa);
    }
    e.checked |= bit;
    return &e;
}

inline const uint8_t *MMU::direct_read(uint32_t va, uint32_t *physical, bool priv)
{
    uint32_t pa;
    TlbEntry *e = direct_entry(va, pa, priv, Acc::Read);
    if (!e) return nullptr;
    if (physical) *physical = pa;
    if (e->volatile_host) return phys_.host_ptr(pa);
    const uint32_t mask = cp15_.arch_v7() ? 4095u : 1023u;
    if (!e->read_host) e->read_host = phys_.host_ptr(pa & ~mask);
    return e->read_host ? e->read_host+(pa&mask) : nullptr;
}

inline uint8_t *MMU::direct_write(uint32_t va, uint32_t &pa, bool priv)
{
    TlbEntry *e = direct_entry(va, pa, priv, Acc::Write);
    if (!e) return nullptr;
    if (e->volatile_host) return phys_.host_ptr_mut(pa);
    const uint32_t mask = cp15_.arch_v7() ? 4095u : 1023u;
    if (!e->write_host) e->write_host = phys_.host_ptr_mut(pa & ~mask);
    return e->write_host ? e->write_host+(pa&mask) : nullptr;
}

} // namespace corev5te
