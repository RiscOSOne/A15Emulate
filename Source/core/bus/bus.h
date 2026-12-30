// SPDX-License-Identifier: CDDL-1.0
// Copyright (c) 2026 Martin Eastwood
// Part of IyonixVM. See LICENSE and PROVENANCE.md for provenance rules.
// CoreV5TE - memory bus interface.
//
// The CPU reaches memory and I/O only through this abstract bus. Milestone 1
// uses a flat-RAM implementation for CPU tests; later the real machine bus
// routes DRAM / VRAM / ROM / IOMD / VIDC and runs accesses through the MMU.
//
// Written from scratch.
#pragma once
#include <cstdint>
#include <vector>

namespace corev5te {

// Result of a memory access: whether the MMU/bus aborted it. Milestone 1 never
// aborts; kept so the CPU's abort plumbing is in place from the start.
enum class Access { Ok, Abort };

class Bus {
public:
    virtual ~Bus() = default;

    // Little-endian accesses. `abort` (if given) reports a data/prefetch abort
    // without throwing; on abort the returned value is unspecified.
    virtual uint32_t read32(uint32_t addr, Access* abort = nullptr) = 0;
    virtual uint16_t read16(uint32_t addr, Access* abort = nullptr) = 0;
    virtual uint8_t  read8 (uint32_t addr, Access* abort = nullptr) = 0;

    virtual void write32(uint32_t addr, uint32_t val, Access* abort = nullptr) = 0;
    virtual void write16(uint32_t addr, uint16_t val, Access* abort = nullptr) = 0;
    virtual void write8 (uint32_t addr, uint8_t  val, Access* abort = nullptr) = 0;

    // Direct host pointer to a *physical* address in a linearly-addressable region
    // (ROM/DRAM/SDRAM/framebuffer), or nullptr for I/O or non-linear regions. The
    // CPU uses this to fast-path instruction fetch: the returned pointer is valid
    // for at least the rest of the containing 4KB page (regions are MB-aligned).
    // Reads through it see live memory (self-modifying code stays correct).
    virtual const uint8_t* host_ptr(uint32_t /*phys*/) { return nullptr; }
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Single allocation of ordinary DRAM only. Caller checks every slice
    // for permissions and code tracking before accessing this storage.
    virtual uint8_t* host_ram_span(uint32_t, uint32_t) { return nullptr; }
    virtual uint8_t* host_ptr_mut(uint32_t /*phys*/) { return nullptr; }

    // Deferred graphics must be coherent before CPU framebuffer access.
    virtual void sync_graphics() {}
    virtual bool volatile_host_pointer(uint32_t /*phys*/) const { return false; }

    // SoftLoad Adjust32: MergeSpriteFile leaves NUL-padded sprite names.
    // Machine overrides this to space-pad them for SelectSprite.
    // True only for an A9home SoftLoad (RISC OS 4.42) image. CoreV7 / RISC OS 5
    // must take the real SWI vector: SoftLoad's Font/MessageTrans/FSControl
    // intercepts otherwise swallow boot and leave the display at 0x0 / off.
    virtual bool softload_boot() const { return false; }
    virtual void softload_fixup_sprite_names(uint32_t /*area*/) {}
    virtual void set_softload_screen_guard(bool /*on*/) {}
    virtual void set_softload_screen_guard_bytes(uint32_t /*n*/) {}
    virtual void softload_fb_fill(uint32_t /*off*/, uint32_t /*len*/,
                                  uint8_t /*v*/) {}
    virtual void softload_fb_poke(uint32_t /*off*/, uint8_t /*v*/) {}
    virtual void softload_lock_iconbar_fb(bool /*on*/) {}
    virtual void softload_trace_fb_writes(bool /*on*/) {}

    virtual void jit_note_write(uint32_t /*phys*/) {}
    virtual void jit_note_write_range(uint32_t phys, uint32_t bytes) {
        // Copyright (c) RISC OS Technologies 2026. All rights reserved.
        // Include partial words at both ends of unaligned transfers.
        if (!bytes) return;
        const uint64_t end = uint64_t(phys) + bytes;
        for (uint64_t p = phys & ~3u; p < end; p += 4) jit_note_write(uint32_t(p));
    }
    // JIT-backed framebuffer write tracking hook. The dynarec may bypass
    // write-through helpers for performance, so it can report the exact byte
    // span written to visible video RAM for precise dirty-window tracking.
    virtual void jit_mark_fb_write(uint32_t /*phys*/, uint32_t /*bytes*/) {}

    // Opt in only for stable ordinary RAM, with no side effects until
    // the next instruction fetch. A slice is one aligned 1 KiB MMU unit.
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Region covers one aligned 256-byte span within a mixed page.
    // It does not authorize whole-slice helpers.
    enum class DirectRam { None, Word, Slice, Region };
    // Opt in only if a Slice guarantee covers the entire aligned 4 KiB
    // physical page. A Word must always retain its exact-address check.
    virtual bool jit_full_ram_pages() const { return false; }
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // A scalar read may also use a stable, read-only ROM mapping.
    // Keep write permissions and the RAM-only bulk interface separate.
    virtual DirectRam jit_scalar_read(uint32_t pa) const { return jit_direct_ram(pa,false); }
    virtual DirectRam jit_direct_ram(uint32_t, bool) const { return DirectRam::None; }

    // Dynarec self-modifying-code support (optional; both default to a no-op, so
    // a flat-memory test harness that never implements them simply never reports
    // a page dirty - fine, since those harnesses' fuzzers never write into their
    // own code region). The JIT calls jit_mark_code_page for each physical word it
    // fetches guest code from while compiling a block; a real bus that can also be
    // WRITTEN to (unlike a test ROM) tracks which pages were marked and reports
    // jit_code_dirty_and_clear() true the next time a write lands on one of them,
    // so the JIT knows a compiled block's source may now be stale and flushes
    // before it could execute outdated translated code.
    virtual void jit_mark_code_page(uint32_t /*phys*/) {}
    // Non-consuming check for helpers running inside a translated block.
    virtual bool jit_code_pending() const { return false; }
    virtual bool jit_code_dirty_and_clear() { return false; }
    // Page-granular variant of the above: hand back WHICH marked pages were
    // written since the last call, so the JIT can drop just the blocks compiled
    // from them instead of its whole cache. Returns false if the bus could not
    // record them all (too many distinct pages), in which case the caller must
    // fall back to a full flush - a bus that cannot track pages at all keeps the
    // default and always forces that fallback.
    virtual bool jit_take_dirty_pages(std::vector<uint32_t>& /*phys_pages*/) { return false; }
    // Forget that a page holds compiled-from code. The JIT calls this when the
    // last block for a page is gone, so the marked set tracks the LIVE set
    // rather than growing for the life of the process.
    virtual void jit_unmark_code_page(uint32_t /*phys*/) {}
    // Called every time the JIT discards its whole block cache (for ANY reason -
    // an MMU/FCSE change or a code-page write), since after a flush no page backs
    // a still-cached block. Must be called then: without it, "hot" pages
    // accumulate for the entire run (any page ever compiled from, including code
    // long since evicted from the cache) instead of just the live set, and
    // ordinary data writes that happen to land nearby start flushing constantly.
    virtual void jit_reset_code_pages() {}
};

} // namespace corev5te
