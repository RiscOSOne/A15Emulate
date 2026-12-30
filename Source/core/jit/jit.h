// SPDX-License-Identifier: CDDL-1.0
// Copyright (c) 2026 Martin Eastwood
// Part of IyonixVM. See LICENSE and PROVENANCE.md for provenance rules.
// CoreV5TE - dynarec: translates emulated-StrongARM basic blocks to host ARM64.
//
// Design (written from the ARM ARM for guest semantics + Apple's MAP_JIT
// docs for the executable-memory model):
//  * A block is a straight run of guest instructions starting at a PC, ending at
//    the first branch or any instruction this pass does not yet compile.
//  * Blocks share the interpreter's ARM state: `this` is pinned in a host
//    register and guest r_[]/cpsr_ are read/written in place, so a block is
//    simply a faster way to advance the same machine. Anything not compiled is
//    single-stepped by the interpreter, so the JIT is always correct and grows
//    faster as coverage grows.
//  * Interrupts are sampled at block boundaries (= instruction boundaries for a
//    block's first instruction), matching step()'s cadence for level-sensitive
//    lines.
#pragma once
#include <memory>
#include <cstdint>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <array>
#include "jitmem.h"
#include "a64.h"

namespace corev5te {

class ARM;

struct Block;
struct Chain {
    Block *last;
    int remaining;
    uint32_t blocks;
    uint32_t called_swi = 0; // slow host work must yield to the device loop
};

struct Block {
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Each (PC, privilege, ASID) owns a stable slot until a global flush.
    // Retiring a slot clears its body and both outgoing edges. Incoming
    // edges must test the body before entering it.
    Block *next = nullptr;
    uint32_t next_pc = 1;
    // A conditional branch can keep both outcomes across iterations.
    uint32_t alternate_pc = 1; // never an ARM instruction address
    Block *alternate = nullptr;
    void *body = nullptr;
    uint32_t guest_len = 0;       // maximum guest instructions in the block
    bool retired = false; // distinct from a cached interpreter fallback
    bool interpreted_swi = false; // host work can consume a slice in one SWI
    uint32_t first_insn = 0;
    // Physical pages this block was translated FROM, so a write to one can
    // invalidate just this block. Ordinary blocks span up to 256 bytes.
    // Extended runs stay within a single 1 KiB slice. At most two 4 KiB pages,
    // page1 == page0 when it fits in one.
    uint32_t page0 = 0, page1 = 0;
    // Virtual instruction pages. TLB invalidate-by-MVA names these, whereas
    // self-modifying-code writes name the physical pages above.
    uint32_t va_page0 = 0, va_page1 = 0;
    // Physical byte range covered within each page: [lo,hi). A write outside
    // these cannot have changed this block's instructions, however close it is.
    uint32_t lo0 = 0, hi0 = 0, lo1 = 0, hi1 = 0;

    // Does the written RANGE [a,b) overlap this block's instructions? The bus
    // reports writes rounded down to a granule, so testing the granule START as
    // a point would MISS a write inside a block that does not begin on a
    // granule boundary - and stale code is the one outcome that must never
    // happen. Overlap is conservative in the safe direction.
    bool covers(uint32_t a, uint32_t b) const
    {
        return (a < hi0 && b > lo0) || (hi1 > lo1 && a < hi1 && b > lo1);
    }
};

class Jit {
public:
    Jit()
    {
        // RISC OS quickly touches thousands of small hot blocks. Reserve the
        // indexing tables up front so translation does not repeatedly rehash
        // while the desktop and filer are starting.
        if (buf_.ok()) build_entry();
        cache_.reserve(65536);
        page_index_.reserve(16384);
        va_page_index_.reserve(16384);
        dirty_pages_.reserve(64);
        tlb_pages_.reserve(64);
        inval_keys_.reserve(256);
        noncode_granules_.reserve(1024);
    }
    bool ok() const { return buf_.ok() && enter_; }
    ~Jit();

    // Advance the CPU by up to `budget` guest instructions via compiled blocks,
    // falling back to the interpreter for anything not yet translated.
    int run(ARM& cpu, int budget);

    void flush();                                   // drop all compiled code
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // A new MWC task has new RAM and code page tracking. Discard all live
    // mappings and links. Reuse only translations validated by translate().
    void begin_worker_task() { invalidate_mappings(); }
    uint64_t copy_runs() const { return copy_runs_; }
    uint64_t lane_runs() const { return lane_runs_; }
    uint64_t read_blocks() const { return read_blocks_; }
    uint64_t countdowns() const { return countdowns_; }
    uint64_t register_runs() const { return register_runs_; }
    uint64_t blocks_compiled() const { return compiled_; }
    uint64_t flushes_gen() const { return flushes_gen_; }
    uint64_t flushes_smc() const { return flushes_smc_; }
    // Pages invalidated individually (the cheap path that avoids a full flush)
    // and blocks dropped doing it.
    uint64_t pages_invalidated() const { return pages_inval_; }
    uint64_t blocks_dropped() const { return blocks_dropped_; }
    // Optional runtime counters, useful for diagnosing a slow desktop without
    // changing the hot path when profiling is disabled.
    uint64_t chained_blocks() const { return chained_; }
    uint64_t blocks_executed() const { return executed_blocks_; }

private:
    Block* get_block(ARM& cpu, uint32_t pc, bool priv);
    void   translate(ARM& cpu, uint32_t pc, Block& out);
    // Drop every block translated from `page`, and tell the bus to stop tracking
    // the page if that leaves none - so the marked set follows the live block
    // set instead of growing for the life of the process.
    void   invalidate_addr(ARM& cpu, uint32_t pa);
    void   invalidate_va(ARM& cpu, uint32_t va);
    void   erase_block(ARM& cpu, uint64_t key);

    // Per-instruction emit; returns false if not compilable (block ends before it).
    bool emit_insn(A64& a, uint32_t insn, uint32_t pc, std::vector<size_t>& exits, bool& ends);
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Emitter cursor directly after an unconditional flag update.
    bool nz_only_ = false; // logical operations forward only N and Z
    size_t live_nzcv_ = SIZE_MAX;
    bool emit_dp(A64& a, uint32_t insn, uint32_t cond, uint32_t pc);
    void emit_branch(A64& a, uint32_t insn, uint32_t cond, uint32_t pc);
    bool emit_op2(A64& a, uint32_t insn, bool imm, bool need_carry, uint32_t pc);
    void emit_logical_flags(A64& a, bool shifted_carry);
    bool emit_ldr_str(A64& a, uint32_t insn, uint32_t cond, uint32_t pc, std::vector<size_t>& exits);
    bool emit_ldm_stm(A64& a, uint32_t insn, uint32_t cond, uint32_t pc, std::vector<size_t>& exits, bool& ends);

    uint32_t off_reg(int i)  const { return state_off_ + 4u * i; }
    uint32_t off_cpsr()      const { return state_off_ + 64u; }
    uint32_t off_fault()     const { return state_off_ + 72u; }

    // Keep translation scratch storage across blocks. commit() copies the
    // emitted words before these vectors are reused by the next translation.
    A64 emitter_;
    std::vector<size_t> exits_;
    // Only the immutable native body survives a mapping change. No guest
    // translations, permissions, physical pages or successor links survive.
    struct Translation {
        void *body = nullptr;
        uint32_t pc = 0, len = 0;
        bool v7 = false, cp15 = false;
        uint16_t generation = 0;
        uint32_t offset = 0;
    };
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Two ways per hash bucket. Store the exact number of guest words in
    // an append-only arena with the same lifetime as the native code.
    static constexpr uint32_t source_capacity = 8u << 20;
    std::unique_ptr<uint32_t[]> source_{new uint32_t[source_capacity]};
    uint32_t source_used_ = 0;
    struct Bucket {
        Translation recent, older;
    };
    // WebKit visits hundreds of thousands of distinct blocks per page.
    // Only native code is reusable, always after checking current guest words.
    uint16_t translation_generation_ = 1;
    static constexpr unsigned translation_bits = 18;
    std::vector<Bucket> translations_ = std::vector<Bucket>(1u << translation_bits);
    void invalidate_mappings();
    void build_entry();
    void (*enter_)(ARM*, Chain*, void*) = nullptr;
    JitBuffer buf_{256u << 20};
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Aligned ARM PCs leave key bits 1 and 2 zero. With a power-of-two
    // bucket count an identity hash also loses the ASID and high PC bits.
    // Fold the product down so all fields participate in bucket choice.
    // Equality and page invalidation still use the complete original key.
    struct BlockHash {
        size_t operator()(uint64_t key) const noexcept {
            const uint64_t mixed=key * 0x9e3779b97f4a7c15ULL;
            return mixed >> 32;
        }
    };
    std::unordered_map<uint64_t, Block, BlockHash> cache_;
    // phys page -> cache keys translated from it. A block appears under each
    // page it covers, so invalidation is a lookup rather than a scan.
    // Keys are byte addresses aligned to 4 KiB. Hash page numbers so
    // power-of-two bucket counts also spread contiguous virtual pages.
    struct PageHash {
        size_t operator()(uint32_t page) const noexcept { return page >> 12; }
    };
    std::unordered_map<uint32_t, std::vector<uint64_t>, PageHash> page_index_;
    std::unordered_map<uint32_t, std::vector<uint64_t>, PageHash> va_page_index_;
    std::vector<uint32_t> dirty_pages_;              // scratch, reused per check
    std::vector<uint32_t> tlb_pages_;                // CP15 invalidate-by-MVA queue
    std::vector<uint64_t> inval_keys_;               // scratch, reused per invalidation
    // Dirty granules scanned since the last overlapping translation: none
    // contains live code. Data beside a hot loop can then be written without
    // walking every block on that page each time. Translation revokes entries.
    std::unordered_set<uint32_t> noncode_granules_;
    std::unordered_map<uint64_t, uint64_t> fallback_profile_;
    size_t retired_ = 0;
    uint64_t epoch_ = 1, chained_ = 0;
    uint32_t state_off_ = 0;
    bool     have_off_  = false;
    // ARMv5 stores PC as instruction+12, whereas ARMv7 stores instruction+8
    // for single data transfers.  Keep the architecture of the CPU being
    // translated so STR{B} pc has the same result as the interpreter.
    bool     arch_v7_   = false;
    uint32_t last_gen_  = 0, last_fcse_ = 0;
    uint64_t compiled_  = 0;
    uint64_t copy_runs_ = 0;
    uint64_t lane_runs_ = 0;
    uint64_t read_blocks_ = 0;
    uint64_t register_runs_ = 0, countdowns_ = 0;
    uint64_t flushes_gen_ = 0, flushes_smc_ = 0;
    uint64_t pages_inval_ = 0, blocks_dropped_ = 0;
    uint64_t executed_blocks_ = 0;
    struct Hot { uint64_t key = ~0ull; Block *block = nullptr; };
    std::vector<Hot> hot_ = std::vector<Hot>(32768);
};

} // namespace corev5te
