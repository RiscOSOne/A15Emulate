// SPDX-License-Identifier: CDDL-1.0
// Copyright (c) 2026 Martin Eastwood
// Part of IyonixVM. See LICENSE and PROVENANCE.md for provenance rules.

#include "machine.h"

#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <algorithm>
#if defined(__APPLE__) || defined(_WIN32)
#ifdef _WIN32
#include <windows.h>
#undef far
#undef near
#else
#include <dispatch/dispatch.h>
#include <pthread.h>
#endif
#include <thread>
#include <chrono>
#include <system_error>
#endif

namespace corev5te {

static constexpr uint32_t kPageSize = 4096;

static size_t round_up(size_t n, size_t to) { return (n + to - 1) / to * to; }

Machine::Machine(size_t ram_bytes)
    : ram_(ram_bytes == kBoard4G ? kUsable4G : round_up(ram_bytes, kPageSize)),
      fb_owner_(std::make_shared<std::vector<uint8_t>>(kFbSize,0)), fb_(*fb_owner_),
      code_pages_(ram_.size() / kPageSize, 0)
{
    if (ram_.size() > kPrimary && ram_bytes != kBoard4G && ram_bytes != (3072ull << 20)) {
        fprintf(stderr, "Unsupported memory configuration\n");
        abort();
    }
    const uint32_t primary = std::min<size_t>(ram_.size(), kPrimary);
    const uint32_t upper = std::min<size_t>(ram_.size() - primary, kUpper);
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    const uint32_t lower = std::min<size_t>(ram_.size() - primary - upper, kLower);
    hal_.set_ram_size(primary, upper, lower, ram_bytes == kBoard4G);
    hal_.set_hooks({
        // Mode commit. Validated here rather than trusted: the guest is free to
        // write nonsense, and a stride shorter than the width would make the
        // renderer walk off the end of a scanline.
        .set_mode = [this](uint32_t w, uint32_t h, uint32_t stride) {
            commit_mode(w, h, stride, "hal");
        },
        .set_fb_offset = [this](uint32_t off) { if (fb_off_ != off) fb_dirty_full_ = true; fb_off_ = off; },
        .set_enabled   = [this](bool on) {
            fb_on_ = on;
            fprintf(stderr, "hal: display %s (%ux%u)\n", on ? "ENABLED" : "blanked", fb_w_, fb_h_);
        },
        .debug_line    = [](const char *line) { fprintf(stderr, "HAL: %s\n", line); },
        .reboot        = []() { fprintf(stderr, "hal: guest requested reboot\n"); },
        .power_off     = []() { fprintf(stderr, "hal: guest requested power off\n"); },
    });
}

// The single gate for display geometry. Every commit is validated and named,
// because an earlier session watched the geometry turn into nonsense mid-boot
// (30x30, 640bpp, stride 640) with no idea which writer did it - the HAL hook
// validated, the CoreV5TEGfx CTRL path did not, and neither said who it was.
bool Machine::commit_mode(uint32_t w, uint32_t h, uint32_t stride, const char *who)
{
    sync_graphics();
    if (w < 16 || w > 4096 || h < 16 || h > 2560) {
        fprintf(stderr, "%s: rejected mode %ux%u (out of range)\n", who, w, h);
        return false;
    }
    // The guest's stride tells us the pixel depth: HAL_VideoSetMode computes
    // stride = width << (log2bpp - 3), so bytes-per-pixel is stride/width. Do
    // NOT clamp it up to w*4 - RISC OS runs the boot console in 8bpp
    // (stride == width), and forcing 32bpp makes the renderer read four
    // scanlines as one row.
    if (stride < w) stride = w;
    if ((uint64_t) stride * h > kFbSize) {
        fprintf(stderr, "%s: rejected mode %ux%u stride %u (exceeds framestore)\n",
                who, w, h, stride);
        return false;
    }
    // The stride must be a whole number of bytes per pixel, and only 1, 2 or 4
    // are meaningful (8/16/32bpp - the depths our HAL's VetMode accepts).
    // Anything else is the guest, or a bug on our side, writing nonsense;
    // taking it silently leaves the renderer reading garbage for the rest of
    // the run, which is exactly how the original corruption stayed invisible.
    uint32_t bytes_pp = stride / w;
    if (bytes_pp != 1 && bytes_pp != 2 && bytes_pp != 4) {
        fprintf(stderr, "%s: rejected mode %ux%u stride %u (implausible %u bytes/pixel)\n",
                who, w, h, stride, bytes_pp);
        return false;
    }
    fb_w_ = w; fb_h_ = h; fb_stride_ = stride;
    fb_bpp_ = bytes_pp * 8;                      // 8, 16 or 32
    fb_dirty_row_lo_.assign(h, kFbSize);
    fb_dirty_row_hi_.assign(h, 0);
    fb_dirty_full_ = true;
    fprintf(stderr, "%s: mode committed %ux%u stride %u (%ubpp)\n", who, w, h, stride, fb_bpp_);
    return true;
}

bool Machine::take_fb_dirty_rows(std::vector<FbDirtySpan> &spans)
{
    spans.clear();
    if (fb_bpp_ == 0 || fb_w_ == 0 || fb_h_ == 0) {
        return false;
    }
    if (fb_dirty_full_) {
        fb_dirty_full_ = false;
        for (uint32_t y = 0; y < fb_h_; ++y) {
            spans.push_back({y, 0u, fb_w_});
        }
        if (!fb_dirty_row_lo_.empty()) {
            std::fill(fb_dirty_row_lo_.begin(), fb_dirty_row_lo_.end(), kFbSize);
            std::fill(fb_dirty_row_hi_.begin(), fb_dirty_row_hi_.end(), 0u);
        }
        fb_dirty_lo_ = kFbSize;
        fb_dirty_hi_ = 0;
        return !spans.empty();
    }

    const uint32_t bypp = fb_bpp_ / 8u;
    if (bypp == 0) return false;

    const size_t n = std::min(fb_dirty_row_lo_.size(), fb_dirty_row_hi_.size());
    for (uint32_t y = 0; y < (uint32_t) n; ++y) {
        const uint32_t x0b = fb_dirty_row_lo_[y];
        const uint32_t x1b = fb_dirty_row_hi_[y];
        if (x0b >= x1b || x0b >= kFbSize) continue;

        const uint32_t x0 = x0b / bypp;
        const uint32_t x1 = (x1b + bypp - 1u) / bypp;
        if (x0 < x1 && x0 < fb_w_) {
            spans.push_back({y, x0, x1 <= fb_w_ ? x1 : fb_w_});
        }
    }

    if (!fb_dirty_row_lo_.empty()) {
        std::fill(fb_dirty_row_lo_.begin(), fb_dirty_row_lo_.end(), kFbSize);
        std::fill(fb_dirty_row_hi_.begin(), fb_dirty_row_hi_.end(), 0u);
    }
    fb_dirty_lo_ = kFbSize;
    fb_dirty_hi_ = 0;
    if (spans.empty()) return false;
    return true;
}

bool Machine::load_rom(const std::string &path)
{
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) return false;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (n <= 0) { fclose(f); return false; }

    const size_t image = (size_t) n;
    std::vector<uint8_t> raw(image);
    size_t got = fread(raw.data(), 1, image, f);
    fclose(f);
    if (got != image) return false;

    // A9home Adjust32 SoftLoad images are linked for physical 0x03800000:
    // absolute pointers and PC-relative end addresses only agree when the CPU
    // runs from that base. Detect via the version banter baked into Pre8.
    softload_boot_ = false;
    if (image >= 32) {
        const char *ver = "RISC OS 4.42";
        for (size_t i = 0; i + 12 <= image; i++) {
            if (memcmp(raw.data() + i, ver, 12) == 0) { if (ram_.size() > kPrimary) return false; softload_boot_ = true; break; }
        }
    }

    if (softload_boot_) {
        // SoftLoad image lives ONLY at 0x03800000. Physical 0 is ordinary RAM
        // (vectors + early workspace). Aliasing the image at 0 made WriteNCS
        // read code at 0xAC0 as a "device poke" pointer and scribble through
        // the SoftLoad text, thrashing the JIT.
        softload_.assign(kA9LowEnd - kA9SoftLoadBase, 0);
        memcpy(softload_.data(), raw.data(),
               image < softload_.size() ? image : softload_.size());
        // Relocate vector-table literals so exceptions enter SoftLoad high addrs.
        for (uint32_t off = 0x40; off < 0x60; off += 4) {
            uint32_t w = 0;
            memcpy(&w, softload_.data() + off, 4);
            if (w >= 0x40u && w < kRomWindow) {
                w += kA9SoftLoadBase;
                memcpy(softload_.data() + off, &w, 4);
            }
        }
        // SoftLoad keeps the real exception destinations in a header table at
        // 0x144 (Undef..FIQ). The on-image pool at 0x44..0x5C still points at
        // the hang stub at 0x60 until InitVectors runs — but IDE probe code
        // issues OS_ReadMonotonicTime (SWI &42) before that. Install the
        // header handlers now so SWI/IRQ/aborts reach SoftLoad.
        if (softload_.size() >= 0x160) {
            static const uint32_t kHdr = 0x144; // Undef, SWI, PABT, DABT, Addr, IRQ, FIQ
            for (uint32_t i = 0; i < 7; i++) {
                uint32_t handler = 0;
                memcpy(&handler, softload_.data() + kHdr + i * 4, 4);
                if (handler >= kA9SoftLoadBase && handler < kA9LowEnd)
                    memcpy(softload_.data() + 0x44 + i * 4, &handler, 4);
            }
        }
        // WriteNCS scan: force r0=0x80 / r1=0 at the call site (see docs).
        if (softload_.size() > 0xD23C) {
            uint32_t mov_r1_0  = 0xE3A01000u;
            uint32_t mov_r0_80 = 0xE3A00080u;
            memcpy(softload_.data() + 0xD230, &mov_r1_0, 4);
            memcpy(softload_.data() + 0xD238, &mov_r0_80, 4);
        }
        // Block-copy helper at 0xC568 uses r7 as the inner chunk length. One
        // caller does MOV r7,#0; LDR r7,[r7,#0x44C]; MOV r7,r7,LSR#9 - but
        // with zero-page as RAM that slot stays 0, r7 becomes 0, and the
        // SUBS r1,#8 loop never terminates. Force the same 0x40 chunk the
        // neighbouring call sites use.
        if (softload_.size() > 0xCC98) {
            uint32_t mov_r7_40 = 0xE3A07040u;
            memcpy(softload_.data() + 0xCC90, &mov_r7_40, 4); // was MOV r7,#0
            memcpy(softload_.data() + 0xCC94, &mov_r7_40, 4); // was LDR r7,[r7,#0x44C]
            // CC98 MOV r7,r7,LSR#9 would clobber - NOP it
            uint32_t nop = 0xE1A00000u;
            memcpy(softload_.data() + 0xCC98, &nop, 4);
        }
        // MemSize_a9 returns r1 from the free-list size word at 0x1C4, then
        // the SoftLoad entry path stores r1 to [0x580] as the managed DRAM
        // byte size (CAM count = [0x580] >> 12). On real hardware the A9
        // SoftLoad bootloader seeds that list before jumping to 0x03800000;
        // we do the same here. Free pages start at 0x08800000 (Pre8 table).
        // Force MemSize's returned r1 to the byte size so [0x580] is correct
        // even though the allocator free-list word uses pages<<4 encoding.
        if (softload_.size() > 0x9874) {
            // MOV r1, #0x07800000  (120 MiB = 0x7800 pages). Encoding:
            // imm8=0x1E, rot=5 → 0x1E ROR 10 = 0x07800000. (rot=A gives
            // 0x00078000 and collapses the CAM to 0x78 pages.)
            uint32_t mov_r1_size = 0xE3A0151Eu;
            memcpy(softload_.data() + 0x9870, &mov_r1_size, 4);
        }
        // IDE probe debounce (0x25BBE0) does OS_ReadMonotonicTime twice and
        // wants (r2+T)&15 == T&15. Callers leave a non-zero r2, so with a
        // stable T the compare never matches and SoftLoad spins in SWI.
        // Use MOV r2,r0 so both sides are T&15 when time is stable.
        if (softload_.size() > 0x25BBE8) {
            uint32_t mov_r2_r0 = 0xE1A02000u; // was ADD r2,r2,r0
            memcpy(softload_.data() + 0x25BBE4, &mov_r2_r0, 4);
        }
        // CallVector resume (0x811C / 0x8170) does MOVNE pc,#0 when the
        // IRQ-workspace saved SP does not match r13 — SoftLoad's "impossible"
        // trap. NOP both fatals so CallVector can return. The SP-restore
        // rewrite at 0x815C is applied later from arm.cpp (after AddFS) —
        // doing it at load time breaks early InitVectors CallVector use.
        if (softload_.size() > 0x8174) {
            uint32_t nop = 0xE1A00000u;
            memcpy(softload_.data() + 0x811C, &nop, 4);
            memcpy(softload_.data() + 0x8170, &nop, 4);
        }
        // PostInit (0x21618) does AND r0,r1,#0x31 then STRB to F81 from
        // Portable_ReadFeatures/Speed. When those SWIs fail, F81 stays 0 and
        // ScanKeys busy-waits forever (needs bit 0x10). Force feature flags.
        if (softload_.size() > 0x21624) {
            uint32_t mov_r0_31 = 0xE3A00031u; // was AND r0,r1,#0x31
            memcpy(softload_.data() + 0x21618, &mov_r0_31, 4);
        }
        // Don't let a later Portable_Speed failure clear F81 (23D1C/23D20).
        if (softload_.size() > 0x23D24) {
            uint32_t nop = 0xE1A00000u;
            memcpy(softload_.data() + 0x23D1C, &nop, 4);
            memcpy(softload_.data() + 0x23D20, &nop, 4);
        }
        // Portable_Idle failure loops ScanKeys (BVS 23CA4). NOP the branch so
        // a missing Portable module cannot wedge the key-scan poll.
        if (softload_.size() > 0x23CF8) {
            uint32_t nop = 0xE1A00000u;
            memcpy(softload_.data() + 0x23CF4, &nop, 4);
        }
        // SoundDMA create (0x2B2D7C) passes r4=0x1B2 as the DynamicArea
        // handler. That literal sits on an error-number word; SoftLoad treats
        // it as a code address and ends up executing SWI junk at ~0x8AC
        // (NoSuchSWI &642073 → DefaultErrorHandler). Use handler=0 (none).
        if (softload_.size() > 0x2B2E6C) {
            uint32_t da_handler = 0;
            uint32_t lit = 0;
            memcpy(&lit, softload_.data() + 0x2B2E68, 4);
            if (lit == 0x1B2u)
                memcpy(softload_.data() + 0x2B2E68, &da_handler, 4);
        }
        // FileSwitch claim-list search at 0x03898C58 can spin forever when
        // pw+0x3C is a circular/corrupt chain (no 0x101 terminator, target
        // never found). The BNE back to the load has no SWI, so host hooks
        // cannot break it. Force the "not found" exit.
        if (softload_.size() > 0x98C70) {
            uint32_t insn = 0;
            memcpy(&insn, softload_.data() + 0x98C6C, 4);
            if (insn == 0x1AFFFFF9u) { // BNE 03898C58
                uint32_t b_exit = 0xEA000001u; // B 03898C78
                memcpy(softload_.data() + 0x98C6C, &b_exit, 4);
            }
        }
        // Same class of spin at 0x03898CE8 (keyed claim-list walk).
        if (softload_.size() > 0x98D04) {
            uint32_t insn = 0;
            memcpy(&insn, softload_.data() + 0x98D00, 4);
            if (insn == 0x1AFFFFF8u) { // BNE 03898CE8
                uint32_t b_exit = 0xEA000003u; // B 03898D14
                memcpy(softload_.data() + 0x98D00, &b_exit, 4);
            }
        }
        // FileSwitch "drain claim list" wait at 0x03898D38 never finishes on
        // A15: pw+0x3C keeps receiving corrupt heads (0, 0x27, 8001F023) and
        // FSControl reason 0x27 re-enters forever. Force selected/empty and
        // return so SoftLoad can continue toward *StartSuper.
        if (softload_.size() > 0x98D48) {
            uint32_t insn = 0;
            memcpy(&insn, softload_.data() + 0x98D38, 4);
            if (insn == 0xE59C203Cu) { // LDR r2,[r12,#0x3C]
                uint32_t patch[] = {
                    0xE3A02C41u, // MOV r2, #0x101
                    0xE58C203Cu, // STR r2, [r12, #0x3C]
                    0xE28DD004u, // ADD sp, #4
                    0xE8BD8005u, // LDMFD sp!, {r0,r2,pc}
                };
                memcpy(softload_.data() + 0x98D38, patch, sizeof(patch));
            }
        }
        // SoftLoad runs BootMenu Absolute when present; that waits forever for
        // a key. Divert the OS_CLI of BootMenu into SoftLoad's *StartSuper
        // entry (0x0380E8FC) — OS_CLI "StartSuper" falls through to File and
        // fails ("File 'StartSuper' not found").
        if (softload_.size() > 0xD16C) {
            uint32_t insn = 0;
            memcpy(&insn, softload_.data() + 0xD164, 4);
            if (insn == 0xE28F0024u) { // ADR r0, BootMenu path
                // BL 0380E8FC from 0380D164: imm=(0xE8FC-(0xD164+8))/4=0x5E4
                uint32_t bl_ss = 0xEB0005E4u;
                uint32_t nop = 0xE1A00000u;
                memcpy(softload_.data() + 0xD164, &bl_ss, 4);
                memcpy(softload_.data() + 0xD168, &nop, 4); // was XOS_CLI
            }
        }
        // Guard CMOS SelectFS fall-through: never clear FS with R1=0.
        // SelectFS itself is forced from the host on the first live
        // OS_FSControl after AddFS (arm.cpp) — by FS number (name lookup
        // returns NoSuchSWI this early).
        if (softload_.size() > 0xCF94) {
            uint32_t patch[] = {
                0xE59F1008u, // LDR r1, [pc, #8]
                0xE3A0000Eu, // MOV r0, #14
                0xEF020029u, // XOS_FSControl
                0xEA000001u, // B 0xCF94
                0x038A6058u, // "ResourceFS\0"
            };
            memcpy(softload_.data() + 0xCF7C, patch, sizeof(patch));
        }
        // Run$Path default is "Resources:$.Library.,%.," — the "%." expands
        // via the current FS and loops when that FS is ResourceFS itself.
        // Drop the "%." component (pad with spaces to keep the CR in place).
        if (softload_.size() > 0x975D5) {
            const char *oldp = "Resources:$.Library.,%.,";
            const char *newp = "Resources:$.Library.    "; // same length
            size_t off = 0x975BD;
            if (memcmp(softload_.data() + off, oldp, 24) == 0)
                memcpy(softload_.data() + off, newp, 24);
        }
        // MessageTrans colon-scan at 0x21DCE4 loops forever when handed a
        // bare token like "NoSelFS" (no ':'). SoftLoad then burns billions of
        // instructions in MessageTrans. Branch to a cave that also exits on NUL.
        if (softload_.size() > 0x224848) {
            // Cave at SoftLoad VA 0x03A24830 (zero padding after MessageTrans).
            uint32_t cave[] = {
                0xE3500000u, // CMP r0, #0
                0x0AFFE52Du, // BEQ 0x03A1DCF0 (fall through original)
                0xE358003Au, // CMP r0, #':'
                0xE4D38001u, // LDRB r0, [r3], #1
                0x1AFFFFFAu, // BNE cave
                0xEAFFE529u, // B 0x03A1DCF0
            };
            memcpy(softload_.data() + 0x224830, cave, sizeof(cave));
            uint32_t b_cave = 0xEA001AD1u; // B 0x03A24830 from 0x03A1DCE4
            memcpy(softload_.data() + 0x21DCE4, &b_cave, 4);
        }
        // CallVector ADD pc,r3,r4 at 0x03802FD8: log (r3,r4,dest) to 0x7F0 and
        // skip destinations whose target word looks like data (module headers).
        if (softload_.size() > 0x224880) {
            uint32_t cave2[] = {
                0xE92D1001u, // STMFD sp!,{r0,r12}
                0xE3A00E7Fu, // MOV r0,#0x7F0
                0xE5803000u, // STR r3,[r0]
                0xE5804004u, // STR r4,[r0,#4]
                0xE083C004u, // ADD r12,r3,r4
                0xE580C008u, // STR r12,[r0,#8]
                0xE59C0000u, // LDR r0,[r12]
                0xE3500801u, // CMP r0,#0x10000
                0xE8BD1001u, // LDMFD sp!,{r0,r12}
                0x31A0F00Eu, // MOVLO pc,lr
                0xE083F004u, // ADD pc,r3,r4
            };
            memcpy(softload_.data() + 0x224850, cave2, sizeof(cave2));
            int32_t imm =
                (int32_t)(0x03A24850u - (0x03802FD8u + 8u)) >> 2;
            uint32_t b = 0xEA000000u | ((uint32_t)imm & 0x00FFFFFFu);
            memcpy(softload_.data() + 0x2FD8, &b, 4);
        }
        // Undef handler (0x49D4C): BEQ to FPA bounce at 0x4B430 when the
        // faulting insn has bit27 clear. Without FPA context that path LDM's
        // PC=0 and loops on the vector poison. Redirect to SoftLoad's
        // "disable FPA / recover" path at 0x4B02C instead.
        if (softload_.size() > 0x49D50) {
            uint32_t b_4b02c = 0xEA0004B6u; // B 0x4B02C from 0x49D4C
            memcpy(softload_.data() + 0x49D4C, &b_4b02c, 4);
        }
        // Low RAM covers the 16 MB ROM decode window: vectors, SoftLoad
        // workspace at 0x480, stacks live in a9_mid_ above that.
        rom_.assign(kRomWindow, 0);
        // Install relocated vectors at physical 0 (LDR pc,[pc,#0x38] pool).
        memcpy(rom_.data(), softload_.data(), 0x80);
        a9_mid_.assign(kA9SoftLoadBase - kRomWindow, 0);
        a9_sys_.assign(kA9SysSize, 0);
        // IDEFS bus-status register: bit1 must read as set or SoftLoad raises
        // IDE BUS FAULT and never selects a filing system.
        a9_ide_.assign(kA9IdeSize, 0);
        a9_ide_[kA9IdeStat - kA9IdeBase] = 0x02;
        // EtherX MAC: non-zero period at +0x3C so init takes the counter-wait
        // path instead of the infinite "not ready" spin at 0x03D9983C.
        a9_ether_.assign(kA9EtherSize, 0);
        a9_ether_timer_ = 0;
        {
            uint32_t period = 0x01000000u;
            memcpy(a9_ether_.data() + 0x3C, &period, 4);
        }
        // EtherX wait at VA 0x03D99800: return immediately (no NIC hardware).
        if (softload_.size() > 0x599804) {
            uint32_t mov_pc_lr = 0xE1A0F00Eu;
            memcpy(softload_.data() + 0x599800, &mov_pc_lr, 4);
        }
        // SoftLoad screen-addr at 0x03817160: LDM Ymax/stride from VDU often
        // sees Ymax≈7 under A15. Replace with SWI &55AAB (host forces
        // 640×480) before any JIT block is compiled from this page.
        if (softload_.size() > 0x17164) {
            uint32_t old = 0;
            memcpy(&old, softload_.data() + 0x17160, 4);
            if (old == 0xE8970180u) { // LDM r7,{r7,r8}
                uint32_t swi = 0xEF055AABu;
                memcpy(softload_.data() + 0x17160, &swi, 4);
            }
        }
        // SoftLoad SpriteOp PlotSprite: after XOS_ReadModeVariable, SoftLoad
        // CMP r9,#4 / BCS graphics-path. Under A15 r9 often stays <4 even
        // when host stubs return 1279 (XSWI / mode-0 path), then ADD pc
        // raises NotGraphics. Force the graphics branch; NOP the two
        // NotGraphics ADD-pc sites.
        if (softload_.size() > 0x195ECu) {
            uint32_t nop = 0xE1A00000u;
            // 038195C8: CMP r9,#4; BCS 19578 → B 19578
            uint32_t b_gfx = 0xEAFFFFEAu; // B 0x03819578 from 0x038195C8
            memcpy(softload_.data() + 0x195C8, &b_gfx, 4);
            memcpy(softload_.data() + 0x195CC, &nop, 4); // was BCS
            // 03819510: ADDCC pc,r10,r11 ASR#8 (NotGraphics if +0xA4<4)
            uint32_t addcc = 0;
            memcpy(&addcc, softload_.data() + 0x19510, 4);
            if (addcc == 0x308AF44Bu)
                memcpy(softload_.data() + 0x19510, &nop, 4);
            // 038195E8: ADDEQ pc,r10,r11 ASR#8 (NotGraphics alternate)
            uint32_t addeq = 0;
            memcpy(&addeq, softload_.data() + 0x195E8, 4);
            if (addeq == 0x008AF44Bu)
                memcpy(softload_.data() + 0x195E8, &nop, 4);
            // SoftLoad PlotSprite 03819EB8: LDR/TST [r12,#0x94] bit0 →
            // NotGraphics. Force B to plot continuation at 03819EE4.
            uint32_t tst94 = 0;
            memcpy(&tst94, softload_.data() + 0x19EBC, 4);
            if (tst94 == 0xE3100001u) { // TST r0,#1
                uint32_t b_plot = 0xEA000008u; // B 0x03819EE4 from 0x03819EBC
                memcpy(softload_.data() + 0x19EBC, &b_plot, 4);
                memcpy(softload_.data() + 0x19EC0, &nop, 4); // was BEQ
            }
            // SoftLoad PlotSprite 03819EF0: TST mask-bit → SNoMask nested
            // SpriteOp then return with no pixels (desk259). Force the
            // no-mask blit path at 03819F1C.
            uint32_t tst_mask = 0;
            memcpy(&tst_mask, softload_.data() + 0x19EF0, 4);
            if (tst_mask == 0xE31E0010u) { // TST lr,#0x10
                // From 19EF0: B 19F1C → imm = (0x19F1C-(0x19EF0+8))/4 = 9
                uint32_t b_nomask = 0xEA000009u;
                memcpy(softload_.data() + 0x19EF0, &b_nomask, 4);
                memcpy(softload_.data() + 0x19EF4, &nop, 4); // was BEQ
            }
            // SoftLoad PlotSprite 03819F28: BVS skips ReadPalette+blit when
            // setup BL returns V (desk260: Plot returns, only OS_Plot borders).
            uint32_t bvs = 0;
            memcpy(&bvs, softload_.data() + 0x19F28, 4);
            if (bvs == 0x6A000047u) // BVS 0x0381A04C
                memcpy(softload_.data() + 0x19F28, &nop, 4);
            // SoftLoad plot setup 0381ADBC: MOVLT r6,#0 zeros [ws+#0x2AC] when
            // bpp<8, then SoftLoad BEQ-skips the pixel loop (desk261 reached
            // ReadPalette but painted nothing). Keep the height delta.
            uint32_t movlt = 0;
            memcpy(&movlt, softload_.data() + 0x1ADBC, 4);
            if (movlt == 0xB3A06000u) // MOVLT r6,#0
                memcpy(softload_.data() + 0x1ADBC, &nop, 4);
            fprintf(stderr,
                    "  SoftLoad patch NotGraphics: [195C8]=%08X [19510]=%08X "
                    "[195E8]=%08X [19EBC]=%08X [19EF0]=%08X [19F28]=%08X "
                    "[1ADBC]=%08X size=%zu\n",
                    b_gfx,
                    *(uint32_t *)(softload_.data() + 0x19510),
                    *(uint32_t *)(softload_.data() + 0x195E8),
                    *(uint32_t *)(softload_.data() + 0x19EBC),
                    *(uint32_t *)(softload_.data() + 0x19EF0),
                    *(uint32_t *)(softload_.data() + 0x19F28),
                    *(uint32_t *)(softload_.data() + 0x1ADBC),
                    softload_.size());
        }
        // Bootloader-style free-page list for the SoftLoad allocator (EA5C):
        // first free phys page + (page_count << 4). Matches Pre8's hardcoded
        // free window at 0x08800000 / index 0x22.
        {
            const uint32_t kFreePhys  = 0x08800000u;
            const uint32_t kFreePages = 0x7800u; // 120 MiB
            auto put32 = [&](uint32_t off, uint32_t v) {
                memcpy(rom_.data() + off, &v, 4);
            };
            put32(0x1C0, kFreePhys);
            put32(0x1C4, kFreePages << 4);
            put32(0x1C8, 0);
            put32(0x1CC, 0);
            // SoftLoad ScanKeys polls F81 for Portable feature bits before
            // PostInit has run (and PostInit is never reached while that poll
            // spins). Seed the same 0x31 mask PostInit would write.
            rom_[0xF81] = 0x31;
            // SoftLoad ScanKeys: bit 6 of workspace 0x104 means Escape
            // (injects 0x1B). Leave it clear; Portable_Idle success is enough
            // to exit the key-scan busy-wait.
            rom_[0x104] = 0;
        }
        // SoftLoad's L1 builder (0x0380F508 → TTBR at F740) only runs after
        // the A9 MMIO probe path. On A15 that path is skipped, so FA00
        // enables the MMU at FB6C with TTBR0 still 0. Pre-build a short-
        // descriptor identity L1 past the ScreenStart=0 framebuffer
        // (kSoftLoadIdentityL1 = 0x80000); CP15 installs it via
        // set_ttbr_fixup() when SCTLR.M rises (do not patch SoftLoad text).
        {
            const uint32_t kL1Phys = kSoftLoadIdentityL1;
            const uint32_t kSec = 0x00000C0Eu; // section, AP=11, C+B, domain 0
            for (uint32_t i = 0; i < 4096u; i++) {
                uint32_t desc = (i << 20) | kSec;
                memcpy(rom_.data() + kL1Phys + i * 4u, &desc, 4);
            }
            // C31xxxxx is backed by a9_highrom_ (SoftLoad mirror / ExtROM);
            // identity L1 already maps VA→PA C31, which linear() serves.
        }
        // SoftLoad high-ROM execute mirror at 0xC3100000. Separate from the
        // 0x038xxxxx image so module-header data reads stay correct while
        // CallVector hits through C310 can be given MOV pc,lr landing pads.
        // Writes dropped (ROM) so ExtROM clears cannot erase those pads.
        a9_highrom_ = softload_;
        if (a9_highrom_.size() > 0x6C100) {
            // DiagnosticDump header fields are data; CallVector has landed on
            // +0x10. Plant MOV pc,lr on data-like words in the high-ROM mirror
            // only — softload_ at 0x038 keeps real header values for parsers.
            uint32_t mov_pc_lr = 0xE1A0F00Eu;
            for (uint32_t off = 0x6C000u; off < 0x6C100u; off += 4) {
                uint32_t w = 0;
                memcpy(&w, a9_highrom_.data() + off, 4);
                if (w < 0x10000u)
                    memcpy(a9_highrom_.data() + off, &mov_pc_lr, 4);
            }
        }
        // SoftLoad Adjust32 paints at ScreenStart=0 (low phys RAM, 8bpp), not
        // CoreV5TEGfx. Present a default 640×480 8bpp mode for dumps/viewer.
        commit_mode(640, 480, 640, "softload");
        fb_on_ = true;
        fb_off_ = 0;
        return true;
    }

    // CoreV7 / ordinary ROM: decode at physical 0 and at the link alias.
    softload_.clear();
    a9_mid_.clear();
    a9_sys_.clear();
    a9_ide_.clear();
    a9_ether_.clear();
    a9_highrom_.clear();
    softload_boot_ = false;
    rom_.assign(round_up(image, kPageSize), 0);
    memcpy(rom_.data(), raw.data(), image);
    return true;
}

// Returns a host pointer for the linear regions, or nullptr for the device page
// and unmapped space. `bytes` is checked so an access straddling the end of a
// region is treated as unmapped rather than reading adjacent host memory.
uint8_t *Machine::linear(uint32_t a, uint32_t bytes, bool write, bool mark_fb)
{
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Resolve ordinary DRAM before checking the A9 aliases and devices.
    // SoftLoad configurations retain their original decode priority.
    size_t dram;
    if (!softload_boot_ && dram_offset(a, bytes, &dram)) return ram_.data() + dram;
    // SoftLoad boot: physical 0 is writable low RAM (vectors + workspace).
    // The SoftLoad image itself is only decoded at kA9SoftLoadBase.
    // Ordinary ROMs keep a read-only rom_ image at physical 0 / link alias.
    if (softload_boot_) {
        if (a < kRomWindow && (size_t)a + bytes <= rom_.size())
            return &rom_[a];
        if (a >= kRomAlias && a - kRomAlias < kRomWindow &&
            (size_t)(a - kRomAlias) + bytes <= rom_.size())
            return &rom_[a - kRomAlias];
    } else {
        uint32_t rom_off = 0xFFFFFFFFu;
        if (a < kRomWindow)                                     rom_off = a;
        else if (a >= kRomAlias && a - kRomAlias < kRomWindow)   rom_off = a - kRomAlias;
        if (rom_off != 0xFFFFFFFFu) {
            if (write) return nullptr;
            if ((size_t) rom_off + bytes <= rom_.size()) return &rom_[rom_off];
            return nullptr;
        }
    }
    // A9 mid-RAM between the 16 MB ROM decode and SoftLoad (SVC stacks, etc.).
    if (!a9_mid_.empty() && a >= kRomWindow && a < kA9SoftLoadBase) {
        uint32_t off = a - kRomWindow;
        if ((size_t) off + bytes <= a9_mid_.size()) return &a9_mid_[off];
        return nullptr;
    }
    // A9home SoftLoad arena (image text / absolute SoftLoad pointers).
    if (!softload_.empty() && a >= kA9SoftLoadBase && a < kA9LowEnd) {
        uint32_t off = a - kA9SoftLoadBase;
        if ((size_t) off + bytes <= softload_.size()) return &softload_[off];
        return nullptr;
    }
    // SoftLoad high-ROM execute mirror (CallVector / trampoline base).
    if (!a9_highrom_.empty() && a >= kA9HighRomBase &&
        a - kA9HighRomBase + bytes <= a9_highrom_.size()) {
        if (write) return nullptr; // ROM: keep MOV pc,lr pads
        return &a9_highrom_[a - kA9HighRomBase];
    }
    // SoftLoad post-image DRAM: Pre8 CAM/L2PT at 0x08402000 and free pages
    // from 0x08800000. Without this window those stores vanish and the
    // free-list walk at 0x0380EA5C spins forever on an empty 0x1C0 chain.
    if (softload_boot_ && a >= kA9LowEnd &&
        a - kA9LowEnd + bytes <= ram_.size()) {
        return &ram_[a - kA9LowEnd];
    }
    if (softload_boot_ && a >= kRamBase && uint64_t(a - kRamBase) + bytes <= ram_.size()) {
        return &ram_[a - kRamBase];
    }
    // A9home S3C2440 SDRAM alias (same bytes as kRamBase). SoftLoad-only:
    // with 2 GB of CoreV7 DRAM the alias 0x30000000..0xB0000000 swallows the
    // framestore (0x90000000), HAL (0x94000000) and KGX (0x95000000), so
    // VideoSetMode writes vanish into RAM and the display stays 0x0 / off.
    if (softload_boot_ && a < kFbBase &&
        a >= kA9RamBase && a - kA9RamBase + bytes <= ram_.size()) {
        return &ram_[a - kA9RamBase];
    }
    // A9 system/RTC controller (a9_ReadTime polls kA9RtcData after doorbell).
    if (!a9_sys_.empty() && a >= kA9SysBase &&
        a - kA9SysBase + bytes <= a9_sys_.size()) {
        return &a9_sys_[a - kA9SysBase];
    }
    // A9 IDE host adapter status (IDEFS bus-ready handshake).
    if (!a9_ide_.empty() && a >= kA9IdeBase &&
        a - kA9IdeBase + bytes <= a9_ide_.size()) {
        return &a9_ide_[a - kA9IdeBase];
    }
    // A9 EtherX MAC (period / free-running counter). Timer is handled in
    // read32 so each poll of +0x40 advances.
    if (!a9_ether_.empty() && a >= kA9EtherBase &&
        a - kA9EtherBase + bytes <= a9_ether_.size() &&
        (a - kA9EtherBase) != 0x40u) {
        return &a9_ether_[a - kA9EtherBase];
    }
    if (a >= kFbBase && a - kFbBase + bytes <= fb_.size()) {
        sync_graphics();
        // Bring-up: one-shot log of the first framestore write, to tell "the
        // kernel mapped and drew to the framestore" from "it never got there".
        static bool fb_first_write = false;
        if (write && !fb_first_write) {
            fb_first_write = true;
            fprintf(stderr, "  FB  first framestore WRITE at phys %08X\n", a);
        }
        if (write && mark_fb) mark_fb_dirty(a - kFbBase, bytes);
        return &fb_[a - kFbBase];
    }
    // SoftLoad VIDC screen bank (&FD000000), bounded so &FFFFF000 VIDC regs
    // are not treated as framebuffer.
    if (softload_boot_ && a >= kSoftLoadScreen &&
        a - kSoftLoadScreen + bytes <= kSoftLoadScreenAliasBytes &&
        a - kSoftLoadScreen + bytes <= fb_.size()) {
        static bool soft_fb_first = false;
        if (write && !soft_fb_first) {
            soft_fb_first = true;
            fprintf(stderr,
                    "  FB  first SoftLoad VIDC-bank WRITE at phys %08X\n", a);
        }
        if (write && mark_fb) mark_fb_dirty(a - kSoftLoadScreen, bytes);
        return &fb_[a - kSoftLoadScreen];
    }
    return nullptr;
}

void Machine::softload_fb_fill(uint32_t off, uint32_t len, uint8_t v)
{
    if (!fb_on_ || fb_.empty() || off >= fb_.size())
        return;
    uint32_t n = len;
    if (off + (uint64_t)n > fb_.size())
        n = (uint32_t)(fb_.size() - off);
    std::memset(fb_.data() + off, v, n);
    mark_fb_dirty(off, n);
}

void Machine::softload_fb_poke(uint32_t off, uint8_t v)
{
    if (!fb_on_ || off >= fb_.size())
        return;
    fb_[off] = v;
    mark_fb_dirty(off, 1);
}

void Machine::sync_softload_screen()
{
    if (!softload_boot_ || !fb_on_) return;
    const uint32_t w = fb_w_ ? fb_w_ : 640u;
    const uint32_t h = fb_h_ ? fb_h_ : 480u;
    const uint32_t stride = fb_stride_ ? fb_stride_ : w;
    const uint32_t bytes = stride * h;
    if (bytes == 0 || bytes > kFbSize) return;
    // When Desktop Redraw diverted the full ScreenStart window into fb_ (and/or
    // SoftLoad also painted the VIDC bank alias), do not clobber fb_ with the
    // sparse phys-0 splash copy.
    if (softload_screen_guard_bytes_ >= bytes) {
        mark_fb_dirty(0, bytes);
        fb_dirty_full_ = true;
        return;
    }
    const uint32_t skip = softload_screen_guard_bytes_;
    for (uint32_t i = skip; i < bytes; i += 4) {
        uint32_t v = 0;
        if (const uint8_t *p = linear(i, 4, false, false))
            memcpy(&v, p, 4);
        memcpy(fb_.data() + i, &v, 4);
    }
    mark_fb_dirty(0, bytes);
    fb_dirty_full_ = true;
}

void Machine::softload_fixup_sprite_names(uint32_t area)
{
    // SoftLoad SelectSprite compares size-prefixed sprite names as raw 12-byte
    // words against a NUL-padded normalised key. Space-padding names here made
    // ptr_default miss (0x20 vs 0x00 in the last name word). Leave names alone.
    (void)area;
}

// CoreV5TEGraphics card register block. Word offsets per the v1 contract
// (docs/CoreV5TEGraphics-Interface.md). Only the display registers are modelled
// for now; pointer/blit read back as their latched value and are otherwise
// inert. Reads of unknown offsets return 0.
// Copyright (c) RISC OS Technologies 2026. All rights reserved.
static const bool trace_gfx = getenv("CoreV5TE_GFXTRACE")!=nullptr;

#if defined(__APPLE__) || defined(_WIN32)
// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// Up to three workers per emulator thread. A cold request wakes one but
// completes locally. An idle worker parks after a short burst. No row
// pointers remain in use when BLIT_GO returns.
class alignas(128) StripWorker {
    enum State { Sleeping, Waking, Ready, Copying, Stop };
    std::atomic<State> state{Sleeping};
#ifdef _WIN32
    HANDLE wake=CreateEventW(nullptr,FALSE,FALSE,nullptr);
    void notify() { SetEvent(wake); }
    void await_signal() { WaitForSingleObject(wake,INFINITE); }
    void release() { CloseHandle(wake); }
#else
    dispatch_semaphore_t wake=dispatch_semaphore_create(0);
    void notify() { dispatch_semaphore_signal(wake); }
    void await_signal() { dispatch_semaphore_wait(wake,DISPATCH_TIME_FOREVER); }
    void release() { dispatch_release(wake); }
#endif
    struct Strip {
        uint8_t *dst;
        const uint8_t *src;
        size_t stride, bytes, rows;
        size_t period, height;
        bool reverse, horizontal;
        // Copyright (c) RISC OS Technologies 2026. All rights reserved.
        void rows_between(size_t start,size_t stop) const {
            for(size_t r=start;r<stop;++r) {
                // Each caller owns these rows. Hint only an in-range cache
                // line of the next independent read and write. No access
                // past the last row, including a shortened overlap group.
#if defined(__aarch64__)
                if (r+1 < stop && bytes >= 512) {
                    const auto off=(r+1)*stride;
                    for(size_t i=0;i<bytes;i+=128) {
                        __builtin_prefetch(src+off+i,0,3);
                        __builtin_prefetch(dst+off+i,1,3);
                    }
                }
#endif
                memcpy(dst+r*stride,src+r*stride,bytes);
            }
        }
        void run() const {
            // Copyright (c) RISC OS Technologies 2026. All rights reserved.
            // A vertical shift of d rows only creates dependencies between
            // indices with the same remainder modulo d. Keep each such
            // chain on one thread and read each source row before it can be overwritten.
            if(period) {
                size_t start=reverse ? ((height-1)/period)*period : 0;
                for(;;) {
                    const size_t stop=start+std::min(rows,height-start);
                    rows_between(start,stop);
                    if(reverse) {
                        if(!start)break;
                        start-=period;
                    } else {
                        start+=period;
                        if(start>=height)break;
                    }
                }
                return;
            }
            if(horizontal) {
                for(size_t r=0;r<rows;++r) memmove(dst+r*stride,src+r*stride,bytes);
                return;
            }
            if(stride==bytes) memcpy(dst,src,rows*bytes);
            else rows_between(0,rows);
        }
    } job{};
    std::thread worker;
    void service() {
        // Copyright (c) RISC OS Technologies 2026. All rights reserved.
        // The interactive emulator thread waits for these copies before
        // it can resume guest execution or release the framebuffer lock.
#ifdef __APPLE__
        if(!getenv("A15_DEFAULT_STRIP_QOS"))
            pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE,0);
#endif
        using namespace std::chrono;
        for(;;) {
            await_signal();
            State expected=Waking;
            if(!state.compare_exchange_strong(expected,Ready))return;
            auto until=steady_clock::now()+microseconds(60);
            for(;;) {
                for(unsigned i=0;i<128 && state.load(std::memory_order_relaxed)==Ready;++i) {}
                const auto current=state.load(std::memory_order_acquire);
                if(current==Copying) {
                    job.run();
                    state.store(Ready,std::memory_order_release);
                    until=steady_clock::now()+microseconds(60);
                } else if(current==Stop)return;
                else if(steady_clock::now()>=until) {
                    expected=Ready;
                    if(state.compare_exchange_strong(expected,Sleeping))break;
                }
            }
        }
    }
public:
    StripWorker() {
        if(wake)try { worker=std::thread([this]{service();}); }
        catch(const std::system_error&) {}
    }
    ~StripWorker() {
        if(worker.joinable()) {
            state.store(Stop);
            notify();
            worker.join();
        }
        if(wake)release();
    }
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    bool submit(uint8_t *dst,const uint8_t *src,size_t stride,size_t bytes,size_t rows,
                       size_t period,size_t height,bool reverse,bool horizontal) {
        if(!worker.joinable())return false;
        State expected=state.load(std::memory_order_acquire);
        if(expected==Sleeping && state.compare_exchange_strong(expected,Waking)) {
            notify();
            return false;
        }
        if(expected!=Ready)return false;
        job={dst,src,stride,bytes,rows,period,height,reverse,horizontal};
        return state.compare_exchange_strong(expected,Copying);
    }
    void join() {
        for(unsigned i=0;state.load(std::memory_order_acquire)==Copying;++i)
            if(i>=4096)std::this_thread::yield();
    }
    static void local(uint8_t *dst,const uint8_t *src,size_t stride,size_t bytes,size_t rows,
                       size_t period,size_t height,bool reverse,bool horizontal) {
        Strip{dst,src,stride,bytes,rows,period,height,reverse,horizontal}.run();
    }
};
static bool copy_strips(uint8_t *dst,const uint8_t *src,size_t stride,size_t bytes,size_t rows,
                       size_t period,size_t height,bool reverse,bool horizontal) {
    static const unsigned limit=[]{
        const char *e=getenv("A15_STRIPS");
        if(e && e[0]>='2' && e[0]<='4' && !e[1])return unsigned(e[0]-'0');
        const unsigned cores=std::thread::hardware_concurrency();
        return cores>=6 ? 4u : 2u;
    }();
    // Assign independent groups of rows from the bottom up.
    // Any unavailable worker leaves its rows and all
    // remaining rows to the caller. Join every submitted strip before
    // marking damage or releasing the graphics lock.
    static thread_local StripWorker primary;
    const unsigned count=std::min<size_t>(rows,limit);
    size_t left=rows;
    StripWorker *running[3];
    unsigned active=0;
    for(unsigned i=1;i<count;++i) {
        StripWorker *next=&primary;
        if(i==2){static thread_local StripWorker second;next=&second;}
        if(i==3){static thread_local StripWorker third;next=&third;}
        const size_t cut=rows*(count-i)/count;
        if(!next->submit(dst+cut*stride,src+cut*stride,stride,bytes,left-cut,
                         period,height-cut,reverse,horizontal))break;
        running[active++]=next;
        left=cut;
    }
    if(!active)return false;
    StripWorker::local(dst,src,stride,bytes,left,period,height,reverse,horizontal);
    for(unsigned i=0;i<active;++i)running[i]->join();
    static const bool trace=getenv("A15_TRACE_RECT")!=nullptr;
    if(trace) {
        static thread_local unsigned n=0;
        if((++n&4095)==1)fprintf(stderr,"GraphicsV copy %zux%zu bytes threads=%u\n",bytes,height,active+1);
    }
    if(trace && (period || horizontal)) {
        static thread_local unsigned moves=0;
        if((++moves&1023)==1)fprintf(stderr,"Parallel overlap sample %zu x %zu step=%zu threads=%u\n",bytes,height,period,active+1);
    }
    return true;
}
#endif

// GraphicsV_Render CopyRectangle, performed host-side.
//
// The guest driver converts GraphicsV's bottom-left, inclusive rectangles to
// top-left, exclusive sizes before programming these registers. Source and
// destination overlap routinely - dragging a window over itself, scrolling a
// pane - so each row is moved with memmove, and the row order is chosen so an
// overlapping vertical move does not overwrite rows it has yet to read.
void Machine::blit_copy_rect()
{
    if (!fb_on_) return;
    const uint32_t bpp = fb_bpp();
    if (bpp != 8 && bpp != 16 && bpp != 32) return;   // only packed formats
    const uint32_t bypp   = bpp / 8;
    const uint32_t stride = fb_stride();
    const uint32_t fw = fb_width(), fh = fb_height();

    uint64_t w = blit_w_, h = blit_h_;
    if (w == 0 || h == 0 || w > fw || h > fh) return;

    int64_t sx = (int32_t) blit_src_x_, dx = (int32_t) blit_dst_x_;
    int64_t sy = (int32_t) blit_src_y_, dy = (int32_t) blit_dst_y_;

    // Reject anything not wholly on-screen rather than clipping: a partly
    // out-of-range rectangle means we misunderstood the request, and silently
    // blitting part of it would corrupt the display in a way that is very hard
    // to trace back to here.
    if (sx < 0 || dx < 0 || sy < 0 || dy < 0) return;
    if ((uint64_t) sx + w > fw || (uint64_t) dx + w > fw) return;
    if ((uint64_t) sy + h > fh || (uint64_t) dy + h > fh) return;

    const uint32_t base = fb_offset();
    const size_t   span = (size_t) w * bypp;
    if (fb_.empty()) return;
    uint8_t* fbp = fb_.data();
    const size_t fbsz = fb_.size();

    // Final guard against the real buffer extent.
    {
        size_t last_src = base + (size_t)(sy + (int64_t) h - 1) * stride + (size_t)(sx + (int64_t) w) * bypp;
        size_t last_dst = base + (size_t)(dy + (int64_t) h - 1) * stride + (size_t)(dx + (int64_t) w) * bypp;
        if (last_src > fbsz || last_dst > fbsz) return;
    }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Keep the Metal upload from observing a partially copied region.
    std::lock_guard<std::recursive_mutex> lock(graphics_mutex_);
    // Overlapping full-width scrolls use a single memmove. For partial
    // rectangles retain row order and horizontal overlap semantics.
    const size_t src=base+size_t(sy)*stride+size_t(sx)*bypp;
    const size_t dst=base+size_t(dy)*stride+size_t(dx)*bypp;
#if defined(__APPLE__) || defined(_WIN32)
    static const bool parallel=!getenv("A15_SERIAL_RECT");
    const bool separate=sx+int64_t(w)<=dx || dx+int64_t(w)<=sx ||
                        sy+int64_t(h)<=dy || dy+int64_t(h)<=sy;
    static const bool overlap=!getenv("A15_SERIAL_OVERLAP");
    const size_t step=separate ? 0 : size_t(dy>sy ? dy-sy : sy-dy);
    // Keep contiguous scrolling on the native memmove path. With short
    // vertical steps the per-group work is too small to amortize sharing.
    const size_t min_step=span<=2048 ? 32 : 80;
    const bool eligible=stride>=size_t(fw)*bypp &&
        (separate || (overlap && span<=4096 &&
          ((step>=min_step && span<stride) || (step==0 && sx!=dx))));
    const bool copied=parallel && eligible && span*h>=262144 && h>=2 &&
                      copy_strips(fbp+dst,fbp+src,stride,span,step?step:h,step,h,dy>sy,!separate && !step);
#else
    constexpr bool copied=false;
#endif
    if (!copied && stride==span) {
        memmove(fbp+dst,fbp+src,span*h);
    } else if (!copied && dy>sy) {
        for (size_t r=h;r--;) memmove(fbp+dst+r*stride,fbp+src+r*stride,span);
    } else if (!copied) {
        for (size_t r=0;r<h;++r) memmove(fbp+dst+r*stride,fbp+src+r*stride,span);
    }
    if (trace_gfx) {
        static long n = 0;
        if (++n <= 20)
            fprintf(stderr, "  BLIT copy %llux%llu (%lld,%lld)->(%lld,%lld)\n",
                    (unsigned long long) w, (unsigned long long) h,
                    (long long) sx, (long long) sy, (long long) dx, (long long) dy);
    }
    // The clipped coordinates already give exact dirty spans. Avoid
    // two divisions per row. Only the byte range includes the display offset.
    if (fb_dirty_row_lo_.size()>=fh && fb_dirty_row_hi_.size()>=fh) {
        const uint32_t x0=uint32_t(dx)*bypp, x1=x0+uint32_t(span);
        fb_dirty_lo_=std::min(fb_dirty_lo_,uint32_t(dst));
        fb_dirty_hi_=std::max(fb_dirty_hi_,uint32_t(dst+(h-1)*stride+span));
        for (size_t y=dy;y<size_t(dy)+h;++y) {
            fb_dirty_row_lo_[y]=std::min(fb_dirty_row_lo_[y],x0);
            fb_dirty_row_hi_[y]=std::max(fb_dirty_row_hi_[y],x1);
        }
    } else {
        for (size_t r=0;r<h;++r) mark_fb_dirty(uint32_t(dst+r*stride),uint32_t(span));
    }
}

// FillRectangle uses X, Y, width and height in the first four latches, all in
// the card's top-left coordinate system. Its eight ORA/EOR pairs are applied
// to successive rows: (destination | ORA) ^ EOR. That is the native RISC OS
// ECF operation, so hatching and inversion work as well as plain colours.
void Machine::blit_fill_rect()
{
    if (!fb_on_) return;
    const uint32_t bpp = fb_bpp();
    if (bpp != 8 && bpp != 16 && bpp != 32) return;
    const uint32_t bypp = bpp / 8, stride = fb_stride();
    const uint32_t fw = fb_width(), fh = fb_height();
    const int64_t left = (int32_t)blit_src_x_, top = (int32_t)blit_src_y_;
    const uint64_t width = blit_dst_x_, height = blit_dst_y_;
    if (left < 0 || top < 0 || width == 0 || height == 0) return;
    if ((uint64_t)left + width > fw || (uint64_t)top + height > fh) return;
    const uint32_t base = fb_offset();
    // Keep the extent calculation unsigned and wide all the way through.  A
    // guest-controlled size must not wrap before it is compared with VRAM.
    const uint64_t row_end = (uint64_t)top + height;
    const uint64_t col_end = (uint64_t)left + width;
    const uint64_t end = (uint64_t)base + (row_end - 1u) * stride + col_end * bypp;
    if (end > (uint64_t)fb_.size()) return;

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Specialise pixel size once per rectangle. Fixed-size memcpy keeps
    // unaligned framebuffer starts valid and allows vector loads and stores.
    auto fill=[&](auto pixel) {
        using Pixel=decltype(pixel);
        auto *dst=fb_.data()+base+size_t(top)*stride+size_t(left)*sizeof(Pixel);
        for (size_t row=0;row<height;++row) {
            const Pixel mask=Pixel(fill_ora_[row&7]), flip=Pixel(fill_eor_[row&7]);
            auto *line=dst+row*stride;
            if(mask==Pixel(~0u)) {
                // A solid row is independent of the previous contents.
                const Pixel value=Pixel(mask^flip);
                for(size_t i=0;i<width;++i)
                    memcpy(line+i*sizeof(Pixel),&value,sizeof(Pixel));
            } else {
                for(size_t i=0;i<width;++i) {
                    Pixel value;
                    memcpy(&value,line+i*sizeof(Pixel),sizeof(Pixel));
                    value=Pixel((value|mask)^flip);
                    memcpy(line+i*sizeof(Pixel),&value,sizeof(Pixel));
                }
            }
        }
    };
    if(bypp==4)fill(uint32_t{});
    else if(bypp==2)fill(uint16_t{});
    else fill(uint8_t{});
    if (trace_gfx) {
        static long n = 0;
        if (++n <= 20)
            fprintf(stderr, "  BLIT fill %llux%llu at (%lld,%lld) ora=%08X eor=%08X\n",
                    (unsigned long long)width, (unsigned long long)height,
                    (long long)left, (long long)top, fill_ora_[0], fill_eor_[0]);
    }
    // Mark only the destination span per row, instead of an entire framebuffer
    // stripe, so window/icon repaints do not force 8 MB uploads.
    const size_t row_len = (size_t)width * bypp;
    for (uint64_t row = 0; row < height; ++row) {
        size_t off = base + (size_t)(top + (int64_t)row) * stride +
                     (size_t)left * bypp;
        if (off >= kFbSize) break;
        mark_fb_dirty((uint32_t)off,
                      (uint32_t)std::min<uint64_t>(row_len, kFbSize - off));
    }
}

uint32_t Machine::corev5tegfx_read(uint32_t off)
{
    if (trace_gfx) { static int n=0; if(++n<=8) fprintf(stderr,"  CoreV5TEGfx read  off=0x%02X\n", off&0xfff); }
    switch (off & 0xffc) {
    case 0x00: return 0x4B474658u;              // ID  "KGFX"
    case 0x04: return 0x00010004u;              // VERSION 1.4
    case 0x08: return kFbSize;                   // VRAM_SIZE (64MB)
    case 0x0C: return kFbBase;                   // FB_PHYS
    case 0x10: return corev5tegfx_ctrl_;                 // CTRL
    case 0x14: return corev5tegfx_status_;               // STATUS
    case 0x18: return corev5tegfx_width_;
    case 0x1C: return corev5tegfx_height_;
    case 0x20: return corev5tegfx_stride_;
    case 0x24: return corev5tegfx_format_;
    case 0x4C: return fb_off_;                    // FB_OFFSET
    // 2D blitter
    case 0x50: return blit_src_x_;
    case 0x54: return blit_src_y_;
    case 0x58: return blit_dst_x_;
    case 0x5C: return blit_dst_y_;
    case 0x60: return blit_w_;
    case 0x64: return blit_h_;
    case 0x68: return 0;   // BLIT_GO: always reads 0 - blits complete synchronously
    }
    return 0;
}

void Machine::corev5tegfx_write(uint32_t off, uint32_t v)
{
    if (trace_gfx) {
        // Pointer motion updates several registers per host event. Keep enough
        // early traffic to diagnose driver bring-up without turning a moving
        // mouse into megabytes of terminal output; blit operations log their
        // own complete rectangle below.
        static long n = 0;
        if (++n <= 128)
            fprintf(stderr,"  CoreV5TEGfx WRITE off=0x%02X val=0x%08X\n", off&0xfff, v);
    }
    switch (off & 0xffc) {
    case 0x10:                                    // CTRL: b0 ENABLE
        corev5tegfx_ctrl_ = v;
        if (v & 1u) {
            // Commit the latched geometry through the same gate the HAL uses.
            // This path used to take the latches unchecked, which made the
            // card the one way nonsense geometry could reach the renderer
            // without a word in the log.
            if (commit_mode(corev5tegfx_width_, corev5tegfx_height_,
                            corev5tegfx_stride_, "corev5tegfx"))
                fb_on_ = true;
        } else {
            fb_on_ = false;
            fprintf(stderr, "corev5tegfx: display disabled\n");
        }
        return;
    case 0x14: corev5tegfx_status_ &= ~v; return;         // STATUS: W1C
    case 0x18: corev5tegfx_width_  = v; return;
    case 0x1C: corev5tegfx_height_ = v; return;
    case 0x20: corev5tegfx_stride_ = v; return;
    case 0x24: corev5tegfx_format_ = v; return;
    // 2D blitter: latch the rectangle, then BLIT_GO performs it host-side.
    case 0x50: blit_src_x_ = v; return;
    case 0x54: blit_src_y_ = v; return;
    case 0x58: blit_dst_x_ = v; return;
    case 0x5C: blit_dst_y_ = v; return;
    case 0x60: blit_w_     = v; return;
    case 0x64: blit_h_     = v; return;
    case 0x68:
        if (v & 1u) blit_copy_rect();      // b0: CopyRectangle
        else if (v & 2u) blit_fill_rect(); // b1: FillRectangle
        return;
    case 0x28: ptr_ctrl_   = v; return;           // hardware pointer
    case 0x2C: ptr_x_      = (int32_t) v; return;
    case 0x30: ptr_y_      = (int32_t) v; return;
    case 0x34: ptr_shape_  = v; return;
    case 0x38: ptr_width_  = v; return;
    case 0x3C: ptr_height_ = v; return;
    case 0x40: ptr_pal_[1] = v; return;
    case 0x44: ptr_pal_[2] = v; return;
    case 0x48: ptr_pal_[3] = v; return;
    case 0x4C: fb_off_ = v; fb_dirty_full_ = true; return; // FB_OFFSET
    }
    if (off >= 0x6C && off <= 0xA8) {
        const uint32_t i = (off - 0x6C) / 8;
        if (((off - 0x6C) & 4) == 0) fill_ora_[i] = v;
        else                         fill_eor_[i] = v;
        return;
    }
}

// Overlay the 2bpp CoreV5TEGfx hardware pointer onto an already-rendered RGB888
// frame. The shape lives at a guest PHYSICAL address (ptr_shape_): 8 bytes per
// row, LSB-first within each byte, value 0 = transparent, 1-3 index PTR_PAL.
// ptr_x_/ptr_y_ are in pixels.
void Machine::composite_pointer(std::vector<uint8_t> &rgb, uint32_t w, uint32_t h)
{
    composite_pointer(rgb, w, h, 3, 0, 1, 2);
}

void Machine::composite_pointer(std::vector<uint8_t> &rgb, uint32_t w, uint32_t h,
                                int dst_bpp, int r_off, int g_off, int b_off)
{
    if (!(ptr_ctrl_ & 1u) || ptr_shape_ == 0 || ptr_height_ == 0) return;
    // 32 rows is the hard limit, not a guess: the kernel allocates six shape
    // buffers of &100 bytes each (vdudriver:184) at 8 bytes per row, and its
    // own software plotter clamps the height the same way (vdupointer:794).
    // A taller shape would read into the NEXT shape's buffer.
    uint32_t rows   = ptr_height_ > 32 ? 32 : ptr_height_;
    uint32_t vis_px = ptr_width_ * 4; if (vis_px > 32) vis_px = 32;
    for (uint32_t cy = 0; cy < rows; cy++) {
        int sy = ptr_y_ + (int) cy;
        if (sy < 0 || sy >= (int) h) continue;
        for (uint32_t cx = 0; cx < vis_px; cx++) {
            int sx = ptr_x_ + (int) cx;
            if (sx < 0 || sx >= (int) w) continue;
            const uint8_t *b = host_ptr(ptr_shape_ + (uint32_t) cy * 8 + (cx >> 2));
            if (!b) continue;
            unsigned val = (*b >> ((cx & 3) * 2)) & 3;
            if (val == 0) continue;              // transparent
            uint32_t pal = ptr_pal_[val];
            uint8_t *d = rgb.data() + ((size_t) sy * w + sx) * (size_t) dst_bpp;
            d[r_off] = (uint8_t)(pal & 0xff);
            d[g_off] = (uint8_t)((pal >> 8) & 0xff);
            d[b_off] = (uint8_t)((pal >> 16) & 0xff);
        }
    }
}

bool Machine::pointer_rgba(std::vector<uint8_t> &rgba, uint32_t &w, uint32_t &h,
                           int32_t &x, int32_t &y)
{
    if (!pointer_visible()) return false;
    w = ptr_width_ * 4u;
    if (w > 32) w = 32;
    h = ptr_height_ > 32 ? 32 : ptr_height_;
    if (w == 0 || h == 0) return false;
    x = ptr_x_; y = ptr_y_;
    rgba.assign((size_t) w * h * 4, 0);
    for (uint32_t row = 0; row < h; ++row) {
        for (uint32_t col = 0; col < w; ++col) {
            const uint8_t *b = host_ptr(ptr_shape_ + row * 8u + (col >> 2));
            if (!b) continue;
            unsigned val = (*b >> ((col & 3) * 2)) & 3;
            if (val == 0) continue;
            uint32_t pal = ptr_pal_[val];
            uint8_t *d = rgba.data() + ((size_t) row * w + col) * 4;
            d[0] = (uint8_t) (pal & 0xff);         // R
            d[1] = (uint8_t) ((pal >> 8) & 0xff);  // G
            d[2] = (uint8_t) ((pal >> 16) & 0xff); // B
            d[3] = 0xff;
        }
    }
    return true;
}

uint32_t Machine::read32(uint32_t a, Access *)
{
    if (!a9_ether_.empty() && a == kA9EtherBase + 0x40u)
        return ++a9_ether_timer_;
    if (const uint8_t *p = linear(a, 4, false)) { uint32_t v; memcpy(&v, p, 4); return v; }
    if (a >= kHalPagePhys && a < kHalPagePhys + kHalPageSize) return hal_.read(a - kHalPagePhys);
    if (a >= kKgxRegsPhys && a < kKgxRegsPhys + kKgxRegsSize) return corev5tegfx_read(a - kKgxRegsPhys);
    if (a >= kNetRegsPhys && a < kNetRegsPhys + kNetRegsSize) return nic_.read(a - kNetRegsPhys);
    return 0;
}

uint16_t Machine::read16(uint32_t a, Access *)
{
    if (const uint8_t *p = linear(a, 2, false)) { uint16_t v; memcpy(&v, p, 2); return v; }
    return 0;   // device page is word-only
}

uint8_t Machine::read8(uint32_t a, Access *)
{
    if (const uint8_t *p = linear(a, 1, false)) return *p;
    return 0;   // device page is word-only
}

// Bring-up watchpoint: set CoreV5TE_WATCH to a physical address to log writes.
static uint32_t g_watch = getenv("CoreV5TE_WATCH") ? (uint32_t) strtoul(getenv("CoreV5TE_WATCH"), nullptr, 0) : 0;

// SoftLoad a9_ReadTime doorbells kA9RtcDoor then polls seven words at
// kA9RtcData (LDM {r0-r3,r5-r7}). Word0 must become non-zero. Fields are
// stored one significant byte per word (see a9_SetTime STRB,+4); the decode
// path tolerates small integers.
void Machine::a9_rtc_complete_read()
{
    uint8_t *p = linear(kA9RtcData, 28, true, false);
    if (!p) return;
    // centis, secs, mins, hours, day, month, year — non-zero placeholders.
    const uint32_t fields[7] = {1, 0x30, 0x15, 0x12, 0x07, 0x09, 0x26};
    memcpy(p, fields, sizeof fields);
}

void Machine::write32(uint32_t a, uint32_t v, Access *)
{
    if((a>=kKgxRegsPhys && a<kKgxRegsPhys+kKgxRegsSize) ||
       (a>=kHalPagePhys && a<kHalPagePhys+kHalPageSize))sync_graphics();
    if (g_watch && a == g_watch) fprintf(stderr, "  ** WATCH: write %08X <- %08X\n", a, v);
    if (softload_boot_ && softload_screen_guard_ && fb_on_ && a < softload_screen_guard_bytes_) {
        // SoftLoad VDU workspace @0x1000 must hit real RAM, not fb_.
        if (!softload_vdu_ws_hit(a, 4)) {
            const uint32_t scr = (fb_h_ ? fb_h_ : 480u) * (fb_stride_ ? fb_stride_ : 640u);
            if (a < scr) {
                if (softload_ibar_fb_hit(a, 4))
                    return; // keep host Core V1 iconbar chrome
                const uint32_t n = (a + 4u <= scr) ? 4u : (scr - a);
                memcpy(fb_.data() + a, &v, n);
                mark_fb_dirty(a, n);
            }
            return; // keep SoftLoad exception vectors intact
        }
    }
    if (uint8_t *p = linear(a, 4, true)) {
        memcpy(p, &v, 4);
        if ((a & 3u) + 4 > 4) jit_note_write(a + 3);
        jit_note_write(a);
        if (softload_boot_ && fb_on_) {
            const uint32_t scr = (fb_h_ ? fb_h_ : 480u) * (fb_stride_ ? fb_stride_ : 640u);
            if (a < scr && !softload_ibar_fb_hit(a, 4)) {
                const uint32_t n = (a + 4u <= scr) ? 4u : (scr - a);
                memcpy(fb_.data() + a, &v, n);
                mark_fb_dirty(a, n);
            }
        }
        if (softload_boot_ && a == kA9RtcDoor && (v & 0xffu) == 1u)
            a9_rtc_complete_read();
        return;
    }
    if (a >= kHalPagePhys && a < kHalPagePhys + kHalPageSize) hal_.write(a - kHalPagePhys, v);
    else if (a >= kKgxRegsPhys && a < kKgxRegsPhys + kKgxRegsSize) corev5tegfx_write(a - kKgxRegsPhys, v);
    else if (a >= kNetRegsPhys && a < kNetRegsPhys + kNetRegsSize) nic_.write(a - kNetRegsPhys, v);
}

void Machine::write16(uint32_t a, uint16_t v, Access *)
{
    if (softload_boot_ && softload_screen_guard_ && fb_on_ && a < softload_screen_guard_bytes_) {
        if (!softload_vdu_ws_hit(a, 2)) {
            const uint32_t scr = (fb_h_ ? fb_h_ : 480u) * (fb_stride_ ? fb_stride_ : 640u);
            if (a < scr) {
                if (softload_ibar_fb_hit(a, 2))
                    return;
                const uint32_t n = (a + 2u <= scr) ? 2u : (scr - a);
                memcpy(fb_.data() + a, &v, n);
                mark_fb_dirty(a, n);
            }
            return;
        }
    }
    if (uint8_t *p = linear(a, 2, true)) {
        memcpy(p, &v, 2);
        if ((a & 3u) + 2 > 4) jit_note_write(a + 1);
        jit_note_write(a);
        if (softload_boot_ && fb_on_) {
            const uint32_t scr = (fb_h_ ? fb_h_ : 480u) * (fb_stride_ ? fb_stride_ : 640u);
            if (a < scr && !softload_ibar_fb_hit(a, 2)) {
                const uint32_t n = (a + 2u <= scr) ? 2u : (scr - a);
                memcpy(fb_.data() + a, &v, n);
                mark_fb_dirty(a, n);
            }
        }
        if (softload_boot_ && a == kA9RtcDoor && (v & 0xffu) == 1u)
            a9_rtc_complete_read();
    }
}

void Machine::write8(uint32_t a, uint8_t v, Access *)
{
    if (softload_boot_ && softload_screen_guard_ && fb_on_ && a < softload_screen_guard_bytes_) {
        if (!softload_vdu_ws_hit(a, 1)) {
            const uint32_t scr = (fb_h_ ? fb_h_ : 480u) * (fb_stride_ ? fb_stride_ : 640u);
            if (a < scr) {
                if (softload_ibar_fb_hit(a, 1))
                    return;
                fb_[a] = v;
                mark_fb_dirty(a, 1);
            }
            return;
        }
    }
    if (uint8_t *p = linear(a, 1, true)) {
        // IDEFS toggles bit0 on the status byte; keep bit1 (bus ready) set so
        // the post-reset poll succeeds.
        if (softload_boot_ && a == kA9IdeStat)
            v = (uint8_t)((v & ~0x02u) | 0x02u);
        *p = v;
        jit_note_write(a);
        if (softload_boot_ && fb_on_) {
            const uint32_t scr = (fb_h_ ? fb_h_ : 480u) * (fb_stride_ ? fb_stride_ : 640u);
            if (a < scr && !softload_ibar_fb_hit(a, 1)) {
                fb_[a] = v;
                mark_fb_dirty(a, 1);
            }
        }
        if (softload_boot_ && a == kA9RtcDoor && v == 1u)
            a9_rtc_complete_read();
    }
}

// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// The accelerator supplies a clipped rectangle in physical byte coordinates.
// Project it onto display rows once. Keep scalar tracking when the image
// uses a different pitch, wraps rows or spans the display boundary.
void Machine::mark_fb_rect(uint32_t phys, uint32_t pitch, uint32_t bytes, uint32_t rows)
{
    if (!rows || !bytes || !pitch || phys < kFbBase) return;
    const uint32_t offset = phys - kFbBase;
    const uint64_t end = uint64_t(offset) + uint64_t(rows-1)*pitch + bytes;
    if (end > kFbSize) return;
    static const bool fast = !getenv("A15_SCALAR_DIRTY");
    if (fast && offset >= fb_off_ && pitch == fb_stride_ && fb_bpp_ == 32) {
        const uint32_t visible = offset - fb_off_;
        const uint32_t y = visible / pitch, x = visible - y*pitch;
        const uint32_t limit = y + rows;
        if (x+bytes <= fb_w_*4 && x+bytes <= pitch && limit <= fb_h_ &&
            limit <= fb_dirty_row_lo_.size() && limit <= fb_dirty_row_hi_.size()) {
            fb_dirty_lo_ = std::min(fb_dirty_lo_, offset);
            fb_dirty_hi_ = std::max(fb_dirty_hi_, uint32_t(end));
            auto *lo = fb_dirty_row_lo_.data();
            auto *hi = fb_dirty_row_hi_.data();
            for (uint32_t i=y; i<limit; ++i) {
                lo[i] = std::min(lo[i], x);
                hi[i] = std::max(hi[i], x+bytes);
            }
            return;
        }
    }
    for (uint32_t i=0; i<rows; ++i) jit_mark_fb_write(phys+i*pitch, bytes);
}

void Machine::jit_mark_fb_write(uint32_t phys, uint32_t bytes)
{
    if (bytes == 0 || phys < kFbBase) return;
    uint64_t end = (uint64_t) phys + bytes;
    if (phys > kFbBase + kFbSize - 1) return;
    if (end <= kFbBase || end > kFbBase + kFbSize) return;
    mark_fb_dirty(phys - kFbBase, bytes);
}

const uint8_t *Machine::host_ptr(uint32_t phys)
{
    // Only hand out a pointer if the WHOLE containing page is inside the region:
    // the CPU caches this and reads up to the end of the page from it.
    uint32_t page = phys & ~(kPageSize - 1);
    if (const uint8_t *p = linear(page, kPageSize, false)) return p + (phys - page);
    return nullptr;
}

uint8_t *Machine::host_ptr_mut(uint32_t phys)
{
    // Force SoftLoad RTC doorbell through write8 so a9_rtc_complete_read runs.
    if (softload_boot_ && phys == kA9RtcDoor) return nullptr;
    // IDE status: preserve bus-ready bit via write8.
    if (softload_boot_ && phys == kA9IdeStat) return nullptr;
    // Desktop Redraw paints ScreenStart=0; keep vector page off the JIT
    // fast-path so write8 can divert pixels into fb_ only. SoftLoad VDU
    // workspace @0x1000 must stay on the RAM fast-path.
    if (softload_boot_ && softload_screen_guard_ && phys < softload_screen_guard_bytes_ &&
        !softload_vdu_ws_hit(phys, 1))
        return nullptr;
    uint32_t page = phys & ~(kPageSize - 1);
    if (!linear(page, kPageSize, true, false)) return nullptr;
    return linear(phys, 1, false);
}

void Machine::jit_mark_code_page(uint32_t phys)
{
    size_t off = 0;
    if (!ram_offset(phys, 1, &off)) return;            // ROM / non-RAM
    size_t page = off / kPageSize;
    if (page >= code_pages_.size()) return;
    auto &slot = code_pages_[page];
    if (!slot) {
        fetched_pages_.push_back(static_cast<uint32_t>(page));
        slot = static_cast<uint32_t>(fetched_pages_.size());
        if (slot > code_words_.size()) code_words_.emplace_back();
        else code_words_[slot - 1].reset();
    }
    code_words_[slot - 1].set((off & 4095) >> 2);
}

void Machine::jit_reset_code_pages()
{
    for (auto page : fetched_pages_) code_pages_[page] = 0;
    fetched_pages_.clear();
    dirty_pages_.clear();
    dirty_overflow_ = false;
    jit_dirty_ = false;
}

} // namespace corev5te

namespace corev5te {

// ---------------------------------------------------------------------------
void Machine::NetHost::set_irq(bool asserted)
{
    if (asserted) m->hal_.raise(HAL_IRQ_NET);
    else          m->hal_.lower(HAL_IRQ_NET);
}

} // namespace corev5te
