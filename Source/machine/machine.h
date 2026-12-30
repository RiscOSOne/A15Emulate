// SPDX-License-Identifier: CDDL-1.0
// Copyright (c) 2026 Martin Eastwood
// Part of IyonixVM. See LICENSE and PROVENANCE.md for provenance rules.
//
// The Iyonix-class machine: the physical bus the CPU sees.
//
// This is deliberately small. A Risc PC emulator's bus is large because it has
// to model IOMD, VIDC20, a podule bus, a keyboard controller and a mouse. This
// machine has RAM, a ROM, a framestore and one 4 KB device page, because the
// ROM we boot uses our own HAL and asks for nothing else.
//
//   0x00000000  ROM        the reset vector. The image is LINKED for
//                          0xFC000000, but at reset the MMU is off and the ROM
//                          is at physical zero, so HAL_CoreV5TE computes the delta
//                          and relocates its own early references. Physical 0
//                          must therefore be executable ROM.
//   0x10000000  DRAM       one flat window, no bank aliasing; up to 0x50000000
//                          (1.25 GB) before it would reach the framestore
//   0x90000000  framestore 32bpp XRGB, 64 MB
//   0x94000000  HAL page   4 KB, word access only
//   0x95000000  CoreV5TEGfx regs   4 KB, word-only MMIO (graphics card)
//
// The device windows sit ABOVE the DRAM window (they used to sit at
// 0x40000000/0x50000000, which capped RAM at 768 MB - 1 GB DRAM now runs to
// 0x50000000 and would have collided). linear() checks DRAM first, so RAM must
// never be sized past kFbBase; the constructor asserts that.
//
// Anything else reads 0 and swallows writes. It does NOT abort: MMU page-table
// walks call read32 without an Access* (mmu.cpp), so a bus that aborted on
// unmapped physical addresses could fault inside a walk with nowhere to report
// it. Returning 0 makes an unmapped descriptor read as "invalid", which is
// what the MMU already handles.

#pragma once
#include <algorithm>
#include <bitset>
#include <cstdlib>
#include <memory>
#include <new>
#include <atomic>
#include <mutex>
#include <functional>

#include <cstdint>
#include <string>
#include <vector>

#include "../core/bus/bus.h"
#include "../hal/hal_page.h"
#include "../net/nic.h"

namespace corev5te {

class Machine : public Bus {
public:
    static constexpr uint32_t kRomBase   = 0x00000000u;
    static constexpr uint32_t kRomWindow = 0x01000000u;   // 16 MB aperture
    // The ROM is ALSO decoded at its link address. The image is linked for
    // 0xFC000000 and its vector table holds absolute link-space addresses: the
    // word at +0x20 is 0xFC000040, and the reset vector at +0x00 is
    // "LDR pc,[pc,#0x18]" which loads it. That jump happens with the MMU still
    // off, before any position-independent code has run, so if 0xFC000000 does
    // not decode the CPU lands in unmapped space and marches through zeros.
    //
    // The HAL itself is happy either way - its second instruction is
    // "SUB r10, pc, #0x4C", which yields whatever base it is actually running
    // at - but it never gets the chance unless the jump lands somewhere real.
    // Aliasing the ROM at both addresses is also what real hardware does; the
    // Iyonix puts its ROM at 0xA0000000 with the reset vector reaching it.
    static constexpr uint32_t kRomAlias  = 0xFC000000u;
    static constexpr uint32_t kRamBase   = 0x10000000u;
    // A9home (S3C2440) SDRAM window. The Adjust32 4.42 Pre8 ROM probes and
    // uses DRAM here; the same host backing store as kRamBase is aliased so
    // CoreV7 and A9home ROMs can share one RAM allocation.
    static constexpr uint32_t kA9RamBase = 0x30000000u;
    // A9home SoftLoad image base. Pre8 is linked with absolute pointers into
    // 0x038xxxxx (e.g. a9_Init at 0x03824914). Real SoftLoad copies flash into
    // SDRAM here before the kernel runs from that copy; we populate the same
    // window from the ROM image at load time so those jumps land on real code.
    static constexpr uint32_t kA9SoftLoadBase = 0x03800000u;
    // SoftLoad high-ROM window. Exception trampolines and CallVector use
    // 0xC3100000 as a SoftLoad image base. Separate RO mirror so we can
    // plant execute-only fixes without disturbing module headers at 0x038.
    static constexpr uint32_t kA9HighRomBase = 0xC3100000u;
    // End of SoftLoad image / start of post-SoftLoad DRAM. Pre8 hardcodes
    // CAM/L2PT at 0x08402000 and free pages from 0x08800000 — those must
    // decode as RAM with the MMU still off.
    static constexpr uint32_t kA9LowEnd = 0x04000000u;
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // SPDX-License-Identifier: CDDL-1.0
    // Keep the primary bank fixed for existing firmware. On the 4 GiB
    // board the ROM apertures and device windows are reserved. Pack only
    // ordinary RAM into the backing vector, in HAL declaration order.
    static constexpr size_t kBoard4G = size_t(4096) << 20;
    static constexpr uint32_t kPrimary = 0x80000000u;
    static constexpr uint32_t kUpperBase = 0x96000000u;
    static constexpr uint32_t kUpper = kRomAlias - kUpperBase;
    static constexpr uint32_t kLowerBase = kRomWindow;
    static constexpr uint32_t kLower = kRamBase - kLowerBase;
    static constexpr uint32_t kOriginalBanks = kPrimary + kUpper + kLower;
    static constexpr uint32_t kAfterHal = 0x94100000u, kAfterNic = 0x95200000u;
    static constexpr uint32_t kHigh = kRomAlias + kRomWindow;
    static constexpr uint32_t kUsable4G = kOriginalBanks + HalPage::after_hal +
                                          HalPage::after_nic + HalPage::high_ram;
    static_assert(kAfterHal + HalPage::after_hal == 0x95000000u &&
                  kAfterNic + HalPage::after_nic == kUpperBase &&
                  kHigh + HalPage::high_ram == 0xfff00000u);
    static constexpr uint32_t kFbBase    = 0x90000000u;
    static constexpr uint32_t kFbSize    = 64u << 20;

    // CoreV5TEGraphics (CoreV5TEGfx) card register block - a fixed MMIO window the
    // GraphicsV driver module (CoreV5TEGfx) probes for the "KGFX" magic and
    // programs to drive the framestore at kFbBase. This is the graphics-card
    // display path (the architecture the Iyonix uses via its PCI video card),
    // replacing the HAL_Video* path. Contract: docs/CoreV5TEGraphics-Interface.md.
    static constexpr uint32_t kKgxRegsPhys = 0x95000000u;
    static constexpr uint32_t kKgxRegsSize = 0x1000u;

    // CoreV5TENet register block - the paravirtual NIC, next window along from
    // the graphics card. Contract: Source/net/nic.h.
    static constexpr uint32_t kNetRegsPhys = net::Nic::kRegsPhys;   // 0x95100000
    static constexpr uint32_t kNetRegsSize = net::Nic::kRegsSize;

    // A9home system/RTC window (a9_ReadTime / a9_SetTime). SoftLoad builds
    // the base as MOV #0xC0000000; ADD #0x00F00000 → 0xC0F00000, then
    // doorbells +0x40 and polls +0x70 (seen in r14 at the a9_ReadTime hang).
    static constexpr uint32_t kA9SysBase = 0xC0F00000u;
    static constexpr uint32_t kA9SysSize = 0x1000u;
    static constexpr uint32_t kA9RtcDoor = 0xC0F00040u;
    static constexpr uint32_t kA9RtcData = 0xC0F00070u;

    // A9home IDE host adapter status (IDEFS probes this before talking ATA).
    // SoftLoad IDEFS at 0x03A5BD58 reads/writes 0xC2000100: clear bit0, set
    // bit0, then polls bit1 as "bus ready". Without bit1 it raises
    // "IDE BUS FAULT" and FileSwitch is left with NoSelFS.
    static constexpr uint32_t kA9IdeBase = 0xC2000000u;
    static constexpr uint32_t kA9IdeSize = 0x1000u;
    static constexpr uint32_t kA9IdeStat = 0xC2000100u;

    // A9home EtherX MAC window (module builds 0xC0000000+0x00900000).
    // +0x3C = period; +0x40 = free-running counter. A zero period sends
    // EtherX into an infinite "not ready" spin at 0x03D9983C.
    static constexpr uint32_t kA9EtherBase = 0xC0900000u;
    static constexpr uint32_t kA9EtherSize = 0x1000u;

    // SoftLoad may also paint the classic VIDC bank at &FD000000. Alias a
    // bounded window onto the host framestore (not the whole high I/O space —
    // &FFFFF000 is VIDC regs and must not land in fb_).
    static constexpr uint32_t kSoftLoadScreen = 0xFD000000u;
    static constexpr uint32_t kSoftLoadScreenAliasBytes = 2u << 20; // 2 MB

    // SoftLoad Adjust32 reports ScreenStart=0 and paints 8bpp into low physical
    // RAM. Mirror that window into fb_ so --dump-fb / the viewer see it.
    void sync_softload_screen();
    void set_softload_screen_guard(bool on) override {
        softload_screen_guard_ = on;
        if (!on)
            softload_screen_guard_bytes_ = 0;
        else if (softload_screen_guard_bytes_ < 0x100u)
            softload_screen_guard_bytes_ = 0x100u; // do not shrink after expand
    }
    // Expand diverted ScreenStart window once SoftLoad starts plotting tiles
    // (soft vectors / low workspace above the vector pool get painted over).
    void set_softload_screen_guard_bytes(uint32_t n) override {
        if (softload_screen_guard_ && n > softload_screen_guard_bytes_)
            softload_screen_guard_bytes_ = n;
    }
    void softload_fb_fill(uint32_t off, uint32_t len, uint8_t v) override;
    void softload_fb_poke(uint32_t off, uint8_t v) override;
    // After host Core V1 chrome is painted, ignore SoftLoad ScreenStart writes
    // into the iconbar band so tile smudges cannot erase it.
    void softload_lock_iconbar_fb(bool on) override {
        softload_ibar_fb_lock_ = on;
    }
    void softload_trace_fb_writes(bool on) override {
        softload_fb_trace_ = on;
        softload_fb_trace_n_ = 0;
    }
    void softload_fixup_sprite_names(uint32_t area) override;

    explicit Machine(size_t ram_bytes);

    // Loads a ROM image and pads it to a whole page. NO PATCHING: we build the
    // ROM ourselves, so there is nothing to fix up at load time.
    // A9home SoftLoad images (RISC OS 4.42 Pre8) also populate the SoftLoad
    // arena and report softload_entry() so the CPU can reset into 0x03800000.
    bool load_rom(const std::string &path);

    // Non-zero when the loaded image is an A9home SoftLoad ROM: reset PC should
    // be this physical address (code is PC-relative to the SoftLoad base).
    uint32_t softload_entry() const { return softload_boot_ ? kA9SoftLoadBase : 0; }
    bool softload_boot() const override { return softload_boot_; }

    // Physical address of the pre-built identity L1 SoftLoad needs before its
    // first SCTLR.M write (page-table builder is skipped on A15). Pass to
    // CP15::set_ttbr_fixup() after reset.
    // Must sit ABOVE SoftLoad's 640×480 ScreenStart=0 framebuffer (0x4B000
    // bytes) — L1 at 0x40000 overlapped the screen and any full-desktop paint
    // smashed the page tables mid-Redraw.
    static constexpr uint32_t kSoftLoadIdentityL1 = 0x00080000u;
    uint32_t softload_ttbr_fixup() const {
        return softload_boot_ ? kSoftLoadIdentityL1 : 0;
    }

    // Bus.
    uint32_t read32(uint32_t a, Access* = nullptr) override;
    uint16_t read16(uint32_t a, Access* = nullptr) override;
    uint8_t  read8 (uint32_t a, Access* = nullptr) override;
    void write32(uint32_t a, uint32_t v, Access* = nullptr) override;
    void write16(uint32_t a, uint16_t v, Access* = nullptr) override;
    void write8 (uint32_t a, uint8_t  v, Access* = nullptr) override;

    const uint8_t* host_ptr(uint32_t phys) override;
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    uint8_t* host_ram_span(uint32_t pa, uint32_t bytes) override {
        size_t off;
        return !softload_boot_ && dram_offset(pa, bytes, &off) ? ram_.data() + off : nullptr;
    }
    uint8_t* host_ptr_mut(uint32_t phys) override;
    bool jit_full_ram_pages() const override {
        // All banks, alias boundaries and code tracking are page aligned.
        static_assert(((kRamBase|kPrimary|kUpperBase|kUpper|kLowerBase|kLower)&4095u)==0);
        return !softload_boot_ && (ram_.size() & 4095u)==0;
    }
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Called only after a successful read translation and host_ptr.
    // Both ordinary ROM windows use the same page-padded allocation.
    DirectRam jit_scalar_read(uint32_t pa) const override {
        if (!softload_boot_ && !(pa & 3)) {
            const uint32_t off = pa >= kRomAlias ? pa - kRomAlias : pa;
            if (off < kRomWindow && (off & ~4095u) + 4096u <= rom_.size())
                return DirectRam::Slice;
        }
        return jit_direct_ram(pa,false);
    }
    DirectRam jit_direct_ram(uint32_t pa, bool store) const override {
        size_t off;
        if (softload_boot_ || (pa & 3) || !dram_offset(pa, 4, &off)) return DirectRam::None;
        const auto slot = code_pages_[off >> 12];
        if (!store || !slot) return DirectRam::Slice;
        // Copyright (c) RISC OS Technologies 2026. All rights reserved.
        // The CPU revokes both write caches before fetching a new block.
        // One bitmap word covers 64 guest instructions in one MMU subpage.
        const auto &bits = code_words_[slot-1].region[(off & 4095) >> 8];
        static const bool regions = !std::getenv("A15_NO_RAM_REGIONS");
        if (regions && bits.none()) return DirectRam::Region;
        return bits[(off >> 2) & 63] ? DirectRam::None : DirectRam::Word;
    }
    void jit_mark_code_page(uint32_t phys) override;
    void jit_mark_fb_write(uint32_t phys, uint32_t bytes) override;
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    void mark_fb_rect(uint32_t phys, uint32_t pitch, uint32_t bytes, uint32_t rows);
    bool jit_code_pending() const override { return jit_dirty_; }
    bool jit_code_dirty_and_clear() override { bool d = jit_dirty_; jit_dirty_ = false; return d; }
    void jit_reset_code_pages() override;

    // Page-granular SMC. Hands over the dirty page list and clears it. Returns
    // false if more distinct pages went dirty than the list can hold, meaning
    // the JIT must fall back to a full flush - the cap exists so a guest that
    // scribbles over a large code region cannot make this list unbounded.
    bool jit_take_dirty_pages(std::vector<uint32_t> &out) override
    {
        bool complete = !dirty_overflow_;
        if (complete) out.assign(dirty_pages_.begin(), dirty_pages_.end());
        dirty_pages_.clear();
        dirty_overflow_ = false;
        jit_dirty_ = false;
        return complete;
    }
    void jit_unmark_code_page(uint32_t phys) override
    {
        size_t off = 0;
        if (!ram_offset(phys, 1, &off)) return;
        size_t page = off / 4096;
        if (page < code_pages_.size() && code_pages_[page])
            code_words_[code_pages_[page] - 1].reset();
    }

    void tick() { sync_graphics(); hal_.tick(); nic_.poll(); }
    bool irq_pending() const { return hal_.irq_pending(); }

    HalPage &hal() { return hal_; }
    net::Nic &nic() { return nic_; }

    // Guest input-FIFO poll count - a boot-progress signal the viewer uses to
    // time hands-off auto-typing (see HalPage::input_polls).
    uint64_t input_polls() const { return hal_.input_polls(); }

    size_t board_mb() const { return ram_.size() == kUsable4G ? 4096 : ram_.size() >> 20; }
    size_t ram_bytes() const { return ram_.size(); }
    size_t rom_bytes() const {
        return softload_boot_ ? (softload_.empty() ? 0 : softload_.size()) : rom_.size();
    }
    const std::vector<uint8_t> &framestore() const { const_cast<Machine*>(this)->sync_graphics(); return fb_; }

    // Framestore geometry, as committed through the HAL page.
    uint32_t fb_width()  const { return fb_w_; }
    uint32_t fb_height() const { return fb_h_; }
    uint32_t fb_stride() const { return fb_stride_; }
    uint32_t fb_offset() const { return fb_off_; }
    bool     fb_enabled() const { return fb_on_; }
    std::shared_ptr<void> &graphics_accel_state() { return graphics_accel_state_; }
    void reset_graphics_accel() {
        std::lock_guard<std::recursive_mutex> lock(graphics_mutex_);
        sync_graphics(); graphics_flush_={}; graphics_accel_state_.reset();
    }
    void sync_graphics() override {
        if(!graphics_pending_.load(std::memory_order_acquire))return;
        std::lock_guard<std::recursive_mutex> lock(graphics_mutex_);
        if(graphics_pending_.load(std::memory_order_relaxed)) {
            if(graphics_flush_)graphics_flush_(fb_.data());
            graphics_pending_.store(false,std::memory_order_release);
        }
    }
    bool volatile_host_pointer(uint32_t physical) const override {
        return physical>=kFbBase && uint64_t(physical)-kFbBase<kFbSize;
    }
    std::recursive_mutex &graphics_mutex() { return graphics_mutex_; }
    void set_graphics_flusher(std::function<void(uint8_t*)> flush) { graphics_flush_=std::move(flush); }
    void set_graphics_pending(bool pending) { graphics_pending_.store(pending,std::memory_order_release); }
    bool graphics_pending() const { return graphics_pending_.load(std::memory_order_acquire); }
    // Internal renderer access, while holding graphics_mutex(). CPU clients
    // use host_ptr/framestore instead, which synchronize pending GPU work.
    std::shared_ptr<uint8_t> graphics_frame_owner() { return {fb_owner_,fb_.data()}; }
    uint8_t *graphics_frame_data() { return fb_.data(); }
    uint32_t fb_bpp()    const { return fb_bpp_; }

    // Return and clear the byte range of the framestore written since the
    // previous host refresh.  A mode/display-start change reports the whole
    // store, because the visible window may have moved without pixel writes.
    bool take_fb_dirty(uint32_t &lo, uint32_t &hi)
    {
        if (fb_dirty_full_) {
            lo = 0; hi = kFbSize; fb_dirty_full_ = false;
            fb_dirty_lo_ = kFbSize; fb_dirty_hi_ = 0;
            return true;
        }
        if (fb_dirty_lo_ >= fb_dirty_hi_) return false;
        lo = fb_dirty_lo_; hi = fb_dirty_hi_;
        fb_dirty_lo_ = kFbSize; fb_dirty_hi_ = 0;
        return true;
    }
    struct FbDirtySpan { uint32_t y; uint32_t x0; uint32_t x1; };
    bool take_fb_dirty_rows(std::vector<FbDirtySpan> &spans);
    bool pointer_visible() const { return (ptr_ctrl_ & 1u) && ptr_shape_ && ptr_height_; }
    // Export the small hardware-pointer bitmap for the host compositor.  The
    // framebuffer itself can stay in the Metal raw32 path; this is at most
    // 32x32 RGBA bytes and therefore avoids a full-screen CPU conversion just
    // because the guest pointer is enabled.
    bool pointer_rgba(std::vector<uint8_t> &rgba, uint32_t &w, uint32_t &h,
                     int32_t &x, int32_t &y);

    // Composite the hardware pointer (2bpp CoreV5TEGfx overlay) onto an RGB888
    // buffer that already holds the framebuffer image (w*h*3, R,G,B order).
    // No-op if the pointer is disabled. Called once per rendered frame.
    void composite_pointer(std::vector<uint8_t> &rgb, uint32_t w, uint32_t h);
    // Same, but into an arbitrary pixel layout - `dst_bpp` bytes per pixel with
    // red, green and blue at the given byte offsets. Lets the viewer overlay
    // straight into the BGRA8 buffer it uploads to Metal. The pointer is at
    // most 32x32, so the extra indirection costs nothing measurable.
    void composite_pointer(std::vector<uint8_t> &dst, uint32_t w, uint32_t h,
                           int dst_bpp, int r_off, int g_off, int b_off);

private:
    // CoreV5TEGfx card register block access (word-only MMIO at kKgxRegsPhys). Writing
    // CTRL with ENABLE set latches WIDTH/HEIGHT/STRIDE into the framestore state.
    uint32_t corev5tegfx_read(uint32_t off);
    void     corev5tegfx_write(uint32_t off, uint32_t v);

    // SoftLoad a9_ReadTime: write 1 to kA9RtcDoor, then LDM from kA9RtcData
    // until word0 != 0. Fill a plausible centisecond/time block so the poll
    // completes (no real A9 RTC on this machine).
    void a9_rtc_complete_read();

    // A region is linear host memory if it is RAM, ROM or the framestore.
    // Returns nullptr for the device page and for unmapped space.
    uint8_t *linear(uint32_t a, uint32_t bytes, bool write, bool mark_fb = true);

    void mark_fb_dirty(uint32_t offset, uint32_t bytes)
    {
        if (bytes == 0 || offset >= kFbSize) return;
        uint64_t end = (uint64_t)offset + bytes;
        if (end > kFbSize) end = kFbSize;
        if (offset < fb_dirty_lo_) fb_dirty_lo_ = offset;
        if ((uint32_t)end > fb_dirty_hi_) fb_dirty_hi_ = (uint32_t)end;
        if (fb_w_ == 0 || fb_h_ == 0 || fb_stride_ == 0 || fb_bpp_ == 0) return;
        if (fb_dirty_row_lo_.empty() || fb_dirty_row_hi_.empty()) return;
        if (end <= offset) return;

        const uint32_t bypp = fb_bpp_ / 8u;
        if (bypp == 0) return;
        const uint32_t visible_row_bytes = fb_w_ * bypp;

        // Copyright (c) RISC OS Technologies 2026. All rights reserved.
        // Preserve absolute byte damage above. Row spans are relative to
        // the visible buffer, including writes crossing its first byte.
        if (end <= fb_off_) return;
        offset = offset > fb_off_ ? offset - fb_off_ : 0;
        end -= fb_off_;
        const uint32_t first_row = (uint32_t)(offset / fb_stride_);
        const uint32_t last_row = (uint32_t)((end - 1u) / fb_stride_);
        for (uint32_t y = first_row; y <= last_row && y < fb_h_; ++y) {
            const uint64_t row_base = (uint64_t) y * (uint64_t) fb_stride_;
            uint64_t row_lo = row_base;
            uint64_t row_hi = row_base + visible_row_bytes;
            if (row_lo < offset) row_lo = offset;
            if (row_hi > end) row_hi = end;
            if (row_hi <= row_lo) continue;
            const uint32_t x0 = (uint32_t)(row_lo - row_base);
            const uint32_t x1 = (uint32_t)(row_hi - row_base);
            if (fb_dirty_row_lo_[y] == kFbSize) fb_dirty_row_lo_[y] = x0;
            if (fb_dirty_row_lo_[y] > x0) fb_dirty_row_lo_[y] = x0;
            if (fb_dirty_row_hi_[y] < x1) fb_dirty_row_hi_[y] = x1;
        }
    }

    // The ONLY place fb_w_/fb_h_/fb_stride_/fb_bpp_ are allowed to change.
    // Both the HAL's mode hook and the CoreV5TEGfx CTRL register go through it,
    // so a mode can never be committed without being validated first, and every
    // commit names where it came from. Returns false (and changes nothing) if
    // the geometry is implausible. `who` appears in the log.
    bool commit_mode(uint32_t w, uint32_t h, uint32_t stride, const char *who);

    // Translate a physical address in SoftLoad post-image DRAM, CoreV7 DRAM,
    // or A9home SDRAM to a host offset. SoftLoad's CAM/free-page window at
    // kA9LowEnd is checked first so those physical addresses win.
    bool dram_offset(uint32_t pa, uint32_t bytes, size_t *off) const {
        const size_t relative = uint32_t(pa - kRamBase);
        if (relative + bytes <= kPrimary && relative + bytes <= ram_.size()) {
            *off = relative;
            return true;
        }
        if (ram_.size() <= kPrimary) return false;
        if (size_t(uint32_t(pa - kUpperBase)) + bytes <= kUpper) {
            *off = kPrimary + (pa - kUpperBase);
            return *off + bytes <= ram_.size();
        }
        if (size_t(uint32_t(pa - kLowerBase)) + bytes <= kLower) {
            *off = kPrimary + kUpper + (pa - kLowerBase);
            return *off + bytes <= ram_.size();
        }
        // Keep the old banks at their original host offsets. The additional
        // banks stop before device registers and the top vector section.
        if (ram_.size() == kUsable4G) {
            if (size_t(pa-kAfterHal)+bytes <= HalPage::after_hal)
                *off = kOriginalBanks + (pa-kAfterHal);
            else if (size_t(pa-kAfterNic)+bytes <= HalPage::after_nic)
                *off = kOriginalBanks + HalPage::after_hal + (pa-kAfterNic);
            else if (size_t(pa-kHigh)+bytes <= HalPage::high_ram)
                *off = kOriginalBanks + HalPage::after_hal + HalPage::after_nic + (pa-kHigh);
            else return false;
            return true;
        }
        return false;
    }

    bool ram_offset(uint32_t a, uint32_t bytes, size_t *off) const
    {
        if (!softload_boot_) return dram_offset(a, bytes, off);
        if (softload_boot_ && a >= kA9LowEnd &&
            (size_t)(a - kA9LowEnd) + bytes <= ram_.size()) {
            *off = a - kA9LowEnd;
            return true;
        }
        if (a >= kRamBase && (size_t)(a - kRamBase) + bytes <= ram_.size()) {
            *off = a - kRamBase;
            return true;
        }
        if (softload_boot_ && a < kFbBase &&
            a >= kA9RamBase && (size_t)(a - kA9RamBase) + bytes <= ram_.size()) {
            *off = a - kA9RamBase;
            return true;
        }
        return false;
    }

    // A write landed somewhere. If it hit a RAM page the JIT has compiled from,
    // any block translated from that page may now be stale, so report dirty and
    // let the JIT flush. Framestore writes are tracked separately as display
    // dirty ranges, never as executable pages, so screen traffic cannot flush
    // the JIT block cache.
    void jit_note_write_range(uint32_t a, uint32_t bytes) override
    {
        if (!bytes) return;
        if (a >= kFbBase && (uint64_t)a - kFbBase + bytes <= kFbSize) {
            mark_fb_dirty(a - kFbBase, bytes);
            return;
        }
        // Copyright (c) RISC OS Technologies 2026. All rights reserved.
        // HostFS can report an entire contiguous RAM transfer. Walk the
        // code map once, inspecting words only on pages containing code.
        // Leave bank crossings, aliases and SoftLoad on the exact path.
        size_t off;
        if (!softload_boot_ && dram_offset(a, bytes, &off)) {
            if ((off & 4095) + bytes <= 4096 && !code_pages_[off >> 12]) return;
            const size_t end = off + bytes;
            for (size_t pos = off; pos < end; ) {
                const size_t next = std::min(end, (pos | size_t(4095)) + 1);
                if (code_pages_[pos >> 12]) {
                    const auto &words = code_words_[code_pages_[pos >> 12] - 1];
                    for (size_t at = pos & ~size_t(3); at < next; at += 4) {
                        if (words[(at & 4095) >> 2])
                            jit_note_write((a & ~3u) + uint32_t(at - (off & ~size_t(3))));
                    }
                }
                pos = next;
            }
            return;
        }
        // Check every touched word, including partial first/last words.
        const uint32_t last = (a + bytes - 1) & ~3u;
        for (uint32_t p = a & ~3u; ; p += 4) {
            jit_note_write(p);
            if (p == last) break;
        }
    }

    void jit_note_write(uint32_t a) override
    {
        // JIT stores go through host_ptr_mut(), which does not mark the
        // display dirty (that path is also used for RAM). Framestore traffic
        // must still wake the Metal upload or SpriteExtend's software plots
        // stay in guest VRAM while the window keeps the last filled grey.
        if (a >= kFbBase && (uint64_t) a - kFbBase < kFbSize) {
            mark_fb_dirty((uint32_t) (a - kFbBase), 1);
            return;
        }
        // SoftLoad a9_ReadTime doorbells via STRB; the JIT stores through
        // host_ptr_mut and never calls write8, so complete the RTC here.
        if (softload_boot_ && a == kA9RtcDoor) {
            if (const uint8_t *p = host_ptr(a)) {
                if (*p == 1u) a9_rtc_complete_read();
            }
        }
        // SoftLoad image text: executable. Low SoftLoad RAM / mid-RAM are data.
        if (softload_boot_ && a >= kA9SoftLoadBase && a < kA9LowEnd) {
            jit_dirty_ = true;
            dirty_overflow_ = true;
            return;
        }
        if (!softload_boot_ && a < kRomWindow && (size_t)a < rom_.size()) {
            jit_dirty_ = true;
            dirty_overflow_ = true;
            return;
        }
        if (a >= kRomAlias && a - kRomAlias < kRomWindow) {
            jit_dirty_ = true;
            dirty_overflow_ = true;
            return;
        }
        size_t off = 0;
        if (!ram_offset(a, 1, &off)) return;
        size_t page = off / 4096;
        if (page >= code_pages_.size() || !code_pages_[page]) return;
        if (!code_words_[code_pages_[page] - 1][(off & 4095) >> 2]) return;
        jit_dirty_ = true;
        // Once a fetched word is hit, keep the existing conservative
        // 32-byte invalidation protocol and bounded overflow fallback.
        uint32_t gran = a & ~31u;
        for (uint32_t d : dirty_pages_) if (d == gran) return;
        if (dirty_pages_.size() >= kMaxDirtyPages) { dirty_overflow_ = true; return; }
        dirty_pages_.push_back(gran);
    }

    // All the NIC needs from this machine is its interrupt line - frames live
    // in windows inside its own register page, so it never touches guest memory.
    struct NetHost : net::Nic::Host {
        explicit NetHost(Machine *owner) : m(owner) { }
        void set_irq(bool asserted) override;
        Machine *m;
    };

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // A fixed, contiguous allocation keeps JIT pointers stable. calloc lets
    // macOS back untouched guest pages with demand-zero memory.
    class GuestRAM {
        struct Release { void operator()(uint8_t* p) const { std::free(p); } };
        const size_t bytes_;
        std::unique_ptr<uint8_t[], Release> ptr_;
    public:
        explicit GuestRAM(size_t n)
            : bytes_(n), ptr_(static_cast<uint8_t*>(std::calloc(n, 1))) {
            if (n && !ptr_) throw std::bad_alloc();
        }
        size_t size() const { return bytes_; }
        uint8_t* data() { return ptr_.get(); }
        uint8_t& operator[](size_t i) { return ptr_[i]; }
    };
    GuestRAM ram_;
    std::vector<uint8_t> rom_, a9_mid_, softload_;
    // Fixed-size backing retained by any Metal buffer wrapping these pages.
    std::shared_ptr<std::vector<uint8_t>> fb_owner_;
    std::vector<uint8_t> &fb_;
    std::shared_ptr<void> graphics_accel_state_;
    std::recursive_mutex graphics_mutex_;
    std::atomic<bool> graphics_pending_{false};
    std::function<void(uint8_t*)> graphics_flush_;
    bool softload_boot_ = false;
    bool softload_screen_guard_ = false;
    uint32_t softload_screen_guard_bytes_ = 0;
    bool softload_ibar_fb_lock_ = false;
    bool softload_fb_trace_ = false;
    int softload_fb_trace_n_ = 0;
    static constexpr uint32_t kSoftLoadIbarFb0 = 440u * 640u;
    static constexpr uint32_t kSoftLoadIbarFb1 = 480u * 640u;
    bool softload_ibar_fb_hit(uint32_t a, uint32_t n) const {
        if (!softload_ibar_fb_lock_ || n == 0)
            return false;
        uint32_t end = a + n;
        return a < kSoftLoadIbarFb1 && end > kSoftLoadIbarFb0;
    }
    // SoftLoad Kernel VDU workspace sits at phys 0x1000 (seen ip=00001000
    // during PlotSprite). ScreenStart diversion must not swallow those
    // stores into fb_ — that froze Ymax≈7 and painted VDU state as top-row
    // chroma noise.
    static constexpr uint32_t kSoftLoadVduWs0 = 0x1000u;
    static constexpr uint32_t kSoftLoadVduWs1 = 0x3000u;
    static bool softload_vdu_ws_hit(uint32_t a, uint32_t n = 1) {
        if (n == 0)
            return false;
        uint32_t end = a + n;
        return a < kSoftLoadVduWs1 && end > kSoftLoadVduWs0;
    }
    std::vector<uint8_t> a9_sys_;   // kA9SysBase stub (RTC / system controller)
    std::vector<uint8_t> a9_ide_;   // kA9IdeBase stub (IDEFS bus-ready)
    std::vector<uint8_t> a9_ether_; // kA9EtherBase stub (EtherX MAC)
    std::vector<uint8_t> a9_highrom_; // kA9HighRomBase SoftLoad execute mirror
    uint32_t a9_ether_timer_ = 0;   // free-running counter at +0x40
    HalPage hal_{kFbBase, kFbSize};
    // Declaration order matters: nic_ holds a pointer to net_host_.
    NetHost  net_host_{this};
    net::Nic nic_{&net_host_};

    uint32_t fb_w_ = 0, fb_h_ = 0, fb_stride_ = 0, fb_off_ = 0;
    uint32_t fb_bpp_ = 32;   // derived from stride/width at mode commit
    bool     fb_on_ = false;
    uint32_t fb_dirty_lo_ = kFbSize, fb_dirty_hi_ = 0;
    bool     fb_dirty_full_ = true;
    std::vector<uint32_t> fb_dirty_row_lo_, fb_dirty_row_hi_;

    // CoreV5TEGfx card register latches (programmed by the CoreV5TEGfx driver before it
    // commits a mode by writing CTRL.ENABLE).
    uint32_t corev5tegfx_ctrl_ = 0, corev5tegfx_status_ = 0, corev5tegfx_format_ = 0;
    uint32_t corev5tegfx_width_ = 640, corev5tegfx_height_ = 480, corev5tegfx_stride_ = 2560;

    // 2D blitter (GraphicsV_Render acceleration). The OMAP5 has a Vivante GC320
    // for this; we do not emulate that part, because an emulator does not need
    // to - the guest hands us a rectangle and the host moves it with one
    // memmove, instead of the guest CPU touching every pixel through the JIT.
    // A window drag is ~800k emulated instructions the guest no longer executes.
    uint32_t blit_src_x_ = 0, blit_src_y_ = 0, blit_dst_x_ = 0, blit_dst_y_ = 0;
    uint32_t blit_w_ = 0, blit_h_ = 0;
    uint32_t fill_ora_[8] = {}, fill_eor_[8] = {};
    void blit_copy_rect();
    void blit_fill_rect();

    // Hardware pointer overlay (GraphicsV UpdatePointer -> CoreV5TEGfx PTR_* regs).
    uint32_t ptr_ctrl_ = 0, ptr_shape_ = 0, ptr_width_ = 0, ptr_height_ = 0;
    int32_t  ptr_x_ = 0, ptr_y_ = 0;
    uint32_t ptr_pal_[4] = {0, 0, 0, 0};        // [1..3] = &00BBGGRR

    // One-based bitmap slots for pages fetched since the last flush.
    // Retain storage across flushes, clearing only the touched page IDs.
    static constexpr size_t kMaxDirtyPages = 64;
    std::vector<uint32_t> code_pages_, fetched_pages_;
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Use the existing instruction bitmap as the region occupancy test.
    struct CodeWords {
        std::bitset<64> region[16];
        void reset() { for (auto &bits : region) bits.reset(); }
        void set(unsigned word) { region[word >> 6].set(word & 63); }
        bool operator[](unsigned word) const { return region[word >> 6][word & 63]; }
    };
    std::vector<CodeWords> code_words_;
    std::vector<uint32_t> dirty_pages_;
    bool                  dirty_overflow_ = false;
    bool                  jit_dirty_ = false;
};

} // namespace corev5te
