// SPDX-License-Identifier: CDDL-1.0
// Copyright (c) 2026 Martin Eastwood
// Part of IyonixVM. See LICENSE and PROVENANCE.md for provenance rules.
//
// The HAL device page - a 4 KB MMIO window at physical 0x94000000 that is the
// ONLY hardware this machine has.
//
// A real Iyonix boots RISC OS through HAL_Tungsten, which drives an 80321 IOP:
// its interrupt controller, timers, PCI host bridge, I2C, ATA and so on. We
// build our own ROM with our own HAL instead, so none of that has to exist.
// Everything the OS needs - a tick, a monotonic counter, an interrupt latch,
// non-volatile storage, a debug channel and a framebuffer - arrives through
// these registers.
//
// ACCESS IS WORD-ONLY. There is deliberately no byte or halfword path: a
// register file reached at three widths has three times the surface for a
// decode bug, and the guest side (HAL_CoreV5TE) only ever uses LDR/STR. Sub-word
// accesses read 0 and are dropped, rather than silently aliasing a word.

#pragma once

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>

namespace corev5te {

// ---- placement -------------------------------------------------------------

static constexpr uint32_t kHalPagePhys = 0x94000000u;
static constexpr uint32_t kHalPageSize = 0x1000u;

// ---- register map (contract v0.2) ------------------------------------------

enum HalReg : uint32_t {
    HALR_ID            = 0x00,   // RO  'CoreV5TE\0'
    HALR_VERSION       = 0x04,   // RO
    HALR_PLATFORM      = 0x08,   // RO  bit0 emulated, byte1 = host OS
    HALR_RESET         = 0x0C,   // WO  1 = reboot, 2 = power off

    HALR_TIMER_RATE    = 0x10,   // RO  ticks per second of TIMER_PERIOD units
    HALR_TIMER_PERIOD  = 0x14,   // RW  0 = timer off
    HALR_TIMER_VALUE   = 0x18,   // RO  time remaining until the next tick

    HALR_COUNTER64_LO  = 0x1C,   // RO  reading LO latches HI (see read())
    HALR_COUNTER64_HI  = 0x20,   // RO  the value latched by the last LO read

    HALR_IRQ_STATUS    = 0x24,   // RO  raw & enable
    HALR_IRQ_RAW       = 0x28,   // RO
    HALR_IRQ_ENABLE    = 0x2C,   // RW  read = mask; write = set bits
    HALR_IRQ_DISABLE   = 0x30,   // WO  clear bits in the mask
    HALR_IRQ_ACK       = 0x34,   // WO  clear bits in raw

    HALR_NVRAM_SIZE    = 0x38,   // RO
    HALR_NVRAM_ADDR    = 0x3C,   // RW  auto-increments on DATA access
    HALR_NVRAM_DATA    = 0x40,   // RW  one byte per access

    HALR_DEBUG_TX      = 0x44,   // WO  one character; flushed per line
    HALR_DEBUG_RX      = 0x48,   // RO  -1 = nothing available

    HALR_MONITOR_W     = 0x4C,   // RO  host display, so the guest can pick a mode
    HALR_MONITOR_H     = 0x50,   // RO
    HALR_MONITOR_HZ    = 0x54,   // RO

    HALR_VIDEO_FB_PHYS = 0x58,   // RO  framestore base
    HALR_VIDEO_FB_SIZE = 0x5C,   // RO  framestore size
    HALR_VIDEO_WIDTH   = 0x60,   // RW  latched
    HALR_VIDEO_HEIGHT  = 0x64,   // RW  latched
    HALR_VIDEO_STRIDE  = 0x68,   // RW  writing COMMITS width/height/stride
    HALR_VIDEO_FB_OFF  = 0x6C,   // RW  display start within the framestore
    HALR_VIDEO_ENABLE  = 0x70,   // RW  0 = blank

    // Input event FIFO. One 32-bit event per read: 0 = FIFO empty. The event
    // encoding fits everything RISC OS needs into a single word so the guest
    // can poll a single register in a tight loop, and does not need per-event
    // memory buffers. See HalInputEvent below for the layout.
    HALR_INPUT_EVENT   = 0x74,   // RO  pop one event; 0 = empty
    HALR_INPUT_LEVEL   = 0x78,   // RO  events waiting (for debugging)

    // DRAM size in bytes, as the emulator was launched (--ram). The HAL reads
    // this to declare RAM instead of hardcoding a size, so the guest can never
    // declare more (or less) RAM than the emulator actually backs - a mismatch
    // there is silent data aborts on the far pages.
    HALR_RAM_UPPER = 0x80, HALR_RAM_LOWER = 0x84,
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    HALR_RAM_AFTER_HAL = 0x88, HALR_RAM_AFTER_NIC = 0x8c, HALR_RAM_HIGH = 0x90,
    HALR_RAM_SIZE      = 0x7C,   // RO  bytes of DRAM at the RAM base
};

// One 32-bit event: byte 3 = kind, bytes 0-2 = payload.
//   kind 0x01 = keyboard: byte 2 = 1 if key down / 0 if up,
//                         bytes 0-1 = RISC OS internal key number (0-127).
//   kind 0x02 = pointer move (absolute): bytes 0-1 = x (12 bits packed),
//                                         byte 2 = y_hi, ... actually simpler:
//                                         two events, one per axis (see below).
//   kind 0x03 = pointer button: byte 2 = 1 down / 0 up, byte 0 = button index.
// Pointer position is delivered as two words: kind 0x04 pushes X, kind 0x05
// pushes Y, both signed 24-bit device pixels; guest picks them up in pairs.
enum HalInputKind : uint32_t {
    HALIN_KEY       = 0x01u << 24,
    HALIN_PTR_BTN   = 0x03u << 24,
    HALIN_PTR_X     = 0x04u << 24,
    HALIN_PTR_Y     = 0x05u << 24,
};

static constexpr uint32_t kHalPageId      = 0x00334B42u;   // 'K','B','3',0 LE
static constexpr uint32_t kHalPageVersion = 2;

// ---- interrupt sources -----------------------------------------------------

enum HalIrq : uint32_t {
    HAL_IRQ_TIMER  = 1u << 0,
    HAL_IRQ_VSYNC  = 1u << 1,
    HAL_IRQ_INPUT  = 1u << 2,
    HAL_IRQ_NET    = 1u << 3,
    HAL_IRQ_SOUND  = 1u << 4,
    HAL_IRQ_HOSTFS = 1u << 5,
};

// ---- the page --------------------------------------------------------------

class HalPage {
public:
    // What the page needs from the rest of the machine. Supplied as callbacks
    // so the page has no dependency on the machine, the framestore or the
    // shell - which is what lets it be unit-tested on its own.
    struct Hooks {
        std::function<void(uint32_t w, uint32_t h, uint32_t stride)> set_mode;
        std::function<void(uint32_t offset)>                         set_fb_offset;
        std::function<void(bool on)>                                 set_enabled;
        std::function<void(const char *line)>                        debug_line;
        std::function<void()>                                        reboot;
        std::function<void()>                                        power_off;
    };

    HalPage(uint32_t fb_phys, uint32_t fb_size) : fb_phys_(fb_phys), fb_size_(fb_size) {}

    // The machine tells the page how much DRAM it backs, so HALR_RAM_SIZE can
    // report it to the guest HAL. Set once at construction, before any guest runs.
    static constexpr uint32_t after_hal=15u<<20, after_nic=14u<<20, high_ram=47u<<20;
    void set_ram_size(uint32_t bytes, uint32_t upper=0, uint32_t lower=0, bool extra=false) {
        extra_ram_ = extra;
        ram_size_ = bytes; ram_upper_ = upper; ram_lower_ = lower;
    }

    void set_hooks(Hooks h) { hooks_ = std::move(h); }
    void set_host_mode(uint32_t w, uint32_t h, uint32_t hz) { mon_w_ = w; mon_h_ = h; mon_hz_ = hz; }

    void reset();

    uint32_t read(uint32_t offset);
    void     write(uint32_t offset, uint32_t value);

    // Advance the timer and latch its interrupt. Call at the machine's tick.
    void tick() { poll(); }

    // Other devices raise their sources here.
    void raise(uint32_t sources) { irq_raw_ |= sources; }
    // ...and lower them again. A level-driven device (the NIC asserts while
    // frames are queued) needs this: without it the raw bit stays set after the
    // driver has drained the queue, and the kernel spins re-entering a handler
    // with nothing to do.
    void lower(uint32_t sources) { irq_raw_ &= ~sources; }

    // Push an input event into the guest-visible FIFO. Thread-safe: the AppKit
    // viewer calls these from the main thread while the emulator reads them.
    // Overflow silently drops the oldest event - the guest is expected to keep
    // up. Also raises HAL_IRQ_INPUT so a polling module can wake.
    void push_input(uint32_t event);
    void push_key(bool down, uint16_t risc_os_key);
    void push_pointer_move(int32_t x, int32_t y);
    void push_pointer_button(uint8_t button, bool down);

    // How many times the guest has read the input FIFO. CoreV5TEIn drains it on
    // TickerV (100Hz) once initialised - late in boot, right around when the
    // supervisor prompt starts reading the keyboard. The viewer waits for this
    // to climb before auto-typing, so the boot-to-prompt time can vary without
    // the typed command being lost into a not-yet-listening machine.
    uint64_t input_polls() const { return input_poll_count_; }

    // True while any ENABLED source is asserted. The machine routes this to the
    // CPU's interrupt line.
    bool irq_pending() const { return (irq_raw_ & irq_enable_) != 0; }

    // Non-volatile storage, backed by a host file.
    bool nvram_load(const std::string &path);
    bool nvram_save() const;

    // Test and diagnostic access.
    uint32_t irq_raw() const    { return irq_raw_; }
    uint32_t irq_enable() const { return irq_enable_; }

private:
    bool     poll();                 // latch the timer; returns irq_pending()
    uint64_t now_us() const;
    void     debug_char(uint8_t c);

    static constexpr uint32_t kNvramSize    = 256;
    static constexpr size_t   kDebugLineMax = 240;

    uint32_t fb_phys_, fb_size_;
    bool extra_ram_ = false;
    uint32_t ram_size_ = 0, ram_upper_ = 0, ram_lower_ = 0;
    Hooks    hooks_;

    uint32_t mon_w_ = 0, mon_h_ = 0, mon_hz_ = 0;

    uint32_t timer_period_us_ = 0;
    uint64_t timer_deadline_  = 0;

    uint32_t counter_hi_latch_ = 0;

    uint32_t irq_raw_ = 0, irq_enable_ = 0;

    uint8_t     nvram_[kNvramSize] = {0};
    // One coherent RTCDevice BCD sample per addressed read transaction.
    uint8_t     rtc_snapshot_[7] = {0};
    void        sync_host_clock();
    uint32_t    nvram_addr_ = 0;
    std::string nvram_path_;
    bool        nvram_dirty_ = false;
    // A newly-created machine starts with EDID monitor type. RISC OS's first
    // CMOS reset writes its factory VGA byte (&08); consume that one write so
    // the seeded monitor choice survives initialisation, while all later user
    // changes remain persistent and authoritative.
    bool        nvram_seed_pending_ = false;

    char   dbg_line_[kDebugLineMax + 1] = {0};
    size_t dbg_len_ = 0;

    uint32_t video_w_ = 0, video_h_ = 0, video_stride_ = 0;

    // Free-running vertical sync, asserted on HAL_IRQ_VSYNC (the IRQ device
    // HAL_VideoFlybackDevice reports to the kernel). 60Hz.
    static constexpr uint64_t kVSyncPeriodUs = 1000000 / 60;
    uint64_t vsync_deadline_ = 0;

    // Input event ring buffer. Small - keys and pointer moves generate a few
    // events per frame at most. std::atomic head/tail lets the AppKit main
    // thread push while the emulator thread pops without a mutex; overflow
    // drops the oldest event (advance tail).
    static constexpr uint32_t kInputRing = 256;
    uint32_t input_ring_[kInputRing] = {0};
    std::atomic<uint32_t> input_head_{0};
    std::atomic<uint32_t> input_tail_{0};
    uint64_t input_poll_count_ = 0;   // guest reads of HALR_INPUT_EVENT
};

} // namespace corev5te
