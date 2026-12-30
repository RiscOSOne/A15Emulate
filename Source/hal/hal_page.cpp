// SPDX-License-Identifier: CDDL-1.0
// Copyright (c) 2026 Martin Eastwood
// Part of IyonixVM. See LICENSE and PROVENANCE.md for provenance rules.

#include "hal_page.h"

#include <chrono>
#include <cstring>
#include <cstdlib>
#include <ctime>


namespace corev5te {

// Bring-up tracing for the CMOS/NVRAM path, gated on CoreV5TE_NVTRACE. VduCMOS
// is RISC OS CMOS location &85; after RISC OS's CMOS address mangle the HAL
// physical byte is &C5. Bits 2..6 decide whether RISC OS can build a
// mode list. Watching reads/writes of it
// tells us whether the kernel's POR "Reset CMOS" is stamping MonitorType=Auto
// over whatever we seed, which is the display-bringup question.
static const bool g_nvtrace = getenv("CoreV5TE_NVTRACE") != nullptr;

// VduCMOS is RISC OS CMOS *logical* &85 (hdr/CMOS), monitor type in bits 2..6.
// The kernel puts every CMOS access through MangleCMOSAddress
// (Kernel/s/PMF/i2cutils): physical = logical + &40, wrapping &100+ down to
// &10..&3F. So the byte the HAL sees - and that we index nvram_ with - is &C5.
// Do not "correct" this to &85: logical &C5 is a different location entirely
// (WimpFlagsCMOS), and the two are easy to confuse.
static constexpr uint32_t kVduCmosNvramAddr = 0xC5;
static const bool g_vidtrace = getenv("CoreV5TE_VIDTRACE") != nullptr;
static const bool g_irqtrace = getenv("CoreV5TE_IRQTRACE") != nullptr;

// RISC OS validates the first &F0 bytes of CMOS on every POR. CheckSumCMOS
// (&EF) stores the additive sum of locations &00..&EE plus one (modulo 256). Keep it
// current as writes arrive; otherwise a good saved configuration is discarded
// by NewReset on the next boot as a corrupt CMOS image.
static void update_cmos_checksum(uint8_t *nvram)
{
    unsigned sum = 0;
    // HAL receives the physical CMOS address after RISC OS's MangleCMOSAddress:
    // logical 00..BF -> physical 40..FF, logical C0..EE -> 10..3E.  EF itself
    // is physical 3F; F0..FF are the protected/OTP area and are excluded.
    for (unsigned i = 0x40; i <= 0xFF; ++i) sum += nvram[i];
    for (unsigned i = 0x10; i <= 0x3E; ++i) sum += nvram[i];
    nvram[0x3F] = (uint8_t)(sum + 1u);
}

static uint8_t to_bcd(unsigned v) { return (uint8_t)(((v / 10) << 4) | (v % 10)); }

void HalPage::sync_host_clock()
{
    const std::time_t now = std::time(nullptr);
    std::tm utc{}, local{};
#ifdef _WIN32
    if (gmtime_s(&utc,&now) || localtime_s(&local,&now)) return;
#else
    gmtime_r(&now, &utc);
    localtime_r(&now, &local);
#endif
    rtc_snapshot_[1] = to_bcd((unsigned)utc.tm_sec);
    rtc_snapshot_[2] = to_bcd((unsigned)utc.tm_min);
    rtc_snapshot_[3] = to_bcd((unsigned)utc.tm_hour);
    rtc_snapshot_[4] = to_bcd((unsigned)utc.tm_mday);
    rtc_snapshot_[5] = to_bcd((unsigned)utc.tm_mon + 1);
    rtc_snapshot_[6] = to_bcd((unsigned)(utc.tm_year % 100));

    // Hdr:CMOS: YearCMOS &80/&81, TimeZoneCMOS &8B (signed quarter
    // hours), AutoDST in DBTBCMOS &10 and DST in AlarmAndTimeCMOS &DC.
    // The host owns DST changes; do not also apply territory auto-DST.
    // Split the host's effective offset into a base plus RO5's one-hour
    // DST flag, keeping the total offset exact (including half-hour zones).
    const bool dst = local.tm_isdst > 0;
#ifdef _WIN32
    const long base_offset = long(_mkgmtime64(&local)-now) - (dst ? 3600 : 0);
#else
    const long base_offset = local.tm_gmtoff - (dst ? 3600 : 0);
#endif
    const unsigned year = (unsigned)utc.tm_year + 1900;
    const uint8_t values[] = {
        (uint8_t)(year % 100), (uint8_t)(year / 100),
        (uint8_t)(int8_t)(base_offset / 900),
        (uint8_t)(nvram_[0x50] & ~1u),
        (uint8_t)((nvram_[0x2C] & ~0x80u) | (dst ? 0x80u : 0u))
    };
    const unsigned addresses[] = {0xC0, 0xC1, 0xCB, 0x50, 0x2C};
    bool changed = false;
    for (unsigned i = 0; i < sizeof(values); ++i) {
        if (nvram_[addresses[i]] != values[i]) {
            nvram_[addresses[i]] = values[i];
            changed = true;
        }
    }
    if (changed) {
        update_cmos_checksum(nvram_);
        if (nvram_seed_pending_) nvram_[0x3F] ^= 0xFFu;
        nvram_dirty_ = true;
    }
}

uint64_t HalPage::now_us() const
{
    using namespace std::chrono;
    static const auto base = steady_clock::now();
    return (uint64_t) duration_cast<microseconds>(steady_clock::now() - base).count();
}

void HalPage::reset()
{
    nvram_save();
    timer_period_us_ = 0;
    timer_deadline_  = 0;
    irq_raw_         = 0;
    irq_enable_      = 0;
    counter_hi_latch_ = 0;
    nvram_addr_      = 0;
    video_w_ = video_h_ = video_stride_ = 0;
    // RISC OS double-boots (POR -> soft reset to apply CMOS -> POR). The
    // hands-off auto-typer waits for this counter to climb before typing; if it
    // survived the reset the typer would fire into the fresh boot before its
    // prompt is up, so clear it and let the final boot re-earn the threshold.
    input_poll_count_ = 0;

    // Flush a partial debug line rather than losing it - the last thing the
    // guest said before a reset is usually the interesting part.
    if (dbg_len_ > 0) {
        dbg_line_[dbg_len_] = '\0';
        if (hooks_.debug_line) hooks_.debug_line(dbg_line_);
        dbg_len_ = 0;
    }
}

// The guest writes one character at a time; emit whole lines. Blank lines are
// dropped because the guest sends CR LF pairs and would otherwise log an empty
// line for every real one.
void HalPage::debug_char(uint8_t c)
{
    if (c == '\n' || c == '\r' || dbg_len_ >= kDebugLineMax) {
        if (dbg_len_ > 0) {
            dbg_line_[dbg_len_] = '\0';
            if (hooks_.debug_line) hooks_.debug_line(dbg_line_);
            dbg_len_ = 0;
        }
        // A character that overflowed the line starts the next one.
        if (c != '\n' && c != '\r') dbg_line_[dbg_len_++] = (char) c;
        return;
    }
    if (c >= 0x20 || c == '\t') dbg_line_[dbg_len_++] = (char) c;
}

// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// Keep the guest ticker phase through short synchronous host calls.
// At most eight periods (including the one being latched) can be due
// after a pause. Masked and sub-millisecond timers stay coalesced.
static constexpr uint64_t next_tick(uint64_t deadline, uint64_t now,
                                    uint32_t period, bool enabled)
{
    const uint64_t next = deadline + period;
    if (now < next) return next;
    const uint64_t retain = enabled && period >= 1000 ? 7 : 0;
    const uint64_t overdue = (now - deadline) / period;
    return overdue > retain ? next + (overdue - retain) * period : next;
}
static_assert(next_tick(10000,45000,10000,true)==20000);
static_assert(next_tick(10000,45000,10000,false)==50000);
static_assert(next_tick(10000,5005000,10000,true)==4940000);
static_assert(next_tick(100,5000,100,true)==5100);

bool HalPage::poll()
{
    const auto now = now_us();
    if (timer_period_us_ && now >= timer_deadline_ && !(irq_raw_ & HAL_IRQ_TIMER)) {
        irq_raw_ |= HAL_IRQ_TIMER;
        timer_deadline_ = next_tick(timer_deadline_, now, timer_period_us_,
                                    (irq_enable_ & HAL_IRQ_TIMER) != 0);
    }

    // Vertical sync. HAL_VideoFlybackDevice reports IRQ device 1
    // (CoreV5TE_IRQ_CoreV5TEGfxVSync), so the kernel binds its flyback handler to bit 1 of
    // this register and RISC OS's mode-change and screen-update code waits on
    // it. Nothing was ever asserting it, so anything that waits for a vsync -
    // notably the PreDesk mode scripts during !Boot - hung forever.
    // A real display flyback is free-running, so drive it from the host clock
    // rather than from guest activity.
    if (now_us() >= vsync_deadline_) {
        irq_raw_ |= HAL_IRQ_VSYNC;
        vsync_deadline_ += kVSyncPeriodUs;
        if (now_us() >= vsync_deadline_) vsync_deadline_ = now_us() + kVSyncPeriodUs;
        if (g_irqtrace) {
            static uint32_t vn = 0;
            if (++vn <= 4 || (vn % 120) == 0)
                fprintf(stderr, "  IRQ vsync#%u raw=%08X en=%08X vsync_en=%d\n",
                        vn, irq_raw_, irq_enable_, (irq_enable_ & HAL_IRQ_VSYNC) ? 1 : 0);
        }
    }
    return irq_pending();
}

uint32_t HalPage::read(uint32_t offset)
{
    switch (offset & 0xfff) {
    case HALR_ID:       return kHalPageId;
    case HALR_VERSION:  return kHalPageVersion;
    case HALR_PLATFORM: return 0x00000101u;   // bit0 emulated; host byte 1 = macOS

    case HALR_TIMER_RATE:   return 1000000;   // TIMER_PERIOD is in microseconds
    case HALR_TIMER_PERIOD: return timer_period_us_;
    case HALR_TIMER_VALUE: {
        uint64_t n = now_us();
        if (timer_period_us_ == 0 || n >= timer_deadline_) return 0;
        return (uint32_t)(timer_deadline_ - n);
    }

    // 64-bit counter read atomically in two halves: reading LO latches the high
    // word, so HI reports the value that went with the LO just read rather than
    // a word that may have carried in between.
    case HALR_COUNTER64_LO: {
        uint64_t n = now_us();
        counter_hi_latch_ = (uint32_t)(n >> 32);
        return (uint32_t) n;
    }
    case HALR_COUNTER64_HI: return counter_hi_latch_;

    case HALR_IRQ_STATUS: poll(); return irq_raw_ & irq_enable_;
    case HALR_IRQ_RAW:    poll(); return irq_raw_;
    case HALR_IRQ_ENABLE: return irq_enable_;

    case HALR_NVRAM_SIZE: return kNvramSize;
    case HALR_NVRAM_ADDR: return nvram_addr_;
    case HALR_NVRAM_DATA: {
        uint32_t a = nvram_addr_ % kNvramSize;
        uint8_t v = nvram_[a];
        // RTCDevice BCD ordinals, not raw PCF8583 registers: day/month
        // contain no weekday/year status bits. Guest RTC writes never stop
        // following the host clock. Configuration CMOS stays persistent.
        if (a >= 1 && a <= 6) v = rtc_snapshot_[a];
        if (g_nvtrace) {
            static int n = 0;
            if (a == kVduCmosNvramAddr || n++ < 300)
                fprintf(stderr, "  NV  read  [%3u]%s = %02X\n", a,
                        a == kVduCmosNvramAddr ? " VduCMOS" : "", v);
        }
        nvram_addr_ = (nvram_addr_ + 1) % kNvramSize;
        return v;
    }

    case HALR_DEBUG_RX:
        if (getenv("CoreV5TE_RXTRACE")) { static long n=0; if(++n<=5||n%2000==0) fprintf(stderr,"  RX  guest polled DEBUG_RX (#%ld)\n",n); }
        return 0xFFFFFFFFu;   // no input channel

    // Pop one input event. Empty FIFO returns 0. Uses acquire/release atomics
    // for the head/tail cursor so the AppKit thread's pushes are visible here.
    case HALR_INPUT_EVENT: {
        ++input_poll_count_;
        uint32_t t = input_tail_.load(std::memory_order_acquire);
        uint32_t h = input_head_.load(std::memory_order_acquire);
        if (t == h) {
            // FIFO empty: the input interrupt line is LEVEL-triggered - deassert
            // it now that there is nothing to drain. Without this the line stays
            // stuck high after the last event, and the guest's IRQ dispatcher
            // spins forever re-servicing a device that reports no work.
            irq_raw_ &= ~HAL_IRQ_INPUT;
            if (getenv("CoreV5TE_INTRACE")) {
                static long empties=0; empties++;
                if (empties==1||empties==100||empties%10000==0)
                    fprintf(stderr,"  IN  polled empty (#%ld)\n",empties);
            }
            return 0;
        }
        uint32_t ev = input_ring_[t % kInputRing];
        input_tail_.store(t + 1, std::memory_order_release);
        if (t + 1 == h) irq_raw_ &= ~HAL_IRQ_INPUT;   // that was the last event -> deassert
        if (getenv("CoreV5TE_INTRACE"))
            fprintf(stderr,"  IN  popped event %08X (level was %u)\n", ev, h-t);
        return ev;
    }
    case HALR_INPUT_LEVEL: {
        uint32_t h = input_head_.load(std::memory_order_acquire);
        uint32_t t = input_tail_.load(std::memory_order_acquire);
        return h - t;
    }

    case HALR_RAM_UPPER: return ram_upper_;
    case HALR_RAM_LOWER: return ram_lower_;
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    case HALR_RAM_AFTER_HAL: return extra_ram_ ? after_hal : 0;
    case HALR_RAM_AFTER_NIC: return extra_ram_ ? after_nic : 0;
    case HALR_RAM_HIGH: return extra_ram_ ? high_ram : 0;
    case HALR_RAM_SIZE: return ram_size_;

    case HALR_VIDEO_FB_PHYS:
        if (g_vidtrace) fprintf(stderr, "  VID read  FB_PHYS  (HAL_VideoSetDAG)\n");
        return fb_phys_;
    case HALR_VIDEO_FB_SIZE:
        if (g_vidtrace) fprintf(stderr, "  VID read  FB_SIZE  (HAL_VideoVetMode - a mode is being vetted)\n");
        return fb_size_;
    case HALR_VIDEO_WIDTH:   return video_w_;
    case HALR_VIDEO_HEIGHT:  return video_h_;
    case HALR_VIDEO_STRIDE:  return video_stride_;
    case HALR_MONITOR_W:  return mon_w_;
    case HALR_MONITOR_H:  return mon_h_;
    case HALR_MONITOR_HZ: return mon_hz_;
    }
    return 0;
}

void HalPage::write(uint32_t offset, uint32_t value)
{
    switch (offset & 0xfff) {
    case HALR_RESET:
        nvram_save();
        if (value == 1 && hooks_.reboot)         hooks_.reboot();
        else if (value == 2 && hooks_.power_off) hooks_.power_off();
        return;

    case HALR_TIMER_PERIOD:
        timer_period_us_ = value;
        if (value != 0) timer_deadline_ = now_us() + value;
        return;

    case HALR_IRQ_ENABLE:  irq_enable_ |=  value;
        if (g_irqtrace) fprintf(stderr, "  IRQ ENABLE  +%08X -> en=%08X%s\n", value, irq_enable_,
                                (value & HAL_IRQ_VSYNC) ? "  [VSYNC]" : "");
        return;
    case HALR_IRQ_DISABLE: irq_enable_ &= ~value;
        if (g_irqtrace) fprintf(stderr, "  IRQ DISABLE -%08X -> en=%08X%s\n", value, irq_enable_,
                                (value & HAL_IRQ_VSYNC) ? "  [VSYNC]" : "");
        return;
    case HALR_IRQ_ACK:     irq_raw_    &= ~value; return;

    case HALR_NVRAM_ADDR:
        sync_host_clock();
        nvram_addr_ = value % kNvramSize;
        return;
    case HALR_NVRAM_DATA: {
        uint32_t a = nvram_addr_ % kNvramSize;
        if (a == kVduCmosNvramAddr && nvram_seed_pending_) {
            nvram_seed_pending_ = false;
            if ((uint8_t)value == (uint8_t)(2u << 2)) {
                // The kernel's Reset CMOS template says VGA/type 2. Keep the
                // emulator's new-machine auto-monitor seed instead.
                value = 31u << 2;
            }
        }
        if (g_nvtrace && a == kVduCmosNvramAddr)
            fprintf(stderr, "  NV  WRITE [85 VduCMOS] = %02X (montype bits2-6 = %u)\n",
                    (uint8_t) value, ((uint8_t) value & 0x7C) >> 2);
        nvram_[a] = (uint8_t) value;
        if (a != 0x3F) update_cmos_checksum(nvram_);
        nvram_addr_ = (nvram_addr_ + 1) % kNvramSize;
        nvram_dirty_ = true;
        nvram_save();   // write through: a guest that reboots must not lose config
        return;
    }

    case HALR_DEBUG_TX: debug_char((uint8_t) value); return;

    // Width and height latch; the stride write commits the mode. One commit
    // point means the framestore never sees a half-changed geometry.
    case HALR_VIDEO_WIDTH:
        if (g_vidtrace) fprintf(stderr, "  VID WRITE WIDTH  = %u (HAL_VideoSetMode running)\n", value);
        video_w_ = value; return;
    case HALR_VIDEO_HEIGHT:
        if (g_vidtrace) fprintf(stderr, "  VID WRITE HEIGHT = %u\n", value);
        video_h_ = value; return;
    case HALR_VIDEO_STRIDE:
        if (g_vidtrace) fprintf(stderr, "  VID WRITE STRIDE = %u  ** COMMITS MODE %ux%u **\n",
                                value, video_w_, video_h_);
        video_stride_ = value;
        if (hooks_.set_mode) hooks_.set_mode(video_w_, video_h_, value);
        return;
    case HALR_VIDEO_FB_OFF:
        if (g_vidtrace) fprintf(stderr, "  VID WRITE FB_OFF = %u\n", value);
        if (hooks_.set_fb_offset) hooks_.set_fb_offset(value);
        return;
    case HALR_VIDEO_ENABLE:
        if (g_vidtrace) fprintf(stderr, "  VID WRITE ENABLE = %u\n", value);
        if (hooks_.set_enabled) hooks_.set_enabled(value != 0);
        return;
    }
}

bool HalPage::nvram_load(const std::string &path)
{
    nvram_path_ = path;
    FILE *f = fopen(path.c_str(), "rb");
    if (!f) {
        // Hdr:CMOS defines DBTBCMOS (&10), BootEnableCMOSBit (1<<4).
        // MangleCMOSAddress maps this to physical &50. Without it a fresh,
        // checksummed CMOS is a valid NoBoot configuration, so FileSwitch
        // never runs the bundled !Boot despite its desktop boot option.
        nvram_[0x50] |= 1u << 4;
        // Auto (31) permits both the graphics driver's modes and a loaded
        // MDF. An existing machine retains its chosen monitor configuration.
        static constexpr uint32_t kVduCmosNvram = kVduCmosNvramAddr; // logical &85
        nvram_[kVduCmosNvram] = (uint8_t)((nvram_[kVduCmosNvram] & ~0x7Cu) | (31u << 2));
        // YearCMOS is a two-byte hexadecimal year, not the five-byte clock
        // value (the latter is maintained by the kernel's clock module).
        std::time_t now = std::time(nullptr);
        const unsigned year = (unsigned)(std::gmtime(&now)->tm_year + 1900);
        nvram_[0xC0] = (uint8_t)(year % 100); // YearCMOS logical &80, low decimal year
        nvram_[0xC1] = (uint8_t)(year / 100); // YearCMOS logical &81, century
        update_cmos_checksum(nvram_);
        // Let the guest initialise its complete factory CMOS (keyboard,
        // Desktop language, boot options, and memory settings). A valid
        // checksum on an otherwise blank template suppresses that reset and
        // selects language 0, leaving a new machine at the supervisor prompt.
        nvram_[0x3F] ^= 0xFFu;
        nvram_seed_pending_ = true;
        nvram_dirty_ = true;
        return false;
    }
    size_t got = fread(nvram_, 1, kNvramSize, f);
    fclose(f);
    // Preserve the guest's checksum validation. Repairing an incomplete or
    // uninitialised image here makes blank settings appear valid and prevents
    // the guest from installing its factory defaults.
    unsigned sum = 0;
    for (unsigned i = 0x40; i <= 0xFF; ++i) sum += nvram_[i];
    for (unsigned i = 0x10; i <= 0x3E; ++i) sum += nvram_[i];
    if (got != kNvramSize || ((sum + 1u) & 0xffu) != nvram_[0x3F]) {
        nvram_[0x3F] = (uint8_t)((sum + 1u) ^ 0xFFu);
        nvram_seed_pending_ = true;
        nvram_dirty_ = true;
        return true;
    }
    bool blank_year = nvram_[0xC0] == 0 && nvram_[0xC1] == 0;
    if (blank_year) {
        std::time_t now = std::time(nullptr);
        const unsigned year = (unsigned)(std::gmtime(&now)->tm_year + 1900);
        nvram_[0xC0] = (uint8_t)(year % 100);
        nvram_[0xC1] = (uint8_t)(year / 100);
        update_cmos_checksum(nvram_);
        nvram_dirty_ = true;
    } else {
        unsigned sum = 0;
        for (unsigned i = 0x40; i <= 0xFF; ++i) sum += nvram_[i];
        for (unsigned i = 0x10; i <= 0x3E; ++i) sum += nvram_[i];
        if (((sum + 1u) & 0xffu) != nvram_[0x3F]) {
            update_cmos_checksum(nvram_);
            nvram_dirty_ = true;
        } else nvram_dirty_ = false;
    }
    nvram_seed_pending_ = false;
    // Persist a repaired checksum/year immediately.  RISC OS validates CMOS
    // before it has an opportunity to write anything back, so waiting for the
    // first shutdown would leave every cold launch seeing the same bad image.
    if (nvram_dirty_) nvram_save();
    return true;
}

bool HalPage::nvram_save() const
{
    if (!nvram_dirty_ || nvram_path_.empty()) return true;
    FILE *f = fopen(nvram_path_.c_str(), "wb");
    if (!f) return false;
    bool ok = fwrite(nvram_, 1, kNvramSize, f) == kNvramSize;
    fclose(f);
    return ok;
}

// ---- input event push (called from AppKit thread) --------------------------

void HalPage::push_input(uint32_t event)
{
    // Reserve a slot at head. If the ring is full, drop the oldest event by
    // advancing tail (the emulator thread reader will just see one fewer
    // event; there is no consumer to notify).
    uint32_t h = input_head_.load(std::memory_order_relaxed);
    uint32_t t = input_tail_.load(std::memory_order_acquire);
    if (h - t >= kInputRing) {
        input_tail_.store(t + 1, std::memory_order_release);
    }
    input_ring_[h % kInputRing] = event;
    input_head_.store(h + 1, std::memory_order_release);
    // Raise the input interrupt line so a polling ROM module can wake.
    irq_raw_ |= HAL_IRQ_INPUT;
}

void HalPage::push_key(bool down, uint16_t risc_os_key)
{
    push_input(HALIN_KEY | ((uint32_t)(down ? 1u : 0u) << 16) | (risc_os_key & 0xFFFFu));
}

void HalPage::push_pointer_move(int32_t x, int32_t y)
{
    push_input(HALIN_PTR_X | (uint32_t)(x & 0x00FFFFFFu));
    push_input(HALIN_PTR_Y | (uint32_t)(y & 0x00FFFFFFu));
}

void HalPage::push_pointer_button(uint8_t button, bool down)
{
    push_input(HALIN_PTR_BTN | ((uint32_t)(down ? 1u : 0u) << 16) | button);
}

} // namespace corev5te
