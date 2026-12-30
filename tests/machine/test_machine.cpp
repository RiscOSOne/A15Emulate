// SPDX-License-Identifier: CDDL-1.0
// Copyright (c) 2026 Martin Eastwood
// Part of IyonixVM. See LICENSE and PROVENANCE.md for provenance rules.
//
// The machine bus and the HAL device page.

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <ctime>
#include <cstdlib>
#include <unistd.h>
#include <vector>

#include "../../Source/machine/machine.h"

using namespace corev5te;

static int fails = 0, checks = 0;
static void chk(const char *name, uint64_t got, uint64_t want)
{
    checks++;
    if (got == want) printf("  ok   %-40s %llx\n", name, (unsigned long long) got);
    else { fails++; printf("  FAIL %-40s got %llx want %llx\n", name,
                          (unsigned long long) got, (unsigned long long) want); }
}

int main()
{
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Byte-wise reference independent of pixel alignment, including padding.
    {
        Machine card(16u<<20);
        constexpr unsigned R=Machine::kKgxRegsPhys,W=401,H=48,base=4099;
        unsigned good=0,dirty=0;
        std::vector<Machine::FbDirtySpan> spans;
        for(unsigned bytes:{1u,2u,4u}) {
            const unsigned pitch=W*bytes+7;
            card.write32(R+0x18,W);card.write32(R+0x1c,H);
            card.write32(R+0x20,pitch);card.write32(R+0x10,1);
            card.write32(R+0x4c,base);
            card.take_fb_dirty_rows(spans);
            std::vector<uint8_t> ref(base+pitch*H+32);
            for(unsigned i=0;i<ref.size();++i)ref[i]=uint8_t(17*i+(i>>8));
            auto *fb=card.graphics_frame_data();
            memcpy(fb,ref.data(),ref.size());
            for(unsigned w=1;w<=W;++w) {
                const unsigned x=(W-w)/2,y=w%13,h=H-y;
                uint32_t masks[8],flips[8];
                for(unsigned i=0;i<8;++i) {
                    masks[i]=i%3==0?~0u:i%3==1?0:0xf0134aa5u*w;
                    flips[i]=0x182d9271u*(w+i);
                    card.write32(R+0x6c+8*i,masks[i]);
                    card.write32(R+0x70+8*i,flips[i]);
                }
                card.write32(R+0x50,x);card.write32(R+0x54,y);
                card.write32(R+0x58,w);card.write32(R+0x5c,h);
                card.write32(R+0x68,2);
                for(unsigned j=0;j<h;++j)for(unsigned b=0;b<w*bytes;++b) {
                    auto &v=ref[base+(j+y)*pitch+x*bytes+b];
                    const unsigned shift=8*(b%bytes);
                    v=uint8_t((v|(masks[j&7]>>shift))^(flips[j&7]>>shift));
                }
                good+=!memcmp(fb,ref.data(),ref.size());
                bool ok=card.take_fb_dirty_rows(spans) && spans.size()==h;
                for(unsigned j=0;ok && j<h;++j)
                    ok=spans[j].y==j+y && spans[j].x0==x && spans[j].x1==x+w;
                dirty+=ok;
            }
        }
        // A write may straddle the beginning or end of the visible
        // screen. Byte ranges remain absolute while spans clip to the mode.
        constexpr unsigned fb=Machine::kFbBase+base,pitch=W*4+7;
        card.jit_mark_fb_write(fb-8,8);
        chk("gfx: hidden bytes have no spans",card.take_fb_dirty_rows(spans),false);
        card.jit_mark_fb_write(fb-4,9);
        uint32_t lo=0,hi=0;
        chk("gfx: absolute damage",card.take_fb_dirty(lo,hi) && lo==base-4 && hi==base+5,1);
        chk("gfx: first row clipped",card.take_fb_dirty_rows(spans) && spans.size()==1 &&
            spans[0].y==0 && spans[0].x0==0 && spans[0].x1==2,1);
        card.mark_fb_rect(fb+pitch*3+12,pitch,68,5);
        bool direct=card.take_fb_dirty_rows(spans) && spans.size()==5;
        for(unsigned j=0;direct && j<5;++j)
            direct=spans[j].y==3+j && spans[j].x0==3 && spans[j].x1==20;
        chk("gfx: accelerated spans start at display offset",direct,1);
        card.mark_fb_rect(fb-4,pitch,12,2);
        chk("gfx: clipped multirow damage",card.take_fb_dirty_rows(spans) && spans.size()==2 &&
            spans[0].y==0 && spans[0].x0==0 && spans[0].x1==2 &&
            spans[1].y==1 && spans[1].x0==0 && spans[1].x1==2,1);
        card.jit_mark_fb_write(fb+(H-1)*pitch+4*W-1,80);
        chk("gfx: last row clipped",card.take_fb_dirty_rows(spans) && spans.size()==1 &&
            spans[0].y==H-1 && spans[0].x0==W-1 && spans[0].x1==W,1);
        chk("gfx: patterned fill bytes and guards",good,1203);
        chk("gfx: patterned fill exact dirty rows",dirty,1203);
    }

    Machine mc(16u << 20);          // 16 MB is plenty for a bus test

    // ---- memory map ------------------------------------------------------
    mc.write32(Machine::kRamBase + 0x100, 0xDEADBEEF);
    chk("DRAM read back", mc.read32(Machine::kRamBase + 0x100), 0xDEADBEEF);

    mc.write32(Machine::kFbBase + 0x40, 0x11223344);
    chk("framestore read back", mc.read32(Machine::kFbBase + 0x40), 0x11223344);

    // ROM is read-only: a write must not take, and must not crash.
    mc.write32(0x200, 0xFFFFFFFF);
    chk("ROM write ignored", mc.read32(0x200), 0);

    // Unmapped space reads 0 and swallows writes. It must NOT abort - MMU page
    // walks read without an Access* and could not report a fault if it did.
    // Immediately after VRAM is the HAL page; choose the following page, which
    // is deliberately a gap in the ARMv7 physical map.
    const uint32_t unmapped = Machine::kFbBase + Machine::kFbSize + 0x1000;
    mc.write32(unmapped, 0x12345678);
    chk("unmapped reads 0", mc.read32(unmapped), 0);

    // ---- host_ptr --------------------------------------------------------
    chk("host_ptr in DRAM",      mc.host_ptr(Machine::kRamBase + 0x100) != nullptr, 1);
    chk("host_ptr in framestore", mc.host_ptr(Machine::kFbBase) != nullptr, 1);
    chk("host_ptr NOT device page", mc.host_ptr(kHalPagePhys) == nullptr, 1);
    chk("host_ptr NOT unmapped",  mc.host_ptr(unmapped) == nullptr, 1);
    // No ROM is loaded, so the ROM window has no backing and must not hand out
    // a pointer into an empty vector.
    chk("host_ptr NOT empty ROM", mc.host_ptr(0) == nullptr, 1);

    // ---- HAL page identity ----------------------------------------------
    chk("HAL ID",      mc.read32(kHalPagePhys + HALR_ID), kHalPageId);
    chk("HAL VERSION", mc.read32(kHalPagePhys + HALR_VERSION), kHalPageVersion);
    chk("HAL fb phys", mc.read32(kHalPagePhys + HALR_VIDEO_FB_PHYS), Machine::kFbBase);
    chk("HAL fb size", mc.read32(kHalPagePhys + HALR_VIDEO_FB_SIZE), Machine::kFbSize);
    // The emulator must publish the DRAM size it backs so the HAL declares
    // exactly that. 16 MB here; page-rounded, so read it back exactly.
    chk("HAL RAM size", mc.read32(kHalPagePhys + HALR_RAM_SIZE), 16u << 20);

    mc.hal().set_host_mode(2560, 1440, 75);
    chk("HAL monitor W",  mc.read32(kHalPagePhys + HALR_MONITOR_W), 2560);
    chk("HAL monitor H",  mc.read32(kHalPagePhys + HALR_MONITOR_H), 1440);
    chk("HAL monitor Hz", mc.read32(kHalPagePhys + HALR_MONITOR_HZ), 75);

    // DRAM must not reach the framestore window - the constructor guards it, so
    // the top of a max-legal RAM must still land below kFbBase.
    chk("RAM window clears framestore", (Machine::kRamBase + (16u << 20)) <= Machine::kFbBase, 1);
    chk("ARMv7 RAM window is 2 GB", Machine::kFbBase - Machine::kRamBase, 2u << 30);

    // 2 GB is the viewer's default. The A9 SDRAM alias at 0x30000000 must not
    // steal the HAL / framestore / KGX windows that sit at 0x9x000000.
    {
        Machine maxram(2048u << 20);
        chk("2GB HAL ID still device", maxram.read32(kHalPagePhys + HALR_ID), kHalPageId);
        chk("2GB HAL not host_ptr", maxram.host_ptr(kHalPagePhys) == nullptr, 1);
        maxram.write32(Machine::kFbBase + 0x80, 0xA5A5A5A5u);
        chk("2GB framestore not DRAM alias", maxram.read32(Machine::kFbBase + 0x80), 0xA5A5A5A5u);
        chk("2GB DRAM below FB distinct",
            maxram.read32(Machine::kRamBase + 0x80) != 0xA5A5A5A5u, 1);
    }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    {
        Machine board(Machine::kBoard4G);
        chk("4GB usable MiB",board.ram_bytes()>>20,3996);
        chk("extra HAL gap",board.read32(kHalPagePhys+HALR_RAM_AFTER_HAL)>>20,15);
        chk("extra NIC gap",board.read32(kHalPagePhys+HALR_RAM_AFTER_NIC)>>20,14);
        chk("extra high pages",board.read32(kHalPagePhys+HALR_RAM_HIGH)>>20,47);
        for(auto reg:{HALR_RAM_AFTER_HAL,HALR_RAM_AFTER_NIC,HALR_RAM_HIGH})
            chk("no extra bank on small board",mc.read32(kHalPagePhys+reg),0);
        for(auto end:{0x95000000u,0x96000000u,0xfff00000u}) {
            chk("last word covered",board.host_ram_span(end-4,4)!=nullptr,1);
            chk("no crossing allocation boundary",board.host_ram_span(end-4,8)==nullptr,1);
        }
        chk("4GB HAL",board.read32(kHalPagePhys+HALR_ID),kHalPageId);
        chk("upper MiB",board.read32(kHalPagePhys+HALR_RAM_UPPER)>>20,1632);
        chk("lower MiB",board.read32(kHalPagePhys+HALR_RAM_LOWER)>>20,240);
        const uint32_t ends[]={0x01000000,0x03800000,0x0ffffffc,0x10000000,
                               0x8ffffffc,0x96000000,0xfbfffffc,
                               0x94100000,0x94fffffc,0x95200000,0x95fffffc,
                               0xfd000000,0xffeffffc};
        // Copyright (c) RISC OS Technologies 2026. All rights reserved.
        for (auto a:ends) chk("RAM starts zeroed",board.read32(a),0);
        for (auto a:ends) board.write32(a,~a);
        board.write32(Machine::kFbBase,0x12345678);
        chk("A9 range ordinary RAM",board.jit_code_pending(),0);
        for (auto a:ends) {
            chk("distinct bank",board.read32(a),~a);
            chk("bank pointer",board.host_ptr_mut(a)!=nullptr,1);
            chk("JIT RAM",board.jit_direct_ram(a,true)==Bus::DirectRam::Slice,1);
            board.jit_mark_code_page(a);
            chk("JIT code protected",board.jit_direct_ram(a,true)==Bus::DirectRam::None,1);
            board.write32(a,a);
            chk("JIT invalidation",board.jit_code_dirty_and_clear(),1);
        }
        for(auto a:{0u,0x00fffffcu,0x90000000u,0x94000000u,0x940ffffcu,
                    0x95000000u,0x95100000u,0x951ffffcu,0xfc000000u,
                    0xfcfffffcu,0xfff00000u,0xfffffffcu})
            chk("device or ROM",board.jit_direct_ram(a,false)==Bus::DirectRam::None,1);
    }

    // The page is WORD ONLY. Sub-word access must read 0 rather than alias part
    // of a word - a guest that got a plausible-looking byte back would be much
    // harder to debug than one that got nothing.
    chk("HAL byte read is 0",     mc.read8(kHalPagePhys + HALR_ID), 0);
    chk("HAL halfword read is 0", mc.read16(kHalPagePhys + HALR_ID), 0);

    // ---- interrupts ------------------------------------------------------
    chk("no IRQ at reset", mc.irq_pending(), 0);
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Simulate a synchronous file transfer while the 100 Hz guest
    // timer is running. Reading a pending IRQ must not consume ticks.
    {
        auto &timer=mc.hal();
        timer.write(HALR_IRQ_ENABLE,HAL_IRQ_TIMER);
        timer.write(HALR_TIMER_PERIOD,10000);
        usleep(45000);
        for(unsigned i=0;i<8;++i)timer.tick();
        unsigned count=0;
        for(;count<4;++count) {
            if(!(timer.read(HALR_IRQ_STATUS)&HAL_IRQ_TIMER))break;
            timer.write(HALR_IRQ_ACK,HAL_IRQ_TIMER);
        }
        chk("100 Hz ticks survive a blocked transfer",count,4);
        timer.write(HALR_TIMER_PERIOD,0);
        timer.write(HALR_IRQ_ACK,HAL_IRQ_TIMER);
        chk("disabled timer stays quiet",timer.read(HALR_IRQ_STATUS)&HAL_IRQ_TIMER,0);
        timer.write(HALR_TIMER_PERIOD,1000000);
        chk("reprogrammed timer drops backlog",timer.read(HALR_IRQ_STATUS)&HAL_IRQ_TIMER,0);
        timer.write(HALR_TIMER_PERIOD,0);
        timer.write(HALR_IRQ_DISABLE,HAL_IRQ_TIMER);
    }

    mc.hal().raise(HAL_IRQ_INPUT);
    chk("raw set, masked off", mc.irq_pending(), 0);          // not enabled yet
    chk("IRQ_RAW shows it", mc.read32(kHalPagePhys + HALR_IRQ_RAW) & HAL_IRQ_INPUT, HAL_IRQ_INPUT);
    mc.write32(kHalPagePhys + HALR_IRQ_ENABLE, HAL_IRQ_INPUT);
    chk("enabled -> pending", mc.irq_pending(), 1);
    chk("IRQ_STATUS masked", mc.read32(kHalPagePhys + HALR_IRQ_STATUS), HAL_IRQ_INPUT);
    mc.write32(kHalPagePhys + HALR_IRQ_ACK, HAL_IRQ_INPUT);
    chk("ack clears", mc.irq_pending(), 0);
    mc.write32(kHalPagePhys + HALR_IRQ_DISABLE, HAL_IRQ_INPUT);
    chk("disable clears mask", mc.read32(kHalPagePhys + HALR_IRQ_ENABLE) & HAL_IRQ_INPUT, 0);

    // ---- 64-bit counter --------------------------------------------------
    // Reading LO must latch HI, so the pair is consistent even if the counter
    // carries between the two reads.
    uint32_t lo = mc.read32(kHalPagePhys + HALR_COUNTER64_LO);
    uint32_t hi = mc.read32(kHalPagePhys + HALR_COUNTER64_HI);
    (void) lo;
    chk("counter HI latched (0 early on)", hi, 0);
    uint32_t lo2 = mc.read32(kHalPagePhys + HALR_COUNTER64_LO);
    chk("counter advances", lo2 >= lo, 1);

    // ---- NVRAM -----------------------------------------------------------
    chk("NVRAM size", mc.read32(kHalPagePhys + HALR_NVRAM_SIZE), 256);
    mc.write32(kHalPagePhys + HALR_NVRAM_ADDR, 0x10);
    mc.write32(kHalPagePhys + HALR_NVRAM_DATA, 0xAB);
    mc.write32(kHalPagePhys + HALR_NVRAM_DATA, 0xCD);
    chk("NVRAM addr auto-incremented", mc.read32(kHalPagePhys + HALR_NVRAM_ADDR), 0x12);
    mc.write32(kHalPagePhys + HALR_NVRAM_ADDR, 0x10);
    chk("NVRAM byte 0 read back", mc.read32(kHalPagePhys + HALR_NVRAM_DATA), 0xAB);
    chk("NVRAM byte 1 read back", mc.read32(kHalPagePhys + HALR_NVRAM_DATA), 0xCD);

    // RTCDevice's declared BCD format has no PCF8583 weekday/year flag bits
    // in its day/month fields. Also keep following the host after RTC writes.
    {
        const std::time_t now = std::time(nullptr);
        std::tm utc{};
        gmtime_r(&now, &utc);
        auto bcd = [](int n) { return (n / 10) * 16 + n % 10; };
        mc.write32(kHalPagePhys + HALR_NVRAM_ADDR, 4);
        chk("RTC plain BCD day", mc.read32(kHalPagePhys + HALR_NVRAM_DATA), bcd(utc.tm_mday));
        chk("RTC plain BCD month", mc.read32(kHalPagePhys + HALR_NVRAM_DATA), bcd(utc.tm_mon + 1));
        mc.write32(kHalPagePhys + HALR_NVRAM_ADDR, 0);
        mc.write32(kHalPagePhys + HALR_NVRAM_DATA, 0xA5);
        for (int i = 0; i < 6; ++i) mc.write32(kHalPagePhys + HALR_NVRAM_DATA, 0);
        mc.write32(kHalPagePhys + HALR_NVRAM_ADDR, 4);
        chk("RTC write cannot freeze host date", mc.read32(kHalPagePhys + HALR_NVRAM_DATA), bcd(utc.tm_mday));
        const char *old_tz = std::getenv("TZ");
        const bool had_tz = old_tz != nullptr;
        const std::string saved_tz = old_tz ? old_tz : "";
        setenv("TZ", "XST-5:45", 1); tzset();
        mc.write32(kHalPagePhys + HALR_NVRAM_ADDR, 0xCB);
        chk("host quarter-hour timezone", mc.read32(kHalPagePhys + HALR_NVRAM_DATA), 23);
        setenv("TZ", "XST5", 1); tzset();
        mc.write32(kHalPagePhys + HALR_NVRAM_ADDR, 0xCB);
        chk("host negative timezone", mc.read32(kHalPagePhys + HALR_NVRAM_DATA), (uint8_t)-20);
        mc.write32(kHalPagePhys + HALR_NVRAM_ADDR, 0x2C); // logical &DC -> physical &2C
        mc.write32(kHalPagePhys + HALR_NVRAM_DATA, 0xD5);
        mc.write32(kHalPagePhys + HALR_NVRAM_ADDR, 0x2C);
        chk("host DST preserves clock display flags", mc.read32(kHalPagePhys + HALR_NVRAM_DATA), 0x55);
        mc.write32(kHalPagePhys + HALR_NVRAM_ADDR, 0x1C); // unrelated logical &CC
        mc.write32(kHalPagePhys + HALR_NVRAM_DATA, 0x90);
        mc.write32(kHalPagePhys + HALR_NVRAM_ADDR, 0x1C);
        chk("clock sync preserves unrelated CMOS", mc.read32(kHalPagePhys + HALR_NVRAM_DATA), 0x90);
        if (had_tz) setenv("TZ", saved_tz.c_str(), 1); else unsetenv("TZ");
        tzset();
    }

    // RISC OS calls this VduCMOS, logical &85, monitor type in bits 2..6. Every
    // kernel CMOS access goes through MangleCMOSAddress (Kernel/s/PMF/i2cutils):
    // physical = logical + &40, wrapping &100+ down to &10..&3F. So the byte the
    // HAL sees is &C5 - NOT &85, and not &45. New files default to EDID (16);
    // existing files preserve their user-selected value.
    {
        char path[] = "/tmp/iyonixvm-nvram-XXXXXX";
        int fd = mkstemp(path);
        if (fd >= 0) { close(fd); unlink(path); }
        Machine fresh(16u << 20);
        chk("NVRAM new file detected", fresh.hal().nvram_load(path), 0);
        // Hdr:CMOS DBTBCMOS &10, BootEnableCMOSBit 1<<4. The HAL
        // receives the remapped physical CMOS address (&10 + &40).
        fresh.write32(kHalPagePhys + HALR_NVRAM_ADDR, 0x50);
        chk("NVRAM new machine enables boot", fresh.read32(kHalPagePhys + HALR_NVRAM_DATA) & 0x10, 0x10);
        fresh.write32(kHalPagePhys + HALR_NVRAM_ADDR, 0x50);
        fresh.write32(kHalPagePhys + HALR_NVRAM_DATA, 0); // user chooses NoBoot
        fresh.write32(kHalPagePhys + HALR_NVRAM_ADDR, 0xC5);
        chk("NVRAM new machine seeds auto monitor", (fresh.read32(kHalPagePhys + HALR_NVRAM_DATA) & 0x7C) >> 2, 31);
        fresh.write32(kHalPagePhys + HALR_NVRAM_ADDR, 0xC5);
        fresh.write32(kHalPagePhys + HALR_NVRAM_DATA, 2u << 2); // kernel factory VGA reset
        fresh.write32(kHalPagePhys + HALR_NVRAM_ADDR, 0xC5);
        chk("NVRAM factory reset keeps auto monitor", (fresh.read32(kHalPagePhys + HALR_NVRAM_DATA) & 0x7C) >> 2, 31);
        fresh.write32(kHalPagePhys + HALR_NVRAM_ADDR, 0xC5);
        fresh.write32(kHalPagePhys + HALR_NVRAM_DATA, 5u << 2);
        Machine existing(16u << 20);
        chk("NVRAM existing file detected", existing.hal().nvram_load(path), 1);
        existing.write32(kHalPagePhys + HALR_NVRAM_ADDR, 0x50);
        chk("NVRAM existing NoBoot retained", existing.read32(kHalPagePhys + HALR_NVRAM_DATA) & 0x10, 0);
        existing.write32(kHalPagePhys + HALR_NVRAM_ADDR, 0xC5);
        chk("NVRAM existing monitor retained", (existing.read32(kHalPagePhys + HALR_NVRAM_DATA) & 0x7C) >> 2, 5);
        unlink(path);
    }

    // ---- video mode commit ----------------------------------------------
    // Width and height latch; only the stride write commits.
    mc.write32(kHalPagePhys + HALR_VIDEO_WIDTH, 1920);
    mc.write32(kHalPagePhys + HALR_VIDEO_HEIGHT, 1080);
    chk("uncommitted: width still 0", mc.fb_width(), 0);
    mc.write32(kHalPagePhys + HALR_VIDEO_STRIDE, 1920 * 4);
    chk("committed width",  mc.fb_width(), 1920);
    chk("committed height", mc.fb_height(), 1080);
    chk("committed stride", mc.fb_stride(), 1920 * 4);

    // A short stride is raised to the minimum rather than accepted - otherwise
    // the renderer walks off the end of every scanline. The minimum is ONE
    // byte per pixel (8bpp), not four: RISC OS runs its boot console in 8bpp,
    // and clamping up to w*4 there makes the renderer read four scanlines as
    // a single row.
    mc.write32(kHalPagePhys + HALR_VIDEO_WIDTH, 640);
    mc.write32(kHalPagePhys + HALR_VIDEO_HEIGHT, 480);
    mc.write32(kHalPagePhys + HALR_VIDEO_STRIDE, 4);
    chk("short stride raised to 8bpp", mc.fb_stride(), 640);

    // The stride the guest commits determines the depth we render at.
    mc.write32(kHalPagePhys + HALR_VIDEO_STRIDE, 640);         // 8bpp
    chk("8bpp stride kept",  mc.fb_stride(), 640);
    chk("8bpp depth",        mc.fb_bpp(),    8);
    mc.write32(kHalPagePhys + HALR_VIDEO_STRIDE, 640 * 2);     // 16bpp
    chk("16bpp depth",       mc.fb_bpp(),    16);
    mc.write32(kHalPagePhys + HALR_VIDEO_STRIDE, 640 * 4);     // 32bpp
    chk("32bpp stride kept", mc.fb_stride(), 640 * 4);
    chk("32bpp depth",       mc.fb_bpp(),    32);

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Compare both the bounding byte range and every displayed pixel span.
    {
        std::vector<Machine::FbDirtySpan> ref, got;
        mc.take_fb_dirty_rows(ref);
        unsigned seed=19;
        auto rnd=[&]() { return seed=seed*1664525u+1013904223u; };
        bool equal=true;
        for (unsigned trial=0; trial<512; ++trial) {
            unsigned saved=seed;
            uint32_t oldlo=0,oldhi=0;
            for (unsigned pass=0; pass<2; ++pass) {
                seed=saved;
                for (unsigned k=0;k<7;++k) {
                    unsigned pitch=trial%5?2560:2592;
                    unsigned y=rnd()%480, x=rnd()%2304;
                    unsigned rows=1+rnd()%(480-y), bytes=1+rnd()%((trial%7)?(2560-x):768);
                    unsigned addr=Machine::kFbBase+y*pitch+x;
                    if (pass) mc.mark_fb_rect(addr,pitch,bytes,rows);
                    else for(unsigned j=0;j<rows;++j) mc.jit_mark_fb_write(addr+j*pitch,bytes);
                }
                uint32_t lo=0,hi=0;
                equal &= mc.take_fb_dirty(lo,hi);
                if (!pass) { oldlo=lo; oldhi=hi; mc.take_fb_dirty_rows(ref); }
                else {
                    mc.take_fb_dirty_rows(got);
                    equal &= lo==oldlo && hi==oldhi && ref.size()==got.size();
                    for (size_t j=0;j<ref.size() && j<got.size();++j)
                        equal &= ref[j].y==got[j].y && ref[j].x0==got[j].x0 && ref[j].x1==got[j].x1;
                }
            }
        }
        chk("512 overlapping display span comparisons",equal,1);
        mc.write32(kHalPagePhys + HALR_VIDEO_STRIDE, 640*2);
        mc.write32(kHalPagePhys + HALR_VIDEO_STRIDE, 640*4);
    }

    // The host renderer consumes framebuffer dirtiness by scanline rather than
    // uploading the entire 8 MB 1920x1080 image every refresh.
    uint32_t dirty_lo = 0, dirty_hi = 0;
    chk("mode change dirties framebuffer", mc.take_fb_dirty(dirty_lo, dirty_hi), 1);
    chk("initial dirty range is full", dirty_hi, Machine::kFbSize);
    mc.write32(Machine::kFbBase + 1234, 0xAABBCCDD);
    chk("pixel write dirties framebuffer", mc.take_fb_dirty(dirty_lo, dirty_hi), 1);
    chk("pixel dirty low", dirty_lo, 1234);
    chk("pixel dirty high", dirty_hi, 1238);
    chk("dirty range consumed", mc.take_fb_dirty(dirty_lo, dirty_hi), 0);
    if (uint8_t *p = mc.host_ptr_mut(Machine::kFbBase + 2000)) *p = 0x5A;
    static_cast<Bus &>(mc).jit_note_write(Machine::kFbBase + 2000);
    chk("JIT framestore write dirties", mc.take_fb_dirty(dirty_lo, dirty_hi), 1);
    chk("JIT dirty low", dirty_lo, 2000);
    chk("JIT dirty high", dirty_hi, 2001);

    // Out-of-range geometry is REFUSED, leaving the previous mode intact.
    mc.write32(kHalPagePhys + HALR_VIDEO_WIDTH, 99999);
    mc.write32(kHalPagePhys + HALR_VIDEO_HEIGHT, 99999);
    mc.write32(kHalPagePhys + HALR_VIDEO_STRIDE, 4);
    chk("bad mode refused, width kept", mc.fb_width(), 640);

    // The largest in-range mode DOES fit: 4096x2560 at the minimum stride is
    // 40 MB against a 64 MB framestore, so it must be accepted.
    mc.write32(kHalPagePhys + HALR_VIDEO_WIDTH, 4096);
    mc.write32(kHalPagePhys + HALR_VIDEO_HEIGHT, 2560);
    mc.write32(kHalPagePhys + HALR_VIDEO_STRIDE, 4096 * 4);
    chk("largest in-range mode accepted", mc.fb_width(), 4096);

    // Overflow is reachable only through an oversized STRIDE, since w*h alone
    // cannot exceed the framestore within the dimension limits. 32768 x 2560
    // is 80 MB, so this must be refused and the previous mode kept.
    mc.write32(kHalPagePhys + HALR_VIDEO_WIDTH, 4096);
    mc.write32(kHalPagePhys + HALR_VIDEO_HEIGHT, 2560);
    mc.write32(kHalPagePhys + HALR_VIDEO_STRIDE, 32768);
    chk("oversized stride refused", mc.fb_stride(), 4096 * 4);

    mc.write32(kHalPagePhys + HALR_VIDEO_ENABLE, 1);
    chk("video enabled", mc.fb_enabled(), 1);

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Cross-check sparse bulk writes against the ordinary word path.
    {
        Machine pages(16u << 20);
        Bus &bus=pages;
        const uint32_t base=Machine::kRamBase+0x20000;
        std::vector<uint32_t> ref,got;
        auto compare=[&](uint32_t start,uint32_t bytes){
            if(bytes)for(uint32_t p=start&~3u;p<start+bytes;p+=4)bus.jit_note_write(p);
            const bool dirty=pages.jit_code_dirty_and_clear();
            ref.clear();got.clear();
            const bool complete=pages.jit_take_dirty_pages(ref);
            bus.jit_note_write_range(start,bytes);
            const bool bulk=pages.jit_code_dirty_and_clear();
            return dirty==bulk && pages.jit_take_dirty_pages(got)==complete && ref==got;
        };
        for(unsigned page:{0u,1u,7u,15u})for(unsigned word:{0u,3u,511u,1023u})
            pages.jit_mark_code_page(base+page*4096+word*4);
        unsigned passed=0;
        for(unsigned n=0;n<512;++n)
            passed+=compare(base+(n*97)%8192,(n*433)%65539);
        chk("mixed code and data write spans",passed,512);
        chk("unaligned last byte reaches code",compare(base+5,4092),1);
        chk("two partial instruction words",compare(base+4095,2) && got.size()==2,1);
        chk("unwritten tail remains clean",compare(base+16,2028) && got.empty(),1);
        for(unsigned n=0;n<66;++n)pages.jit_mark_code_page(base+n*4096);
        chk("dirty list overflow still forces flush",compare(base,66*4096),1);
        pages.jit_reset_code_pages();
        chk("code map reset for bulk write",compare(base+3,2u<<20) && got.empty(),1);
    }

    // ---- self-modifying code --------------------------------------------
    chk("clean initially", mc.jit_code_dirty_and_clear(), 0);
    mc.write32(Machine::kRamBase + 0x8000, 0);
    chk("write to unmarked page is clean", mc.jit_code_dirty_and_clear(), 0);
    mc.jit_mark_code_page(Machine::kRamBase + 0x8000);
    mc.write32(Machine::kRamBase + 0x8000, 0xE1A00000);
    chk("write to marked page is dirty", mc.jit_code_dirty_and_clear(), 1);
    chk("dirty flag cleared by read", mc.jit_code_dirty_and_clear(), 0);
    // The framestore must never be treated as code: it is written every frame.
    mc.jit_mark_code_page(Machine::kFbBase);
    mc.write32(Machine::kFbBase, 0x12345678);
    chk("framestore write never dirty", mc.jit_code_dirty_and_clear(), 0);
    mc.jit_mark_code_page(Machine::kRamBase + 0x8000);
    mc.jit_reset_code_pages();
    mc.write32(Machine::kRamBase + 0x8000, 0);
    chk("reset forgets marked pages", mc.jit_code_dirty_and_clear(), 0);

    // ---- input event FIFO ---------------------------------------------
    // Empty FIFO reads 0, level = 0.
    chk("input empty read",   mc.read32(kHalPagePhys + HALR_INPUT_EVENT), 0);
    chk("input empty level",  mc.read32(kHalPagePhys + HALR_INPUT_LEVEL), 0);

    // Push one key-down and read it back through the register interface.
    mc.hal().push_key(true, 0x47);
    chk("input level after 1 key", mc.read32(kHalPagePhys + HALR_INPUT_LEVEL), 1);
    chk("input key-down event",    mc.read32(kHalPagePhys + HALR_INPUT_EVENT),
        HALIN_KEY | (1u << 16) | 0x47u);
    chk("input drained level",     mc.read32(kHalPagePhys + HALR_INPUT_LEVEL), 0);
    chk("input drained read",      mc.read32(kHalPagePhys + HALR_INPUT_EVENT), 0);

    // Push a pointer move (two events) then a button, drain in order.
    mc.hal().push_pointer_move(100, 200);
    mc.hal().push_pointer_button(0, true);
    chk("input level 3 events",   mc.read32(kHalPagePhys + HALR_INPUT_LEVEL), 3);
    chk("input ptr X",            mc.read32(kHalPagePhys + HALR_INPUT_EVENT),
        HALIN_PTR_X | 100u);
    chk("input ptr Y",            mc.read32(kHalPagePhys + HALR_INPUT_EVENT),
        HALIN_PTR_Y | 200u);
    chk("input ptr btn0 down",    mc.read32(kHalPagePhys + HALR_INPUT_EVENT),
        HALIN_PTR_BTN | (1u << 16));

    // Push overflow: fill and then some. Oldest should be dropped, not the
    // newest, so the last event we pushed must still be readable.
    for (int i = 0; i < 300; i++) mc.hal().push_key(true, (uint16_t) (0x40 | (i & 0xF)));
    // Drain everything; last read should be a valid event (nonzero for key-down).
    uint32_t last = 0, drained = 0;
    while (true) {
        uint32_t e = mc.read32(kHalPagePhys + HALR_INPUT_EVENT);
        if (e == 0) break;
        last = e; drained++;
    }
    chk("overflow keeps latest",  (last & 0xFF000000u), HALIN_KEY);
    chk("overflow drained <=ring", drained <= 256, 1);

    // ---- display geometry is gated, on BOTH paths -------------------------
    // An earlier session had the geometry turn to nonsense mid-boot and could
    // not tell which writer did it, because the CoreV5TEGfx card path took its
    // latched registers unchecked. Both paths now go through commit_mode().
    {
        const uint32_t R = Machine::kKgxRegsPhys;
        // A good mode first, so there is something to corrupt.
        mc.write32(R + 0x18, 640); mc.write32(R + 0x1C, 480); mc.write32(R + 0x20, 640);
        mc.write32(R + 0x10, 1);                       // CTRL.ENABLE
        chk("gfx: good mode committed w", mc.fb_width(), 640);
        chk("gfx: good mode committed h", mc.fb_height(), 480);
        chk("gfx: 8bpp derived",          mc.fb_bpp(), 8);

        // The exact shape of the original corruption: a 30x30 "mode" with a
        // 640 stride, which is 21 bytes per pixel - not a depth that exists.
        mc.write32(R + 0x18, 30); mc.write32(R + 0x1C, 30); mc.write32(R + 0x20, 640);
        mc.write32(R + 0x10, 1);
        chk("gfx: implausible bpp rejected (w)", mc.fb_width(), 640);
        chk("gfx: implausible bpp rejected (h)", mc.fb_height(), 480);

        // The largest in-range mode at 32bpp is 4096x2560 = 40 MB, which FITS
        // the 64 MB framestore, so it must be accepted rather than rejected.
        mc.write32(R + 0x18, 4096); mc.write32(R + 0x1C, 2560); mc.write32(R + 0x20, 4096 * 4);
        mc.write32(R + 0x10, 1);
        chk("gfx: max in-range mode accepted", mc.fb_width(), 4096);

        // Overrunning the framestore therefore needs an outsized STRIDE, which
        // is caught before the bytes-per-pixel test: 32768 x 2560 is 83 MB.
        mc.write32(R + 0x20, 32768);
        mc.write32(R + 0x10, 1);
        chk("gfx: exceeds framestore rejected", mc.fb_width(), 4096);
        chk("gfx: stride unchanged by reject",  mc.fb_stride(), 4096u * 4u);

        // Below the minimum size.
        mc.write32(R + 0x18, 4); mc.write32(R + 0x1C, 4); mc.write32(R + 0x20, 16);
        mc.write32(R + 0x10, 1);
        chk("gfx: tiny rejected", mc.fb_width(), 4096);

        // A legitimate 32bpp mode still goes through.
        mc.write32(R + 0x18, 800); mc.write32(R + 0x1C, 600); mc.write32(R + 0x20, 3200);
        mc.write32(R + 0x10, 1);
        chk("gfx: 32bpp mode accepted", mc.fb_width(), 800);
        chk("gfx: 32bpp derived",       mc.fb_bpp(), 32);

        // FillRectangle arrives at the card already converted to top-down,
        // exclusive X/Y/W/H. Check a plain ECF row and an inversion row.
        mc.write32(R + 0x18, 16); mc.write32(R + 0x1C, 16); mc.write32(R + 0x20, 64);
        mc.write32(R + 0x10, 1);
        for (uint32_t y = 3; y < 6; y++) for (uint32_t x = 2; x < 5; x++)
            mc.write32(Machine::kFbBase + y * 64 + x * 4, 0x0F0F0F0Fu);
        mc.write32(R + 0x50, 2); mc.write32(R + 0x54, 3);
        mc.write32(R + 0x58, 3); mc.write32(R + 0x5C, 3);
        for (uint32_t i = 0; i < 8; i++) {
            const uint32_t ora = i == 1 ? 0u : 0xFFFFFFFFu;
            const uint32_t eor = i == 1 ? 0xFFFFFFFFu : ~0xAABBCCDDu;
            mc.write32(R + 0x6C + i * 8, ora);
            mc.write32(R + 0x70 + i * 8, eor);
        }
        mc.write32(R + 0x68, 2);
        chk("gfx: fill solid ECF", mc.read32(Machine::kFbBase + 3 * 64 + 2 * 4), 0xAABBCCDDu);
        chk("gfx: fill invert ECF", mc.read32(Machine::kFbBase + 4 * 64 + 2 * 4), 0xF0F0F0F0u);
        chk("gfx: fill pattern rows", mc.read32(Machine::kFbBase + 5 * 64 + 4 * 4), 0xAABBCCDDu);
        chk("gfx: fill stays inside", mc.read32(Machine::kFbBase + 3 * 64 + 5 * 4), 0u);

        // A size chosen to wrap in a narrow integer must be rejected without
        // touching VRAM.  The latches are deliberately left at a valid mode
        // and the guard pixel is checked after the malformed GO.
        mc.write32(Machine::kFbBase + 3 * 64 + 2 * 4, 0x12345678u);
        mc.write32(R + 0x50, 2); mc.write32(R + 0x54, 3);
        mc.write32(R + 0x58, 0xFFFFFFFFu); mc.write32(R + 0x5C, 2);
        mc.write32(R + 0x68, 2);
        chk("gfx: wrapped fill width rejected", mc.read32(Machine::kFbBase + 3 * 64 + 2 * 4), 0x12345678u);

        // Restore the mode the pointer checks below expect.
        mc.write32(R + 0x18, 640); mc.write32(R + 0x1C, 480); mc.write32(R + 0x20, 640);
        mc.write32(R + 0x10, 1);
    }

    // ---- hardware pointer overlay ----------------------------------------
    // The shape format is not ours to choose - it is whatever the RISC OS
    // kernel puts in the buffer whose physical address it hands the driver in
    // GraphicsV_UpdatePointer. Verified against the kernel sources:
    //   rows are 8 bytes apart          (vdupointer:812, ADD r11,r3,r5,LSL #3)
    //   2bpp, LOW bits are the LEFT px  (vdupointer:924, ANDS lr,r1,#3 / LSR #2)
    //   value 0 is transparent          (vdupointer:926, LDRNE only)
    //   1..3 index the pointer palette  (vdupointer:898, SWP_Palette-4)
    //   PointerWidth is BYTES, x4 = px  (vdupointer:806, MOV r4,r4,LSL #2)
    //   height is clamped to 32 rows    (vdupointer:794, CMP r5,#32/MOVGT)
    {
        const uint32_t shape = Machine::kRamBase + 0x2000;

        // Row 0: pixels 1,2,3,transparent. Row 1 (at +8): pixel 3 then blank.
        mc.write8(shape + 0, (uint8_t) (1u | (2u << 2) | (3u << 4)));
        mc.write8(shape + 8, 3u);
        // Row 32 would start at +256 - past the kernel's &100 shape buffer.
        mc.write8(shape + 256, 3u);

        const uint32_t R = Machine::kKgxRegsPhys;
        mc.write32(R + 0x40, 0x000000FFu);      // PAL1 = &00BBGGRR -> red
        mc.write32(R + 0x44, 0x0000FF00u);      // PAL2 -> green
        mc.write32(R + 0x48, 0x00FF0000u);      // PAL3 -> blue
        mc.write32(R + 0x2C, 10);               // X
        mc.write32(R + 0x30, 5);                // Y
        mc.write32(R + 0x34, shape);            // SHAPE (physical)
        mc.write32(R + 0x38, 1);                // WIDTH: 1 byte = 4 pixels
        mc.write32(R + 0x3C, 2);                // HEIGHT: 2 rows
        mc.write32(R + 0x28, 1);                // CTRL: enable

        const uint32_t W = 32, H = 48;
        std::vector<uint8_t> rgb((size_t) W * H * 3, 0x77);
        mc.composite_pointer(rgb, W, H);
        auto px = [&](uint32_t x, uint32_t y) {
            const uint8_t *p = rgb.data() + ((size_t) y * W + x) * 3;
            return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16);
        };

        chk("ptr px0 = PAL1",        px(10, 5), 0x0000FFu);
        chk("ptr px1 = PAL2",        px(11, 5), 0x00FF00u);
        chk("ptr px2 = PAL3",        px(12, 5), 0xFF0000u);
        chk("ptr px3 transparent",   px(13, 5), 0x777777u);
        chk("ptr row stride 8",      px(10, 6), 0xFF0000u);   // row 1 came from +8
        chk("ptr width limits row",  px(11, 6), 0x777777u);
        chk("ptr leaves rest alone", px(0, 0),  0x777777u);

        // Height beyond the buffer must be clamped, not read into the next
        // shape: ask for 40 rows and row 32 must stay untouched.
        mc.write32(R + 0x3C, 40);
        std::fill(rgb.begin(), rgb.end(), 0x77);
        mc.composite_pointer(rgb, W, H);
        chk("ptr height clamped to 32", px(10, 5 + 32), 0x777777u);
        mc.write32(R + 0x3C, 2);

        // The same overlay into a BGRA8 buffer, which is what the viewer
        // actually uploads. Same shape, same palette, different byte order -
        // if these disagree the window and the headless dumper disagree.
        {
            std::vector<uint8_t> b((size_t) W * H * 4, 0x77);
            mc.composite_pointer(b, W, H, 4, /*R*/2, /*G*/1, /*B*/0);
            auto bp = [&](uint32_t x, uint32_t y) {
                const uint8_t *p = b.data() + ((size_t) y * W + x) * 4;
                // read back as 0xBBGGRR to compare with the RGB expectations
                return (uint32_t) p[2] | ((uint32_t) p[1] << 8) | ((uint32_t) p[0] << 16);
            };
            chk("bgra: px0 = PAL1",      bp(10, 5), 0x0000FFu);
            chk("bgra: px1 = PAL2",      bp(11, 5), 0x00FF00u);
            chk("bgra: px2 = PAL3",      bp(12, 5), 0xFF0000u);
            chk("bgra: transparent kept", bp(13, 5), 0x777777u);
        }

        // Disabled pointer draws nothing at all.
        mc.write32(R + 0x28, 0);
        std::fill(rgb.begin(), rgb.end(), 0x77);
        mc.composite_pointer(rgb, W, H);
        chk("ptr disabled draws nothing", px(10, 5), 0x777777u);
    }

    printf("\ntest_machine: %d/%d passed%s\n", checks - fails, checks, fails ? "  <<< FAIL" : "");
    return fails ? 1 : 0;
}
