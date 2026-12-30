// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
#pragma once
#include "../core/arm/arm.h"
#include "../core/arm/cp15.h"
#include "../core/arm/mmu.h"
#include "../core/jit/jit.h"
#include "../machine/machine.h"
#include "../core/Graphics/plot_accel.h"
#include "../core/fbrender.h"
#include "../core/a15_jobs.h"
#ifdef A15_USB
#include "usb/bridge.h"
#endif
#include <arm_neon.h>
#include <atomic>
#include <mutex>
#include <thread>
#include <chrono>
#include <array>
#include <stdexcept>
namespace a15win {
using namespace corev5te;
struct Frame {
    unsigned width=0, height=0;
    uint64_t serial=0;
    std::vector<uint8_t> pixels;
};
struct Guest {
    Machine machine;
    HostFS3 fs;
    HostSwi hook{&fs};
    CP15 cp;
    MMU mmu{machine,cp};
    ARM cpu{machine};
    Jit jit;
    std::atomic<bool> stop{false}, reset{false}, failed{false}, capture{true};
    std::atomic<uint64_t> polls{0};
    std::mutex mutex;
    Frame ready, next;
    uint64_t counter=0;
    bool dirty=true;
    std::vector<uint8_t> pointer;
    int32_t px=0,py=0;
    uint32_t pw=0,ph=0;
    std::thread worker;
    explicit Guest(unsigned mb):machine(size_t(mb)<<20) {
        if(!jit.ok()) throw std::runtime_error("Windows could not allocate executable ARM64 JIT memory.");
        if(!machine.load_rom("riscos.rom")) throw std::runtime_error("Cannot read riscos.rom.");
        if(!permitted_path("HostFS/!Boot/!Run,feb")) throw std::runtime_error("Cannot read HostFS/!Boot/!Run,feb.");
        char folder[32768]{};
        if(!GetCurrentDirectoryA(sizeof folder,folder)) throw std::runtime_error("Cannot locate this desktop.");
        machine.nic().set_machine_identity(folder);
        machine.hal().set_host_mode(1920,1080,60);
        if(!machine.hal().nvram_load("nvram.bin")) throw std::runtime_error("CMOS data is missing or damaged.");
        fs.set_root("HostFS");
        cpu.set_cp15(&cp); cpu.set_mmu(&mmu); cpu.set_arch_v7(true);
        cpu.set_swi_hook([](uint32_t n,ARM& c,void* ctx) {
#ifdef A15_USB
            if(n==0x7b13f && a15usb::service(c)) return true;
#endif
            if(n==0x7b13f && a15jobs::service(c)) return true;
            return HostSwi::hook(n,c,ctx);
        },&hook);
        cpu.reset();
        if(auto entry=machine.softload_entry()) cpu.set_reg(15,entry);
        if(auto fix=machine.softload_ttbr_fixup()) cp.set_ttbr_fixup(fix);
        worker=std::thread([this]{loop();});
    }
    ~Guest() {
        stop=true;
        if(worker.joinable()) worker.join();
        machine.hal().nvram_save();
    }
    void restart() {
        a15jobs::stats={};
        cp.reset();
        if(auto fix=machine.softload_ttbr_fixup()) cp.set_ttbr_fixup(fix);
        machine.hal().reset(); machine.reset_graphics_accel(); cpu.reset();
        if(auto entry=machine.softload_entry()) cpu.set_reg(15,entry);
        jit.flush(); cpu.jit_clear_code_pages(); vfp_reset(); dirty=true;
    }
    void snapshot() {
        auto& m=machine;
        unsigned w=m.fb_width(), h=m.fb_height(), off=m.fb_offset(), stride=m.fb_stride(), bits=m.fb_bpp();
        if(!w || !h || w>4096 || h>2560 || uint64_t(off)+uint64_t(h)*stride>Machine::kFbSize) return;
        uint32_t lo,hi,ww=0,hh=0;
        int32_t x=0,y=0;
        std::vector<uint8_t> shape;
        m.pointer_rgba(shape,ww,hh,x,y);
        if(!m.take_fb_dirty(lo,hi) && !dirty && w==next.width && h==next.height &&
            x==px && y==py && ww==pw && hh==ph && shape==pointer) return;
        dirty=false; px=x; py=y; pw=ww; ph=hh; pointer.swap(shape);
        const auto& src=m.framestore();
        next.width=w; next.height=h;
        if(bits==32 && w%16==0 && stride>=w*4) {
            next.pixels.resize(size_t(w)*h*4);
            for(unsigned row=0;row<h;++row) {
                auto in=src.data()+off+size_t(row)*stride;
                auto out=next.pixels.data()+size_t(row)*w*4;
                for(unsigned col=0;col<w;col+=16) {
                    auto rgb=vld4q_u8(in+col*4);
                    std::swap(rgb.val[0],rgb.val[2]);
                    rgb.val[3]=vdupq_n_u8(255);
                    vst4q_u8(out+col*4,rgb);
                }
            }
        } else fb_to_bgra(src,off,w,h,stride,bits,next.pixels);
        m.composite_pointer(next.pixels,w,h,4,2,1,0);
        next.serial=++counter;
        std::lock_guard<std::mutex> guard(mutex);
        std::swap(ready,next);
    }
    void loop() noexcept {
        try {
            vfp_reset();
            while(!stop) {
                if(reset.exchange(false)) restart();
                jit.run(cpu,100000);
                machine.tick(); cpu.set_irq(machine.irq_pending());
                if(capture.exchange(false)) {
                    polls=machine.input_polls();
                    snapshot();
                }
            }
        } catch(...) { failed=true; }
    }
    bool fetch(Frame& displayed) {
        capture=true;
        std::lock_guard<std::mutex> guard(mutex);
        if(ready.serial<=displayed.serial) return false;
        std::swap(ready,displayed); return true;
    }
};
}
