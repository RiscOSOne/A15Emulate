// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
#include "../../Source/core/Graphics/draw_gpu.h"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>
#include <array>
#include <cstring>
#include <unistd.h>
#include "../../Source/core/arm/arm.h"
#include "../../Source/core/arm/cp15.h"
#include "../../Source/machine/machine.h"
#include "../../Source/core/Graphics/plot_accel.h"
using namespace corev5te;
static int checks=0,failed=0;
static void check(const char *name,bool pass) {
    ++checks;if(!pass)++failed;printf("  %s %s\n",pass?"ok  ":"FAIL",name);
}
static uint32_t word(std::ifstream &f) {
    uint32_t n=0;f.read(reinterpret_cast<char *>(&n),4);if(!f) {fprintf(stderr,"bad Draw oracle\n");exit(2);}return n;
}
struct CacheFenceDisabledMachine : Machine {
    using Machine::Machine;
    bool volatile_host_pointer(uint32_t) const override { return false; }
};
int main(int argc,char **argv) {
    const bool force_error=argc>1 && std::strcmp(argv[1],"--gpu-error")==0;
    if(force_error)setenv("CoreV5TE_TEST_DRAW_GPU_ERROR","1",1);
#ifndef __APPLE__
    printf("test_draw_accel: Metal unavailable on this platform (ROM fallback)\n");return 0;
#endif
    setenv("CoreV5TE_VDUWS","0x10001000",1);
    unsetenv("CoreV5TE_NO_DRAW_ACCEL");
    const bool no_cache_fence=argc>1 && std::strcmp(argv[1],"--no-cache-fence")==0;
    std::unique_ptr<Machine> machine=no_cache_fence?
        std::unique_ptr<Machine>(new CacheFenceDisabledMachine(16u<<20)):std::make_unique<Machine>(16u<<20);
    Machine &mc=*machine; ARM cpu(mc);
    char path[]="/tmp/corev5-draw-rom-XXXXXX";
    int fd=mkstemp(path);std::array<uint8_t,4096> rom{};
    check("test ROM prepared",fd>=0 && write(fd,rom.data(),rom.size())==(ssize_t)rom.size());
    if(fd>=0)close(fd);
    check("test ROM loaded",mc.load_rom(path));unlink(path);
    // Observe the stock Draw vector claim. Extra claims must suppress bypass.
    cpu.set_reg(0,0x20);cpu.set_reg(1,0x100);cpu.set_reg(2,0x10008000);
    plot_accel_swi(0x1f,cpu);
    std::ifstream input("tests/graphics/data/draw-native.bin",std::ios::binary);
    char magic[8];input.read(magic,8);
    const uint32_t count=word(input),width=word(input),height=word(input),colour=word(input);
    const uint32_t regs=Machine::kKgxRegsPhys,ws=0x10001000,base=0x10004000;
    mc.write32(regs+0x18,width);mc.write32(regs+0x1c,height);
    mc.write32(regs+0x20,width*4);mc.write32(regs+0x10,1);
    mc.write32(ws+0x050,0);mc.write32(ws+0x054,0);
    mc.write32(ws+0x058,width-1);mc.write32(ws+0x05c,height-1);
    mc.write32(ws+0x080,width-1);mc.write32(ws+0x084,height-1);
    mc.write32(ws+0x088,width*4);mc.write32(ws+0x098,1);mc.write32(ws+0x09c,1);
    mc.write32(ws+0x0c0,Machine::kFbBase);mc.write32(ws+0x0f0,0);mc.write32(ws+0x0f4,0);
    for(unsigned i=0;i<8;++i)mc.write32(ws+i*4,colour);
    mc.write32(ws+0x040,0x60);mc.write32(ws+0x1f0,0);
    for(uint32_t i=0;i<count;++i) {
        const uint32_t swi=word(input),style=word(input),length=word(input);
        uint32_t flat=0,has_matrix=0;
        if(magic[7]=='2') {
            flat=word(input);
            for(uint32_t offset:{0x50u,0x54u,0x58u,0x5cu,0xf0u,0xf4u})mc.write32(ws+offset,word(input));
            has_matrix=word(input);
            for(unsigned j=0;j<6;++j)mc.write32(base+0x2000+j*4,word(input));
        }
        for(uint32_t j=0;j<length;++j)mc.write32(base+j*4,word(input));
        for(unsigned j=0;j<8;++j)cpu.set_reg(j,0);
        cpu.set_reg(0,base);cpu.set_reg(1,style);
        cpu.set_reg(2,has_matrix?base+0x2000:0);cpu.set_reg(3,flat);
        check("native path accepted by accelerator",plot_accel_swi(swi,cpu));
    }
    const uint32_t runs=word(input);uint32_t offset=0;uint64_t mismatches=0;
    for(uint32_t i=0;i<runs;++i) {
        const uint32_t length=word(input),expected=word(input);
        for(uint32_t j=0;j<length;++j,++offset) {
            const uint32_t got=mc.read32(Machine::kFbBase+offset*4);
            if(got!=expected) {
                if(mismatches<8)printf("    pixel (%u,%u) got=%08x expected=%08x\n",offset%width,offset/width,got,expected);
                ++mismatches;
            }
        }
    }
    printf("    Native comparison: %u pixels, %llu mismatches\n",offset,(unsigned long long)mismatches);
    check("entire framebuffer matches native RO5 rasterization",offset==width*height && !mismatches);
    check(force_error?"failed batch recovered without GPU work":"each accepted path submitted real GPU work",
          draw_accel_gpu_submissions(mc)==(force_error?0:count));
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // The full contour intentionally exceeds all 192 clips. Each
    // slice owns a distinct small rectangle with gaps around it. A
    // reused clip, a shifted row or a missing slice changes the result.
    {
        constexpr unsigned pitch=176*4,rows=140;
        std::vector<uint8_t> actual(pitch*rows+256,0x39),expected=actual;
        std::shared_ptr<void> gpu;
        std::vector<DrawGpuEdge> edges{{0,0,44032,0,1},{44032,0,44032,35072,1},
            {44032,35072,0,35072,1},{0,35072,0,0,1}};
        bool accepted=true;
        for(unsigned n=0;n<192;++n) {
            DrawGpuParams p{128,pitch,rows,2+(n%16)*10,3+(n/16)*11,
                1+(n*7)%9,8,4,0,0xff224466,0};
            draw_cpu_raster(expected.data(),edges,p);
            accepted &= draw_gpu_raster(gpu,actual.data(),actual.size(),edges,p);
        }
        check("individual span clips and guards",accepted && actual==expected && !draw_gpu_pending(gpu));
        check("individual span completion accounting",draw_gpu_submissions(gpu)==(force_error?0u:192u));
    }
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Different edges within the same clip. Alternate spans and strokes
    // across a colour change and force the last run out via explicit flush.
    {
        constexpr unsigned stride=152*4, rows=72;
        std::vector<uint8_t> actual(stride*rows+256,0x67),expected=actual;
        std::shared_ptr<void> gpu;
        bool ok=true;
        for(unsigned i=0;i<180;++i) {
            unsigned k=i/45;
            int x=int(i%17)*7*256,y=int(i%11)*5*256;
            int w=9*256,h=10*256;
            DrawGpuParams p{128,stride,rows,4,3,132,64,4,0,0xff123456u+(i/67),k%2};
            std::vector<DrawGpuEdge> es{{x,y,x+w,y,1},{x+w,y,x+w,y+h,1},
                                        {x+w,y+h,x,y+h,1},{x,y+h,x,y,1}};
            draw_cpu_raster(expected.data(),es,p);
            ok &= draw_gpu_raster(gpu,actual.data(),unsigned(actual.size()),es,p);
        }
        draw_gpu_flush(gpu,actual.data());
        check("grouped contours preserve pixels and padding",ok && actual==expected);
        check("grouped replay counts",draw_gpu_submissions(gpu)==(force_error?0u:180u));
    }
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
#ifdef __APPLE__
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Exercise the shared framebuffer with different palettes and masks.
    // Case 0 fills the direct icon queue. Case 1 exhausts the upload slots
    // through overlap. Case 2 switches to a path after 256 grouped icons.
    // Case 3 checks the original limit for large packed sprites.
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Case 4 changes the palette on each repeated sprite. Case 5
    // edits one image nibble after the normal direct queue limit.
    for(unsigned mode=0;mode<6;++mode) {
        // Without grouping every icon consumes a buffer, as in case 1.
        if(mode!=1 && getenv("A15_NO_ICON_GROUPS"))continue;
        auto owner=mc.graphics_frame_owner();
        std::shared_ptr<void> gpu;
        if(!draw_gpu_bind_frame(gpu,owner,Machine::kFbSize))continue;
        constexpr unsigned pitch=128*4,rows=80,off=128;
        auto *target=owner.get();
        std::vector<uint8_t> saved(target,target+pitch*rows+256), expected=saved;
        bool accepted=true;
        const unsigned count=mode==4?768:mode==5?514:mode==0?384:mode==2?256:192;
        for(unsigned n=0;n<count;++n) {
            const unsigned x=4+(mode==1?0:(n%12)*10),y=8;
            DrawGpuParams p{off,pitch,rows,x,y,8,8,0,0,0,0};
            IconParams q{};
            q.sx=q.sy=65536;q.stride=4;q.mask=32;
            q.colours[1]=0x340000+n; q.colours[2]=0x008700+n;
            std::vector<uint8_t> pixels(mode==3?22000:64,0x21);
            for(unsigned j=0;j<32;++j) {
                unsigned odd=(j+(mode>=4?0:n/3))%2;
                pixels[32+j]=odd?0xf0:0x0f;
                unsigned pos=off+(rows-y-8+j/4)*pitch+4*(x+2*(j%4)+odd);
                uint32_t colour=q.colours[1+odd]|0xff000000u;
                memcpy(expected.data()+pos,&colour,4);
            }
            if(mode==5 && n==513) {
                pixels[0]=0x22;
                uint32_t colour=q.colours[2]|0xff000000u;
                memcpy(expected.data()+off+(rows-y-8)*pitch+4*x,&colour,4);
            }
            accepted &= icon_gpu_plot(gpu,target,Machine::kFbSize,p,q,pixels);
            std::fill(pixels.begin(),pixels.end(),0);
            if(n+1<count)accepted &= draw_gpu_pending(gpu);
        }
        if(mode==2) {
            accepted &= draw_gpu_pending(gpu);
            DrawGpuParams p{off,pitch,rows,4,8,16,16,4,0,0xff336699,0};
            std::vector<DrawGpuEdge> edges{{1024,2048,5120,2048,1},{5120,2048,5120,6144,1},
                {5120,6144,1024,6144,1},{1024,6144,1024,2048,1}};
            bool plotted=draw_gpu_raster(gpu,target,Machine::kFbSize,edges,p);
            accepted &= plotted!=force_error;
            if(plotted)draw_cpu_raster(expected.data(),edges,p);
            draw_gpu_flush(gpu,target);
        }
        check("bounded direct icon queue completion",accepted && !draw_gpu_pending(gpu));
        check("direct icon ordering, masks, replay and guards",!memcmp(target,expected.data(),saved.size()));
        std::copy(saved.begin(),saved.end(),target);
    }
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // A dense chain of masked rectangles with a different colour per
    // call. Change the source bytes partway through, then read back.
    for(unsigned count:{32u,33u,37u,518u,768u}) {
        if(getenv("A15_NO_ICON_GROUPS"))continue;
        auto owner=mc.graphics_frame_owner();
        std::shared_ptr<void> gpu;
        if(!draw_gpu_bind_frame(gpu,owner,Machine::kFbSize))continue;
        constexpr unsigned pitch=384*4,rows=257,off=1024;
        auto *target=owner.get();
        std::vector<uint8_t> saved(target,target+pitch*rows+256),expected=saved;
        bool accepted=true;
        for(unsigned i=0;i<count;++i) {
            unsigned x=(i*73)%289,y=(i*43)%234;
            DrawGpuParams p{off,pitch,rows,x,y,32,24,0,0,0,0};
            IconParams q{};q.sx=q.sy=65536;q.stride=16;q.mask=384;
            bool changed=count==518 && i==517;
            std::vector<uint8_t> src(768,0x11);
            std::fill(src.begin()+384,src.end(),changed?0xf0:0x0f);
            uint32_t colour=0xff000000u|(i+1);
            q.colours[1]=colour&0xffffff;
            for(unsigned dy=0;dy<24;++dy)for(unsigned dx=changed;dx<32;dx+=2)
                memcpy(expected.data()+off+(rows-y-24+dy)*pitch+(x+dx)*4,&colour,4);
            accepted &= icon_gpu_plot(gpu,target,Machine::kFbSize,p,q,src);
        }
        draw_gpu_flush(gpu,target);
        check("ordered sprite instances and replay",accepted && !draw_gpu_pending(gpu) &&
              !memcmp(target,expected.data(),saved.size()));
        std::copy(saved.begin(),saved.end(),target);
    }
    // Check the original mixed limit, the one-draw limit, an early
    // readback and a colour change after the ordinary batch limit.
    for(unsigned mode=0;mode<4;++mode) {
        const unsigned count=mode==0?192:mode==1?1024:mode==2?513:674;
        auto owner=mc.graphics_frame_owner();
        std::shared_ptr<void> gpu;
        if (draw_gpu_bind_frame(gpu,owner,Machine::kFbSize)) {
            constexpr unsigned bytes=Machine::kFbSize,stride=96*4,rows=80;
            auto *target=owner.get();
            std::vector<uint8_t> saved(target,target+stride*rows+256);
            auto expected=saved;
            DrawGpuParams p{128,stride,rows,10,3,62,65,4,0,0xffab3201u,0};
            std::vector<DrawGpuEdge> es{{512,512,15360,512,1},{15360,512,15360,12800,1},
                                        {15360,12800,512,12800,1},{512,12800,512,512,1}};
            bool ok=draw_gpu_raster(gpu,target,bytes,es,p);
            draw_cpu_raster(expected.data(),es,p);
            check("direct repeat rejects different base",!draw_gpu_raster(gpu,target+4,bytes,es,p));
            check("direct repeat rejects different length",!draw_gpu_raster(gpu,target,bytes-4,es,p));
            for (unsigned i=1;i<count;++i) {
                if ((mode==0 && i==96) || (mode==3 && i==673)) {p.colour^=0xffaa;draw_cpu_raster(expected.data(),es,p);}
                ok &= draw_gpu_pending(gpu) && draw_gpu_raster(gpu,target,bytes,es,p);
            }
            if(mode==2) {
                check("single draw pending before explicit readback",draw_gpu_pending(gpu));
                draw_gpu_flush(gpu,target);
            }
            check("direct repeat flush boundary",ok && !draw_gpu_pending(gpu));
            check("direct repeat colour and guards",!memcmp(target,expected.data(),saved.size()));
            check("direct repeat error accounting",draw_gpu_submissions(gpu)==(force_error?0u:count));
            std::copy(saved.begin(),saved.end(),target);
        }
    }
#endif
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Runs of identical paths interrupted by changes in clip, colour, rule,
    // stroke and geometry. Test the automatic flush after 192 guest calls.
    {
        constexpr unsigned stride=96*4, rows=80;
        std::vector<uint8_t> actual(stride*rows+256,0x31),expected=actual;
        std::shared_ptr<void> gpu;
        DrawGpuParams p{128,stride,rows,10,3,62,65,4,0,0xffab3201u,0};
        std::vector<DrawGpuEdge> es{{512,512,15360,512,1},{15360,512,15360,12800,1},
                                    {15360,12800,512,12800,1},{512,12800,512,512,1}};
        bool ok=true;
        for(unsigned i=0;i<192;++i) {
            if(i==24)p.left=3;
            if(i==48)p.colour^=0xffaa;
            if(i==72)p.stroke=1;
            if(i==96)p.rule=1;
            if(i==120)es[1].x1+=1280;
            if(i==144)p.stroke=0;
            if(i==168)p.colour^=0xffaa;
            draw_cpu_raster(expected.data(),es,p);
            ok &= draw_gpu_raster(gpu,actual.data(),unsigned(actual.size()),es,p);
        }
        check("repeat runs flush at the guest call limit",ok && !draw_gpu_pending(gpu));
        check("repeat transitions preserve pixels and guards",actual==expected);
        check("repeat completion accounting",draw_gpu_submissions(gpu)==(force_error?0u:192u));
        if(!force_error) {
            actual.assign(actual.size(),0x42);expected=actual;
            draw_cpu_raster(expected.data(),es,p);
            ok=draw_gpu_raster(gpu,actual.data(),unsigned(actual.size()),es,p);
            draw_gpu_flush(gpu,actual.data());
            check("new frame cannot reuse last path",ok && actual==expected);
        }
    }
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // A sparse desktop with intersecting icons, odd bounds, a nonzero
    // frame offset, padding and alternating mask bits across row bands.
    {
        constexpr unsigned pitch=1607*4,rows=903,off=132;
        std::vector<uint8_t> actual(pitch*rows+512);
        for(size_t i=0;i<actual.size();++i)actual[i]=uint8_t(i*13+(i>>10));
        auto expected=actual;
        std::shared_ptr<void> gpu;
        bool ok=true;
        for(unsigned i=0;i<161;++i) {
            unsigned x=(i*307)%1517,y=(i*127)%825;
            if(i%9==1){x=((i-1)*307)%1517+5;y=((i-1)*127)%825+2;}
            DrawGpuParams p{off,pitch,rows,x,y,63,67,0,0,0,0};
            IconParams q{};q.sx=q.sy=65536;q.stride=32;q.mask=32*67;
            q.colours[1]=0x123400+i;q.colours[2]=0x567800+i;
            std::vector<uint8_t> packed(2*q.mask,0x21);
            for(unsigned r=0;r<67;++r)for(unsigned b=0;b<32;++b) {
                unsigned odd=(i+r+b)&1;
                packed[q.mask+r*32+b]=odd?0xf0:0x0f;
                if(2*b+odd>=63)continue;
                uint32_t c=0xff000000|q.colours[1+odd];
                memcpy(expected.data()+off+(rows-y-67+r)*pitch+4*(x+2*b+odd),&c,4);
            }
            ok &= icon_gpu_plot(gpu,actual.data(),unsigned(actual.size()),p,q,packed);
        }
        check("sparse masked icons queued before flush",ok && draw_gpu_pending(gpu));
        draw_gpu_flush(gpu,actual.data());
        check("sparse bands preserve every pixel and guard",actual==expected);
    }
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Cross grid, barrier and command-buffer boundaries. Vary the palette
    // even when the source pixels match. Compare all padding and guard bytes.
    {
        constexpr unsigned pitch=4096,rows=96,off=20;
        std::vector<uint8_t> frame(pitch*rows+128,0x55);
        auto expected=frame;
        bool accepted=true;
        std::shared_ptr<void> gpu;
        auto *target=frame.data();
        uint32_t length=frame.size();
#ifdef __APPLE__
        auto owner=mc.graphics_frame_owner();
        check("reject unaligned framebuffer",!draw_gpu_bind_frame(gpu,{owner,owner.get()+1},Machine::kFbSize));
        bool shared=draw_gpu_bind_frame(gpu,owner,Machine::kFbSize);
        if(getenv("A15_REQUIRE_DIRECT_FRAME"))check("direct framebuffer bound",shared);
        if(getenv("A15_STAGE_FRAME"))check("staging override",!shared);
        if(shared) {
            target=owner.get();length=Machine::kFbSize;
            std::copy_n(target,frame.size(),frame.data());
            memset(target,0x55,frame.size());
        }
#endif
        for(unsigned i=0;i<237;++i) {
            unsigned x=i%40*24,y=(i/40%3)*28;
            if(i%40==32)x=3;
            DrawGpuParams p{off,pitch,rows,x,y,23,25,0,0,0,0};
            IconParams q{};q.stride=16;q.first=i%5;q.sx=q.sy=65536;q.mask=16*25;
            std::vector<uint8_t> pixels(2*q.mask,0);
            unsigned n=1+(i/3)%14;
            q.colours[n]=0x1000*i+11;
            memset(pixels.data(),n*17,q.mask);
            memset(pixels.data()+q.mask,i%6<3?0xf0:0x0f,q.mask);
            for(unsigned r=0;r<p.height;++r)for(unsigned k=0;k<p.width;++k) {
                if(((q.first+k)&1)!=(i%6<3?1u:0u))continue;
                uint32_t colour=0xff000000|q.colours[n];
                memcpy(expected.data()+off+(rows-y-p.height+r)*pitch+4*(x+k),&colour,4);
            }
            accepted &= icon_gpu_plot(gpu,target,length,p,q,pixels);
            if(force_error && i==150)break;
        }
        check("independent masked icons accepted",accepted);
        draw_gpu_flush(gpu,target);
        check("icon grid preserves ordered overlapping writes",std::equal(expected.begin(),expected.end(),target));
        if(target!=frame.data())std::copy(frame.begin(),frame.end(),target);
    }
    if(force_error) {
        printf("test_draw_accel GPU failure replay: %d/%d passed\n",checks-failed,checks);return failed?1:0;
    }
    check("consecutive Draw operations share GPU submissions",draw_accel_gpu_batches(mc)>0 && draw_accel_gpu_batches(mc)<count);
#ifdef __APPLE__
    // Compare complete buffers including stride padding, clipped ends and
    // guards. Alternate winding rules, reversed edges, exact centre ties,
    // self intersections and more than one SIMD group's worth of edges.
    {
        std::shared_ptr<void> gpu;
        constexpr uint32_t stride=4144*4, height=43;
        std::vector<uint8_t> actual(stride*height+128,0x59),reference=actual;
        uint32_t seed=7823;
        auto random_x=[&](){seed=1664525*seed+1013904223;return int(seed%93000)-9000;};
        bool accepted=true,exact=true;
        unsigned total=0;
        for(unsigned n=0;n<96;++n) {
            unsigned w=n==0?4096u:(n%7==0?1u:33+3*n);
            DrawGpuParams p{64,stride,height,5,3,w,36,0,(n&1)?2u:0u,0xff000000u+n,0};
            std::vector<DrawGpuEdge> es;
            int x=128+int(n)*256,y=-512;
            auto line=[&](int a,int b){es.push_back({x,y,a,b,1});x=a;y=b;};
            if(!n) {
                line(4110*256,128);line(4101*256,40*256);line(-256,40*256);
            } else {
                for(int j=0;j<36;++j)line(random_x(),128+j*288);
                line(x+256,y);
                for(int j=34;j>=0;--j)line(random_x(),128+j*288);
            }
            line(es.front().x0,es.front().y0);
            if(n%5==1) { // Multiple contours require the general fill shader.
                x=1024;y=512;
                line(1024,4096);line(8512,4096);line(8512,512);line(1024,512);
            }
            p.count=uint32_t(es.size());
            draw_cpu_raster(reference.data(),es,p);
            if(!draw_gpu_raster(gpu,actual.data(),uint32_t(actual.size()),es,p)) {
                accepted=false;break;
            }
            ++total;
            draw_gpu_flush(gpu,actual.data());
            if(actual!=reference){exact=false;break;}
        }
        check("all clipped and multi-contour paths ran on Metal",
              accepted && total==96 && draw_gpu_submissions(gpu)==96);
        check("scanline coverage and guards match integer rasterizer",exact);
        unsigned lines=0;
        for(unsigned n=0;n<128;++n) {
            DrawGpuParams p{64,stride,height,5,3,187,36,0,0,0xfe000000u+n,1};
            std::vector<DrawGpuEdge> es;
            auto coord=[&](){return (random_x()%14000)-2000;};
            for(int j=0;j<6;++j)es.push_back({random_x(),coord(),random_x(),coord(),1});
            int r=int(n)*256;
            es.push_back({r,0,r,10240,1});
            es.push_back({r+128,128,r-8960,9216,1});
            es.push_back({r+128,10240,r+128,0,1});
            es.push_back({r,512,r+10000,512,1});
            es.push_back({r,1024,r,1024,1});
            es.push_back({r,0,r+2000,5120,0});
            es.push_back({-134217727,0,134217727,9216,1});
            p.count=uint32_t(es.size());
            draw_cpu_raster(reference.data(),es,p);
            if(!draw_gpu_raster(gpu,actual.data(),uint32_t(actual.size()),es,p))break;
            draw_gpu_flush(gpu,actual.data());
            if(actual!=reference)break;
            ++lines;
        }
        check("clipped strokes, endpoints and exact ties match CPU",
              lines==128 && draw_gpu_submissions(gpu)==224);
    }
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Overlap an earlier operation across disjoint intervening commands.
    // Include masks, opposing colours, atomic strokes and spans, padded
    // scanlines, shifted frame start and more than one batch of work.
    {
        constexpr unsigned pitch=192*4, rows=96, off=128;
        std::vector<uint8_t> actual(pitch*rows+256,0x39), expected=actual;
        std::shared_ptr<void> gpu;
        bool accepted=true, exact=true;
        for(unsigned cycle=0;cycle<12;++cycle) {
            for(unsigned n=0;n<241;++n) {
                unsigned k=n%12, x=4+((k==1 || k==4 || k==10)?92:0)+cycle;
                unsigned y=5+(n/12)%18;
                unsigned colour=0xff006655u+(k<5?cycle:n);
                DrawGpuParams p{off,pitch,rows,x,y,60,48,0,0,colour,k==3?1u:0u};
                if(k==0 || k==1 || k==7 || k==10) {
                    IconParams q{}; q.sx=q.sy=65536; q.stride=30; q.mask=1440;
                    q.colours[1]=0x340000+n; q.colours[2]=0x008700+cycle;
                    std::vector<uint8_t> pixels(2880,0x21);
                    for(unsigned j=0;j<1440;++j) {
                        pixels[1440+j]=(j+n)%3?0xf0:0x0f;
                        unsigned pos=off+(rows-y-48+j/30)*pitch+4*(x+2*(j%30));
                        unsigned odd=(j+n)%3!=0;
                        uint32_t c=q.colours[1+odd]|0xff000000;
                        memcpy(expected.data()+pos+4*odd,&c,4);
                    }
                    accepted &= icon_gpu_plot(gpu,actual.data(),actual.size(),p,q,pixels);
                } else {
                    int a=int(x+1)*256,b=int(y+1)*256,c=a+55*256,d=b+43*256;
                    std::vector<DrawGpuEdge> edges{{a,b,c,b,1},{c,b,c,d,1},{c,d,a,d,1},{a,d,a,b,1}};
                    if(k==8) {edges.push_back({a,b,c,d,1});edges.push_back({c,d,a,b,1});}
                    p.count=unsigned(edges.size());
                    draw_cpu_raster(expected.data(),edges,p);
                    accepted &= draw_gpu_raster(gpu,actual.data(),actual.size(),edges,p);
                }
            }
            draw_gpu_flush(gpu,actual.data());
            exact &= actual==expected;
        }
        check("mixed Metal batches accepted all paths and icons",
              accepted && draw_gpu_submissions(gpu)==12*160);
        check("mixed Metal barriers preserve order, masks and padding",exact);
    }
#endif
    // Check both safe fallback and dynamic vector ownership. A printer's
    // additional DrawV claim must prevent bypass even when its handler is ROM.
    const uint32_t rectangle[]={2,5120,5120,8,20480,5120,8,20480,20480,8,5120,20480,5,0};
    for(unsigned i=0;i<sizeof(rectangle)/4;++i)mc.write32(base+i*4,rectangle[i]);
    auto request=[&]() {
        for(unsigned i=0;i<8;++i)cpu.set_reg(i,0);
        cpu.set_reg(0,base);return plot_accel_swi(0x40702,cpu);
    };
    auto vector=[&](uint32_t swi,uint32_t handler) {
        cpu.set_reg(0,0x20);cpu.set_reg(1,handler);cpu.set_reg(2,0x10008000);
        plot_accel_swi(swi,cpu);
    };
    mc.write32(ws+0x50,0);mc.write32(ws+0x54,0);mc.write32(ws+0x58,width-1);mc.write32(ws+0x5c,height-1);
    mc.write32(ws+0xf0,0);mc.write32(ws+0xf4,0);
    vector(0x1f,0x200);check("printer/extra ROM Draw vector keeps ROM path",!request());vector(0x20,0x200);
    mc.write32(ws+4,colour^1);check("patterned ECF keeps ROM path",!request());mc.write32(ws+4,colour);
    mc.write32(ws+0x40,0x61);check("logical plot action keeps ROM path",!request());mc.write32(ws+0x40,0x60);
    mc.write32(ws+0xc0,0x1000a000);check("sprite output redirection keeps ROM path",!request());mc.write32(ws+0xc0,Machine::kFbBase);
    mc.write32(ws+0x1f0,1u<<21);check("clip-box calculation keeps ROM path",!request());mc.write32(ws+0x1f0,0);
    mc.write32(base,9);check("bad path keeps native error handling",!request());mc.write32(base,2);
    setenv("CoreV5TE_NO_DRAW_ACCEL","1",1);check("acceleration can be disabled",!request());unsetenv("CoreV5TE_NO_DRAW_ACCEL");
    check("declined paths submitted no GPU work",draw_accel_gpu_submissions(mc)==count);
    memset(mc.host_ptr_mut(Machine::kFbBase),0,size_t(width)*height*4);
    mc.write32(ws+0x50,20);mc.write32(ws+0x54,20);mc.write32(ws+0x58,30);mc.write32(ws+0x5c,30);
    mc.write32(ws+0x40,0);
    check("ordinary GCOL clipped fill uses GPU",request());
    uint32_t coloured=0;
    for(uint32_t y=0;y<height;++y)for(uint32_t x=0;x<width;++x) {
        const uint32_t pixel=mc.read32(Machine::kFbBase+((height-1-y)*width+x)*4);
        if(pixel==colour)++coloured;
    }
    check("clip leaves exactly the 11 by 11 intersection",coloured==121);
    const uint32_t pixel=Machine::kFbBase+((height-1-20)*width+20)*4;
    mc.write32(pixel,0);check("GPU drawing is queued",request() && mc.graphics_pending());
    const auto &snapshot=mc.framestore();uint32_t value=0;
    memcpy(&value,snapshot.data()+pixel-Machine::kFbBase,4);
    check("presenter sees completed GPU drawing",value==colour && !mc.graphics_pending());
    mc.write32(pixel,0);request();memcpy(&value,mc.host_ptr(pixel),4);
    check("host framebuffer pointers fence GPU writes",value==colour && !mc.graphics_pending());

    // Prime the scalar MMU caches BEFORE queuing GPU drawing. Returning a
    // cached framebuffer pointer must still fence subsequent GPU work.
    const uint32_t table=0x10010000,virtual_pixel=0x04000000+(pixel&0xfffff);
    for(unsigned i=0;i<4096;++i)mc.write32(table+i*4,0);
    mc.write32(table+0x100*4,0x10000c02);
    mc.write32(table+0x900*4,0x90000c02);
    mc.write32(table+0x040*4,(pixel&0xfff00000)|0xc02);
    CP15 cp;cp.reset();MMU mmu(mc,cp);
    cp.write(0,2,0,0,table);cp.write(0,3,0,0,3);cp.write(0,1,0,0,1);
    cpu.set_cp15(&cp);cpu.set_mmu(&mmu);
    mc.write32(pixel,0);cpu.jit_load32(virtual_pixel,base+8);cpu.jit_load32(virtual_pixel,base+8);
    check("MMU cached reads fence queued GPU writes",request() && cpu.jit_load32(virtual_pixel,base+8)==colour && !mc.graphics_pending());
    cpu.jit_store32(virtual_pixel,0,base+8);request();
    cpu.jit_store32(virtual_pixel,0x12345678,base+8);
    check("MMU cached stores follow queued GPU writes",mc.read32(pixel)==0x12345678 && !mc.graphics_pending());
    cpu.jit_load8(virtual_pixel,base+8);request();
    check("MMU cached byte reads fence GPU writes",cpu.jit_load8(virtual_pixel,base+8)==(colour&255) && !mc.graphics_pending());
    cpu.jit_store8(virtual_pixel,0,base+8);request();cpu.jit_store8(virtual_pixel,0x9a,base+8);
    check("MMU cached byte stores follow GPU writes",mc.read32(pixel)==((colour&0xffffff00)|0x9a));
    cpu.set_mmu(nullptr);cpu.set_cp15(nullptr);

    request();
    for(unsigned i=0;i<8;++i)mc.write32(ws+i*4,0x00112233);
    request();check("overlapping queued draws retain submission order",mc.read32(pixel)==0x00112233);
    for(unsigned i=0;i<8;++i)mc.write32(ws+i*4,colour);
    request();mc.write32(regs+0x4c,0);
    check("display register changes fence GPU work",!mc.graphics_pending());
    request();mc.tick();check("timer polling fences GPU work",!mc.graphics_pending());
    request();
    for(unsigned swi:{0x40743u,0x40744u,0x61u,0x34u})
        check("colour operations preserve the path batch",!plot_accel_swi(swi,cpu) && mc.graphics_pending());
    request();plot_accel_swi(0x42,cpu);
    check("other SWIs fence GPU work",!mc.graphics_pending());
    request();mc.write32(base+0x3000,0xef000042);cpu.set_reg(15,base+0x3000);cpu.step();
    check("CPU SWI dispatch fences GPU work",!mc.graphics_pending());
    const uint64_t prior=draw_accel_gpu_submissions(mc);bool all_accepted=true;
    for(unsigned i=0;i<64;++i)all_accepted=request() && all_accepted;
    mc.tick();
    check("tick completes all 64 GPU operations",all_accepted && !mc.graphics_pending() && draw_accel_gpu_submissions(mc)==prior+64);
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    for(unsigned i=0;i<192;++i) {
        if(i==96)for(unsigned j=0;j<8;++j)mc.write32(ws+4*j,colour^1);
        all_accepted=request() && all_accepted;
    }
    check("bounded queue automatically completes 192 operations",all_accepted &&
          !mc.graphics_pending() && draw_accel_gpu_submissions(mc)==prior+64+192);
    for(unsigned i=0;i<1024;++i)all_accepted=request() && all_accepted;
    check("identical solid calls finish at their logical bound",all_accepted &&
          !mc.graphics_pending() && draw_accel_gpu_submissions(mc)==prior+64+192+1024);
    request();
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    {
        const uint32_t ink=0x000c671c, matrix=base+0x2400;
        for(unsigned i=0;i<8;++i)mc.write32(ws+i*4,ink);
        for(unsigned i=0;i<6;++i)mc.write32(matrix+i*4,(i==0 || i==3)?65536:0);
        auto paint=[&](uint32_t path,uint32_t transform=0,uint32_t swi=0x40702) {
            mc.write32(pixel,0);
            for(unsigned i=0;i<8;++i)cpu.set_reg(i,0);
            cpu.set_reg(0,path);cpu.set_reg(2,transform);
            if(!plot_accel_swi(swi,cpu))return ~0u;
            return mc.read32(pixel);
        };
        check("reused contour current ink",paint(base)==ink && paint(base)==ink);
        check("stroke after fill omits interior",paint(base,0,0x40704)==0);
        check("fill after stroke restores interior",paint(base)==ink);
        mc.write32(ws+0xf0,60);
        check("changed origin repositions path",paint(base)==0);
        mc.write32(ws+0xf0,0);
        check("identity transform",paint(base,matrix)==ink);
        mc.write32(matrix+16,60*256);
        check("matrix edited in place",paint(base,matrix)==0);
        check("removed matrix",paint(base)==ink);
        mc.write32(base+13*4,0x19);
        check("changed terminator declines",paint(base)==~0u);
        mc.write32(base+13*4,0);
        check("successful retry after malformed path",paint(base)==ink);
        mc.write32(base+4*4,12*512);mc.write32(base+7*4,12*512);
        check("edited vertices narrow path",paint(base)==0);
        mc.write32(base+4*4,20480);mc.write32(base+7*4,20480);
        const uint32_t chain=base+0x1c00;
        mc.write32(chain,1);mc.write32(chain+4,base);
        check("linked contour",paint(chain)==ink);
        mc.write32(base,9);
        check("linked target rechecked",paint(chain)==~0u);
        mc.write32(base,2);
        const uint32_t split=base+0xff0;
        for(unsigned i=0;i<sizeof(rectangle)/4;++i)mc.write32(split+i*4,rectangle[i]);
        check("split contour",paint(split)==ink);
        mc.write32(split+13*4,9);
        check("split contour second page edit",paint(split)==~0u);
        check("valid contour after split",paint(base)==ink);
        mc.write32(ws+0x50,22);
        check("clip rechecked on identical path",paint(base)==0);
        mc.write32(ws+0x50,20);
        mc.write32(ws+28,ink^1);
        check("changed pattern after reuse declines",paint(base)==~0u);
        mc.write32(ws+28,ink);
        check("pattern restored",paint(base)==ink);
        request();
    }
    mc.reset_graphics_accel();check("machine reset clears GPU/vector state",draw_accel_gpu_submissions(mc)==0 && !request());
    printf("test_draw_accel: %d/%d passed\n",checks-failed,checks);return failed?1:0;
}
