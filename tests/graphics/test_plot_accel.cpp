// SPDX-License-Identifier: CDDL-1.0
// Copyright (c) 2026 Martin Eastwood
// Part of IyonixVM. See LICENSE and PROVENANCE.md for provenance rules.
//
// Host sprite accelerator: a 32bpp PutSpriteScaled against a known VDU
// workspace must land in the framestore and skip the SWI exception.

#include <cstdio>
#include "../../Source/core/host_bands.h"
#include <chrono>
#include <cstdlib>
#include <cstdint>
#include <cstring>

#include "../../Source/core/arm/arm.h"
#include "../../Source/core/Graphics/plot_accel.h"
#include "../../Source/core/Graphics/draw_gpu.h"
#include "../../Source/machine/machine.h"

using namespace corev5te;

static int fails = 0, checks = 0;
static void chk(const char *name, uint64_t got, uint64_t want)
{
    checks++;
    if (got == want) printf("  ok   %-46s %llx\n", name, (unsigned long long) got);
    else { fails++; printf("  FAIL %-46s got %llx want %llx\n", name,
                          (unsigned long long) got, (unsigned long long) want); }
}

// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// Compute each expected move from a frozen snapshot, independently of
// row order, direction, alignment, pitch and execution strategy.
static void check_rectangles()
{
    Machine m(16u<<20);
    constexpr unsigned R=Machine::kKgxRegsPhys,W=1024,H=640;
    auto copy=[&](unsigned sx,unsigned sy,unsigned dx,unsigned dy,unsigned w,unsigned h){
        m.write32(R+0x50,sx); m.write32(R+0x54,sy);
        m.write32(R+0x58,dx); m.write32(R+0x5c,dy);
        m.write32(R+0x60,w);  m.write32(R+0x64,h); m.write32(R+0x68,1);
    };
    std::vector<Machine::FbDirtySpan> dirty;
    for(unsigned bytes:{1u,2u,4u}) for(unsigned base:{0u,4108u}) {
        const unsigned stride=W*bytes+(base?16:0);
        m.write32(R+0x18,W); m.write32(R+0x1c,H); m.write32(R+0x20,stride);
        m.write32(R+0x10,1); m.write32(R+0x4c,base);
        std::vector<uint8_t> ref(base+H*stride+32);
        unsigned seed=17;
        for(auto &v:ref){seed=1664525*seed+1013904223;v=seed>>24;}
        memcpy(m.graphics_frame_data(),ref.data(),ref.size());
        m.take_fb_dirty_rows(dirty);
        const unsigned cases[][6]={
            {1,3,520,9,501,521},{12,305,19,0,993,299},{7,0,8,2,972,500},
            {8,2,7,0,972,500},{9,45,20,45,960,474},{20,45,9,45,960,474},
            {0,0,0,1,W,H-1},{2,3,4,5,1,1},{13,6,13,6,123,44},
            // Copyright (c) RISC OS Technologies 2026. All rights reserved.
            // Exercise incomplete row groups in each copy direction, on
            // both sides of the parallel cutoff and at full frame pitch.
            {7,0,9,31,907,487},{9,31,7,0,907,487},
            {7,0,9,32,907,487},{9,32,7,0,907,487},
            {11,5,17,86,900,477},{17,86,11,5,900,477},
            {1,3,4,218,989,317},{4,218,1,3,989,317},
            {0,0,0,63,W,531},{0,63,0,0,W,531},
            {0,0,0,320,W,320},{8,7,504,7,496,512},{3,315,9,1,993,314}};
        for(const auto &c:cases) {
            const auto old=ref;
            for(unsigned r=0;r<c[5];++r)
                memcpy(ref.data()+base+(c[3]+r)*stride+c[2]*bytes,
                       old.data()+base+(c[1]+r)*stride+c[0]*bytes,c[4]*bytes);
            copy(c[0],c[1],c[2],c[3],c[4],c[5]);
            chk("rectangle snapshot including guards",memcmp(ref.data(),m.framestore().data(),ref.size())==0,1);
            m.take_fb_dirty_rows(dirty);
            bool exact=dirty.size()==c[5];
            for(unsigned r=0;r<dirty.size();++r)
                exact &= dirty[r].y==c[3]+r && dirty[r].x0==c[2] && dirty[r].x1==c[2]+c[4];
            chk("visible destination damage",exact,1);
        }
        copy(W-1,0,10,0,2,50);
        chk("reject partial source",!m.take_fb_dirty_rows(dirty) &&
            memcmp(ref.data(),m.framestore().data(),ref.size())==0,1);
    }
    // Alternating copies immediately consume the prior result. Keep
    // the two regions disjoint within each operation, with odd row counts.
    const unsigned pitch=4*W+16;
    auto *frame=m.graphics_frame_data()+4108;
    for(unsigned r=0;r<H;++r)for(unsigned x=0;x<W*4;++x)
        frame[r*pitch+x]=uint8_t((r*31+x*17)^(x>>5));
    std::vector<uint8_t> expected(frame,frame+pitch*H);
    for(unsigned i=0;i<257;++i) {
        const unsigned sy=(i&1)?321:0,dy=321-sy;
        const unsigned sx=(i*13)%41,dx=(i*19)%37;
        for(unsigned r=0;r<311;++r)
            memcpy(expected.data()+(dy+r)*pitch+dx*4,expected.data()+(sy+r)*pitch+sx*4,975*4);
    }
    for(unsigned i=0;i<257;++i) {
        const unsigned sy=(i&1)?321:0;
        copy((i*13)%41,sy,(i*19)%37,321-sy,975,311);
    }
    chk("consecutive copies join before return",memcmp(frame,expected.data(),expected.size())==0,1);
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Vary the row split on each move. Reuse the destination immediately
    // and verify the padding and every untouched pixel after the burst.
    for(unsigned i=0;i<131;++i) {
        const unsigned sy=(i&1)?320:0, dy=320-sy;
        const unsigned rows=271+i%47, width=303+i%17;
        const unsigned sx=i%19, dx=i%13;
        for(unsigned r=0;r<rows;++r)
            memcpy(expected.data()+(dy+r)*pitch+dx*4,
                   expected.data()+(sy+r)*pitch+sx*4,width*4);
        copy(sx,sy,dx,dy,width,rows);
    }
    chk("unequal strip boundaries and immediate reuse",memcmp(frame,expected.data(),expected.size())==0,1);
    if(getenv("A15_RECT_TIMING")) {
        fflush(stdout);
        using clock=std::chrono::steady_clock;
        for(unsigned w:{80u,300u,480u,960u}) {
            auto t=clock::now();
            for(unsigned i=0;i<10000;++i)copy(i%53,0,(i*7)%57,330,w,294);
            fprintf(stderr,"rectangle width=%u ns/copy=%.1f\n",w,
                std::chrono::duration<double,std::nano>(clock::now()-t).count()/10000);
        }
    }
}

int main()
{
    check_rectangles();
    unsetenv("CoreV5TE_NO_SPRITE_ACCEL");
    unsetenv("CoreV5TE_NO_ALPHA_ACCEL");
    setenv("CoreV5TE_VDUWS", "0x10001000", 1);

    Machine mc(16u << 20);
    ARM cpu(mc);

    const uint32_t R = Machine::kKgxRegsPhys;
    mc.write32(R + 0x18, 32);
    mc.write32(R + 0x1C, 16);
    mc.write32(R + 0x20, 128);
    mc.write32(R + 0x10, 1);
    chk("mode committed", mc.fb_enabled(), 1);
    chk("32bpp", mc.fb_bpp(), 32);

    const uint32_t vdu = 0x10001000u;
    mc.write32(vdu + 0x050, 0);                 // GWLCol
    mc.write32(vdu + 0x054, 0);                 // GWBRow
    mc.write32(vdu + 0x058, 31);                // GWRCol
    mc.write32(vdu + 0x05C, 15);                // GWTRow
    mc.write32(vdu + 0x080, 31);                // XWindLimit
    mc.write32(vdu + 0x084, 15);                // YWindLimit
    mc.write32(vdu + 0x088, 128);               // LineLength
    mc.write32(vdu + 0x098, 1);                 // XEigFactor
    mc.write32(vdu + 0x09C, 1);                 // YEigFactor
    mc.write32(vdu + 0x0C0, Machine::kFbBase);  // ScreenStart
    mc.write32(vdu + 0x0F0, 0);
    mc.write32(vdu + 0x0F4, 0);

    const uint32_t spr = 0x10002000u;
    mc.write32(spr + 0x00, 0x2C + 16);
    for (int i = 0; i < 12; i++) mc.write8(spr + 4 + (uint32_t) i, 0);
    mc.write32(spr + 0x10, 1);                  // width words-1 = 2px
    mc.write32(spr + 0x14, 1);                  // height-1
    mc.write32(spr + 0x18, 0);
    mc.write32(spr + 0x1C, 31);
    mc.write32(spr + 0x20, 0x2C);
    mc.write32(spr + 0x24, 0x2C);
    mc.write32(spr + 0x28, 6u << 27);           // 32bpp sprite type
    mc.write32(spr + 0x2C, 0x000000FFu);
    mc.write32(spr + 0x30, 0x0000FF00u);
    mc.write32(spr + 0x34, 0x00FF0000u);
    mc.write32(spr + 0x38, 0x00FFFFFFu);

    HostSwi hs;
    cpu.set_swi_hook(&HostSwi::hook, &hs);

    const uint32_t code = 0x10004000u;
    mc.write32(code, 0xEF00002Eu);              // SWI OS_SpriteOp
    cpu.reset();
    cpu.set_reg(15, code);
    cpu.set_reg(0, 0x234u);                     // PutScaled | pointer
    cpu.set_reg(2, spr);
    cpu.set_reg(3, 0);
    cpu.set_reg(4, 0);
    cpu.set_reg(5, 0);
    cpu.set_reg(6, 0);
    cpu.set_reg(7, 0);
    cpu.step();

    chk("PutScaled claimed", cpu.reg(15), code + 4);
    chk("still SVC", cpu.mode(), MODE_SVC);
    // Bottom-left OS (0,0), eig 1, 2x2 sprite on a 16-row screen -> rows 14-15.
    chk("px 14,0", mc.read32(Machine::kFbBase + 14 * 128 + 0), 0xFF0000FFu);
    chk("px 14,1", mc.read32(Machine::kFbBase + 14 * 128 + 4), 0xFF00FF00u);
    chk("px 15,0", mc.read32(Machine::kFbBase + 15 * 128 + 0), 0xFFFF0000u);
    chk("px 15,1", mc.read32(Machine::kFbBase + 15 * 128 + 4), 0xFFFFFFFFu);
    chk("V flag clear", (cpu.cpsr() >> 28) & 1, 0);

    // System sprite area is declined: the SWI exception is taken.
    cpu.reset();
    cpu.set_reg(15, code);
    cpu.set_reg(0, 0x34u);
    cpu.set_reg(2, spr);
    cpu.step();
    chk("system area declined -> SWI vector", cpu.reg(15), (uint64_t) VEC_SWI);

    // A legacy 16-colour sprite has packed, low-nibble-first pixels and a
    // same-depth mask. Narrow translation bytes are VIDC GCOL colours when
    // the destination is true colour (not bytes to put directly in the FB).
    const uint32_t indexed = 0x10005000u, table = 0x10006000u;
    const uint8_t gcol[16] = {255,253,171,169,87,85,3,0,144,62,48,12,190,36,47,226};
    for (unsigned i = 0; i < 16; ++i) mc.write8(table+i, gcol[i]);
    mc.write32(indexed, 60);
    mc.write32(indexed+0x10, 0); // eight pixels per word
    mc.write32(indexed+0x14, 1);
    mc.write32(indexed+0x18, 0);
    mc.write32(indexed+0x1c, 31);
    mc.write32(indexed+0x20, 44);
    mc.write32(indexed+0x24, 52);
    mc.write32(indexed+0x28, 27);
    mc.write32(indexed+44, 0x99999b9bu);
    mc.write32(indexed+48, 0x99999b9bu);
    mc.write32(indexed+52, 0xffffff0fu);
    mc.write32(indexed+56, 0xffffffffu);
    for (unsigned i = 0; i < 512; ++i) mc.write32(Machine::kFbBase+i*4, 0xff123456);
    cpu.reset();
    cpu.set_reg(0, 0x234); cpu.set_reg(2, indexed);
    cpu.set_reg(3, 0); cpu.set_reg(4, 0); cpu.set_reg(5, 8);
    cpu.set_reg(6, 0); cpu.set_reg(7, table);
    chk("masked legacy sprite claimed", plot_accel_swi(0x2e, cpu), 1);
    // These colours also match the native RO5 SpriteExtend pixel oracle.
    if(getenv("CoreV5TE_REQUIRE_IMAGE_GPU"))
        chk("indexed sprite is queued for Metal",mc.graphics_pending(),1);
    chk("legacy red matches ROM", mc.read32(Machine::kFbBase+14*128), 0xff0000cc);
    chk("legacy mask preserves destination", mc.read32(Machine::kFbBase+14*128+4), 0xff123456);
    chk("legacy yellow matches ROM", mc.read32(Machine::kFbBase+14*128+12), 0xff22eeee);
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Force the header and both palette widths across translation slices.
    const uint32_t split = 0x10008fe8, split_table = 0x10009ff9;
    for (unsigned i=0; i<60; i+=4) mc.write32(split+i,mc.read32(indexed+i));
    for (unsigned i=0; i<16; ++i) mc.write8(split_table+i,mc.read8(table+i));
    cpu.set_reg(2,split); cpu.set_reg(7,split_table);
    mc.write32(Machine::kFbBase+14*128,0);
    chk("split header and narrow palette",plot_accel_swi(0x2e,cpu),1);
    chk("split narrow colour",mc.read32(Machine::kFbBase+14*128),0xff0000cc);
    cpu.set_reg(5,40); cpu.set_reg(7,split_table-9);
    mc.write32(split_table-9+11*4,0x004321ab);
    chk("split wide palette",plot_accel_swi(0x2e,cpu),1);
    chk("split wide colour",mc.read32(Machine::kFbBase+14*128),0xff4321ab);
    cpu.set_reg(2,indexed); cpu.set_reg(5,8); cpu.set_reg(7,table);
    mc.write8(table+11, 255);
    mc.write32(indexed+52, 0xffffffffu);
    chk("changed translation and mask claimed", plot_accel_swi(0x2e, cpu), 1);
    chk("translation change visible immediately", mc.read32(Machine::kFbBase+14*128), 0xffffffff);
    chk("mask change visible immediately", mc.read32(Machine::kFbBase+14*128+4), 0xff22eeee);
    mc.write32(vdu+0x050, 2);
    mc.write32(Machine::kFbBase+14*128, 0xff123456);
    chk("clipped indexed plot claimed", plot_accel_swi(0x2e, cpu), 1);
    chk("left clip preserved", mc.read32(Machine::kFbBase+14*128), 0xff123456);
    mc.write32(indexed+52, 0xfffffff5u); // non-binary mask needs guest semantics
    chk("partial legacy mask declined", plot_accel_swi(0x2e, cpu), 0);
    mc.write32(indexed+52, 0xffffffffu);
    cpu.set_reg(5, 9); // OR action
    chk("unsupported plot action declined", plot_accel_swi(0x2e, cpu), 0);
    const uint32_t scale = 0x10007000;
    mc.write32(scale, 2); mc.write32(scale+4, 2);
    mc.write32(scale+8, 1); mc.write32(scale+12, 1);
    mc.write32(vdu+0x050, 0);
    for (unsigned i=0; i<16; ++i) mc.write32(table+i*4, 0x112233);
    cpu.set_reg(5, 40); cpu.set_reg(6, scale);
    cpu.set_reg(3, -4); // negative origin: clipping must not shift sampling
    chk("wide table scaled plot claimed", plot_accel_swi(0x2e, cpu), 1);
    chk("wide table colour", mc.read32(Machine::kFbBase+12*128), 0xff112233);
    chk("twofold height", mc.read32(Machine::kFbBase+15*128), 0xff112233);
    if(getenv("CoreV5TE_REQUIRE_IMAGE_GPU")) {
        // Retain the original palette, source and mask until completion.
        chk("first indexed icon queued",plot_accel_swi(0x2e,cpu),1);
        for(unsigned i=0;i<16;++i)mc.write32(table+i*4,0xabcdef);
        cpu.set_reg(3,32);
        chk("second indexed icon queued",plot_accel_swi(0x2e,cpu),1);
        chk("icons pending before framebuffer access",mc.graphics_pending(),1);
        chk("queued icon retains palette",mc.read32(Machine::kFbBase+12*128),0xff112233);
        chk("second icon uses new palette",mc.read32(Machine::kFbBase+12*128+16*4),0xffabcdef);
        setenv("CoreV5TE_TEST_DRAW_GPU_ERROR","1",1);
        cpu.set_reg(3,0);
        chk("failure replay accepted",plot_accel_swi(0x2e,cpu),1);
        mc.write32(indexed+52,0);
        chk("error replay retains mask and pixels",mc.read32(Machine::kFbBase+12*128),0xffabcdef);
        unsetenv("CoreV5TE_TEST_DRAW_GPU_ERROR");
        chk("icons keep path counters separate",draw_accel_gpu_submissions(mc),0);
        mc.reset_graphics_accel();
        mc.write32(indexed+52,0xffffffff);
    }
    mc.write32(vdu+0x0c0, 0x10008000); // redirected output must remain in guest
    chk("sprite redirected output declined", plot_accel_swi(0x2e, cpu), 0);

    // A normal desktop registers DrawV before its first page plot.
    cpu.set_reg(0,0x20); cpu.set_reg(1,0x10002000); cpu.set_reg(2,0);
    plot_accel_swi(0x1f,cpu);
    // The same clipped and scaled plot must match the software result,
    // including untouched margins, row padding and every alpha value.
    mc.write32(R+0x18,1024); mc.write32(R+0x1c,768);
    mc.write32(R+0x20,4160); mc.write32(R+0x10,1);
    mc.write32(vdu+0xc0,Machine::kFbBase);
    mc.write32(vdu+0x80,1023); mc.write32(vdu+0x84,767);
    mc.write32(vdu+0x88,4160);
    mc.write32(vdu+0x50,7); mc.write32(vdu+0x54,13);
    mc.write32(vdu+0x58,1009); mc.write32(vdu+0x5c,753);
    constexpr unsigned sw=523, sh=397, mask_at=44+sw*sh*4;
    constexpr uint32_t img=0x10100000;
    mc.write32(img,mask_at+524*sh);
    mc.write32(img+16,sw-1); mc.write32(img+20,sh-1);
    mc.write32(img+28,31); mc.write32(img+32,44);
    for (unsigned i=0;i<sw*sh;++i) {
        mc.write32(img+44+4*i,i*1234567u);
        mc.write8(img+mask_at+(i/sw)*524+i%sw,uint8_t(i));
    }
    for (bool alpha : {false,true}) {
        mc.write32(img+36,alpha?mask_at:44);
        mc.write32(img+40,(6u<<27)|(alpha?0x80000000u:0));
        auto render = [&]() {
            memset(mc.graphics_frame_data(),0x83,4160*768);
            cpu.set_reg(0,0x234); cpu.set_reg(2,img);
            cpu.set_reg(3,-20); cpu.set_reg(4,-16);
            cpu.set_reg(5,0); cpu.set_reg(6,scale); cpu.set_reg(7,0);
            chk("large clipped plot claimed",plot_accel_swi(0x2e,cpu),1);
        };
        setenv("CoreV5TE_NO_IMAGE_GPU","1",1);
        render();
        const auto *fb=mc.framestore().data();
        std::vector<uint8_t> reference(fb,fb+4160*768);
        unsetenv("CoreV5TE_NO_IMAGE_GPU");
        render();
        chk("image pixels and margins match software",
            memcmp(reference.data(),mc.framestore().data(),reference.size())==0,1);
    }
    // Iris plots an unmasked RGBX backing sprite with UsePalette.
    // Preserve the unused byte too, including on a failed submission.
    mc.write32(img+36,44); mc.write32(img+40,0x301680b5);
    const auto before_page=plot_accel_gpu_images(mc);
    unsetenv("CoreV5TE_FORCE_PAGE_GPU");
    for (int pass=0;pass<3;++pass) {
        const bool fail=pass==2;
        if (pass==1) setenv("CoreV5TE_FORCE_PAGE_GPU","1",1);
        if (fail) setenv("CoreV5TE_TEST_IMAGE_GPU_ERROR","1",1);
        memset(mc.graphics_frame_data(),0x83,4160*768);
        cpu.set_reg(0,0x234); cpu.set_reg(2,img);
        cpu.set_reg(3,-20); cpu.set_reg(4,-16);
        cpu.set_reg(5,16); cpu.set_reg(6,0); cpu.set_reg(7,0);
        chk("Iris RGBX page claimed",plot_accel_swi(0x2e,cpu),1);
        if(!pass && getenv("A15_BENCH_PAGE")){
            auto t=std::chrono::steady_clock::now();
            for(int j=0;j<1000;++j){
                cpu.set_reg(0,0x234);
                if(!plot_accel_swi(0x2e,cpu))return 1;
            }
            printf("Page us %.2f\n",std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count());
        }
        unsigned errors=0;
        for (unsigned y=0;y<768;++y) for (unsigned x=0;x<1040;++x) {
            const uint32_t want=x>=7 && x<sw-10 && y>=768+8-sh && y<755
                ? ((y-(768+8-sh))*sw+x+10)*1234567u : 0x83838383u;
            errors+=mc.read32(Machine::kFbBase+y*4160+x*4)!=want;
        }
        chk(fail?"page recovery after GPU error":"page clipping and RGBX bytes",errors,0);
        if (!pass) chk("RGBX copy avoids staging",plot_accel_gpu_images(mc),before_page);
        unsetenv("CoreV5TE_TEST_IMAGE_GPU_ERROR");
    }
    unsetenv("CoreV5TE_FORCE_PAGE_GPU");
    chk("image calls keep Draw counters separate",draw_accel_gpu_submissions(mc),0);
    if (getenv("CoreV5TE_REQUIRE_IMAGE_GPU")) {
        chk("two image kernels completed",before_page,2);
        chk("page kernel completed once",plot_accel_gpu_images(mc),3);
    }

    JpegBlock blocks[3] = {};
    uint16_t q[128] = {};
    uint8_t samples[768] = {};
    for(auto &block:blocks)block.size=8;
    q[0]=8; q[1]=8; q[64+8]=4;
    blocks[0].coeff[0]=-140;
    blocks[1].coeff[1]=16;
    blocks[2].coeff[8]=-32;
    blocks[2].table=1;
    chk("JPEG invalid quantizer rejected",jpeg_gpu_decode(blocks,3,q,1,samples),0);
    chk("JPEG oversized batch rejected",jpeg_gpu_decode(blocks,jpeg_max_blocks+1,q,2,samples),0);
    cpu.set_reg(0,0x4a444332);
    cpu.set_reg(2,3);
    cpu.set_reg(3,sizeof(JpegBlock));
    chk("JPEG unavailable without user MMU",plot_accel_swi(0x76afe,cpu) && cpu.reg(0)==0,1);
    if (getenv("CoreV5TE_REQUIRE_IMAGE_GPU")) {
        chk("Metal JPEG decode",jpeg_gpu_decode(blocks,3,q,2,samples),1);
        const int wave[]={22,19,13,4,-4,-13,-19,-22};
        unsigned mismatches=0;
        for(unsigned i=0;i<64;++i) {
            mismatches+=samples[i]!=0;
            mismatches+=samples[256+i]!=128+wave[i%8];
            mismatches+=samples[512+i]!=128-wave[i/8];
        }
        chk("JPEG saturation, AC orientation and tables",mismatches,0);
        for(auto &block:blocks)block.size=16;
        chk("Metal JPEG 2x reconstruction",jpeg_gpu_decode(blocks,3,q,2,samples),1);
        const int wide[]={23,22,20,17,14,11,7,2,-2,-7,-11,-14,-17,-20,-22,-23};
        // Vertical coefficients round twice. 8956/16 rounds to 560,
        // then 560/32 rounds to 18, while the horizontal pass gives 17.
        const int vertical[]={-23,-22,-20,-17,-14,-11,-7,-2,2,7,11,14,18,20,22,23};
        mismatches=0;
        for(unsigned i=0;i<256;++i) {
            mismatches+=samples[i]!=0;
            mismatches+=samples[256+i]!=128+wide[i%16];
            mismatches+=samples[512+i]!=128+vertical[i/16];
        }
        chk("JPEG 2x colour samples",mismatches,0);
    }

    // Reconstruct a mixture of all five PNG filters from forward-filtered
    // samples, including the previous strip's final row and partial batches.
    uint8_t encoded[4096]={}, decoded[4096]={}, expected[4096]={};
    chk("reject overlong PNG strip",codec_gpu({1,9,33,3,0,0},encoded,decoded),0);
    encoded[0]=5;
    chk("unknown PNG filter falls back",codec_gpu({1,9,1,3,0,0},encoded,decoded),0);
    if(getenv("CoreV5TE_REQUIRE_IMAGE_GPU")) {
        unsigned errors=0;
        for(unsigned c=1;c<=4;++c)for(unsigned h:{2u,17u,32u}) {
            const unsigned pitch=19*c+1;
            for(unsigned x=0;x<pitch-1;++x)encoded[h*pitch+x]=uint8_t(37*x);
            for(unsigned y=0;y<h;++y) {
                unsigned filter=(y+4)%5;
                encoded[y*pitch]=filter;
                for(unsigned x=0;x<pitch-1;++x) {
                    unsigned i=y*pitch+x+1;
                    auto above=y ? expected+(y-1)*pitch+1 : encoded+h*pitch;
                    int a=x>=c ? expected[i-c] : 0,b=above[x],d=x>=c ? above[x-c] : 0;
                    int p=a+b-d,da=abs(p-a),db=abs(p-b),dd=abs(p-d);
                    int paeth=da<=db && da<=dd ? a : db<=dd ? b : d;
                    int predictors[]={0,a,b,(a+b)/2,paeth};
                    expected[i]=uint8_t(137*i+23*y*x);
                    encoded[i]=uint8_t(expected[i]-predictors[filter]);
                }
                expected[y*pitch]=0;
            }
            errors+=!codec_gpu({1,19,h,c,0,0},encoded,decoded);
            errors+=memcmp(expected,decoded,h*pitch)!=0;
        }
        chk("PNG mixed filters and strip boundaries",errors,0);
        uint8_t yuv[]={16,235,128,128};
        uint8_t bw[]={0,0,0,255,255,255,255,255};
        chk("WebP studio-range endpoints",codec_gpu({2,2,1,1,0,0},yuv,decoded) &&
             !memcmp(decoded,bw,8),1);
        uint8_t bgra[]={250,12,31,39}, restored[]={6,12,43,39}, rgba[]={31,12,250,39};
        chk("WebP inverse green wraps",codec_gpu({3,1,1,1,0,0},bgra,decoded) &&
             !memcmp(decoded,restored,4),1);
        chk("WebP alpha preserved",codec_gpu({4,1,1,1,0,0},bgra,decoded) &&
             !memcmp(decoded,rgba,4),1);
    }
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    constexpr unsigned W=1920,H=1080,P=W*4+64;
    std::vector<uint8_t> old(P*H,0x37),fresh(P*H,0x9a);
    chk("scan touched bytes",scan_rows(old.data(),P,fresh.data(),P,W,1,H-1),4*W*(H-2));
    unsigned wrong=0;
    for(unsigned y=0;y<H;++y)for(unsigned x=0;x<P;++x)
        wrong+=old[P*y+x]!=((y && y<H-1 && x<W*4)?0x9a:0x37);
    chk("parallel rows protect edges and padding",wrong,0);
    chk("unchanged scan",scan_rows(old.data(),P,fresh.data(),P,W,1,H-1),0);
    if(getenv("A15_BENCH_PAGE")){
        auto start=std::chrono::steady_clock::now();
        size_t total=0;
        for(int i=0;i<400;++i)total+=scan_rows(old.data(),P,fresh.data(),P,W,1,H-1);
        chk("repeated scans",total,0);
        printf("Scan us %.2f\n",std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count()/400);
    }
    mc.write32(R+0x18,W);mc.write32(R+0x1c,H);mc.write32(R+0x20,W*4);mc.write32(R+0x10,1);
    mc.write32(vdu+0xc0,Machine::kFbBase);mc.write32(vdu+0x80,W-1);mc.write32(vdu+0x84,H-1);
    mc.write32(vdu+0x88,W*4);mc.write32(vdu+0x50,0);mc.write32(vdu+0x54,0);
    mc.write32(vdu+0x58,W-1);mc.write32(vdu+0x5c,H-1);
    mc.write32(img,44+W*H*4);mc.write32(img+16,W-1);mc.write32(img+20,H-1);
    mc.write32(img+28,31);mc.write32(img+32,44);mc.write32(img+36,44);mc.write32(img+40,0x301680b5);
    auto pixels=mc.host_ram_span(img+44,W*H*4);
    if(!pixels)return 1;
    for(unsigned i=0;i<W*H*4;++i)pixels[i]=uint8_t(i*19+i/717);
    auto plot=[&]{
        cpu.set_reg(0,0x234);cpu.set_reg(2,img);cpu.set_reg(3,0);cpu.set_reg(4,0);
        cpu.set_reg(5,16);cpu.set_reg(6,0);cpu.set_reg(7,0);
        return plot_accel_swi(0x2e,cpu);
    };
    chk("1080p page",plot(),1);
    chk("all page bytes",memcmp(mc.framestore().data(),pixels,W*H*4)==0,1);
    if(getenv("A15_BENCH_PAGE")){
        auto start=std::chrono::steady_clock::now();
        for(int i=0;i<200;++i)if(!plot())return 1;
        printf("Full us %.2f\n",std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count()/200);
    }
    printf("\ntest_plot_accel: %d/%d passed%s\n", checks - fails, checks,
           fails ? "  <<< FAIL" : "");
    return fails ? 1 : 0;
}
