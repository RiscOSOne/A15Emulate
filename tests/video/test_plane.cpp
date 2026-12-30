// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
#include "../../Source/core/video_plane.h"
#include "../../Source/core/arm/mmu.h"
#include <cassert>
#define main run_vfp_tests
#include "../vfp/test_vfp.cpp"
#undef main

struct PlaneRam : FlatRam {
    using FlatRam::FlatRam;
    uint8_t* host_ram_span(uint32_t p,uint32_t n) override {
        return uint64_t(p)+n<=m.size()?m.data()+p:nullptr;
    }
};

int main(){
    using namespace corev5te::plane;
    setenv("A15_METAL_VIDEO","1",1);
    PlaneRam ram(8<<20); CP15 cp; MMU mmu(ram,cp); ARM c(ram);
    c.set_arch_v7(true); c.set_cp15(&cp); c.set_mmu(&mmu); c.reset();
    for(U i=0;i<8;i++)ram.write32(0x4000+4*i,(i<<20)|0xc02u);
    cp.write(0,2,0,0,0x4000); cp.write(0,3,0,0,1);cp.write(0,1,0,0,0x71);
    c.set_cpsr_raw(0x10); base=0x2000000;
    // Exercise serial and parallel dispatch with identical reference data.
    a15jobs::stats={};
    unsigned testNumber=0;
    for(auto dims : {std::pair<U,U>{1920,1080},{426,240},{1280,720},{1920,1080}}){
        for(U fmt:{2u,3u}){
            if(++testNumber==2) a15jobs::stats.batches=1;
            U w=dims.first,h=dims.second;
            c.set_reg(0,fmt); c.set_reg(1,w); c.set_reg(2,h);
            assert(service(0x7b980,c) && handle==1);
            U q[16]={1,1,1,w,h,fmt,0x10ffe,0x300ffe,0x500ffe,w+8,w+8,w+8,21,3,33333333,0};
            std::vector<uint8_t> expected;
            for(U i=0;i<(fmt==2?3u:2u);i++)
                for(U y=0;y<(i?h/2:h);y++)
                    for(U x=0;x<(i&&fmt==2?w/2:w);x++){
                        auto pixel=uint8_t(i*17+x+3*y);
                        expected.push_back(pixel);ram.write8(q[6+i]+q[9+i]*y+x,pixel);
                    }
            auto submit=[&](){
                memcpy(&ram.m[0x9ffc],q,sizeof q);
                c.set_reg(0,0x9ffc);c.set_reg(1,0x41313546);
                assert(service(0x7b13f,c));return c.reg(0);
            };
            assert(submit()==1 && staged[1] && *staged[1]==expected);
            assert(stamp==((3ull<<32)|21) && interval==33333333);
            auto good=staged[1];
            q[7]=0xfffffff0;assert(submit()==0 && staged[1]==good);
            q[7]=0x800000;assert(submit()==0 && staged[1]==good);
            q[7]=0x300ffe;q[9]=w-1;assert(submit()==0);
            q[9]=w+8;q[2]=2;assert(submit()==0);
            q[2]=1;q[3]=w-2;assert(submit()==0);
            c.set_reg(0,1);assert(service(0x7b983,c) && !staged[1]);
            printf("PASS %ux%u %s padded, cross-page, invalid spans, reset\n",w,h,fmt==2?"I420":"NV12");
        }
    }
    if(webJobs()) assert(a15jobs::stats.batches==6);
    printf("VideoPlane batches %u\n",unsigned(a15jobs::stats.batches-1));
}
