// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
#pragma once
#include "iris_workers.h"
namespace corev5te::a15video {
// Low-precision Skia src-over. Match the two VRSRA.U16 roundings.
inline U irisOver(U s,U d,bool swap) {
    if(swap)s=(s&0xff00ff00u)|((s&255)<<16)|((s>>16)&255);
    const U inv=255-(s>>24);
    if(!inv)return s;
    U out=0;
    for(U shift=0;shift<32;shift+=8){
        U p=((d>>shift)&255)*inv;
        p+=(p+128)>>8;
        out|=std::min(255u,((s>>shift)&255)+((p+128)>>8))<<shift;
    }
    return out;
}
template<class Read,class Match>
inline bool irisBlit(ARM& cpu,Read read,Match match){
    U x=cpu.reg(0),y=cpu.reg(1),right=cpu.reg(2),bottom=cpu.reg(3);
    if(!webJobs()||right<=x||bottom<=y||right>16384||bottom>16384||
       (cpu.reg(14)&3)||getenv("A15_NO_IRIS_BLIT"))return false;
    U w=right-x,h=bottom-y,n=w*h;
    if(n<8||n>2097152)return false;
    U prog,st[22];
    if(!read(cpu.reg(13),&prog,4)||!read(prog,st,sizeof st))return false;
    if(st[0]!=0x4900a50||st[2]!=0x4902ec4||st[4]!=0x4901554||
       st[6]!=0x4900988||st[8]!=0x4900834||st[10]!=0x49014b4)return false;
    const bool swap=st[12]==0x49026e8;
    U store=swap?14:18;
    if(!swap&&(st[12]!=0x490099c||st[14]!=0x49026e8||st[16]!=0x4900988))return false;
    if(st[store]!=0x4901504||st[store+2]!=0x4904608||st[11]!=st[store+1])return false;
    if(!match(0x490460c,0x63ebaafd)||!match(st[0],0x36ff072a)||!match(st[2],0x6ec5377c)||
       !match(st[4],0x1b9b3e68)||!match(st[6],0x69c56149)||!match(st[8],0x136cb498)||
       !match(st[10],0x8f686bc9)||!match(0x49026e8,0xd584b75a)||!match(st[store],0x9d25cac2)||
       !match(0x4904608,0xb0a538f3)||(!swap&&!match(st[12],0x402c45ce)))return false;
    struct Image {U addr,stride;float width,height;} src;
    U dst[2];float delta[2];uint8_t bias;
    if(st[5]>0xffffffaf||!read(st[5],&src,sizeof src)||!read(st[5]+80,&bias,1)||bias>1||
       !read(st[3],delta,8)||!read(st[11],dst,8))return false;
    for(float v:delta)if(!(v>=-16384&&v<=16384)||float(int(v))!=v)return false;
    // Integer translations leave every sample half a pixel from an edge.
    int sx=int(x)+int(delta[0]),sy=int(y)+int(delta[1]);
    if(sx<0||sy<0||!(sx+w<=src.width&&sy+h<=src.height&&src.width<=src.stride)||
       src.stride>65536||dst[1]<right||dst[1]>65536||((src.addr|dst[0])&3))return false;
    uint64_t a=src.addr+4ull*(sy*uint64_t(src.stride)+sx),b=dst[0]+4ull*(y*uint64_t(dst[1])+x);
    uint64_t ae=a+4ull*((h-1)*src.stride+w),be=b+4ull*((h-1)*dst[1]+w);
    if(ae>0x100000000ull||be>0x100000000ull||(a<be&&b<ae))return false;
    Span in,out;
    for(U i=0;i<h;i++)
        if(!in.map(cpu,U(a+i*src.stride*4),4*w,false)||!out.map(cpu,U(b+i*dst[1]*4),4*w,true))return false;
    // Reject physical aliases even when distinct virtual ranges were supplied.
    std::vector<uintptr_t> pages;
    for(auto p:in.pages)pages.push_back(uintptr_t(p.p)-(p.pa&4095));
    std::sort(pages.begin(),pages.end());
    for(auto p:out.pages)if(std::binary_search(pages.begin(),pages.end(),uintptr_t(p.p)-(p.pa&4095)))return false;
    std::vector<U> s(n),d(n);
    in.read(s.data());out.read(d.data());
    auto paint=[&](U lo,U hi){
        for(U i=lo*w;i<hi*w;i++)d[i]=irisOver(s[i],d[i],swap);
    };
    // Single scanlines dominate small repaints. Avoid waking workers for
    // short runs, and keep guest page translation on the emulation thread.
    if(n<4096||h==1)paint(0,h);
    else if(!bands("SkiaOver",h,n*4,paint))return false;
    out.write(cpu,d.data());
    cpu.set_reg(15,cpu.reg(14));return true;
}
}
