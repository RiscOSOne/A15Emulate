// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
#pragma once
#include "a15_jobs.h"
#include "a15_video.h"
namespace corev5te::a15video {
inline bool webJobs(){
    static const bool enabled=!getenv("A15_NO_JOBS")&&!getenv("A15_NO_WEB_JOBS");
    return enabled && a15jobs::stats.batches && a15jobs::capacity()>1;
}
template<class F> bool bands(const char *name,U rows,U bytes,F fn){
    const U n=std::min(a15jobs::capacity(),rows);
    if(n<2)return false;
    std::array<uint64_t,4> busy{};
    auto start=a15jobs::micros();
    if(!a15jobs::pool().run(n,[&](U i){
        auto t=a15jobs::micros();
        fn(rows*i/n,rows*(i+1)/n);
        busy[i]=a15jobs::micros()-t;
    }))return false;
    auto& stats=a15jobs::stats;
    for(U i=0;i<n;++i)stats.us[i]+=busy[i];
    ++stats.batches;stats.items+=n;
    if(getenv("A15_JOBS_TRACE"))
        fprintf(stderr,"WebJobs %s lanes=%u units=%u bytes=%u elapsed_us=%llu end_us=%llu\n",
          name,n,rows,bytes,(unsigned long long)(a15jobs::micros()-start),(unsigned long long)a15jobs::micros());
    return true;
}
// Physical aliases must not be written by multiple lanes. Compare the
// actual host pages since a RAM bank can have several guest mappings.
inline bool independent(const Span& dst){
    std::vector<uintptr_t> addresses;
    addresses.reserve(dst.pages.size());
    for(auto p:dst.pages)addresses.push_back(reinterpret_cast<uintptr_t>(p.p)-(p.pa&4095));
    std::sort(addresses.begin(),addresses.end());
    return std::adjacent_find(addresses.begin(),addresses.end())==addresses.end();
}
inline bool raster(ARM& c,U pc){
    if(!webJobs())return false;
    auto read=[&](U addr,void* dst,U size){
        Span s;if(!s.map(c,addr,size,false))return false;s.read(dst);return true;
    };
    auto match=[&](U len,U hash){
        uint8_t text[560];
        if(len>sizeof text||!read(pc,text,len))return false;
        U h=2166136261u;
        for(U i=0;i<len;++i)h=(h^text[i])*16777619u;
        return h==hash;
    };
    const U sp=c.reg(13);
    if(sp>0xffffff80u)return false;
    if(pc==0x48ec094){
        // Skia solid 32-bit rectangle. Only write fully mapped packed rows.
        U w=c.reg(2),h,color=c.reg(1);
        if(w<16||w>8192||c.reg(3)!=4*w||(c.reg(14)&3)||
           !read(sp,&h,4)||!h||h>4096||w*h<16384||w*h>4194304||
           !match(560,0xa146c5ff))return false;
        Span dst;
        if(!dst.map(c,c.reg(0),4*w*h,true))return false;
        if((c.reg(0)&3)||!independent(dst))return false;
        if(!bands("SkiaFill",U(dst.pages.size()),4*w*h,[&](U lo,U hi){
            for(U i=lo;i<hi;i++){
                const auto& page=dst.pages[i];
                memset_pattern4(page.p,&color,page.n);
            }
        }))return false;
        for(auto p:dst.pages)c.bus().jit_note_write_range(p.pa,p.n);
        c.set_reg(15,c.reg(14));return true;
    }
    // ARM32 WebP output after incremental decode, before the guest stores
    // pixels. Leave partial rectangles and nontrivial blending to WebKit.
    U info[10],src[2],h,buffer,blend;
    U w=c.reg(4);
    if(!w||w>8192||!match(460,0xbe08da8c)||!read(sp+12,&h,4)||
       h<2||h>8192||w*h<4096||w*h>4194304||
       !read(c.reg(0),info,sizeof info)||!read(sp+24,&buffer,4)||
       buffer>0xffffffe0u||!read(buffer+16,src,sizeof src)||!read(sp+72,&blend,4))return false;
    if(info[5]||info[6]||info[3]!=w||info[7]!=w||info[8]!=h||
       info[2]<w*h||src[1]!=w*4)return false;
    U bytes=w*h*4;
    Span in,dst;
    if(!in.map(c,src[0],bytes,false)||!dst.map(c,info[1],bytes,true))return false;
    std::vector<U> rgba(w*h),out(w*h);
    in.read(rgba.data());
    if(blend)dst.read(out.data());
    bool premul=info[9]&255;
    if(blend){
        for(U i=0;i<w*h;++i){
            U alpha=rgba[i]>>24;
            if(alpha && alpha!=255 && (out[i]>>24))return false;
        }
    }
    if(!bands("WebP",h,bytes,[&](U lo,U hi){
        for(U i=lo*w;i<hi*w;++i){
            U v=rgba[i],alpha=v>>24;
            if(blend && !alpha)continue;
            auto channel=[&](U x){return premul?(x*alpha)/255:x;};
            out[i]=(alpha<<24)|(channel(v&255)<<16)|(channel((v>>8)&255)<<8)|channel((v>>16)&255);
        }
    }))return false;
    dst.write(c,out.data());
    c.set_reg(15,0xb78414);return true;
}
}
