// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
#pragma once
#include "a15_video.h"
#include "iris_workers.h"
#include <mutex>
#include <deque>
#include <chrono>

namespace corev5te::plane {
using namespace a15video;
struct Rect {int x,y,right,bottom;};
struct View {
    U revision=0,serial=0,format=0,w=0,h=0,window=0,owner=0;
    int x=0,y=0,dx=0,dy=0,dw=0,dh=0;
    bool visible=false;
    Rect limit={-65536,-65536,65536,65536};
    std::vector<Rect> clips;
    std::shared_ptr<std::vector<uint8_t>> frame;
};
inline std::mutex lock;
inline View view;
// Back-to-back due frames can land in the same display interval. Retain
// at most twelve, applying the current window position and clip at draw time.
using Clock=std::chrono::steady_clock;
inline thread_local uint64_t stamp=UINT64_MAX;
inline thread_local uint64_t interval=0;
inline bool peek=false;
inline uint64_t lastPTS=UINT64_MAX;
inline Clock::time_point nextDue;
inline U displayed=0;
inline std::shared_ptr<std::vector<uint8_t>> retained;
struct Due {Clock::time_point when;U serial;std::shared_ptr<std::vector<uint8_t>> pixels;};
inline std::deque<Due> due;
inline void flush(){
    due.clear();interval=0;lastPTS=stamp=UINT64_MAX;displayed=0;retained.reset();
}
inline void enqueue(View& v){
    using namespace std::chrono;
    const auto now=Clock::now();
    // Some calls run in the interpreter. Fill missing timestamps only
    // once the sink has supplied a plausible frame duration.
    const bool timed=interval>=8000000 && interval<=100000000;
    if(timed && stamp==UINT64_MAX) stamp=lastPTS==UINT64_MAX ? 0 : lastPTS+interval;
    if(stamp==UINT64_MAX || getenv("A15_NO_PACING")){
        nextDue=now;
    }else if(lastPTS==UINT64_MAX || stamp+100000000<lastPTS || stamp>lastPTS+250000000){
        due.clear();nextDue=now;
    }else{
        auto delta=stamp>lastPTS?stamp-lastPTS:0;
        if(timed && (delta<interval/2 || delta>interval*3/2))delta=interval;
        // Absorb short stalls. Speed up gently above six buffered frames,
        // keeping the outstanding deadlines intact when a burst arrives.
        if(due.size()>=6)delta=delta*9/10;
        auto step=duration_cast<Clock::duration>(nanoseconds(delta));
        nextDue=std::clamp(nextDue+step,now,now+milliseconds(350));
    }
    lastPTS=stamp;stamp=UINT64_MAX;
    if(due.size()>=12)due.pop_front();
    due.push_back({nextDue,v.serial,v.frame});
}
inline U base=0,handle=0,shown=~0u;
// The CPU thread owns the two staged buffers until PlaneShow publishes one.
inline std::shared_ptr<std::vector<uint8_t>> staged[2];
inline void reset(){
    std::lock_guard guard(lock);
    staged[0].reset();staged[1].reset();flush();base=handle=0; shown=~0u;
    auto rev=view.revision,id=view.serial;view={};view.revision=rev+1;view.serial=id;
}
inline View snapshot(){
    std::lock_guard guard(lock);
    View current=view;
    if(peek) current.visible=false;
    if(!due.empty() && (!retained || due.front().when<=Clock::now())){
        current.serial=due.front().serial;
        current.frame=due.front().pixels;
    }else if(retained){
        current.serial=displayed;
        current.frame=retained;
    }
    return current;
}
// A size check or a missing drawable must never consume a pending frame.
inline void submitted(U serial){
    std::lock_guard guard(lock);
    if(!due.empty() && due.front().serial==serial){
        displayed=serial;retained=due.front().pixels;due.pop_front();
    }
}
// A15F v1. Synchronously snapshot a mapped GstVideoFrame. Only publish
// after every guest row has been validated and copied. PlaneShow retains
// responsibility for clipping, attachment and visibility.
inline bool stage_frame(ARM& c,U address){
    U q[16]; Span header;
    if(!handle || (address&3) || !header.map(c,address,sizeof q,false))return false;
    header.read(q);
    std::lock_guard guard(lock);
    const U w=q[3],h=q[4],format=q[5],index=q[2];
    if(q[0]!=1 || q[1]!=handle || index>1 || !w || !h || w>2048 || h>1152 ||
       ((w|h)&1) || w!=view.w || h!=view.h || format!=(view.format&15) ||
       (format!=2 && format!=3))return false;
    Span pixels;
    for(U i=0;i<(format==2?3u:2u);++i){
        U src=q[6+i],pitch=q[9+i],rows=i?h/2:h,width=(i && format==2)?w/2:w;
        if(!src || pitch<width || pitch>16384 ||
           uint64_t(src)+(rows-1)*pitch+width>0x100000000ull)return false;
        if(pitch==width){
            if(!pixels.map(c,src,width*rows,false))return false;
        }else for(U y=0;y<rows;y++)
            if(!pixels.map(c,src+y*pitch,width,false))return false;
    }
    auto frame=std::make_shared<std::vector<uint8_t>>(w*h*3/2);
    // Page descriptors are immutable for this synchronous SWI. Disjoint
    // ranges of the host-owned frame can be filled independently even if
    // the guest source pages happen to alias.
    auto copyPages=[&](U first,U end) {
        size_t cursor=0;
        for(U i=0;i<first;++i)cursor+=pixels.pages[i].n;
        for(U i=first;i<end;++i) {
            const auto& page=pixels.pages[i];
            memcpy(frame->data()+cursor,page.p,page.n);
            cursor+=page.n;
        }
    };
    if(frame->size()<262144 || !webJobs() ||
       !bands("VideoPlane",U(pixels.pages.size()),U(frame->size()),copyPages))
        pixels.read(frame->data());
    staged[index]=std::move(frame);
    stamp=q[12]|(uint64_t(q[13])<<32);
    uint64_t duration=q[14]|(uint64_t(q[15])<<32);
    if(duration>=8000000 && duration<=100000000)interval=duration;
    if(trace())fprintf(stderr,"Plane direct %ux%u pts=%llu duration=%llu\n",w,h,
                       (unsigned long long)stamp,(unsigned long long)duration);
    return true;
}
inline bool service(U n,ARM& c){
    static const bool enabled=getenv("A15_METAL_VIDEO") && *getenv("A15_METAL_VIDEO")=='1';
    if(!enabled||c.mode()!=MODE_USR)return false;
    auto reg=[&](int i){return c.reg(i);};
    auto success=[&](){c.set_cpsr_raw(c.cpsr()&~PSR_V);return true;};
    if(n==0x7b13f && reg(1)==0x41313550){
        if(!base && reg(0) && !(reg(0)&4095) && reg(0)<=0xff400000 && reg(2)==0xc00000) base=reg(0);
        if(trace())fprintf(stderr,"Plane base %08x\n",base);
        c.set_reg(0,base);return success();
    }
    if(n==0x7b13f && reg(1)==0x41313546){
        bool ok=false;
        try {ok=base && stage_frame(c,reg(0));} catch(...) {ok=false;}
        c.set_reg(0,ok?1:0); return success();
    }
    if(!base)return false;
    n&=~0x20000u;
    if(n==0x71 || n==0x6f)n=reg(n==0x71?12:10)&~0x20000u;
    constexpr U first=0x5b980;
    if(n==0x39){
        char name[32]={};Span s;
        if(!s.map(c,reg(1),28,false)){
            // Iris maps string literals on first touch. The kernel can page
            // these in, but a host-side SWI probe cannot. Only recognise this
            // exact ARM32 image with its two already-read option strings.
            auto literal=[&](U va,const char* value){
                Span m;char buf[40]={};
                if(!m.map(c,va,strlen(value)+1,false))return false;
                m.read(buf);return !strcmp(buf,value);
            };
            constexpr U names[]={0x5d0c83f,0x5b9f759,0x5a762c6,0x5d0c854,
                                 0x5bcf6c6,0x5a5cde8,0x5c1803a,0x5d0c86a};
            for(U i=0;i<8;++i)if(reg(1)==names[i] &&
                    literal(0x5b67a67,"Iris$Plane") &&
                    literal(0x5aec5a9,"WEBKIT_DISABLE_COMPOSITING_MODE")){
                if(trace())fprintf(stderr,"Plane deferred name %u\n",i);
                c.set_reg(0,first+i);return success();
            }
            return false;
        }
        s.read(name);
        char* p=name+(*name=='X');
        if(strncmp(p,"BCMVideo_Plane",14))return false;
        const char* names[]={"Create","Show","Hide","Destroy","State","Info","SetClip","Attach"};
        for(U i=0;i<8;i++)if(!strcmp(p+14,names[i])){
            if(trace())fprintf(stderr,"Plane lookup %s\n",name);
            c.set_reg(0,(first+i)|(*name=='X'?0x20000:0));return success();
        }
        return false;
    }
    if(n<first||n>=first+8)return false;
    std::lock_guard guard(lock);
    auto &v=view;
    U a=reg(0),b=reg(1),d=reg(2),e=reg(3),f=reg(4),g=reg(5);
    if(trace())fprintf(stderr,"Plane op %u %x %x %x %x %x %x\n",n-first,a,b,d,e,f,g);
    if(n!=first && n!=first+5 && n!=first+6 && (!handle||a!=handle))return false;
    switch(n-first){
    case 5:c.set_reg(0,79);c.set_reg(1,0xc00000);c.set_reg(4,160);return success();
    case 0:{
        if(handle||!b||!d||b>2048||d>1152||((b|d)&1)||((a&15)!=2&&(a&15)!=3))return false;
        // Iris ARM32 retains the plane sink in fp across its SWI veneer.
        // Check caller and dimensions before using negotiated GstVideoInfo.
        U area=b*d;
        interval=0;
        U info[13]={};Span caps;
        if((reg(14)==0xb68448 || reg(14)==0xb685ac) && reg(11)<0xfffffd00 &&
           caps.map(c,reg(11)+0x204,sizeof info,false)){
            caps.read(info);
            U num=info[11],den=info[12];
            if(info[0]==b && info[1]==d && num && den){
                auto ns=1000000000ULL*den/num;
                if(ns>=8000000 && ns<=100000000)interval=ns;
            }
        }
        if(trace())fprintf(stderr,"Plane caps lr=%x size=%ux%u rate=%u/%u interval=%llu\n",reg(14),info[0],info[1],info[11],info[12],(unsigned long long)interval);
        v.format=a;v.w=b;v.h=d;handle=1;
        c.set_reg(0,handle);c.set_reg(1,area*3/2);
        c.set_reg(3,base);c.set_reg(4,base+area*3/2);c.set_reg(5,b);
        c.set_reg(6,area);c.set_reg(7,(a&15)==2?b/2:b);c.set_reg(8,area*5/4);c.set_reg(9,0);break;
    }
    case 1:{
        if(!f||!g||f>65536||g>65536)return false;
        if(b!=~0u){
            U size=v.w*v.h*3/2;Span src;
            if(b>1)return false;
            if(!staged[b] && shown==b && v.visible){
                v.dx=d;v.dy=e;v.dw=f;v.dh=g;break;
            }
            if(staged[b])v.frame=std::move(staged[b]);
            else {
                if(!src.map(c,base+b*size,size,false))return false;
                v.frame=std::make_shared<std::vector<uint8_t>>(size);src.read(v.frame->data());
            }
            if(shown!=b || !v.visible){
                ++v.serial;
                enqueue(v);
            }
            shown=b;
        }
        v.dx=d;v.dy=e;v.dw=f;v.dh=g;v.visible=true;break;
    }
    case 2:flush();v.visible=false;shown=~0u;break;
    case 3:flush();staged[0].reset();staged[1].reset();handle=0;shown=~0u;v.visible=false;v.frame.reset();v.owner=0;v.limit=View{}.limit;break;
    case 4:c.set_reg(0,shown);c.set_reg(1,~0u);c.set_reg(2,v.serial);return success();
    case 6:{
        if(g>64)return false;
        std::vector<Rect> rects(b?g:0);Span s;
        if(!rects.empty()){
            if(!s.map(c,f,g*16,false))return false;
            s.read(rects.data());
        }
        if(!b||!g||v.window!=a)flush();
        v.window=a;v.x=d;v.y=e;v.clips=std::move(rects);break;
    }
    case 7:{
        Span s;Rect r=View{}.limit;
        if(d){if(!s.map(c,d,16,false))return false;s.read(&r);}
        v.owner=b;v.limit=r;break;
    }
    }
    ++v.revision;return success();
}
}
