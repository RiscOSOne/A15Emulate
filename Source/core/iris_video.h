// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
#pragma once
#include "video_plane.h"
#include "iris_workers.h"
#include "iris_blit.h"
namespace corev5te::a15video {
// Exact Iris 2.00 ARM32 FFCodec callback ABI. Keep frame allocation,
// refcounts and timestamps in the guest. No guest code is overwritten.
constexpr U avcPC=0x455d400, vpPC=0x4786be4, allocPC=0x454e4c4, zeroPC=0x5375ba8, caller=0x454c804;
struct Stream {
    std::unique_ptr<Decoder> d;
    U key=0,context=0,priv=0,sp=0,frame=0,got=0,len=0,clear=0;
    bool pending=false;
    std::vector<uint8_t> pixels;
};
inline thread_local std::array<Stream,6> streams;
inline bool irisImpl(ARM& cpu,U pc){
    if(cpu.mode()!=MODE_USR||!cpu.arch_v7())return false;
    if(pc==0xb7841c||pc==0x48ec094)return raster(cpu,pc);
    // Let the guest execute flush and close as usual. Discard only the
    // matching decoder, including references held across a seek.
    if(pc==0xce1c||pc==0x175d4||pc==0x455e638||pc==0x47883f0){
        U key;
        if(cpu.try_user_phys(cpu.reg(0),false,key))
            for(auto& s:streams)if(s.d&&s.key==key&&!s.pending)s=Stream{};
        return false;
    }
    if(pc!=0x5371f7c && pc!=0x490460c && pc!=0xb67804 && pc!=0x13c965c && pc!=0x13c969c && pc!=0x5375cc0 && pc!=0xb67b70 && pc!=0x53764a8 && pc!=caller && cpu.reg(6)!=avcPC && cpu.reg(6)!=vpPC)return false;
    auto read=[&](U va,void* dst,U n){Span s;if(!s.map(cpu,va,n,false))return false;s.read(dst);return true;};
    auto word=[&](U va){U v=0;read(va,&v,4);return v;};
    auto put=[&](U va,U val){Span s;if(!s.map(cpu,va,4,true))return false;s.write(cpu,&val);return true;};
    auto matches=[&](U va,U expected){
        uint8_t data[64]; if(!read(va,data,sizeof data))return false;
        U h=2166136261u;
        for(auto b:data)h=(h^b)*16777619u;
        return h==expected;
    };
    // Opt-in for live32 only. Change the test at the existing cooperative
    // yield site. The guest still owns the counter store and pump guards.
    if(pc==0x5371f7c){
        if(!plane::handle || cpu.reg(0)!=0x07ed52e0 || (cpu.reg(1)&3) ||
           !(cpu.reg(1)&63) || !matches(0x5371f4c,0x96caa866) ||
           !matches(0x5371f84,0x4d9018cf))return false;
        // TST r1,#3 produces zero here, preserving C and V.
        cpu.set_cpsr_raw((cpu.cpsr() & ~0x80000000u) | 0x40000000u);
        cpu.set_reg(15,pc+4);
        static thread_local unsigned count=0;
        if(trace() && (++count==1 || !(count%1024)))
            fprintf(stderr,"IrisYield extra=%u end_us=%llu\n",count,(unsigned long long)a15jobs::micros());
        return true;
    }
    if(pc==0x490460c)return irisBlit(cpu,read,matches);
    if(pc==0xb67804){
        if(!plane::handle||!matches(pc,0x3c2d2318))return false;
        uint64_t stamp[3];
        // ARM32 GstBuffer pts, dts and duration, in nanoseconds.
        if(cpu.reg(1)<=0xffffffc0 && read(cpu.reg(1)+40,stamp,sizeof stamp)){
            plane::stamp=stamp[0];plane::interval=stamp[2];
            if(trace())fprintf(stderr,"Plane sample %llu %llu\n",(unsigned long long)stamp[0],(unsigned long long)stamp[2]);
        }
        return false;
    }
    if(pc==0x13c965c||pc==0x13c969c){
        // WebKit sets these properties after constructing the plane sink.
        // Keep the guest clock and real g_object_set calls. Let the bounded
        // Metal queue handle bursts instead of feeding late drops upstream.
        if(!plane::base||getenv("A15_GUEST_QOS"))return false;
        U cls=word(cpu.reg(0));
        if(trace())fprintf(stderr,"Plane config %x class=%x show=%x key=%x value=%u\n",pc,cls,word(cls+0x190),cpu.reg(1),cpu.reg(2));
        if(!cls||word(cls+0x190)!=0xb67804)return false;
        if(pc==0x13c965c&&cpu.reg(1)==0x5aa98ef&&cpu.reg(2)==1&&matches(pc,0xdb296e8))
            cpu.set_reg(2,0);
        if(pc==0x13c969c&&cpu.reg(1)==0x5d2660e&&cpu.reg(2)==100000000&&!cpu.reg(3)&&matches(pc,0xdb376b53)){
            cpu.set_reg(2,~0u);cpu.set_reg(3,~0u);
            if(trace())fprintf(stderr,"Plane timing host\n");
        }
        return false;
    }
    if(pc==0x5375cc0){
        U n=cpu.reg(2),dst=cpu.reg(0),src=cpu.reg(1);
        // Handle the short scanline copies in Iris without executing a
        // full NEON memcpy loop per row. Keep unknown callers on the guest.
        const U lr=cpu.reg(14);
        const bool row=lr==0xb67c7c || lr==0xb67d50 || lr==0x4861734;
        if(!plane::base||(lr&3)||n<(row?128u:32768u)||n>16777216||!matches(pc,0x1612fede))return false;
        Span a,b;
        if(!a.map(cpu,src,n,false)||!b.map(cpu,dst,n,true))return false;
        if(row && n<=4096){
            uint8_t line[4096];
            a.read(line);b.write(cpu,line);
            cpu.set_reg(15,lr);return true;
        }
        std::vector<uint8_t> copy(n);
        if(n<65536||!webJobs()||!bands("BufferCopy",U(a.pages.size()),n,[&](U lo,U hi){
            U pos=lo*4096-(lo?(src&4095):0);
            for(U i=lo;i<hi;++i){
                auto page=a.pages[i];
                memcpy(copy.data()+pos,page.p,page.n);
                pos+=page.n;
            }
        }))a.read(copy.data());
        b.write(cpu,copy.data());
        cpu.set_reg(15,cpu.reg(14));return true;
    }
    // Accelerate only mapped, writable large fills in the verified ARM32 runtime.
    if(pc==0x53764a8){
        U n=cpu.reg(2),dst=cpu.reg(0);
        if(!plane::base||(cpu.reg(14)&1)||n<32768||n>16777216||!matches(pc,0xf70a3553))return false;
        Span memory;
        if(!memory.map(cpu,dst,n,true))return false;
        const int byte=cpu.reg(1)&255;
        auto fill=[&](U first,U last){
            for(U i=first;i<last;i++)memset(memory.pages[i].p,byte,memory.pages[i].n);
        };
        U count=U(memory.pages.size());
        if(n<131072||!webJobs()||!independent(memory)||!bands("BufferFill",count,n,fill))fill(0,count);
        for(auto page:memory.pages)cpu.bus().jit_note_write_range(page.pa,page.n);
        cpu.set_reg(15,cpu.reg(14));return true;
    }
    U sp=cpu.reg(13),spkey;
    // The mapped GstVideoFrame is valid until unmap. Preserve GStreamer's
    // timing, clipping, buffer selection and release in the guest.
    if(pc==0xb67b70){
        if(!plane::handle||!cpu.reg(0)||!matches(pc,0xd436532d)||!matches(0xb67e28,0x1a0eff2f))return false;
        U info[36],self=cpu.reg(5);
        if(!read(sp+0x1c,info,sizeof info))return false;
        U index=info[0],w=info[4],h=info[5];
        auto& v=plane::view;
        if(index>1||w!=v.w||h!=v.h||word(self+0x298+4*index)!=plane::base+index*w*h*3/2)return false;
        bool planar=(v.format&15)==2;
        if(word(info[1]+0x48)!=(planar?3:2))return false;
        auto data=std::make_shared<std::vector<uint8_t>>(w*h*3/2);
        U offset=0;
        for(U i=0;i<(planar?3:2);i++){
            U addr=info[33+i],pitch=info[21+i],rows=i?h/2:h,width=i&&planar?w/2:w;
            if(!addr||pitch<width||pitch>16384||uint64_t(addr)+rows*pitch>0xffffffff)return false;
            Span src;
            if(pitch==width){if(!src.map(cpu,addr,width*rows,false))return false;}
            else for(U y=0;y<rows;y++)if(!src.map(cpu,addr+y*pitch,width,false))return false;
            src.read(data->data()+offset);
            offset+=width*rows;
        }
        plane::staged[index]=std::move(data);
        uint64_t timing[3];
        if(cpu.reg(6)<=0xffffffc0 && read(cpu.reg(6)+40,timing,sizeof timing)){
            plane::stamp=timing[0];plane::interval=timing[2];
        }
        cpu.set_reg(15,0xb67e28);return true;
    }
    if(!cpu.try_user_phys(sp,false,spkey))return false;
    if(pc==caller){
        for(auto& s:streams)if(s.pending&&s.sp==spkey&&s.d){
            auto done=[&](bool ok){
                if(trace())fprintf(stderr,"IrisVideo %u ctx=%x frame=%u delivered=%d end_us=%llu\n",s.d->codec,s.context,s.d->frames,int(ok),(unsigned long long)a15jobs::micros());
                s.pending=false;
                cpu.set_reg(0,ok?s.len:U(-22));cpu.set_reg(14,caller);cpu.set_reg(15,caller);return true;
            };
            if(!s.clear&&int(cpu.reg(0))<0)return done(false);
            U f[24]={};
            if(!read(s.frame,f,sizeof f))return done(false);
            const U w=s.d->w,h=s.d->h;
            if(f[17]!=w||f[18]!=h||f[20])return done(false);
            U offset=0;
            for(U i=0;i<3;i++){
                U width=i?w/2:w,height=i?h/2:h,stride=f[i+8];
                if(!f[i]||stride<width||stride>16384||uint64_t(f[i])+stride*height>0xffffffff)return done(false);
                Span dst;
                for(U y=0;y<height;y++)if(!dst.map(cpu,f[i]+y*stride,width,true)){
                    if(s.clear>i||word(zeroPC)!=0xe1a02001)return done(false);
                    s.clear=i+1;
                    U prep=zeroPC;
                    if(plane::base && f[i]+(height-1)*stride+width<0xffffe000){
                        U entry=plane::base+0xb00000;
                        constexpr U touch[]={0xe0811000,0xe5c00000,0xe2800a01,0xe1500001,
                                             0x3afffffb,0xe2411001,0xe5c11000,0xe12fff1e};
                        U actual[8];
                        if(read(entry,actual,sizeof actual)&&!memcmp(actual,touch,sizeof actual))prep=entry;
                    }
                    cpu.set_reg(0,f[i]);cpu.set_reg(1,(height-1)*stride+width);
                    cpu.set_reg(14,caller);cpu.set_reg(15,prep);return true;
                }
                dst.write(cpu,s.pixels.data()+offset);
                offset+=width*height;
            }
            return done(put(s.got,1));
        }
    }
    if(pc==caller)return false;
    pc=cpu.reg(6);
    const U ctx=cpu.reg(0),packet=cpu.reg(3),codec=pc==avcPC?1:2;
    U key;
    if(word(caller-4)!=0xe12fff36||
       !matches(0x454c7c0,0x190edf1b)||
       word(ctx+12)!=(codec==1?0x5f0faa8:0x5f3a114)||word(word(ctx+12)+80)!=pc||
       !cpu.try_user_phys(ctx,false,key))return false;
    U c[32],pkt[10];
    if(!read(ctx,c,sizeof c)||!read(packet,pkt,sizeof pkt))return false;
    U w=c[24],h=c[25];const U n=pkt[7];
    if(w<16||h<16||w>4096||h>2304||((w|h)&1)||n>8388608)return false;
    Stream* st=nullptr;
    for(auto& s:streams)if(s.d&&s.key==key&&s.context==ctx&&s.priv==c[6])st=&s;
    if(!n){
        if(!st)return false;
        *st=Stream{};
        cpu.set_reg(0,0);cpu.set_reg(15,caller);return true;
    }
    std::vector<uint8_t> input(n);
    if(!read(pkt[6],input.data(),n))return false;
    // WebM can switch resolution at a VP9 keyframe without replacing
    // AVCodecContext. Only profile 0, 8-bit 4:2:0 has this header layout.
    bool resize=false;
    Span dimensions;
    if(codec==2 && (input[0]&0xfc)==0x80){
        if(n<9 || input[1]!=0x49 || input[2]!=0x83 || input[3]!=0x42 ||
           (input[4]>>5)==7)return false;
        U x=1+((U(input[4]&15)<<12)|(U(input[5])<<4)|(input[6]>>4));
        U y=1+((U(input[6]&15)<<12)|(U(input[7])<<4)|(input[8]>>4));
        if(trace())fprintf(stderr,"VP9 key %ux%u ctx=%x guest=%ux%u coded=%ux%u active=%d\n",x,y,ctx,w,h,c[26],c[27],!!st);
        if(x<16||y<16||x>2048||y>1152||((x|y)&1))return false;
        resize=(x!=w || y!=h);
        if(resize && !dimensions.map(cpu,ctx+96,16,true))return false;
        if(st && !st->pending && (st->d->w!=x || st->d->h!=y)){*st=Stream{};st=nullptr;}
        w=x;h=y;
    }
    Request q{};q.codec=codec;q.w=w;q.h=h;q.op=2;
    if(!st){
        // The decoder text may still be paged out at its first invocation.
        // The FFCodec descriptor and active dispatch site are already resident.
        if(!matches(c[3],codec==1?0x24d00125:0xb6794e77)){
            if(trace())fprintf(stderr,"IrisVideo unsupported codec descriptor %x\n",c[3]);
            return false;
        }
        if(word(allocPC)&&!matches(allocPC,0x60962a30))return false;
        if(word(zeroPC)&&!matches(zeroPC,0x90c98468))return false;
        // Start only at independently decodable frames. Keep high-bit-depth,
        // reordered AVC and unsupported profiles on the guest path.
        if(codec==2 && (input[0]&0xfc)!=0x80)return false;
        // gst-libav may omit the packet key flag. Walk the AVC length
        // prefixes and open only at a complete IDR slice.
        if(codec==1){
            bool idr=false;
            for(size_t pos=0;pos<n;){
                if(n-pos<5)return false;
                const uint8_t* b=input.data()+pos;
                const U len=(U(b[0])<<24)|(U(b[1])<<16)|(U(b[2])<<8)|b[3];
                if(!len||len>n-pos-4)return false;
                if((b[4]&31)==5)idr=true;
                pos+=4+len;
            }
            if(!idr)return false;
        }
        for(auto& s:streams)if(!s.d){st=&s;break;}
        if(!st)return false;
        std::vector<uint8_t> config;
        if(codec==1){
            if(c[15]<7||c[15]>65536)return false;
            config.resize(c[15]);
            if(!read(c[14],config.data(),c[15])||config[0]!=1||config[1]!=66||(config[4]&3)!=3)return false;
        }
        auto d=std::make_unique<Decoder>();
        d->id=ctx;
        if(!d->open(q,config))return false;
        st->key=key;st->priv=c[6];st->context=ctx;st->d=std::move(d);
    }
    auto& s=*st;
    auto& d=*s.d;
    if(s.pending)return false;
    if(d.w!=w||d.h!=h||d.codec!=codec){s=Stream{};return false;}
    q.token=d.frames+1;
    const auto startUs=trace()?a15jobs::micros():0;
    int rc=d.submit(q,input);
    if(trace())fprintf(stderr,"IrisSubmit ctx=%x token=%llu bytes=%u rc=%d start_us=%llu end_us=%llu\n",
        ctx,(unsigned long long)q.token,(unsigned)n,rc,(unsigned long long)startUs,(unsigned long long)a15jobs::micros());
    // VP9 profile 0 can split a packet into invisible reference pictures
    // and a visible picture sharing one GStreamer codec frame. Feed each
    // reference to VideoToolbox, but leave the guest frame for display.
    // show_existing_frame has no show_frame bit and must stay visible.
    if(codec==2 && (input[0]&0xfa)==0x80 && (rc==0||rc==1)){
        if(trace())fprintf(stderr,"IrisVideo hidden VP9 header=%02x rc=%d\n",unsigned(input[0]),rc);
        if(!put(cpu.reg(2),0))return false;
        cpu.set_reg(0,n);
        cpu.set_reg(15,caller);
        return true;
    }
    s.pixels.resize(w*h*3/2);
    if(rc!=1||!d.pixels(true,s.pixels)){
        if(trace())fprintf(stderr,"IrisVideo failed rc=%d\n",rc);
        s=Stream{};return false;
    }
    // Publish actual size only after VideoToolbox produced a frame of
    // that size. Guest ff_get_buffer then negotiates matching strides.
    if(resize){
        U dims[4]={w,h,w,h};
        dimensions.write(cpu,dims);
        if(trace())fprintf(stderr,"VP9 resize %ux%u\n",w,h);
    }
    if(!put(ctx+0x78,0))return false;
    s.sp=spkey;s.frame=cpu.reg(1);s.got=cpu.reg(2);s.len=n;s.clear=0;s.pending=true;
    cpu.set_reg(2,0);cpu.set_reg(14,caller);cpu.set_reg(15,allocPC);
    return true;
}
inline bool iris(ARM* p,U pc){
    try{return irisImpl(*p,pc);}catch(...){return false;}
}
}
