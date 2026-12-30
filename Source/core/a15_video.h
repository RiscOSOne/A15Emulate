// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
#pragma once
#ifdef __APPLE__
#include <VideoToolbox/VideoToolbox.h>
#include <array>
#include <vector>
#include <memory>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include "arm/arm.h"

namespace corev5te::a15video {
using U=uint32_t;
constexpr U magic=0x41313556;
struct Request { U op,handle,codec,w,h,src,len,dst,capacity,token,outToken,flags; };
static_assert(sizeof(Request)==48);

template<class T> struct Ref {
    T p=nullptr;
    Ref()=default;
    Ref(const Ref&)=delete;
    void clear(){if(p)CFRelease(p);p=nullptr;}
    ~Ref(){clear();}
};
inline bool trace(){return getenv("A15_VIDEO_TRACE")!=nullptr;}
struct Decoder {
    U id=0,w=0,h=0,codec=0,frames=0;
    Ref<CMVideoFormatDescriptionRef> fmt;
    Ref<VTDecompressionSessionRef> session;
    Ref<CVPixelBufferRef> decoded,bgra;
    Ref<VTPixelTransferSessionRef> transfer;
    OSStatus status=0;
    U token=0;
    ~Decoder(){
        if(session.p)VTDecompressionSessionInvalidate(session.p);
        if(trace())fprintf(stderr,"A15Video closed id=%u frames=%u\n",id,frames);
    }
    static void output(void* ctx,void*,OSStatus err,VTDecodeInfoFlags info,
                       CVImageBufferRef image,CMTime pts,CMTime){
        auto& d=*static_cast<Decoder*>(ctx);
        if(err){d.status=err;return;}
        if(!image || (info&kVTDecodeInfo_FrameDropped))return;
        if(d.decoded.p){d.status=-1;return;}
        CFRetain(image);
        d.decoded.p=image;
        d.token=U(pts.value);
    }
    bool open(const Request& q,const std::vector<uint8_t>& config){
        w=q.w;h=q.h;codec=q.codec;
        auto type=codec==1?kCMVideoCodecType_H264:kCMVideoCodecType_VP9;
        if(codec==2)VTRegisterSupplementalVideoDecoderIfAvailable(type);
        if(!VTIsHardwareDecodeSupported(type))return false;
        // VP9 profile 0, 8-bit 4:2:0, unspecified colour primaries.
        const uint8_t vpc[]={1,0,0,0,0,0,0x82,2,2,2,0,0};
        Ref<CFDataRef> data;
        data.p=codec==1?CFDataCreate(nullptr,config.data(),config.size()):CFDataCreate(nullptr,vpc,sizeof vpc);
        auto dict=[](const void* key,const void* val){
            return CFDictionaryCreate(nullptr,&key,&val,1,&kCFTypeDictionaryKeyCallBacks,&kCFTypeDictionaryValueCallBacks);
        };
        if(!data.p)return false;
        Ref<CFDictionaryRef> atoms,ext,spec,attrs;
        atoms.p=dict(codec==1?CFSTR("avcC"):CFSTR("vpcC"),data.p);
        ext.p=dict(kCMFormatDescriptionExtension_SampleDescriptionExtensionAtoms,atoms.p);
        status=CMVideoFormatDescriptionCreate(nullptr,type,w,h,ext.p,&fmt.p);
        if(status)return false;
        spec.p=dict(kVTVideoDecoderSpecification_RequireHardwareAcceleratedVideoDecoder,kCFBooleanTrue);
        int format=kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange;
        Ref<CFNumberRef> number;
        number.p=CFNumberCreate(nullptr,kCFNumberIntType,&format);
        attrs.p=dict(kCVPixelBufferPixelFormatTypeKey,number.p);
        VTDecompressionOutputCallbackRecord cb={output,this};
        status=VTDecompressionSessionCreate(nullptr,fmt.p,spec.p,attrs.p,&cb,&session.p);
        if(status)return false;
        Ref<CFTypeRef> hw;
        status=VTSessionCopyProperty(session.p,kVTDecompressionPropertyKey_UsingHardwareAcceleratedVideoDecoder,nullptr,&hw.p);
        if(status || hw.p!=kCFBooleanTrue)return false;
        if(trace())fprintf(stderr,"A15Video id=%u codec=%s size=%ux%u hardware=1\n",id,codec==1?"H264":"VP9",w,h);
        return true;
    }
    int submit(const Request& q,const std::vector<uint8_t>& bytes){
        decoded.clear();
        status=0;
        if(q.op==3){
            auto rc=VTDecompressionSessionFinishDelayedFrames(session.p);
            if(rc)return rc;
        }else{
            Ref<CMBlockBufferRef> block;
            Ref<CMSampleBufferRef> sample;
            size_t len=bytes.size();
            if(CMBlockBufferCreateWithMemoryBlock(nullptr,nullptr,len,nullptr,nullptr,0,len,0,&block.p)||
               CMBlockBufferReplaceDataBytes(bytes.data(),block.p,0,len))return -5;
            CMSampleTimingInfo timing={kCMTimeInvalid,CMTimeMake(q.token,1),kCMTimeInvalid};
            if(CMSampleBufferCreateReady(nullptr,block.p,fmt.p,1,1,&timing,1,&len,&sample.p))return -6;
            // No asynchronous decode or temporal processing. No guest memory is retained.
            auto rc=VTDecompressionSessionDecodeFrame(session.p,sample.p,0,nullptr,nullptr);
            if(rc)return rc;
        }
        if(status)return status;
        if(!decoded.p)return 0;
        if(CVPixelBufferGetWidth(decoded.p)!=w||CVPixelBufferGetHeight(decoded.p)!=h||
           CVPixelBufferGetPixelFormatType(decoded.p)!=kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange)return -7;
        return 1;
    }
    bool pixels(bool planar,std::vector<uint8_t>& out){
        auto b=decoded.p;
        if(!planar){
            if(!transfer.p && VTPixelTransferSessionCreate(nullptr,&transfer.p))return false;
            if(!bgra.p && CVPixelBufferCreate(nullptr,w,h,kCVPixelFormatType_32BGRA,nullptr,&bgra.p))return false;
            if(VTPixelTransferSessionTransferImage(transfer.p,b,bgra.p))return false;
            b=bgra.p;
        }
        if(CVPixelBufferLockBaseAddress(b,kCVPixelBufferLock_ReadOnly))return false;
        auto base=planar?CVPixelBufferGetBaseAddressOfPlane(b,0):CVPixelBufferGetBaseAddress(b);
        auto stride=planar?CVPixelBufferGetBytesPerRowOfPlane(b,0):CVPixelBufferGetBytesPerRow(b);
        U row=planar?w:w*4;
        for(U y=0;y<h;y++)memcpy(out.data()+y*row,static_cast<uint8_t*>(base)+y*stride,row);
        if(planar){
            auto uv=static_cast<uint8_t*>(CVPixelBufferGetBaseAddressOfPlane(b,1));
            stride=CVPixelBufferGetBytesPerRowOfPlane(b,1);
            auto u=out.data()+w*h;
            auto v=u+w*h/4;
            for(U y=0;y<h/2;y++,uv+=stride)for(U x=0;x<w;x+=2){*u++=uv[x];*v++=uv[x+1];}
        }
        CVPixelBufferUnlockBaseAddress(b,kCVPixelBufferLock_ReadOnly);
        ++frames;
        return true;
    }
};
struct Span {
    struct Page {U pa,n;uint8_t* p;};
    std::vector<Page> pages;
    bool map(ARM& cpu,U va,U n,bool write){
        if(!va||uint64_t(va)+n>0x100000000ull)return false;
        while(n){
            U pa,count=std::min(n,4096u-(va&4095));
            if(!cpu.try_user_phys(va,write,pa)){
                if(trace())fprintf(stderr,"A15Video user mapping failed va=%08x write=%u\n",va,unsigned(write));
                return false;
            }
            auto ptr=cpu.bus().host_ram_span(pa,count);
            if(!ptr){
                if(trace())fprintf(stderr,"A15Video non-RAM va=%08x pa=%08x n=%u\n",va,pa,count);
                return false;
            }
            pages.push_back({pa,count,ptr});
            n-=count;va+=count;
        }
        return true;
    }
    void read(void* dst){
        auto p=static_cast<uint8_t*>(dst);
        for(auto a:pages){memcpy(p,a.p,a.n);p+=a.n;}
    }
    void write(ARM& cpu,const void* src){
        auto p=static_cast<const uint8_t*>(src);
        for(auto a:pages){
            memcpy(a.p,p,a.n);p+=a.n;
            cpu.bus().jit_note_write_range(a.pa,a.n);
        }
    }
};
inline thread_local std::array<std::unique_ptr<Decoder>,4> slots;
inline void reset(){for(auto& s:slots)s.reset();}
inline int dispatch(ARM& cpu,U addr){
    Span block;
    Request q{};
    if((addr&3)||!block.map(cpu,addr,sizeof q,false))return -1;
    block.read(&q);
    if(q.op==0)return magic;
    if(trace())fprintf(stderr,"A15Request op=%u handle=%u len=%u capacity=%u token=%u flags=%u\n",q.op,q.handle,q.len,q.capacity,q.token,q.flags);
    std::vector<uint8_t> bytes;
    if(q.op==1||q.op==2){
        if(q.len>8*1024*1024)return -1;
        Span src;
        if(q.len&&!src.map(cpu,q.src,q.len,false)){
            if(trace())fprintf(stderr,"A15Video input failed src=%x len=%u\n",q.src,q.len);
            return -1;
        }
        bytes.resize(q.len);
        src.read(bytes.data());
    }
    if(q.op==1){
        if(q.w<16||q.h<16||q.w>4096||q.h>2304||((q.w|q.h)&1)||
           (q.codec!=1&&q.codec!=2)||(q.codec==1&&(q.len<7||q.len>65536||bytes[0]!=1)))return -1;
        for(auto& s:slots)if(!s){
            static thread_local U next=0;
            auto d=std::make_unique<Decoder>();
            if(next>=0x7fffffff)next=0;
            d->id=++next;
            if(!d->open(q,bytes)){
                if(trace())fprintf(stderr,"A15Video open failed %d\n",int(d->status));
                return -2;
            }
            s=std::move(d);
            return s->id;
        }
        return -3;
    }
    for(auto& s:slots)if(s&&s->id==q.handle){
        if(q.op==4){s.reset();return 0;}
        if((q.op!=2&&q.op!=3)||(q.op==2&&!q.len)||q.flags>1)return -1;
        U n=s->w*s->h*(q.flags?3:8)/2;
        Span dst,token;
        if(q.capacity<n||!dst.map(cpu,q.dst,n,true)||!token.map(cpu,addr+40,4,true))return -4;
        std::vector<uint8_t> output(n);
        int rc=s->submit(q,bytes);
        if(rc==1){
            if(!s->pixels(q.flags,output))return -8;
            dst.write(cpu,output.data());
            token.write(cpu,&s->token);
        }
        if(trace())fprintf(stderr,"A15Video id=%u op=%u token=%u result=%d frames=%u\n",s->id,q.op,q.token,rc,s->frames);
        return rc>1?-9:rc;
    }
    if(trace())fprintf(stderr,"A15Video invalid session %u\n",q.handle);
    return -1;
}
inline bool service(ARM& cpu){
    if(cpu.mode()!=MODE_USR||!cpu.arch_v7()||cpu.reg(1)!=magic)return false;
    int rc=-1;
    try{if(!getenv("A15_NO_VIDEO"))rc=dispatch(cpu,cpu.reg(0));}catch(...){rc=-10;}
    if(trace()&&rc<0)fprintf(stderr,"A15Video error=%d lr=%x\n",rc,cpu.reg(14));
    cpu.set_reg(0,U(rc));cpu.set_cpsr_raw(cpu.cpsr()&~PSR_V);
    return true;
}
}
#endif
