// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
namespace corev5te {
static const char *codecSource=R"MSL(
#include <metal_stdlib>
using namespace metal;
struct Params { uint mode,w,h,c,prior,more; };

// One SIMD group per channel. Lane r handles row r. The one-column
// stagger makes the result of lane r-1 available as the upper neighbour.
kernel void unfilter(device const uchar *src [[buffer(0)]],
                     device uchar *dst [[buffer(1)]],
                     constant Params &p [[buffer(2)]],
                     uint3 g [[threadgroup_position_in_grid]],
                     uint r [[thread_index_in_simdgroup]]) {
    uint stride=p.w*p.c+1, start=g.x+1+r*stride;
    uint filter=r<p.h ? src[r*stride] : 0;
    if(!g.x && r<p.h) dst[r*stride]=0;
    int left=0,corner=0;
    for(uint t=0;t<p.w+p.h-1;++t) {
        int above=simd_shuffle_up(left,1);
        if(!r && t<p.w) above=src[p.h*stride+t*p.c+g.x];
        uint x=t-r;
        if(r<p.h && x<p.w) {
            int predict=0;
            if(filter==1) predict=left;
            if(filter==2) predict=above;
            if(filter==3) predict=(above+left)>>1;
            if(filter==4) {
                uint a=abs(above-corner), b=abs(left-corner), d=abs(left+above-2*corner);
                predict=a<=b && a<=d ? left : b<=d ? above : corner;
            }
            uint pos=start+x*p.c;
            left=(int(src[pos])+predict)&255;
            dst[pos]=uchar(left);
            corner=above;
        }
    }
}
inline int chroma(device const uchar *plane,uint stride,uint x,uint y,uint nx,uint ny) {
    uint a=y*stride,b=ny*stride;
    return (9*int(plane[a+x])+3*(int(plane[a+nx])+int(plane[b+x]))+int(plane[b+nx])+8)>>4;
}
kernel void webPixels(device const uchar *src [[buffer(0)]],
                      device uchar4 *dst [[buffer(1)]],
                      constant Params &p [[buffer(2)]],
                      uint i [[thread_position_in_grid]]) {
    uint lines=p.h+p.prior-p.more;
    if(i>=p.w*lines)return;
    if(p.mode!=2) {
        uchar4 s=((device const uchar4 *)src)[i];
        if(p.mode==3) s+=uchar4(s.g,0,s.g,0);
        else s=s.bgra;
        dst[i]=s;
        return;
    }
    uint x=i%p.w,y=i/p.w, cw=(p.w+1)/2,ch=(p.h+1)/2+p.prior;
    uint u=x/2,v=(y+p.prior)/2;
    uint nx=(x&1)? min(u+1,cw-1) : max(u,1u)-1;
    uint ny=((y+p.prior)&1)? min(v+1,ch-1) : max(v,1u)-1;
    device const uchar *uv=src+p.w*lines;
    int U=chroma(uv,cw,u,v,nx,ny), V=chroma(uv+cw*ch,cw,u,v,nx,ny);
    int Y=(int(src[i])*19077)>>8;
    int3 rgb=int3(Y+((V*26149)>>8)-14234,
                  Y-((U*6419)>>8)-((V*13320)>>8)+8708,
                  Y+((U*33050)>>8)-17685);
    dst[i]=uchar4(uchar3(clamp(rgb>>6,0,255)),255);
}
)MSL";

struct CodecMetal {
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> png,web;
    id<MTLBuffer> input,output;
    CodecMetal() {
        id<MTLDevice> dev=MTLCreateSystemDefaultDevice();
        NSError *error=nil;
        id<MTLLibrary> lib=[dev newLibraryWithSource:@(codecSource) options:nil error:&error];
        if(!lib) {
            if(error)fprintf(stderr,"Image decoder Metal: %s\n",error.localizedDescription.UTF8String);
            return;
        }
        png=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"unfilter"] error:&error];
        web=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"webPixels"] error:&error];
        queue=[dev newCommandQueue];
        input=[dev newBufferWithLength:codec_capacity options:MTLResourceStorageModeShared];
        output=[dev newBufferWithLength:codec_capacity options:MTLResourceStorageModeShared];
    }
};

bool codec_gpu(const CodecParams &p,const uint8_t *src,uint8_t *dst)
{
    if(p.mode<1 || p.mode>4 || !p.w || !p.h || p.w>8192 || p.h>32 ||
       !p.c || p.c>4 || p.prior>1 || p.more>1 ||
       (p.mode!=2 && (p.prior || p.more)))return false;
    const unsigned lines=p.h+p.prior-p.more;
    if(!lines)return false;
    unsigned bytes=p.w*lines*4, input=bytes;
    if(p.mode==1) {
        bytes=(p.w*p.c+1)*p.h;
        input=bytes+p.w*p.c;
        for(unsigned y=0;y<p.h;++y)if(src[y*(p.w*p.c+1)]>4)return false;
    } else if(p.mode==2) input=p.w*lines+2*((p.w+1)/2)*((p.h+1)/2+p.prior);
    if(input>codec_capacity || bytes>codec_capacity)return false;
    @autoreleasepool {
        static thread_local CodecMetal m;
        auto pipe=p.mode==1 ? m.png : m.web;
        if(!pipe || !m.input || !m.output || (p.mode==1 && pipe.threadExecutionWidth!=32))return false;
        memcpy(m.input.contents,src,input);
        id<MTLCommandBuffer> cmd=[m.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
        if(!enc)return false;
        [enc setComputePipelineState:pipe];
        [enc setBuffer:m.input offset:0 atIndex:0];
        [enc setBuffer:m.output offset:0 atIndex:1];
        [enc setBytes:&p length:sizeof(p) atIndex:2];
        unsigned groups=p.mode==1 ? p.c : (p.w*lines+127)/128;
        [enc dispatchThreadgroups:MTLSizeMake(groups,1,1)
            threadsPerThreadgroup:MTLSizeMake(p.mode==1 ? 32 : 128,1,1)];
        [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
        if(cmd.status!=MTLCommandBufferStatusCompleted)return false;
        memcpy(dst,m.output.contents,bytes);
        return true;
    }
}
}
