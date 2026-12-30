// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "draw_gpu.h"
#include <cstdio>
#include <cstring>
#include <limits>
#include <algorithm>
#include <chrono>
#include <dispatch/dispatch.h>
#include <pthread.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <unistd.h>
namespace corev5te {
// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// Only separate, validated frame and staging buffers are eligible. Finish
// both halves before submitting to Metal or handing control back to ARM.
static void stage_rows(uint8_t *dst, size_t ds, const uint8_t *src, size_t ss,
                       size_t row, size_t rows) {
    struct Strips {
        uint8_t *dst;
        const uint8_t *src;
        size_t ds, ss, row, rows;
        bool trace;
        pthread_t workers[2];
    };
    static const bool parallel = !getenv("A15_SERIAL_STAGE");
    static const bool trace = getenv("A15_TRACE_STAGE") != nullptr;
    const bool split = parallel && rows >= 2 && row <= ds && row <= ss && row*rows >= 524288;
    Strips s{dst,src,ds,ss,row,rows,split && trace,{}};
    auto copy = [](void *opaque, size_t i) {
        auto &s=*static_cast<Strips*>(opaque);
        if (s.trace) s.workers[i]=pthread_self();
        const size_t first=i*s.rows/2, last=(i+1)*s.rows/2;
        auto *d=s.dst+first*s.ds;
        auto *p=s.src+first*s.ss;
        if(s.ds==s.row && s.ss==s.row) memcpy(d,p,(last-first)*s.row);
        else for(size_t y=0;y<last-first;++y) memcpy(d+y*s.ds,p+y*s.ss,s.row);
    };
    if (split) {
        dispatch_apply_f(2, DISPATCH_APPLY_AUTO, &s, copy);
        if (trace) fprintf(stderr,"Metal staging: bytes=%zu threads=%d\n",
                           row*rows, pthread_equal(s.workers[0],s.workers[1])?1:2);
    } else if (row==ss && row==ds) memcpy(dst,src,row*rows);
    else for(size_t y=0;y<rows;++y) memcpy(dst+y*ds,src+y*ss,row);
}

static const char *shader=R"MSL(
#include <metal_stdlib>
using namespace metal;
struct Edge {int x0,y0,x1,y1;uint boundary;};
struct Params {uint fb_offset,stride,screen_height,left,bottom,width,height,count,rule,colour,stroke;};
// A rational number with infinitesimal coefficients. The rightward offset is
// dominant; the upward offset breaks the remaining ties. No floating-point
// tolerance or antialiasing can change RISC OS's diamond coverage decisions.
struct Fraction {long n,d;int ex,ey;};
int compare(Fraction a,Fraction b) {
    long v=a.n*b.d-b.n*a.d;
    if(v) return v>0?1:-1;
    v=long(a.ex)*b.d-long(b.ex)*a.d;
    if(v) return v>0?1:-1;
    v=long(a.ey)*b.d-long(b.ey)*a.d;
    return v>0?1:(v<0?-1:0);
}
bool diamond(Edge e,long cx,long cy) {
    if(e.x0==e.x1 && e.y0==e.y1) return false;
    Fraction low={0,1,0,0},high={1,1,0,0};
    // Rotating by 45 degrees turns the inscribed diamond into a square.
    for(uint axis=0;axis<2;++axis) {
        long a=axis?long(e.x0)-e.y0-cx+cy:long(e.x0)+e.y0-cx-cy;
        long d=axis?long(e.x1)-e.y1-e.x0+e.y0:long(e.x1)+e.y1-e.x0-e.y0;
        if(!d) {if(a< -128 || a>=128) return false;continue;}
        Fraction f={-128-a,d,-1,axis?1:-1};
        Fraction g={128-a,d,-1,axis?1:-1};
        if(d<0) {
            f={-f.n,-f.d,-f.ex,-f.ey};g={-g.n,-g.d,-g.ex,-g.ey};
            Fraction temp=f;f=g;g=temp;
        }
        if(compare(f,low)>0) low=f;
        if(compare(g,high)<0) high=g;
        if(compare(low,high)>0) return false;
    }
    return true;
}
kernel void draw_path(device uint *frame [[buffer(0)]],
                      const device Edge *edges [[buffer(1)]],
                      constant Params &p [[buffer(2)]],uint2 tid [[thread_position_in_grid]]) {
    if(tid.x>=p.width || tid.y>=p.height) return;
    const uint x=p.left+tid.x,y=p.bottom+tid.y;
    const long cx=long(x)*256+128,cy=long(y)*256+128;
    bool covered=false;int winding=0;
    for(uint i=0;i<p.count;++i) {
        Edge e=edges[i];
        if(p.stroke) {
            if(e.boundary && cx>=min(e.x0,e.x1)-256 && cx<=max(e.x0,e.x1)+256 &&
               cy>=min(e.y0,e.y1)-256 && cy<=max(e.y0,e.y1)+256 && diamond(e,cx,cy)) {covered=true;break;}
        } else {
            long dx=long(e.x1)-e.x0,dy=long(e.y1)-e.y0;
            if(!dy || cy<=min(e.y0,e.y1) || cy>max(e.y0,e.y1)) continue;
            long cross=(cx-e.x0)*dy-(cy-e.y0)*dx;
            if((dy>0 && cross<=0) || (dy<0 && cross>=0)) winding+=dy>0?1:-1;
        }
    }
    if(!p.stroke) covered=p.rule==2 ? (winding&1)!=0 : winding!=0;
    if(covered) frame[(p.fb_offset+(p.screen_height-1-y)*p.stride)/4+x]=p.colour;
}
// Each stroke thread visits one major-axis pixel of one edge. Overlapping
// edges store the same solid colour atomically, with exact diamond coverage.
kernel void draw_stroke(device atomic_uint *frame [[buffer(0)]],
                        const device Edge *edges [[buffer(1)]],
                        constant Params &p [[buffer(2)]],uint3 tid [[thread_position_in_grid]]) {
    if(tid.y>=p.count) return;
    Edge e=edges[tid.z*p.count+tid.y];
    long dx=long(e.x1)-e.x0,dy=long(e.y1)-e.y0;
    if(!e.boundary || (!dx && !dy)) return;
    bool horizontal=abs(dx)>=abs(dy);
    long a=horizontal?e.x0:e.y0,b=horizontal?e.x1:e.y1;
    uint origin=horizontal?p.left:p.bottom,extent=horizontal?p.width:p.height;
    uint pos=uint(max(int(origin),(int(min(a,b))>>8)-1))+tid.x;
    if(pos>=origin+extent) return;
    long major=long(pos)*256+128;
    if(major<min(a,b)-256 || major>max(a,b)+256) return;
    // A line of slope at most one cannot reach another pixel diamond
    // if it passes strictly inside one at this major-axis centre. Use
    // floating point only to propose a pixel. A strict integer determinant
    // proves the choice. Endpoint extensions and ties use diamond() below.
    if(major>=min(a,b) && major<=max(a,b)) {
        long u=horizontal?e.y0:e.x0,dm=b-a,dn=horizontal?dy:dx;
        int guess=int(floor((float(int(u))+float(int(major-a))*float(int(dn))/float(int(dm)))/256.0f));
        long error=(long(guess)*256+128-u)*dm-(major-a)*dn;
        if(abs(error)<128*abs(dm)) {
            uint x=horizontal?pos:uint(guess),y=horizontal?uint(guess):pos;
            if(x>=p.left && y>=p.bottom && x<p.left+p.width && y<p.bottom+p.height)
                atomic_store_explicit(frame+(p.fb_offset+(p.screen_height-1-y)*p.stride)/4+x,p.colour,memory_order_relaxed);
            return;
        }
    }
    long minor=(horizontal?e.y0:e.x0)+(major-a)*(horizontal?dy:dx)/(horizontal?dx:dy);
    int near=int(minor>>8);
    for(int delta=-2;delta<=2;++delta) {
        int x=horizontal?int(pos):near+delta;
        int y=horizontal?near+delta:int(pos);
        if(x<int(p.left) || y<int(p.bottom) || x>=int(p.left+p.width) || y>=int(p.bottom+p.height)) continue;
        if(diamond(e,long(x)*256+128,long(y)*256+128))
            atomic_store_explicit(frame+(p.fb_offset+(p.screen_height-1-uint(y))*p.stride)/4+uint(x),p.colour,memory_order_relaxed);
    }
}
// A single closed y-monotone contour crosses a scanline twice or
// not at all. The two upward/downward crossings delimit the same span
// for even-odd and nonzero winding. Each SIMD group owns one scanline.
kernel void draw_span(device atomic_uint *frame [[buffer(0)]],
                      const device Edge *edges [[buffer(1)]],constant Params &base [[buffer(2)]],
                      constant uint *clips [[buffer(3)]],
                      uint3 group [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]],uint lanes [[threads_per_simdgroup]]) {
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Each contour has its own horizontal clip and row origin.
    Params p=base;
    p.left=clips[group.y*3];
    p.bottom=clips[group.y*3+1];
    p.width=clips[group.y*3+2];
    uint y=p.bottom+group.x;
    long cy=long(y)*256+128;
    uint left=p.width,right=0;
    for(uint i=lane;i<p.count;i+=lanes) {
        Edge e=edges[group.y*p.count+i];
        if(cy<=min(e.y0,e.y1) || cy>max(e.y0,e.y1))continue;
        // Count pixel centres at or left of the crossing. Search inside
        // the clip rectangle so there is no signed rounding or FP divide.
        long dy=long(e.y1)-e.y0;
        long n=(long(e.x0)-long(p.left)*256-128)*dy+(cy-e.y0)*(long(e.x1)-e.x0);
        if(dy<0){dy=-dy;n=-n;}
        uint lo=0,hi=p.width;
        while(lo<hi) {
            uint mid=(lo+hi)/2;
            if(long(mid)*256*dy<=n) lo=mid+1;
            else hi=mid;
        }
        left=min(left,lo);right=max(right,lo);
    }
    left=simd_min(left);right=simd_max(right);
    uint row=(p.fb_offset+(p.screen_height-1-y)*p.stride)/4+p.left;
    for(uint x=left+lane;x<right;x+=lanes)
        atomic_store_explicit(frame+row+x,p.colour,memory_order_relaxed);
}
// One group owns a scanline. Edge crossings become integer winding deltas;
// a parallel prefix sum then shades the row. Work scales with edges + pixels,
// rather than their product. All boundary decisions remain integer-exact.
kernel void draw_fill(device uint *frame [[buffer(0)]],
                      const device Edge *edges [[buffer(1)]],constant Params &p [[buffer(2)]],
                      threadgroup atomic_int *events [[threadgroup(0)]],
                      uint3 group [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]],uint lanes [[threads_per_simdgroup]]) {
    const uint y=p.bottom+group.x;
    for(uint x=tid;x<p.width+64;x+=64) atomic_store_explicit(events+x,0,memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const long cy=long(y)*256+128;
    for(uint i=tid;i<p.count;i+=64) {
        Edge e=edges[i];
        long dx=long(e.x1)-e.x0,dy=long(e.y1)-e.y0;
        if(!dy || cy<=min(e.y0,e.y1) || cy>max(e.y0,e.y1)) continue;
        long numerator=long(e.x0)*dy+(cy-e.y0)*dx-128*dy,denominator=256*dy;
        if(denominator<0) {numerator=-numerator;denominator=-denominator;}
        long last=numerator/denominator;
        if(numerator%denominator<0) --last;
        long end=min(last,long(p.left+p.width-1))-p.left;
        if(end<0) continue;
        int sign=dy>0?1:-1;
        atomic_fetch_add_explicit(events,sign,memory_order_relaxed);
        if(end+1<p.width) atomic_fetch_sub_explicit(events+end+1,sign,memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint chunk=(p.width+63)/64,first=min(p.width,tid*chunk),last=min(p.width,first+chunk);
    int sum=0;
    for(uint x=first;x<last;++x) sum+=atomic_load_explicit(events+x,memory_order_relaxed);
    int winding=simd_prefix_exclusive_sum(sum);
    if(lane==lanes-1)
        atomic_store_explicit(events+p.width+tid/lanes,winding+sum,memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=0;i<tid/lanes;++i)
        winding+=atomic_load_explicit(events+p.width+i,memory_order_relaxed);
    for(uint x=first;x<last;++x) {
        winding+=atomic_load_explicit(events+x,memory_order_relaxed);
        if(p.rule==2 ? (winding&1)!=0 : winding!=0)
            frame[(p.fb_offset+(p.screen_height-1-y)*p.stride)/4+p.left+x]=p.colour;
    }
}
struct Icon { uint x,y,sx,sy,stride,first,mask,colours[16]; };
struct IconJob { Params p; Icon q; uint offset; };
// Copyright (c) RISC OS Technologies 2026. All rights reserved.
struct SpriteVertex { float4 position [[position]]; uint index [[flat]]; };
vertex SpriteVertex sprite_vertex(uint vertexID [[vertex_id]], uint i [[instance_id]],
                                  device const IconJob *jobs [[buffer(0)]]) {
    device const Params &p=jobs[i].p;
    uint x=p.left+((vertexID&1)?p.width:0);
    uint y=p.bottom+((vertexID&2)?p.height:0);
    SpriteVertex v;
    v.position=float4(float(x)*8.0f/float(p.stride)-1.0f,
                      float(y)*2.0f/float(p.screen_height)-1.0f,0.0f,1.0f);
    v.index=i;
    return v;
}
fragment uint sprite_fragment(SpriteVertex v [[stage_in]],
                              device const IconJob *jobs [[buffer(0)]],
                              device const uchar *data [[buffer(1)]]) {
    device const Params &p=jobs[v.index].p;
    device const Icon &q=jobs[v.index].q;
    data+=jobs[v.index].offset;
    uint col=uint(v.position.x)-p.left;
    uint row=uint(v.position.y)-(p.screen_height-p.bottom-p.height);
    if(col>=p.width || row>=p.height)discard_fragment();
    uint x=q.first+(((col+q.x)*q.sx)>>16);
    uint y=((row+q.y)*q.sy)>>16;
    uint off=y*q.stride+x/2,shift=(x&1)*4;
    if(q.mask && !((data[q.mask+off]>>shift)&15))discard_fragment();
    return q.colours[(data[off]>>shift)&15]|0xff000000u;
}
kernel void indexed_icon(device uint *frame [[buffer(0)]],
                         device const uchar *data [[buffer(1)]],
                         constant IconJob *jobs [[buffer(2)]],
                         uint3 pos [[thread_position_in_grid]]) {
    constant Params &p=jobs[pos.z].p;
    constant Icon &q=jobs[pos.z].q;
    data+=jobs[pos.z].offset;
    if(pos.x>=p.width || pos.y>=p.height)return;
    uint x=q.first+(((pos.x+q.x)*q.sx)>>16);
    uint y=((pos.y+q.y)*q.sy)>>16;
    uint off=y*q.stride+x/2, shift=(x&1)*4;
    if(q.mask && !((data[q.mask+off]>>shift)&15))return;
    uint row=p.screen_height-p.bottom-p.height+pos.y;
    frame[(p.fb_offset+row*p.stride)/4+p.left+pos.x]=
        q.colours[(data[off]>>shift)&15]|0xff000000u;
}
struct ImageParams {
    uint width,height,x,y,step_x,step_y,src_width,src_height,mask_stride,opaque_bits;
};
kernel void image_plot(device const uint *src [[buffer(0)]],
                       device const uchar *mask [[buffer(1)]],
                       device uint *dst [[buffer(2)]],
                       constant ImageParams &p [[buffer(3)]],
                       uint2 pos [[thread_position_in_grid]]) {
    if (pos.x>=p.width || pos.y>=p.height) return;
    uint x=min(((pos.x+p.x)*p.step_x)>>16,p.src_width-1);
    uint y=min(((pos.y+p.y)*p.step_y)>>16,p.src_height-1);
    uint i=pos.y*p.width+pos.x;
    uint pixel=src[y*p.src_width+x];
    if (!p.mask_stride) {dst[i]=pixel|p.opaque_bits;return;}
    uint m=mask[y*p.mask_stride+x];
    if (!m) return;
    uint a=m+(m>>7);
    uint3 shift=uint3(0,8,16);
    uint3 s=(uint3(pixel)>>shift)&255u, d=(uint3(dst[i])>>shift)&255u;
    uint3 result=((s*a)>>8)+((d*(256u-a))>>8);
    dst[i]=0xff000000u|result.x|(result.y<<8)|(result.z<<16);
}
)MSL";
struct MetalDraw {
    struct Call {
        std::vector<DrawGpuEdge> edges;
        DrawGpuParams params;
        IconParams icon{};
        // Copyright (c) RISC OS Technologies 2026. All rights reserved.
        // Retain one immutable byte snapshot per contiguous sequence of
        // identical sprites. Indices survive growth of the command vector.
        std::vector<uint8_t> snapshot{};
        size_t source=0;
        void replay(uint8_t *frame,const std::vector<Call> &batch) const {
            const auto &p=params;
            if(!icon.stride) {draw_cpu_raster(frame,edges,p);return;}
            const auto &packed=batch[source].snapshot;
            for(unsigned y=0;y<p.height;++y) {
                auto *line=frame+p.fb_offset+(p.screen_height-p.bottom-p.height+y)*p.stride+p.left*4;
                unsigned sy=((y+icon.y)*icon.sy)>>16;
                for(unsigned x=0;x<p.width;++x) {
                    unsigned sx=icon.first+(((x+icon.x)*icon.sx)>>16);
                    unsigned off=sy*icon.stride+sx/2,shift=(sx&1)*4;
                    if(icon.mask && !((packed[icon.mask+off]>>shift)&15))continue;
                    uint32_t colour=icon.colours[(packed[off]>>shift)&15]|0xff000000u;
                    memcpy(line+4*x,&colour,4);
                }
            }
        }
    };
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pipeline,fill,stroke,icons,span;
    id<MTLComputePipelineState> image;
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    id<MTLRenderPipelineState> sprite_pipeline;
    id<MTLBuffer> sprite_jobs,sprite_data;
    id<MTLTexture> sprite_surface;
    size_t sprite_offset=0;
    bool instanced=false;
    uint64_t rendered=0;
    id<MTLBuffer> image_src,image_dst,image_mask;
    uint64_t images=0,completed_icons=0;
    id<MTLBuffer> pixels;
    bool direct=false;
    std::vector<id<MTLBuffer>> edge_buffers;
    id<MTLSharedEvent> completion;
    id<MTLCommandBuffer> command;
    id<MTLComputeCommandEncoder> encoder;
    id<MTLComputePipelineState> bound;
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Only commands since the last barrier may still conflict. An entire
    // run of solid atomic writes of one colour is safe even with overlap.
    // Other kernels may run together only on disjoint clipped rectangles.
    size_t first_unordered=0;
    bool solid_run=false;
    bool overlaps(const DrawGpuParams &p) const {
        for(size_t j=first_unordered;j<calls.size();++j) {
            const auto &q=calls[j].params;
            if(p.left<q.left+q.width && q.left<p.left+p.width &&
               p.bottom<q.bottom+q.height && q.bottom<p.bottom+p.height)return true;
        }
        return false;
    }
    void order(const DrawGpuParams &p, bool solid) {
        const size_t i=calls.size();
        if(!i) {first_unordered=0;solid_run=solid;return;}
        if(solid && solid_run && calls.back().params.colour==p.colour) return;
        if(overlaps(p)) {
            [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
            first_unordered=i;
            solid_run=solid;
            return;
        }
        solid_run=false;
    }
    size_t queued_bytes=0;
    static constexpr size_t capacity=192;
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // A single retained replacement draw still needs just one replay
    // entry regardless of the number of identical writes. Bound logical
    // calls independently for this case. A different draw resumes the
    // normal batch limit. Reads and explicit flushes still synchronise.
    static constexpr size_t single_draw_limit=1024;
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // A direct icon grid can encode many calls in one upload. Count the
    // buffers separately, so extending the queue never grows the pool.
    static constexpr size_t icon_capacity=2*capacity;
    static constexpr size_t upload_budget=8u<<20;
    size_t icon_slots=0;
    bool compact_icons=true;
    std::vector<Call> calls;
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Draw paths here only replace pixels with a solid colour. Consecutive
    // identical writes within this coherence interval have the same result
    // when replayed once, including after a command buffer error. Never
    // compare across an icon, a flush, or an intervening different path.
    // The direct buffer retains this allocation for the life of the context.
    const uint8_t *bound_frame=nullptr;
    uint32_t bound_bytes=0;
    unsigned repeats=0;
    uint64_t merged_paths=0;
    bool repeats_last(const DrawGpuParams &p,const std::vector<DrawGpuEdge> &edges) const {
        if(calls.empty())return false;
        const auto &last=calls.back();
        const auto &q=last.params;
        return !last.icon.stride && q.fb_offset==p.fb_offset && q.stride==p.stride &&
               q.screen_height==p.screen_height && q.left==p.left && q.bottom==p.bottom &&
               q.width==p.width && q.height==p.height && q.stroke==p.stroke &&
               q.rule==p.rule && q.colour==p.colour && q.count==p.count &&
               last.edges.size()==edges.size() &&
               !memcmp(last.edges.data(),edges.data(),edges.size()*sizeof(DrawGpuEdge));
    }
    DrawGpuParams geometry{};
    uint32_t left=0,right=0,bottom=0,top=0;
    uint64_t submissions=0,path_batches=0,batches=0,trace_bucket=0,work=0;
    double elapsed_us=0;
    bool failed=false;
    bool initialise() {
        device=MTLCreateSystemDefaultDevice();if(!device)return false;
        NSError *error=nil;
        id<MTLLibrary> library=[device newLibraryWithSource:[NSString stringWithUTF8String:shader]
                                                   options:nil error:&error];
        if(!library) {fprintf(stderr,"draw_gpu: shader compile: %s\n",error.description.UTF8String);return false;}
        pipeline=[device newComputePipelineStateWithFunction:[library newFunctionWithName:@"draw_path"] error:&error];
        fill=[device newComputePipelineStateWithFunction:[library newFunctionWithName:@"draw_fill"] error:&error];
        span=[device newComputePipelineStateWithFunction:[library newFunctionWithName:@"draw_span"] error:&error];
        stroke=[device newComputePipelineStateWithFunction:[library newFunctionWithName:@"draw_stroke"] error:&error];
        icons=[device newComputePipelineStateWithFunction:[library newFunctionWithName:@"indexed_icon"] error:&error];
        image=[device newComputePipelineStateWithFunction:[library newFunctionWithName:@"image_plot"] error:&error];
        if(!getenv("A15_NO_SPRITE_RENDER")) {
            auto desc=[MTLRenderPipelineDescriptor new];
            desc.vertexFunction=[library newFunctionWithName:@"sprite_vertex"];
            desc.fragmentFunction=[library newFunctionWithName:@"sprite_fragment"];
            desc.colorAttachments[0].pixelFormat=MTLPixelFormatR32Uint;
            sprite_pipeline=[device newRenderPipelineStateWithDescriptor:desc error:&error];
            if(!sprite_pipeline)fprintf(stderr,"sprite renderer: %s\n",error.description.UTF8String);
        }
        queue=[device newCommandQueue];completion=[device newSharedEvent];
        if(!pipeline || !fill || !stroke || !queue || !completion)return false;
        calls.reserve(capacity);edge_buffers.reserve(capacity);
        fprintf(stderr,"draw_gpu: Metal compute ready on %s\n",device.name.UTF8String);
        return true;
    }
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // A run shares its height, colour and edge count. Keep each contour in
    // its own grid slice so crossings never leak into the adjacent fill.
    // Only solid atomic stores commute. End the run before order() can
    // insert a barrier or the next draw can change any encoder binding.
    unsigned pending=0, run_length=0;
    size_t run_slot=0;
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Each slice has its own clip. The height and edge count stay
    // uniform so each threadgroup addresses exactly one valid row.
    uint32_t span_clips[capacity][3];
    static_assert(sizeof(span_clips)<4096);
    void span_clip(unsigned index,const DrawGpuParams &p) {
        span_clips[index][0]=p.left;
        span_clips[index][1]=p.bottom;
        span_clips[index][2]=p.width;
    }
    uint64_t joined_lines=0, joined_spans=0;
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Clip and palette belong to each slice. Only equal-size rectangles
    // disjoint from every draw since the last barrier may share a grid.
    struct IconJob { DrawGpuParams p; IconParams q; uint32_t offset; };
    static constexpr unsigned max_icons=28;
    static_assert(sizeof(IconJob)==140 && sizeof(IconJob)*max_icons<4096);
    IconJob jobs[max_icons];
    unsigned queued_icons=0;
    size_t icon_bytes=0;
    uint64_t joined_icons=0;
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // The original queue keeps immutable CPU snapshots. Draw them
    // as ordered instances on a linear view of the shared framebuffer.
    bool prepare_instances(const DrawGpuParams &p) {
        if(!sprite_pipeline || p.stride>4096*4 || p.screen_height>4096)return false;
        const auto align=[device minimumLinearTextureAlignmentForPixelFormat:MTLPixelFormatR32Uint];
        if(!align || p.fb_offset%align || p.stride%align || (p.stride&3))return false;
        if(!sprite_surface || sprite_surface.width!=p.stride/4 ||
           sprite_surface.height!=p.screen_height || sprite_offset!=p.fb_offset) {
            auto d=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint
                    width:p.stride/4 height:p.screen_height mipmapped:NO];
            d.storageMode=MTLStorageModeShared;
            d.usage=MTLTextureUsageRenderTarget;
            sprite_surface=[pixels newTextureWithDescriptor:d offset:p.fb_offset bytesPerRow:p.stride];
            sprite_offset=p.fb_offset;
        }
        if(!sprite_jobs)sprite_jobs=[device newBufferWithLength:2*icon_capacity*sizeof(IconJob)
                                                       options:MTLResourceStorageModeShared];
        return sprite_surface && sprite_jobs;
    }
    bool render_instances() {
        auto *jobs_out=static_cast<IconJob*>(sprite_jobs.contents);
        const bool shared=calls.back().source==0;
        if(!shared && (!sprite_data || sprite_data.length<queued_bytes)) {
            const size_t size=(queued_bytes+65535)&~size_t(65535);
            sprite_data=[device newBufferWithLength:size options:MTLResourceStorageModeShared];
            if(!sprite_data)return false;
        }
        size_t end=0;
        for(size_t i=0;i<calls.size();++i) {
            const auto &c=calls[i];
            uint32_t offset=0;
            if(!shared && i==c.source) {
                if(c.snapshot.size()>queued_bytes-end)return false;
                offset=uint32_t(end);
                memcpy(static_cast<uint8_t*>(sprite_data.contents)+end,c.snapshot.data(),c.snapshot.size());
                end+=c.snapshot.size();
            } else if(!shared)offset=jobs_out[c.source].offset;
            jobs_out[i]={c.params,c.icon,offset};
        }
        auto pass=[MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture=sprite_surface;
        pass.colorAttachments[0].loadAction=MTLLoadActionLoad;
        pass.colorAttachments[0].storeAction=MTLStoreActionStore;
        command=[queue commandBuffer];
        auto enc=[command renderCommandEncoderWithDescriptor:pass];
        if(!enc)return false;
        [enc setRenderPipelineState:sprite_pipeline];
        [enc setVertexBuffer:sprite_jobs offset:0 atIndex:0];
        [enc setFragmentBuffer:sprite_jobs offset:0 atIndex:0];
        [enc setFragmentBuffer:(shared?edge_buffers[0]:sprite_data) offset:0 atIndex:1];
        [enc drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4 instanceCount:calls.size()];
        [enc endEncoding];
        return true;
    }
    bool append_icon(const DrawGpuParams &p,const IconParams &q,const std::vector<uint8_t> &data,bool same) {
        if(!queued_icons || queued_icons==max_icons || p.width!=jobs[0].p.width ||
           p.height!=jobs[0].p.height || overlaps(p))return false;
        auto buffer=edge_buffers[run_slot];
        uint32_t off=jobs[queued_icons-1].offset;
        if(!same) {
            if(icon_bytes+data.size()>buffer.length)return false;
            off=uint32_t(icon_bytes);
            memcpy(static_cast<uint8_t*>(buffer.contents)+off,data.data(),data.size());
            icon_bytes+=data.size();
        }
        jobs[queued_icons++]={p,q,off};
        return true;
    }
    void dispatch_run() {
        if(queued_icons) {
            [encoder setBytes:jobs length:queued_icons*sizeof(IconJob) atIndex:2];
            [encoder dispatchThreads:MTLSizeMake(jobs[0].p.width,jobs[0].p.height,queued_icons)
                    threadsPerThreadgroup:MTLSizeMake(16,8,1)];
            joined_icons+=queued_icons-1;
            queued_icons=0;
        }
        if(!pending)return;
        const auto &p=calls[run_slot].params;
        if(p.stroke) {
            [encoder dispatchThreads:MTLSizeMake(run_length,p.count,pending)
                    threadsPerThreadgroup:MTLSizeMake(16,4,1)];
            joined_lines+=pending-1;
        } else {
            [encoder setBytes:span_clips length:pending*sizeof(span_clips[0]) atIndex:3];
            [encoder dispatchThreadgroups:MTLSizeMake(p.height,pending,1)
                    threadsPerThreadgroup:MTLSizeMake(span.threadExecutionWidth,1,1)];
            joined_spans+=pending-1;
        }
        pending=0;
    }
    bool append_run(const DrawGpuParams &p,const std::vector<DrawGpuEdge> &edges,
                    size_t bytes,unsigned length) {
        static const bool exact_length=getenv("A15_KEEP_LENGTH")!=nullptr;
        const auto &q=calls[run_slot].params;
        if(q.stroke!=p.stroke || q.rule!=p.rule || q.colour!=p.colour ||
           (p.stroke && (q.left!=p.left || q.bottom!=p.bottom || q.width!=p.width)) ||
           q.height!=p.height || q.count!=p.count ||
           (exact_length && length!=run_length) ||
           (pending+1)*bytes>edge_buffers[run_slot].length)return false;
        auto *dst=static_cast<uint8_t*>(edge_buffers[run_slot].contents);
        memcpy(dst+pending*bytes,edges.data(),bytes);
        // The stroke kernel checks each edge's own major-axis extent.
        // Shorter edges in this grid exit before the coverage calculation.
        run_length=std::max(run_length,length);
        if(!p.stroke)span_clip(pending,p);
        ++pending;
        return true;
    }
    void flush(uint8_t *frame) {
        if(calls.empty())return;
        const auto started=std::chrono::steady_clock::now();
        const bool draw_instances=instanced;
        instanced=false;
        if(draw_instances)queued_icons=0;
        else dispatch_run();
        [encoder endEncoding];encoder=nil;
        const bool encoded=!draw_instances || render_instances();
        // In direct mode only replacement writes are allowed. Replaying
        // every call in order repairs even partially executed batches.
        if(direct)frame=static_cast<uint8_t*>(pixels.contents);
        auto *stage=static_cast<uint8_t*>(pixels.contents);
        uint64_t area=0;
        unsigned icon_count=0;
        for(const auto &call:calls) {
            area+=uint64_t(call.params.width)*call.params.height;
            icon_count+=call.icon.stride!=0;
        }
        auto transfer=[&](uint8_t *dst,const uint8_t *src) {
            auto rect=[&](unsigned x,unsigned y,unsigned w,unsigned h) {
                size_t off=geometry.fb_offset+size_t(geometry.screen_height-y-h)*geometry.stride+4*x;
                stage_rows(dst+off,geometry.stride,src+off,geometry.stride,w*4,h);
            };
            if(area<uint64_t(right-left)*(top-bottom)) {
                // Copyright (c) RISC OS Technologies 2026. All rights reserved.
                // Sparse icon rectangles may overlap. Assign each scanline to
                // exactly one worker, preserving all original spans including
                // unaligned ends without copying unrelated pixels or padding.
                static const bool parallel=!getenv("A15_SERIAL_STAGE") && !getenv("A15_SERIAL_BANDS");
                if(parallel && calls.size()>=16 && area>=131072 && top-bottom>=64) {
                    struct Work {
                        const MetalDraw *draw;
                        uint8_t *dst;
                        const uint8_t *src;
                        size_t bands;
                        pthread_t workers[4];
                    };
                    static const size_t bands=[NSProcessInfo processInfo].activeProcessorCount>=6?4:2;
                    static const bool trace=getenv("A15_TRACE_STAGE")!=nullptr;
                    Work work{this,dst,src,bands,{}};
                    dispatch_apply_f(bands,DISPATCH_APPLY_AUTO,&work,[](void *arg,size_t i) {
                        auto &w=*static_cast<Work*>(arg);
                        const auto &d=*w.draw;
                        if(trace)w.workers[i]=pthread_self();
                        const unsigned low=d.bottom+(d.top-d.bottom)*i/w.bands;
                        const unsigned high=d.bottom+(d.top-d.bottom)*(i+1)/w.bands;
                        const size_t pitch=d.geometry.stride;
                        for(const auto &call:d.calls) {
                            const auto &p=call.params;
                            const unsigned y0=std::max(low,p.bottom),y1=std::min(high,p.bottom+p.height);
                            if(y1<=y0)continue;
                            size_t pos=p.fb_offset+size_t(p.screen_height-y1)*pitch+p.left*4;
                            for(unsigned y=y0;y<y1;++y,pos+=pitch)
                                memcpy(w.dst+pos,w.src+pos,p.width*4);
                        }
                    });
                    if(trace) {
                        unsigned n=0;
                        for(size_t i=0;i<bands;++i) {
                            size_t j=0;
                            while(j<i && !pthread_equal(work.workers[i],work.workers[j]))++j;
                            n+=j==i;
                        }
                        fprintf(stderr,"Metal sparse stage: calls=%zu threads=%u\n",calls.size(),n);
                    }
                    return;
                }
                for(const auto &call:calls) {
                    const auto &p=call.params;
                    rect(p.left,p.bottom,p.width,p.height);
                }
            } else rect(left,bottom,right-left,top-bottom);
        };
        if(!direct)transfer(stage,frame);
        const uint64_t signal=batches+1;
        const bool force_error=getenv("CoreV5TE_TEST_DRAW_GPU_ERROR")!=nullptr;
        bool complete=false;
        if(encoded && (!force_error || direct)) {
            [command encodeSignalEvent:completion value:signal];[command commit];
            if(![completion waitUntilSignaledValue:signal timeoutMS:1000])[command waitUntilCompleted];
            complete=!force_error && completion.signaledValue>=signal && command.status!=MTLCommandBufferStatusError;
        }
        if(complete) {
            if(!direct)transfer(frame,stage);
            if(icon_count && !completed_icons)fprintf(stderr,"draw_gpu: Metal completed %u indexed icons\n",icon_count);
            if(draw_instances) {
                if(!rendered)fprintf(stderr,"Metal sprite instances active: %u\n",icon_count);
                rendered+=icon_count;
            }
            completed_icons+=icon_count;
            // submissions counts completed guest calls, just as for joined runs.
            submissions+=calls.size()-icon_count+repeats;
            merged_paths+=repeats;
            path_batches+=calls.size()!=icon_count;
            ++batches;
            if(batches==1)fprintf(stderr,"draw_gpu: completed Metal batch, %zu graphics operations\n",calls.size());
        } else {
            // Earlier SWIs have already returned. Replay their saved geometry
            // against untouched guest RAM before reverting subsequent calls to
            // the ROM, so a device error cannot lose accepted drawing work.
            for(const auto &call:calls)call.replay(frame,calls);
            failed=true;
            fprintf(stderr,"draw_gpu: GPU error; restored %zu queued draws, reverting to ROM\n",calls.size());
        }
        command=nil;calls.clear();repeats=0;icon_slots=0;compact_icons=true;
        elapsed_us+=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-started).count();
        if(getenv("CoreV5TE_DRAW_TIMING") && (submissions+completed_icons)/10000>trace_bucket) {
            trace_bucket=(submissions+completed_icons)/10000;
            fprintf(stderr,"Metal coalesced %llu repeated solid paths\n",(unsigned long long)merged_paths);
            fprintf(stderr,"Metal grouped icons=%llu\n",(unsigned long long)joined_icons);
            fprintf(stderr,"Metal combined strokes=%llu spans=%llu\n",
                    (unsigned long long)joined_lines,(unsigned long long)joined_spans);
            fprintf(stderr,"draw_gpu timing: %llu paths and %llu icons in %llu batches, %.1fus per draw\n",
                (unsigned long long)submissions,(unsigned long long)completed_icons,(unsigned long long)batches,elapsed_us/(submissions+completed_icons));
        }
    }
};
// Keep guest memory out of Metal until a successful completion. A failed
// submission leaves the original destination intact for software replay.
// Only bind the machine's fixed allocation, under its graphics lock.
bool draw_gpu_bind_frame(std::shared_ptr<void> &opaque,const std::shared_ptr<uint8_t> &owner,uint32_t bytes) {
    @autoreleasepool {
        uintptr_t ptr=reinterpret_cast<uintptr_t>(owner.get());
        long page=sysconf(_SC_PAGESIZE);
        if(getenv("A15_STAGE_FRAME") || !ptr || !bytes || page<=0 || ptr%page || bytes%page)return false;
        mach_vm_address_t start=ptr;
        mach_vm_size_t size=0;
        vm_region_basic_info_data_64_t info{};
        mach_msg_type_number_t count=VM_REGION_BASIC_INFO_COUNT_64;
        mach_port_t object=MACH_PORT_NULL;
        auto result=mach_vm_region(mach_task_self(),&start,&size,VM_REGION_BASIC_INFO_64,
            reinterpret_cast<vm_region_info_t>(&info),&count,&object);
        if(object!=MACH_PORT_NULL)mach_port_deallocate(mach_task_self(),object);
        constexpr int rw=VM_PROT_READ|VM_PROT_WRITE;
        if(result!=KERN_SUCCESS || start>ptr || size<bytes || ptr-start>size-bytes ||
           (info.protection&rw)!=rw)return false;
        if(!opaque) {
            auto context=std::make_shared<MetalDraw>();
            if(!context->initialise())context->failed=true;
            opaque=context;
        }
        auto &c=*static_cast<MetalDraw*>(opaque.get());
        if(c.failed || c.direct || !c.calls.empty() || !c.device.hasUnifiedMemory)return false;
        auto retained=owner;
        id<MTLBuffer> buf=[c.device newBufferWithBytesNoCopy:retained.get()
            length:bytes options:MTLResourceStorageModeShared
            deallocator:^(void *,NSUInteger){(void)retained;}];
        if(!buf || buf.contents!=owner.get())return false;
        c.pixels=buf;c.direct=true;
        c.bound_frame=owner.get();c.bound_bytes=bytes;
        fprintf(stderr,"draw_gpu: direct framebuffer %u bytes\n",bytes);
        return true;
    }
}
bool image_gpu_plot(std::shared_ptr<void> &opaque,uint8_t *dst,uint32_t stride,
                    const uint8_t *src,const uint8_t *mask,const ImageParams &p) {
    @autoreleasepool {
        if (!dst || !src || !p.width || !p.height || !p.src_width || !p.src_height ||
            p.width>stride/4 || p.height>32768 || p.src_width>32768 || p.src_height>32768 ||
            (p.mask_stride && (!mask || p.mask_stride<p.src_width)) ||
            (uint64_t(p.x)+p.width-1)*p.step_x>UINT32_MAX ||
            (uint64_t(p.y)+p.height-1)*p.step_y>UINT32_MAX) return false;
        const size_t input=size_t(p.src_width)*p.src_height*4;
        const size_t row=size_t(p.width)*4, output=row*p.height;
        const size_t masks=size_t(p.mask_stride)*p.src_height;
        if (input+output+masks > (64u<<20)) return false;
        if (!opaque) {
            auto context=std::make_shared<MetalDraw>();
            if (!context->initialise()) context->failed=true;
            opaque=context;
        }
        auto &c=*static_cast<MetalDraw*>(opaque.get());
        if (c.failed || !c.image || !c.calls.empty()) return false;
        if (c.image_src.length<input)
            c.image_src=[c.device newBufferWithLength:input options:MTLResourceStorageModeShared];
        if (c.image_dst.length<output)
            c.image_dst=[c.device newBufferWithLength:output options:MTLResourceStorageModeShared];
        if (c.image_mask.length<masks)
            c.image_mask=[c.device newBufferWithLength:masks options:MTLResourceStorageModeShared];
        if (!c.image_src || !c.image_dst || (masks && !c.image_mask)) return false;
        memcpy(c.image_src.contents,src,input);
        auto *stage=static_cast<uint8_t*>(c.image_dst.contents);
        if (masks) {
            memcpy(c.image_mask.contents,mask,masks);
            stage_rows(stage,row,dst,stride,row,p.height);
        }
        id<MTLCommandBuffer> cmd=[c.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
        if (!enc) return false;
        cmd.label=@"RISC OS image scale and composite";
        [enc setComputePipelineState:c.image];
        [enc setBuffer:c.image_src offset:0 atIndex:0];
        [enc setBuffer:(masks?c.image_mask:c.image_src) offset:0 atIndex:1];
        [enc setBuffer:c.image_dst offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((p.width+15)/16,(p.height+15)/16,1)
            threadsPerThreadgroup:MTLSizeMake(16,16,1)];
        [enc endEncoding];
        [cmd commit]; [cmd waitUntilCompleted];
        if (cmd.status!=MTLCommandBufferStatusCompleted) { c.image=nil; return false; }
        if (getenv("CoreV5TE_TEST_IMAGE_GPU_ERROR")) return false;
        stage_rows(dst,stride,stage,row,row,p.height);
        ++c.images;
        if (c.images==1 || getenv("CoreV5TE_IMAGE_TRACE"))
            fprintf(stderr,"image_gpu: completed %ux%u -> %ux%u%s\n",p.src_width,p.src_height,p.width,p.height,masks?" masked":"");
        return true;
    }
}
uint64_t image_gpu_submissions(const std::shared_ptr<void> &opaque) {
    return opaque ? static_cast<MetalDraw*>(opaque.get())->images : 0;
}

// A continuous closed chain with one rising and one falling run.
// Horizontal edges cannot contribute to the half-open crossing test.
static bool single_span(const std::vector<DrawGpuEdge>& edges) {
    if(edges.empty() || edges.size()>128)return false;
    auto x=edges.back().x1,y=edges.back().y1;
    int start=0,prev=0,turns=0;
    for(const auto &e:edges) {
        if(x!=e.x0 || y!=e.y0)return false;
        x=e.x1;y=e.y1;
        if(y==e.y0)continue;
        int dir=y>e.y0?1:-1;
        if(!start)start=dir;
        if(prev && dir!=prev && ++turns>2)return false;
        prev=dir;
    }
    return turns+(prev!=start)==2;
}

static bool enqueue(std::shared_ptr<void> &opaque,uint8_t *frame,uint32_t bytes,
                     const std::vector<DrawGpuEdge> &edges,const DrawGpuParams &p,
                     const IconParams *icon,const std::vector<uint8_t> *data) {
    const auto start=std::chrono::steady_clock::now();
    if(!frame || !p.width || !p.height || (!icon && edges.empty()) || edges.size()!=p.count ||
       uint64_t(p.bottom)+p.height>p.screen_height || (uint64_t(p.left)+p.width)*4>p.stride ||
       uint64_t(p.fb_offset)+uint64_t(p.screen_height)*p.stride>bytes)return false;
    static const bool merge=!getenv("A15_NO_PATH_MERGE");
    // A duplicate direct draw creates no Metal objects and needs no
    // Objective-C pool. Keep the batch boundary on the normal flush path.
    if (merge && !icon && opaque) {
        auto &c=*static_cast<MetalDraw*>(opaque.get());
        if (c.direct && !c.failed && frame==c.bound_frame && bytes==c.bound_bytes &&
            c.calls.size()+c.repeats+1<(c.calls.size()==1 ? MetalDraw::single_draw_limit : MetalDraw::capacity) &&
            c.repeats_last(p,edges)) {
            ++c.repeats;
            c.elapsed_us+=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
            return true;
        }
    }
    @autoreleasepool {
        if(!opaque) {
            auto context=std::make_shared<MetalDraw>();
            if(!context->initialise())context->failed=true;
            opaque=context;
        }
        auto &c=*static_cast<MetalDraw*>(opaque.get());if(c.failed)return false;
        if(c.direct && (frame!=c.pixels.contents || bytes!=c.pixels.length))return false;
        if(icon && !c.icons)return false;
        // Keep mixed batches and all path operations at their original bound.
        // A full extended batch must fit the existing replay budget.
        // Once a large sprite arrives, use ordinary indexing until flush.
        const bool compact=icon && c.direct &&
            data->size()<=MetalDraw::upload_budget/MetalDraw::icon_capacity;
        if(!compact && c.calls.size()>=MetalDraw::capacity) {
            c.flush(frame);
            if(c.failed)return false;
        }
        if(!c.calls.empty() && (c.geometry.fb_offset!=p.fb_offset || c.geometry.stride!=p.stride ||
                              c.geometry.screen_height!=p.screen_height || c.pixels.length<bytes))c.flush(frame);
        if(c.failed)return false;
        if(merge && !icon && c.repeats_last(p,edges)) {
            ++c.repeats;
            c.elapsed_us+=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
            if(c.calls.size()+c.repeats>=MetalDraw::capacity)c.flush(frame);
            return true;
        }
        static const bool allow_spans=!getenv("A15_DISABLE_SPANS");
        const bool span=allow_spans && !icon && !p.stroke && p.width<=4096 && c.span && single_span(edges);
        const uint64_t estimated=icon?uint64_t(p.width)*p.height:p.stroke?uint64_t(std::max(p.width,p.height))*p.count*5:
            uint64_t(p.height)*(uint64_t(p.width)+p.count+(span?64:2048));
        // Bound both raster work and retained input for error recovery.
        const size_t edge_bytes=icon?data->size():edges.size()*sizeof(DrawGpuEdge);
        if(!c.calls.empty() && (c.work+estimated>32000000 ||
            c.queued_bytes+edge_bytes>MetalDraw::upload_budget)) c.flush(frame);
        if(c.failed)return false;
        if(!c.pixels || c.pixels.length<bytes)c.pixels=[c.device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        const bool same=icon && !c.calls.empty() && c.calls.back().icon.stride &&
                  c.calls[c.calls.back().source].snapshot==*data;
        if(c.instanced && !compact) {
            c.flush(frame);
            if(c.failed)return false;
        }
        // Start with compute for small groups. Switch only for a shared
        // sprite, a position conflict or fragmented uploads. A regular
        // grid of changing images can keep its existing compute buffers.
        // The prefix was encoded but never submitted. render_instances
        // replaces its command buffer and draws the entire queue once.
        if(!c.instanced && compact && c.compact_icons && c.calls.size()==32 &&
           p.width>=16 && p.height>=16 && !getenv("A15_NO_ICON_GROUPS") &&
           (c.calls.back().source==0 || c.first_unordered || c.icon_slots>=8))
            c.instanced=c.prepare_instances(p);
        // While all commands are compact icons, run_slot names an upload
        // buffer, never a call. Once the run ends, the next index is at
        // least the number of buffers used. Resume ordinary indexing there.
        const bool extended=compact && c.compact_icons;
        const size_t index=extended?c.icon_slots:c.calls.size();
        const bool solid=!icon && (p.stroke || span);
        unsigned length=0;
        if(p.stroke) {
            // Include both end cells and one guard cell beyond each.
            // The shader starts at the clipped lower end of each edge.
            unsigned longest=1;
            for(const auto &e:edges)if(e.boundary) {
                const unsigned dx=std::abs((e.x1>>8)-(e.x0>>8));
                const unsigned dy=std::abs((e.y1>>8)-(e.y0>>8));
                longest=std::max(longest,std::max(dx,dy)+3);
            }
            length=std::min(longest,std::max(p.width,p.height));
        }
        static const bool group_icons=!getenv("A15_NO_ICON_GROUPS");
        // Compare actual image and mask bytes on every reuse. Scale,
        // clipping, position and palette remain per call.
        const bool joined=c.instanced || (icon && group_icons && c.append_icon(p,*icon,*data,same));
        if(!joined && (!c.pending || !solid || !c.append_run(p,edges,edge_bytes,length))) {
            c.dispatch_run();
            // A combined run can skip several per-command slots.
            if(index>=c.edge_buffers.size())c.edge_buffers.resize(index+1);
            if(!c.edge_buffers[index] || c.edge_buffers[index].length<edge_bytes) {
                const size_t room=icon && group_icons ?
                    std::max(edge_bytes,std::min<size_t>(65536,MetalDraw::max_icons*edge_bytes)) :
                    solid ? std::max(edge_bytes,std::min<size_t>(65536,MetalDraw::capacity*edge_bytes)) : edge_bytes;
                c.edge_buffers[index]=[c.device newBufferWithLength:room options:MTLResourceStorageModeShared];
            }
            if(!c.pixels || !c.edge_buffers[index]) {c.flush(frame);return false;}
            memcpy(c.edge_buffers[index].contents,icon?(const void*)data->data():edges.data(),edge_bytes);
            if(c.calls.empty()) {
                c.bound=nil;c.queued_bytes=0;c.work=0;c.geometry=p;c.left=p.left;c.right=p.left+p.width;c.bottom=p.bottom;c.top=p.bottom+p.height;
                c.command=[c.queue commandBuffer];c.command.label=@"RISC OS Draw coherent batch";
                c.encoder=[c.command computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                if(!c.command || !c.encoder) {c.failed=true;return false;}
            }
            id<MTLComputeCommandEncoder> encoder=c.encoder;
            const bool row_fill=!p.stroke && p.width<=4096 && ((p.width+64)*4+15)/16*16<=c.device.maxThreadgroupMemoryLength;
            auto next=icon?c.icons:p.stroke?c.stroke:(span?c.span:row_fill?c.fill:c.pipeline);
            c.order(p,!icon && (p.stroke || span));
            if(c.bound!=next) { [encoder setComputePipelineState:next]; c.bound=next; }
            if(!index) [encoder setBuffer:c.pixels offset:0 atIndex:0];
            [encoder setBuffer:c.edge_buffers[index] offset:0 atIndex:1];
            if(!icon)[encoder setBytes:&p length:sizeof(p) atIndex:2];
            if(icon) {
                c.run_slot=index;
                if(extended)++c.icon_slots;
                c.jobs[0]={p,*icon,0};
                c.icon_bytes=edge_bytes;
                c.queued_icons=1;
            } else if(p.stroke) {
                c.run_slot=index; c.pending=1; c.run_length=length;
            } else if(span) {
                static thread_local bool printed=false;
                if(!printed && getenv("CoreV5TE_DRAW_TIMING")) {
                    fprintf(stderr,"Metal single-span fill %ux%u edges=%u\n",p.width,p.height,p.count);
                    printed=true;
                }
                c.span_clip(0,p);
                c.run_slot=index; c.pending=1; c.run_length=0;
            } else if(row_fill) {
                [encoder setThreadgroupMemoryLength:((p.width+64)*4+15)/16*16 atIndex:0];
                [encoder dispatchThreadgroups:MTLSizeMake(p.height,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
            } else [encoder dispatchThreads:MTLSizeMake(p.width,p.height,1) threadsPerThreadgroup:MTLSizeMake(8,8,1)];
        }
        // Every grid slice contributes to the staged transfer bounds,
        // including those appended without changing encoder bindings.
        c.left=std::min(c.left,p.left);c.right=std::max(c.right,p.left+p.width);
        c.bottom=std::min(c.bottom,p.bottom);c.top=std::max(c.top,p.bottom+p.height);
        if(icon) {
            const size_t source=same ? c.calls.back().source : c.calls.size();
            c.calls.push_back({{},p,*icon,{},source});
            if(!same)c.calls.back().snapshot=*data;
        }
        else c.calls.push_back({edges,p});
        c.compact_icons=extended;
        c.work+=estimated; c.queued_bytes+=edge_bytes;
        c.elapsed_us+=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
        // A batch sharing one sprite can hold more placements without
        // growing the upload pool. Retain the raster and byte budgets.
        const bool one_sprite=extended && c.calls.back().source==0;
        const size_t limit=one_sprite ? 2*MetalDraw::icon_capacity :
                           extended ? MetalDraw::icon_capacity : MetalDraw::capacity;
        if(c.calls.size()+c.repeats>=limit || c.icon_slots>=MetalDraw::capacity)c.flush(frame);
        return true;
    }
}
bool draw_gpu_raster(std::shared_ptr<void> &ctx,uint8_t *frame,uint32_t bytes,
                     const std::vector<DrawGpuEdge> &edges,const DrawGpuParams &p) {
    return enqueue(ctx,frame,bytes,edges,p,nullptr,nullptr);
}
bool icon_gpu_plot(std::shared_ptr<void> &ctx,uint8_t *frame,uint32_t bytes,
                   const DrawGpuParams &p,const IconParams &q,const std::vector<uint8_t> &data) {
    if(!p.width || !p.height || !q.stride || p.stroke || p.count ||
       data.size()>131072 || q.first>7 || q.x>32768 || q.y>32768 ||
       p.width>32768 || p.height>32768)return false;
    const uint64_t x=(uint64_t(q.x)+p.width-1)*q.sx;
    const uint64_t y=(uint64_t(q.y)+p.height-1)*q.sy;
    if(x>UINT32_MAX || y>UINT32_MAX || ((x>>16)+q.first)/2>=q.stride ||
       (y>>16)*q.stride+((x>>16)+q.first)/2+q.mask>=data.size())return false;
    return enqueue(ctx,frame,bytes,{},p,&q,&data);
}
void draw_gpu_flush(const std::shared_ptr<void> &opaque,uint8_t *frame) {
    @autoreleasepool {if(opaque)static_cast<MetalDraw*>(opaque.get())->flush(frame);}
}
bool draw_gpu_pending(const std::shared_ptr<void> &opaque) {
    return opaque && !static_cast<MetalDraw*>(opaque.get())->calls.empty();
}
uint64_t draw_gpu_batches(const std::shared_ptr<void> &opaque) {
    return opaque?static_cast<MetalDraw*>(opaque.get())->path_batches:0;
}
uint64_t draw_gpu_submissions(const std::shared_ptr<void> &opaque) {
    return opaque?static_cast<MetalDraw*>(opaque.get())->submissions:0;
}
}

namespace corev5te {
// Independent pipeline so a missing JPEG capability cannot disable Draw.
// Each group reconstructs one component block, rounding between passes.
static const char *jpegShader = R"MSL(
#include <metal_stdlib>
using namespace metal;
struct Block { short coeff[64]; uint table, rows, column, size, component; };
// Expanded IJG slow integer basis (13 fractional bits). Reflect the
// spatial coordinate for the other four rows and negate odd frequencies.
constant int basis[4][8] = {
 {8192,11363,10703,9633,8192,6437,4433,2260},
 {8192,9633,4433,-2259,-8192,-11362,-10704,-6436},
 {8192,6437,-4433,-11362,-8192,2261,10704,9633},
 {8192,2260,-10703,-6436,8192,9633,-4433,-11363}
};
// 2x reconstruction used for subsampled colour components in IJG 8d.
constant int wide[8][8] = {
 {8192,11529,11363,11086,10703,10217,9632,8956},
 {8192,11086,9633,7350,4433,1136,-2260,-5461},
 {8192,10217,6437,1136,-4433,-8955,-11363,-11086},
 {8192,8956,2260,-5461,-10703,-11086,-6436,1137},
 {8192,7350,-2260,-10217,-10703,-3363,6436,11529},
 {8192,5461,-6437,-11529,-4433,7349,11363,3363},
 {8192,3363,-9633,-8955,4433,11529,2260,-10217},
 {8192,1136,-11363,-3363,10703,5461,-9632,-7350}
};
inline uint weight(uint row,uint k,uint n) {
    uint j=min(row,n-1-row);
    int a=n==8 ? basis[j][k] : wide[j][k];
    return uint(row>=n/2 && (k&1u) ? -a : a);
}
kernel void reconstruct(device const Block *in [[buffer(0)]],
                        device const ushort *q [[buffer(1)]],
                        device uchar *out [[buffer(2)]],
                        uint3 g [[threadgroup_position_in_grid]],
                        uint i [[thread_index_in_threadgroup]]) {
    threadgroup int tmp[128];
    uint n=in[g.x].size, t=in[g.x].table*64;
    for(uint v=i;v<8*n;v+=64) {
        uint acc=1024;
        for(uint k=0;k<8;k++) {
            uint j=8*k+v%8;
            acc+=uint(in[g.x].coeff[j])*uint(q[t+j])*weight(v/8,k,n);
        }
        tmp[v]=as_type<int>(acc)>>11;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint v=i;v<n*n;v+=64) {
        uint acc=131072;
        for(uint k=0;k<8;k++) acc+=uint(tmp[8*(v/n)+k])*weight(v%n,k,n);
        // Retain the ten bits used by the signed IJG range-limit table.
        int centered=as_type<int>(acc<<4)>>22;
        out[256*g.x+v]=uchar(clamp(centered+128,0,255));
    }
}
)MSL";

struct JpegMetal {
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pipeline;
    id<MTLBuffer> input, quant, output;
    JpegMetal() {
        id<MTLDevice> dev=MTLCreateSystemDefaultDevice();
        NSError *error=nil;
        id<MTLLibrary> lib=[dev newLibraryWithSource:@(jpegShader) options:nil error:&error];
        if(lib) pipeline=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"reconstruct"] error:&error];
        if(!pipeline) {
            if(error) fprintf(stderr,"JPEG Metal: %s\n",error.localizedDescription.UTF8String);
            return;
        }
        queue=[dev newCommandQueue];
        input=[dev newBufferWithLength:jpeg_max_blocks*sizeof(JpegBlock) options:MTLResourceStorageModeShared];
        quant=[dev newBufferWithLength:4*128 options:MTLResourceStorageModeShared];
        output=[dev newBufferWithLength:jpeg_max_blocks*256 options:MTLResourceStorageModeShared];
    }
};

bool jpeg_gpu_decode(const JpegBlock *blocks, unsigned count,
                     const uint16_t *tables, unsigned table_count, uint8_t *samples)
{
    if(!count || count>jpeg_max_blocks || !table_count || table_count>4) return false;
    for(unsigned i=0;i<count;++i) if(blocks[i].table>=table_count ||
        (blocks[i].size!=8 && blocks[i].size!=16)) return false;
    @autoreleasepool {
        static thread_local JpegMetal m;
        if(!m.input || !m.quant || !m.output || m.pipeline.maxTotalThreadsPerThreadgroup<64) return false;
        memcpy(m.input.contents,blocks,count*sizeof(JpegBlock));
        memcpy(m.quant.contents,tables,table_count*128);
        id<MTLCommandBuffer> cmd=[m.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
        if(!enc) return false;
        [enc setComputePipelineState:m.pipeline];
        [enc setBuffer:m.input offset:0 atIndex:0];
        [enc setBuffer:m.quant offset:0 atIndex:1];
        [enc setBuffer:m.output offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(count,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
        if(cmd.status!=MTLCommandBufferStatusCompleted) return false;
        memcpy(samples,m.output.contents,count*256);
        return true;
    }
}
}
#include "codec_metal.inc"
