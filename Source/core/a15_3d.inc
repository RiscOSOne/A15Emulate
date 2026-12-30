// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
// Included by the AppKit Metal backend. The ARM thread owns its queue.
// The viewer and guest draws use the same vertex ABI and Metal shader.
#include "a15_3d.h"
#include <cmath>
namespace corev5te::gpu3d {
using namespace a15video;
static_assert(sizeof(A15Vertex)==40 && sizeof(A15Draw)==52);
struct Device {
    id<MTLDevice> gpu;
    id<MTLCommandQueue> queue;
    id<MTLRenderPipelineState> pipe[2];
    id<MTLDepthStencilState> depth;
    bool init(){
        if(queue)return true;
        gpu=MTLCreateSystemDefaultDevice();
        if(!gpu)return false;
        NSError *err=nil;
        auto lib=[gpu newLibraryWithSource:shader_source options:nil error:&err];
        if(!lib)return false;
        auto pd=[MTLRenderPipelineDescriptor new];
        pd.vertexFunction=[lib newFunctionWithName:@"vs_3d"];
        pd.fragmentFunction=[lib newFunctionWithName:@"fs_3d"];
        pd.depthAttachmentPixelFormat=MTLPixelFormatDepth32Float;
        auto color=pd.colorAttachments[0];
        color.pixelFormat=MTLPixelFormatRGBA8Unorm;
        color.sourceRGBBlendFactor=MTLBlendFactorSourceAlpha;
        color.destinationRGBBlendFactor=MTLBlendFactorOneMinusSourceAlpha;
        color.sourceAlphaBlendFactor=MTLBlendFactorOne;
        color.destinationAlphaBlendFactor=MTLBlendFactorOneMinusSourceAlpha;
        for(int i=0;i<2;i++){
            color.blendingEnabled=i!=0;
            pipe[i]=[gpu newRenderPipelineStateWithDescriptor:pd error:&err];
            if(!pipe[i])return false;
        }
        auto dd=[MTLDepthStencilDescriptor new];
        dd.depthCompareFunction=MTLCompareFunctionLess;
        dd.depthWriteEnabled=YES;
        depth=[gpu newDepthStencilStateWithDescriptor:dd];
        if(!depth)return false;
        queue=[gpu newCommandQueue];
        if(queue)fprintf(stderr,"A15ThreeD device=%s ABI=1\n",gpu.name.UTF8String);
        return queue!=nil;
    }
    int draw(ARM& c,U address){
        A15Draw d;
        Span request,verts,source,dest;
        if(!request.map(c,address,sizeof d,false))return -2;
        request.read(&d);
        if(d.bytes!=sizeof d||d.version!=1||d.flags>7||!d.width||!d.height||
           d.width>2048||d.height>2048||!d.count||d.count>65535||d.count%3||
           d.texWidth>2048||d.texHeight>2048||
           (d.texture?(!d.texWidth||!d.texHeight):(d.texWidth||d.texHeight)))return -3;
        U bytes=d.width*d.height*4,texBytes=d.texWidth*d.texHeight*4;
        if(d.capacity<bytes)return -3;
        if(!verts.map(c,d.vertices,d.count*sizeof(A15Vertex),false)||
           (texBytes&&!source.map(c,d.texture,texBytes,false))||
           !dest.map(c,d.destination,bytes,true))return -2;
        std::vector<float> data(d.count*10);
        verts.read(data.data());
        for(float x:data)if(!std::isfinite(x))return -3;
        auto vb=[gpu newBufferWithBytes:data.data() length:data.size()*4 options:MTLResourceStorageModeShared];
        auto make=[&](MTLPixelFormat format,U w,U h,bool target){
            auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:w height:h mipmapped:NO];
            td.usage=target?MTLTextureUsageRenderTarget:MTLTextureUsageShaderRead;
            td.storageMode=format==MTLPixelFormatDepth32Float?MTLStorageModePrivate:MTLStorageModeShared;
            return [gpu newTextureWithDescriptor:td];
        };
        U tw=texBytes?d.texWidth:1,th=texBytes?d.texHeight:1;
        auto tex=make(MTLPixelFormatRGBA8Unorm,tw,th,false);
        auto out=make(MTLPixelFormatRGBA8Unorm,d.width,d.height,true);
        auto z=make(MTLPixelFormatDepth32Float,d.width,d.height,true);
        if(!vb||!tex||!out||!z)return -4;
        std::vector<uint8_t> buf(std::max(bytes,tw*th*4),255);
        if(texBytes)source.read(buf.data());
        [tex replaceRegion:MTLRegionMake2D(0,0,tw,th) mipmapLevel:0 withBytes:buf.data() bytesPerRow:tw*4];
        auto pass=[MTLRenderPassDescriptor renderPassDescriptor];
        auto col=pass.colorAttachments[0];
        col.texture=out;
        col.loadAction=MTLLoadActionClear;col.storeAction=MTLStoreActionStore;
        auto channel=[&](int shift){return ((d.clearRGBA>>shift)&255)/255.;};
        col.clearColor=MTLClearColorMake(channel(0),channel(8),channel(16),channel(24));
        pass.depthAttachment.texture=z;
        pass.depthAttachment.clearDepth=1;
        pass.depthAttachment.loadAction=MTLLoadActionClear;
        pass.depthAttachment.storeAction=MTLStoreActionDontCare;
        auto cb=[queue commandBuffer];
        auto enc=[cb renderCommandEncoderWithDescriptor:pass];
        if(!enc)return -4;
        [enc setRenderPipelineState:pipe[(d.flags>>1)&1]];
        if(!(d.flags&A15_3D_NO_DEPTH))[enc setDepthStencilState:depth];
        [enc setVertexBuffer:vb offset:0 atIndex:0];
        [enc setFragmentTexture:tex atIndex:0];
        [enc setFragmentBytes:&d.flags length:4 atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:d.count];
        [enc endEncoding];[cb commit];[cb waitUntilCompleted];
        if(cb.status!=MTLCommandBufferStatusCompleted)return -4;
        [out getBytes:buf.data() bytesPerRow:d.width*4 fromRegion:MTLRegionMake2D(0,0,d.width,d.height) mipmapLevel:0];
        dest.write(c,buf.data());
        return 0;
    }
};
bool service(ARM& c){
    if(c.mode()!=MODE_USR||!c.arch_v7()||c.reg(1)!=A15_3D_MAGIC)return false;
    int result=-1;
    @autoreleasepool {
        try{
            static thread_local Device device{};
            if(device.init()){
                if(c.reg(0)==0)result=A15_3D_VERSION;
                else if(c.reg(0)==1)result=device.draw(c,c.reg(2));
            }
        }catch(...){result=-4;}
    }
    if(trace())fprintf(stderr,"A15ThreeD op=%u result=%d\n",c.reg(0),result);
    c.set_reg(0,U(result));c.set_cpsr_raw(c.cpsr()&~PSR_V);return true;
}
}
