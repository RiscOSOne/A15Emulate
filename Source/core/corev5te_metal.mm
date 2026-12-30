
/*
  Virtual CoreV5TE Box - Metal display blitter
*/

#import <AppKit/AppKit.h>
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>

#include "corev5te_metal.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <vector>
#include "video_plane.h"
#include "host_bands.h"

/* Textured-quad blit: a triangle strip whose destination rectangle arrives as
   NDC coordinates in a small uniform. Identical to the Qt build's shader. */
static NSString *const shader_source = @"\
#include <metal_stdlib>\n\
using namespace metal;\n\
struct VSOut { float4 pos [[position]]; float2 uv; };\n\
vertex VSOut vs_main(uint vid [[vertex_id]], constant float4 &rect [[buffer(0)]])\n\
{\n\
    float2 corners[4] = { float2(rect.x, rect.y), float2(rect.z, rect.y),\n\
                          float2(rect.x, rect.w), float2(rect.z, rect.w) };\n\
    float2 uvs[4] = { float2(0.0, 0.0), float2(1.0, 0.0),\n\
                      float2(0.0, 1.0), float2(1.0, 1.0) };\n\
    VSOut o;\n\
    o.pos = float4(corners[vid], 0.0, 1.0);\n\
    o.uv = uvs[vid];\n\
    return o;\n\
}\n\
fragment float4 fs_main(VSOut in [[stage_in]], texture2d<float> tex [[texture(0)]],\n\
                        sampler smp [[sampler(0)]])\n\
{\n\
    float4 c = tex.sample(smp, in.uv);\n\
    return float4(c.rgb, 1.0);\n\
}\n\
fragment float4 fs_raw32(VSOut in [[stage_in]], texture2d<float> tex [[texture(0)]],\n\
                         sampler smp [[sampler(0)]])\n\
{\n\
    float4 c = tex.sample(smp, in.uv);\n\
    // Guest 32bpp bytes are R,G,B,X in the RGBA upload texture.  Emit the\n\
    // logical RGB channels; the BGRA render target handles storage order.\n\
    return float4(c.r, c.g, c.b, 1.0);\n\
}\n\
struct GPUVertex { packed_float4 position; packed_float2 uv; packed_float4 color; };\n\
struct GPUOut { float4 pos [[position]]; float2 uv; float4 color; };\n\
vertex GPUOut vs_3d(uint i [[vertex_id]],constant GPUVertex* vertices [[buffer(0)]]) {\n\
    GPUOut o;\n\
    o.pos=float4(vertices[i].position);\n\
    o.pos.z=(o.pos.z+o.pos.w)*0.5;\n\
    o.uv=float2(vertices[i].uv);\n\
    o.color=float4(vertices[i].color);\n\
    return o;\n\
}\n\
fragment float4 fs_3d(GPUOut in [[stage_in]],texture2d<float> tex [[texture(0)]],constant uint &flags [[buffer(0)]]) {\n\
    constexpr sampler interp(filter::linear, address::clamp_to_edge);\n\
    constexpr sampler point(filter::nearest, address::clamp_to_edge);\n\
    float4 rgba=(flags&1)?tex.sample(interp,in.uv):tex.sample(point,in.uv);\n\
    return in.color*rgba;\n\
}\n\
fragment float4 fs_video(GPUOut in [[stage_in]],texture2d<float> y [[texture(0)]],\n\
    texture2d<float> u [[texture(1)]],texture2d<float> v [[texture(2)]],\n\
    sampler smp [[sampler(0)]],constant uint &fmt [[buffer(0)]]) {\n\
    float l=y.sample(smp,in.uv).r;\n\
    float2 uv=u.sample(smp,in.uv).rg;\n\
    if ((fmt&15)==2) uv.y=v.sample(smp,in.uv).r;\n\
    uint matrix=(fmt>>4)&15;\n\
    uv-=128.0/255.0;\n\
    if(matrix<3){ l=(l*255.0-16.0)/219.0; uv*=255.0/224.0; }\n\
    uint m=matrix%3;\n\
    float kr=m==1?0.2126:(m==2?0.2627:0.299);\n\
    float kb=m==1?0.0722:(m==2?0.0593:0.114);\n\
    float r=l+2*(1-kr)*uv.y, b=l+2*(1-kb)*uv.x;\n\
    return in.color*float4(r,(l-kr*r-kb*b)/(1-kr-kb),b,1);\n\
}\n\
fragment float4 fs_pointer(VSOut in [[stage_in]], texture2d<float> tex [[texture(0)]],\n\
                          sampler smp [[sampler(0)]])\n{\n\
    return tex.sample(smp, in.uv);\n\
}\n";

// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
#include "a15_3d.inc"
// All state belongs to one view and is accessed from the AppKit thread.
class CoreV5TEMetalPriv {
public:
	NSView *host_view;
	CAMetalLayer *layer;
	id<MTLDevice> device;
	id<MTLCommandQueue> queue;
	id<MTLRenderPipelineState> pipeline;
	id<MTLRenderPipelineState> raw_pipeline;
	id<MTLRenderPipelineState> video_pipeline;
    id<MTLTexture> planes[3];
    unsigned revision=0, serial=0;
    id<MTLRenderPipelineState> pointer_pipeline;
	id<MTLSamplerState> sampler_nearest;
	id<MTLSamplerState> sampler_linear;
	id<MTLTexture> texture;
	id<MTLTexture> raw_texture;
	// Copyright (c) RISC OS Technologies 2026. All rights reserved.
	id<MTLBuffer> linear;
	id<MTLCommandBuffer> reader;
	NSUInteger pitch = 0;
	bool shared = !getenv("A15_SCANLINES");
	id<MTLTexture> pointer_texture;
	int tex_width;
	int tex_height;
	int raw_width;
	int raw_height;
	int widget_width;
	int widget_height;
	using Clock = std::chrono::steady_clock;
	bool changed = true;
	bool reuse = !getenv("A15_CONTINUOUS_PRESENT");
	bool trace = getenv("A15_PRESENT_TRACE") != nullptr;
	std::array<int,10> previous{};
	std::vector<uint8_t> pointer;
	Clock::time_point submitted{}, started{};
	unsigned long long bytes = 0;
	bool pointer_uploaded = false;

	void report(bool sent) {
		if (!trace) return;
		auto now = Clock::now();
		fprintf(stderr,"PRESENT %lld %d %llu %d %lld\n",
		        (long long)std::chrono::duration_cast<std::chrono::microseconds>(now.time_since_epoch()).count(),
		        int(sent), bytes, int(pointer_uploaded),
		        (long long)std::chrono::duration_cast<std::chrono::nanoseconds>(now-started).count());
	}
};

CoreV5TEMetal::CoreV5TEMetal()
    : priv(new CoreV5TEMetalPriv())
{
	priv->host_view = nil;
	priv->layer = nil;
	priv->device = nil;
	priv->queue = nil;
	priv->pipeline = nil;
	priv->raw_pipeline = nil;
	priv->pointer_pipeline = nil;
	priv->sampler_nearest = nil;
	priv->sampler_linear = nil;
	priv->texture = nil;
	priv->raw_texture = nil;
	priv->pointer_texture = nil;
	priv->tex_width = 0;
	priv->tex_height = 0;
	priv->raw_width = 0;
	priv->raw_height = 0;
	priv->widget_width = 0;
	priv->widget_height = 0;
}

CoreV5TEMetal *
CoreV5TEMetal::create(void *nsview)
{
	if (nsview == NULL) {
		return NULL;
	}

	id<MTLDevice> device = MTLCreateSystemDefaultDevice();
	if (device == nil) {
		return NULL;
	}

	NSError *err = nil;
	id<MTLLibrary> library = [device newLibraryWithSource:shader_source
	                                              options:nil
	                                                error:&err];
	if (library == nil) {
		NSLog(@"CoreV5TEMetal: shader compile failed: %@", err);
		return NULL;
	}

	MTLRenderPipelineDescriptor *pd = [[MTLRenderPipelineDescriptor alloc] init];
	pd.vertexFunction = [library newFunctionWithName:@"vs_main"];
	pd.fragmentFunction = [library newFunctionWithName:@"fs_main"];
	pd.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;

	id<MTLRenderPipelineState> pipeline = [device newRenderPipelineStateWithDescriptor:pd error:&err];
	if (pipeline == nil) {
		NSLog(@"CoreV5TEMetal: pipeline creation failed: %@", err);
		return NULL;
	}
	pd.fragmentFunction = [library newFunctionWithName:@"fs_raw32"];
	id<MTLRenderPipelineState> raw_pipeline = [device newRenderPipelineStateWithDescriptor:pd error:&err];
	if (raw_pipeline == nil) {
		NSLog(@"CoreV5TEMetal: raw pipeline creation failed: %@", err);
		return NULL;
	}
	pd.vertexFunction = [library newFunctionWithName:@"vs_3d"];
    pd.fragmentFunction = [library newFunctionWithName:@"fs_video"];
    id<MTLRenderPipelineState> video = [device newRenderPipelineStateWithDescriptor:pd error:&err];
    if (!video) { NSLog(@"video shader: %@",err);return nullptr; }
    pd.vertexFunction = [library newFunctionWithName:@"vs_main"];
    pd.fragmentFunction = [library newFunctionWithName:@"fs_pointer"];
	pd.colorAttachments[0].blendingEnabled = YES;
	pd.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
	pd.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
	pd.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorSourceAlpha;
	pd.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
	id<MTLRenderPipelineState> pointer_pipeline =
	    [device newRenderPipelineStateWithDescriptor:pd error:&err];
	if (pointer_pipeline == nil) {
		NSLog(@"CoreV5TEMetal: pointer pipeline creation failed: %@", err);
		return NULL;
	}

	CoreV5TEMetal *mb = new CoreV5TEMetal();
	CoreV5TEMetalPriv *p = mb->priv;

	p->device = device;
	p->queue = [device newCommandQueue];
	p->video_pipeline = video;
    p->pipeline = pipeline;
	p->raw_pipeline = raw_pipeline;
	p->pointer_pipeline = pointer_pipeline;

	MTLSamplerDescriptor *sd = [[MTLSamplerDescriptor alloc] init];
	sd.minFilter = MTLSamplerMinMagFilterNearest;
	sd.magFilter = MTLSamplerMinMagFilterNearest;
	p->sampler_nearest = [device newSamplerStateWithDescriptor:sd];
	sd.minFilter = MTLSamplerMinMagFilterLinear;
	sd.magFilter = MTLSamplerMinMagFilterLinear;
	p->sampler_linear = [device newSamplerStateWithDescriptor:sd];

	/* Host the CAMetalLayer directly as the display view's backing layer -
	   in a native app the display view is ours, so no subview is needed. */
	p->host_view = (__bridge NSView *) nsview;

	p->layer = [CAMetalLayer layer];
	p->layer.device = device;
	p->layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
	p->layer.framebufferOnly = !getenv("A15_VIDEO_CAPTURE");
	p->layer.backgroundColor = CGColorGetConstantColor(kCGColorBlack);

	p->host_view.layer = p->layer;
	p->host_view.wantsLayer = YES;

	return mb;
}

CoreV5TEMetal::~CoreV5TEMetal()
{
	priv->layer = nil;
	priv->texture = nil;
	priv->raw_texture = nil;
	delete priv;
}

void
CoreV5TEMetal::set_frame(int width, int height, double scale)
{
	if (priv->trace) {
		priv->started = CoreV5TEMetalPriv::Clock::now();
		priv->bytes = 0;
		priv->pointer_uploaded = false;
	}
	const CGSize size = CGSizeMake(width * scale, height * scale);
	if (priv->reuse && priv->widget_width == width && priv->widget_height == height &&
	    priv->layer.contentsScale == scale && CGSizeEqualToSize(priv->layer.drawableSize,size))
		return;
	priv->changed = true;
	priv->widget_width = width;
	priv->widget_height = height;

	priv->layer.contentsScale = scale;
	priv->layer.drawableSize = CGSizeMake(width * scale, height * scale);
}

void
CoreV5TEMetal::upload(const uint32_t *pixels, int width, int height,
                 int stride_bytes, int yl, int yh)
{
	if (pixels == NULL || width <= 0 || height <= 0) {
		return;
	}

	if (priv->texture == nil || priv->tex_width != width || priv->tex_height != height) {
		MTLTextureDescriptor *td = [MTLTextureDescriptor
		    texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
		                                 width:(NSUInteger) width
		                                height:(NSUInteger) height
		                             mipmapped:NO];
		td.usage = MTLTextureUsageShaderRead;
		priv->texture = [priv->device newTextureWithDescriptor:td];
		priv->tex_width = width;
		priv->tex_height = height;

		/* New texture: upload the whole frame */
		yl = 0;
		yh = height;
	}

	if (yl < 0) {
		yl = 0;
	}
	if (yh > height) {
		yh = height;
	}
	if (yh <= yl) {
		return;
	}

	const uint8_t *base = (const uint8_t *) pixels + (size_t) yl * (size_t) stride_bytes;
	priv->changed = true;
	priv->bytes = (uint64_t)width * (yh - yl) * 4;
	[priv->texture replaceRegion:MTLRegionMake2D(0, (NSUInteger) yl, (NSUInteger) width, (NSUInteger) (yh - yl))
	                 mipmapLevel:0
	                   withBytes:base
	                 bytesPerRow:(NSUInteger) stride_bytes];
}

// Copyright (c) RISC OS Technologies 2026. All rights reserved.
void
CoreV5TEMetal::upload_raw32(const uint8_t *pixels, int width, int height,
                            int stride_bytes, int yl, int yh)
{
	if (pixels == NULL || width <= 0 || height <= 0) return;
	if (priv->raw_texture == nil || priv->raw_width != width || priv->raw_height != height) {
		MTLTextureDescriptor *td = [MTLTextureDescriptor
		    texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
		                                 width:(NSUInteger) width
		                                height:(NSUInteger) height
		                         mipmapped:NO];
		td.usage = MTLTextureUsageShaderRead;
		priv->reader = nil;
		priv->linear = nil;
		priv->raw_texture = nil;
		if (@available(macOS 10.15, *)) {
			if (priv->shared && priv->device.hasUnifiedMemory) {
				const NSUInteger alignment = [priv->device minimumLinearTextureAlignmentForPixelFormat:td.pixelFormat];
				if (alignment) {
					priv->pitch = ((NSUInteger)width*4+alignment-1)/alignment*alignment;
					auto buffer = [priv->device newBufferWithLength:priv->pitch*height
					                                       options:MTLResourceStorageModeShared];
					td.storageMode = MTLStorageModeShared;
					priv->raw_texture = [buffer newTextureWithDescriptor:td offset:0 bytesPerRow:priv->pitch];
					if (priv->raw_texture) priv->linear = buffer;
				}
			}
		}
		if (!priv->raw_texture) priv->raw_texture = [priv->device newTextureWithDescriptor:td];
		priv->changed = true;
		if (priv->trace) fprintf(stderr,"SCANOUT %d %d %d %lu\n",int(priv->linear!=nil),width,height,(unsigned long)priv->pitch);
		priv->raw_width = width;
		priv->raw_height = height;
		yl = 0;
		yh = height;
	}
	if (yl < 0) yl = 0;
	if (yh > height) yh = height;
	if (yh <= yl) return;
	if (priv->linear) {
		// The last submitted reader on this serial command queue covers
		// all earlier draws, including pointer-only redraws.
		if (priv->reader && priv->reader.status < MTLCommandBufferStatusCompleted)
			[priv->reader waitUntilCompleted];
		priv->reader = nil;
		auto *dst = static_cast<uint8_t *>(priv->linear.contents);
        const size_t pitch=priv->pitch;
        const size_t copied=corev5te::scan_rows(dst,pitch,pixels,stride_bytes,width,yl,yh);
        priv->bytes=copied;
		if (copied) priv->changed=true;
		return;
	}
	const uint8_t *base = pixels + (size_t) yl * (size_t) stride_bytes;
	priv->changed = true;
	priv->bytes = (uint64_t)width * (yh - yl) * 4;
	[priv->raw_texture replaceRegion:MTLRegionMake2D(0, (NSUInteger) yl,
	                                                   (NSUInteger) width,
	                                                   (NSUInteger) (yh - yl))
                       mipmapLevel:0 withBytes:base
	                     bytesPerRow:(NSUInteger) stride_bytes];
}

void
CoreV5TEMetal::upload_pointer(const uint8_t *pixels, int width, int height)
{
	if (pixels == NULL || width <= 0 || height <= 0) return;
	if (priv->pointer_texture == nil ||
	    priv->pointer_texture.width != (NSUInteger) width ||
	    priv->pointer_texture.height != (NSUInteger) height) {
		MTLTextureDescriptor *td = [MTLTextureDescriptor
		    texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
		                                 width:(NSUInteger) width
		                                height:(NSUInteger) height
		                         mipmapped:NO];
		td.usage = MTLTextureUsageShaderRead;
		priv->pointer_texture = [priv->device newTextureWithDescriptor:td];
		priv->pointer.clear();
	}
	if (!priv->pointer_texture) return;
	const size_t n = (size_t)width * height * 4;
	if (priv->reuse && priv->pointer.size() == n &&
	    std::memcmp(priv->pointer.data(), pixels, n) == 0) return;
	if (priv->reuse) priv->pointer.assign(pixels,pixels+n);
	priv->changed = true;
	priv->pointer_uploaded = true;
	[priv->pointer_texture replaceRegion:MTLRegionMake2D(0, 0,
	                                                     (NSUInteger) width,
	                                                     (NSUInteger) height)
	                       mipmapLevel:0 withBytes:pixels
	                     bytesPerRow:(NSUInteger) width * 4];
}

void
CoreV5TEMetal::draw(int offset_x, int offset_y, int scaled_w, int scaled_h,
                    bool smooth, bool raw32,
                    int pointer_x, int pointer_y, int pointer_w, int pointer_h)
{
	id<MTLTexture> tex = raw32 ? priv->raw_texture : priv->texture;
	if (tex == nil || priv->widget_width <= 0 || priv->widget_height <= 0) {
		return;
	}

	// Never consume damage until a command buffer is committed. The periodic
	// refresh also restores a retained layer after occlusion or a GPU error.
	const std::array<int,10> state = {offset_x,offset_y,scaled_w,scaled_h,
	    smooth,raw32,pointer_x,pointer_y,pointer_w,pointer_h};
	using Clock = CoreV5TEMetalPriv::Clock;
	const auto v=corev5te::plane::snapshot();
    if ((!v.visible || priv->serial==v.serial) && priv->revision==v.revision && priv->reuse && !priv->changed && state == priv->previous &&
	    Clock::now()-priv->submitted < std::chrono::milliseconds(250)) {
		priv->report(false);
		return;
	}
	priv->changed = true;
	@autoreleasepool {
		id<CAMetalDrawable> drawable = [priv->layer nextDrawable];
		if (drawable == nil) {
			return;
		}

		MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
		rp.colorAttachments[0].texture = drawable.texture;
		rp.colorAttachments[0].loadAction = MTLLoadActionClear;
		rp.colorAttachments[0].storeAction = MTLStoreActionStore;
		rp.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 1.0);

		const float w = (float) priv->widget_width;
		const float h = (float) priv->widget_height;
		float rect[4];
		rect[0] = ((float) offset_x / w) * 2.0f - 1.0f;
		rect[1] = 1.0f - ((float) offset_y / h) * 2.0f;
		rect[2] = ((float) (offset_x + scaled_w) / w) * 2.0f - 1.0f;
		rect[3] = 1.0f - ((float) (offset_y + scaled_h) / h) * 2.0f;

		id<MTLCommandBuffer> cb = [priv->queue commandBuffer];
		id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
		if (!enc) return;
		[enc setRenderPipelineState:(raw32 ? priv->raw_pipeline : priv->pipeline)];
		[enc setVertexBytes:rect length:sizeof(rect) atIndex:0];
		[enc setFragmentTexture:tex atIndex:0];
		[enc setFragmentSamplerState:(smooth ? priv->sampler_linear : priv->sampler_nearest) atIndex:0];
		[enc drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];

        bool submittedVideo=false;
        if (v.visible && v.frame && v.window && v.owner==v.window && !v.clips.empty()) {
            const bool planar=(v.format&15)==2;
            bool fresh=priv->serial!=v.serial;
            for(int i=0;i<(planar?3:2);++i){
                unsigned tw=i?v.w/2:v.w, th=i?v.h/2:v.h;
                auto fmt=i&&!planar?MTLPixelFormatRG8Unorm:MTLPixelFormatR8Unorm;
                auto t=priv->planes[i];
                if(!t||t.width!=tw||t.height!=th||t.pixelFormat!=fmt||fresh){
                    auto desc=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:tw height:th mipmapped:NO];
                    t=[priv->device newTextureWithDescriptor:desc];
                    if(!t){[enc endEncoding];return;}
                    auto src=v.frame->data()+(i?v.w*v.h*(i+3)/4:0);
                    [t replaceRegion:MTLRegionMake2D(0,0,tw,th) mipmapLevel:0 withBytes:src bytesPerRow:(planar?tw:v.w)];
                    priv->planes[i]=t;
                }
                [enc setFragmentTexture:t atIndex:i];
            }
            if(!planar)[enc setFragmentTexture:priv->planes[1] atIndex:2];
            [enc setRenderPipelineState:priv->video_pipeline];
            [enc setFragmentSamplerState:priv->sampler_linear atIndex:0];
            [enc setFragmentBytes:&v.format length:4 atIndex:0];
            double sx=double(scaled_w)/tex.width, sy=double(scaled_h)/tex.height;
            auto X=[&](double x){return (offset_x+x*sx)/w;};
            auto Y=[&](double y){return (offset_y+y*sy)/h;};
            double x=double(v.x)+v.dx,y=double(v.y)+v.dy;
            float box[]={float(2*X(x)-1),float(1-2*Y(y)),float(2*X(x+v.dw)-1),float(1-2*Y(y+v.dh))};
            const A15Vertex quad[]={
                {box[0],box[1],0,1,0,0,1,1,1,1},
                {box[2],box[1],0,1,1,0,1,1,1,1},
                {box[0],box[3],0,1,0,1,1,1,1,1},
                {box[2],box[3],0,1,1,1,1,1,1,1}};
            [enc setVertexBytes:quad length:sizeof(quad) atIndex:0];
            NSUInteger W=drawable.texture.width,H=drawable.texture.height;
            bool drawn=false;
            for(auto clip:v.clips){
                auto cx=[&](int a,int b,bool lower){
                    double edge=double(v.x)+b;
                    return NSUInteger(round(W*std::clamp(X(lower?std::max(double(a),edge):std::min(double(a),edge)),0.,1.)));
                };
                auto cy=[&](int a,int b,bool lower){
                    double edge=double(v.y)+b;
                    return NSUInteger(round(H*std::clamp(Y(lower?std::max(double(a),edge):std::min(double(a),edge)),0.,1.)));
                };
                auto l=cx(clip.x,v.limit.x,true),r=cx(clip.right,v.limit.right,false);
                auto t=cy(clip.y,v.limit.y,true),b=cy(clip.bottom,v.limit.bottom,false);
                if(l>=r||t>=b)continue;
                [enc setScissorRect:MTLScissorRect{l,t,r-l,b-t}];
                [enc drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
                drawn=true;
            }
            [enc setScissorRect:MTLScissorRect{0,0,W,H}];
            if(drawn&&fresh&&corev5te::a15video::trace()){
                unsigned serial=v.serial;
                [drawable addPresentedHandler:^(id<MTLDrawable> d){
                    fprintf(stderr,"MetalVideo %u %.6f\n",serial,d.presentedTime);
                }];
            }
            submittedVideo=drawn;
        }
        priv->revision=v.revision;
        if (priv->pointer_texture != nil && pointer_w > 0 && pointer_h > 0) {
			float p[4];
			p[0] = ((float) pointer_x / w) * 2.0f - 1.0f;
			p[1] = 1.0f - ((float) pointer_y / h) * 2.0f;
			p[2] = ((float) (pointer_x + pointer_w) / w) * 2.0f - 1.0f;
			p[3] = 1.0f - ((float) (pointer_y + pointer_h) / h) * 2.0f;
			[enc setRenderPipelineState:priv->pointer_pipeline];
			[enc setVertexBytes:p length:sizeof(p) atIndex:0];
			[enc setFragmentTexture:priv->pointer_texture atIndex:0];
			[enc setFragmentSamplerState:priv->sampler_nearest atIndex:0];
			[enc drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
		}
		[enc endEncoding];

		// Diagnostic capture of the composed GPU result, including the plane.
        if (const char* path=getenv("A15_VIDEO_CAPTURE")) {
            static bool captured=false;
            if(!captured && priv->serial>=24 && v.visible && v.frame){
                NSUInteger width=drawable.texture.width,height=drawable.texture.height;
                NSUInteger pitch=(width*4+255)&~NSUInteger(255);
                auto copy=[priv->device newBufferWithLength:pitch*height options:MTLResourceStorageModeShared];
                if(copy){
                    auto blit=[cb blitCommandEncoder];
                    [blit copyFromTexture:drawable.texture sourceSlice:0 sourceLevel:0
                         sourceOrigin:MTLOriginMake(0,0,0) sourceSize:MTLSizeMake(width,height,1)
                         toBuffer:copy destinationOffset:0 destinationBytesPerRow:pitch destinationBytesPerImage:pitch*height];
                    [blit endEncoding];
                    captured=true;
                    [cb addCompletedHandler:^(id<MTLCommandBuffer> cmd){
                        if(cmd.status!=MTLCommandBufferStatusCompleted)return;
                        FILE *fp=fopen(path,"wx");
                        if(!fp)return;
                        fprintf(fp,"P6\n%lu %lu\n255\n",(unsigned long)width,(unsigned long)height);
                        std::vector<uint8_t> row(width*3);
                        for(NSUInteger y=0;y<height;y++){
                            auto pixels=(const uint8_t*)copy.contents+y*pitch;
                            for(NSUInteger x=0;x<width;x++)
                                for(int c=0;c<3;c++)row[x*3+c]=pixels[x*4+2-c];
                            fwrite(row.data(),1,row.size(),fp);
                        }
                        fclose(fp);
                    }];
                }
            }
        }
        [cb presentDrawable:drawable];
		[cb commit];
        if(submittedVideo){
            priv->serial=v.serial;
            corev5te::plane::submitted(v.serial);
        }
        if (raw32 && priv->linear) priv->reader = cb;
		priv->submitted = Clock::now();
		priv->previous = state;
		priv->changed = false;
		priv->report(true);
	}
}
