// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
#pragma once
#include <cstdint>
#include <memory>
#include <vector>
namespace corev5te {
#ifdef __APPLE__
bool draw_gpu_bind_frame(std::shared_ptr<void>&,const std::shared_ptr<uint8_t>&,uint32_t);
#endif
// Image coordinates are top-down. Source steps are unsigned 16.16.
struct ImageParams {
    uint32_t width,height,x,y,step_x,step_y,src_width,src_height,mask_stride,opaque_bits;
};
bool image_gpu_plot(std::shared_ptr<void> &context,uint8_t *dst,uint32_t stride,
                    const uint8_t *src,const uint8_t *mask,const ImageParams &p);
uint64_t image_gpu_submissions(const std::shared_ptr<void> &context);
struct DrawGpuEdge {
    int32_t x0,y0,x1,y1; // bottom-left pixel coordinates, 8 fractional bits
    uint32_t boundary;
};
struct DrawGpuParams {
    uint32_t fb_offset,stride,screen_height,left,bottom,width,height,count,rule,colour,stroke;
};
struct IconParams {
    uint32_t x,y,sx,sy,stride,first,mask,colours[16];
};
bool icon_gpu_plot(std::shared_ptr<void>&,uint8_t*,uint32_t,const DrawGpuParams&,
                   const IconParams&,const std::vector<uint8_t>&);
bool draw_gpu_raster(std::shared_ptr<void> &context,uint8_t *frame,uint32_t frame_bytes,
                     const std::vector<DrawGpuEdge> &edges,const DrawGpuParams &params);
void draw_gpu_flush(const std::shared_ptr<void> &context,uint8_t *frame);
bool draw_gpu_pending(const std::shared_ptr<void> &context);
void draw_cpu_raster(uint8_t *frame,const std::vector<DrawGpuEdge> &edges,const DrawGpuParams &params);
uint64_t draw_gpu_batches(const std::shared_ptr<void> &context);
uint64_t draw_gpu_submissions(const std::shared_ptr<void> &context);

constexpr unsigned jpeg_max_blocks = 432;
struct JpegBlock { int16_t coeff[64]; uint32_t table, rows, column, size, component; };
static_assert(sizeof(JpegBlock)==148, "CoreV5 JPEG ABI");
// One 256-byte output slot per block. The first size*size bytes are packed.
bool jpeg_gpu_decode(const JpegBlock *blocks, unsigned count,
                     const uint16_t *tables, unsigned table_count, uint8_t *samples);
}

namespace corev5te {
constexpr unsigned codec_capacity=8192*34*4;
struct CodecParams { uint32_t mode,w,h,c,prior,more; };
bool codec_gpu(const CodecParams &p,const uint8_t *src,uint8_t *dst);
}
