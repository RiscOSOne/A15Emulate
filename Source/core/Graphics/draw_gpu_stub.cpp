// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
#include "draw_gpu.h"
namespace corev5te {
bool image_gpu_plot(std::shared_ptr<void>&,uint8_t*,uint32_t,const uint8_t*,const uint8_t*,const ImageParams&) {return false;}
uint64_t image_gpu_submissions(const std::shared_ptr<void>&) {return 0;}
bool icon_gpu_plot(std::shared_ptr<void>&,uint8_t*,uint32_t,const DrawGpuParams&,
                   const IconParams&,const std::vector<uint8_t>&) {return false;}
bool draw_gpu_raster(std::shared_ptr<void>&,uint8_t*,uint32_t,
                     const std::vector<DrawGpuEdge>&,const DrawGpuParams&) {return false;}
void draw_gpu_flush(const std::shared_ptr<void> &,uint8_t *) {}
bool draw_gpu_pending(const std::shared_ptr<void> &) { return false; }
uint64_t draw_gpu_batches(const std::shared_ptr<void> &) { return 0; }
uint64_t draw_gpu_submissions(const std::shared_ptr<void>&) {return 0;}
}

bool corev5te::jpeg_gpu_decode(const JpegBlock *, unsigned, const uint16_t *, unsigned, uint8_t *)
{
    return false;
}
bool corev5te::codec_gpu(const CodecParams &,const uint8_t *,uint8_t *) {return false;}
