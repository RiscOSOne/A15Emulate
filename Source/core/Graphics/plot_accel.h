// SPDX-License-Identifier: CDDL-1.0
// Copyright (c) 2026 Martin Eastwood
// Part of IyonixVM. See LICENSE and PROVENANCE.md for provenance rules.
//
// Host-side OS_SpriteOp PutScaled/PutTransformed and JPEG_PlotScaled for the
// CoreV5TEGfx 32bpp framestore. Decline anything we cannot honour and let
// SpriteExtend run.

#pragma once

#include <cstdint>

#include "../../hostfs/hostfs3.h"

namespace corev5te {

class ARM;
class Machine;

// True if the SWI was fully handled (skip the RISC OS handler).
bool plot_accel_swi(uint32_t number, ARM &cpu);
uint64_t plot_accel_gpu_images(Machine &machine);
uint64_t draw_accel_gpu_batches(Machine &machine);
uint64_t draw_accel_gpu_submissions(Machine &machine);

// HostFS3 then plot accel. Install even when HostFS3 has no root so sprite
// plots are still accelerated.
struct HostSwi {
    HostFS3 *fs = nullptr;
    static bool hook(uint32_t number, ARM &cpu, void *ctx)
    {
        auto *h = static_cast<HostSwi *>(ctx);
        if (h->fs && h->fs->swi(number, cpu)) return true;
        return plot_accel_swi(number, cpu);
    }
};

} // namespace corev5te
