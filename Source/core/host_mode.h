// SPDX-License-Identifier: CDDL-1.0
// Copyright (c) 2026 Martin Eastwood
// Part of IyonixVM. See LICENSE and PROVENANCE.md for provenance rules.
//
// Snap a host-monitor size onto a RISC OS-friendly standard mode that fits
// inside the CoreV5TEGfx card limits. Shared by the AppKit viewer and the
// headless harness so a 1512-point laptop panel does not advertise a
// non-mode to HAL_MONITOR_* / the guest driver.

#pragma once

namespace corev5te {

// Largest common desktop mode that fits inside (*w,*h) and is within 12% of
// its aspect ratio. Copied from the Kinetic DisplayView autoconfig.
inline void snap_to_standard_mode(int *w, int *h)
{
    static const struct { int w, h; } modes[] = {
        { 1024, 768 }, { 1280, 960 }, { 1280, 1024 }, { 1600, 1200 },
        { 1280, 800 }, { 1440, 900 }, { 1680, 1050 }, { 1920, 1200 }, { 2560, 1600 },
        { 1366, 768 }, { 1600, 900 }, { 1920, 1080 }, { 2560, 1440 }, { 3200, 1800 }, { 3840, 2160 },
        { 2560, 1080 }, { 3440, 1440 }, { 3840, 1600 },
    };
    const int n = (int) (sizeof(modes) / sizeof(modes[0]));
    const long long pw = *w, ph = *h;
    long long best_area = 0;
    int best_w = 0, best_h = 0;

    for (int i = 0; i < n; i++) {
        const long long sw = modes[i].w, sh = modes[i].h;
        if (sw > pw || sh > ph) continue;
        long long diff = sw * ph - pw * sh;
        if (diff < 0) diff = -diff;
        if (diff * 100 > 12 * pw * sh) continue;
        long long area = sw * sh;
        if (area > best_area) {
            best_area = area;
            best_w = modes[i].w;
            best_h = modes[i].h;
        }
    }
    if (best_w > 0) {
        *w = best_w;
        *h = best_h;
    }
}

inline void clamp_host_mode(int *w, int *h, int *hz)
{
    if (*w < 640) *w = 640; else if (*w > 4096) *w = 4096;
    if (*h < 480) *h = 480; else if (*h > 2560) *h = 2560;
    if (*hz < 50 || *hz > 240) *hz = 60;
    *w &= ~1;
    *h &= ~1;
}

inline void finalize_host_mode(int *w, int *h, int *hz)
{
    clamp_host_mode(w, h, hz);
    snap_to_standard_mode(w, h);
    *w &= ~1;
    *h &= ~1;
}

} // namespace corev5te
