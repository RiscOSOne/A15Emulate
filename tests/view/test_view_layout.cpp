// SPDX-License-Identifier: CDDL-1.0
// Copyright (c) 2026 Martin Eastwood
// Part of IyonixVM. See LICENSE and PROVENANCE.md for provenance rules.
//
// Display layout + pointer mapping. This is the arithmetic behind what the
// window shows and where a click lands; getting it wrong by a border width is
// exactly the bug that made the pointer track the host cursor at an offset, so
// it is tested rather than eyeballed - and it can be tested without a screen.
#include <cstdio>
#include <cstdint>

#include "../../Source/core/view_layout.h"
#include "../../Source/core/host_mode.h"

using namespace corev5te;

static int fails = 0, checks = 0;
static void chk(const char *name, long got, long want)
{
    checks++;
    if (got == want) printf("  ok   %-46s %ld\n", name, got);
    else { fails++; printf("  FAIL %-46s got %ld want %ld\n", name, got, want); }
}

int main()
{
    const uint32_t HW = 640, HH = 480;   // a 4:3 guest mode

    // A guest mode is expressed in backing pixels, but AppKit content sizes
    // are logical points. This is what gives a 1920x1080 desktop native
    // backing resolution in a 960x540 Retina content view.
    chk("native points: 1920 px at 2x", native_content_points(1920, 2.0), 960);
    chk("native points: 1080 px at 2x", native_content_points(1080, 2.0), 540);
    chk("native points: normal display", native_content_points(1920, 1.0), 1920);
    chk("native points: fractional scale rounds up", native_content_points(1001, 1.5), 668);

    {
        ViewLayout L = compute_layout(native_content_points(1920, 2.0),
                                      native_content_points(1080, 2.0),
                                      1920, 1080, false);
        chk("retina native: no horizontal border", L.off_x, 0);
        chk("retina native: no vertical border", L.off_y, 0);
    }

    // ---- exact fit --------------------------------------------------------
    {
        ViewLayout L = compute_layout(640, 480, HW, HH, false);
        chk("exact: width",  L.scaled_w, 640);
        chk("exact: height", L.scaled_h, 480);
        chk("exact: off_x",  L.off_x, 0);
        chk("exact: off_y",  L.off_y, 0);
    }

    // ---- view wider than the guest: pillarbox -----------------------------
    {
        ViewLayout L = compute_layout(1280, 480, HW, HH, false);
        chk("wide: height fills",   L.scaled_h, 480);
        chk("wide: width by aspect", L.scaled_w, 640);
        chk("wide: centred",        L.off_x, 320);
        chk("wide: no vertical gap", L.off_y, 0);
    }

    // ---- view taller than the guest: letterbox ----------------------------
    {
        ViewLayout L = compute_layout(640, 960, HW, HH, false);
        chk("tall: width fills",     L.scaled_w, 640);
        chk("tall: height by aspect", L.scaled_h, 480);
        chk("tall: centred",         L.off_y, 240);
    }

    // Aspect ratio must be preserved - the whole point of fitting rather than
    // stretching. It cannot be preserved EXACTLY: 1000x700 around a 4:3 guest
    // wants 933.33 points of width and pixels are whole, so the requirement is
    // "within one pixel", not equality.
    {
        ViewLayout L = compute_layout(1000, 700, HW, HH, false);
        long err = (long) L.scaled_w * HH - (long) L.scaled_h * HW;
        if (err < 0) err = -err;
        chk("fit: aspect within 1px", err < (long) HH, 1);
        chk("fit: never exceeds the view (w)", L.scaled_w <= 1000, 1);
        chk("fit: never exceeds the view (h)", L.scaled_h <= 700, 1);
    }

    // ---- integer scaling --------------------------------------------------
    {
        ViewLayout L = compute_layout(1400, 1000, HW, HH, true);
        chk("int: exact 2x width",  L.scaled_w, 1280);
        chk("int: exact 2x height", L.scaled_h, 960);
        chk("int: centred x",       L.off_x, 60);
        chk("int: centred y",       L.off_y, 20);
    }
    {
        // Limited by the tighter axis: 3x wide would fit, only 2x tall does.
        ViewLayout L = compute_layout(2000, 1100, HW, HH, true);
        chk("int: limited by height", L.scaled_w, 1280);
    }
    {
        // Below 1:1 there is no whole multiple; clamp to 1x and let it clip
        // rather than collapse to nothing.
        ViewLayout L = compute_layout(320, 240, HW, HH, true);
        chk("int: clamps to 1x",     L.scaled_w, 640);
        chk("int: negative offset",  L.off_x, -160);
    }

    // ---- degenerate input is not a crash ----------------------------------
    {
        ViewLayout L = compute_layout(0, 0, HW, HH, false);
        chk("zero view: no image", L.scaled_w, 0);
        ViewLayout M = compute_layout(640, 480, 0, 0, false);
        chk("no mode: no image",   M.scaled_w, 0);
    }

    // ---- pointer mapping --------------------------------------------------
    // Pillarboxed: 320pt of black either side. A click at the left edge of the
    // IMAGE must be guest x 0, not x 320-scaled.
    {
        ViewLayout L = compute_layout(1280, 480, HW, HH, false);
        long gx, gy;
        map_pointer(L, 320.0, 0.0, 480, HW, HH, gx, gy);
        chk("ptr: image left edge -> x 0", gx, 0);
        chk("ptr: bottom -> y 0",          gy, 0);

        map_pointer(L, 320.0 + 640.0 - 1.0, 479.0, 480, HW, HH, gx, gy);
        chk("ptr: image right edge",  gx, 639);
        chk("ptr: image top edge",    gy, 479);

        // Centre of the image is the centre pixel.
        map_pointer(L, 320.0 + 320.0, 240.0, 480, HW, HH, gx, gy);
        chk("ptr: centre x", gx, 320);
        chk("ptr: centre y", gy, 240);

        // In the black border: clamp to the edge, never off-screen.
        map_pointer(L, 10.0, 240.0, 480, HW, HH, gx, gy);
        chk("ptr: left border clamps", gx, 0);
        map_pointer(L, 1270.0, 240.0, 480, HW, HH, gx, gy);
        chk("ptr: right border clamps", gx, 639);
    }

    // Letterboxed: y must account for the border, and the RISC OS y direction
    // (up from the bottom) must survive the top-origin off_y.
    {
        ViewLayout L = compute_layout(640, 960, HW, HH, false);
        long gx, gy;
        map_pointer(L, 320.0, 240.0, 960, HW, HH, gx, gy);   // image bottom edge
        chk("letterbox: bottom -> y 0", gy, 0);
        map_pointer(L, 320.0, 240.0 + 479.0, 960, HW, HH, gx, gy);
        chk("letterbox: top -> y 479", gy, 479);
        map_pointer(L, 320.0, 10.0, 960, HW, HH, gx, gy);    // below the image
        chk("letterbox: under clamps", gy, 0);
    }

    // 2x scaled: one guest pixel is two points, so a 1-point move must NOT
    // move the guest pointer two pixels.
    {
        ViewLayout L = compute_layout(1280, 960, HW, HH, true);
        long gx, gy;
        map_pointer(L, 100.0, 100.0, 960, HW, HH, gx, gy);
        chk("2x: x halves", gx, 50);
        chk("2x: y halves", gy, 50);
    }

    {
        int w = 1920, h = 1080, hz = 60;
        finalize_host_mode(&w, &h, &hz);
        chk("host mode: 1080p stays", w, 1920);
        chk("host mode: 1080p height", h, 1080);
        w = 1512; h = 982; hz = 60;
        finalize_host_mode(&w, &h, &hz);
        chk("host mode: laptop snaps width", w, 1440);
        chk("host mode: laptop snaps height", h, 900);
        w = 500; h = 400; hz = 30;
        finalize_host_mode(&w, &h, &hz);
        chk("host mode: tiny clamps width", w, 640);
        chk("host mode: tiny clamps height", h, 480);
        chk("host mode: hz recovered", hz, 60);
    }

    printf("\ntest_view_layout: %d/%d passed%s\n", checks - fails, checks, fails ? "  <<< FAIL" : "");
    return fails ? 1 : 0;
}
