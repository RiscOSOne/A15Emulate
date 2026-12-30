// SPDX-License-Identifier: CDDL-1.0
// Copyright (c) 2026 Martin Eastwood
// Part of IyonixVM. See LICENSE and PROVENANCE.md for provenance rules.
//
// Where the guest image lands inside the window, and the inverse mapping for
// pointer events. Kept out of the AppKit view so it can be tested without a
// screen: this is arithmetic, and arithmetic that is wrong by a border width
// puts the guest pointer somewhere the host pointer is not.
//
// Both scaling modes follow Kinetic Box 2.1: integer mode gives exact pixel
// multiples (nearest sampling, no blur); otherwise fit the window preserving
// aspect ratio (linear sampling). Either way the image is centred and the
// remainder is black border.
#pragma once
#include <cmath>
#include <cstdint>

namespace corev5te {

struct ViewLayout {
    int off_x = 0, off_y = 0;      // top-left of the image within the view, points
    int scaled_w = 0, scaled_h = 0;
};

// AppKit measures a view in logical points, while the guest mode and Metal
// drawable are measured in backing pixels.  This converts a native guest size
// into the content size needed to give it at least one backing pixel per guest
// pixel.  ceil matters for fractional-scale displays: rounding down would
// quietly lose a column or row.
inline int native_content_points(uint32_t pixels, double backing_scale)
{
    if (pixels == 0) return 0;
    if (!(backing_scale > 0.0)) backing_scale = 1.0;
    return (int) std::ceil((double) pixels / backing_scale);
}

// view_w/view_h are the view size in points; host_w/host_h the guest mode.
inline ViewLayout compute_layout(int view_w, int view_h,
                                 uint32_t host_w, uint32_t host_h, bool integer)
{
    ViewLayout L;
    if (view_w <= 0 || view_h <= 0 || host_w == 0 || host_h == 0) return L;

    if (integer) {
        // Largest whole multiple that still fits. Clamped to 1: at less than
        // 1:1 there is no whole multiple, and showing a clipped 1:1 image is
        // more useful than showing nothing.
        int sx = view_w / (int) host_w, sy = view_h / (int) host_h;
        int isc = sx < sy ? sx : sy;
        if (isc < 1) isc = 1;
        L.scaled_w = (int) host_w * isc;
        L.scaled_h = (int) host_h * isc;
    } else if ((long) view_w * (long) host_h > (long) view_h * (long) host_w) {
        // View is proportionally wider than the guest: height is the limit.
        L.scaled_h = view_h;
        L.scaled_w = (int) (((long) view_h * (long) host_w) / (long) host_h);
    } else {
        L.scaled_w = view_w;
        L.scaled_h = (int) (((long) view_w * (long) host_h) / (long) host_w);
    }
    L.off_x = (view_w - L.scaled_w) / 2;
    L.off_y = (view_h - L.scaled_h) / 2;
    return L;
}

// Map a view point to a guest pixel. px/py are AppKit coordinates (origin at
// the BOTTOM-left of the view); the returned gy also counts from the bottom,
// which is the direction RISC OS's pointer uses. Points in the border clamp to
// the nearest edge pixel rather than escaping the screen.
inline void map_pointer(const ViewLayout &L, double px, double py, int view_h,
                        uint32_t host_w, uint32_t host_h, long &gx, long &gy)
{
    gx = gy = 0;
    if (L.scaled_w <= 0 || L.scaled_h <= 0 || host_w == 0 || host_h == 0) return;

    // off_y is measured from the top (that is what the blitter takes), so the
    // image's bottom edge sits at view_h - off_y - scaled_h.
    const double img_x = px - (double) L.off_x;
    const double img_y = py - ((double) view_h - (double) L.off_y - (double) L.scaled_h);

    gx = (long) ((img_x * (double) host_w) / (double) L.scaled_w);
    gy = (long) ((img_y * (double) host_h) / (double) L.scaled_h);
    if (gx < 0) gx = 0;
    if (gy < 0) gy = 0;
    if (gx > (long) host_w - 1) gx = (long) host_w - 1;
    if (gy > (long) host_h - 1) gy = (long) host_h - 1;
}

} // namespace corev5te
