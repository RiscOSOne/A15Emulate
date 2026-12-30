// SPDX-License-Identifier: CDDL-1.0
// Copyright (c) 2026 Martin Eastwood
// Part of IyonixVM. See LICENSE and PROVENANCE.md for provenance rules.
//
// Framestore -> RGB conversion, shared by the headless dumper (tools/boot.cpp)
// and the AppKit viewer (tools/viewer.mm) so both show exactly the same thing.
//
// RISC OS runs its boot console in 8bpp, and only switches to a deeper mode
// once the desktop starts, so the renderer has to handle all three packed
// depths our HAL advertises (8 / 16 / 32).
//
// The 8bpp palette here is the DEFAULT 256-colour palette documented in the
// RISC OS 3 PRM, "VDU drivers" chapter, section "256 colour modes" - the pixel
// byte is not a plain palette index, it is a packed colour:
//
//     bit 0  Tint bit 0   (red + green + blue bit 0)
//     bit 1  Tint bit 1   (red + green + blue bit 1)
//     bit 2  Red bit 2
//     bit 3  Blue bit 2
//     bit 4  Red bit 3    (high)
//     bit 5  Green bit 2
//     bit 6  Green bit 3  (high)
//     bit 7  Blue bit 3   (high)
//
// so each primary gets 4 bits of intensity, with the low two bits (the tint)
// shared between all three. We do not track palette writes: the guest is using
// the default palette at this stage, and this reproduces it exactly.

#ifndef CoreV5TE_FBRENDER_H
#define CoreV5TE_FBRENDER_H

#include <cstdint>
#include <cstddef>
#include <vector>

namespace corev5te {

// Expand one 8bpp RISC OS pixel to 8-bit R, G, B.
inline void fb_palette8(uint8_t v, uint8_t &r, uint8_t &g, uint8_t &b)
{
    const uint8_t tint = (uint8_t)(v & 0x03);                 // bits 0-1
    const uint8_t r4 = (uint8_t)(((v >> 4) & 1) << 3 | ((v >> 2) & 1) << 2 | tint);
    const uint8_t g4 = (uint8_t)(((v >> 6) & 1) << 3 | ((v >> 5) & 1) << 2 | tint);
    const uint8_t b4 = (uint8_t)(((v >> 7) & 1) << 3 | ((v >> 3) & 1) << 2 | tint);
    r = (uint8_t)(r4 * 17);   // 4-bit -> 8-bit (0..15 -> 0..255)
    g = (uint8_t)(g4 * 17);
    b = (uint8_t)(b4 * 17);
}

// Convert a framestore region to a tightly packed w*h RGB buffer.
//   fb      : the whole framestore
//   off     : byte offset of the displayed frame (hardware scroll position)
//   w, h    : displayed size in pixels
//   stride  : bytes per scanline
//   bpp     : 8, 16 or 32
// Out-of-range reads yield black rather than running off the end.
// The destination layout is a template parameter so the per-pixel stores are
// resolved at compile time: DST bytes per pixel, and the byte offsets of red,
// green and blue within them (A < 0 means "no alpha byte").
//
// This exists so the viewer can convert STRAIGHT to the Metal texture's BGRA8
// rather than building RGB888 and expanding it in a second pass. At 1920x1080
// that second pass was two million pixels of pure copying, every frame.
template <int DST, int R_OFF, int G_OFF, int B_OFF, int A_OFF>
inline void fb_convert(const std::vector<uint8_t> &fb, uint32_t off,
                       uint32_t w, uint32_t h, uint32_t stride, uint32_t bpp,
                       std::vector<uint8_t> &rgb)
{
    rgb.assign((size_t) w * h * DST, 0);
    // RISC OS hardware-scrolls by advancing the display start (FB_OFFSET) one
    // character row at a time. Crucially the screen buffer it scrolls within is
    // LARGER than the visible screen - FB_OFFSET climbs well past one screen's
    // worth (observed 0x69000 for a 0x4B000 screen) and the newly scrolled
    // content lives linearly at that offset. So read the visible window
    // linearly from `off`; the per-pixel bounds check against fb.size() is the
    // only guard needed (the framestore is 64 MB, far larger than any window).
    //
    // A previous version wrapped the row address modulo the VISIBLE screen
    // size. That folded a large FB_OFFSET back to a small one - the bottom of
    // the display then showed old text from the top of the buffer cycling back,
    // instead of a clean continuous scroll.
    for (uint32_t y = 0; y < h; y++) {
        size_t src = (size_t) off + (size_t) y * stride;
        uint8_t *dst = rgb.data() + (size_t) y * w * DST;
        for (uint32_t x = 0; x < w; x++) {
            uint8_t r = 0, g = 0, b = 0;
            if (bpp == 8) {
                if (src < fb.size()) fb_palette8(fb[src], r, g, b);
                src += 1;
            } else if (bpp == 16) {
                // RISC OS 32K: &xBGR 1:5:5:5, top bit unused. "&xBGR" names
                // the WORD most-significant nibble first, so red is in the
                // least significant bits - bits 0-4 red, 5-9 green, 10-14
                // blue. See ModeFlag_DataFormatSub_RGB in Kernel/hdr/VduExt
                // :136 ("0 = &xBGR, 1 = &xRGB"); this is the sub-flag-clear
                // case, which is the {65535, 0, 4} format CoreV5TEGfx
                // advertises through GraphicsV_PixelFormats.
                if (src + 1 < fb.size()) {
                    uint16_t p = (uint16_t)(fb[src] | (fb[src + 1] << 8));
                    r = (uint8_t)(((p >> 0)  & 0x1F) << 3);
                    g = (uint8_t)(((p >> 5)  & 0x1F) << 3);
                    b = (uint8_t)(((p >> 10) & 0x1F) << 3);
                }
                src += 2;
            } else {
                // RISC OS 16M: &xxBBGGRR, i.e. R, G, B, x in ascending
                // address order on this little-endian machine - the same
                // &xBGR word convention as the 16bpp case above, and the same
                // one docs/CoreV5TEGraphics-Interface.md states for FORMAT 0
                // ("bits 0-7 red, 8-15 green, 16-23 blue").
                //
                // This used to read byte 0 as blue, which swapped red and
                // blue in every 32bpp mode. It went unnoticed because the
                // boot console is 8bpp and its text is white on black, where
                // a red/blue swap is invisible.
                if (src + 2 < fb.size()) { r = fb[src]; g = fb[src + 1]; b = fb[src + 2]; }
                src += 4;
            }
            dst[R_OFF] = r; dst[G_OFF] = g; dst[B_OFF] = b;
            if (A_OFF >= 0) dst[A_OFF] = 0xFF;
            dst += DST;
        }
    }
}

// RGB888, the form the headless dumper writes as a PPM and the one
// Machine::composite_pointer overlays into.
inline void fb_to_rgb(const std::vector<uint8_t> &fb, uint32_t off,
                      uint32_t w, uint32_t h, uint32_t stride, uint32_t bpp,
                      std::vector<uint8_t> &rgb)
{
    fb_convert<3, 0, 1, 2, -1>(fb, off, w, h, stride, bpp, rgb);
}

// BGRA8, which is what MTLPixelFormatBGRA8Unorm wants: B, G, R, A in ascending
// address order. Lets the viewer skip a whole second pass over the frame.
inline void fb_to_bgra(const std::vector<uint8_t> &fb, uint32_t off,
                       uint32_t w, uint32_t h, uint32_t stride, uint32_t bpp,
                       std::vector<uint8_t> &bgra)
{
    fb_convert<4, 2, 1, 0, 3>(fb, off, w, h, stride, bpp, bgra);
}

} // namespace corev5te

#endif // CoreV5TE_FBRENDER_H
