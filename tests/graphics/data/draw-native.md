Copyright (c) RISC OS Technologies 2026. All rights reserved.
CDDL-1.0.

`draw-native.bin` records 26 original geometric test paths and their native
RISC OS 5.31 Draw module output at 1920x1080, 32bpp, eigen factors 1/1.
It contains the path words followed by run-length encoded framebuffer pixels.
The solid colour is &00F37742; the background is zero. The text cursor outside
the drawing cases is omitted. No Draw module source is included in this data.

The cases cover rectangles, horizontal/vertical/sloped/fractional lines,
cubics, open/closed contours, holes, even-odd winding, self-intersections,
zero-length segments, small curves, transforms, clipping, origins and flatness.
Expected pixels were captured from the
unaccelerated supplied ROM, independently of the host implementation.
