<!-- Copyright (c) RISC OS Technologies 2026. All rights reserved. -->
<!-- SPDX-License-Identifier: CDDL-1.0 -->
# Source and dependency notices

The A15Emulate emulator and A15 extensions use the [Common Development and Distribution License 1.0](LICENSE). Existing author notices, including those for Martin Eastwood’s IyonixVM components, are preserved.

* Andrew Youll’s original MWCJobs and !Cores components retain their [MIT terms](A15Jobs/LICENSE). The guest directory includes [the CDDL text](A15Jobs/CDDL,fff) for the A15 extensions.
* [stb_image 2.30](Source/core/Graphics/stb_image.h) includes Sean Barrett’s MIT notice and an alternative public-domain dedication at the end of the header.
* Optional USB support dynamically links libusb. Its own LGPL 2.1 or later terms apply to that library. The source checkout does not include libusb. Keep the applicable notices and matching library source available when distributing a binary bundle.
* The ROM manifest records the emulator-specific image. The [Apache 2.0 text](RomSet/Apache-2.0.txt) applies to the corresponding RISC OS components. Obtain the ROM, HostFS seed and guest applications separately and check their individual distribution terms before sharing a disc.
* The [CMOS template](RomSet/coreV7-default-cmos.md) and [graphics test fixture](tests/graphics/data/draw-native.md) document how their data was generated.
