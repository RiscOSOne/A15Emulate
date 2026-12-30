<!-- Copyright (c) RISC OS Technologies 2026. All rights reserved. -->
<!-- SPDX-License-Identifier: CDDL-1.0 -->
# Source and dependency notices

The A15Emulate emulator core uses the [Common Development and Distribution License 1.0](LICENSE). Existing author notices, including those for Martin Eastwood’s IyonixVM components, are preserved.

* Andrew Youll’s MWC, MWCJobs and !Cores, including Martin Eastwood’s A15Emulate extensions, use the [MIT licence](A15Jobs/LICENSE).
* [stb_image 2.30](Source/core/Graphics/stb_image.h) includes Sean Barrett’s MIT notice and an alternative public-domain dedication at the end of the header.
* The viewer dynamically links libusb. The optional Mac USB storage helper links the libusb archive directly. For binary distribution include matching libusb source and the materials needed to relink the helper with a modified library, including the helper source and build commands. Its own LGPL 2.1 or later terms apply to that library. The source checkout does not include libusb. Keep the applicable notices and matching library source available when distributing a binary bundle.
* The ROM manifest records the emulator-specific image. The [Apache 2.0 text](RomSet/Apache-2.0.txt) applies to the corresponding RISC OS components. Obtain the ROM, HostFS seed and guest applications separately and check their individual distribution terms before sharing a disc.
* The [CMOS template](RomSet/coreV7-default-cmos.md) and [graphics test fixture](tests/graphics/data/draw-native.md) document how their data was generated.
