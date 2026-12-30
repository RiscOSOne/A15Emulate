<!-- Copyright (c) RISC OS Technologies 2026. All rights reserved. -->
<!-- SPDX-License-Identifier: CDDL-1.0 -->
# A15Emulate

Run RISC OS 5.31 on an Apple silicon Mac with a Cortex-A15 emulator, an ARM64 JIT, Metal graphics and a writable HostFS desktop.

This repository contains the emulator source. Supply your own licensed ROM and clean HostFS seed. Iris 2 is excluded from generated discs. The emulator leaves existing user desktops intact.

## Screenshots

These full desktop captures show the standard disc with separately supplied applications. The Basic Disc has fewer applications.

[![Iris 1 displaying its home page on the RISC OS desktop](docs/screenshots/iris1.png)](docs/screenshots/iris1.png)

[![The RISC OS Apps folder with Fireworkz, NetSurf, PipeDream and other Direct applications](docs/screenshots/direct-apps.png)](docs/screenshots/direct-apps.png)

## USB drives on macOS

Plug the drive in after A15Emulate starts. For an already connected drive, use **Machine → Choose USB Storage…**. **Host** leaves it in Finder. **A15** requests exclusive use. Close open files first. For a removable USB drive already claimed by macOS, the experimental storage helper asks for administrator approval and requests a normal unmount. Cancelling leaves the drive with macOS. Select **Machine → Return USB Devices to Host** after dismounting in RISC OS.

The helper accepts a single mass-storage interface using USB bulk-only transport. Fixed disks, hubs and composite devices are excluded from driver capture. The guest needs a suitable RISC OS driver. A15USB 0.11 completes queued bulk transfers from the controller timer so a waiting SCSI callback can finish. Simulated storage passed read and removal checks. Physical disk mounting still requires validation on the target Mac.

## First launch

1. Extract the Mac ZIP and move A15Emulate.app to Applications. The app includes the ROM, default CMOS and Basic Disc. This preview is signed locally for the JIT and is not notarised.
2. Launch A15Emulate. The first launch creates a writable desktop in `~/Library/Application Support/A15Emulate/HostFS`. Machine settings live beside it in `nvram.bin`.
3. Double-click **!Cores** to watch the workers. Open **Apps** for **!Connect** and **!LanMan98**. Right-click the backdrop for Pinboard and widget settings.

The default display is 1920 × 1080. Macs with at least 16 GB of memory default to a 4 GB board, with 3,996 MiB usable after address reservations. Smaller Macs default to 2 GB. The guest uses NAT.

## Standard disc with Direct applications

The standard disc runs the graphical HForm manager directly. It merges SCSIFS and USB entries with their BlockDevices equivalents by SCSI device ID. Select a legacy ADFS hard drive or SCSIFS drive (including USB) and choose **Format** to create a whole FileCore disc without BlockDevices. Check the target and capacity before **Erase disc**. Formatting destroys existing data. HForm accepts readable unpartitioned media or a whole SCSI/USB drive with one primary FAT partition. Select the drive on the left, not the partition. Formatting removes the FAT partition. The drive must have 512-byte sectors and a supported size up to 256 GiB. HForm refuses the boot filing system. It reads back each write. Partition changes require a writable BlockDevices driver. To rebuild, run `tools/hform/graphical.py /path/to/UFS32` with Python 3 through Build Desk in an empty build directory using the c017dba3a export. Set `A15_GRAPHICAL_HFORM` to the resulting `arm32/hform/!RunImage,ff8` and use the original kit below.

To include the ARM32 HForm backport, set `A15_HFORM_KIT` to the prepared `!HForm` directory before packaging. For optional partition editing, run LoadBD inside !HForm before starting it. This loads `Modules/BlockDevices,ffa` and `Modules/BDSCSI,ffa`. Include the matching unified Toolbox set in `Tbx32`, including Window 8.14, UnplugTbox, Res32, ProgressBar, SpriteGrid and PartitionBar. The builder checks the kit and adds a PreDesk launcher. Keep `Utilities/!HForm` in place because PreDesk loads its Toolbox modules before desktop applications start.

For the standard disc, put a clean licensed RISC OS Direct HostFS tree in `build/ROdirect` or set `A15_DIRECT_ROOT` to its root before building. The builder imports the 15 applications from `Apps`, including Fireworkz, NetSurf and PipeDream, with their original licences. It keeps existing applications and the A15 boot configuration. With only a Basic Disc seed and no Direct source the build remains Basic. The Direct software is separate from the emulator source and requires its own redistribution permissions.

## Basic Disc

The separate disc ZIP contains a **HostFS folder**. Extract it on the host and keep the comma filetype suffixes. To try it without replacing an existing desktop, use the HostFS button to select the extracted folder and restart. Back up your existing desktop and CMOS before switching. Installing an updated app preserves an existing HostFS.

The desktop uses Shield, Pinboard 4.51, PNGDecode 1.03 and SecureSockets2 1.06. The active startup configuration lives in `!Choices/Boot`. Keep that folder with `!Boot`. The Basic Disc also includes the Internet 7 stack, !Connect 2.00 ARM32 and !LanMan98 3.28 Beta 20. Supply your own connections and credentials.

## Multicore jobs

The [Iris worker checks](docs/Iris-MWC.md) and [playback measurements](docs/Iris-Playback.md) describe tests with a separately installed browser. They do not establish continuous 1080p playback.

Open `Utilities/A15Jobs`, start **!Cores**, then run **RunBASIC** or **RunC**. Compare the elapsed times and checksums. RISC OS runs on one emulated CPU. [MWCJobs](https://github.com/RiscOSOne/MWC) schedules compatible work across up to four host workers. Do not load a second multicore module.

### How the Mac cores are used

The macOS viewer splits large screen updates across up to four host lanes. This works for ordinary desktop applications without MWC support. Large unscaled RGBX sprite plots can read validated RAM directly into separate framebuffer rows. Smaller plots stay on one lane. MWC workers keep their own ARM64 translations between jobs. The emulator discards the old memory mappings and checks guest code again before reuse.

For comparisons, launch a fresh process with `A15_SERIAL_DESKTOP=1` to run desktop copies and screen comparisons serially. Add `A15_STAGE_PAGE=1` to restore the intermediate RGBX copy. Set `A15_COLD_WORKERS=1` to rebuild the worker JIT for each batch. The graphics regression executable prints copy and scan timings with `A15_BENCH_PAGE=1`.

## Build on macOS

Install the Xcode Command Line Tools and Python 3. For optional USB support install libusb and LLVM with LLD. Place the matching ROM at `RomSet/RO5-Titanium-5.31-CoreV5-4G.rom`. Run these commands from the repository root with the Basic Disc ZIP in Downloads.

```sh
mkdir -p build/disc
ditto -x -k "$HOME/Downloads/A15Emulate-Basic-Disc.zip" build/disc
IYONIXVM_HOSTFS_SEED="$PWD/build/disc/HostFS" bash tools/build-app.sh
codesign --verify --deep --strict dist/A15Emulate.app
open dist/A15Emulate.app
```

Use a clean staging folder. To include Iris 1.40a, set `A15_IRIS1_APP` to its licensed `!Iris` directory. The builder checks the legacy executable hash and rejects the Iris 2 runtime layout. It removes unrecognised Iris bundles, IrisJobs and old Iris pins from the generated copy. Other seed content is included, so keep personal files out of the seed. Run `bash tools/package-macos.sh` to produce the release archives and checksums in `build/release`. The [Windows ARM64 notes](docs/Windows-ARM64.md) describe a separate experimental target. Run `bash build.sh` for the host regression suites.

## ROM and licensing

The [ROM manifest](RomSet/RO5-Titanium-5.31-CoreV5-4G.rom.json) records the Titanium 5.31 base, virtual machine adaptations and module hashes. This image is intended for A15Emulate. Do not flash it to a physical Titanium.

A15Emulate is distributed under [CDDL 1.0](LICENSE). MWC and its A15Emulate extensions use [the MIT licence](A15Jobs/LICENSE). The ROM and bundled guest software retain their respective copyrights and licences, including the [Apache 2.0 terms](RomSet/Apache-2.0.txt) for applicable RISC OS components. See the notices within the supplied applications and system resources.

See [provenance and dependencies](PROVENANCE.md) for third-party notices and binary distribution considerations.

## MWC credits and MIT licence

Original MWC, MWCJobs and !Cores by Andrew Youll. Additions by Martin Eastwood.
MWC, MWCJobs, !Cores and their A15Emulate extensions are licensed under MIT.

MIT License

Copyright (c) 2026 Andrew Youll

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
