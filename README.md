<!-- Copyright (c) RISC OS Technologies 2026. All rights reserved. -->
<!-- SPDX-License-Identifier: CDDL-1.0 -->
# A15Emulate

Run RISC OS 5.31 on an Apple silicon Mac with a Cortex-A15 emulator, an ARM64 JIT, Metal graphics and a writable HostFS desktop.

This repository contains the emulator source. Supply your own licensed ROM and clean HostFS seed. Iris 2 is excluded from generated discs. The emulator leaves existing user desktops intact.

## First launch

1. Extract the Mac ZIP and move A15Emulate.app to Applications. The app includes the ROM, default CMOS and Basic Disc. This preview is signed locally for the JIT and is not notarised.
2. Launch A15Emulate. The first launch creates a writable desktop in `~/Library/Application Support/A15Emulate/HostFS`. Machine settings live beside it in `nvram.bin`.
3. Double-click **!Cores** to watch the workers. Open **Apps** for **!Connect** and **!LanMan98**. Right-click the backdrop for Pinboard and widget settings.

The default display is 1920 × 1080. Macs with at least 16 GB of memory default to a 4 GB board, with 3,996 MiB usable after address reservations. Smaller Macs default to 2 GB. The guest uses NAT.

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

Use a clean staging folder. The build removes !Iris, its startup settings and desktop pin from the bundle copy. Other seed content is included, so keep personal files out of the seed. Run `bash tools/package-macos.sh` to produce the release archives and checksums in `build/release`. The [Windows ARM64 notes](docs/Windows-ARM64.md) describe a separate experimental target. Run `bash build.sh` for the host regression suites.

## ROM and licensing

The [ROM manifest](RomSet/RO5-Titanium-5.31-CoreV5-4G.rom.json) records the Titanium 5.31 base, virtual machine adaptations and module hashes. This image is intended for A15Emulate. Do not flash it to a physical Titanium.

A15Emulate is distributed under [CDDL 1.0](LICENSE). Original MWC components retain [Andrew Youll’s MIT licence](A15Jobs/LICENSE). The ROM and bundled guest software retain their respective copyrights and licences, including the [Apache 2.0 terms](RomSet/Apache-2.0.txt) for applicable RISC OS components. See the notices within the supplied applications and system resources.

See [provenance and dependencies](PROVENANCE.md) for third-party notices and binary distribution considerations.
