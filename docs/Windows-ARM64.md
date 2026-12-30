<!-- Copyright (c) RISC OS Technologies 2026. All rights reserved. -->
<!-- SPDX-License-Identifier: CDDL-1.0 -->
# A15Emulate for Windows 11 on Snapdragon

This is an unsigned native ARM64 preview. The Mac cross-build, Windows executable headers, filename conversion and package have been checked. Windows startup, driver behaviour, networking and performance need a native target.

## Running the preview

Extract the entire A15Emulate-Snapdragon.zip into a short writable local path such as `C:\A15`. Start `A15Emulate.exe` inside the extracted folder. Make a backup before changing a desktop. Never extract an update over a folder containing user work.

The application selects a 1920 × 1080 monitor and a 4 GiB board. 3,996 MiB are mapped as RAM. The remaining 100 MiB cover ROM, display and device ranges. Machine offers Reset, full screen, Open HostFS and memory selection for the next launch. Alt+Enter toggles full screen. The mouse buttons select, open a menu and adjust, in left, middle and right order. Wheel steps send arrow keys. Shut RISC OS down before resetting or quitting.

A writable copy of the default CMOS is made on first launch. The executable works directly with the accompanying HostFS, which includes !Boot, Utilities.A15Jobs and the separate ROdirect tree. A lock prevents two instances using the same desktop. Preserve comma filetypes and ~HH filename escapes. Use trusted local contents without junctions. A writable shared filesystem is not a sandbox.

## Architecture

* The cross-build targets baseline ARMv8-A. The shared ARMv7 JIT emits AArch64 for the Snapdragon processor. The Windows [ABI](https://learn.microsoft.com/en-us/cpp/build/arm64-windows-abi-conventions?view=msvc-170) reserves X18. A section has separate [write and execute views](https://learn.microsoft.com/en-us/windows/win32/api/memoryapi/nf-memoryapi-mapviewoffile), with instruction cache flushing before publishing a block.
* Direct2D requests hardware presentation, with software Direct2D and GDI fallbacks. The guest owns each snapshot until it hands a complete frame to the UI. ARM64 NEON converts colour channels. Metal-specific sprite, path and image pipelines use CPU or guest fallbacks. No Adreno compute or GPU image decoding result is claimed.
* Parallel framebuffer copies and MWCJobs use host threads. A single CPU executes the guest OS. A15Jobs can schedule independent work on up to four worker threads.
* EtherV7 uses the user-mode IPv4 NAT backend. Winsock uses a loopback wake pair, pointer-width socket identifiers, DNS from Windows, and select with failed-connect reporting. No bridged Ethernet. External ICMP, LAN discovery and audio are unverified.
* The Windows HostFS adapter preserves RISC OS filetypes and checks for reparse points. It uses file identities and modification times for lookup hints. Case-sensitive Windows directories and network shares are outside the tested configuration.

## Native acceptance

1. Close A15Emulate and run Verify.cmd from the extracted folder. The console runner runs ARM, VFP, ARM64 emission, JIT, MMU, stress, self-modifying code and display-layout tests in separate processes. See A15Checks.log.
2. The script then starts the viewer with `--smoke`. This checks execution and reuse of JIT memory, typed HostFS access and NAT startup. It boots the ROM, checks input polling and saves A15Smoke.bmp after a nonblank 1080p frame. Inspect that image for a healthy desktop. See A15Test.log. The shorter `--selftest` does not boot the guest.
3. Run normally. Check pointer alignment at the corners, dragging, menu clicks, typing, Alt+Enter and Reset. After quitting, A15Emulate.log shows the last presentation backend.
4. Check DHCP and the [RISC OS Open shop](https://www.riscosopen.org/content/sales) in a separately installed browser. Check images, scrolling, links and a second navigation. Open a sprite file in Paint and confirm a file can be copied from ROdirect. Check the clock after a restart.
5. Start !Cores with RunC and RunBASIC separately in Utilities.A15Jobs. Check worker results and UI responsiveness. Record the chip, display driver, power mode and Windows version before timing RISCOSmark 2.04 at 1080p.

## Rebuilding

On the Mac submit the existing scripts as external steps in RISC OS Build Desk, from the IyonixVM checkout. Put [LLVM-MinGW](https://github.com/mstorsjo/llvm-mingw/releases/tag/20261215) bin on PATH first. This build used LLVM 23.1.8, aarch64-w64-mingw32-clang++ and aarch64-w64-mingw32-windres, plus Python 3.14. The compiler archive SHA-256 was b4351e7d29b9b0a706802a29e9006b0c617e06608d8d781d521d463c783bf46c.

```sh
bash tools/build-windows-arm64.sh --tests
python3 tools/package-windows-arm64.py "$RESOURCES" "$GUEST" "$EVIDENCE" "$MANIFEST" "$OUTPUT"
```

The build produces build/windows-arm64/A15Emulate.exe and A15Check.exe. For USB builds run `bash Source/usb/guest/hcd.sh` before packaging and provide the matching libusb source and licence in the Windows output directory. The package script takes the signed Mac bundle's Contents/Resources directory, the existing regression HostFS with the verified ROdirect import, the A15Emulate-Performance evidence directory, Verification/DirectFiles.jsonl and a fresh output ZIP path. It checks input digests, file counts and path collisions, then reads every file back. The rebuilt package should be kept private. ROM, applications and third-party source retain their original terms.
