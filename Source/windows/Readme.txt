Copyright (c) RISC OS Technologies 2026. All rights reserved.
SPDX-License-Identifier: CDDL-1.0

A15Emulate for Windows 11 on ARM64
Snapdragon preview

Extract the whole archive into a short, writable local path such as
C:\A15. Launch A15Emulate.exe from the extracted folder. Keep its files
together. The emulator uses the HostFS folder directly and keeps its
settings and working CMOS beside the executable. Back up your files
before replacing this preview. Never extract over an existing desktop.

This unsigned ARM64 preview was cross-compiled on a Mac. Its executable
and package have been checked. Native Windows operation and performance
still require a Snapdragon machine.

Controls
  Left mouse selects, middle opens menus, right adjusts.
  The wheel sends up and down arrow keys. Alt+Enter toggles full screen.
  The Machine menu provides Reset, Open HostFS and memory selection.
  Shut RISC OS down before closing the window or resetting.
  Memory changes take effect on the next launch. The 4096 MiB board
  maps 3996 MiB of usable memory, with 100 MiB reserved for devices,
  ROM, display and other mappings. Choose a smaller size on low-memory
  machines. If allocation fails, create A15Emulate.ini with these lines.

  [A15Emulate]
  MemoryMiB=2048

Desktop
  RISC OS 5.31 uses a 1920 x 1080 guest screen and a writable !Boot.
  Open Apps for the RISC OS Direct applications and Iris 1.40a.
  For a supported USB device choose A15 in the connection prompt.
  Windows must allow libusb to claim it. Devices held by a Windows
  driver may be unavailable. Dismount in RISC OS before returning a
  drive to Windows. Formatting with Utilities.!HForm erases the drive.
  Utilities.A15Jobs contains !Cores, RunC and RunBASIC.
  Networking uses EtherV7 with DHCP, IPv4 NAT and the Windows DNS
  settings. Raw Ethernet bridging is unavailable. LAN discovery,
  external ICMP, audio and Windows driver behaviour are unverified.
  Direct2D requests hardware presentation and scaling. It can fall back
  to software rendering or GDI. Metal-only drawing and image kernels
  use guest or CPU paths here. No Snapdragon GPU speedup is claimed.
  Preserve comma filetype suffixes and ~HH escapes in HostFS. Use a
  trusted local folder without junctions or symbolic links. HostFS is
  writable and is not an isolation boundary.

Checks
  Close the application, then double-click Verify.cmd. This runs eight
  ARM, VFP, JIT and layout suites, then a boot smoke test. Check
  A15Checks.log, A15Test.log and A15Smoke.bmp. A nonblank frame and
  input polls are only a smoke check. Inspect the captured desktop.
  Start A15Emulate.exe normally. Verify reset, full screen and pointer
  positions. Use a separately installed browser to visit https://www.riscosopen.org/content/sales
  and check HTTPS, images, scrolling and links. Run RISCOSmark in
  1080p and the A15Jobs examples before comparing performance.
  A15Emulate.log identifies the presentation backend after closing.
  Command-line options --selftest and --smoke run the shorter checks.

For personal testing with the supplied software. Individual programs,
ROM, disc contents and third-party components retain their own terms.

MWC credits and MIT licence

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
