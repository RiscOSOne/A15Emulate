#!/bin/bash
# Build the AppKit viewer and wrap it in dist/A15Emulate.app.
#
# The bundle is not cosmetic: a bare Mach-O binary is invisible to macOS's
# application list, so screen-control tooling cannot target the window. It
# needs a real bundle identifier to be addressable. It also needs the JIT
# entitlement, which only applies to a signed binary.
set -euo pipefail
cd "$(dirname "$0")/.."

CXX="clang++"
CXXFLAGS="-std=c++17 -O3 -flto -Wall -Wextra -ISource"
# Keep link-time optimisation objects separate from the test build.
OUT="build/viewer-objects"
usb=()
usbLib=()
if [[ -f "${A15_LIBUSB:-/opt/homebrew/opt/libusb}/include/libusb-1.0/libusb.h" ]]; then
    root="${A15_LIBUSB:-/opt/homebrew/opt/libusb}"
    usb=(-DA15_USB -I"$root/include/libusb-1.0")
    usbLib=("$root/lib/libusb-1.0.dylib")
fi
mkdir -p "$OUT"
APP="${IYONIXVM_APP:-dist/A15Emulate.app}"
ROM="${IYONIXVM_ROM:-$PWD/RomSet/RO5-Titanium-5.31-CoreV5-4G.rom}"
SEED="${IYONIXVM_HOSTFS_SEED:-$PWD/build/default-hostfs}"
# Copyright (c) RISC OS Technologies 2026. All rights reserved.
# Use --viewer-only for repeat tests against an existing desktop. Skip
# all bundle work, even when there is no staged HostFS seed.
viewer_only=false
if [[ ${1:-} == --viewer-only ]]; then
    viewer_only=true
fi
if ! "$viewer_only" && [ ! -f "$SEED/!Boot/!Run,feb" ] && [ ! -f "$SEED/!Boot/!Run" ]; then
    echo "  ERROR default HostFS has no !Boot: $SEED" >&2
    echo "  Unzip the Basic disc and set IYONIXVM_HOSTFS_SEED to its HostFS directory." >&2
    exit 1
fi

# Always recompile. Reusing an existing .o here silently ships a stale core
# into the app bundle, so a fix that is present in the source is absent from
# the thing actually under test.
CORE=""
for f in core/arm/arm core/arm/vfp core/arm/neon core/arm/cp15 core/arm/mmu \
         core/jit/jit hal/hal_page machine/machine hostfs/hostfs3 \
         net/nat net/nic net/bridge core/Graphics/plot_accel; do
    o="$OUT/$(basename $f).o"
    echo "  CXX  Source/$f.cpp"
    # Copyright (c) RISC OS Technologies 2026. All rights reserved.
    # Optional Clang IR profile from a matching emulator core. Leave the
    # graphics, machine allocator, viewer and host interfaces independently optimised.
    if [[ -n "${A15_CORE_PROFILE:-}" && ( "$f" == core/arm/* || "$f" == core/jit/* ) ]]; then
        $CXX $CXXFLAGS "-fprofile-use=$A15_CORE_PROFILE" -Werror=profile-instr-out-of-date -c "Source/$f.cpp" -o "$o"
    else
        $CXX $CXXFLAGS -c "Source/$f.cpp" -o "$o"
    fi
    CORE="$CORE $o"
done

echo "  OBJC Source/core/Graphics/draw_metal.mm"
$CXX $CXXFLAGS -fobjc-arc -c Source/core/Graphics/draw_metal.mm -o "$OUT/draw_gpu.o"
CORE="$CORE $OUT/draw_gpu.o"
$CXX $CXXFLAGS -c Source/core/Graphics/draw_cpu_fallback.cpp -o "$OUT/draw_cpu_fallback.o"
CORE="$CORE $OUT/draw_cpu_fallback.o"

echo "  OBJC Source/core/corev5te_metal.mm"
$CXX $CXXFLAGS -fobjc-arc -c Source/core/corev5te_metal.mm -o "$OUT/corev5te_metal.o"
echo "  OBJC tools/viewer.mm"
$CXX $CXXFLAGS -fobjc-arc ${usb[@]+"${usb[@]}"} -c tools/viewer.mm -o "$OUT/viewer.o"
echo "  LINK build/viewer"
$CXX $CXXFLAGS ${usbLib[@]+"${usbLib[@]}"} -o "build/viewer" "$OUT/viewer.o" "$OUT/corev5te_metal.o" $CORE \
    -framework Security -framework IOKit -framework DiskArbitration -framework Cocoa -framework QuartzCore -framework Metal -framework VideoToolbox -framework CoreVideo -framework CoreMedia
# The bare build/viewer binary needs the allow-jit entitlement too (not just the
# .app bundle), or `./build/viewer --jit` dies when the JIT maps MAP_JIT memory.
codesign --force --sign - --entitlements jit.entitlements "build/viewer" 2>/dev/null \
    || echo "  WARN codesign failed for build/viewer - run without --jit"

if [ -n "${usbLib[0]:-}" ]; then
    "$CXX" -std=c++17 -O2 -I"$root/include/libusb-1.0" Source/usb/mac_helper.cpp \
        "$root/lib/libusb-1.0.a" -framework IOKit -framework CoreFoundation \
        -framework Security -framework DiskArbitration -o build/A15USBStorage
    codesign --force --sign - --options runtime build/A15USBStorage
fi
if "$viewer_only"; then
    codesign --verify --strict build/viewer
    echo "  Rebuilt build/viewer without touching the bundle or HostFS"
    exit 0
fi

mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp "build/viewer" "$APP/Contents/MacOS/A15Emulate"

# App icon.
cp Source/core/A15Emulate.icns "$APP/Contents/Resources/A15Emulate.icns"
# The ARMv7 ROM travels inside the bundle so a double-clicked app is
# self-contained. A pristine HostFS seed is bundled separately and copied into
# Application Support on first launch; the guest never writes inside the app.
if [ -f "$ROM" ]; then
    cp "$ROM" "$APP/Contents/Resources/riscos.rom"
    if [ -f "$ROM.json" ]; then
        cp "$ROM.json" "$APP/Contents/Resources/ROM-origin.json"
    fi
    echo "  ROM  $ROM -> bundle"
else
    echo "  ERROR RO5 ROM missing: $ROM" >&2
    exit 1
fi
if [ ! -f RomSet/coreV7-default-cmos.bin ]; then
    echo "  ERROR default CMOS template missing" >&2
    exit 1
fi
cp RomSet/coreV7-default-cmos.bin "$APP/Contents/Resources/coreV7-default-cmos.bin"
# Copyright (c) RISC OS Technologies 2026. All rights reserved.
# Reuse the packaged defaults on rebuilds. Only the generated resource
# tree may be synchronised. Never target the user's working desktop.
bundle_seed="$APP/Contents/Resources/HostFS-Default"
for part in "$APP/Contents" "$APP/Contents/Resources" "$bundle_seed"; do
    if [ -L "$part" ]; then
        echo "Refusing to synchronise through a bundle resource symlink" >&2
        exit 1
    fi
done
mkdir -p "$bundle_seed"
src_path=$(cd "$SEED" && pwd -P)
dst_path=$(cd "$bundle_seed" && pwd -P)
case "$src_path/" in "$dst_path/"*) echo "Overlapping HostFS paths" >&2; exit 1;; esac
case "$dst_path/" in "$src_path/"*) echo "Overlapping HostFS paths" >&2; exit 1;; esac
/usr/bin/rsync -a --checksum --delete "$src_path/" "$dst_path/"
if [ -n "${usbLib[0]:-}" ]; then
    cp build/A15USBStorage "$APP/Contents/MacOS/"
    bash Source/usb/guest/hcd.sh
    bash Source/usb/guest/build.sh
    boot='!Boot/Choices'
    if [ -d "$dst_path/!Choices/Boot/PreDesk" ]; then boot='!Choices'; fi
    pre="$dst_path/$boot/Boot/PreDesk"
    test -d "$pre" && test "$(cd "$pre" && pwd -P)" = "$pre" || exit 1
    test ! -L "$pre/A15USB,ffa" && test ! -L "$dst_path/Utilities" && test ! -L "$dst_path/Utilities/!A15USB" || exit 1
    cp Source/usb/guest/A15USB,ffa "$pre/"
    mkdir -p "$dst_path/Utilities/!A15USB"
    cp Source/usb/guest/!A15USB/!Run,feb Source/usb/guest/!A15USB/!RunImage,ff8 "$dst_path/Utilities/!A15USB/"
    fw="$APP/Contents/Frameworks"
    test ! -L "$fw" || exit 1
    mkdir -p "$fw"
    lib=libusb-1.0.0.dylib
    cp "$root/COPYING" "$APP/Contents/Resources/libusb-COPYING.txt"
    cp "${usbLib[0]}" "$fw/$lib"
    chmod u+w "$fw/$lib"
    old=$(otool -D "${usbLib[0]}" | tail -1)
    install_name_tool -id "@loader_path/$lib" "$fw/$lib"
    install_name_tool -change "$old" "@executable_path/../Frameworks/$lib" "$APP/Contents/MacOS/A15Emulate"
    codesign -fs - "$fw/$lib"
fi
# Include the guest libraries without altering the selected seed or !Boot.
if [ -d "$PWD/A15Jobs" ]; then
    for part in "$dst_path/Utilities" "$dst_path/Utilities/A15Jobs"; do
        if [ -L "$part" ]; then echo "Unsafe guest utility link" >&2; exit 1; fi
    done
    mkdir -p "$dst_path/Utilities/A15Jobs"
    /usr/bin/rsync -a --checksum --delete "$PWD/A15Jobs/" "$dst_path/Utilities/A15Jobs/"
fi
direct="${A15_DIRECT_ROOT:-$PWD/build/ROdirect}"
if [[ -n "${A15_DIRECT_ROOT:-}" || -d "$direct/Apps" ]]; then
    python3 tools/disc_contents.py "$dst_path" "$direct"
else
    python3 tools/disc_contents.py "$dst_path"
fi
if [[ -n "${A15_IRIS1_APP:-}" ]]; then
    python3 -B - "$dst_path" "$A15_IRIS1_APP" <<'PYTHON'
from pathlib import Path
import sys
from tools.disc_contents import add_iris_one, iris_one
root, src = map(Path, sys.argv[1:])
if not iris_one(root/'Apps/!Iris'):
    add_iris_one(root, src)
PYTHON
fi
python3 tools/desktop_defaults.py "$dst_path"
echo "  BOOT default !Boot and applications -> bundle"
cat > "$APP/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleExecutable</key><string>A15Emulate</string>
    <key>CFBundleIdentifier</key><string>uk.co.riscostech.a15emulate</string>
    <key>CFBundleName</key><string>A15Emulate</string>
    <key>CFBundleDisplayName</key><string>A15Emulate</string>
    <key>CFBundlePackageType</key><string>APPL</string>
    <key>CFBundleSignature</key><string>????</string>
    <key>CFBundleShortVersionString</key><string>1.0</string>
    <key>CFBundleVersion</key><string>1.0</string>
    <key>CFBundleIconFile</key><string>A15Emulate</string>
    <key>LSMinimumSystemVersion</key><string>12.0</string>
    <key>LSApplicationCategoryType</key><string>public.app-category.utilities</string>
    <key>NSHumanReadableCopyright</key><string>Copyright (c) RISC OS Technologies 2026. All rights reserved. CDDL-1.0.</string>
    <key>NSHighResolutionCapable</key><true/>
    <key>NSSupportsAutomaticGraphicsSwitching</key><true/>
    <key>NSLocalNetworkUsageDescription</key>
    <string>A15Emulate relays RISC OS Ethernet, ShareFS and OmniClient traffic through this Mac's network.</string>
    <key>NSPrincipalClass</key><string>NSApplication</string>
</dict>
</plist>
PLIST
codesign --force --sign - --entitlements jit.entitlements "$APP" 2>/dev/null \
    || echo "  WARN codesign failed - JIT will be unavailable"
echo "  APP  $APP"
