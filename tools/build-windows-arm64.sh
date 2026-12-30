#!/bin/bash
# Copyright (c) RISC OS Technologies 2026. All rights reserved.
# SPDX-License-Identifier: CDDL-1.0
set -euo pipefail
cd "$(dirname "$0")"/..
CXX="${CXX:-aarch64-w64-mingw32-clang++}"
out=build/windows-arm64
mkdir -p "$out"
flags=(-std=c++17 -O2 -march=armv8-a -DNOMINMAX -DWIN32_LEAN_AND_MEAN -D_WIN32_WINNT=0x0A00 -DUNICODE -D_UNICODE -D_FILE_OFFSET_BITS=64 -ISource -Wall -Wextra -Wno-missing-field-initializers)
# Several suites construct two ARM machines on the stack. The ARM64
# Windows default of 1 MiB cannot hold the largest frame alone.
usb=()
if [[ -n "${A15_LIBUSB_WIN:-}" ]]; then
    flags+=(-DA15_USB -I"$A15_LIBUSB_WIN/include")
    cp "$A15_LIBUSB_WIN/VS2025/ARM64/dll/libusb-1.0.dll" "$out/"
    usb=("$out/libusb-1.0.dll" -lcomctl32)
fi
objs=()
compile() {
 local src=$1 obj="$out/$(basename "$1" .cpp).o"
 objs+=("$obj")
 if [[ $src != Source/windows/viewer.cpp && -f $obj && $obj -nt $src && $obj -nt $0 && -z $(find Source \( -name '*.h' -o -name '*.inc' \) -newer "$obj" -print -quit) ]]; then return; fi
 echo "  CXX $src"
 "$CXX" "${flags[@]}" -c "$src" -o "$obj" || fail=1
}
fail=0
for f in core/arm/{arm,vfp,neon,cp15,mmu} core/jit/jit hal/hal_page machine/machine hostfs/hostfs3 net/{nat,nic} windows/network_mode core/Graphics/{plot_accel,draw_gpu_stub,draw_cpu_fallback}; do
 compile "Source/$f.cpp"
done
core=("${objs[@]}")
compile Source/windows/viewer.cpp
[[ $fail = 0 ]] || exit 1
python3 tools/windows-icon.py Source/core/A15Emulate.icns "$out/A15Emulate.ico"
"${WINDRES:-aarch64-w64-mingw32-windres}" -I. Source/windows/app.rc -O coff -o "$out/app.res.o"
"$CXX" "${objs[@]}" "$out/app.res.o" -Wl,--no-insert-timestamp,--stack,16777216 -static -municode -mwindows -lws2_32 -liphlpapi -ld2d1 -lgdi32 -lole32 -lshell32 -luser32 ${usb[@]+"${usb[@]}"} -o "$out/A15Emulate.exe"
if [[ ${1:-} == --tests ]]; then
    checks=()
    for suite in arm/test_arm vfp/test_vfp jit/{test_a64,test_jit,test_jit_mmu,test_jit_stress,test_jit_smc} view/test_view_layout; do
        name=${suite##*/}
        echo "  CHECK $name"
        "$CXX" "${flags[@]}" -Dmain="$name" -c "tests/$suite.cpp" -o "$out/$name.o"
        checks+=("$out/$name.o")
    done
    "$CXX" "${flags[@]}" -static -Wl,--no-insert-timestamp,--stack,16777216 Source/windows/check.cpp "${checks[@]}" "${core[@]}" -lws2_32 -liphlpapi -o "$out/A15Check.exe"
fi
