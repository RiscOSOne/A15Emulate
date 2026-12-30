#!/bin/bash
# IyonixVM build.
#
# pipefail is load-bearing: every test returns non-zero on failure
# (return passed == total ? 0 : 1), but a bare `set -e` takes the exit status
# of the LAST command in a pipeline, so `test | tail -1` reports success no
# matter what the test did.
set -euo pipefail
cd "$(dirname "$0")"

CXX="clang++"
CXXFLAGS="-std=c++17 -O2 -Wall -Wextra -ISource"
OUT="build"
mkdir -p "$OUT"

# Tests register themselves as they link, so adding one adds it to the gate.
TESTS=()

# MAP_JIT memory needs the allow-jit entitlement. Failure is not fatal - the
# JIT tests then report "MAP_JIT unavailable" - but it must be VISIBLE, or a
# signing problem presents as a JIT bug.
sign() {
    if ! codesign --force --sign - --entitlements jit.entitlements "$1" 2>/dev/null; then
        echo "  WARN codesign failed for $1 - JIT tests will report MAP_JIT unavailable"
    fi
}

CORE=""
for f in core/arm/arm core/arm/vfp core/arm/neon core/arm/cp15 core/arm/mmu core/jit/jit hal/hal_page machine/machine hostfs/hostfs3 net/nat net/nic net/bridge core/Graphics/plot_accel; do
    echo "  CXX  Source/$f.cpp"
    $CXX $CXXFLAGS -c "Source/$f.cpp" -o "$OUT/$(basename $f).o"
    CORE="$CORE $OUT/$(basename $f).o"
done

GPU_LIBS=()
if [ "$(uname -s)" = Darwin ]; then
    echo "  OBJC Source/core/Graphics/draw_metal.mm"
    $CXX $CXXFLAGS -fobjc-arc -c Source/core/Graphics/draw_metal.mm -o "$OUT/draw_gpu.o"
    GPU_LIBS=(-framework Metal -framework Foundation -framework VideoToolbox -framework CoreVideo -framework CoreMedia)
else
    $CXX $CXXFLAGS -c Source/core/Graphics/draw_gpu_stub.cpp -o "$OUT/draw_gpu.o"
fi
CORE="$CORE $OUT/draw_gpu.o"
$CXX $CXXFLAGS -c Source/core/Graphics/draw_cpu_fallback.cpp -o "$OUT/draw_cpu_fallback.o"
CORE="$CORE $OUT/draw_cpu_fallback.o"

# CPU core tests: interpreter and VFP run against the core directly.
for t in arm/test_arm vfp/test_vfp; do
    n=$(basename $t)
    echo "  CXX  tests/$t.cpp"
    $CXX $CXXFLAGS -c "tests/$t.cpp" -o "$OUT/$n.o"
    echo "  LINK $OUT/$n"
    $CXX "$OUT/arm.o" "$OUT/vfp.o" "$OUT/neon.o" "$OUT/cp15.o" "$OUT/mmu.o" "$OUT/$n.o" -o "$OUT/$n"
    TESTS+=("$n")
done

# A64 emitter self-test links standalone - it exercises the emitter, not the CPU.
echo "  CXX  tests/jit/test_a64.cpp"
$CXX $CXXFLAGS -c tests/jit/test_a64.cpp -o "$OUT/test_a64.o"
echo "  LINK $OUT/test_a64"
$CXX "$OUT/test_a64.o" -o "$OUT/test_a64"
TESTS+=("test_a64")
sign "$OUT/test_a64"

# User-mode network stack. Links only against nat.o - the whole point of the
# design is that the network is testable with no CPU, no ROM and no guest.
echo "  CXX  tests/net/test_nat.cpp"
$CXX $CXXFLAGS -c tests/net/test_nat.cpp -o "$OUT/test_nat.o"
echo "  LINK $OUT/test_nat"
$CXX "$OUT/nat.o" "$OUT/test_nat.o" -o "$OUT/test_nat"
TESTS+=("test_nat")

# Live internet check. Not in the gate by default: it needs working internet, so
# a failure can mean the network is down rather than that the code is wrong.
echo "  CXX  tests/net/test_nic.cpp"
$CXX $CXXFLAGS -c tests/net/test_nic.cpp -o "$OUT/test_nic.o"
echo "  LINK $OUT/test_nic"
$CXX "$OUT/nat.o" "$OUT/nic.o" "$OUT/bridge.o" "$OUT/test_nic.o" -o "$OUT/test_nic"
TESTS+=("test_nic")

echo "  CXX  tests/net/test_nat_live.cpp"
$CXX $CXXFLAGS -c tests/net/test_nat_live.cpp -o "$OUT/test_nat_live.o"
echo "  LINK $OUT/test_nat_live"
$CXX "$OUT/nat.o" "$OUT/test_nat_live.o" -o "$OUT/test_nat_live"
if [ "${CoreV5TE_NET_LIVE:-0}" = "1" ]; then TESTS+=("test_nat_live"); fi

# JIT differential tests: the interpreter is the JIT's oracle, so these compare
# the two engines instruction by instruction. test_jit_mmu is the only one that
# attaches a real MMU+CP15 to both, so it is where Access::Abort is exercised.
for t in test_jit test_jit_mmu test_jit_stress test_jit_smc; do
    echo "  CXX  tests/jit/$t.cpp"
    $CXX $CXXFLAGS -c "tests/jit/$t.cpp" -o "$OUT/$t.o"
    echo "  LINK $OUT/$t"
    $CXX $CORE "$OUT/$t.o" "${GPU_LIBS[@]}" -o "$OUT/$t"
    TESTS+=("$t")
    sign "$OUT/$t"
done

# Display layout + pointer mapping. Header-only and screen-free, so the window
# geometry the viewer uses is covered by the same gate as everything else.
echo "  CXX  tests/view/test_view_layout.cpp"
$CXX $CXXFLAGS -c tests/view/test_view_layout.cpp -o "$OUT/test_view_layout.o"
echo "  LINK $OUT/test_view_layout"
$CXX "$OUT/test_view_layout.o" -o "$OUT/test_view_layout"
TESTS+=("test_view_layout")

# Machine bus + HAL device page. Links against the machine and the page only -
# no CPU - so a failure here is unambiguously a bus or register-map failure.
echo "  CXX  tests/machine/test_machine.cpp"
$CXX $CXXFLAGS -c tests/machine/test_machine.cpp -o "$OUT/test_machine.o"
echo "  LINK $OUT/test_machine"
$CXX "$OUT/machine.o" "$OUT/hal_page.o" "$OUT/nat.o" "$OUT/nic.o" "$OUT/bridge.o" "$OUT/test_machine.o" -o "$OUT/test_machine"
TESTS+=("test_machine")

# Host sprite/JPEG SWI accelerator. Needs the CPU (privileged peeks) and the
# machine (framestore + committed mode).
echo "  CXX  tests/graphics/test_plot_accel.cpp"
$CXX $CXXFLAGS -c tests/graphics/test_plot_accel.cpp -o "$OUT/test_plot_accel.o"
echo "  LINK $OUT/test_plot_accel"
$CXX $CORE "$OUT/test_plot_accel.o" "${GPU_LIBS[@]}" -o "$OUT/test_plot_accel"
TESTS+=("test_plot_accel")

echo "  CXX  tests/graphics/test_draw_accel.cpp"
$CXX $CXXFLAGS -c tests/graphics/test_draw_accel.cpp -o "$OUT/test_draw_accel.o"
$CXX $CORE "$OUT/test_draw_accel.o" "${GPU_LIBS[@]}" -o "$OUT/test_draw_accel"
TESTS+=("test_draw_accel")

# HostFS3 against a guest whose buffer is not fully mapped. Needs the CPU, the
# MMU and CP15 because the thing under test is what HostFS3 does when a guest
# page is absent - which is only observable through a real translation fault.
echo "  CXX  tests/hostfs/test_hostfs3.cpp"
$CXX $CXXFLAGS -c tests/hostfs/test_hostfs3.cpp -o "$OUT/test_hostfs3.o"
echo "  LINK $OUT/test_hostfs3"
$CXX "$OUT/arm.o" "$OUT/vfp.o" "$OUT/neon.o" "$OUT/cp15.o" "$OUT/mmu.o" \
     "$OUT/hostfs3.o" "$OUT/test_hostfs3.o" -o "$OUT/test_hostfs3"
TESTS+=("test_hostfs3")

# The headless boot harness. It lives here rather than in a separate script
# because it is the main diagnostic tool: when it is not rebuilt alongside the
# core, a fix appears not to work and the wrong conclusion gets drawn from a
# stale binary. (That has already cost one debugging session.)
echo "  CXX  tools/boot.cpp"
$CXX $CXXFLAGS -c tools/boot.cpp -o "$OUT/boot.o"
echo "  LINK $OUT/boot"
$CXX $CXXFLAGS -o "$OUT/boot" "$OUT/boot.o" $CORE "${GPU_LIBS[@]}"
sign "$OUT/boot"

# --- gate ---------------------------------------------------------------
echo
echo "=============================== tests ==============================="
failed=()
for t in "${TESTS[@]}"; do
    # Run them all before reporting: an early exit hides how much is broken,
    # which is the opposite of what a gate is for.
    if out=$("$OUT/$t" 2>&1); then
        printf "  PASS  %-18s %s\n" "$t" "$(printf '%s\n' "$out" | tail -1)"
    else
        failed+=("$t")
        printf "  FAIL  %-18s\n" "$t"
        printf '%s\n' "$out" | sed 's/^/          /'
    fi
done

echo "====================================================================="
if [ ${#failed[@]} -eq 0 ]; then
    echo "all ${#TESTS[@]} tests passed"
else
    echo "${#failed[@]} of ${#TESTS[@]} tests FAILED: ${failed[*]}"
    exit 1
fi
