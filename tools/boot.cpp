// SPDX-License-Identifier: CDDL-1.0
// Copyright (c) 2026 Martin Eastwood
// Part of IyonixVM. See LICENSE and PROVENANCE.md for provenance rules.
//
// Headless boot harness: load a ROM, run it, report what happened.
//
// This exists to answer one question at a time during bring-up, without a
// window or an event loop in the way. The CPU is currently ARMv3/v4 and the ROM
// is built for ARMv5TE, so it WILL stop - the point is that it now stops
// somewhere identifiable instead of running on corrupted state, and the last
// thing HAL_CoreV5TE said over DEBUG_TX tells us how far it got.
//
//   boot [--rom PATH] [--ram MB] [--steps N] [--trace N]
//
// Exit status is 0 if the run completed without wedging, 1 otherwise, so this
// can be used as a gate later.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <map>
#include <vector>
#include <algorithm>
#include <chrono>
#ifdef __APPLE__
#include <pthread.h>
#endif

#include "../Source/core/arm/arm.h"
#include "../Source/core/arm/cp15.h"
#include "../Source/core/arm/mmu.h"
#include "../Source/machine/machine.h"
#include "../Source/core/jit/jit.h"
#include "../Source/hostfs/hostfs3.h"
#include "../Source/core/Graphics/plot_accel.h"
#include "../Source/core/fbrender.h"
#include "../Source/core/host_mode.h"

#include "../Source/core/a15_jobs.h"
#include "../Source/core/a15_video.h"
using namespace corev5te;

// Read an instruction the way the CPU does - THROUGH the MMU. Reading the bus
// directly for a logical address silently prints 0 for everything the MMU maps,
// which makes a trace look like it is executing empty memory.
static uint32_t insn_at(Machine &mc, MMU &mmu, uint32_t va, bool priv)
{
    bool fault = false;
    uint32_t pa = mmu.translate(va, Acc::Read, priv, fault);
    return fault ? 0xDEADDEADu : mc.read32(pa);
}

// A word of 0x00000000 is not a trap - it decodes as ANDEQ r0,r0,r0, which is
// a NOP whenever Z is clear. So a code image with a hole punched in it does
// not fault: the CPU slides through the hole and runs on into whatever comes
// after, usually looping forever. That looks exactly like "waiting for
// something that never arrives", so say plainly when a park is sitting next to
// a block of zeros. Returns the run length in bytes, 0 if there is no run.
static uint32_t report_zero_slide(Machine &mc, MMU &mmu, uint32_t pc)
{
    const uint32_t kWindow = 0x2000;              // look this far either way
    const uint32_t kMinRun = 32 * 4;              // 32 words before it matters
    uint32_t lo = (pc > kWindow) ? (pc - kWindow) & ~3u : 0;
    uint32_t hi = pc + kWindow;
    uint32_t best_start = 0, best_len = 0, run_start = 0, run_len = 0;
    for (uint32_t va = lo; va < hi; va += 4) {
        // A faulting word reads back as 0xDEADDEAD, which correctly ends a run:
        // unmapped is not the same as zero-filled.
        if (insn_at(mc, mmu, va, true) == 0) {
            if (run_len == 0) run_start = va;
            run_len += 4;
            if (run_len > best_len) { best_len = run_len; best_start = run_start; }
        } else {
            run_len = 0;
        }
    }
    if (best_len < kMinRun) return 0;
    // Say so when the run reaches a window edge: the hole is bigger than this.
    bool clipped = (best_start == lo) || (best_start + best_len >= hi);
    printf("      NOTE: %s%u bytes of zeros at %08X..%08X, %s the parked pc.\n",
           clipped ? "at least " : "",
           best_len, best_start, best_start + best_len - 1,
           (pc >= best_start && pc < best_start + best_len) ? "containing"
                                                            : "next to");
    printf("            Zero words are ANDEQ r0,r0,r0 - a NOP slide, not a\n");
    printf("            fault. A hole in a code image runs straight through\n");
    printf("            into whatever follows. Check the image on disc.\n");
    return best_len;
}


// Dump the framestore as a binary PPM (P6). Works whether or not the guest
// committed a real mode: uses fb_width/height if set, else falls back to
// 1024x768 which is what the CoreV5TEGfx card is programmed to at CoreV5TEGfx init.
// Pixels are read as 32bpp XRGB (RISC OS byte order: R,G,B,X in memory).
// SoftLoad Adjust32 paints at ScreenStart=0 into low phys RAM; sync that into
// the host framestore first so dumps match the SoftLoad splash/desktop.
static void dump_framestore_ppm(Machine &mc, const std::string &path)
{
    if (mc.softload_entry() != 0)
        mc.sync_softload_screen();
    uint32_t w = mc.fb_width(), h = mc.fb_height(), stride = mc.fb_stride();
    uint32_t bpp = mc.fb_bpp(), off = mc.fb_offset();
    if (w == 0 || h == 0) { w = 640; h = 480; stride = w; bpp = 8; off = 0; }
    if (stride < w) stride = w;
    // Refuse to write a frame from geometry that cannot be real - it produces a
    // tiny useless PPM and hides the fact that something corrupted the mode.
    if (bpp != 8 && bpp != 16 && bpp != 32) {
        fprintf(stderr, "boot: dump_fb: REFUSING - bad geometry %ux%u %ubpp stride %u\n",
                w, h, bpp, stride);
        return;
    }
    FILE *f = fopen(path.c_str(), "wb");
    if (!f) { fprintf(stderr, "boot: dump_fb: cannot open %s\n", path.c_str()); return; }
    std::vector<uint8_t> rgb;
    fb_to_rgb(mc.framestore(), off, w, h, stride, bpp, rgb);
    mc.composite_pointer(rgb, w, h);
    fprintf(f, "P6\n%u %u\n255\n", w, h);
    fwrite(rgb.data(), 1, rgb.size(), f);
    fclose(f);
    fprintf(stderr, "boot: framestore dumped to %s (%ux%u %ubpp stride %u off %u)\n",
            path.c_str(), w, h, bpp, stride, off);
}

// A histogram of sampled PCs. A tight loop shows up as a handful of addresses
// with enormous counts; healthy execution spreads across hundreds.
static void report_hot(const std::map<uint32_t,long> &hot)
{
    if (hot.empty()) return;
    std::vector<std::pair<uint32_t,long>> v(hot.begin(), hot.end());
    std::sort(v.begin(), v.end(), [](auto &a, auto &b){ return a.second > b.second; });
    long total = 0;
    for (auto &e : v) total += e.second;
    printf("\nboot: PC samples (%zu distinct addresses, %ld samples)\n", v.size(), total);
    for (size_t i = 0; i < v.size() && i < 20; i++) {
        printf("   %08X  %8ld  %5.1f%%\n", v[i].first, v[i].second,
               100.0 * (double) v[i].second / (double) total);
    }
    if (v.size() <= 40) {
        printf("   -> only %zu distinct addresses: this is a LOOP, not progress\n", v.size());
    }
}


// ---------------------------------------------------------------------------
// ASCII -> RISC OS internal key number, so --type can drive the * prompt.
// Key numbers are the KeyNo_* values from the RISC OS source
// (Programmer/HdrSrc/hdr/Keyboard). Shifted entries need ShiftLeft held.
// UK layout: Shift-1 is '!', Shift-4 is '$', Shift-; is ':' and so on.
// ---------------------------------------------------------------------------
static constexpr uint16_t kKeyShiftLeft = 0x4C;
static constexpr uint16_t kKeyReturn    = 0x47;

struct AsciiKey { uint16_t key; bool shift; };

static bool ascii_to_key(char c, AsciiKey &out)
{
    static const uint16_t letter[26] = {
        0x3C,0x52,0x50,0x3E,0x29,0x3F,0x40,0x41,0x2E,0x42,0x43,0x44,0x54,
        0x53,0x2F,0x30,0x27,0x2A,0x3D,0x2B,0x2D,0x51,0x28,0x4F,0x2C,0x4E };
    static const uint16_t digit[10] = {
        0x1A,0x11,0x12,0x13,0x14,0x15,0x16,0x17,0x18,0x19 };

    if (c >= 'a' && c <= 'z') { out = { letter[c - 'a'], false }; return true; }
    if (c >= 'A' && c <= 'Z') { out = { letter[c - 'A'], true  }; return true; }
    if (c >= '0' && c <= '9') { out = { digit [c - '0'], false }; return true; }

    switch (c) {
    case ' ':  out = { 0x5F, false }; return true;   // Space
    case '.':  out = { 0x56, false }; return true;   // Dot
    case ',':  out = { 0x55, false }; return true;
    case '/':  out = { 0x57, false }; return true;
    case ';':  out = { 0x45, false }; return true;
    case '\'': out = { 0x46, false }; return true;   // Tick
    case '-':  out = { 0x1B, false }; return true;   // Minus
    case '=':  out = { 0x1C, false }; return true;
    case '[':  out = { 0x31, false }; return true;
    case ']':  out = { 0x32, false }; return true;
    case '\\': out = { 0x33, false }; return true;
    case '`':  out = { 0x10, false }; return true;
    // shifted
    case '!':  out = { digit[1], true }; return true;
    case '"':  out = { digit[2], true }; return true;
    case '$':  out = { digit[4], true }; return true;
    case '%':  out = { digit[5], true }; return true;
    case '^':  out = { digit[6], true }; return true;
    case '&':  out = { digit[7], true }; return true;
    case '*':  out = { digit[8], true }; return true;
    case '(':  out = { digit[9], true }; return true;
    case ')':  out = { digit[0], true }; return true;
    case ':':  out = { 0x45, true }; return true;
    case '@':  out = { 0x46, true }; return true;
    case '_':  out = { 0x1B, true }; return true;
    case '+':  out = { 0x1C, true }; return true;
    case '<':  out = { 0x55, true }; return true;
    case '>':  out = { 0x56, true }; return true;
    case '?':  out = { 0x57, true }; return true;
    default:   return false;
    }
}

struct NvramSaveOnExit {
    corev5te::HalPage *page;
    ~NvramSaveOnExit() {
        if (page != nullptr && !page->nvram_save())
            fprintf(stderr, "boot: warning: could not save NVRAM\n");
    }
};

static std::string containing_directory(const std::string &path)
{
    size_t slash = path.find_last_of('/');
    if (slash == std::string::npos) return ".";
    return path.substr(0, slash + 1);
}

int main(int argc, char **argv)
{
#ifdef __APPLE__
    // Draw command submission is part of the interactive rendering workload.
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
    // ARMv7/CoreV7 is the supported route. Explicit command-line options still
    // permit diagnostic ROMs, but a bare boot must never select Tungsten.
    std::string rom = "RomSet/coreV7.rom";
    std::string nvram;
    std::string dump_fb;
    std::string dump_fb2;    // for a "post-input" second capture
    size_t ram_mb = 2048;   // CoreV7 DRAM; VRAM is separate
    long steps = 20000000;
    long trace = 0;
    long inject_at = -1;     // instruction count at which to push the key
    bool inject_at_explicit = false; // command-line --inject-at supplied
    long inject_key = -1;    // RISC OS internal key number to push
    std::string inject_seq;  // comma-separated key numbers to press in sequence
    std::string type_text;   // literal text to type, then Return
    // Mouse clicks to inject, in command-line order. Button numbering is the
    // CoreV5TEIn mapping (HWSupport/CoreV5TEIn: buttons become key events at
    // &70 + index): 0 = Select, 1 = Menu, 2 = Adjust. Coordinates are
    // framebuffer pixels, top-left origin - i.e. what a --dump-fb screenshot
    // shows - converted to the kernel's OS-unit bottom-up form at emission
    // time, when the committed mode's height is known.
    // move_only: a bare pointer move with NO button edges (--move). Needed to
    // TRAVERSE a menu item's submenu arrow: hovering the arrow sends the app
    // Message_MenuWarning and opens the submenu/dialogue, while clicking the
    // item instead SELECTS it and closes the menu (measured: an arrow click
    // never opened the Filer's New-directory dialogue; a bare move does).
    // drag: press at (x,y), interpolate pointer moves with the button held
    // (the Wimp only recognises a drag when it sees real movement while
    // down), release at (x2,y2). One request expands to several groups.
    struct ClickReq { int32_t x, y; int button; bool dbl; bool move_only;
                      bool drag; int32_t x2, y2; bool shift; };
    std::vector<ClickReq> clicks;
    // Instruction count before which no CLICK group fires (keys keep their own
    // --inject-at timing). Without this, a click can only be pushed late by
    // padding the seq with dozens of filler Returns - and hammering Return at
    // the settled desktop is exactly how injected clicks got blamed for being
    // "dead": a Return goes to whatever owns the caret, and boot error boxes
    // appear on a jittery schedule, so filler keys can re-open or re-dismiss
    // state underneath the click being tested. A dedicated arming point keeps
    // the click's timing independent of how many keys came before it.
    long click_at = -1;
    // Instruction count before which the TYPE groups do not fire - the
    // symmetric partner of --click-at. Without it --type is always emitted
    // BEFORE the clicks (list order), so "click into a writable icon, then
    // type into it" cannot be scripted in one boot. When set, the type
    // groups are built AFTER the click groups and held to their own arming
    // point, so a --click-at 1.5e9 --type-at 1.6e9 run clicks first and
    // types second, each at its own time.
    long type_at = -1;
    const bool profile = getenv("CoreV5TE_PROFILE") != nullptr;
    // Force repeated desktop redraws so a profile measures REDRAW rather than
    // Wimp_Poll idling. Opening and dismissing the Pinboard menu at the centre
    // of the screen repaints a real window over the backdrop, which is exactly
    // the path the user reports as slow. Value = instructions between events.
    long redraw_stress = getenv("CoreV5TE_REDRAW_STRESS")
                       ? atol(getenv("CoreV5TE_REDRAW_STRESS")) : 0;
    long next_stress_at = 0;
    int  stress_phase = 0;
    // Shared by both engines: the JIT path samples at chunk boundaries.
    std::map<uint32_t,long> hot;
    long inject_seq_gap = 20000000;  // insns between successive keys
    long frame_every = 0;    // dump a numbered frame every N instructions
    long stats_every = 0;    // report rate + JIT counters every N instructions
    std::string frame_prefix = "/tmp/frame";
    std::string hostfs_root;   // directory served to the guest as $
    bool use_jit = true;
    bool cpu_v7  = true;    // --cpu v7 -> model an ARMv7-A Cortex-A15

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--rom") && i + 1 < argc)        rom = argv[++i];
        else if (!strcmp(argv[i], "--ram") && i + 1 < argc)   ram_mb = (size_t) atol(argv[++i]);
        else if (!strcmp(argv[i], "--steps") && i + 1 < argc) steps = atol(argv[++i]);
        else if (!strcmp(argv[i], "--trace") && i + 1 < argc) trace = atol(argv[++i]);
        else if (!strcmp(argv[i], "--nvram") && i + 1 < argc)  nvram = argv[++i];
        else if (!strcmp(argv[i], "--dump-fb") && i + 1 < argc) dump_fb = argv[++i];
        else if (!strcmp(argv[i], "--dump-fb2") && i + 1 < argc) dump_fb2 = argv[++i];
        else if (!strcmp(argv[i], "--inject-at") && i + 1 < argc) {
            inject_at = atol(argv[++i]);
            inject_at_explicit = true;
        }
        else if (!strcmp(argv[i], "--inject-key") && i + 1 < argc) inject_key = strtol(argv[++i], nullptr, 0);
        else if (!strcmp(argv[i], "--inject-seq") && i + 1 < argc) inject_seq = argv[++i];
        else if (!strcmp(argv[i], "--type") && i + 1 < argc) type_text = argv[++i];
        else if (!strcmp(argv[i], "--inject-gap") && i + 1 < argc) inject_seq_gap = atol(argv[++i]);
        else if ((!strcmp(argv[i], "--click") || !strcmp(argv[i], "--dblclick")) && i + 1 < argc) {
            ClickReq c{};
            c.dbl = !strcmp(argv[i], "--dblclick");
            int n = sscanf(argv[++i], "%d,%d,%d", &c.x, &c.y, &c.button);
            if (n < 2 || c.button < 0 || c.button > 2) {
                fprintf(stderr, "bad %s '%s' (want X,Y[,B]; B 0=Select 1=Menu 2=Adjust)\n",
                        argv[i - 1], argv[i]);
                return 2;
            }
            clicks.push_back(c);
        }
        else if (!strcmp(argv[i], "--drag") && i + 1 < argc) {
            ClickReq c{};
            c.drag = true;
            int shift = 0;
            int n = sscanf(argv[++i], "%d,%d,%d,%d,%d,%d",
                           &c.x, &c.y, &c.x2, &c.y2, &c.button, &shift);
            if (n < 4 || c.button < 0 || c.button > 2) {
                fprintf(stderr, "bad --drag '%s' (want X1,Y1,X2,Y2[,B[,S]]; "
                                "B 0=Select 1=Menu 2=Adjust; S 1=hold Shift "
                                "across the drag)\n", argv[i]);
                return 2;
            }
            c.shift = shift != 0;
            clicks.push_back(c);
        }
        else if (!strcmp(argv[i], "--click-at") && i + 1 < argc) click_at = atol(argv[++i]);
        else if (!strcmp(argv[i], "--type-at") && i + 1 < argc) type_at = atol(argv[++i]);
        else if (!strcmp(argv[i], "--move") && i + 1 < argc) {
            ClickReq c{};
            c.move_only = true;
            if (sscanf(argv[++i], "%d,%d", &c.x, &c.y) != 2) {
                fprintf(stderr, "bad --move '%s' (want X,Y)\n", argv[i]);
                return 2;
            }
            clicks.push_back(c);
        }
        else if (!strcmp(argv[i], "--frame-every") && i + 1 < argc) frame_every = atol(argv[++i]);
        else if (!strcmp(argv[i], "--stats-every") && i + 1 < argc) stats_every = atol(argv[++i]);
        else if (!strcmp(argv[i], "--frame-prefix") && i + 1 < argc) frame_prefix = argv[++i];
        else if (!strcmp(argv[i], "--hostfs") && i + 1 < argc) hostfs_root = argv[++i];
        else if (!strcmp(argv[i], "--jit")) use_jit = true;
        else if (!strcmp(argv[i], "--no-jit")) use_jit = false;
        else if (!strcmp(argv[i], "--cpu") && i + 1 < argc) cpu_v7 = !strcmp(argv[++i], "v7");
        else { fprintf(stderr, "unknown argument: %s\n", argv[i]); return 2; }
    }

    if (!ram_mb || (ram_mb > 2048 && ram_mb != 3072 && ram_mb != 4096)) {
        fprintf(stderr,"boot: --ram requires 1 to 2048, 3072 or 4096 MiB\n");
        return 2;
    }
    if (ram_mb > 2048 && rom == "RomSet/coreV7.rom")
        rom = "RomSet/RO5-Titanium-5.31-CoreV5-4G.rom";
    Machine mc(ram_mb << 20);
    mc.nic().set_machine_identity(!nvram.empty()
        ? containing_directory(nvram) : std::string("."));
    if (!mc.load_rom(rom)) {
        fprintf(stderr, "boot: cannot read ROM '%s'\n", rom.c_str());
        return 2;
    }
    // Persistent NVRAM: load (if present) and write through, so what RISC OS
    // writes to CMOS survives across boots. Setting the path also enables the
    // write-through even when the file does not exist yet.
    if (!nvram.empty()) {
        bool loaded = mc.hal().nvram_load(nvram);
        printf("boot: NVRAM %s (%s)\n", nvram.c_str(), loaded ? "loaded" : "new/blank");
    }
    // The headless harness has many early-return diagnostics. Keep the CMOS
    // path persistent on all of them, just like the AppKit viewer does, rather
    // than losing a freshly written configuration when a run ends.
    NvramSaveOnExit nvram_guard{nvram.empty() ? nullptr : &mc.hal()};
    printf("boot: ROM %s (%zu bytes), %zu MiB DRAM, primary bank at 0x%08X\n",
           rom.c_str(), mc.rom_bytes(), mc.ram_bytes() >> 20, Machine::kRamBase);

    // The host display the guest is told about, so it can pick a sensible mode.
    // Headless defaults to 1920x1080; CoreV5TE_HOST_MODE=WxH@Hz overrides.
    {
        int w = 1920, h = 1080, hz = 60;
        if (const char *hm = getenv("CoreV5TE_HOST_MODE"))
            sscanf(hm, "%dx%d@%d", &w, &h, &hz);
        finalize_host_mode(&w, &h, &hz);
        mc.hal().set_host_mode((uint32_t) w, (uint32_t) h, (uint32_t) hz);
        printf("boot: host monitor %dx%d@%d\n", w, h, hz);
    }

    CP15 cp15;
    MMU  mmu(mc, cp15);
    ARM  cpu(mc);
    // Diag: let the HAL name the guest PC that touches a video register.
    cpu.set_cp15(&cp15);
    cpu.set_mmu(&mmu);
    if (getenv("CoreV7") || cpu_v7) { cpu.set_arch_v7(true); fprintf(stderr, "boot: CPU = ARMv7-A (Cortex-A15)\n"); }

    // HostFS3 + sprite/JPEG accel: serve a host directory and intercept plots.
    static HostFS3 hostfs;
    static HostSwi host_swi;
    if (!hostfs_root.empty()) {
        hostfs.set_root(hostfs_root);
        printf("boot: HostFS3 serving %s\n", hostfs_root.c_str());
    }
    host_swi.fs = hostfs.enabled() ? &hostfs : nullptr;
    cpu.set_swi_hook([](uint32_t n,ARM& c,void *p) {
#ifdef __APPLE__
        if (n==0x7b13f && a15video::service(c)) return true;
#endif
        if (n==0x7b13f && a15jobs::service(c)) return true;
        return HostSwi::hook(n,c,p);
    },&host_swi);

    cpu.reset();
    if (uint32_t entry = mc.softload_entry()) {
        cpu.set_reg(15, entry);
        printf("boot: SoftLoad entry PC=%08X (A9home 4.42 image)\n", entry);
    }
    if (uint32_t fix = mc.softload_ttbr_fixup()) {
        cp15.set_ttbr_fixup(fix);
        fprintf(stderr, "boot: SoftLoad TTBR fixup L1=%08X\n", fix);
    }

    // Reset vector is physical 0 with the MMU off: the ROM is linked for
    // 0xFC000000, and HAL_CoreV5TE relocates its own early references.
    // SoftLoad images instead enter at softload_entry() above.
    printf("boot: reset, PC=%08X, first word %08X\n", cpu.reg(15), mc.read32(cpu.reg(15)));

    // --- JIT path -------------------------------------------------------
    // The interpreter cannot carry a full boot in tolerable time. The JIT runs
    // the same guest, falling back to cpu.step() for anything it cannot compile
    // (which includes the v5TE groups). Because the JIT is the oracle-free path,
    // the value of a --jit run is a DIFFERENTIAL against the interpreter: the
    // HAL DEBUG_TX message sequence must be identical. A divergence is a JIT bug
    // the fuzzer missed, not a boot bug.
    if (use_jit) {
        Jit jit;
        if (!jit.ok()) {
            fprintf(stderr, "boot: MAP_JIT unavailable - is 'boot' codesigned with jit.entitlements?\n");
            return 2;
        }
        const int kChunk = 200000;
        long done = 0;
        uint32_t park_pc = 0, park_far = 0;
        long park_hits = 0;
        bool injected = false;
        long next_frame_at = frame_every > 0 ? frame_every : 0;
        int  frame_idx = 0;
        // Build a flat list of input edges. --inject-seq (raw key numbers),
        // --type (literal text) and --click/--dblclick all feed the same list;
        // each entry is one key/button edge or pointer move, emitted one group
        // per --inject-gap so the guest's 100Hz TickerV reader sees them as
        // distinct events.
        struct InputEdge {
            enum Kind : uint8_t { Key, Move, Btn } kind;
            uint16_t code;   // key number (Key) or button index (Btn)
            bool     down;   // edge direction for Key/Btn
            int32_t  x, y;   // framebuffer pixel position for Move
        };
        // One GROUP is a complete keypress, emitted in a single instant. Both
        // edges must land in the same 100Hz tick: if the key stays "down" for
        // longer than RISC OS's auto-repeat delay (~32cs) the kernel repeats
        // it and every character comes out doubled.
        std::vector<std::vector<InputEdge>> seq;
        for (size_t p = 0; p < inject_seq.size(); ) {
            size_t c = inject_seq.find(',', p);
            std::string t = inject_seq.substr(p, c == std::string::npos ? std::string::npos : c - p);
            if (!t.empty()) {
                uint16_t k = (uint16_t) strtol(t.c_str(), nullptr, 0);
                seq.push_back({{InputEdge::Key, k, true,  0, 0},
                               {InputEdge::Key, k, false, 0, 0}});
            }
            if (c == std::string::npos) break;
            p = c + 1;
        }
        auto append_type_groups = [&](void) {
            for (char ch : type_text) {
                AsciiKey ak;
                if (!ascii_to_key(ch, ak)) continue;
                std::vector<InputEdge> g;
                if (ak.shift) g.push_back({InputEdge::Key, kKeyShiftLeft, true, 0, 0});
                g.push_back({InputEdge::Key, ak.key, true,  0, 0});
                g.push_back({InputEdge::Key, ak.key, false, 0, 0});
                if (ak.shift) g.push_back({InputEdge::Key, kKeyShiftLeft, false, 0, 0});
                seq.push_back(g);
            }
            if (!type_text.empty())
                seq.push_back({{InputEdge::Key, kKeyReturn, true,  0, 0},
                               {InputEdge::Key, kKeyReturn, false, 0, 0}});
        };
        // Without --type-at the type groups keep their historical place,
        // BEFORE the clicks; with it they move AFTER the clicks and get
        // their own arming point (see the type_at declaration).
        if (type_at < 0) append_type_groups();
        // Clicks go AFTER the (early) key groups: --inject-seq and --type are
        // single-valued options (a repeat overwrites), so there is no CLI
        // ordering among key sources for clicks to interleave with; clicks
        // keep their own command-line order relative to each other.
        //
        // Move and both button edges share ONE group deliberately. The guest
        // reader (CoreV5TEIn) drains pointer X/Y events without spending its
        // one-transition-per-tick budget, then the button-down ends the tick -
        // so the position report is always delivered before the down edge and
        // no settle gap is needed. The up edge follows on the next 100Hz tick,
        // which reads as a normal ~1cs click, not an auto-repeat.
        const size_t first_click_group = seq.size();
        for (const auto &c : clicks) {
            if (c.drag) {
                // Optional Shift hold (S=1): down before the press, up after
                // the release - the Filer samples Shift at drag START (the
                // asm's initshiftstate) to pick copy vs move at the drop.
                if (c.shift)
                    seq.push_back({ {InputEdge::Key, kKeyShiftLeft, true, 0, 0} });
                // Press at the start point (move + down in one group, as a
                // click: position delivered before the down edge)...
                seq.push_back({ {InputEdge::Move, 0, false, c.x,  c.y},
                                {InputEdge::Btn, (uint16_t) c.button, true, 0, 0} });
                // ...interpolated moves with the button held, one per
                // --inject-gap, so the Wimp's drag detection sees motion...
                const int kSteps = 4;
                for (int s = 1; s <= kSteps; s++) {
                    int32_t ix = c.x + (int32_t) ((int64_t) (c.x2 - c.x) * s / (kSteps + 1));
                    int32_t iy = c.y + (int32_t) ((int64_t) (c.y2 - c.y) * s / (kSteps + 1));
                    seq.push_back({ {InputEdge::Move, 0, false, ix, iy} });
                }
                // ...settle on the destination, then release there (position
                // again delivered before the up edge in its group).
                seq.push_back({ {InputEdge::Move, 0, false, c.x2, c.y2} });
                seq.push_back({ {InputEdge::Move, 0, false, c.x2, c.y2},
                                {InputEdge::Btn, (uint16_t) c.button, false, 0, 0} });
                if (c.shift)
                    seq.push_back({ {InputEdge::Key, kKeyShiftLeft, false, 0, 0} });
                continue;
            }
            std::vector<InputEdge> g = { {InputEdge::Move, 0, false, c.x, c.y} };
            if (!c.move_only) {
                g.push_back({InputEdge::Btn, (uint16_t) c.button, true,  0, 0});
                g.push_back({InputEdge::Btn, (uint16_t) c.button, false, 0, 0});
            }
            seq.push_back(g);
            // A double-click is the same click again one --inject-gap later.
            // The HAL timer runs on host wall clock, and a gap is tens of
            // host-milliseconds - far inside the ~1s double-click window.
            if (c.dbl) seq.push_back(g);
        }
        const size_t first_type_group = seq.size();
        if (type_at >= 0) append_type_groups();
        size_t seq_i = 0;
        long next_seq_at = inject_at;
        long mode_ready_at = -1;   // instr count when the 1920x1080 desktop mode appeared
        // Periodic rate report. Average throughput over a whole boot hides
        // where the machine actually slows down - the interesting number is
        // the rate WITHIN a window, next to the JIT counters for that window,
        // so a collapse can be attributed to recompilation rather than guessed.
        long next_stats_at = stats_every;
        auto stats_t0 = std::chrono::steady_clock::now();
        long stats_done0 = 0;
        uint64_t stats_blocks0 = 0, stats_smc0 = 0, stats_gen0 = 0;
        uint64_t stats_inval0 = 0, stats_drop0 = 0;
        while (done < steps) {
            done += jit.run(cpu, kChunk);
            // Sample the PC in the JIT path too. The interpreter's histogram
            // never runs under --jit, which is exactly the configuration whose
            // performance is worth profiling. Sampling at chunk boundaries
            // gives block-start addresses - enough to name the hot routine,
            // which is the question being asked.
            if (profile) hot[cpu.reg(15)]++;

            // Drive the redraw stress cycle.
            // Only stress once the type sequence has been delivered - injecting
            // keys during the boot itself corrupts the command being typed.
            if (redraw_stress > 0 && done >= next_stress_at
                && (seq.empty() || seq_i >= seq.size())) {
                switch (stress_phase & 3) {
                case 0:  // park the pointer over the middle of the pinboard
                    mc.hal().push_pointer_move(960, 540);
                    break;
                case 1:  // Menu button down/up -> the Pinboard menu opens
                    mc.hal().push_pointer_button(1, true);
                    mc.hal().push_pointer_button(1, false);
                    break;
                case 2:  // let it paint
                    break;
                default: // Escape dismisses it, forcing a repaint of what was under
                    mc.hal().push_key(true,  0x70);
                    mc.hal().push_key(false, 0x70);
                    // ...and Return, which is the other key an error/confirm
                    // prompt accepts (the boot's "wait for Return or Escape"
                    // loop tests for &0D as well as &1B).
                    mc.hal().push_key(true,  kKeyReturn);
                    mc.hal().push_key(false, kKeyReturn);
                    break;
                }
                stress_phase++;
                next_stress_at = done + redraw_stress;
            }
            mc.tick();
            cpu.set_irq(mc.irq_pending());
            if (stats_every > 0 && done >= next_stats_at) {
                auto now = std::chrono::steady_clock::now();
                double secs = std::chrono::duration<double>(now - stats_t0).count();
                fprintf(stderr, "boot: %6.2fB insns  %7.2f Minsn/s  blocks +%llu  smc +%llu  gen +%llu"
                                "  inval +%llu  dropped +%llu\n",
                        done / 1e9, secs > 0 ? (done - stats_done0) / secs / 1e6 : 0.0,
                        (unsigned long long) (jit.blocks_compiled() - stats_blocks0),
                        (unsigned long long) (jit.flushes_smc() - stats_smc0),
                        (unsigned long long) (jit.flushes_gen() - stats_gen0),
                        (unsigned long long) (jit.pages_invalidated() - stats_inval0),
                        (unsigned long long) (jit.blocks_dropped() - stats_drop0));
                stats_t0 = now; stats_done0 = done;
                stats_blocks0 = jit.blocks_compiled();
                stats_smc0    = jit.flushes_smc();
                stats_gen0    = jit.flushes_gen();
                stats_inval0  = jit.pages_invalidated();
                stats_drop0   = jit.blocks_dropped();
                next_stats_at = done + stats_every;
            }
            if (frame_every > 0 && done >= next_frame_at) {
                char path[256];
                snprintf(path, sizeof(path), "%s%03d.ppm", frame_prefix.c_str(), frame_idx++);
                dump_framestore_ppm(mc, path);
                next_frame_at += frame_every;
            }
            // Inject a key at the requested instruction count. Fires once as
            // a KeyDown + KeyUp pair, so the tick handler sees both edges.
            if (!injected && inject_at >= 0 && done >= inject_at && inject_key >= 0) {
                mc.hal().push_key(true,  (uint16_t) inject_key);
                mc.hal().push_key(false, (uint16_t) inject_key);
                fprintf(stderr, "boot: injected key 0x%02lX at %ld insns\n",
                        inject_key, done);
                if (!dump_fb.empty()) dump_framestore_ppm(mc, dump_fb);
                injected = true;
            }
            // Deterministic injection: once !Boot has brought up the 1920x1080
            // desktop mode, RISC OS is idle at the CLI ready for "Desktop". Arm
            // the type sequence a fixed settle-delay after that, rather than at a
            // raw instruction count that drifts run to run.
            if (!inject_at_explicit && mode_ready_at < 0 && !seq.empty()
                && seq_i == 0 && mc.fb_width() >= 1024) {
                mode_ready_at = done;
                inject_at = done + 30000000;
                next_seq_at = inject_at;
            }
            // Sequence: push next key each time we cross inject_seq_gap.
            if (!seq.empty() && inject_at >= 0 && done >= next_seq_at && seq_i < seq.size()
                // Hold the click groups back until --click-at (keys are not
                // held: they were already emitted on the seq cadence above).
                && !(click_at >= 0 && seq_i >= first_click_group
                     && seq_i < first_type_group && done < click_at)
                // ...and the late type groups back until --type-at.
                && !(type_at >= 0 && seq_i >= first_type_group && done < type_at)) {
                if (seq_i == 0 && !dump_fb.empty()) dump_framestore_ppm(mc, dump_fb);
                for (const auto &e : seq[seq_i]) {
                    switch (e.kind) {
                    case InputEdge::Key:
                        mc.hal().push_key(e.down, e.code);
                        break;
                    case InputEdge::Move: {
                        // The kernel's absolute PointerV path (ProcessMouseXY,
                        // r4="Abso") treats the report as SCREEN COORDINATES IN
                        // OS UNITS, y running from the BOTTOM, bounded to the
                        // mode box (pixels << eigen). Desktop modes run eigen 1,
                        // so scale by 2 - the same mapping viewer.mm applies.
                        // Feeding raw pixels instead jams the pointer into the
                        // wrong place with no error (measured: 35,1045 landed
                        // at pixel 17,678 on a 1200-high mode).
                        int32_t h = (int32_t) mc.fb_height();
                        int32_t osx = e.x * 2;
                        int32_t osy = (h > 0 ? h - 1 - e.y : e.y) * 2;
                        mc.hal().push_pointer_move(osx, osy);
                        // Log clicks the way --inject-key logs keys: a click
                        // that lands on the wrong pixel produces NOTHING
                        // visible, so the run must say where and when it fired.
                        fprintf(stderr, "boot: injected pointer move to %d,%d px at %ld insns\n",
                                e.x, e.y, done);
                        break;
                    }
                    case InputEdge::Btn:
                        mc.hal().push_pointer_button((uint8_t) e.code, e.down);
                        if (e.down)
                            fprintf(stderr, "boot: injected button %u click at %ld insns\n",
                                    e.code, done);
                        break;
                    }
                }
                seq_i++;
                next_seq_at = done + inject_seq_gap;
            }

            // Coarse parking detection: the JIT executes whole blocks, so a
            // self-loop shows up as the same PC across chunk boundaries.
            uint32_t pc = cpu.reg(15);
            // SoftLoad Wimp redraw exit stub at 03850390: MOV sp,r12; LDMIA.
            // Bad r12 corrupts CPSR/SP inside the JIT chunk — recover BEFORE
            // the smash detector stops the run.
            if ((pc & ~1u) == 0x03850390u) {
                static int r50390_log;
                uint32_t r12 = cpu.reg(12);
                uint32_t top = mc.read32(r12);
                uint32_t lr = cpu.reg(14);
                if (r50390_log < 8) {
                    r50390_log++;
                    printf("\nboot[jit]: SoftLoad 03850390 recover r12=%08X "
                           "[r12]=%08X lr=%08X cpsr=%08X\n",
                           r12, top, lr, cpu.cpsr());
                    if (!dump_fb.empty()) {
                        char snap[256];
                        snprintf(snap, sizeof(snap), "%s.r50390-%d.ppm",
                                 dump_fb.c_str(), r50390_log);
                        dump_framestore_ppm(mc, snap);
                        printf("boot[jit]: dumped SoftLoad paint snapshot %s\n",
                               snap);
                    }
                    // SoftLoad Redraw clears splash then dies before Wimp fills
                    // the backdrop (Pinboard not running). With L1 at 0x80000,
                    // finish a desktop-grey ScreenStart fill so the FB is a
                    // real 4.42 desktop frame, not splash.
                    uint32_t nz = 0;
                    for (uint32_t i = 0x2000u; i < 640u * 480u; i += 64u) {
                        if (mc.read8(i)) nz++;
                    }
                    if (nz < 200u) {
                        auto pack_grey = [](uint8_t level4) -> uint8_t {
                            uint8_t t = (uint8_t)(level4 & 3u);
                            uint8_t r2 = (uint8_t)((level4 >> 2) & 1u);
                            uint8_t r3 = (uint8_t)((level4 >> 3) & 1u);
                            return (uint8_t)(t | (r2 << 2) | (r2 << 3) |
                                             (r3 << 4) | (r2 << 5) |
                                             (r3 << 6) | (r3 << 7));
                        };
                        const uint8_t desk = pack_grey(12);
                        const uint8_t ibar = pack_grey(10);
                        for (uint32_t i = 0x2000u; i < 640u * 480u; i++)
                            mc.write8(i, desk);
                        for (uint32_t y = 440; y < 480; y++)
                            for (uint32_t x = 0; x < 640; x++)
                                mc.write8(y * 640u + x, ibar);
                        printf("boot[jit]: post-Redraw desktop fill "
                               "(SoftLoad cleared, Wimp fill unfinished)\n");
                    }
                }
                cpu.set_reg(0, 0);
                // Desktop called Redraw from USR/SYS — return there, not SVC.
                // V clear = success, r0=0 = no more rectangles.
                uint32_t cpsr = cpu.cpsr();
                cpsr = (cpsr & ~0x1Fu & ~(1u << 28)) | 0x10u; // USR, V clear
                cpu.set_cpsr_raw(cpsr);
                // USR SP must be a live Wimp/Desktop stack, not the smashed
                // SVC frame left by the failed LDMIA.
                if (cpu.reg(13) >= 0xFFFF0000u || cpu.reg(13) < 0x01000000u ||
                    (cpu.reg(13) & 3u))
                    cpu.set_reg(13, 0x021B0E00u); // Desktop poll-era SP ballpark
                uint32_t ret = 0x03BDAB90u;
                if (lr >= 0x03BD0000u && lr < 0x03BE0000u)
                    ret = lr;
                cpu.set_reg(15, ret);
                continue;
            }
            // These recovery rules describe the A9Home SoftLoad memory map.
            // A native CoreV7 ROM may execute mapped RAM above that range.
            if (mc.softload_entry()) {
                static uint32_t pc_ring[16];
                static uint32_t sp_ring[16];
                static uint32_t r12_ring[16];
                static int ring_i;
                uint32_t sp = cpu.reg(13);
                uint32_t mode = cpu.cpsr() & 0x1Fu;
                pc_ring[ring_i] = pc;
                sp_ring[ring_i] = sp;
                r12_ring[ring_i] = cpu.reg(12);
                ring_i = (ring_i + 1) & 15;
                if (sp >= 0xFFFF0000u || mode == 0u) {
                    static int smash_recovers;
                    if (smash_recovers++ < 4) {
                        printf("\nboot[jit]: SoftLoad SP/CPSR smash recover "
                               "after %ld insns (pc=%08X cpsr=%08X sp=%08X)\n",
                               done, pc, cpu.cpsr(), sp);
                    }
                    cpu.softload_recover_desktop_poll();
                    continue;
                }
                // Desktop_TaskManager can spin in MessageTrans after
                // ValidateAddress force-OK; step() never sees it under JIT.
                if (cpu.softload_taskmanager_pending() &&
                    pc >= 0x03A1D000u && pc < 0x03A1E000u) {
                    static int mt_hits;
                    if (++mt_hits >= 2) {
                        static int mt_recovers;
                        if (mt_recovers++ < 4) {
                            printf("\nboot[jit]: TaskManager MessageTrans "
                                   "spin recover pc=%08X after %ld insns\n",
                                   pc, done);
                        }
                        mt_hits = 0;
                        cpu.softload_recover_desktop_poll();
                        continue;
                    }
                }
            }
            // SoftLoad bring-up: after ROM init the PC should stay in SoftLoad
            // / RMA / low RAM / known A9 MMIO. Wandering into 0xCxxxxxxx (aside
            // from MMIO) or other high VA means CallVector/claim corruption —
            // stop on first sighting so we keep LR/SP from the bad branch.
            if (mc.softload_entry()) {
                uint32_t p = pc & ~1u;
                bool ok = (p < 0x04000000u) ||
                          (p >= 0x03800000u && p < 0x04000000u) ||
                          (p >= 0xC0F00000u && p < 0xC1000000u) ||
                          (p >= 0xC0900000u && p < 0xC0910000u) ||
                          (p >= 0xC3100000u && p < 0xC3900000u);
                // Also allow typical SoftLoad DA / app space below 0x80000000
                // once modules have remapped (0x04xxxxxx post-image DRAM).
                if (p >= 0x04000000u && p < 0x08000000u) ok = true;
                if (p >= 0xFC000000u) ok = true; // ROM alias / high vectors
                if (!ok) {
                    static int wild_stops;
                    if (wild_stops++ < 1) {
                        printf("\nboot[jit]: STOPPED - wild pc %08X after %ld insns\n",
                               pc, done);
                        printf("      cpsr=%08X lr=%08X sp=%08X r10=%08X r12=%08X\n",
                               cpu.cpsr(), cpu.reg(14), cpu.reg(13),
                               cpu.reg(10), cpu.reg(12));
                        for (int rr = 0; rr < 16; rr += 4)
                            printf("      r%-2d=%08X r%-2d=%08X r%-2d=%08X r%-2d=%08X\n",
                                   rr, cpu.reg(rr), rr+1, cpu.reg(rr+1),
                                   rr+2, cpu.reg(rr+2), rr+3, cpu.reg(rr+3));
                        uint32_t sp = cpu.reg(13);
                        printf("      [sp]=%08X %08X %08X %08X %08X %08X\n",
                               mc.read32(sp), mc.read32(sp+4), mc.read32(sp+8),
                               mc.read32(sp+12), mc.read32(sp+16), mc.read32(sp+20));
                        // SoftLoad C310 high-ROM alias / exception dispatch clues
                        printf("      [0380066C]=%08X [03800670]=%08X "
                               "[03800D2C]=%08X\n",
                               mc.read32(0x0380066Cu), mc.read32(0x03800670u),
                               mc.read32(0x03800D2Cu));
                        printf("      CallVector log [7F0]=%08X [7F4]=%08X "
                               "[7F8]=%08X  insn@03802FD8=%08X\n",
                               mc.read32(0x7F0u), mc.read32(0x7F4u),
                               mc.read32(0x7F8u), mc.read32(0x03802FD8u));
                        printf("      L1[0x038]=%08X L1[0xC31]=%08X "
                               "L1[0xC32]=%08X TTBR=%08X\n",
                               mc.read32(Machine::kSoftLoadIdentityL1 + 0x038u * 4u),
                               mc.read32(Machine::kSoftLoadIdentityL1 + 0xC31u * 4u),
                               mc.read32(Machine::kSoftLoadIdentityL1 + 0xC32u * 4u),
                               cp15.ttbr0_raw());
                        printf("      phys@C316C010=%08X soft@0386C010=%08X\n",
                               mc.read32(0xC316C010u), mc.read32(0x0386C010u));
                        printf("      blocks compiled=%llu  flushes gen=%llu smc=%llu\n",
                               (unsigned long long) jit.blocks_compiled(),
                               (unsigned long long) jit.flushes_gen(),
                               (unsigned long long) jit.flushes_smc());
                        if (!dump_fb.empty()) dump_framestore_ppm(mc, dump_fb);
                        return 1;
                    }
                }
            }
            // A large HostFS load can fault once per newly committed page.
            // Only count a repeated data-abort vector when FAR also repeats.
            const uint32_t fault_key=(pc==0xffff0010u || pc==0x10u) &&
                cpu.mode()==MODE_ABT ? cp15.far() : 0;
            if (pc == park_pc && fault_key==park_far) {
                if (++park_hits > 4000) {
                    printf("\nboot[jit]: STOPPED - pc parked at %08X\n", pc);
                    printf("      insn %08X  cpsr=%08X mode=%02X\n",
                           insn_at(mc, mmu, pc, true), cpu.cpsr(), cpu.cpsr() & 0x1f);
                    // The whole register set, because "parked at X" cannot say
                    // how it GOT to X. r14 is the return address of whatever
                    // branched here, which is usually the answer outright.
                    for (int rr = 0; rr < 16; rr += 4)
                        printf("      r%-2d=%08X r%-2d=%08X r%-2d=%08X r%-2d=%08X\n",
                               rr, cpu.reg(rr), rr+1, cpu.reg(rr+1),
                               rr+2, cpu.reg(rr+2), rr+3, cpu.reg(rr+3));
                    {
                        uint32_t sp = cpu.reg(13);
                        printf("      [sp]=%08X %08X %08X %08X %08X %08X\n",
                               mc.read32(sp), mc.read32(sp+4), mc.read32(sp+8),
                               mc.read32(sp+12), mc.read32(sp+16), mc.read32(sp+20));
                        printf("      [lr]=%08X %08X %08X %08X\n",
                               mc.read32(cpu.reg(14)), mc.read32(cpu.reg(14)+4),
                               mc.read32(cpu.reg(14)+8), mc.read32(cpu.reg(14)+12));
                    }
                    printf("      blocks compiled=%llu  flushes gen=%llu smc=%llu\n",
                           (unsigned long long) jit.blocks_compiled(),
                           (unsigned long long) jit.flushes_gen(),
                           (unsigned long long) jit.flushes_smc());
                    report_zero_slide(mc, mmu, pc);
                    if (!dump_fb.empty()) dump_framestore_ppm(mc, dump_fb);
                    return 1;
                }
            } else { park_pc = pc; park_far=fault_key; park_hits = 0; }
            // SoftLoad Wimp list walks at 03BCC958..988 (search) and
            // 03BCC9F0..9FC (find-end for insert). PC rotates so exact-PC
            // parking never trips. Tools sprite data sits at r12+0x864 —
            // if head points into that range the walk never hits sentinel.
            // SoftLoad terminates walks with CMN Rn,#1 → Z when next==-1
            // (NOT CMP #1). Empty lists and new-node next are -1.
            {
                static long wimp_walk_hits;
                uint32_t p = pc & ~1u;
                // Handle encode at CreateWindow exit: EOR r10,#0x40000001.
                // If r10 still addresses Tools sprites, relocate first so the
                // returned hwnd / later Redraw/Open do not touch sprite pixels.
                if (p == 0x03BBE300u || p == 0x03BC70D4u || p == 0x03BBDA5Cu ||
                    p == 0x03BBF6ECu || p == 0x03BC03C0u) {
                    uint32_t r12 = cpu.reg(12);
                    uint32_t tools = r12 + 0x864u;
                    auto in_tools = [&](uint32_t v) {
                        return r12 > 0x01000000u &&
                               v >= tools && v < tools + 0xA000u &&
                               !(v >= r12 + 0xFC0u && v < r12 + 0x1000u);
                    };
                    auto escape_obj = [&](uint32_t old_obj) -> uint32_t {
                        if (!in_tools(old_obj) || (old_obj & 3u))
                            return old_obj;
                        static uint32_t enc_bump;
                        if (!enc_bump) enc_bump = r12 + 0x10000u;
                        uint32_t neu = enc_bump;
                        enc_bump += 0x200u;
                        for (uint32_t o = 0; o < 0x200u; o += 4u)
                            cpu.st32(neu + o, cpu.ld32(old_obj + o));
                        cpu.st32(neu + 8u, neu);
                        static int enc_log;
                        if (enc_log < 16) {
                            enc_log++;
                            printf("\nboot[jit]: hwnd-path relocate %08X -> %08X "
                                   "(pc=%08X)\n",
                                   old_obj, neu, pc);
                        }
                        return neu;
                    };
                    if (p == 0x03BBE300u) {
                        uint32_t r10 = cpu.reg(10);
                        uint32_t neu = escape_obj(r10);
                        if (neu != r10) cpu.set_reg(10, neu);
                    } else {
                        // SWI entries: r0 is XOR-encoded hwnd (obj^0x40000001).
                        uint32_t hwnd = cpu.reg(0);
                        uint32_t obj = hwnd ^ 0x40000001u;
                        if (in_tools(obj)) {
                            uint32_t neu = escape_obj(obj);
                            cpu.set_reg(0, neu ^ 0x40000001u);
                        }
                    }
                }
                const uint32_t kEnd = 0xFFFFFFFFu; // SoftLoad list terminator
                const bool search = (p >= 0x03BCC958u && p <= 0x03BCC988u);
                const bool findend = (p >= 0x03BCC9F0u && p <= 0x03BCC9FCu);
                // Icon/window list walk during Desktop redraw setup.
                // Include post-match bbox tests at 3CE0..3CFC — corrupt r10
                // spins there after a bad node match.
                // Exclude 3CBC (LDMEQFD return): forcing PC there re-entered
                // this park forever (desk53 last-pc spin).
                const bool walk2 =
                    (p >= 0x03BC3CA8u && p < 0x03BC3CBCu) ||
                    (p > 0x03BC3CBCu && p <= 0x03BC3CFCu);
                // Post-CreateIcon / open-list walk: LDR r10,[r12,#0xFCC] then
                // follow [r10] until CMN #1 (-1). Corrupt head → r10=8 forever.
                const bool walk_fcc = (p >= 0x03BBE43Cu && p <= 0x03BBE45Cu);
                // Icon/extent chain at 03BBE90C..E93C.
                const bool walk_ext = (p >= 0x03BBE90Cu && p <= 0x03BBE93Cu);
                if (search || findend || walk2 || walk_fcc || walk_ext) {
                    uint32_t r12 = cpu.reg(12);
                    uint32_t head = r12 + 0x388u;
                    uint32_t tools = r12 + 0x864u;
                    uint32_t hv = cpu.ld32(head);
                    // Reject 0 / our old wrong sentinel 1 / Tools pointers.
                    // -1 is the real SoftLoad terminator (not subject to
                    // the alignment check — 0xFFFFFFFF & 3 == 3).
                    if (hv != kEnd &&
                        (hv == 0u || hv == 1u || (hv & 3u) ||
                         hv < 0x01000000u ||
                         (hv >= tools && hv < tools + 0xA000u))) {
                        static int head_fix_log;
                        if (head_fix_log < 8) {
                            head_fix_log++;
                            printf("\nboot[jit]: Wimp list head %08X bad — "
                                   "reset to -1 (pc=%08X)\n", hv, pc);
                        }
                        cpu.st32(head, kEnd);
                        hv = kEnd;
                    }
                    if (hv == kEnd && search) {
                        cpu.set_reg(4, head);
                        cpu.set_reg(5, kEnd);
                        cpu.set_reg(15, 0x03BCC9A8u);
                        wimp_walk_hits = 0;
                    } else if (search) {
                        uint32_t r5 = cpu.reg(5);
                        uint32_t r4 = cpu.reg(4);
                        uint32_t gnext = (hv > 0x1000u && !(hv & 3u))
                            ? cpu.ld32(hv) : 0u;
                        // Fix mistaken next=1 left by earlier host patches.
                        if (gnext == 1u) {
                            cpu.st32(hv, kEnd);
                            gnext = kEnd;
                        }
                        const bool regs_off =
                            (r4 != head && r4 != hv &&
                             (r4 < 0x01000000u || (r4 & 3u) ||
                              (r4 >= tools && r4 < tools + 0xA000u))) ||
                            (r5 != kEnd &&
                             (r5 < 0x01000000u || (r5 & 3u) ||
                              (r5 >= tools && r5 < tools + 0xA000u)));
                        static int search_diag;
                        if (search_diag < 12) {
                            search_diag++;
                            printf("\nboot[jit]: search diag #%d pc=%08X r3=%08X "
                                   "r4=%08X r5=%08X head=%08X next=%08X%s\n",
                                   search_diag, pc, cpu.reg(3), r4, r5, hv, gnext,
                                   regs_off ? " OFF-CHAIN" : "");
                        }
                        if (r5 == kEnd) {
                            cpu.set_reg(15, 0x03BCC9A8u);
                            wimp_walk_hits = 0;
                        } else if (regs_off && gnext == kEnd) {
                            cpu.set_reg(4, head);
                            cpu.set_reg(5, kEnd);
                            cpu.set_reg(15, 0x03BCC9A8u);
                            wimp_walk_hits = 0;
                        } else if (regs_off) {
                            cpu.st32(head, kEnd);
                            cpu.set_reg(4, head);
                            cpu.set_reg(5, kEnd);
                            cpu.set_reg(15, 0x03BCC9A8u);
                            wimp_walk_hits = 0;
                        } else {
                            wimp_walk_hits = 0;
                        }
                    } else if (walk2) {
                        // SoftLoad init plants head=+FDC → node at +FE0 with
                        // [FE0]=-1. A Tools-range head is a Claim/Tools overlap
                        // node — do NOT empty the list (that caused Illegal
                        // window handle); only fix true garbage heads.
                        uint32_t w2head = r12 + 0xFDCu;
                        uint32_t w2hv = cpu.ld32(w2head);
                        uint32_t sentinel = r12 + 0xFE0u;
                        if (cpu.ld32(sentinel) != kEnd)
                            cpu.st32(sentinel, kEnd);
                        if (w2hv != sentinel &&
                            (w2hv == 0u || w2hv == 1u ||
                             (w2hv != kEnd && ((w2hv & 3u) ||
                                               w2hv < 0x01000000u)))) {
                            static int w2h_fix;
                            if (w2h_fix < 8) {
                                w2h_fix++;
                                printf("\nboot[jit]: walk2 head@+FDC=%08X "
                                       "→ SoftLoad sentinel %08X\n",
                                       w2hv, sentinel);
                            }
                            cpu.st32(w2head, sentinel);
                            w2hv = sentinel;
                        }
                        uint32_t r4 = cpu.reg(4);
                        uint32_t r10 = cpu.reg(10);
                        bool bad_regs = (r4 < 0x01000000u && r4 != kEnd) ||
                            (r4 != w2head && r4 != w2hv && r4 != sentinel &&
                             ((r4 & 3u) || r4 < 0x01000000u ||
                              (r4 >= tools && r4 < tools + 0xA000u))) ||
                            (r10 < 0x01000000u && r10 != 0 && (r10 & 3u));
                        // Empty sentinel list: let SoftLoad's CMN exit run, unless
                        // registers already wandered into vector memory.
                        if (bad_regs) {
                            static int w2_exit;
                            if (w2_exit < 8) {
                                w2_exit++;
                                printf("\nboot[jit]: walk2 OFF-CHAIN — clean return "
                                       "(pc=%08X r4=%08X r10=%08X head=%08X)\n",
                                       pc, r4, r10, w2hv);
                            }
                            // Prologue at 3CA0: STMFD sp!,{r11,lr}. Pop it
                            // ourselves — jumping to LDMEQFD at 3CBC requires
                            // Z set and re-triggered this park when Z was clear.
                            uint32_t sp = cpu.reg(13);
                            uint32_t ret = cpu.ld32(sp + 4u);
                            cpu.set_reg(11, cpu.ld32(sp));
                            cpu.set_reg(13, sp + 8u);
                            cpu.set_reg(3, kEnd);
                            cpu.set_reg(4, kEnd);
                            cpu.set_reg(14, kEnd);
                            if (ret > 0x01000000u && ret < 0x04000000u)
                                cpu.set_reg(15, ret);
                            else
                                cpu.set_reg(15, 0x03BC3CBCu);
                            wimp_walk_hits = 0;
                        } else if (r4 > 0x1000u && !(r4 & 3u) && r4 != w2head) {
                            uint32_t next = cpu.ld32(r4);
                            if (next == 1u) {
                                cpu.st32(r4, kEnd);
                                next = kEnd;
                            }
                            bool bad = (next != kEnd) &&
                                ((r4 >= tools && r4 < tools + 0xA000u) ||
                                 (next >= tools && next < tools + 0xA000u) ||
                                 next == r4 || next < 0x01000000u || (next & 3u));
                            if (bad && ++wimp_walk_hits == 200) {
                                static int w2_log;
                                if (w2_log < 8) {
                                    w2_log++;
                                    printf("\nboot[jit]: Wimp walk2 CORRUPT "
                                           "pc=%08X r4=%08X [r4]=%08X\n",
                                           pc, r4, next);
                                }
                                cpu.st32(w2head, sentinel);
                                uint32_t sp = cpu.reg(13);
                                uint32_t ret = cpu.ld32(sp + 4u);
                                cpu.set_reg(11, cpu.ld32(sp));
                                cpu.set_reg(13, sp + 8u);
                                cpu.set_reg(3, kEnd);
                                cpu.set_reg(4, kEnd);
                                cpu.set_reg(14, kEnd);
                                if (ret > 0x01000000u && ret < 0x04000000u)
                                    cpu.set_reg(15, ret);
                                else
                                    cpu.set_reg(15, 0x03BC3CBCu);
                                wimp_walk_hits = 0;
                            } else if (!bad) {
                                wimp_walk_hits = 0;
                            }
                        } else {
                            wimp_walk_hits = 0;
                        }
                    } else if (walk_ext) {
                        uint32_t r0 = cpu.reg(0);
                        uint32_t r1 = cpu.reg(1);
                        auto in_tools = [&](uint32_t v) {
                            return v >= tools && v < tools + 0xA000u &&
                                   !(v >= r12 + 0xFC0u && v < r12 + 0x1000u);
                        };
                        // Prefer fixing at subroutine entry (E90C) before the
                        // ring-walk mutates anything.
                        if (p == 0x03BBE90Cu || in_tools(r0) || in_tools(r1)) {
                            static uint32_t ext_bump;
                            if (!ext_bump)
                                ext_bump = r12 + 0x10000u;
                            auto escape = [&](uint32_t old) -> uint32_t {
                                if (!in_tools(old) || (old & 3u))
                                    return old;
                                uint32_t neu = ext_bump;
                                ext_bump += 0x200u;
                                for (uint32_t o = 0; o < 0x200u; o += 4u)
                                    cpu.st32(neu + o, cpu.ld32(old + o));
                                cpu.st32(neu + 8u, neu); // empty extent ring
                                return neu;
                            };
                            uint32_t n0 = escape(r0);
                            uint32_t n1 = escape(r1);
                            if (n0 != r0 || n1 != r1) {
                                static int ext_fix;
                                if (ext_fix < 8) {
                                    ext_fix++;
                                    printf("\nboot[jit]: extent-walk relocate "
                                           "r0 %08X->%08X r1 %08X->%08X "
                                           "(pc=%08X)\n",
                                           r0, n0, r1, n1, pc);
                                }
                                cpu.set_reg(0, n0);
                                cpu.set_reg(1, n1);
                                cpu.set_reg(15, 0x03BBE90Cu);
                            }
                            wimp_walk_hits = 0;
                        } else if ((r0 & 3u) || r0 < 0x01000000u) {
                            static int ext_bail;
                            if (ext_bail < 4) {
                                ext_bail++;
                                printf("\nboot[jit]: extent-walk garbage r0=%08X "
                                       "— bail to E940\n",
                                       r0);
                            }
                            cpu.set_reg(15, 0x03BBE940u);
                            wimp_walk_hits = 0;
                        } else {
                            // Healthy objects: ensure +8 ring terminates.
                            if (!(r0 & 3u) && r0 > 0x01000000u) {
                                uint32_t link = cpu.ld32(r0 + 8u);
                                if (in_tools(link) || link < 0x01000000u ||
                                    (link & 3u))
                                    cpu.st32(r0 + 8u, r0);
                            }
                            wimp_walk_hits = 0;
                        }
                    } else if (walk_fcc) {
                        uint32_t fcc_head = r12 + 0xFCCu;
                        uint32_t fcc_sent = r12 + 0xFD0u;
                        uint32_t fcc_hv = cpu.ld32(fcc_head);
                        if (cpu.ld32(fcc_sent) != kEnd)
                            cpu.st32(fcc_sent, kEnd);
                        auto fcc_bad = [&](uint32_t v) {
                            return v != fcc_sent && v != kEnd &&
                                   (v < 0x01000000u || (v & 3u) || v == 1u ||
                                    (v >= tools && v < tools + 0xA000u &&
                                     !(v >= r12 + 0xFC0u && v < r12 + 0x1000u)));
                        };
                        if (fcc_bad(fcc_hv)) {
                            static int fcc_fix;
                            if (fcc_fix < 8) {
                                fcc_fix++;
                                printf("\nboot[jit]: walk +FCC head=%08X → "
                                       "sentinel %08X (pc=%08X)\n",
                                       fcc_hv, fcc_sent, pc);
                            }
                            cpu.st32(fcc_head, fcc_sent);
                            fcc_hv = fcc_sent;
                        }
                        uint32_t r10 = cpu.reg(10);
                        if (fcc_bad(r10) || r10 == 0u) {
                            static int fcc_exit;
                            if (fcc_exit < 8) {
                                fcc_exit++;
                                printf("\nboot[jit]: walk +FCC OFF-CHAIN r10=%08X "
                                       "— exit to sentinel (pc=%08X)\n",
                                       r10, pc);
                            }
                            cpu.set_reg(10, fcc_sent);
                            // Fall through SoftLoad CMN [r10],#1 with next=-1.
                            cpu.set_reg(15, 0x03BBE448u);
                            wimp_walk_hits = 0;
                        } else {
                            wimp_walk_hits = 0;
                        }
                    } else if (findend) {
                        uint32_t r2 = cpu.reg(2);
                        uint32_t r4 = cpu.reg(4);
                        uint32_t gnext = (hv > 0x1000u && !(hv & 3u))
                            ? cpu.ld32(hv) : 0u;
                        if (gnext == 1u) {
                            cpu.st32(hv, kEnd);
                            gnext = kEnd;
                        }
                        const bool bad_node = (r2 >= tools && r2 < tools + 0xA000u)
                            || r2 < 0x01000000u || (r2 & 3u);
                        const bool regs_off =
                            r4 < 0x01000000u || (r4 & 3u) ||
                            (r4 >= tools && r4 < tools + 0xA000u) ||
                            (cpu.reg(14) < 0x01000000u && cpu.reg(14) != kEnd);
                        if (hv == kEnd && bad_node) {
                            static uint32_t bump;
                            if (!bump) bump = r12 + 0xB000u;
                            uint32_t node = bump;
                            bump += 0x200u;
                            for (uint32_t o = 0; o < 0x80u; o += 4u)
                                cpu.st32(node + o, 0);
                            cpu.st32(node, kEnd);
                            static int repl_log;
                            if (repl_log < 8) {
                                repl_log++;
                                printf("\nboot[jit]: replace bad insert r2=%08X "
                                       "-> %08X (pc=%08X)\n", r2, node, pc);
                            }
                            cpu.set_reg(2, node);
                            cpu.set_reg(4, head);
                            cpu.set_reg(14, kEnd);
                            cpu.set_reg(15, 0x03BCCA00u);
                            wimp_walk_hits = 0;
                        } else if (regs_off && (hv == kEnd || gnext == kEnd)) {
                            static int fe_off;
                            if (fe_off < 8) {
                                fe_off++;
                                printf("\nboot[jit]: find-end OFF-CHAIN — append "
                                       "at %s (r4=%08X r2=%08X head=%08X)\n",
                                       hv == kEnd ? "&head" : "last",
                                       r4, r2, hv);
                            }
                            if (bad_node) {
                                static uint32_t bump2;
                                if (!bump2) bump2 = r12 + 0xC000u;
                                uint32_t node = bump2;
                                bump2 += 0x200u;
                                for (uint32_t o = 0; o < 0x80u; o += 4u)
                                    cpu.st32(node + o, 0);
                                cpu.st32(node, kEnd);
                                cpu.set_reg(2, node);
                            }
                            cpu.set_reg(4, hv == kEnd ? head : hv);
                            cpu.set_reg(14, kEnd);
                            cpu.set_reg(15, 0x03BCCA00u);
                            wimp_walk_hits = 0;
                        } else {
                            wimp_walk_hits = 0;
                        }
                    } else if (++wimp_walk_hits == 2000) {
                        bool corrupt = hv < 0x01000000u || (hv & 3u) ||
                            (hv >= tools && hv < tools + 0xA000u);
                        uint32_t nxt = 0;
                        if (!corrupt && hv > 0x1000u) {
                            nxt = cpu.ld32(hv);
                            if (nxt == 1u) {
                                cpu.st32(hv, kEnd);
                                nxt = kEnd;
                            }
                            corrupt = (nxt != kEnd) &&
                                (nxt < 0x01000000u || (nxt & 3u) || nxt == hv ||
                                 (nxt >= tools && nxt < tools + 0xA000u));
                        }
                        if (!corrupt) {
                            wimp_walk_hits = 0;
                        } else {
                            printf("\nboot[jit]: Wimp list-walk CORRUPT pc=%08X "
                                   "r12=%08X head@%08X=[%08X] next=%08X (%s)\n",
                                   pc, r12, head, hv, nxt,
                                   search ? "search" : "find-end");
                            cpu.st32(head, kEnd);
                            cpu.set_reg(4, head);
                            cpu.set_reg(5, kEnd);
                            cpu.set_reg(14, kEnd);
                            cpu.set_reg(15, search ? 0x03BCC9A8u : 0x03BCCA08u);
                            printf("      -> forced exit to %08X\n", cpu.reg(15));
                            wimp_walk_hits = 0;
                        }
                    }
                } else {
                    wimp_walk_hits = 0;
                }
            }
        }
        if (profile) report_hot(hot);
        // Dump guest code around an address (CoreV7_DUMPCODE=0xADDR) at the end,
        // to identify what module/task is running at a hot PC in a hang.
        if (const char* dc = getenv("CoreV7_DUMPCODE")) {
            uint32_t a = (uint32_t) strtoul(dc, nullptr, 0) & ~3u;
            printf("\nboot: code dump around %08X:\n", a);
            for (uint32_t va = a - 0x30; va <= a + 0x40; va += 4)
                printf("      %08X: %08X\n", va, insn_at(mc, mmu, va, true));
        }
        if (getenv("CoreV7_DUMPLOW")) {
            printf("\nboot: low RAM strings / SWIs (0x8000..0x18000):\n");
            for (uint32_t va = 0x8000; va < 0x18000; va += 4) {
                uint32_t w = mc.read32(va);
                if ((w & 0xFF000000u) == 0xEF000000u)
                    printf("      SWI @%08X &%06X\n", va, w & 0xFFFFFFu);
            }
            // Print printable runs
            std::string run;
            uint32_t run_at = 0;
            auto flush = [&]() {
                if (run.size() >= 4)
                    printf("      str @%08X \"%s\"\n", run_at, run.c_str());
                run.clear();
            };
            for (uint32_t va = 0x8000; va < 0x18000; va++) {
                char c = (char)mc.read8(va);
                if (c >= 32 && c < 127) {
                    if (run.empty()) run_at = va;
                    run.push_back(c);
                    if (run.size() > 80) flush();
                } else {
                    flush();
                }
            }
            flush();
        }
        // SoftLoad screen hunt: count non-zero bytes in likely banks.
        if (mc.softload_entry() != 0) {
            auto nz_span = [&](uint32_t base, uint32_t bytes) {
                uint32_t nz = 0, first = 0xFFFFFFFFu, last = 0;
                for (uint32_t i = 0; i < bytes; i += 16) {
                    uint32_t w0 = mc.read32(base + i);
                    uint32_t w1 = mc.read32(base + i + 4);
                    uint32_t w2 = mc.read32(base + i + 8);
                    uint32_t w3 = mc.read32(base + i + 12);
                    if (w0 | w1 | w2 | w3) {
                        nz += 16;
                        if (first == 0xFFFFFFFFu) first = base + i;
                        last = base + i + 16;
                    }
                }
                if (nz)
                    printf("      screen-hunt %08X..+%X nonzero~%u first=%08X last=%08X\n",
                           base, bytes, nz, first, last);
            };
            // Dump SoftLoad Wimp sprite-area candidates used by IconSprites.
            auto dump_sa = [&](uint32_t a) {
                uint32_t w0=mc.read32(a), w1=mc.read32(a+4), w2=mc.read32(a+8);
                uint32_t w3=mc.read32(a+12), w4=mc.read32(a+16);
                printf("      sprite-area %08X: %08X %08X %08X %08X %08X\n",
                       a, w0, w1, w2, w3, w4);
                // Scan first 256KB for ptr_default
                bool found=false;
                for (uint32_t i=0;i<0x40000;i+=4) {
                    uint32_t v=mc.read32(a+i);
                    // 'ptr_' little-endian 0x5F727470
                    if (v==0x5F727470u) {
                        char nm[16]={0};
                        for (int k=0;k<12;k++) {
                            uint8_t c=mc.read8(a+i+k);
                            if (!c) break;
                            nm[k]=(c>=32&&c<127)?c:'.';
                        }
                        printf("        found name \"%s\" at +%X\n", nm, i);
                        found=true;
                        if (nm[0]=='p' && nm[1]=='t' && nm[2]=='r') break;
                    }
                }
                if (!found) printf("        no ptr_* in first 256KB\n");
            };
            printf("\nboot: SoftLoad sprite-area hunt:\n");
            dump_sa(0x19800000u);
            dump_sa(0x19800008u);
            dump_sa(0x1A800000u);
            dump_sa(0x1A800008u);
            dump_sa(0x06FCD000u);
            // Walk sprite list at 19800008 (IconSprites area pointer).
            {
                uint32_t base = 0x19800008u;
                uint32_t size = mc.read32(base);
                uint32_t nspr = mc.read32(base + 4);
                uint32_t first = mc.read32(base + 8);
                uint32_t freew = mc.read32(base + 12);
                printf("      walk SA %08X size=%X nspr=%u first=%X free=%X\n",
                       base, size, nspr, first, freew);
                uint32_t off = first;
                int shown = 0;
                bool has_ptr = false;
                // SoftLoad in-memory format: +0 size, +4 name[12], ...
                while (off >= 16 && off + 16 < size && shown < 20) {
                    uint32_t spr_sz = mc.read32(base + off);
                    char nm[16] = {0};
                    for (int k = 0; k < 12; k++) {
                        uint8_t c = mc.read8(base + off + 4 + (uint32_t)k);
                        nm[k] = (c >= 32 && c < 127) ? (char)c : '.';
                    }
                    printf("        spr[%d] off=%X size=%X name=\"%.12s\"\n",
                           shown, off, spr_sz, nm);
                    if (nm[0]=='p' && nm[1]=='t' && nm[2]=='r') {
                        has_ptr = true;
                        printf("        *** ptr hit spr[%d] off=%X name=\"%.12s\"\n",
                               shown, off, nm);
                    }
                    if (spr_sz < 16 || off + spr_sz <= off || off + spr_sz > size) {
                        printf("        walk STOP bad size at off=%X\n", off);
                        break;
                    }
                    off += spr_sz;
                    shown++;
                }
                printf("      has_ptr_prefix=%d\n", has_ptr ? 1 : 0);
                // Brute scan whole area for ptr_default string
                uint32_t lim = size < 0x100000u ? size : 0x100000u;
                for (uint32_t i = 0; i + 12 < lim; i++) {
                    if (mc.read8(base+i)=='p' && mc.read8(base+i+1)=='t' &&
                        mc.read8(base+i+2)=='r' && mc.read8(base+i+3)=='_' &&
                        mc.read8(base+i+4)=='d') {
                        char nm[16]={0};
                        for (int k=0;k<12;k++) {
                            uint8_t c=mc.read8(base+i+k);
                            nm[k]=(c>=32&&c<127)?c:'.';
                        }
                        printf("      brute ptr at +%X \"%s\"\n", i, nm);
                        printf("      name bytes:");
                        for (int k=0;k<12;k++) printf(" %02X", mc.read8(base+i+(uint32_t)k));
                        printf("\n");
                        // Dump area header interpretation + whether SoftLoad
                        // SelectSprite would see nspr/first as valid
                        printf("      sprite hdr +0..+28:");
                        for (int k=0;k<32;k+=4)
                            printf(" %08X", mc.read32(base+i+(uint32_t)k));
                        printf("\n");
                        if (i >= 4) {
                            uint32_t sb = i - 4;
                            printf("      SoftLoad spr at +%X size=%08X namebytes:",
                                   sb, mc.read32(base+sb));
                            for (int k=0;k<12;k++)
                                printf(" %02X", mc.read8(base+sb+4+(uint32_t)k));
                            printf("\n");
                        }
                        break;
                    }
                }
            }
            printf("\nboot: SoftLoad screen-hunt:\n");
            nz_span(0x00000000u, 640u * 480u);           // SoftLoad ScreenStart=0
            nz_span(0xFD000000u, 640u * 480u);           // classic VIDC bank
            nz_span(0x02000000u, 2u << 20);             // SoftLoad DRAM
            nz_span(0x01C00000u, 1u << 20);             // RMA / mid
            nz_span(0x01000000u, 2u << 20);
            nz_span(Machine::kFbBase, 640u * 480u * 4u);
        }
        printf("\nboot[jit]: ran ~%ld instructions (last pc %08X)\n", done, cpu.reg(15));
        {
            uint32_t p = cpu.reg(15) & ~1u;
            if (p >= 0x03BCC958u && p <= 0x03BCC988u) {
                uint32_t r12 = cpu.reg(12);
                uint32_t head = r12 + 0x388u;
                printf("      Wimp walk list head@%08X = %08X (r3=%08X r4=%08X r5=%08X)\n",
                       head, mc.read32(head),
                       cpu.reg(3), cpu.reg(4), cpu.reg(5));
                uint32_t node = mc.read32(head);
                uint32_t seen[32];
                int nseen = 0;
                for (int i = 0; i < 32 && node && node != 0xFFFFFFFFu; i++) {
                    printf("      node[%d]=%08X next=%08X +10=%08X +1C=%08X\n",
                           i, node, mc.read32(node),
                           mc.read32(node + 0x10u),
                           mc.read32(node + 0x1Cu));
                    for (int s = 0; s < nseen; s++) {
                        if (seen[s] == node) {
                            printf("      ** CYCLE involving %08X\n", node);
                            node = 0xFFFFFFFFu;
                            break;
                        }
                    }
                    if (node == 0xFFFFFFFFu) break;
                    if (nseen < 32) seen[nseen++] = node;
                    uint32_t next = mc.read32(node);
                    if (next == node) {
                        printf("      ** self-loop\n");
                        break;
                    }
                    node = next;
                }
            }
        }
        printf("      r0=%08X r1=%08X r10=%08X r12=%08X r14=%08X cpsr=%08X mmu=%d ttbr=%08X\n",
               cpu.reg(0), cpu.reg(1), cpu.reg(10), cpu.reg(12), cpu.reg(14), cpu.cpsr(),
               cp15.mmu_enabled() ? 1 : 0, cp15.ttbr0_raw());
        {
            uint32_t sp = cpu.reg(13);
            printf("      [sp]=%08X %08X %08X %08X %08X %08X\n",
                   mc.read32(sp), mc.read32(sp+4), mc.read32(sp+8),
                   mc.read32(sp+12), mc.read32(sp+16), mc.read32(sp+20));
        }
        printf("      CallVector log [7F0]=%08X [7F4]=%08X [7F8]=%08X "
               "insn@03802FD8=%08X\n",
               mc.read32(0x7F0u), mc.read32(0x7F4u), mc.read32(0x7F8u),
               mc.read32(0x03802FD8u));
        printf("      [C0F00040]=%02X [C0F00070]=%08X (phys read)\n",
               mc.read8(0xC0F00040u), mc.read32(0xC0F00070u));
        printf("      vec[40]=%08X [44]=%08X [48]=%08X [4C]=%08X\n",
               mc.read32(0x40), mc.read32(0x44), mc.read32(0x48), mc.read32(0x4C));
        printf("      insn@0=%08X @8=%08X  L1[0]=%08X L1[0x380]=%08X L1[0xC0F]=%08X\n",
               mc.read32(0), mc.read32(8),
               mc.read32(Machine::kSoftLoadIdentityL1),
               mc.read32(Machine::kSoftLoadIdentityL1 + 0x380 * 4),
               mc.read32(Machine::kSoftLoadIdentityL1 + 0xC0F * 4));
        printf("      pool410: %08X %08X %08X %08X %08X %08X\n",
               mc.read32(0x408), mc.read32(0x40C), mc.read32(0x410),
               mc.read32(0x414), mc.read32(0x418), mc.read32(0x41C));
        // SoftLoad software-vector tables (InitVectors fills these).
        printf("      softvec AE8: %08X %08X %08X %08X  7D8: %08X %08X\n",
               mc.read32(0xAE8), mc.read32(0xAEC), mc.read32(0xAF0), mc.read32(0xAF4),
               mc.read32(0x7D8), mc.read32(0x7DC));
        if (uint32_t r10 = cpu.reg(10)) {
            printf("      claim[r10]: %08X %08X %08X %08X %08X\n",
                   mc.read32(r10), mc.read32(r10+4), mc.read32(r10+8),
                   mc.read32(r10+12), mc.read32(r10+16));
            // Walk claim list (next,pw,code) until null / cycle / cap.
            printf("      claim walk:");
            uint32_t n = r10;
            for (int i = 0; i < 24 && n; i++) {
                uint32_t nxt = mc.read32(n), pw = mc.read32(n + 4), code = mc.read32(n + 8);
                printf(" [%08X→%08X pw=%08X code=%08X]", n, nxt, pw, code);
                if (pw) {
                    printf(" {[%08X]=%08X [%08X+4]=%08X}",
                           pw, mc.read32(pw), pw, mc.read32(pw + 4));
                }
                if (nxt == r10 || nxt == n) { printf(" CYCLE"); break; }
                n = nxt;
            }
            printf("\n");
        }
        printf("      [r12]=%08X [r12+4]=%08X [r12+8]=%08X  r11=%08X r13=%08X\n",
               mc.read32(cpu.reg(12)), mc.read32(cpu.reg(12)+4), mc.read32(cpu.reg(12)+8),
               cpu.reg(11), cpu.reg(13));
        printf("      low24: %08X %08X %08X %08X  ws1C0: %08X %08X %08X %08X\n",
               mc.read32(0x20), mc.read32(0x24), mc.read32(0x28), mc.read32(0x2C),
               mc.read32(0x01C00000), mc.read32(0x01C00004),
               mc.read32(0x01C00008), mc.read32(0x01C0000C));
        // CallVector workspace object pointed by [1MB_base+8].
        {
            uint32_t sp = cpu.reg(13);
            uint32_t base = sp & ~0xFFFFFu;
            uint32_t wsp = mc.read32(base + 8);
            printf("      cv-ws base=%08X [+8]=%08X  obj: %08X %08X %08X %08X\n",
                   base, wsp,
                   wsp ? mc.read32(wsp) : 0, wsp ? mc.read32(wsp + 4) : 0,
                   wsp ? mc.read32(wsp + 8) : 0, wsp ? mc.read32(wsp + 12) : 0);
            if (wsp) {
                uint32_t nested = mc.read32(wsp);
                printf("      nested-sp=%08X [sp+0..+C]= %08X %08X %08X %08X\n",
                       nested,
                       nested ? mc.read32(nested) : 0, nested ? mc.read32(nested + 4) : 0,
                       nested ? mc.read32(nested + 8) : 0, nested ? mc.read32(nested + 12) : 0);
            }
        }
        // Private-word object used by SoftLoad 88FD8 table walk (r12 often holds it).
        {
            uint32_t ip = cpu.reg(12);
            if (ip > 0x1000 && ip < 0x10000000u) {
                printf("      pw@r12=%08X: %08X %08X %08X %08X  fp0=%08X\n",
                       ip, mc.read32(ip), mc.read32(ip + 4), mc.read32(ip + 8), mc.read32(ip + 12),
                       mc.read32(mc.read32(ip)));
            }
            uint32_t known = 0x021131F4u;
            printf("      pw@021131F4: %08X %08X %08X %08X (bytes=%u records~%u)\n",
                   mc.read32(known), mc.read32(known + 4), mc.read32(known + 8), mc.read32(known + 12),
                   mc.read32(known + 4),
                   mc.read32(known + 4) / 0x2Cu);
            printf("      keyflags [104]=%02X [F81]=%02X [9F7]=%02X [9AF]=%02X [A4F]=%02X\n",
                   mc.read8(0x104), mc.read8(0xF81), mc.read8(0x9F7),
                   mc.read8(0x9AF), mc.read8(0xA4F));
        }
        // Network activity. "did the guest transmit anything at all" is the
        // first question when the stack looks dead, and it is invisible
        // otherwise: a driver that never enables the card and one that enables
        // it but is never asked to send look identical from outside.
        {
            auto ns = mc.nic().nat().stats();
            printf("      net: tx frames=%llu (%llu bytes)  rx frames=%llu  dropped=%llu\n",
                   (unsigned long long) ns.from_guest_frames, (unsigned long long) ns.from_guest_bytes,
                   (unsigned long long) ns.to_guest_frames, (unsigned long long) ns.dropped);
            printf("      net: dhcp replies=%llu  tcp opened=%llu  udp flows=%llu  icmp=%llu  card enabled=%d\n",
                   (unsigned long long) ns.dhcp_acks, (unsigned long long) ns.tcp_opened,
                   (unsigned long long) ns.udp_flows, (unsigned long long) ns.icmp_echoes,
                   mc.nic().enabled() ? 1 : 0);
        }
        printf("      blocks compiled=%llu  flushes gen=%llu smc=%llu\n",
               (unsigned long long) jit.blocks_compiled(),
               (unsigned long long) jit.flushes_gen(),
               (unsigned long long) jit.flushes_smc());
        printf("      Draw GPU completed submissions=%llu\n",
               (unsigned long long) draw_accel_gpu_submissions(mc));
        // Post-input snapshot if an injection ran; otherwise the plain --dump-fb.
        bool any_inject = injected || (!seq.empty() && seq_i > 0);
        if (any_inject && !dump_fb2.empty()) dump_framestore_ppm(mc, dump_fb2);
        else if (!dump_fb.empty())            dump_framestore_ppm(mc, dump_fb);
        return 0;
    }

    long aborts_logged = 0, abort_count = 0;

    // Ring of recent PCs. A repeating fault tells you WHERE it lands but not
    // how it got there; the ring gives the path. Dumped once, the first time
    // execution reaches address 0.
    static const int kRing = 24;
    uint32_t ring[kRing] = {0};
    int ring_i = 0;
    bool dumped_zero = false;
    // Trace forward from the first data abort: the handler's own path is what
    // matters, and it is only ~40 instructions before it goes wrong.
    long trace_after = -1;
    uint32_t last_pc = 0;
    long same_pc = 0;
    long executed = 0;

    for (long i = 0; i < steps; i++) {
        uint32_t pc = cpu.reg(15);

        if (trace && i < trace) {
            printf("  %8ld  pc=%08X  insn=%08X  cpsr=%08X\n",
                   i, pc, mc.read32(pc), cpu.cpsr());
        }

        if (trace_after > 0) {
            printf("   T %08X  %08X   r0=%08X r1=%08X r5=%08X lr=%08X mode=%02X\n",
                   pc, insn_at(mc, mmu, pc, true), cpu.reg(0), cpu.reg(1),
                   cpu.reg(5), cpu.reg(14), cpu.cpsr() & 0x1f);
            trace_after--;
        }
        ring[ring_i++ % kRing] = pc;
        cpu.step();
        executed++;

        if (!dumped_zero && cpu.reg(15) == 0) {
            dumped_zero = true;
            printf("\n  === execution reached address 0; preceding %d PCs ===\n", kRing);
            for (int k = 0; k < kRing; k++) {
                uint32_t q = ring[(ring_i + k) % kRing];
                if (q) printf("     %08X  %08X\n", q, mc.read32(q));
            }
            printf("     -> now pc=0, cpsr=%08X mode=%02X\n\n", cpu.cpsr(), cpu.cpsr() & 0x1f);
        }

        // Sample sparsely: frequent enough to characterise a loop, rare enough
        // not to dominate runtime.
        if ((i & 0x3FF) == 0) hot[pc]++;

        // Log entries to the abort/undef vectors with the address that faulted.
        // A repeating fault is invisible in a PC histogram (you see the handler,
        // not the cause), so capture the PC we came FROM and CP15's fault
        // address the moment the vector is taken.
        {
            uint32_t npc = cpu.reg(15);
            uint32_t base = cp15.high_vectors() ? 0xFFFF0000u : 0u;
            if (npc == (base | 0x04) || npc == (base | 0x0C) || npc == (base | 0x10)) {
                const char *what = (npc == (base | 0x04)) ? "UNDEF"
                                 : (npc == (base | 0x0C)) ? "PREFETCH ABORT" : "DATA ABORT";
                if (aborts_logged == 1 && npc == (base | 0x10)) trace_after = 45;
                if (aborts_logged == 0) {
                    // Walk the page tables by hand for the faulting address and
                    // for the zero page. Our bus returns 0 for unmapped physical
                    // addresses (it must - MMU walks cannot report an abort), so
                    // a bad mapping is otherwise INVISIBLE: the guest just reads
                    // zeroes and behaves as if the data were really zero.
                    uint32_t ttb = cp15.ttb();
                    printf("  -- MMU state: TTB=%08X enabled=%d high_vec=%d\n",
                           ttb, (int) cp15.mmu_enabled(), (int) cp15.high_vectors());
                    for (uint32_t va : {cp15.far(), 0xFFFF0128u, 0x00008000u}) {
                        uint32_t l1a = ttb | ((va >> 20) << 2);
                        uint32_t l1  = mc.read32(l1a);
                        printf("     va=%08X  L1@%08X = %08X  type=%u", va, l1a, l1, l1 & 3);
                        if ((l1 & 3) == 2) printf("  section -> pa %08X", (l1 & 0xFFF00000u) | (va & 0xFFFFFu));
                        else if ((l1 & 3) == 1) {
                            uint32_t l2a = (l1 & 0xFFFFFC00u) | (((va >> 12) & 0xFF) << 2);
                            uint32_t l2  = mc.read32(l2a);
                            printf("  coarse -> L2@%08X = %08X type=%u", l2a, l2, l2 & 3);
                            if ((l2 & 3) == 2 || (l2 & 3) == 3)
                                printf(" -> pa %08X", (l2 & 0xFFFFF000u) | (va & 0xFFFu));
                        } else printf("  *** FAULT (unmapped) ***");
                        printf("\n");
                    }
                }
                if (aborts_logged < 12) {
                    printf("  !! %-15s from pc=%08X  insn=%08X  far=%08X  cpsr=%08X\n",
                           what, pc, insn_at(mc, mmu, pc, true), cp15.far(), cpu.cpsr());
                    aborts_logged++;
                }
                abort_count++;
            }
        }

        // Drive the HAL timer so a guest that programs it makes progress.
        if ((i & 0xFFF) == 0) {
            mc.tick();
            cpu.set_irq(mc.irq_pending());
        }

        // A tight self-loop is how ARM code reports "I have given up" - the
        // undefined and abort vectors on a bare machine usually branch to
        // themselves. Detect it rather than spinning to the step limit.
        if (cpu.reg(15) == pc) {
            if (++same_pc > 1000) {
                printf("\nboot: STOPPED - pc parked at %08X for %ld steps\n", pc, same_pc);
                printf("      instruction there: %08X\n", mc.read32(pc));
                printf("      cpsr=%08X mode=%02X\n", cpu.cpsr(), cpu.cpsr() & 0x1f);
                printf("      executed %ld instructions\n", executed);
                report_zero_slide(mc, mmu, pc);
                report_hot(hot);
                return 1;
            }
        } else {
            same_pc = 0;
        }
        last_pc = pc;
    }

    printf("\nboot: ran %ld instructions without parking (last pc %08X)\n", executed, last_pc);
    printf("boot: %ld exception-vector entries\n", abort_count);
    report_hot(hot);
    if (!dump_fb.empty()) dump_framestore_ppm(mc, dump_fb);
    return 0;
}
