// SPDX-License-Identifier: CDDL-1.0
// Copyright (c) 2026 Martin Eastwood
//
// AppKit viewer for A15Emulate, in the Kinetic Box 2.1 shape.
//
// Runs the emulator in a background thread and presents its framebuffer
// through Metal (Source/core/corev5te_metal.mm - a CAMetalLayer hosted as this
// view's backing layer, BGRA8 texture, textured-quad blit). The display
// behaviour follows Kinetic Box 2.1: aspect-fit into the window with black
// borders and linear sampling, or exact integer scaling with nearest sampling,
// always centred; pointer coordinates are mapped back through that same
// rectangle so the guest pointer lands where the host one is.
//
//   viewer [--rom PATH] [--ram MB] [--jit] [--hostfs DIR] [--type TEXT]
//
// The window title reports the framestore geometry the guest last committed.

#import <AppKit/AppKit.h>
#import <CoreGraphics/CoreGraphics.h>
#include "../Source/core/corev5te_metal.h"
#include "../Source/core/view_layout.h"
#include "../Source/core/host_mode.h"
#include "../Source/core/Graphics/plot_accel.h"
#include "../Source/core/a15_jobs.h"
#ifdef A15_USB
#include "usb/bridge.h"
#endif
#include "../Source/core/a15_video.h"
#include "../Source/core/video_plane.h"
#include "../Source/core/iris_video.h"
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <pthread.h>

#include "../Source/core/arm/arm.h"
#include "../Source/core/arm/cp15.h"
#include "../Source/core/arm/mmu.h"
#include "../Source/core/jit/jit.h"
#include "../Source/machine/machine.h"
#include "../Source/core/fbrender.h"
#include "../Source/hostfs/hostfs3.h"

using namespace corev5te;
namespace corev5te::gpu3d { bool service(ARM&); }

static bool bootable_hostfs(NSString *path);

static void publish_host_monitor(Machine &mc)
{
    int w = 1920, h = 1080, hz = 60;
    if (const char *hm = getenv("CoreV5TE_HOST_MODE"))
        sscanf(hm, "%dx%d@%d", &w, &h, &hz);
    // The standard installation uses a 1080p desktop on every host display.
    // CoreV5TE_HOST_MODE remains an explicit diagnostic override.
    finalize_host_mode(&w, &h, &hz);
    mc.hal().set_host_mode((uint32_t) w, (uint32_t) h, (uint32_t) hz);
    fprintf(stderr, "viewer: host monitor %dx%d@%d\n", w, h, hz);
}

// -----------------------------------------------------------------------------
// Emulator run-thread. Owns the Machine and drives it forward as fast as the
// host lets it. The AppKit thread only reads the framestore, so all shared
// state here is via std::atomic + a mutex-free "the fb_ vector is stable in
// place" contract (its storage is a std::vector<uint8_t> in Machine, not
// reallocated at runtime once boot is under way).
// -----------------------------------------------------------------------------
struct EmuThread {
    Machine   *mc = nullptr;
    CP15       cp15;
    MMU       *mmu = nullptr;
    ARM       *cpu = nullptr;
    std::thread th;
    std::atomic<bool> run{true};
    // Reset is REQUESTED from the UI thread and performed by this thread.
    // Calling cpu->reset() directly from the main thread races the emulator
    // mid-block: it rewrites the register file and mode while jit.run() is
    // executing translated code against them, which wedges the guest.
    std::atomic<bool> reset_req{false};
    std::atomic<int64_t> reset_requested_us{0};
    bool use_jit = false;
    bool arch_v7 = false;   // --cpu v7 -> ARMv7-A Cortex-A15
    HostFS3 hostfs;
    HostSwi host_swi;

    void request_reset()
    {
        reset_requested_us = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
        reset_req.store(true, std::memory_order_release);
    }

    // A machine reset, not just a CPU one. Resetting the CPU alone sets PC to
    // the reset vector but leaves CP15 exactly as the guest left it - MMU
    // enabled, pointed at page tables the ROM has not built yet - so the fetch
    // at 0 goes through stale translations instead of the ROM, and the machine
    // sits there doing nothing. That is why the button appeared to do nothing.
    // CP15 first (MMU and caches off, low vectors), then the device page back
    // to power-on, then the CPU, then throw away every compiled block, since
    // they were translated under the old mapping.
    void do_reset(Jit *jit)
    {
#ifdef A15_USB
        a15usb::bridge().release();
#endif
        a15jobs::stats={};
        a15video::reset();
        plane::reset();
        for(auto& s:a15video::streams)s=a15video::Stream{};
        cp15.reset();
        if (uint32_t fix = mc->softload_ttbr_fixup()) cp15.set_ttbr_fixup(fix);
        mc->hal().reset();
        mc->reset_graphics_accel();
        cpu->reset();
        if (uint32_t entry = mc->softload_entry()) cpu->set_reg(15, entry);
        if (jit) jit->flush();
        cpu->jit_clear_code_pages();
        const int64_t now = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
        const int64_t requested = reset_requested_us.exchange(0);
        fprintf(stderr, "viewer: machine reset acknowledged in %.3f ms\n",
                requested ? (now - requested) / 1000.0 : 0.0);
    }

    void start(Machine &m, bool jit)
    {
        mc = &m; use_jit = jit;
        mmu = new MMU(m, cp15);
        cpu = new ARM(m);
        cpu->set_cp15(&cp15);
        cpu->set_mmu(mmu);
        if (arch_v7) { cpu->set_arch_v7(true); fprintf(stderr, "viewer: CPU = ARMv7-A (Cortex-A15)\n"); }
        host_swi.fs = hostfs.enabled() ? &hostfs : nullptr;
        cpu->set_swi_hook([](uint32_t n, ARM& c, void *p) {
#ifdef A15_USB
            if(n==0x7b13f && a15usb::service(c)) return true;
#endif
            if (n == 0x7b13fu && gpu3d::service(c)) return true;
            if (plane::service(n,c)) return true;
            if (n == 0x7b13fu && a15video::service(c)) return true;
            if (n == 0x7b13fu && a15jobs::service(c)) return true;
            return HostSwi::hook(n,c,p);
        }, &host_swi);
        cpu->reset();
        if (uint32_t entry = m.softload_entry()) cpu->set_reg(15, entry);
        if (uint32_t fix = m.softload_ttbr_fixup()) {
            cp15.set_ttbr_fixup(fix);
            fprintf(stderr, "viewer: SoftLoad TTBR fixup L1=%08X\n", fix);
        }
        th = std::thread([this]{ this->loop(); });
    }

    void stop()
    {
        run = false;
        if (th.joinable()) th.join();
        delete cpu; delete mmu;
    }

    void loop()
    {
        vfp_reset();
        const char* video=getenv("A15_IRIS_VIDEO");
        if(video && !strcmp(video,"1") && !getenv("A15_NO_VIDEO"))
            iris_video_hook=a15video::iris;
        // Keep the guest rendering worker and its Metal submissions responsive.
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        if (use_jit) {
            Jit jit;
            if (!jit.ok()) {
                fprintf(stderr, "viewer: MAP_JIT unavailable - is 'viewer' codesigned?\n");
                return;
            }
            // Run in modest chunks so ticking + irq delivery stays smooth.
            static const bool pctrace = getenv("CoreV5TE_PCTRACE") != nullptr;
            unsigned long chunk = 0;
            while (run) {
                // Between blocks is the only safe moment to reset: no
                // translated code is executing against the register file.
                if (reset_req.exchange(false)) do_reset(&jit);
                jit.run(*cpu, 100000);
                mc->tick();
                cpu->set_irq(mc->irq_pending());
                if (pctrace && (++chunk % 200) == 0) {
                    uint32_t pc = cpu->reg(15), cpsr = cpu->cpsr();
                    fprintf(stderr, "  PC pc=%08X cpsr=%08X I=%d mode=%02X\n",
                            pc, cpsr, (cpsr >> 7) & 1, cpsr & 0x1f);
                }
            }
        } else {
            while (run) {
                if (reset_req.exchange(false)) do_reset(nullptr);
                for (int i = 0; i < 20000 && run; i++) cpu->step();
                mc->tick();
                cpu->set_irq(mc->irq_pending());
            }
        }
    }
};

// -----------------------------------------------------------------------------
// Framebuffer view. Presents Machine::framestore() through the Metal blitter
// each display refresh. Metal draws straight into the view's CAMetalLayer, so
// there is no drawRect: - the refresh timer calls renderFrame directly.
// -----------------------------------------------------------------------------
@interface FBView : NSView
@property (nonatomic, assign) Machine *machine;
@property (nonatomic, strong) NSTimer *refresh;
@property (nonatomic, assign) BOOL integerScaling;   // exact multiples + nearest
- (void)stopRefresh;
@property (nonatomic, assign) BOOL retinaDesktop;
@end

@implementation FBView {
    // Set of RISC OS key numbers currently held down (indexed 0-127). Used to
    // synthesise a release for every held key if focus is lost, so a keyUp
    // that never arrives cannot strand a key "down" - the guest kernel would
    // otherwise auto-repeat it forever.
    bool _held[128];

    CoreV5TEMetal *_blitter;
    // Where the guest image last landed inside the view, in points. Pointer
    // mapping has to use exactly these numbers or the guest pointer drifts
    // away from the host one wherever there are borders.
    ViewLayout _layout;
    uint32_t _host_w, _host_h;
    // Last mode the window was sized to, so a resolution change resizes the
    // window ONCE rather than fighting the user every frame if they resize it.
    uint32_t _sized_w, _sized_h;
    CGFloat _sized_backing_scale;

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    NSCursor *_guestCursor;
    NSRect _cursorArea;
    std::vector<uint8_t> _shape;
    int _mouseX, _mouseY, _hotX, _hotY;
    unsigned _buttons, _shapeWidth;
    double _cursorScale;
    NSTimeInterval _lastMotion;
    BOOL _mouseKnown;
}

// A window-scoped cursor follows the host even while the guest is busy.
// AppKit restores the normal cursor outside the actual guest image.
- (void)resetCursorRects
{
    [super resetCursorRects];
    if (_guestCursor && !NSIsEmptyRect(_cursorArea))
        [self addCursorRect:NSIntersectionRect(self.visibleRect, _cursorArea) cursor:_guestCursor];
}

- (void)updateGuestCursor:(const std::vector<uint8_t>&)pixels width:(unsigned)w height:(unsigned)h
                        x:(int)x y:(int)y
{
    NSRect area = NSMakeRect(_layout.off_x, (int)self.bounds.size.height-_layout.off_y-_layout.scaled_h,
                             _layout.scaled_w, _layout.scaled_h);
    bool changed = !NSEqualRects(area, _cursorArea);
    _cursorArea = area;
    if (!w || !h || pixels.empty()) {
        changed |= _guestCursor != nil;
        _guestCursor = nil;
        _shape.clear();
    } else {
        double scale = (double)_layout.scaled_w / _host_w;
        int hx = _hotX, hy = _hotY;
        if (w != _shapeWidth || pixels != _shape) hx = hy = 0;
        // Learn the sprite origin only after the guest has caught up.
        if (_mouseKnown && NSProcessInfo.processInfo.systemUptime-_lastMotion > 0.06 &&
            (unsigned)(_mouseX-x)<w && (unsigned)(_mouseY-y)<h) {
            hx = _mouseX-x; hy = _mouseY-y;
        }
        if (_shapeWidth != w || pixels != _shape || hx != _hotX || hy != _hotY || scale != _cursorScale) {
            NSBitmapImageRep *rep = [[NSBitmapImageRep alloc] initWithBitmapDataPlanes:NULL
                pixelsWide:w pixelsHigh:h bitsPerSample:8 samplesPerPixel:4 hasAlpha:YES
                isPlanar:NO colorSpaceName:NSDeviceRGBColorSpace bytesPerRow:w*4 bitsPerPixel:32];
            if (!rep) return;
            memcpy(rep.bitmapData, pixels.data(), pixels.size());
            NSImage *image = [[NSImage alloc] initWithSize:NSMakeSize(w*scale,h*scale)];
            rep.size = image.size;
            [image addRepresentation:rep];
            _guestCursor = [[NSCursor alloc] initWithImage:image hotSpot:NSMakePoint(hx*scale,hy*scale)];
            _hotX=hx; _hotY=hy; _shapeWidth=w; _shape=pixels; _cursorScale=scale;
            changed = true;
        }
    }
    if (changed) [self.window invalidateCursorRectsForView:self];
}

- (void)mouseEntered:(NSEvent *)e { [self pushPointer:e]; }
- (void)mouseExited:(NSEvent *)e { [self pushPointer:e]; _mouseKnown=NO; }

- (instancetype)initWithFrame:(NSRect)f machine:(Machine *)mc
{
    if ((self = [super initWithFrame:f])) {
        _machine = mc;
        _integerScaling = NO;
        __weak FBView *weak = self;
        _refresh = [NSTimer scheduledTimerWithTimeInterval:1.0/60.0 repeats:YES
                    block:^(NSTimer *t){ (void)t; [weak renderFrame]; }];
    }
    return self;
}

// The blitter installs a CAMetalLayer as this view's backing layer, so it can
// only be built once the view is in a window (and thus has a screen to get a
// backing scale from).
- (void)ensureBlitter
{
    if (_blitter || !self.window) return;
    _blitter = CoreV5TEMetal::create((__bridge void *) self);
    if (!_blitter)
        fprintf(stderr, "viewer: Metal unavailable - no display\n");
}

- (void)dealloc2Metal { delete _blitter; _blitter = nullptr; }

// Accept first responder so key events land here rather than the window.
- (BOOL)acceptsFirstResponder { return YES; }
- (BOOL)becomeFirstResponder  { return YES; }

// Map macOS virtual key codes to RISC OS internal key numbers (the KeyNo_*
// values from Programmer/HdrSrc/hdr/Keyboard - the authoritative table).
static uint16_t risc_os_key_for_mac_keycode(unsigned short kc)
{
    switch (kc) {
        case 0x00: return 0x3C; // A       (KeyNo_LetterA)
        case 0x0B: return 0x52; // B
        case 0x08: return 0x50; // C
        case 0x02: return 0x3E; // D
        case 0x0E: return 0x29; // E
        case 0x03: return 0x3F; // F
        case 0x05: return 0x40; // G
        case 0x04: return 0x41; // H
        case 0x22: return 0x2E; // I
        case 0x26: return 0x42; // J
        case 0x28: return 0x43; // K
        case 0x25: return 0x44; // L
        case 0x2E: return 0x54; // M
        case 0x2D: return 0x53; // N
        case 0x1F: return 0x2F; // O
        case 0x23: return 0x30; // P
        case 0x0C: return 0x27; // Q
        case 0x0F: return 0x2A; // R
        case 0x01: return 0x3D; // S
        case 0x11: return 0x2B; // T
        case 0x20: return 0x2D; // U
        case 0x09: return 0x51; // V
        case 0x0D: return 0x28; // W
        case 0x07: return 0x4F; // X
        case 0x10: return 0x2C; // Y
        case 0x06: return 0x4E; // Z
        case 0x1D: return 0x1A; // 0       (KeyNo_Digit0)
        case 0x12: return 0x11; // 1
        case 0x13: return 0x12; // 2
        case 0x14: return 0x13; // 3
        case 0x15: return 0x14; // 4
        case 0x17: return 0x15; // 5
        case 0x16: return 0x16; // 6
        case 0x1A: return 0x17; // 7
        case 0x1C: return 0x18; // 8
        case 0x19: return 0x19; // 9
        case 0x24: return 0x47; // Return       (KeyNo_Return)
        case 0x30: return 0x26; // Tab          (KeyNo_Tab)
        case 0x31: return 0x5F; // Space        (KeyNo_Space)
        case 0x33: return 0x1E; // Backspace    (KeyNo_BackSpace)
        case 0x35: return 0x00; // Escape       (KeyNo_Escape)
        case 0x7B: return 0x62; // Cursor Left  (KeyNo_CursorLeft)
        case 0x7C: return 0x64; // Cursor Right
        case 0x7D: return 0x63; // Cursor Down
        case 0x7E: return 0x59; // Cursor Up
        // Punctuation. Without these you cannot type a RISC OS pathname -
        // "run $.!Boot" needs $ . ! all three.
        case 0x2F: return 0x56; // .           (KeyNo_Dot)
        case 0x2B: return 0x55; // ,
        case 0x2C: return 0x57; // /
        case 0x29: return 0x45; // ;
        case 0x27: return 0x46; // '           (KeyNo_Tick)
        case 0x1B: return 0x1B; // -           (KeyNo_Minus)
        case 0x18: return 0x1C; // =           (KeyNo_Equals)
        case 0x21: return 0x31; // [           (KeyNo_OpenSquare)
        case 0x1E: return 0x32; // ]           (KeyNo_CloseSquare)
        case 0x2A: return 0x33; // backslash   (KeyNo_BackSlash)
        case 0x32: return 0x10; // `           (KeyNo_BackTick)
        // Editing / navigation
        case 0x75: return 0x34; // Fwd Delete  (KeyNo_Delete)
        case 0x72: return 0x1F; // Help/Insert (KeyNo_Insert)
        case 0x73: return 0x20; // Home
        case 0x77: return 0x35; // End         (KeyNo_Copy)
        case 0x74: return 0x21; // Page Up
        case 0x79: return 0x36; // Page Down
        // Function keys F1-F12
        case 0x7A: return 0x01; case 0x78: return 0x02; case 0x63: return 0x03;
        case 0x76: return 0x04; case 0x60: return 0x05; case 0x61: return 0x06;
        case 0x62: return 0x07; case 0x64: return 0x08; case 0x65: return 0x09;
        case 0x6D: return 0x0A; case 0x67: return 0x0B; case 0x6F: return 0x0C;
        // Numeric keypad
        case 0x52: return 0x65; // KP0
        case 0x53: return 0x5A; // KP1
        case 0x54: return 0x5B; // KP2
        case 0x55: return 0x5C; // KP3
        case 0x56: return 0x48; // KP4
        case 0x57: return 0x49; // KP5
        case 0x58: return 0x4A; // KP6
        case 0x59: return 0x37; // KP7
        case 0x5B: return 0x38; // KP8
        case 0x5C: return 0x39; // KP9
        case 0x45: return 0x4B; // KP+
        case 0x4E: return 0x3A; // KP-
        case 0x43: return 0x24; // KP*
        case 0x4B: return 0x23; // KP/
        case 0x41: return 0x66; // KP.
        case 0x4C: return 0x67; // KP Enter
        case 0x47: return 0x22; // Clear/NumLock
        // Modifiers. These arrive as flagsChanged, not keyDown, but the guest
        // needs the up/down edges to shift the characters that follow.
        case 0x38: return 0x4C; // Left Shift   (KeyNo_ShiftLeft)
        case 0x3C: return 0x58; // Right Shift
        case 0x3B: return 0x3B; // Left Control (KeyNo_CtrlLeft)
        case 0x3E: return 0x61; // Right Control
        case 0x3A: return 0x5E; // Left Alt     (KeyNo_AltLeft)
        case 0x3D: return 0x60; // Right Alt
        case 0x39: return 0x5D; // Caps Lock
        case 0x37: return 0x68; // Left Cmd -> Acorn Left
        case 0x36: return 0x69; // Right Cmd -> Acorn Right
        default:   return 0xFFFF;
    }
}

- (void)keyDown:(NSEvent *)e
{
    // macOS synthesises repeat keyDown events while a key is held (isARepeat).
    // The guest kernel runs its OWN auto-repeat off a single held-down state,
    // so forwarding the host repeats too makes every character come out many
    // times over. Send only the real press edge; the guest handles repeat.
    if (e.isARepeat) return;
    // Hold Option-V to see the guest controls under the video plane.
    if(e.keyCode==9 && (e.modifierFlags & NSEventModifierFlagOption)){
        std::lock_guard guard(corev5te::plane::lock);
        corev5te::plane::peek=!corev5te::plane::peek;
        ++corev5te::plane::view.revision;
        return;
    }
    uint16_t k = risc_os_key_for_mac_keycode(e.keyCode);
    if (k != 0xFFFF) { _machine->hal().push_key(true, k); if (k < 128) _held[k] = true; }
}
- (void)keyUp:(NSEvent *)e
{
    if(e.keyCode==9){
        std::lock_guard guard(corev5te::plane::lock);
        if(corev5te::plane::peek){
            if(!getenv("A15_TOGGLE_PLANE")){
                corev5te::plane::peek=false;
                ++corev5te::plane::view.revision;
            }
            return;
        }
    }
    uint16_t k = risc_os_key_for_mac_keycode(e.keyCode);
    if (k != 0xFFFF) { _machine->hal().push_key(false, k); if (k < 128) _held[k] = false; }
}

// Losing key-window focus means no further keyUp will arrive for anything held
// right now. Release them all so nothing sticks down (and auto-repeats) in the
// guest. AppKit calls this when the window is deactivated or the responder
// changes.
- (void)releaseAllHeldKeys
{
    {std::lock_guard guard(corev5te::plane::lock);corev5te::plane::peek=false;}
    for (int k = 0; k < 128; k++)
        if (_held[k]) { _machine->hal().push_key(false, (uint16_t) k); _held[k] = false; }
    for (unsigned i=0; i<3; ++i)
        if (_buttons & (1u<<i)) _machine->hal().push_pointer_button(i, false);
    _buttons = 0;
    _mouseKnown = NO;
}
- (BOOL)resignFirstResponder { [self releaseAllHeldKeys]; return YES; }
- (void)viewDidMoveToWindow
{
    if (self.window)
        [[NSNotificationCenter defaultCenter] addObserver:self
            selector:@selector(releaseAllHeldKeys)
            name:NSWindowDidResignKeyNotification object:self.window];
}

// Shift/Ctrl/Alt do not generate keyDown/keyUp - AppKit reports them only as
// flagsChanged, with the new state in modifierFlags. Derive the edge from the
// flag for the key that changed.
- (void)flagsChanged:(NSEvent *)e
{
    uint16_t k = risc_os_key_for_mac_keycode(e.keyCode);
    if (k == 0xFFFF) return;
    NSEventModifierFlags mask = 0;
    switch (e.keyCode) {
        case 0x38: case 0x3C: mask = NSEventModifierFlagShift;    break; // L/R Shift
        case 0x3B: case 0x3E: mask = NSEventModifierFlagControl;  break; // L/R Ctrl
        case 0x3A: case 0x3D: mask = NSEventModifierFlagOption;   break; // L/R Alt
        case 0x39:            mask = NSEventModifierFlagCapsLock; break; // Caps Lock
        case 0x37: case 0x36: mask = NSEventModifierFlagCommand;  break; // L/R Cmd -> Acorn
        default: return;
    }
    _machine->hal().push_key((e.modifierFlags & mask) != 0, k);
}

// Pointer moves and clicks. Coordinates are in the FBView; convert to
// framebuffer pixel space so what the guest sees matches the visual position.
// Buttons. CoreV5TEIn turns the index into a RISC OS mouse key: 0 -> &70
// Select, 1 -> &71 Menu, 2 -> &72 Adjust (see tick_ptr_btn). The Mac layout
// is the two-button one RISC OS users expect on this hardware - left Select,
// right Menu - with the middle button, when there is one, giving Adjust.
enum { kBtnSelect = 0, kBtnMenu = 1, kBtnAdjust = 2 };

- (BOOL)pushPointer:(NSEvent *)e
{
    if (!self.window.isKeyWindow || !_host_w || !_host_h || NSIsEmptyRect(_cursorArea)) return NO;
    NSPoint p = [self convertPoint:e.locationInWindow fromView:nil];
    BOOL inside = NSPointInRect(p,_cursorArea) && NSPointInRect(p,self.visibleRect);
    if (!inside && !_buttons && !_mouseKnown) return NO;
    long gx, gy;
    map_pointer(_layout,p.x,p.y,(int)self.bounds.size.height,_host_w,_host_h,gx,gy);
    int units = self.retinaDesktop && _host_w == 3840 && _host_h == 2160 ? 1 : 2;
    int top = (int)_host_h - 1 - gy;
    if (!_mouseKnown || gx != _mouseX || top != _mouseY || e.type != NSEventTypeMouseMoved) {
        _machine->hal().push_pointer_move((int32_t)(gx*units),(int32_t)(gy*units));
        _lastMotion = NSProcessInfo.processInfo.systemUptime;
    }
    _mouseX = gx; _mouseY = top; _mouseKnown = inside;
    return inside;
}
- (void)mouseMoved:(NSEvent *)e { [self pushPointer:e]; }
- (void)mouseDragged:(NSEvent *)e { [self pushPointer:e]; }
- (void)rightMouseDragged:(NSEvent *)e { [self pushPointer:e]; }
- (void)otherMouseDragged:(NSEvent *)e { [self pushPointer:e]; }
- (void)button:(unsigned)index down:(BOOL)down event:(NSEvent *)e
{
    unsigned bit = 1u << index;
    BOOL inside = [self pushPointer:e];
    if (down ? !inside : !(_buttons & bit)) return;
    if (down) _buttons |= bit; else _buttons &= ~bit;
    _machine->hal().push_pointer_button(index,down);
}
- (void)mouseDown:(NSEvent *)e { [self button:kBtnSelect down:YES event:e]; }
- (void)mouseUp:(NSEvent *)e { [self button:kBtnSelect down:NO event:e]; }
- (void)rightMouseDown:(NSEvent *)e { [self button:kBtnMenu down:YES event:e]; }
- (void)rightMouseUp:(NSEvent *)e { [self button:kBtnMenu down:NO event:e]; }
- (void)otherMouseDown:(NSEvent *)e { if(e.buttonNumber==2) [self button:kBtnAdjust down:YES event:e]; }
- (void)otherMouseUp:(NSEvent *)e { if(e.buttonNumber==2) [self button:kBtnAdjust down:NO event:e]; }

// Stop presenting. Called before teardown so the timer cannot fire into a
// half-dismantled view (or a released window) while AppKit unwinds.
- (void)stopRefresh
{
    [_refresh invalidate];
    _refresh = nil;
    _guestCursor = nil;
    [self.window invalidateCursorRectsForView:self];
}

- (void)dealloc { [_refresh invalidate]; delete _blitter; }

- (BOOL)isOpaque { return YES; }

// Metal owns the layer's contents, so AppKit must not try to draw it too.
- (BOOL)wantsUpdateLayer { return YES; }
- (void)updateLayer { }

// Moving the window between displays can change points-to-pixels without the
// guest changing mode (Retina/ProMotion versus a conventional display). Make
// the next frame reapply the native-size rule for the new screen.
- (void)viewDidChangeBackingProperties
{
    [super viewDidChangeBackingProperties];
    _sized_backing_scale = 0.0;
}

// The guest changed resolution: make the window fit it, so the emulated screen
// is shown 1:1 in backing pixels and there are no black bars. AppKit's window
// size is in points, so a 1920-pixel guest on a 2x Retina panel needs a
// 960-point content view, not 1920 points. Only on a CHANGE - resizing every
// frame would take the window away from the user the moment they dragged it.
// Skipped in full screen, where the size is not ours to choose, and clamped to
// what fits on the display (a 1920x1080 guest on a smaller screen still has to
// letterbox, which is then correct rather than strange).
- (void)followGuestMode:(uint32_t)w height:(uint32_t)h
{
    if (w == 0 || h == 0) return;

    NSWindow *win = self.window;
    if (!win || (win.styleMask & NSWindowStyleMaskFullScreen)) return;

    NSScreen *screen = win.screen ?: NSScreen.mainScreen;
    CGFloat backing = screen.backingScaleFactor;
    if (!(backing > 0.0)) backing = 1.0;
    if (w == _sized_w && h == _sized_h && backing == _sized_backing_scale) return;

    NSSize want = NSMakeSize(native_content_points(w, backing),
                             native_content_points(h, backing));
    NSRect vis = screen.visibleFrame;
    // Leave room for the title bar and toolbar: frameRectForContentRect tells
    // us the real overhead rather than guessing at it.
    NSRect probe = [win frameRectForContentRect:NSMakeRect(0, 0, want.width, want.height)];
    CGFloat chromeH = probe.size.height - want.height;
    CGFloat chromeW = probe.size.width  - want.width;
    CGFloat maxW = vis.size.width  - chromeW;
    CGFloat maxH = vis.size.height - chromeH;
    if (want.width > maxW || want.height > maxH) {
        // Scale down preserving aspect so the whole screen is still visible.
        CGFloat k = fmin(maxW / want.width, maxH / want.height);
        want.width  = floor(want.width  * k);
        want.height = floor(want.height * k);
    }
    [win setContentSize:want];
    _sized_w = w; _sized_h = h; _sized_backing_scale = backing;
    fprintf(stderr, "viewer: guest mode %ux%u -> window %.0fx%.0f pt @ %.1fx\n",
            w, h, want.width, want.height, backing);
}

// One frame: convert the guest framestore, overlay the hardware pointer, upload
// as BGRA8 and blit. Called from the 60Hz timer rather than drawRect:, because
// with a CAMetalLayer the presentation is ours to schedule.
- (void)renderFrame
{
    [self ensureBlitter];
    if (!_blitter) return;

    uint32_t w = _machine->fb_width();
    uint32_t h = _machine->fb_height();
    uint32_t stride = _machine->fb_stride();
    uint32_t off = _machine->fb_offset();
    uint32_t bpp = _machine->fb_bpp();

    // SoftLoad paints at ScreenStart=0 into low phys RAM; keep fb_ in sync.
    if (_machine->softload_entry() != 0)
        _machine->sync_softload_screen();

    const NSRect b = self.bounds;
    const int view_w = (int) b.size.width, view_h = (int) b.size.height;
    const double scale = self.window ? self.window.backingScaleFactor : 1.0;
    _blitter->set_frame(view_w, view_h, scale);

    // No mode committed yet: nothing to show. The layer clears to black, which
    // is what a real machine's display does before the video is programmed.
    if (w == 0 || h == 0 || stride < w || view_w <= 0 || view_h <= 0) {
        _host_w = _host_h = 0;
        _layout = ViewLayout();
        if (!NSIsEmptyRect(_cursorArea)) {
            _cursorArea = NSZeroRect; _mouseKnown = NO;
            [self.window invalidateCursorRectsForView:self];
        }
        return;
    }

    // Convert STRAIGHT to the texture's BGRA8 (B,G,R,A ascending) and overlay
    // the pointer in place. This used to build RGB888 and then expand it in a
    // second pass - two million pixels of pure copying per frame at 1920x1080,
    // for nothing.
    // Native 32bpp scanout is R,G,B,X in guest memory. Keep that buffer in
    // Metal as-is and emit the same logical RGB channels in the fragment
    // shader; this removes the
    // full-frame CPU colour conversion from the 1920x1080 path. The hardware
    // pointer is uploaded as a separate tiny RGBA texture and composited by
    // Metal, so enabling the pointer does not force a 2M-pixel CPU copy.
    std::vector<uint8_t> pointer_rgba;
    uint32_t pointer_w = 0, pointer_h = 0;
    int32_t pointer_x = 0, pointer_y = 0;
    bool have_pointer = _machine->pointer_rgba(pointer_rgba, pointer_w, pointer_h,
                                               pointer_x, pointer_y);
    bool raw32 = bpp == 32 &&
                 (uint64_t) off + (uint64_t) stride * h <= Machine::kFbSize;
    if (raw32) {
        std::lock_guard<std::recursive_mutex> graphics_lock(_machine->graphics_mutex());
        const uint8_t *src = _machine->framestore().data() + off;
        // Upload only scanlines touched since the last refresh.  Full-frame
        // 8 MB CPU->Metal copies at 60 Hz made large JPEG/sprite redraws appear
        // to roll vertically; the card's blits and guest writes now dirty the
        // exact visible range, while the GPU keeps the rest resident.
        uint32_t dirty_lo = 0, dirty_hi = 0;
        if (_machine->take_fb_dirty(dirty_lo, dirty_hi)) {
            uint64_t vis_lo = off, vis_hi = (uint64_t)off + (uint64_t)stride * h;
            uint64_t lo = std::max<uint64_t>(dirty_lo, vis_lo);
            uint64_t hi = std::min<uint64_t>(dirty_hi, vis_hi);
            if (lo < hi) {
                uint32_t yl = (uint32_t)((lo - vis_lo) / stride);
                uint32_t yh = (uint32_t)(((hi - vis_lo) + stride - 1) / stride);
                if (yh > h) yh = h;
                _blitter->upload_raw32(src, (int) w, (int) h, (int) stride,
                                       (int) yl, (int) yh);
            }
        }

    } else {
        static std::vector<uint8_t> bgra;
        fb_to_bgra(_machine->framestore(), off, w, h, stride, bpp, bgra);

        _blitter->upload((const uint32_t *) bgra.data(), (int) w, (int) h, (int) (w * 4), 0, (int) h);
    }

    // Kinetic Box 2.1 scaling, in compute_layout() so it can be tested without
    // a screen (tests/view/test_view_layout.cpp): integer mode gives exact
    // pixel multiples with nearest sampling; otherwise fit the window
    // preserving aspect and sample linearly. Centred, black border either way.
    _host_w = w; _host_h = h;
    [self followGuestMode:w height:h];
    const int nw = native_content_points(w, scale), nh = native_content_points(h, scale);
    bool exact = _integerScaling && view_w >= nw && view_h >= nh;
    _layout = exact ? compute_layout(view_w, view_h, nw, nh, true)
                    : compute_layout(view_w, view_h, w, h, false);

    [self updateGuestCursor:pointer_rgba width:have_pointer ? pointer_w : 0
                     height:pointer_h x:pointer_x y:pointer_y];
    _blitter->draw(_layout.off_x, _layout.off_y, _layout.scaled_w, _layout.scaled_h,
                   !exact, raw32, 0, 0, 0, 0);
}

@end

// -----------------------------------------------------------------------------
// ASCII -> RISC OS internal key, so --type can auto-drive the * prompt (e.g.
// "run $.!boot"). Same table as tools/boot.cpp; a shifted entry needs Shift.
// -----------------------------------------------------------------------------
static const uint16_t kTKeyShiftLeft = 0x4C;
static const uint16_t kTKeyReturn    = 0x47;
struct TAsciiKey { uint16_t key; bool shift; };
static bool tascii_to_key(char c, TAsciiKey &out)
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
    case ' ':  out = { 0x5F, false }; return true;
    case '.':  out = { 0x56, false }; return true;
    case '/':  out = { 0x57, false }; return true;
    case '$':  out = { digit[4], true }; return true;
    case '!':  out = { digit[1], true }; return true;
    case '-':  out = { 0x1B, false }; return true;
    default:   return false;
    }
}

// -----------------------------------------------------------------------------
// App delegate: create the window + a status-bar-like title updater.
// -----------------------------------------------------------------------------
// A background-window click should reset the guest on the first press,
// rather than merely activating the window and needing a second click.
@interface ImmediateResetButton : NSButton
@end
@implementation ImmediateResetButton
- (BOOL)acceptsFirstMouse:(NSEvent *)event { (void)event; return YES; }
@end

@interface AppDelegate : NSObject <NSApplicationDelegate, NSToolbarDelegate>
@property (nonatomic, assign) Machine *machine;
@property (nonatomic, assign) EmuThread *emu;
@property (nonatomic, strong) NSWindow *window;
@property (nonatomic, strong) FBView *view;
@property (nonatomic, strong) NSTimer *titleTimer;
@property (nonatomic, strong) NSTimer *typeTimer;
@property (nonatomic, copy) NSString *activeHostFS;
@property (nonatomic, assign) const char *typeStr;   // NUL-terminated, or NULL
@property (nonatomic, assign) size_t typeIdx;
@property (nonatomic, assign) BOOL typeArmed;        // readiness gate passed
@property (nonatomic, assign) NSUInteger typeDelayTicks; // pause between diagnostic commands
@end

@implementation AppDelegate

- (void)applicationDidFinishLaunching:(NSNotification *)n
{
    (void) n;
#ifdef A15_USB
    // Snapshot devices before boot so insertions during startup are arrivals.
    [self pollUSB:NO];
#endif
    // Start at the host monitor mode we published to the HAL; it remains
    // resizable and follows later guest mode changes. Size the window in
    // points so a Retina display still gets one backing pixel per guest pixel.
    uint32_t gw = _machine->read32(kHalPagePhys + HALR_MONITOR_W);
    uint32_t gh = _machine->read32(kHalPagePhys + HALR_MONITOR_H);
    if (gw < 640) gw = 1920;
    if (gh < 480) gh = 1080;
    const double scale = [NSScreen mainScreen].backingScaleFactor ?: 1.0;
    NSRect frame = NSMakeRect(100, 100,
                              native_content_points(gw, scale),
                              native_content_points(gh, scale));
    NSUInteger style = NSWindowStyleMaskTitled | NSWindowStyleMaskClosable |
                       NSWindowStyleMaskResizable | NSWindowStyleMaskMiniaturizable;
    _window = [[NSWindow alloc] initWithContentRect:frame
                                          styleMask:style
                                            backing:NSBackingStoreBuffered
                                              defer:NO];
    _window.title = @"A15Emulate";
    // Under ARC this MUST be NO. A window made with initWithContentRect: has
    // releasedWhenClosed == YES, so closing it releases a window this delegate
    // still holds a strong reference to; the next title-timer tick then touches
    // freed memory and dies in objc_retain. That was the crash on quit.
    _window.releasedWhenClosed = NO;
    // The screen fills the window; the glass strip floats over it, so the
    // content view is a plain container holding both.
    NSView *container = [[NSView alloc] initWithFrame:frame];
    container.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;
    _view = [[FBView alloc] initWithFrame:container.bounds machine:_machine];
    NSString *monitor = [self.activeHostFS stringByAppendingPathComponent:@"!Choices/Boot/PreDesk/Configure/Monitor,feb"];
    NSString *startup = [NSString stringWithContentsOfFile:monitor encoding:NSISOLatin1StringEncoding error:nil];
    _view.retinaDesktop = [startup containsString:@"EX0 EY0"];
    _view.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;
    [container addSubview:_view];
    _window.contentView = container;
    [self buildToolbar];
    _window.acceptsMouseMovedEvents = YES;
    if(getenv("A15_BACKGROUND_TEST")) [_window orderBack:nil];
    else [_window makeKeyAndOrderFront:nil];
    [_window makeFirstResponder:_view];
    // Tracking area so mouseMoved fires even without buttons held.
    NSTrackingArea *ta = [[NSTrackingArea alloc]
        initWithRect:_view.bounds
             options:(NSTrackingActiveInKeyWindow | NSTrackingEnabledDuringMouseDrag | NSTrackingMouseMoved |
                       NSTrackingMouseEnteredAndExited | NSTrackingInVisibleRect)
               owner:_view userInfo:nil];
    [_view addTrackingArea:ta];

    // --type is intentionally opt-in and remains useful for diagnostics. A
    // normal HostFS launch reaches !Boot through FileSwitch's configured
    // filing-system boot option, so no text is injected into the supervisor.
    if (self.typeStr && self.typeStr[0]) {
        self.typeIdx = 0;
        self.typeArmed = NO;
        __weak AppDelegate *weakT = self;
        // One repeating timer with two phases. Phase 1 (typeArmed == NO): wait
        // until the guest has polled its input FIFO enough times that the
        // supervisor prompt is definitely listening - CoreV5TEIn drains the FIFO
        // at 100Hz only once it has initialised, which is right at the end of
        // boot. A fixed delay used to fire before a slow boot reached the prompt,
        // so the command was typed into a machine that was not yet reading and
        // was silently lost. Phase 2: feed one character per tick.
        static const uint64_t kReadyPolls = 250;   // ~2.5s of live input drain
        self.typeTimer = [NSTimer scheduledTimerWithTimeInterval:0.15 repeats:YES block:^(NSTimer *tt){
            AppDelegate *self2 = weakT; if (!self2) { [tt invalidate]; return; }
            if (!self2.typeArmed) {
                if (self2.machine->input_polls() < kReadyPolls) return;   // not ready yet
                self2.typeArmed = YES;   // fall through and start feeding this tick
                fprintf(stderr, "viewer: auto-type armed (input_polls=%llu), feeding \"%s\"\n",
                        (unsigned long long) self2.machine->input_polls(), self2.typeStr);
            }
            if (self2.typeDelayTicks) {
                --self2.typeDelayTicks;
                return;
            }
            const char *str = self2.typeStr;
            size_t i = self2.typeIdx;
            if (i > strlen(str)) {
                [tt invalidate];
                // One-shot: 3s after the command was typed, dump the framestore
                // so the real post-command screen can be inspected without the
                // black-on-black window confusing a screenshot. Gated on env so
                // it costs nothing in normal use.
                const char *dp = getenv("CoreV5TE_DUMP_AFTER_TYPE");
                if (dp) {
                    Machine *mc = self2.machine;
                    std::string path = dp;
                    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(3.0 * NSEC_PER_SEC)),
                                   dispatch_get_main_queue(), ^{
                        uint32_t w = mc->fb_width(), h = mc->fb_height();
                        uint32_t st = mc->fb_stride(), off = mc->fb_offset(), bpp = mc->fb_bpp();
                        if (w == 0 || h == 0) return;
                        std::vector<uint8_t> rgb;
                        fb_to_rgb(mc->framestore(), off, w, h, st, bpp, rgb);
                        FILE *f = fopen(path.c_str(), "wb");
                        if (f) {
                            fprintf(f, "P6\n%u %u\n255\n", w, h);
                            fwrite(rgb.data(), 1, rgb.size(), f);
                            fclose(f);
                            fprintf(stderr, "viewer: dumped post-type framestore to %s\n", path.c_str());
                        }
                    });
                }
                return;
            }
            if (str[i] == '\0') {                       // end: press Return
                self2.machine->hal().push_key(true,  kTKeyReturn);
                self2.machine->hal().push_key(false, kTKeyReturn);
                self2.typeIdx = i + 1;
                self2.typeDelayTicks = 25; // allow DHCP/ShellCLI to finish (~3.75s)
                return;
            }
            if (str[i] == '\n' || str[i] == '\r') {
                // Diagnostic sequences may contain several supervisor
                // commands. Treat a newline as Return, then continue feeding
                // the next command once ShellCLI has returned to its prompt.
                self2.machine->hal().push_key(true,  kTKeyReturn);
                self2.machine->hal().push_key(false, kTKeyReturn);
                self2.typeIdx = i + 1;
                return;
            }
            TAsciiKey ak;
            if (tascii_to_key(str[i], ak)) {
                if (ak.shift) self2.machine->hal().push_key(true, kTKeyShiftLeft);
                self2.machine->hal().push_key(true,  ak.key);
                self2.machine->hal().push_key(false, ak.key);
                if (ak.shift) self2.machine->hal().push_key(false, kTKeyShiftLeft);
            }
            self2.typeIdx = i + 1;
        }];
    }

    // Title updates ~4Hz with live mode info.
    __weak AppDelegate *weak = self;
    _titleTimer = [NSTimer scheduledTimerWithTimeInterval:0.25 repeats:YES block:^(NSTimer *t){
        (void) t;
        AppDelegate *self_ = weak; if (!self_) return;
#ifdef A15_USB
        [self_ pollUSB:NO];
#endif
        Machine *mc = self_.machine;
        NSToolbarItem *resetItem = nil;
        for (NSToolbarItem *item in self_.window.toolbar.items)
            if ([item.itemIdentifier isEqualToString:@"uk.co.riscostech.reset"]) resetItem = item;
        if (self_.emu && !self_.emu->reset_req.load(std::memory_order_acquire))
            resetItem.label = @"Reset";
        if (!self_.emu || self_.emu->reset_req.load(std::memory_order_acquire)) return;
        if (@available(macOS 11.0, *)) {
            NSString *detail = [NSString stringWithFormat:@"%zu MiB RAM   ·   %u × %u",
                                mc->ram_bytes() >> 20, mc->fb_width(), mc->fb_height()];
            if (![self_.window.subtitle isEqualToString:detail]) self_.window.subtitle = detail;
        }
        self_.window.title = @"A15Emulate";
    }];

    [self buildMenuBar];
    if(!getenv("A15_BACKGROUND_TEST")) [NSApp activateIgnoringOtherApps:YES];
}

// Menu bar in the Kinetic Box 2.1 arrangement: an application menu, a Machine
// menu for things that act on the guest, and a View menu for how it is shown.
// Entries the Iyonix machine does not have yet (sound, networking, discs) are
// deliberately absent rather than present and dead.
- (void)buildMenuBar
{
    NSMenu *bar = [[NSMenu alloc] init];

    NSMenuItem *appItem = [[NSMenuItem alloc] init];
    NSMenu *appMenu = [[NSMenu alloc] init];
    [appMenu addItemWithTitle:@"About A15Emulate" action:@selector(orderFrontStandardAboutPanel:) keyEquivalent:@""];
    [appMenu addItem:[NSMenuItem separatorItem]];
    [appMenu addItemWithTitle:@"Hide A15Emulate" action:@selector(hide:) keyEquivalent:@"h"];
    [appMenu addItem:[NSMenuItem separatorItem]];
    [appMenu addItemWithTitle:@"Quit A15Emulate" action:@selector(terminate:) keyEquivalent:@"q"];
    appItem.submenu = appMenu;
    [bar addItem:appItem];

    NSMenuItem *machItem = [[NSMenuItem alloc] init];
    NSMenu *machMenu = [[NSMenu alloc] initWithTitle:@"Machine"];
    NSMenuItem *rs = [machMenu addItemWithTitle:@"Reset" action:@selector(menuReset:) keyEquivalent:@"r"];
    rs.target = self;
#ifdef A15_USB
    [machMenu addItemWithTitle:@"Choose USB Storage…" action:@selector(chooseUSB:) keyEquivalent:@""].target=self;
    [machMenu addItemWithTitle:@"Return USB Devices to Host" action:@selector(releaseUSB:) keyEquivalent:@""].target=self;
#endif
    NSMenuItem *memory = [machMenu addItemWithTitle:@"Memory" action:nil keyEquivalent:@""];
    NSMenu *sizes = [[NSMenu alloc] initWithTitle:@"Memory"];
    NSInteger selected = [[NSUserDefaults standardUserDefaults] integerForKey:@"A15RAMMB"];
    for (NSNumber *amount in @[@1024, @1536, @2048, @3072, @4096]) {
        NSInteger mb = amount.integerValue;
        NSString *title = mb == 4096 ? @"4 GB (3,996 MiB with bundled ROM)" : mb == 3072 ? @"3 GB" : mb == 2048 ? @"2 GB" : (mb == 1536 ? @"1.5 GB" : @"1 GB");
        NSMenuItem *opt = [sizes addItemWithTitle:title action:@selector(selectRAM:) keyEquivalent:@""];
        opt.target = self;
        opt.tag = mb;
        opt.state = (mb == (selected ?: (NSInteger)_machine->board_mb())) ? NSControlStateValueOn : NSControlStateValueOff;
    }
    memory.submenu = sizes;
    [machMenu addItem:[NSMenuItem separatorItem]];
    NSMenuItem *hf = [machMenu addItemWithTitle:@"Choose HostFS Folder\u2026"
                                         action:@selector(menuChooseHostFS:) keyEquivalent:@""];
    hf.target = self;
    NSMenuItem *rh = [machMenu addItemWithTitle:@"Reveal HostFS Folder in Finder"
                                         action:@selector(menuRevealHostFS:) keyEquivalent:@""];
    rh.target = self;
    [machMenu addItem:[NSMenuItem separatorItem]];
    NSMenuItem *po = [machMenu addItemWithTitle:@"Switch Off" action:@selector(menuPowerOff:) keyEquivalent:@""];
    po.target = self;
    machItem.submenu = machMenu;
    [bar addItem:machItem];

    NSMenuItem *viewItem = [[NSMenuItem alloc] init];
    NSMenu *viewMenu = [[NSMenu alloc] initWithTitle:@"View"];
    [viewMenu addItemWithTitle:@"Enter Full Screen" action:@selector(toggleFullScreen:) keyEquivalent:@"f"];
    [viewMenu addItem:[NSMenuItem separatorItem]];
    NSMenuItem *is = [viewMenu addItemWithTitle:@"Integer Scaling"
                                         action:@selector(menuToggleIntegerScaling:) keyEquivalent:@""];
    is.target = self;
    is.state = NSControlStateValueOff;
    [viewMenu addItem:[NSMenuItem separatorItem]];
    NSMenuItem *z1 = [viewMenu addItemWithTitle:@"Actual Size (1x)" action:@selector(menuZoom1:) keyEquivalent:@"1"];
    NSMenuItem *z2 = [viewMenu addItemWithTitle:@"Double Size (2x)" action:@selector(menuZoom2:) keyEquivalent:@"2"];
    z1.target = self; z2.target = self;
    viewItem.submenu = viewMenu;
    [bar addItem:viewItem];

    NSApp.mainMenu = bar;
}

// Controls live in the TITLE BAR, not over the emulated screen: a real
// NSToolbar in the unified style, which macOS 26 renders in Liquid Glass by
// itself. Anything floating inside the display steals pixels from the guest
// and sits in the way of the thing you are actually using.
static NSToolbarItemIdentifier const kResetItem = @"uk.co.riscostech.reset";
static NSToolbarItemIdentifier const kPowerItem = @"uk.co.riscostech.poweroff";

// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
static NSToolbarItemIdentifier const kDiskItem = @"uk.co.riscostech.hostfs";
static NSToolbarItemIdentifier const kFullItem = @"uk.co.riscostech.fullscreen";

- (void)buildToolbar
{
    NSToolbar *tb = [[NSToolbar alloc] initWithIdentifier:@"uk.co.riscostech.iyonixvm.toolbar"];
    tb.delegate = self;
    tb.displayMode = NSToolbarDisplayModeIconAndLabel;
    tb.allowsUserCustomization = NO;
    _window.toolbar = tb;
    if (@available(macOS 11.0, *)) _window.toolbarStyle = NSWindowToolbarStyleUnified;
    _window.titleVisibility = NSWindowTitleVisible;
}

- (NSArray<NSToolbarItemIdentifier> *)toolbarDefaultItemIdentifiers:(NSToolbar *)tb
{
    (void) tb;
    return @[ NSToolbarFlexibleSpaceItemIdentifier, kDiskItem, kFullItem, kResetItem, kPowerItem ];
}
- (NSArray<NSToolbarItemIdentifier> *)toolbarAllowedItemIdentifiers:(NSToolbar *)tb
{
    return [self toolbarDefaultItemIdentifiers:tb];
}

- (NSToolbarItem *)toolbar:(NSToolbar *)tb
     itemForItemIdentifier:(NSToolbarItemIdentifier)ident
 willBeInsertedIntoToolbar:(BOOL)flag
{
    (void) tb; (void) flag;
    NSToolbarItem *item = [[NSToolbarItem alloc] initWithItemIdentifier:ident];
    if ([ident isEqualToString:kDiskItem] || [ident isEqualToString:kFullItem]) {
        BOOL disk = [ident isEqualToString:kDiskItem];
        item.label = disk ? @"HostFS" : @"Full Screen";
        item.paletteLabel = item.label;
        item.toolTip = disk ? @"Reveal the active HostFS folder in Finder" : @"Toggle full screen";
        item.image = [NSImage imageWithSystemSymbolName:(disk ? @"folder" : @"arrow.up.left.and.arrow.down.right")
                             accessibilityDescription:item.label];
        item.target = disk ? (id)self : (id)_window;
        item.action = disk ? @selector(menuRevealHostFS:) : @selector(toggleFullScreen:);
    } else if ([ident isEqualToString:kResetItem]) {
        item.label = @"Reset";
        item.paletteLabel = @"Reset";
        item.toolTip = @"Restart the guest from the reset vector";
        item.image = [NSImage imageWithSystemSymbolName:@"arrow.clockwise"
                                accessibilityDescription:@"Reset"];
        item.target = self;
        item.action = @selector(menuReset:);
        ImmediateResetButton *button = [[ImmediateResetButton alloc]
            initWithFrame:NSMakeRect(0, 0, 44, 32)];
        button.image = item.image;
        button.imagePosition = NSImageOnly;
        button.bezelStyle = NSBezelStyleTexturedRounded;
        button.target = self;
        button.action = @selector(menuReset:);
        button.toolTip = item.toolTip;
        button.accessibilityLabel = @"Reset";
        [button sendActionOn:NSEventMaskLeftMouseDown];
        item.view = button;
    } else if ([ident isEqualToString:kPowerItem]) {
        item.label = @"Switch Off";
        item.paletteLabel = @"Switch Off";
        item.toolTip = @"Stop the machine and close the emulator";
        item.image = [NSImage imageWithSystemSymbolName:@"power"
                                accessibilityDescription:@"Switch Off"];
        item.target = self;
        item.action = @selector(menuPowerOff:);
    }
    return item;
}

- (void)menuReset:(id)sender
{
    (void) sender;
    // Ask the emulator thread to reset itself at a block boundary. Doing it
    // here would rewrite the CPU state under a running JIT block, which is
    // what froze the machine.
    if (_emu) {
        for (NSToolbarItem *item in _window.toolbar.items)
            if ([item.itemIdentifier isEqualToString:kResetItem]) item.label = @"Restarting…";
        _window.title = @"A15Emulate — Restarting RISC OS…";
        [_window displayIfNeeded];
        _emu->request_reset();
    }
    // Typing is aimed at the boot that just went away; do not replay it into
    // the new one part-way through.
    [_typeTimer invalidate]; _typeTimer = nil;
    [_window makeFirstResponder:_view];
}

// Switching off is the machine stopping, not the window closing, so halt the
// guest first and only then let the app go. terminate: runs
// applicationWillTerminate:, which stops the timers in order.
- (void)menuPowerOff:(id)sender
{
    (void) sender;
    [NSApp terminate:nil];
}

// The HostFS root is the guest's $ - the RISC OS applications and !Boot. It is
// seeded into Application Support on first launch. A user can select a different
// bootable folder and the choice is remembered in NSUserDefaults. Changing it takes
// effect on the next launch: HostFS3 selects the filing system during module
// init, so swapping the root under a running guest is not safe.
#ifdef A15_USB
- (void)pollUSB:(BOOL)manual {
    bool offered=false;
    if(manual)a15usb::bridge().reconsiderStorage();
        a15usb::bridge().tick([&](const char *label){
            [NSApp activateIgnoringOtherApps:YES];
            NSAlert *dialog=[NSAlert new];
            dialog.messageText=@"Where should this USB device connect?";
            dialog.informativeText=[NSString stringWithFormat:@"%s\nChoose Host to keep using it in macOS. A15 will unmount an eligible removable USB drive and ask macOS for exclusive access. Save your work first.",label];
            [dialog addButtonWithTitle:@"Host"];
            [dialog addButtonWithTitle:@"A15"];
            offered=true;
            return [dialog runModal]==NSAlertSecondButtonReturn;
        },[&](const char *why){
            [NSApp activateIgnoringOtherApps:YES];
            NSAlert *dialog=[NSAlert new];
            offered=true;
            dialog.messageText=@"USB device unavailable to A15";
            dialog.informativeText=[NSString stringWithFormat:@"Close files on the drive and allow USB access when macOS asks. Only single-interface removable USB mass storage can be taken from a Mac driver. (%s)",why];
            [dialog runModal];
        });
    if(manual&&!offered){
        NSAlert *dialog=[NSAlert new];
        dialog.messageText=@"No available USB storage detected";
        dialog.informativeText=@"Check the connection and try again. Drives already connected to A15 are excluded.";
        [dialog runModal];
    }
}
- (void)chooseUSB:(id)sender {
    (void)sender;
    [self pollUSB:YES];
}
- (void)releaseUSB:(id)sender {
    (void)sender;
    a15usb::bridge().release();
}
#endif
- (void)selectRAM:(NSMenuItem *)choice
{
    [[NSUserDefaults standardUserDefaults] setInteger:choice.tag forKey:@"A15RAMMB"];
    for (NSMenuItem *item in choice.menu.itemArray)
        item.state = item == choice ? NSControlStateValueOn : NSControlStateValueOff;
    if ((NSInteger)_machine->board_mb() == choice.tag) return;
    NSAlert *notice = [NSAlert new];
    notice.messageText = [NSString stringWithFormat:@"%@ selected", choice.title];
    notice.informativeText = @"Quit and reopen A15Emulate to change the guest memory size. Reset keeps the current allocation.";
    [notice beginSheetModalForWindow:_window completionHandler:nil];
}

- (void)menuChooseHostFS:(id)sender
{
    NSOpenPanel *panel = [NSOpenPanel openPanel];
    panel.canChooseDirectories = YES;
    panel.canChooseFiles = NO;
    panel.allowsMultipleSelection = NO;
    panel.prompt = @"Use Folder";
    panel.message = @"Choose the folder to serve to RISC OS as $ (HostFS).";
    if ([panel runModal] != NSModalResponseOK || !panel.URLs.count) return;

    NSString *chosen = panel.URLs.firstObject.path;
    if (!bootable_hostfs(chosen)) {
        NSAlert *a = [[NSAlert alloc] init];
        a.messageText = @"This folder has no RISC OS boot system";
        a.informativeText = @"Choose a HostFS folder containing !Boot and its !Run file.";
        [a runModal];
        return;
    }
    [[NSUserDefaults standardUserDefaults] setObject:chosen forKey:@"HostFSPath"];

    NSAlert *a = [[NSAlert alloc] init];
    a.messageText = @"HostFS folder saved";
    a.informativeText = [NSString stringWithFormat:
        @"%@\n\nRestart A15Emulate for this to take effect.", chosen];
    [a addButtonWithTitle:@"OK"];
    [a runModal];
}

- (void)menuRevealHostFS:(id)sender
{
    NSString *p = self.activeHostFS;
    if (!p.length || ![[NSFileManager defaultManager] fileExistsAtPath:p]) {
        NSAlert *a = [[NSAlert alloc] init];
        a.messageText = @"No HostFS folder is set";
        a.informativeText = @"Use Machine \u25b8 Choose HostFS Folder\u2026 first.";
        [a runModal];
        return;
    }
    [[NSWorkspace sharedWorkspace] selectFile:p inFileViewerRootedAtPath:@""];
}

- (void)menuToggleIntegerScaling:(id)sender
{
    NSMenuItem *item = (NSMenuItem *) sender;
    BOOL on = !_view.integerScaling;
    _view.integerScaling = on;
    item.state = on ? NSControlStateValueOn : NSControlStateValueOff;
}

- (void)setWindowScale:(int)mult
{
    uint32_t w = _machine->fb_width(), h = _machine->fb_height();
    if (w == 0 || h == 0) return;
    NSScreen *screen = _window.screen ?: NSScreen.mainScreen;
    CGFloat backing = screen.backingScaleFactor;
    if (!(backing > 0.0)) backing = 1.0;
    [_window setContentSize:NSMakeSize(native_content_points(w * (uint32_t) mult, backing),
                                       native_content_points(h * (uint32_t) mult, backing))];
}
- (void)menuZoom1:(id)sender { (void) sender; [self setWindowScale:1]; }
- (void)menuZoom2:(id)sender { (void) sender; [self setWindowScale:2]; }

- (BOOL)applicationShouldTerminateAfterLastWindowClosed:(NSApplication *)a { (void)a; return YES; }

// Tear down in a defined order: stop the timers BEFORE anything they touch can
// go away, then stop the emulator thread so it is not still running the guest
// while AppKit unwinds. Without this the timers keep firing through teardown.
- (void)applicationWillTerminate:(NSNotification *)n
{
    (void) n;
    [_titleTimer invalidate]; _titleTimer = nil;
    [_typeTimer invalidate];  _typeTimer = nil;
    [_view stopRefresh];
    if (_emu) _emu->stop();
    // Write CMOS back before the process goes away, or everything the user
    // configured this session is lost.
    if (_machine && _machine->hal().nvram_save())
        fprintf(stderr, "viewer: CMOS saved\n");
}

@end

// -----------------------------------------------------------------------------
// main
// -----------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// Resource resolution
//
// A double-clicked .app runs with the working directory set to "/", so every
// relative path the development build relies on ("RomSet/coreV7.rom") resolves
// to nothing. Look inside the bundle first, then fall back to the project tree
// so `./build/viewer` keeps working unchanged during development.
// ---------------------------------------------------------------------------
static bool path_exists(NSString *p)
{
    return p.length && [[NSFileManager defaultManager] fileExistsAtPath:p];
}

// Directory the project tree lives in, derived from the executable location.
// build/viewer  -> <project>;  A15Emulate.app/Contents/MacOS/A15Emulate -> <project>
// when the .app still sits inside dist/ (a development build).
static NSString *project_dir(void)
{
    NSString *exe = [[NSBundle mainBundle] executablePath];
    if (!exe.length) return nil;
    NSString *d = [exe stringByDeletingLastPathComponent];
    // Deep enough to climb out of dist/A15Emulate.app/Contents/MacOS and still
    // reach the project root that holds RomSet/ and hostroot/.
    for (int up = 0; up < 6 && d.length > 1; up++) {
        if (path_exists([d stringByAppendingPathComponent:@"RomSet"])) return d;
        d = [d stringByDeletingLastPathComponent];
    }
    return nil;
}

// The ROM: bundled copy first, then the project tree.
static std::string default_rom_path(void)
{
    NSString *inBundle = [[NSBundle mainBundle] pathForResource:@"riscos" ofType:@"rom"];
    if (path_exists(inBundle)) return inBundle.UTF8String;
    NSString *proj = project_dir();
    if (proj) {
        NSString *p = [proj stringByAppendingPathComponent:@"RomSet/RO5-Titanium-5.31-CoreV5-4G.rom"];
        if (path_exists(p)) return p.UTF8String;
    }
    return "";
}

// Application Support/A15Emulate, created on demand. Everything writable lives
// here: the .app itself must be treated as read-only.
static NSString *app_support_dir(void)
{
    NSArray<NSString *> *dirs = NSSearchPathForDirectoriesInDomains(
        NSApplicationSupportDirectory, NSUserDomainMask, YES);
    if (!dirs.count) return nil;
    NSString *dir = [dirs[0] stringByAppendingPathComponent:@"A15Emulate"];
    [[NSFileManager defaultManager] createDirectoryAtPath:dir
                             withIntermediateDirectories:YES attributes:nil error:nil];
    return dir;
}

// A saved directory alone is insufficient: an empty HostFS leaves the guest
// without a desktop. Accept only a directory with the normal boot entry point.
static bool bootable_hostfs(NSString *path)
{
    BOOL directory = NO;
    NSFileManager *fm = [NSFileManager defaultManager];
    if (!path.length || ![fm fileExistsAtPath:path isDirectory:&directory] || !directory)
        return false;
    for (NSString *leaf in @[@"!Run,feb", @"!Run"]) {
        NSString *entry = [[path stringByAppendingPathComponent:@"!Boot"]
            stringByAppendingPathComponent:leaf];
        BOOL isDir = NO;
        if ([fm fileExistsAtPath:entry isDirectory:&isDir] && !isDir &&
            [fm isReadableFileAtPath:entry]) return true;
    }
    return false;
}

// Copy the bundled seed once, into writable machine data. Complete the copy
// before changing the destination; preserve an incomplete previous installation
// under a unique name so a failed setup never erases the user's files.
static std::string default_hostfs_path(void)
{
    NSUserDefaults *prefs = [NSUserDefaults standardUserDefaults];
    NSString *saved = [prefs stringForKey:@"HostFSPath"];
    if (bootable_hostfs(saved)) return saved.UTF8String;
    if (saved.length)
        fprintf(stderr, "viewer: saved HostFS has no !Boot, selecting default: %s\n",
                saved.UTF8String);
    NSString *support = app_support_dir();
    NSString *destination = [support stringByAppendingPathComponent:@"HostFS"];
    if (bootable_hostfs(destination)) {
        [prefs setObject:destination forKey:@"HostFSPath"];
        return destination.UTF8String;
    }
    NSString *seed = [[[NSBundle mainBundle] resourcePath]
        stringByAppendingPathComponent:@"HostFS-Default"];
    if (support && bootable_hostfs(seed)) {
        NSFileManager *fm = [NSFileManager defaultManager];
        NSString *suffix = [NSUUID UUID].UUIDString;
        NSString *temporary = [support stringByAppendingPathComponent:
            [@"HostFS-installing-" stringByAppendingString:suffix]];
        NSError *error = nil;
        fprintf(stderr, "viewer: installing default RO5 HostFS in %s\n", destination.UTF8String);
        if (![fm copyItemAtPath:seed toPath:temporary error:&error]) {
            fprintf(stderr, "viewer: HostFS copy failed: %s\n", error.localizedDescription.UTF8String);
            return "";
        }
        NSString *previous = nil;
        if (path_exists(destination)) {
            previous = [support stringByAppendingPathComponent:
                [@"HostFS-before-setup-" stringByAppendingString:suffix]];
            if (![fm moveItemAtPath:destination toPath:previous error:&error]) {
                fprintf(stderr, "viewer: cannot preserve previous HostFS: %s\n",
                        error.localizedDescription.UTF8String);
                return "";
            }
        }
        if (![fm moveItemAtPath:temporary toPath:destination error:&error]) {
            fprintf(stderr, "viewer: HostFS install failed: %s\n", error.localizedDescription.UTF8String);
            if (previous) [fm moveItemAtPath:previous toPath:destination error:nil];
            return "";
        }
        [prefs setObject:destination forKey:@"HostFSPath"];
        return destination.UTF8String;
    }
    // Development binaries can use the staged seed without a bundle.
    NSString *project = project_dir();
    for (NSString *relative in @[@"build/default-hostfs", @"hostroot"]) {
        NSString *path = [project stringByAppendingPathComponent:relative];
        if (bootable_hostfs(path)) return path.UTF8String;
    }
    return "";
}

// The NVRAM file is the persistent state that identifies one machine. Hash
// its containing directory rather than the application or build path, so the
// network identity survives rebuilds and differs for separate machine data.
static std::string containing_directory(const std::string &path)
{
    size_t slash = path.find_last_of('/');
    if (slash == std::string::npos) return ".";
    return path.substr(0, slash + 1);
}

int main(int argc, const char **argv)
{
    setvbuf(stderr, nullptr, _IONBF, 0);
    setvbuf(stdout, nullptr, _IONBF, 0);
    // The supplied Iris application uses the A15 plane and VideoToolbox.
    // Keep explicit environment overrides for diagnostic runs.
    setenv("A15_METAL_VIDEO", "1", 0);
    setenv("A15_IRIS_VIDEO", "1", 0);
    // The Basic disc starts ev0 with the NAT subnet and gateway.
    if (!getenv("IYONIXVM_NETWORK")) setenv("IYONIXVM_NETWORK", "nat", 1);
    // ARMv7 is the supported machine path. Keep the no-argument launch on the
    // same ROM/CPU pair as the shipped app, rather than silently booting the
    // legacy Tungsten ARMv5 image.
    std::string rom;            // resolved below if not given
    std::string hostfs_root;    // resolved below if not given
    std::string type_str;   // --type: explicit diagnostic text at the * prompt
    std::string nvram_path; // --nvram: persistent CMOS
    std::string network_mode = getenv("IYONIXVM_NETWORK") ? getenv("IYONIXVM_NETWORK") : "nat";
    // Larger configurations require the bank-aware HAL. Retain saved settings.
    NSInteger savedRAM = [[NSUserDefaults standardUserDefaults] integerForKey:@"A15RAMMB"];
    size_t ram_mb = (savedRAM == 1024 || savedRAM == 1536 || savedRAM == 2048 ||
                     savedRAM == 3072 || savedRAM == 4096) ? savedRAM :
                    ([NSProcessInfo processInfo].physicalMemory >= (16ull << 30) ? 4096 : 2048);
    bool explicit_ram = false;
    bool use_jit = true;
    bool cpu_v7  = true;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--rom") && i + 1 < argc)      rom = argv[++i];
        else if (!strcmp(argv[i], "--ram")) {
            char *end = nullptr;
            long value = i+1 < argc ? strtol(argv[++i], &end, 10) : 0;
            if (!end || *end || value < 1 || (value > 2048 && value != 3072 && value != 4096)) {
                fprintf(stderr, "A15Emulate: --ram requires 1 to 2048, 3072 or 4096 MiB\n");
                return 2;
            }
            ram_mb = size_t(value);
            explicit_ram = true;
        }
        else if (!strcmp(argv[i], "--hostfs") && i + 1 < argc) hostfs_root = argv[++i];
        else if (!strcmp(argv[i], "--type") && i + 1 < argc) type_str = argv[++i];
        else if (!strcmp(argv[i], "--nvram") && i + 1 < argc) nvram_path = argv[++i];
        else if (!strcmp(argv[i], "--network") && i + 1 < argc) network_mode = argv[++i];
        else if (!strcmp(argv[i], "--jit"))                 use_jit = true;
        else if (!strcmp(argv[i], "--cpu") && i + 1 < argc) cpu_v7 = !strcmp(argv[++i], "v7");
        else { fprintf(stderr, "viewer: unknown arg '%s'\n", argv[i]); return 2; }
    }

    if (network_mode != "auto" && network_mode != "bridge" && network_mode != "nat") {
        fprintf(stderr, "viewer: --network must be auto, bridge, or nat\n");
        return 2;
    }
    setenv("IYONIXVM_NETWORK", network_mode.c_str(), 1);

    // CMOS/NVRAM. Without this every launch starts with a blank CMOS and
    // nothing the user configures - screen mode, filer options, anything that
    // lives in CMOS - survives a restart. Default to Application Support so it
    // persists however the app is started; the headless harness takes --nvram
    // and so do we.
    const bool use_default_nvram = nvram_path.empty();
    if (use_default_nvram) {
        NSArray<NSString *> *dirs = NSSearchPathForDirectoriesInDomains(
            NSApplicationSupportDirectory, NSUserDomainMask, YES);
        if (dirs.count) {
            NSString *dir = [dirs[0] stringByAppendingPathComponent:@"A15Emulate"];
            [[NSFileManager defaultManager] createDirectoryAtPath:dir
                                     withIntermediateDirectories:YES
                                                      attributes:nil error:nil];
            nvram_path = [[dir stringByAppendingPathComponent:@"nvram.bin"] UTF8String];
        }
    }
    if (use_default_nvram && !nvram_path.empty() &&
        !path_exists([NSString stringWithUTF8String:nvram_path.c_str()])) {
        NSString *seed = [[NSBundle mainBundle] pathForResource:@"coreV7-default-cmos" ofType:@"bin"];
        if (!seed) seed = [project_dir() stringByAppendingPathComponent:@"RomSet/coreV7-default-cmos.bin"];
        NSError *error = nil;
        if (!path_exists(seed) || ![[NSFileManager defaultManager]
            copyItemAtPath:seed toPath:[NSString stringWithUTF8String:nvram_path.c_str()] error:&error]) {
            fprintf(stderr, "viewer: cannot install default CMOS: %s\n",
                    error ? error.localizedDescription.UTF8String : "template missing");
            return 2;
        }
    }

    // Fill in anything not supplied on the command line. Doing it here rather
    // than in the initialisers keeps an explicit --rom/--hostfs authoritative.
    if (!rom.empty() && !explicit_ram && ram_mb > 2048) ram_mb = 2048;
    if (rom.empty())         rom         = default_rom_path();
    if (hostfs_root.empty()) hostfs_root = default_hostfs_path();
    if (hostfs_root.empty()) {
        fprintf(stderr, "viewer: no bootable HostFS installation is available\n");
        @autoreleasepool {
            [NSApplication sharedApplication];
            NSAlert *alert = [[NSAlert alloc] init];
            alert.messageText = @"RISC OS boot system could not be installed";
            alert.informativeText = @"The default !Boot system is missing or could not be copied. "
                @"Check available disk space and use a complete A15Emulate installation.";
            [alert runModal];
        }
        return 2;
    }

    static Machine mc(ram_mb << 20);
    mc.nic().set_machine_identity(!nvram_path.empty()
        ? containing_directory(nvram_path) : hostfs_root);
    if (rom.empty() || !mc.load_rom(rom)) {
        // A Finder launch has no terminal, so a bare fprintf would look like
        // the app failing to start for no reason. Say what is missing.
        fprintf(stderr, "viewer: cannot read ROM '%s'\n", rom.c_str());
        @autoreleasepool {
            [NSApplication sharedApplication];
            NSAlert *a = [[NSAlert alloc] init];
            a.messageText = @"A15Emulate cannot find its ROM";
            a.informativeText = rom.empty()
                ? @"No RISC OS 5 ROM was found in the application bundle or the "
                   "project tree.\n\nRebuild the app with tools/build-app.sh, or "
                   "pass --rom <path> on the command line."
                : [NSString stringWithFormat:@"Could not read:\n%s", rom.c_str()];
            a.alertStyle = NSAlertStyleCritical;
            [a runModal];
        }
        return 2;
    }
    publish_host_monitor(mc);
    fprintf(stderr, "viewer: ROM %s, %zu MB DRAM, jit=%d\n", rom.c_str(), mc.ram_bytes() >> 20, (int) use_jit);

    if (!nvram_path.empty()) {
        bool had = mc.hal().nvram_load(nvram_path);
        fprintf(stderr, "viewer: CMOS %s (%s)\n", nvram_path.c_str(),
                had ? "loaded" : "new - will be created on exit");
    }

    static EmuThread emu;
    if (!hostfs_root.empty()) {
        emu.hostfs.set_root(hostfs_root);
        fprintf(stderr, "viewer: HostFS3 serving %s\n", hostfs_root.c_str());
        // The ROM's HostFS3 module selects the filing system during module
        // initialisation and now answers FSEntry_Func 27 with *Opt 4,2. That
        // is the real RISC OS boot path: FileSwitch runs !Boot itself. Do not
        // fake autoboot by injecting text into the supervisor CLI; doing so
        // races ShellCLI and leaves the machine in a post-boot prompt.
    }
    emu.arch_v7 = cpu_v7;
    emu.start(mc, use_jit);

    @autoreleasepool {
        NSApplication *app = [NSApplication sharedApplication];
        [app setActivationPolicy:NSApplicationActivationPolicyRegular];
        // NSApplication.delegate is a WEAK property, so it does not keep the
        // delegate alive. Hold it in a static: if it were only owned by this
        // scope, the timers it schedules could outlive it.
        static AppDelegate *d = [AppDelegate new];
        d.machine = &mc;
        d.emu = &emu;
        d.activeHostFS = [NSString stringWithUTF8String:hostfs_root.c_str()];
        d.typeStr = type_str.empty() ? NULL : strdup(type_str.c_str());
        app.delegate = d;
        [app run];
    }

    emu.stop();
    return 0;
}
