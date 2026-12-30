// SPDX-License-Identifier: CDDL-1.0
// Copyright (c) 2026 Martin Eastwood
// Part of IyonixVM. See LICENSE and PROVENANCE.md for provenance rules.
//
// Host-side OS_SpriteOp PutSpriteScaled / PutSpriteTransformed and
// JPEG_PlotScaled. Rewritten against ARM + Machine (the Kinetic C versions
// targeted a different CPU API and assumed VDU workspace at physical 0x1000,
// which is SoftLoad-only).
//
// Unsupported sprite formats, actions, palettes, printing and redirected
// output retain the guest SpriteExtend implementation.

#include "plot_accel.h"
#include "../host_bands.h"
#include "draw_gpu.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <limits>

#include "../arm/arm.h"
#include "../../machine/machine.h"

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_NO_STDIO
#define STBI_NO_THREAD_LOCALS
#define STBI_ASSERT(x) ((void) 0)
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-parameter"
#endif
#include "stb_image.h"
#if defined(__clang__)
#pragma clang diagnostic pop
#endif

namespace corev5te {

struct DrawClaim {uint32_t handler,workspace;bool rom;};
struct DrawState {
    std::vector<DrawClaim> claims;
    bool unknown_claims=false;
    std::shared_ptr<void> gpu;
    bool tried_frame=false;
    void bind_frame(Machine &mc) {
#ifdef __APPLE__
        if(!tried_frame) {
            tried_frame=true;
            draw_gpu_bind_frame(gpu,mc.graphics_frame_owner(),Machine::kFbSize);
        }
#else
        (void)mc;
#endif
    }
    std::vector<DrawGpuEdge> edges;
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    struct {
        unsigned bytes=0;
        uint8_t data[1024];
        int32_t matrix[6],x,y;
        uint32_t xeig,yeig;
        int64_t limit;
        bool stroke;
    } contour;
};
static DrawState &draw_state(Machine &mc) {
    auto &opaque=mc.graphics_accel_state();
    if(!opaque) {
        opaque=std::make_shared<DrawState>();
        auto *state=static_cast<DrawState*>(opaque.get());
        mc.set_graphics_flusher([state](uint8_t *frame) {draw_gpu_flush(state->gpu,frame);});
    }
    return *static_cast<DrawState*>(opaque.get());
}
uint64_t plot_accel_gpu_images(Machine &mc) {
    const auto &opaque=mc.graphics_accel_state();
    return opaque?image_gpu_submissions(static_cast<DrawState*>(opaque.get())->gpu):0;
}
uint64_t draw_accel_gpu_batches(Machine &mc) {
    mc.sync_graphics();
    const auto &opaque=mc.graphics_accel_state();
    return opaque?draw_gpu_batches(static_cast<DrawState*>(opaque.get())->gpu):0;
}
uint64_t draw_accel_gpu_submissions(Machine &mc) {
    mc.sync_graphics();
    const auto &opaque=mc.graphics_accel_state();
    return opaque?draw_gpu_submissions(static_cast<DrawState*>(opaque.get())->gpu):0;
}
static void observe_draw_vector(uint32_t number,ARM &cpu,Machine &mc) {
    if((number!=0x1f && number!=0x20) || cpu.reg(0)!=0x20)return;
    auto &state=draw_state(mc);
    const uint32_t handler=cpu.reg(1),workspace=cpu.reg(2);
    auto &claims=state.claims;
    claims.erase(std::remove_if(claims.begin(),claims.end(),[=](auto &c) {
        return c.handler==handler && c.workspace==workspace;
    }),claims.end());
    if(number==0x1f) {
        if(claims.size()>=64) {state.unknown_claims=true;return;}
        uint32_t pa=0;
        const bool rom=!mc.softload_boot() && cpu.try_phys(handler,pa) &&
            (pa<mc.rom_bytes() || (pa>=Machine::kRomAlias && uint64_t(pa)-Machine::kRomAlias<mc.rom_bytes()));
        claims.push_back({handler,workspace,rom});
        if(getenv("CoreV5TE_DRAW_TRACE"))fprintf(stderr,"draw-vector: handler=%08x pa=%08x workspace=%08x rom=%d count=%zu\n",handler,pa,workspace,rom,claims.size());
    }
}

static constexpr uint32_t kOsSpriteOp     = 0x2Eu;
static constexpr uint32_t kJpegSwiBase    = 0x49980u;
static constexpr uint32_t kPutScaled      = 0x34u;
static constexpr uint32_t kPutTransformed = 0x38u;
static constexpr uint32_t kSpritePtr      = 0x200u;
static constexpr uint32_t kSpriteUserArea = 0x100u;
static constexpr uint32_t kSprType32      = 6;
static constexpr uint32_t kSprTypeRo5     = 15;
static constexpr uint32_t kSprHdrSize     = 0x2Cu;

// RISC OS 5 32-bit VDU driver workspace: same 0x1000 offset from ZeroPage as
// the 26-bit layout. HiProcVecs (Tungsten) relocates the first 16K of
// ZeroPage to 0xFFFF0000, so the live block is at 0xFFFF1000. SoftLoad still
// uses 0x1000. CoreV5TE_VDUWS overrides both for tests.
static constexpr uint32_t kVdwsGwl        = 0x050;
static constexpr uint32_t kVdwsGwb        = 0x054;
static constexpr uint32_t kVdwsGwr        = 0x058;
static constexpr uint32_t kVdwsGwt        = 0x05C;
static constexpr uint32_t kVdwsXWind      = 0x080;
static constexpr uint32_t kVdwsYWind      = 0x084;
static constexpr uint32_t kVdwsLineLen    = 0x088;
static constexpr uint32_t kVdwsXEig       = 0x098;
static constexpr uint32_t kVdwsYEig       = 0x09C;
static constexpr uint32_t kVdwsScreen     = 0x0C0;
static constexpr uint32_t kVdwsOrgX       = 0x0F0;
static constexpr uint32_t kVdwsOrgY       = 0x0F4;

static int g_declines = 0;
static int g_printing = 0;

static bool disabled(const char *env)
{
    return getenv(env) != nullptr;
}

#define DECLINE(why) do {                                                      \
    if (g_declines < 24) {                                                     \
        g_declines++;                                                          \
        fprintf(stderr, "plot_accel: declined (%s)\n", why);                   \
    }                                                                          \
    return false;                                                              \
} while (0)

static bool copy_guest(ARM &cpu, uint32_t va, uint8_t *dst, uint32_t len)
{
    for (uint32_t i = 0; i < len; ) {
        uint32_t pa = 0;
        if (!cpu.try_phys(va + i, pa)) return false;
        // Tiny MMU pages may be non-contiguous at each 1 KiB boundary.
        uint32_t n = 0x400u - (pa & 0x3FFu);
        if (n > len - i) n = len - i;
        if (const uint8_t *hp = cpu.bus().host_ptr(pa)) {
            memcpy(dst + i, hp, n);
        } else {
            for (uint32_t j = 0; j < n; j++) {
                uint8_t b = 0;
                if (!cpu.try_ld8(va + i + j, b)) return false;
                dst[i + j] = b;
            }
        }
        i += n;
    }
    return true;
}

// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// Map the complete source first. Framebuffer aliases, devices and holes
// retain the original snapshot path. Never partially paint on a failed map.
static bool copy_page_rows(ARM &cpu,Machine &mc,uint32_t va,uint32_t pitch,
                           uint32_t offset,uint32_t stride,uint32_t bytes,uint32_t rows)
{
    if(bytes>stride || !rows || uint64_t(offset)+uint64_t(rows-1)*stride+bytes>Machine::kFbSize)
        return false;
    struct Piece {const uint8_t *src;uint32_t dst,len;};
    std::vector<Piece> pieces;
    pieces.reserve(rows);
    for(uint32_t y=0;y<rows;++y){
        uint32_t from=va+y*pitch;
        for(uint32_t x=0;x<bytes;){
            uint32_t pa;
            if(!cpu.try_phys(from+x,pa))return false;
            auto len=std::min(bytes-x,1024u-(pa&1023u));
            auto ptr=mc.host_ram_span(pa,len);
            if(!ptr)return false;
            auto dst=y*stride+x;
            if(x && !pieces.empty() && pieces.back().dst+pieces.back().len==dst &&
               pieces.back().src+pieces.back().len==ptr)
                pieces.back().len+=len;
            else pieces.push_back({ptr,dst,len});
            x+=len;
        }
    }
    std::lock_guard<std::recursive_mutex> guard(mc.graphics_mutex());
    mc.sync_graphics();
    auto out=mc.graphics_frame_data()+offset;
    corev5te::host_bands(pieces.size(),size_t(bytes)*rows,[&](size_t,size_t lo,size_t hi){
        for(size_t i=lo;i<hi;++i){
            const auto &p=pieces[i];
            memcpy(out+p.dst,p.src,p.len);
        }
    });
    mc.jit_mark_fb_write(Machine::kFbBase+offset,(rows-1)*stride+bytes);
    return true;
}

static void store_px(Machine &mc, uint32_t phys, uint32_t px)
{
    if (uint8_t *p = mc.host_ptr_mut(phys))
        memcpy(p, &px, 4);
}

static uint32_t alpha_blend(uint32_t src, uint32_t dst, uint32_t mask)
{
    const uint32_t a = mask + ((mask & 0x80u) ? 1u : 0u);
    const uint32_t ia = 256u - a;
    const uint32_t r = (((src        & 0xffu) * a) >> 8) + (((dst        & 0xffu) * ia) >> 8);
    const uint32_t g = ((((src >>  8) & 0xffu) * a) >> 8) + ((((dst >>  8) & 0xffu) * ia) >> 8);
    const uint32_t b = ((((src >> 16) & 0xffu) * a) >> 8) + ((((dst >> 16) & 0xffu) * ia) >> 8);
    return 0xff000000u | (b << 16) | (g << 8) | r;
}

static int sprite_type(uint32_t mode)
{
    const uint32_t top = (mode >> 27) & 0xfu;
    if (top == 0) return -1;
    if (top == kSprTypeRo5) return (int) ((mode >> 20) & 0x7fu);
    return (int) top;
}

// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// Share one address translation while reading fields within a single
// contiguous RAM slice. Never keep a pointer across SWIs. For ROM, I/O
// and split mappings retain the ordinary guest reads, in the same order.
class PlotReader {
    ARM &cpu;
    const uint32_t base;
    const uint8_t *ram = nullptr;
public:
    PlotReader(ARM &arm, uint32_t va, uint32_t bytes) : cpu(arm), base(va) {
        const uint32_t slice = cpu.direct_slice_bytes();
        uint32_t pa;
        if (bytes <= slice - (va & (slice - 1)) && cpu.try_phys(va, pa))
            ram = cpu.bus().host_ram_span(pa, bytes);
    }
    bool word(uint32_t off, uint32_t &value) const {
        if (!ram) return cpu.try_ld32(base + off, value);
        memcpy(&value, ram + off, sizeof(value));
        return true;
    }
    bool byte(uint32_t off, uint8_t &value) const {
        if (!ram) return cpu.try_ld8(base + off, value);
        value = ram[off];
        return true;
    }
};

static uint32_t find_sprite(ARM &cpu, uint32_t area, uint32_t name_ptr)
{
    char want[16] = {};
    for (int i = 0; i < 12; i++) {
        uint8_t c = 0;
        if (!cpu.try_ld8(name_ptr + (uint32_t) i, c) || c < 32) break;
        want[i] = (char) c;
    }
    if (want[0] == 0) return 0;
    uint32_t count = 0, first = 0;
    if (!cpu.try_ld32(area + 4, count) || !cpu.try_ld32(area + 8, first)) return 0;
    uint32_t sp = area + first;
    for (uint32_t i = 0; i < count && i < 1024; i++) {
        char have[16] = {};
        for (int j = 0; j < 12; j++) {
            uint8_t c = 0;
            if (!cpu.try_ld8(sp + 4 + (uint32_t) j, c)) return 0;
            have[j] = (c < 32) ? 0 : (char) c;
        }
        bool match = true;
        for (int j = 0; j < 16; j++) {
            char a = want[j], b = have[j];
            if (a >= 'A' && a <= 'Z') a = (char) (a + 32);
            if (b >= 'A' && b <= 'Z') b = (char) (b + 32);
            if (a != b) { match = false; break; }
            if (a == 0) break;
        }
        if (match) return sp;
        uint32_t next = 0;
        if (!cpu.try_ld32(sp, next) || next == 0 || next > 0x08000000u) break;
        sp += next;
    }
    return 0;
}

static uint32_t locate_sprite(ARM &cpu, uint32_t r0, uint32_t area, uint32_t id)
{
    if (r0 & kSpritePtr) return id;
    if (r0 & kSpriteUserArea) return find_sprite(cpu, area, id);
    return 0;
}

struct Vdu {
    uint32_t base=0;
    uint32_t stride = 0, screen_phys = 0, fb_off = 0;
    uint32_t xeig = 0, yeig = 0;
    int32_t gwl = 0, gwb = 0, gwr = 0, gwt = 0, orgx = 0, orgy = 0;
    uint32_t width = 0, height = 0;
};

static bool vdu_at(ARM &cpu, Machine &mc, uint32_t base, Vdu &v)
{
    uint32_t xw = 0, yw = 0, ll = 0, xe = 0, ye = 0, ss = 0;
    uint32_t gwl = 0, gwb = 0, gwr = 0, gwt = 0, ox = 0, oy = 0;
    const PlotReader ws(cpu, base, kVdwsOrgY + 4);
    if (!ws.word(kVdwsXWind, xw) ||
        !ws.word(kVdwsYWind, yw) ||
        !ws.word(kVdwsLineLen, ll) ||
        !ws.word(kVdwsXEig, xe) ||
        !ws.word(kVdwsYEig, ye) ||
        !ws.word(kVdwsScreen, ss) ||
        !ws.word(kVdwsGwl, gwl) ||
        !ws.word(kVdwsGwb, gwb) ||
        !ws.word(kVdwsGwr, gwr) ||
        !ws.word(kVdwsGwt, gwt) ||
        !ws.word(kVdwsOrgX, ox) ||
        !ws.word(kVdwsOrgY, oy))
        return false;
    if (xw != mc.fb_width() - 1 || yw != mc.fb_height() - 1 || ll != mc.fb_stride())
        return false;
    if (xe > 3 || ye > 3) return false;
    uint32_t phys = 0;
    if (!cpu.try_phys(ss, phys)) return false;
    if (phys < Machine::kFbBase || phys >= Machine::kFbBase + Machine::kFbSize)
        return false;
    const uint32_t off = phys - Machine::kFbBase;
    if ((uint64_t) off + (uint64_t) ll * mc.fb_height() > Machine::kFbSize)
        return false;
    const int32_t gwli = (int32_t) gwl, gwbi = (int32_t) gwb;
    const int32_t gwri = (int32_t) gwr, gwti = (int32_t) gwt;
    if (gwli < 0 || gwri >= (int32_t) mc.fb_width() ||
        gwbi < 0 || gwti >= (int32_t) mc.fb_height() ||
        gwli > gwri || gwbi > gwti)
        return false;
    v.base = base;
    v.stride = ll;
    v.screen_phys = phys;
    v.fb_off = off;
    v.xeig = xe;
    v.yeig = ye;
    v.gwl = gwli; v.gwb = gwbi; v.gwr = gwri; v.gwt = gwti;
    v.orgx = (int32_t) ox;
    v.orgy = (int32_t) oy;
    v.width = mc.fb_width();
    v.height = mc.fb_height();
    return true;
}

static bool read_vdu(ARM &cpu, Machine &mc, Vdu &v)
{
    static uint32_t cached = 0;
    if (cached && vdu_at(cpu, mc, cached, v)) return true;
    uint32_t override = 0;
    if (const char *e = getenv("CoreV5TE_VDUWS"))
        override = (uint32_t) strtoul(e, nullptr, 0);
    const uint32_t try_addr[] = { override, 0xFFFF1000u, 0x1000u };
    for (uint32_t a : try_addr) {
        if (!a) continue;
        if (vdu_at(cpu, mc, a, v)) { cached = a; return true; }
    }
    return false;
}

static void succeed(ARM &cpu)
{
    cpu.set_cpsr_raw(cpu.cpsr() & ~PSR_V);
}

static bool plot_scaled_rect(Machine &mc, const Vdu &v,
                             int32_t dest_left, int32_t dest_top,
                             int32_t dw, int32_t dh,
                             const uint8_t *src, uint32_t src_w, uint32_t src_h,
                             uint32_t src_stride,
                             const uint8_t *mask, uint32_t mask_stride, bool preserve_x=false)
{
    const int32_t gw_top = (int32_t) v.height - 1 - v.gwt;
    const int32_t gw_bot = (int32_t) v.height - 1 - v.gwb;
    int32_t clip_l = dest_left > v.gwl ? dest_left : v.gwl;
    int32_t clip_r = (dest_left + dw - 1) < v.gwr ? (dest_left + dw - 1) : v.gwr;
    int32_t clip_t = dest_top > gw_top ? dest_top : gw_top;
    int32_t clip_b = (dest_top + dh - 1) < gw_bot ? (dest_top + dh - 1) : gw_bot;
    if (clip_l > clip_r || clip_t > clip_b) return true;

    const uint32_t sx_step = (uint32_t) (((uint64_t) src_w << 16) / (uint64_t) dw);
    const uint32_t sy_step = (uint32_t) (((uint64_t) src_h << 16) / (uint64_t) dh);

    const uint32_t width=uint32_t(clip_r-clip_l+1), height=uint32_t(clip_b-clip_t+1);
    // Small tiles cost more to dispatch than to paint. Only submit complete
    // source rows and keep synchronous readback coherent with the guest.
    // An RGBX page already in scanout format needs no pixel arithmetic.
    // Staging and waiting for a GPU copy costs more than a direct copy on
    // Apple silicon. Retain a switch to exercise the Metal path in tests.
    if ((!preserve_x || getenv("CoreV5TE_FORCE_PAGE_GPU")) &&
        uint64_t(width)*height>=131072 && src_stride==4*src_w &&
        !disabled("CoreV5TE_NO_IMAGE_GPU")) {
        std::lock_guard<std::recursive_mutex> lock(mc.graphics_mutex());
        mc.sync_graphics();
        const uint32_t offset=v.fb_off+uint32_t(clip_t)*v.stride+4*uint32_t(clip_l);
        const ImageParams params{width,height,uint32_t(clip_l-dest_left),uint32_t(clip_t-dest_top),
                                 sx_step,sy_step,src_w,src_h,mask?mask_stride:0u,
                                 preserve_x?0u:0xff000000u};
        if (image_gpu_plot(draw_state(mc).gpu,mc.graphics_frame_data()+offset,
                           v.stride,src,mask,params)) {
            mc.jit_mark_fb_write(Machine::kFbBase+offset,(height-1)*v.stride+width*4);
            return true;
        }
    }

    for (int32_t row = clip_t; row <= clip_b; row++) {
        uint32_t sy = (uint32_t) (((int64_t) (row - dest_top) * sy_step) >> 16);
        if (sy >= src_h) sy = src_h - 1;
        const uint8_t *srow = src + (size_t) sy * src_stride;
        const uint8_t *mrow = mask ? mask + (size_t) sy * mask_stride : nullptr;
        const uint32_t row_phys = Machine::kFbBase + v.fb_off + (uint32_t) row * v.stride;
        if (preserve_x && !mask && sx_step==65536) {
            const uint32_t dst=row_phys+uint32_t(clip_l)*4;
            if (auto *pixels=mc.host_ptr_mut(dst)) {
                memcpy(pixels,srow+size_t(clip_l-dest_left)*4,width*4);
                mc.jit_mark_fb_write(dst,width*4);
                continue;
            }
        }
        for (int32_t col = clip_l; col <= clip_r; col++) {
            uint32_t sx = (uint32_t) (((int64_t) (col - dest_left) * sx_step) >> 16);
            if (sx >= src_w) sx = src_w - 1;
            uint32_t px;
            memcpy(&px, srow + sx * 4, 4);
            const uint32_t dphys = row_phys + (uint32_t) col * 4u;
            if (mrow) {
                const uint8_t mval = mrow[sx];
                if (mval == 0) continue;
                uint32_t dst = 0;
                if (const uint8_t *dp = mc.host_ptr(dphys)) memcpy(&dst, dp, 4);
                px = alpha_blend(px, dst, mval);
            } else if (!preserve_x) {
                px |= 0xff000000u;
            }
            store_px(mc, dphys, px);
        }
        mc.jit_mark_fb_write(row_phys + (uint32_t) clip_l * 4u,
                             (uint32_t) (clip_r - clip_l + 1) * 4u);
    }
    return true;
}

// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// Legacy mode 27 is 4bpp, with a same-depth binary mask. No decoded sprite
// cache: edits to the image, mask or translation table apply on the next SWI.
static bool legacy16_put_scaled(ARM &cpu, Machine &mc, uint32_t hdr, const PlotReader &header)
{
    const uint32_t action = cpu.reg(5);
    if (action & ~0x28u) return false; // overwrite, optional mask/wide table
    const uint32_t table = cpu.reg(7);
    if (!table || g_printing) return false;
    uint32_t size, words, rows, left, right, image_off, mask_off;
    if (!header.word(0, size) || !header.word(16, words) ||
        !header.word(20, rows) || !header.word(24, left) ||
        !header.word(28, right) || !header.word(32, image_off) ||
        !header.word(36, mask_off)) return false;
    if (image_off != kSprHdrSize || words >= 2048 || rows >= 16384 ||
        left > 28 || right > 31 || (left & 3) || (right & 3) != 3) return false;
    const uint32_t width = (words+1)*8 - left/4 - (31-right)/4;
    const uint32_t height = rows+1, stride = (words+1)*4;
    const uint64_t bytes = (uint64_t)stride*height;
    const bool masked = (action & 8) && mask_off && mask_off != image_off;
    if (!width || (uint64_t)width*height > 16u*1024*1024 ||
        (uint64_t)image_off+bytes > size ||
        (masked && (mask_off < image_off+bytes || (uint64_t)mask_off+bytes > size)) ||
        (uint64_t)hdr+size > UINT32_MAX) return false;
    Vdu v;
    if (!read_vdu(cpu, mc, v)) return false;
    uint32_t xm=1, ym=1, xd=1, yd=1;
    if (cpu.reg(6)) {
        const uint32_t scale = cpu.reg(6);
        if (!cpu.try_ld32(scale, xm) || !cpu.try_ld32(scale+4, ym) ||
            !cpu.try_ld32(scale+8, xd) || !cpu.try_ld32(scale+12, yd)) return false;
        if (!xm || !ym || !xd || !yd || xm>65536 || ym>65536 || xd>65536 || yd>65536)
            return false;
    }
    const int64_t dw = (uint64_t)width*xm/xd, dh = (uint64_t)height*ym/yd;
    if (!dw || !dh || dw>32768 || dh>32768) return false;
    const PlotReader palette(cpu, table, (action & 32) ? 64 : 16);
    uint32_t colours[16];
    for (unsigned i=0; i<16; ++i) {
        if (action & 32) {
            if (!palette.word(i*4, colours[i])) return false;
        } else {
            uint8_t c;
            if (!palette.byte(i, c)) return false;
            // A narrow true-colour translation table holds VIDC GCOL bytes:
            // BBGGRRTT. The two tint bits are shared by all three channels.
            const uint32_t tint = c & 3;
            const uint32_t red = ((c>>2)&3)*4+tint;
            const uint32_t green = ((c>>4)&3)*4+tint;
            const uint32_t blue = ((c>>6)&3)*4+tint;
            colours[i] = (red*17) | ((green*17)<<8) | ((blue*17)<<16);
        }
    }
    std::vector<uint8_t> packed(size_t(bytes)*(masked?2:1));
    if (!copy_guest(cpu,hdr+image_off,packed.data(),uint32_t(bytes))) return false;
    const auto *packed_mask=packed.data()+bytes;
    if (masked) {
        if (!copy_guest(cpu,hdr+mask_off,packed.data()+bytes,uint32_t(bytes))) return false;
    }
    const int32_t dx = int32_t((int64_t(int32_t(cpu.reg(3)))+v.orgx) >> v.xeig);
    const int32_t bottom = int32_t((int64_t(int32_t(cpu.reg(4)))+v.orgy) >> v.yeig);
    const int64_t top=int64_t(v.height)-bottom-dh;
    const int l=std::max(dx,v.gwl), b=std::max(bottom,v.gwb);
    const int r=int(std::min<int64_t>(dx+dw,int64_t(v.gwr)+1));
    const int t=int(std::min<int64_t>(bottom+dh,int64_t(v.gwt)+1));
    // Validate full nibbles in parallel. Padding that fails this test
    // still gets the precise per-pixel check on the software path.
    bool binary=true;
    if(masked) {
        uint64_t invalid=0;
        size_t i=0;
        for(;i+8<=bytes;i+=8) {
            uint64_t w;memcpy(&w,packed_mask+i,8);
            invalid |= (w^(w>>1))&0x7777777777777777ULL;
        }
        for(;i<bytes;++i)invalid|=(packed_mask[i]^(packed_mask[i]>>1))&0x77;
        binary=!invalid;
    }
    if(binary && l<r && b<t && bytes<=65536 && width<65536 &&
       !disabled("CoreV5TE_NO_ICON_GPU")) {
        DrawGpuParams dest{v.fb_off,v.stride,v.height,uint32_t(l),uint32_t(b),
            uint32_t(r-l),uint32_t(t-b),0,0,0,0};
        IconParams icon{uint32_t(l-dx),uint32_t(int64_t(v.height)-t-top),
            uint32_t((uint64_t(width)<<16)/dw),uint32_t((uint64_t(height)<<16)/dh),
            stride,left/4,masked?uint32_t(bytes):0u,{}};
        memcpy(icon.colours,colours,sizeof(colours));
        std::lock_guard<std::recursive_mutex> lock(mc.graphics_mutex());
        auto &state=draw_state(mc);
        state.bind_frame(mc);
        const bool ok=icon_gpu_plot(state.gpu,mc.graphics_frame_data(),Machine::kFbSize,dest,icon,packed);
        mc.set_graphics_pending(draw_gpu_pending(state.gpu));
        if(ok) {
            mc.mark_fb_rect(v.screen_phys+(v.height-t)*v.stride+l*4,
                            v.stride,dest.width*4,dest.height);
            succeed(cpu);return true;
        }
    }
    mc.sync_graphics();
    std::vector<uint32_t> image((size_t)width*height);
    std::vector<uint8_t> mask(masked ? (size_t)width*height : 0);
    for (uint32_t y=0; y<height; ++y) {
        for (uint32_t x=0; x<width; ++x) {
            const uint32_t nibble = x+left/4;
            const size_t offset = (size_t)y*stride+nibble/2;
            const unsigned shift = (nibble&1)*4;
            image[(size_t)y*width+x] = colours[(packed[offset]>>shift)&15];
            if (masked) {
                const uint8_t value = (packed_mask[offset]>>shift)&15;
                if (value && value != 15) return false;
                mask[(size_t)y*width+x] = value ? 255 : 0;
            }
        }
    }
    plot_scaled_rect(mc, v, dx, (int32_t)v.height-bottom-(int32_t)dh,
                     (int32_t)dw, (int32_t)dh,
                     reinterpret_cast<const uint8_t *>(image.data()), width, height, width*4,
                     masked ? mask.data() : nullptr, width);
    static bool announced = false;
    if (!announced) {
        announced = true;
        fprintf(stderr, "plot_accel: legacy 16-colour sprite active (%ux%u)\n", width, height);
    }
    succeed(cpu);
    return true;
}

static bool sprite_put_scaled(ARM &cpu, Machine &mc)
{
    const uint32_t r0 = cpu.reg(0);
    const uint32_t op = r0 & 0xffu;
    const uint32_t trans = cpu.reg(7);

    const uint32_t hdr = locate_sprite(cpu, r0, cpu.reg(1), cpu.reg(2));
    if (hdr == 0) DECLINE("system sprite area / not found");

    const PlotReader header(cpu, hdr, kSprHdrSize);
    uint32_t mode = 0, image_off = 0, w1 = 0, h1 = 0, mask_off = 0, leftbit = 0;
    if (!header.word(0x28, mode) ||
        !header.word(0x20, image_off) ||
        !header.word(0x10, w1) ||
        !header.word(0x14, h1) ||
        !header.word(0x24, mask_off) ||
        !header.word(0x18, leftbit))
        DECLINE("sprite header unmapped");
    if (mode == 27 && op == kPutScaled)
        return legacy16_put_scaled(cpu, mc, hdr, header);
    mc.sync_graphics();
    if (trans != 0 && op != kPutTransformed) DECLINE("translation table");
    if (sprite_type(mode) != (int) kSprType32) DECLINE("not 32bpp");
    if (image_off != kSprHdrSize) DECLINE("palette present");
    const int src_w = (int) w1 + 1;
    const int src_h = (int) h1 + 1;
    if (src_w < 1 || src_h < 1 || src_w > 16384 || src_h > 16384)
        DECLINE("bad sprite size");

    const uint32_t action = cpu.reg(5);
    bool has_alpha = false;
    uint32_t mask_stride = 0;
    if (mask_off == image_off || mask_off == 0) {
        // UsePalette on a palette-free RGBX page is an exact word copy.
        // Only claim the observed 90 dpi format and unscaled overwrite.
        if (action==0x10 && op==kPutScaled && mode==0x301680b5 && !leftbit &&
            mask_off==image_off) {
            uint32_t right=0;
            if (!cpu.try_ld32(hdr+0x1c,right) || right!=31) return false;
        } else if (action != 0) DECLINE("plot action");
    } else if ((mode >> 31) & 1) {
        if (disabled("CoreV5TE_NO_ALPHA_ACCEL")) DECLINE("alpha (off)");
        if ((action & 7u) != 0) DECLINE("plot action (alpha)");
        if (leftbit != 0) DECLINE("alpha left wastage");
        has_alpha = true;
        mask_stride = ((uint32_t) src_w + 3u) & ~3u;
    } else {
        DECLINE("1bpp mask");
    }

    Vdu v;
    if (!read_vdu(cpu, mc, v)) DECLINE("workspace geometry");

    uint32_t xmul = 1, ymul = 1, xdiv = 1, ydiv = 1;
    if (cpu.reg(6) != 0) {
        if (!cpu.try_ld32(cpu.reg(6) + 0, xmul) ||
            !cpu.try_ld32(cpu.reg(6) + 4, ymul) ||
            !cpu.try_ld32(cpu.reg(6) + 8, xdiv) ||
            !cpu.try_ld32(cpu.reg(6) + 12, ydiv))
            return false;
        if (xmul == 0 || ymul == 0 || xdiv == 0 || ydiv == 0 ||
            xmul > 0x10000 || ymul > 0x10000 || xdiv > 0x10000 || ydiv > 0x10000)
            return false;
    }

    const int64_t dw = ((int64_t) src_w * xmul) / xdiv;
    const int64_t dh = ((int64_t) src_h * ymul) / ydiv;
    if (dw <= 0 || dh <= 0 || dw > 32768 || dh > 32768) DECLINE("bad dest size");

    const int32_t dest_left = ((int32_t) cpu.reg(3) + v.orgx) >> (int) v.xeig;
    const int32_t dest_bottom = ((int32_t) cpu.reg(4) + v.orgy) >> (int) v.yeig;
    const int32_t dest_top = (int32_t) v.height - dest_bottom - (int32_t) dh;

    const bool page_copy=action==0x10 && !has_alpha;
    if (page_copy && (xmul!=xdiv || ymul!=ydiv)) return false;
    // Read only the visible part of an unscaled page. WebKit repaints small
    // rectangles from the same large sprite as individual images arrive.
    if (page_copy) {
        const int64_t l=std::max<int64_t>(v.gwl,dest_left);
        const int64_t r=std::min<int64_t>(v.gwr+1,int64_t(dest_left)+dw);
        const int64_t t=std::max<int64_t>(int64_t(v.height)-1-v.gwt,dest_top);
        const int64_t b=std::min<int64_t>(int64_t(v.height)-v.gwb,int64_t(dest_top)+dh);
        if (l<r && t<b) {
            const uint32_t width=uint32_t(r-l), height=uint32_t(b-t);
            const uint64_t base=uint64_t(hdr)+image_off+4*((t-dest_top)*src_w+l-dest_left);
            if (base+4*((height-1ull)*src_w+width)>(1ull<<32)) return false;
            if(!getenv("CoreV5TE_FORCE_PAGE_GPU") && !getenv("A15_STAGE_PAGE") &&
               copy_page_rows(cpu,mc,uint32_t(base),src_w*4,v.fb_off+uint32_t(t)*v.stride+uint32_t(l)*4,
                              v.stride,width*4,height)){
                succeed(cpu);
                return true;
            }
            std::vector<uint8_t> visible(size_t(width)*height*4);
            for (uint32_t row=0;row<height;++row)
                if (!copy_guest(cpu,uint32_t(base)+row*src_w*4,
                                visible.data()+size_t(row)*width*4,width*4)) return false;
            plot_scaled_rect(mc,v,int32_t(l),int32_t(t),width,height,visible.data(),
                             width,height,width*4,nullptr,0,true);
        }
        succeed(cpu);
        return true;
    }

    const uint32_t src_bytes = (uint32_t) src_w * (uint32_t) src_h * 4u;
    std::vector<uint8_t> image(src_bytes);
    if (!copy_guest(cpu, hdr + image_off, image.data(), src_bytes))
        DECLINE("sprite pixels unmapped");
    std::vector<uint8_t> mask;
    if (has_alpha) {
        mask.resize((size_t) mask_stride * (size_t) src_h);
        if (!copy_guest(cpu, hdr + mask_off, mask.data(), (uint32_t) mask.size()))
            DECLINE("alpha mask unmapped");
    }

    plot_scaled_rect(mc, v, dest_left, dest_top, (int32_t) dw, (int32_t) dh,
                     image.data(), (uint32_t) src_w, (uint32_t) src_h,
                     (uint32_t) src_w * 4u,
                     has_alpha ? mask.data() : nullptr, mask_stride);

    static bool announced_opaque = false, announced_alpha = false;
    if (has_alpha && !announced_alpha) {
        announced_alpha = true;
        fprintf(stderr, "plot_accel: alpha active (first plot %dx%d -> %dx%d)\n",
                src_w, src_h, (int) dw, (int) dh);
    } else if (!has_alpha && !announced_opaque) {
        announced_opaque = true;
        fprintf(stderr, "plot_accel: sprite active (first plot %dx%d -> %dx%d)\n",
                src_w, src_h, (int) dw, (int) dh);
    }
    succeed(cpu);
    return true;
}

// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// Path geometry follows the fixed-point Draw interface. Rasterization happens
// in Metal; the ROM remains authoritative for unsupported styles and output.
struct DrawPoint {int64_t x,y;};
static DrawPoint midpoint(DrawPoint a,DrawPoint b) {return {(a.x+b.x)>>1,(a.y+b.y)>>1};}
struct DrawBuilder {
    ARM &cpu;
    const Vdu &v;
    std::vector<DrawGpuEdge> &edges;
    int64_t limit;
    int32_t matrix[6]={65536,0,0,65536,0,0};
    bool word(uint32_t &address,uint32_t &value) {
        if(address>UINT32_MAX-4 || !cpu.try_ld32(address,value))return false;
        address+=4;return true;
    }
    bool point(uint32_t &address,DrawPoint &p) {
        uint32_t x,y;
        if(!word(address,x) || !word(address,y))return false;
        const __int128 tx=((__int128(matrix[0])*int32_t(x)+__int128(matrix[2])*int32_t(y))>>16)+matrix[4];
        const __int128 ty=((__int128(matrix[1])*int32_t(x)+__int128(matrix[3])*int32_t(y))>>16)+matrix[5];
        if(tx<=-(1ll<<29) || tx>=(1ll<<29) || ty<=-(1ll<<29) || ty>=(1ll<<29))return false;
        p={int64_t(tx),int64_t(ty)};return true;
    }
    bool edge(DrawPoint a,DrawPoint b,bool boundary=true) {
        if(edges.size()>=4096)return false;
        const int64_t x0=(a.x+int64_t(v.orgx)*256)>>v.xeig;
        const int64_t y0=(a.y+int64_t(v.orgy)*256)>>v.yeig;
        const int64_t x1=(b.x+int64_t(v.orgx)*256)>>v.xeig;
        const int64_t y1=(b.y+int64_t(v.orgy)*256)>>v.yeig;
        if(std::max({std::abs(x0),std::abs(y0),std::abs(x1),std::abs(y1)})>=(1ll<<27))return false;
        edges.push_back({int32_t(x0),int32_t(y0),int32_t(x1),int32_t(y1),boundary?1u:0u});
        return true;
    }
    bool cubic(DrawPoint a,DrawPoint b,DrawPoint c,DrawPoint d,unsigned depth=0) {
        const int64_t first=std::abs(3*b.x-2*a.x-d.x)+std::abs(3*b.y-2*a.y-d.y);
        const int64_t second=std::abs(3*c.x-a.x-2*d.x)+std::abs(3*c.y-a.y-2*d.y);
        if(std::max(first,second)<=limit)return edge(a,d);
        if(depth>=20)return false;
        const DrawPoint ab=midpoint(a,b),bc=midpoint(b,c),cd=midpoint(c,d);
        const DrawPoint abc=midpoint(ab,bc),bcd=midpoint(bc,cd),m=midpoint(abc,bcd);
        return cubic(a,ab,abc,m,depth+1) && cubic(m,bcd,cd,d,depth+1);
    }
    unsigned contiguous=0;
    bool parse(uint32_t address,bool stroke) {
        const uint32_t first=address;
        bool linked=false;
        if(!address || (address&3))return false;
        DrawPoint current{},start{};bool active=false;
        for(unsigned i=0;i<16384;++i) {
            uint32_t type;
            if(!word(address,type))return false;
            if(type==0) {
                if(!linked)contiguous=address-first;
                if(active && !stroke && !edge(current,start,false))return false;
                return true;
            }
            if(type==1) {linked=true;uint32_t next;if(!word(address,next) || !next || (next&3))return false;address=next;continue;}
            if(type==2 || type==3) {
                if(type==3 && !stroke)return false;
                if(active && !stroke && !edge(current,start,false))return false;
                if(!point(address,current))return false;
                start=current;active=true;continue;
            }
            if(!active)return false;
            if(type==4 || type==5) {
                if(!edge(current,start,type==5))return false;
                current=start;active=false;
            } else if(type==8 || type==7) {
                DrawPoint to;if(!point(address,to) || !edge(current,to,type==8))return false;current=to;
            } else if(type==6) {
                DrawPoint b,c,d;
                if(!point(address,b) || !point(address,c) || !point(address,d) || !cubic(current,b,c,d))return false;
                current=d;
            } else return false;
        }
        return false;
    }
};
static bool draw_plot(uint32_t number,ARM &cpu,Machine &mc)
{
    if(disabled("CoreV5TE_NO_DRAW_ACCEL") || g_printing)return false;
    auto &state=draw_state(mc);
    static const bool trace=getenv("CoreV5TE_DRAW_TRACE")!=nullptr;
    static unsigned traced=0;
    if(trace && cpu.reg(1)==0 && cpu.reg(3)==0 && traced++<6) {
        fprintf(stderr,"draw-state: swi=%x claims=%zu unknown=%d",number,state.claims.size(),state.unknown_claims);
        Vdu debug;
        if(read_vdu(cpu,mc,debug)) {
            for(uint32_t offset:{0u,4u,8u,12u,16u,20u,24u,28u,0x40u,0x48u,0x1f0u}) {
                uint32_t value=0;cpu.try_ld32(debug.base+offset,value);fprintf(stderr," ws%x=%08x",offset,value);
            }
        } else fprintf(stderr," invalid workspace");
        for(unsigned i=4;i<7;++i)fprintf(stderr," r%u=%x",i,cpu.reg(i));
        fprintf(stderr,"\n");
    }
    // Any additional DrawV claimant (including printer drivers) owns the call.
    if(state.unknown_claims || state.claims.size()!=1 || !state.claims[0].rom)return false;
    const bool stroke=number==0x40704;
    const uint32_t style=cpu.reg(1);
    if(stroke) {
        if((style!=0 && style!=0x18) || cpu.reg(4) || cpu.reg(5) || cpu.reg(6))return false;
    } else {
        if(style && style!=0x30 && style!=0x32)return false;
    }
    if(int32_t(cpu.reg(3))<0 || cpu.reg(3)>0x01000000)return false;
    Vdu v;if(!read_vdu(cpu,mc,v))return false;
    uint32_t action=0,colour=0,cursor=0;
    // OS_SetColour marks expanded solid colours with bits 5 and 6.
    // Only its overwrite action and ordinary GCOL overwrite are supported.
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // One checked RAM translation covers the eight colour words, action
    // and cursor flags. PlotReader preserves ordered reads elsewhere.
    const PlotReader paint(cpu,v.base,0x1f4);
    if(!paint.word(0x40,action) || (action!=0 && action!=0x60) || !paint.word(0,colour) ||
       !paint.word(0x1f0,cursor) || (cursor&((1u<<21)|(1u<<26))))return false;
    for(unsigned i=1;i<8;++i) {uint32_t pattern;if(!paint.word(i*4,pattern) || pattern!=colour)return false;}
    DrawBuilder builder{cpu,v,state.edges,cpu.reg(3)?int64_t(cpu.reg(3))*4:2048};
    if(cpu.reg(2)) {
        uint32_t a=cpu.reg(2);
        if(a&3)return false;
        for(unsigned i=0;i<6;++i) {uint32_t value;if(!builder.word(a,value))return false;builder.matrix[i]=int32_t(value);}
    }
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Cache only geometry, never a pointer, device state or pixels. The
    // workspace, style, colour, clip and cursor still apply on every SWI.
    static const bool reuse=!getenv("A15_NO_CONTOUR_REUSE");
    auto &last=state.contour;
    const uint32_t path=cpu.reg(0);
    const auto span=[&](unsigned bytes)->const uint8_t* {
        const unsigned slice=cpu.direct_slice_bytes();
        uint32_t pa;
        if(!reuse || !path || (path&3) || !bytes || bytes>sizeof(last.data) ||
           bytes>slice-(path&(slice-1)) || path>UINT32_MAX-bytes ||
           !cpu.try_phys(path,pa))return nullptr;
        return cpu.bus().host_ram_span(pa,bytes);
    };
    const auto same=[&](){
        if(!last.bytes || last.stroke!=stroke || last.limit!=builder.limit ||
           last.xeig!=v.xeig || last.yeig!=v.yeig || last.x!=v.orgx || last.y!=v.orgy ||
           memcmp(last.matrix,builder.matrix,sizeof(last.matrix)))return false;
        const auto *data=span(last.bytes);
        return data && !memcmp(data,last.data,last.bytes);
    };
    if(!same()) {
        last.bytes=0;
        state.edges.clear();
        if(!builder.parse(path,stroke))return false;
        if(const auto *data=span(builder.contiguous)) {
            memcpy(last.data,data,builder.contiguous);
            memcpy(last.matrix,builder.matrix,sizeof(last.matrix));
            last.stroke=stroke;last.limit=builder.limit;
            last.xeig=v.xeig;last.yeig=v.yeig;last.x=v.orgx;last.y=v.orgy;
            last.bytes=builder.contiguous;
        }
    }
    if(state.edges.empty()) {succeed(cpu);return true;}
    int32_t left=INT32_MAX,right=INT32_MIN,bottom=INT32_MAX,top=INT32_MIN;
    for(auto &e:state.edges) {
        left=std::min({left,e.x0>>8,e.x1>>8});right=std::max({right,e.x0>>8,e.x1>>8});
        bottom=std::min({bottom,e.y0>>8,e.y1>>8});top=std::max({top,e.y0>>8,e.y1>>8});
    }
    left=std::max(left-1,v.gwl);right=std::min(right+1,v.gwr);
    bottom=std::max(bottom-1,v.gwb);top=std::min(top+1,v.gwt);
    if(left>right || bottom>top) {succeed(cpu);return true;}
    if(cursor&(1u<<25)) {
        uint32_t address,pa;
        if(!cpu.try_ld32(v.base+0x130,address) || !cpu.try_phys(address,pa))return false;
        if(pa>=v.screen_phys && uint64_t(pa)-v.screen_phys<uint64_t(v.stride)*v.height) {
            const uint32_t offset=pa-v.screen_phys;
            const int32_t cx=(offset%v.stride)/4,cy=int32_t(v.height)-1-int32_t(offset/v.stride);
            // Preserve kernel cursor removal/restoration when its cell overlaps.
            if(left<cx+32 && right>=cx-8 && bottom<=cy+64 && top>=cy-64)return false;
        }
    }
    DrawGpuParams p{v.fb_off,v.stride,v.height,uint32_t(left),uint32_t(bottom),
        uint32_t(right-left+1),uint32_t(top-bottom+1),uint32_t(state.edges.size()),style&3,colour,stroke?1u:0u};
    std::lock_guard<std::recursive_mutex> lock(mc.graphics_mutex());
    state.bind_frame(mc);
    const bool accepted=draw_gpu_raster(state.gpu,mc.graphics_frame_data(),Machine::kFbSize,state.edges,p);
    mc.set_graphics_pending(draw_gpu_pending(state.gpu));
    if(!accepted)return false;
    mc.mark_fb_rect(v.screen_phys+(v.height-1-uint32_t(top))*v.stride+uint32_t(left)*4,
                    v.stride,p.width*4,p.height);
    succeed(cpu);return true;
}

static bool jpeg_plot_scaled(ARM &cpu, Machine &mc)
{
    if (g_printing) DECLINE("card inactive or printing");
    const uint32_t flags = cpu.reg(5);
    if ((flags & ~3u) != 0) DECLINE("flags");

    Vdu v;
    if (!read_vdu(cpu, mc, v)) DECLINE("workspace geometry");

    const uint32_t jpeg_ptr = cpu.reg(0);
    const uint32_t jpeg_len = cpu.reg(4);
    if (jpeg_len < 16 || jpeg_len > 64u * 1024 * 1024) DECLINE("length");

    uint32_t xmul = 1, ymul = 1, xdiv = 1, ydiv = 1;
    if (cpu.reg(3) != 0) {
        if (!cpu.try_ld32(cpu.reg(3) + 0, xmul) ||
            !cpu.try_ld32(cpu.reg(3) + 4, ymul) ||
            !cpu.try_ld32(cpu.reg(3) + 8, xdiv) ||
            !cpu.try_ld32(cpu.reg(3) + 12, ydiv))
            return false;
        if (xmul == 0 || ymul == 0 || xdiv == 0 || ydiv == 0 ||
            xmul > 0x10000 || ymul > 0x10000 || xdiv > 0x10000 || ydiv > 0x10000)
            return false;
    }

    std::vector<uint8_t> jpeg(jpeg_len);
    if (!copy_guest(cpu, jpeg_ptr, jpeg.data(), jpeg_len)) DECLINE("jpeg unmapped");
    if (jpeg[0] != 0xff || jpeg[1] != 0xd8) return false;

    int jw = 0, jh = 0, jn = 0;
    uint8_t *rgb = stbi_load_from_memory(jpeg.data(), (int) jpeg_len, &jw, &jh, &jn, 3);
    if (!rgb || jw <= 0 || jh <= 0) {
        if (rgb) stbi_image_free(rgb);
        return false;
    }

    const int64_t dw = ((int64_t) jw * xmul) / xdiv;
    const int64_t dh = ((int64_t) jh * ymul) / ydiv;
    if (dw <= 0 || dh <= 0 || dw > 32768 || dh > 32768) {
        stbi_image_free(rgb);
        return false;
    }

    std::vector<uint32_t> src((size_t) jw * (size_t) jh);
    for (int i = 0; i < jw * jh; i++) {
        const uint8_t *p = rgb + i * 3;
        src[(size_t) i] = (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16);
    }
    stbi_image_free(rgb);

    const int32_t dest_left = ((int32_t) cpu.reg(1) + v.orgx) >> (int) v.xeig;
    const int32_t dest_bottom = ((int32_t) cpu.reg(2) + v.orgy) >> (int) v.yeig;
    const int32_t dest_top = (int32_t) v.height - dest_bottom - (int32_t) dh;

    plot_scaled_rect(mc, v, dest_left, dest_top, (int32_t) dw, (int32_t) dh,
                     reinterpret_cast<const uint8_t *>(src.data()),
                     (uint32_t) jw, (uint32_t) jh, (uint32_t) jw * 4u,
                     nullptr, 0);
    static bool announced = false;
    if (!announced) {
        announced = true;
        fprintf(stderr, "plot_accel: jpeg active (first plot %dx%d -> %dx%d)\n",
                jw, jh, (int) dw, (int) dh);
    }
    succeed(cpu);
    return true;
}

// Private X SWI, JDC2 signature. Validate the entire request before writing.
// Unmapped demand-paged rows require a normal guest IDCT on this batch.
enum class JpegStatus : uint32_t { Disabled=0, Retry=0x4a444352, Done=0x4a44434f };
static JpegStatus jpeg_decode(ARM &cpu, Machine &mc)
{
    const uint32_t count=cpu.reg(2);
    const char *disable=std::getenv("CoreV5TE_JPEG_DISABLE");
    if((disable && std::atoi(disable)) || !count || count>jpeg_max_blocks ||
       cpu.reg(3)!=sizeof(JpegBlock))return JpegStatus::Disabled;

    // Use only regular RAM. Never hand a guest address to the GPU.
    auto read=[&](uint32_t va,void *data,unsigned bytes) {
        if(uint64_t(va)+bytes>0x100000000ull)return false;
        auto *p=static_cast<uint8_t *>(data);
        while(bytes) {
            uint32_t pa,n=std::min(bytes,1024u-(va&1023u));
            if(!cpu.try_user_phys(va,false,pa) ||
               mc.jit_direct_ram(pa&~3u,false)!=Bus::DirectRam::Slice)return false;
            auto *src=mc.host_ptr(pa);
            if(!src)return false;
            memcpy(p,src,n); p+=n;
            va+=n; bytes-=n;
        }
        return true;
    };
    struct Span { uint8_t *dst; uint32_t pa,offset,n; };
    // At most two 1 KiB slices per output row.
    static thread_local Span spans[jpeg_max_blocks*16*2];
    static thread_local JpegBlock blocks[jpeg_max_blocks];
    static thread_local uint8_t samples[256*jpeg_max_blocks];
    uint32_t address[4],rows[16];
    uint16_t tables[4*64];
    unsigned num=0, used=0;
    if(!read(cpu.reg(1),blocks,count*sizeof(JpegBlock)))return JpegStatus::Disabled;
    for(unsigned i=0;i<count;++i) {
        auto &b=blocks[i];
        if((b.size!=8 && b.size!=16) || b.column>65535 ||
           !read(b.rows,rows,b.size*4))return JpegStatus::Disabled;
        unsigned k=0;
        while(k<num && address[k]!=b.table)++k;
        if(k==num) {
            if(num==4 || !read(b.table,tables+64*k,128))return JpegStatus::Disabled;
            address[num++]=b.table;
        }
        b.table=k;
        for(unsigned y=0;y<b.size;++y) {
            if(uint64_t(rows[y])+b.column+b.size>0x100000000ull)return JpegStatus::Disabled;
            uint32_t va=rows[y]+b.column,left=b.size,offset=i*256+y*b.size;
            while(left) {
                uint32_t pa,n=std::min(left,1024u-(va&1023u));
                if(!cpu.try_user_phys(va,true,pa) ||
                   mc.jit_direct_ram(pa&~3u,true)!=Bus::DirectRam::Slice)return JpegStatus::Retry;
                auto *dst=mc.host_ptr_mut(pa);
                if(!dst)return JpegStatus::Retry;
                spans[used++]={dst,pa,offset,n};
                va+=n; offset+=n; left-=n;
            }
        }
    }
    if(!jpeg_gpu_decode(blocks,count,tables,num,samples))return JpegStatus::Disabled;
    for(unsigned i=0;i<used;++i) {
        auto &s=spans[i];
        memcpy(s.dst,samples+s.offset,s.n);
        cpu.bus().jit_note_write_range(s.pa,s.n);
    }
    cpu.jit_forget_words();
    return JpegStatus::Done;
}

#include "codec_host.inc"

bool plot_accel_swi(uint32_t number, ARM &cpu)
{
    const uint32_t n = number & ~0x20000u;
    auto *mc = dynamic_cast<Machine *>(&cpu.bus());
    if(!mc)return false;
    if(number==0x76afd && cpu.reg(0)==0x494d4731) {
        uint32_t packet[16]={};
        const bool ok=codec_request(cpu,*mc,packet);
        if(std::getenv("CoreV5TE_CODEC_TRACE"))
            fprintf(stderr,"CODEC mode=%u w=%u h=%u metal=%d\n",packet[0],packet[1],packet[2],ok);
        cpu.set_reg(0,ok ? 0x494d474f : 0);
        succeed(cpu);
        return true;
    }
    if(number==0x76afe && cpu.reg(0)==0x4a444332) {
        const auto status=jpeg_decode(cpu,*mc);
        if(std::getenv("CoreV5TE_JPEG_TRACE"))
            fprintf(stderr,"JPEG blocks=%u metal=%d mode=%x\n",cpu.reg(2),status==JpegStatus::Done,cpu.mode());
        cpu.set_reg(0,uint32_t(status));
        succeed(cpu);
        return true;
    }
    observe_draw_vector(n,cpu,*mc);
    if(!mc->fb_enabled() || mc->fb_bpp()!=32)return false;
    if(n==0x40702 || n==0x40704) {
        const bool accepted=draw_plot(n,cpu,*mc);
        if(!accepted)mc->sync_graphics();
        return accepted;
    }
    if(n==0x40743 || n==0x40744 || n==0x61 || n==0x34)return false;
    if(n==kOsSpriteOp) {
        const uint32_t op=cpu.reg(0)&255;
        if(op!=kPutScaled)mc->sync_graphics();
        if((op==kPutScaled || op==kPutTransformed) &&
           !disabled("CoreV5TE_NO_SPRITE_ACCEL") && sprite_put_scaled(cpu,*mc))return true;
        mc->sync_graphics();
        return false;
    }
    mc->sync_graphics();

    if (n - kJpegSwiBase == 6u) {
        // JPEG_PDriverIntercept: observe only so SpriteExtend still sees it.
        g_printing = (int) (cpu.reg(0) & 1u);
        return false;
    }
    if (n - kJpegSwiBase == 2u) {
        if (disabled("CoreV5TE_NO_SPRITE_ACCEL")) return false;
        return jpeg_plot_scaled(cpu, *mc);
    }
    return false;
}

} // namespace corev5te
