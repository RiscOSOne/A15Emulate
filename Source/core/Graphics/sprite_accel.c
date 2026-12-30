/*
  Virtual CoreV5TE Box - accelerated sprite plotting
*/

#include <stdint.h>
#include <stdlib.h>

#include "CoreV5TE.h"
#include "arm.h"
#include "mem.h"
#include "cp15.h"
#include "graphics_card.h"
#include "sprite_accel.h"

#define OS_SPRITEOP           0x2eu
#define SpriteReason_PutScaled 0x34u   /* low byte of r0 */
#define SpriteReason_PutTransformed 0x38u /* low byte of r0 */

/* r0 addressing flags (bits 8-9) */
#define SPRITE_ADDR_USERAREA  0x100u   /* r1 -> user sprite area */
#define SPRITE_ADDR_POINTER   0x200u   /* r2 -> sprite (not a name) */

/* Sprite (control block) header offsets */
#define SPR_NEXT      0x00
#define SPR_NAME      0x04   /* 12 bytes */
#define SPR_WIDTH     0x10   /* words per row - 1 */
#define SPR_HEIGHT    0x14   /* scanlines - 1 */
#define SPR_LEFTBIT   0x18
#define SPR_RIGHTBIT  0x1c
#define SPR_IMAGE     0x20   /* offset from header to pixel data */
#define SPR_MASK      0x24
#define SPR_MODE      0x28   /* mode word */
#define SPR_HDR_SIZE  0x2c   /* pixel data offset when no palette */

/* Sprite area header offsets */
#define AREA_FIRST    0x08   /* offset (from area) of first sprite */
#define AREA_USED     0x0c

/* Sprite mode-word decode */
#define SPRTYPE_32BPP    6
#define SPRTYPE_RISCOS5  15

/* VDU workspace (see jpeg_accel.c for the derivation of these) */
#define VDWS               0x1000u
#define VDWS_GWLCol        0x050u
#define VDWS_GWBRow        0x054u
#define VDWS_GWRCol        0x058u
#define VDWS_GWTRow        0x05cu
#define VDWS_XWindLimit    0x080u
#define VDWS_YWindLimit    0x084u
#define VDWS_LineLength    0x088u
#define VDWS_XEigFactor    0x098u
#define VDWS_YEigFactor    0x09cu
#define VDWS_ScreenStart   0x0c0u
#define VDWS_OrgX          0x0f0u
#define VDWS_OrgY          0x0f4u

static int decline_logs = 0;

#define DECLINE(reason) do { \
	if (decline_logs < 24) { \
		decline_logs++; \
		Emulatorlog("sprite_accel: declined (%s)\n", reason); \
	} \
	return 0; \
} while (0)

/**
 * Search a sprite area for a sprite by (case-insensitive, <=12 char)
 * name. Returns the guest address of the sprite header, or 0.
 */
static uint32_t
sprite_find_by_name(uint32_t area, uint32_t name_ptr)
{
	uint32_t count, sp, i;
	char want[16];

	/* Copy the wanted name (control-terminated, max 12) */
	for (i = 0; i < 12; i++) {
		const uint8_t c = (uint8_t) mem_read8(name_ptr + i);

		if (c < 32) {
			break;
		}
		want[i] = (char) c;
	}
	want[i] = 0;
	if (i == 0) {
		return 0;
	}

	count = mem_read32(area + 0x04); /* sprite count */
	sp = area + mem_read32(area + AREA_FIRST);
	for (i = 0; i < count && i < 1024; i++) {
		char have[16];
		int j, match = 1;
		const uint32_t next = mem_read32(sp + SPR_NEXT);

		for (j = 0; j < 12; j++) {
			const uint8_t c = (uint8_t) mem_read8(sp + SPR_NAME + j);

			have[j] = (c < 32) ? 0 : (char) c;
		}
		have[12] = 0;
		for (j = 0; j < 16; j++) {
			char a = want[j], b = have[j];

			if (a >= 'A' && a <= 'Z') a += 32;
			if (b >= 'A' && b <= 'Z') b += 32;
			if (a != b) { match = 0; break; }
			if (a == 0) break;
		}
		if (match) {
			return sp;
		}
		if (next == 0 || next > 0x08000000) {
			break;
		}
		sp += next;
	}
	return 0;
}

/**
 * Decode the sprite mode word to a pixel type (SPRTYPE_*), or -1 if it
 * is an old mode-number sprite (which we decline).
 */
static int
sprite_type(uint32_t mode)
{
	const uint32_t top = (mode >> 27) & 0xf;

	if (top == 0) {
		return -1;                       /* old-format = mode number */
	}
	if (top == SPRTYPE_RISCOS5) {
		return (int) ((mode >> 20) & 0x7f); /* RISC OS 5 format */
	}
	return (int) top;                    /* RISC OS 3.5 format */
}

/**
 * Locate the sprite control block from the OS_SpriteOp addressing mode.
 * Returns the guest address of the sprite header, or 0 if it can't be
 * resolved (system sprite area is not supported).
 */
static uint32_t
sprite_locate(uint32_t r0, uint32_t area, uint32_t id)
{
	if (r0 & SPRITE_ADDR_POINTER) {
		return id;
	}
	if (r0 & SPRITE_ADDR_USERAREA) {
		return sprite_find_by_name(area, id);
	}
	return 0;                            /* system sprite area */
}

/* --- TEMPORARY phase-2 investigation: dump the real parameters of the
   plots phase 1 declines, so masks / translation tables / plot actions
   can be designed from data rather than guessed. Remove before ship. */
#define SPRITE_DIAG 0
#if SPRITE_DIAG
static void
sprite_diag(uint32_t r0)
{
	static int n = 0;
	uint32_t area = arm.reg[1], id = arm.reg[2];
	uint32_t action = arm.reg[5], factors = arm.reg[6], trans = arm.reg[7];
	uint32_t hdr, mode, image_off, mask_off;
	int stype, bpp;

	if (n >= 48) {
		return;
	}
	n++;

	Emulatorlog("sprite_DIAG: r0=&%08x x=%d y=%d action=&%08x factors=&%08x trans=&%08x\n",
	       r0, (int) arm.reg[3], (int) arm.reg[4], action, factors, trans);

	hdr = sprite_locate(r0, area, id);
	if (hdr == 0) {
		Emulatorlog("sprite_DIAG:   (sprite not located; addr mode &%x)\n",
		       r0 & 0x300u);
		return;
	}
	mode = mem_read32(hdr + SPR_MODE);
	stype = sprite_type(mode);
	image_off = mem_read32(hdr + SPR_IMAGE);
	mask_off = mem_read32(hdr + SPR_MASK);
	switch (stype) {
	case 1: bpp = 1; break;
	case 2: bpp = 2; break;
	case 3: bpp = 4; break;
	case 4: bpp = 8; break;
	case 5: bpp = 16; break;
	case 6: bpp = 32; break;
	default: bpp = -stype; break;
	}
	Emulatorlog("sprite_DIAG:   mode=&%08x type=%d bpp=%d w=%d h=%d image_off=&%x mask_off=&%x mask=%s wm=%d next=&%x lbit=%d rbit=%d\n",
	       mode, stype, bpp,
	       (int) mem_read32(hdr + SPR_WIDTH) + 1,
	       (int) mem_read32(hdr + SPR_HEIGHT) + 1,
	       image_off, mask_off,
	       (mask_off != image_off && mask_off != 0) ? "YES" : "no",
	       (mode >> 31) & 1,
	       mem_read32(hdr + SPR_NEXT),
	       (int) mem_read32(hdr + SPR_LEFTBIT),
	       (int) mem_read32(hdr + SPR_RIGHTBIT));
	if (mask_off != image_off && mask_off != 0) {
		Emulatorlog("sprite_DIAG:   mask row0 words: &%08x &%08x &%08x &%08x\n",
		       mem_read32(hdr + mask_off + 0),
		       mem_read32(hdr + mask_off + 4),
		       mem_read32(hdr + mask_off + 8),
		       mem_read32(hdr + mask_off + 12));
	}

	if (trans >= 0x8000u && trans < 0xff000000u) {
		uint32_t phys;

		if (cp15_peek_translate(trans, &phys)) {
			Emulatorlog("sprite_DIAG:   trans bytes: %02x %02x %02x %02x %02x %02x %02x %02x  words: &%08x &%08x &%08x &%08x\n",
			       mem_read8(trans + 0), mem_read8(trans + 1),
			       mem_read8(trans + 2), mem_read8(trans + 3),
			       mem_read8(trans + 4), mem_read8(trans + 5),
			       mem_read8(trans + 6), mem_read8(trans + 7),
			       mem_read32(trans + 0), mem_read32(trans + 4),
			       mem_read32(trans + 8), mem_read32(trans + 12));
		} else {
			Emulatorlog("sprite_DIAG:   trans &%08x not mapped\n", trans);
		}
	}
}
#endif

/**
 * Alpha-composite a source pixel over a destination pixel, matching
 * SpriteExtend's true-colour blend (c.asmcore blend_rgb) exactly for the
 * 32bpp-source / 8bit-alpha-mask / 32bpp-dest case with no translucency:
 *
 *   A       = mask + (mask >= 128 ? 1 : 0)          ; expand 0..255 -> 0..256
 *   out_c   = ((src_c * A) >> 8) + ((dst_c * (256 - A)) >> 8)   ; per channel
 *
 * Each term is floored independently (two separate >>8 then add), just as
 * the assembler does; a combined shift would differ by 1 LSB. Channels are
 * TBGR with R in the low byte (identical to the card's XRGB32).
 * Caller must skip mask == 0 (fully transparent = leave dst untouched, which
 * this function would also produce, but skipping avoids a needless read).
 */
static inline uint32_t
sprite_alpha_blend(uint32_t src, uint32_t dst, uint32_t mask)
{
	const uint32_t a = mask + ((mask & 0x80u) ? 1u : 0u);   /* 0..256 */
	const uint32_t ia = 256u - a;
	const uint32_t r = (((src        & 0xffu) * a) >> 8) + (((dst        & 0xffu) * ia) >> 8);
	const uint32_t g = ((((src >>  8) & 0xffu) * a) >> 8) + ((((dst >>  8) & 0xffu) * ia) >> 8);
	const uint32_t b = ((((src >> 16) & 0xffu) * a) >> 8) + ((((dst >> 16) & 0xffu) * ia) >> 8);

	return 0xff000000u | (b << 16) | (g << 8) | r;
}

/**
 * Phase-2 alpha compositing, ENABLED by default. It was originally disabled
 * because some Wimp sprite-pool plots (filetype/overlay icons, generated
 * thumbnails) rendered "mirrored" - in hindsight that was almost certainly
 * the plot loop's row-order bug (sprites were treated as bottom-up and every
 * accelerated plot came out vertically flipped; small glyphs read as
 * mirrored), fixed together with the upside-down Pinboard backdrops. Set
 * CoreV5TE_NO_ALPHA_ACCEL to decline alpha plots back to the real OS plotter if
 * artefacts ever reappear. Checked once and cached.
 */
static int
sprite_alpha_disabled(void)
{
	static int cached = -1;

	if (cached < 0) {
		cached = getenv("CoreV5TE_NO_ALPHA_ACCEL") != NULL;
	}
	return cached;
}

/**
 * The accelerated PutSpriteScaled. Returns 1 if fully handled.
 */
static int
sprite_put_scaled(void)
{
	GCardMode m;
	uint32_t r0 = arm.reg[0];
	uint32_t area = arm.reg[1];
	uint32_t id = arm.reg[2];
	int32_t x_os = (int32_t) arm.reg[3];
	int32_t y_os = (int32_t) arm.reg[4];
	uint32_t action = arm.reg[5];
	uint32_t factors = arm.reg[6];
	uint32_t trans = arm.reg[7];
	uint32_t hdr, mode, image_off, src_base;
	uint32_t mask_base = 0, mask_stride = 0;
	int has_alpha = 0;
	int src_w, src_h, stype;
	uint32_t xeig, yeig, stride, screenstart, screenphys, fb_off;
	int32_t gwl, gwb, gwr, gwt, orgx, orgy;
	int64_t dw, dh;
	int32_t dest_left, dest_bottom_px, dest_top;
	int32_t clip_l, clip_r, clip_t, clip_b, row, col;
	uint32_t xmul = 1, ymul = 1, xdiv = 1, ydiv = 1;

	if (machine.model != Model_RPCCoreV5TE || !graphics_card_active() ||
	    gcard_vram == NULL) {
		DECLINE("card inactive");
	}
#if SPRITE_DIAG
	sprite_diag(r0);
#endif
	/* PutSpriteTransformed is also used by Pinboard after ColourTrans has
	   selected a table for a true-colour sprite.  In a matching 32bpp mode the
	   table is an identity conversion; declining it sends the large backdrop
	   through SpriteExtend's compiled plotter (and its speculative end read).
	   Keep colour-mapped/old-format plots on the guest path. */
	const uint32_t op = r0 & 0xffu;
	if (trans != 0 && op != SpriteReason_PutTransformed) {
		DECLINE("translation table");
	}

	/* Locate the sprite header */
	hdr = sprite_locate(r0, area, id);
	if (hdr == 0) {
		DECLINE("system sprite area / not found");
	}

	mode = mem_read32(hdr + SPR_MODE);
	stype = sprite_type(mode);
	if (stype != SPRTYPE_32BPP) {
		DECLINE("not 32bpp");
	}
	image_off = mem_read32(hdr + SPR_IMAGE);
	if (image_off != SPR_HDR_SIZE) {
		DECLINE("palette present");       /* 32bpp+palette: unusual */
	}
	src_w = (int) mem_read32(hdr + SPR_WIDTH) + 1;   /* 1 pixel/word */
	src_h = (int) mem_read32(hdr + SPR_HEIGHT) + 1;
	if (src_w < 1 || src_h < 1 || src_w > 16384 || src_h > 16384) {
		DECLINE("bad sprite size");
	}
	src_base = hdr + image_off;

	/* Mask / alpha determination. mask_off == image_off (or 0) means no
	   mask (opaque plot, phase 1). Otherwise bit 31 of the mode word (the
	   wide-mask flag) selects an 8-bit alpha plane (composited here) vs a
	   1bpp on/off mask (declined for now - none occur on this desktop). */
	{
		const uint32_t mask_off = mem_read32(hdr + SPR_MASK);

		if (mask_off == image_off || mask_off == 0) {
			if (action != 0) {
				DECLINE("plot action");   /* only plain overwrite */
			}
		} else if ((mode >> 31) & 1) {
			/* 8-bit alpha in a separate plane: 1 byte/pixel, rows padded
			   to a word, top row first like the image, no left-hand wastage.
			   The GCOL action (low 3 bits of R5) must be plain overwrite;
			   the Wimp passes &18 here (higher bits are benign flags). */
			if (sprite_alpha_disabled()) {
				DECLINE("alpha (phase 2 off)");
			}
			if ((action & 7u) != 0) {
				DECLINE("plot action (alpha)");
			}
			if (mem_read32(hdr + SPR_LEFTBIT) != 0) {
				DECLINE("alpha left wastage");
			}
			has_alpha = 1;
			mask_base = hdr + mask_off;
			mask_stride = ((uint32_t) src_w + 3u) & ~3u;
		} else {
			DECLINE("1bpp mask");             /* phase 2b */
		}
	}

	/* --- screen-target validation (mirrors jpeg_accel) --- */
	graphics_card_latch(&m);
	stride = (uint32_t) m.stride;
	if (mem_read32(VDWS + VDWS_XWindLimit) != (uint32_t) (m.width - 1) ||
	    mem_read32(VDWS + VDWS_YWindLimit) != (uint32_t) (m.height - 1) ||
	    mem_read32(VDWS + VDWS_LineLength) != stride) {
		DECLINE("workspace geometry");
	}
	xeig = mem_read32(VDWS + VDWS_XEigFactor);
	yeig = mem_read32(VDWS + VDWS_YEigFactor);
	if (xeig > 3 || yeig > 3) {
		DECLINE("eig factors");
	}
	screenstart = mem_read32(VDWS + VDWS_ScreenStart);
	if (!cp15_peek_translate(screenstart, &screenphys)) {
		DECLINE("screen unmapped");
	}
	if (screenphys < GCARD_FB_PHYS ||
	    screenphys >= GCARD_FB_PHYS + GCARD_VRAM_SIZE) {
		DECLINE("output not on card");
	}
	fb_off = screenphys - GCARD_FB_PHYS;
	if ((uint64_t) fb_off + (uint64_t) stride * m.height > GCARD_VRAM_SIZE) {
		return 0;
	}
	gwl = (int32_t) mem_read32(VDWS + VDWS_GWLCol);
	gwb = (int32_t) mem_read32(VDWS + VDWS_GWBRow);
	gwr = (int32_t) mem_read32(VDWS + VDWS_GWRCol);
	gwt = (int32_t) mem_read32(VDWS + VDWS_GWTRow);
	if (gwl < 0 || gwr >= m.width || gwb < 0 || gwt >= m.height ||
	    gwl > gwr || gwb > gwt) {
		return 0;
	}
	orgx = (int32_t) mem_read32(VDWS + VDWS_OrgX);
	orgy = (int32_t) mem_read32(VDWS + VDWS_OrgY);

	/* Scale factors (r6 = 0 means 1:1) */
	if (factors != 0) {
		xmul = mem_read32(factors + 0);
		ymul = mem_read32(factors + 4);
		xdiv = mem_read32(factors + 8);
		ydiv = mem_read32(factors + 12);
		if (xmul == 0 || ymul == 0 || xdiv == 0 || ydiv == 0 ||
		    xmul > 0x10000 || ymul > 0x10000 ||
		    xdiv > 0x10000 || ydiv > 0x10000) {
			return 0;
		}
	}

	/* Destination rectangle in screen pixels (bottom-left anchored) */
	dw = ((int64_t) src_w * xmul) / xdiv;
	dh = ((int64_t) src_h * ymul) / ydiv;
	if (dw <= 0 || dh <= 0 || dw > 32768 || dh > 32768) {
		DECLINE("bad dest size");
	}
	dest_left = (x_os + orgx) >> xeig;
	dest_bottom_px = (y_os + orgy) >> yeig;
	dest_top = m.height - dest_bottom_px - (int32_t) dh;

	/* Clip to the graphics window (its rows are bottom-up) */
	{
		const int32_t gw_top = m.height - 1 - gwt;
		const int32_t gw_bot = m.height - 1 - gwb;

		clip_l = dest_left > gwl ? dest_left : gwl;
		clip_r = (dest_left + (int32_t) dw - 1) < gwr ? (dest_left + (int32_t) dw - 1) : gwr;
		clip_t = dest_top > gw_top ? dest_top : gw_top;
		clip_b = (dest_top + (int32_t) dh - 1) < gw_bot ? (dest_top + (int32_t) dh - 1) : gw_bot;
	}
	if (clip_l > clip_r || clip_t > clip_b) {
		arm.reg[cpsr] &= ~VFLAG;          /* fully clipped: a no-op plot */
		return 1;
	}

	/* Nearest-neighbour scaled copy, sprite (top row first) -> VRAM.
	   Sprite pixel is TBGR (R low) = the card's XRGB (R low), so the
	   word copies straight across (top byte forced opaque). For alpha
	   sprites each pixel is composited over the current framebuffer using
	   SpriteExtend's exact blend (see sprite_alpha_blend). */
	{
		uint8_t *vram = (uint8_t *) gcard_vram;
		const uint32_t src_stride = (uint32_t) src_w * 4;
		const uint32_t sx_step = (uint32_t) (((uint64_t) src_w << 16) / (uint64_t) dw);
		const uint32_t sy_step = (uint32_t) (((uint64_t) src_h << 16) / (uint64_t) dh);

		for (row = clip_t; row <= clip_b; row++) {
			/* dest row within the plotted rectangle, top-down */
			const int32_t dy = row - dest_top;
			/* sprite row: sprite pixel data is stored TOP row first
			   (same order as screen memory - GetSprite is a screen
			   copy), so dest top-down maps straight to sprite rows.
			   The old "flip Y" here rendered every accelerated plot
			   upside down (seen as inverted Pinboard backdrops). */
			uint32_t sy = (uint32_t) (((int64_t) dy * sy_step) >> 16);
			uint32_t srow;
			uint32_t *out;

			if (sy >= (uint32_t) src_h) {
				sy = (uint32_t) src_h - 1;
			}
			srow = sy;
			out = (uint32_t *) (vram + fb_off + (size_t) row * stride);

			for (col = clip_l; col <= clip_r; col++) {
				const int32_t dx = col - dest_left;
				uint32_t sx = (uint32_t) (((int64_t) dx * sx_step) >> 16);
				uint32_t px;

				if (sx >= (uint32_t) src_w) {
					sx = (uint32_t) src_w - 1;
				}
				px = mem_read32(src_base + srow * src_stride + sx * 4);
				if (has_alpha) {
					const uint32_t mval =
					    mem_read8(mask_base + srow * mask_stride + sx);

					if (mval == 0) {
						continue;         /* transparent: leave dst */
					}
					out[col] = sprite_alpha_blend(px, out[col], mval);
				} else {
					out[col] = px | 0xff000000u;
				}
			}
		}
	}

	/* Log the first accelerated plot of each kind only - sprites plot on
	   every desktop redraw, so a per-plot log would flood Emulatorlog. */
	{
		static int announced_opaque = 0;
		static int announced_alpha = 0;

		if (has_alpha && !announced_alpha) {
			announced_alpha = 1;
			Emulatorlog("sprite_accel: alpha active (first plot %dx%d -> %dx%d)\n",
			       src_w, src_h, (int) dw, (int) dh);
		} else if (!has_alpha && !announced_opaque) {
			announced_opaque = 1;
			Emulatorlog("sprite_accel: active (first plot %dx%d -> %dx%d)\n",
			       src_w, src_h, (int) dw, (int) dh);
		}
	}

	arm.reg[cpsr] &= ~VFLAG;
	return 1;
}

int
sprite_accel_swi(uint32_t swinum)
{
	static int enabled = -1;

	/* Opaque sprite acceleration (phase 1) is ON by default; the phase-2
	   alpha path is gated separately (see sprite_alpha_disabled).
	   CoreV5TE_NO_SPRITE_ACCEL disables the whole accelerator for A/B testing. */
	if (enabled < 0) {
		enabled = getenv("CoreV5TE_NO_SPRITE_ACCEL") == NULL;
	}
	if (!enabled) {
		return 0;
	}
	if (swinum != OS_SPRITEOP) {
		return 0;
	}
	if ((arm.reg[0] & 0xffu) == SpriteReason_PutScaled ||
	    (arm.reg[0] & 0xffu) == SpriteReason_PutTransformed) {
		return sprite_put_scaled();
	}
	return 0;
}
