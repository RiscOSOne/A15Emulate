/*
  Virtual CoreV5TE Box - accelerated JPEG plotting
  Copyright (C) 2026 Martin Eastwood
*/

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "CoreV5TE.h"
#include "arm.h"
#include "mem.h"
#include "cp15.h"
#include "graphics_card.h"
#include "jpeg_accel.h"

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_NO_STDIO
#include "stb_image.h"

/* SpriteExtend JPEG SWI chunk offsets */
#define JPEG_SWI_BASE            0x49980u
#define JPEG_PlotScaled          2
#define JPEG_PDriverIntercept    6

/* RISC OS 5 VDU driver workspace (IOMD build: ZeroPage = 0, workspace
   at the legacy fixed address) and field offsets, 5.31 kernel layout.
   All values read from these are validated before use. */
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

/* JPEG_PlotScaled r5 flag bits we cannot honour */
#define JPEG_FLAG_COLOURMAP    (1u << 3)
#define JPEG_FLAG_TRANSLUCENCY (0xffu << 4)

static int pdriver_intercepting = 0;
static int decline_logs = 0;

/* Log the first few declines so silent fallbacks are diagnosable */
#define DECLINE(reason) do { \
	if (decline_logs < 16) { \
		decline_logs++; \
		Emulatorlog("jpeg_accel: declined (%s)\n", reason); \
	} \
	return 0; \
} while (0)

/**
 * The accelerated JPEG_PlotScaled. Returns 1 if fully handled.
 */
static int
jpeg_plot_scaled(void)
{
	GCardMode m;
	uint32_t xeig, yeig, stride, screenstart, screenphys;
	int32_t orgx, orgy, gwl, gwb, gwr, gwt;
	int32_t x_os, y_os;
	uint32_t jpeg_ptr, jpeg_len, scale_ptr, flags;
	uint32_t xmul = 1, ymul = 1, xdiv = 1, ydiv = 1;
	uint8_t *jpeg_buf;
	uint8_t *rgb;
	int jw, jh, jn;
	int64_t dw, dh;
	int32_t dest_left, dest_bottom_px, dest_top;
	int32_t clip_l, clip_r, clip_t, clip_b;
	int32_t gw_top, gw_bot;
	uint32_t fb_off;
	int32_t row, col;
	struct timespec t0, t1;

	if (machine.model != Model_RPCCoreV5TE || !graphics_card_active() ||
	    pdriver_intercepting || gcard_vram == NULL) {
		DECLINE("card inactive or printing");
	}

	/* Flags: dither bits (0/1) are no-ops at 32bpp; anything else is
	   for the software path */
	flags = arm.reg[5];
	if ((flags & ~3u) != 0) {
		DECLINE("flags");
	}

	graphics_card_latch(&m);
	stride = (uint32_t) m.stride;

	/* Validate the VDU workspace against the live card mode; any
	   mismatch (including sprite redirection) -> decline */
	if (mem_read32(VDWS + VDWS_XWindLimit) != (uint32_t) (m.width - 1) ||
	    mem_read32(VDWS + VDWS_YWindLimit) != (uint32_t) (m.height - 1) ||
	    mem_read32(VDWS + VDWS_LineLength) != stride) {
		DECLINE("workspace geometry mismatch");
	}
	xeig = mem_read32(VDWS + VDWS_XEigFactor);
	yeig = mem_read32(VDWS + VDWS_YEigFactor);
	if (xeig > 3 || yeig > 3) {
		DECLINE("eig factors");
	}

	/* Output must physically target card VRAM (kills redirection to
	   a screen-sized sprite, and handles screen banking correctly) */
	screenstart = mem_read32(VDWS + VDWS_ScreenStart);
	if (!cp15_peek_translate(screenstart, &screenphys)) {
		DECLINE("screen unmapped");
	}
	if (screenphys < GCARD_FB_PHYS ||
	    screenphys >= GCARD_FB_PHYS + GCARD_VRAM_SIZE) {
		DECLINE("output not on the card (redirected?)");
	}
	fb_off = screenphys - GCARD_FB_PHYS;
	if ((uint64_t) fb_off + (uint64_t) stride * m.height > GCARD_VRAM_SIZE) {
		return 0;
	}

	/* Graphics window (internal = pixels, bottom-up rows) and origin */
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

	/* Arguments */
	jpeg_ptr = arm.reg[0];
	x_os = (int32_t) arm.reg[1];
	y_os = (int32_t) arm.reg[2];
	scale_ptr = arm.reg[3];
	jpeg_len = arm.reg[4];
	if (jpeg_len < 16 || jpeg_len > 64u * 1024 * 1024) {
		DECLINE("length");
	}
	if (scale_ptr != 0) {
		xmul = mem_read32(scale_ptr);
		ymul = mem_read32(scale_ptr + 4);
		xdiv = mem_read32(scale_ptr + 8);
		ydiv = mem_read32(scale_ptr + 12);
		if (xmul == 0 || ymul == 0 || xdiv == 0 || ydiv == 0 ||
		    xmul > 0x10000 || ymul > 0x10000 ||
		    xdiv > 0x10000 || ydiv > 0x10000) {
			return 0;
		}
	}

	clock_gettime(CLOCK_MONOTONIC, &t0);

	/* Copy the JPEG out of guest memory */
	jpeg_buf = malloc(jpeg_len);
	if (jpeg_buf == NULL) {
		return 0;
	}
	{
		uint32_t i;

		for (i = 0; i + 4 <= jpeg_len; i += 4) {
			const uint32_t w = mem_read32(jpeg_ptr + i);

			jpeg_buf[i] = (uint8_t) w;
			jpeg_buf[i + 1] = (uint8_t) (w >> 8);
			jpeg_buf[i + 2] = (uint8_t) (w >> 16);
			jpeg_buf[i + 3] = (uint8_t) (w >> 24);
		}
		for (; i < jpeg_len; i++) {
			jpeg_buf[i] = (uint8_t) mem_read8(jpeg_ptr + i);
		}
	}
	if (jpeg_buf[0] != 0xff || jpeg_buf[1] != 0xd8) {
		free(jpeg_buf);
		return 0;
	}

	/* Host-side decode */
	rgb = stbi_load_from_memory(jpeg_buf, (int) jpeg_len, &jw, &jh, &jn, 3);
	free(jpeg_buf);
	if (rgb == NULL || jw <= 0 || jh <= 0) {
		if (rgb != NULL) {
			stbi_image_free(rgb);
		}
		return 0;
	}

	/* Destination rectangle in screen pixels (sprite-style scale
	   factors; bottom-left anchored, like sprite plots) */
	dw = ((int64_t) jw * xmul) / xdiv;
	dh = ((int64_t) jh * ymul) / ydiv;
	if (dw <= 0 || dh <= 0 || dw > 32768 || dh > 32768) {
		stbi_image_free(rgb);
		return 0;
	}
	dest_left = (x_os + orgx) >> xeig;
	dest_bottom_px = (y_os + orgy) >> yeig;
	dest_top = m.height - dest_bottom_px - (int32_t) dh; /* top-down row */

	/* Clip to the graphics window (convert its rows to top-down) */
	gw_top = m.height - 1 - gwt;
	gw_bot = m.height - 1 - gwb;
	clip_l = dest_left > gwl ? dest_left : gwl;
	clip_r = (dest_left + (int32_t) dw - 1) < gwr ? (dest_left + (int32_t) dw - 1) : gwr;
	clip_t = dest_top > gw_top ? dest_top : gw_top;
	clip_b = (dest_top + (int32_t) dh - 1) < gw_bot ? (dest_top + (int32_t) dh - 1) : gw_bot;

	if (clip_l > clip_r || clip_t > clip_b) {
		stbi_image_free(rgb);
		/* Fully clipped: still a successful no-op plot */
		arm.reg[cpsr] &= ~VFLAG;
		return 1;
	}

	/* Bilinear scale + convert to XRGB (R in the low byte) directly
	   into card VRAM */
	{
		uint8_t *vram = (uint8_t *) gcard_vram;
		/* 16.16 fixed-point source steps */
		const uint32_t sx_step = (uint32_t) (((uint64_t) jw << 16) / (uint64_t) dw);
		const uint32_t sy_step = (uint32_t) (((uint64_t) jh << 16) / (uint64_t) dh);

		for (row = clip_t; row <= clip_b; row++) {
			const uint32_t sy_fx = (uint32_t) (row - dest_top) * sy_step;
			uint32_t sy0 = sy_fx >> 16;
			const uint32_t fy = (sy_fx >> 8) & 0xff;
			uint32_t sy1 = sy0 + 1;
			const uint8_t *r0p;
			const uint8_t *r1p;
			uint32_t *out;

			if (sy0 >= (uint32_t) jh) {
				sy0 = (uint32_t) jh - 1;
			}
			if (sy1 >= (uint32_t) jh) {
				sy1 = (uint32_t) jh - 1;
			}
			r0p = rgb + (size_t) sy0 * jw * 3;
			r1p = rgb + (size_t) sy1 * jw * 3;
			out = (uint32_t *) (vram + fb_off + (size_t) row * stride);

			for (col = clip_l; col <= clip_r; col++) {
				const uint32_t sx_fx = (uint32_t) (col - dest_left) * sx_step;
				uint32_t sx0 = sx_fx >> 16;
				const uint32_t fx = (sx_fx >> 8) & 0xff;
				uint32_t sx1 = sx0 + 1;
				const uint8_t *p00;
				const uint8_t *p01;
				const uint8_t *p10;
				const uint8_t *p11;
				uint32_t r, g, b;

				if (sx0 >= (uint32_t) jw) {
					sx0 = (uint32_t) jw - 1;
				}
				if (sx1 >= (uint32_t) jw) {
					sx1 = (uint32_t) jw - 1;
				}
				p00 = r0p + sx0 * 3;
				p01 = r0p + sx1 * 3;
				p10 = r1p + sx0 * 3;
				p11 = r1p + sx1 * 3;

				{
					const uint32_t w00 = (256 - fx) * (256 - fy);
					const uint32_t w01 = fx * (256 - fy);
					const uint32_t w10 = (256 - fx) * fy;
					const uint32_t w11 = fx * fy;

					r = (p00[0] * w00 + p01[0] * w01 + p10[0] * w10 + p11[0] * w11) >> 16;
					g = (p00[1] * w00 + p01[1] * w01 + p10[1] * w10 + p11[1] * w11) >> 16;
					b = (p00[2] * w00 + p01[2] * w01 + p10[2] * w10 + p11[2] * w11) >> 16;
				}

				out[col] = r | (g << 8) | (b << 16);
			}
		}
	}

	stbi_image_free(rgb);

	clock_gettime(CLOCK_MONOTONIC, &t1);
	Emulatorlog("jpeg_accel: %dx%d -> %dx%d px in %.1f ms\n", jw, jh,
	       (int) dw, (int) dh,
	       (t1.tv_sec - t0.tv_sec) * 1000.0 + (t1.tv_nsec - t0.tv_nsec) / 1e6);

	/* All registers preserved, V clear = success */
	arm.reg[cpsr] &= ~VFLAG;
	return 1;
}

int
jpeg_accel_swi(uint32_t swinum)
{
	switch (swinum - JPEG_SWI_BASE) {
	case JPEG_PDriverIntercept:
		/* Observe only - SpriteExtend must still see this */
		pdriver_intercepting = (int) (arm.reg[0] & 1);
		return 0;

	case JPEG_PlotScaled:
		return jpeg_plot_scaled();
	}

	return 0;
}
