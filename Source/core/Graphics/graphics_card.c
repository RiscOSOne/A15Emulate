/*
  Virtual CoreV5TE Box - CoreV5TEGraphics card (emulated graphics podule)
*/

#include <string.h>

#include "CoreV5TE.h"
#include "podules.h"
#include "graphics_card.h"
#include "corev5te_net.h"
#include "mem.h"
#include "cp15.h"

/* RISC OS VDU workspace: ScreenStart holds the logical address the OS is
   currently rendering the screen into. */
#define VDU_WORKSPACE      0x1000u
#define VDWS_SCREENSTART   0x0c0u

/* Register offsets within the card's EASI slot (contract v1) */
#define GCARD_REG_ID        0x00
#define GCARD_REG_VERSION   0x04
#define GCARD_REG_VRAM_SIZE 0x08
#define GCARD_REG_FB_PHYS   0x0c
#define GCARD_REG_CTRL      0x10
#define GCARD_REG_STATUS    0x14
#define GCARD_REG_WIDTH     0x18
#define GCARD_REG_HEIGHT    0x1c
#define GCARD_REG_STRIDE    0x20
#define GCARD_REG_FORMAT    0x24
/* Hardware pointer (contract v1.1) */
#define GCARD_REG_PTR_CTRL   0x28
#define GCARD_REG_PTR_X      0x2c
#define GCARD_REG_PTR_Y      0x30
#define GCARD_REG_PTR_SHAPE  0x34
#define GCARD_REG_PTR_WIDTH  0x38
#define GCARD_REG_PTR_HEIGHT 0x3c
#define GCARD_REG_PTR_PAL1   0x40
#define GCARD_REG_PTR_PAL2   0x44
#define GCARD_REG_PTR_PAL3   0x48
/* Display start + blit engine (contract v1.2) */
#define GCARD_REG_FB_OFFSET   0x4c
#define GCARD_REG_BLIT_SRC    0x50
#define GCARD_REG_BLIT_DST    0x54
#define GCARD_REG_BLIT_WBYTES 0x58
#define GCARD_REG_BLIT_ROWS   0x5c
#define GCARD_REG_BLIT_STRIDE 0x60
#define GCARD_REG_BLIT_FILL   0x64
#define GCARD_REG_BLIT_GO     0x68

/* CoreV5TENet error block scratch (contract v1.3) */
#define GCARD_REG_NET_ERRBLK  0x6c

/* Host display mode (contract v1.4, read-only). The emulator publishes the
   host monitor's native mode here; the driver reads it at init and switches
   the desktop to it. This replaces writing an MDF entry and a WimpMode into
   the guest's !Boot - that coupling broke whenever the user changed !Boot,
   ROM or boot device, and could not adapt to the machine it shipped to. */
#define GCARD_REG_HOST_W      0x70
#define GCARD_REG_HOST_H      0x74
#define GCARD_REG_HOST_HZ     0x78

#define GCARD_BLIT_COPY 1u
#define GCARD_BLIT_FILL 2u

#define GCARD_CTRL_ENABLE       0x1u
#define GCARD_CTRL_VSYNC_IRQ_EN 0x2u
#define GCARD_STATUS_VSYNC      0x1u
#define GCARD_PTR_CTRL_ENABLE   0x1u

/* Geometry limits (contract v1) */
#define GCARD_MIN_DIM      16
#define GCARD_MAX_WIDTH    4096
#define GCARD_MAX_HEIGHT   2560
#define GCARD_PTR_MAX_H    256

/* Card register state. Global (not static) so it can be inspected and
   driven from a debugger during bring-up. */
struct gcard_regs {
	uint32_t ctrl;
	uint32_t status;
	uint32_t width;
	uint32_t height;
	uint32_t stride;
	uint32_t format;
	/* Hardware pointer (contract v1.1) */
	uint32_t ptr_ctrl;
	uint32_t ptr_x;
	uint32_t ptr_y;
	uint32_t ptr_shape;
	uint32_t ptr_width;
	uint32_t ptr_height;
	uint32_t ptr_pal[3];
	/* Display start + blit engine (contract v1.2) */
	uint32_t fb_offset;
	uint32_t blit_src;
	uint32_t blit_dst;
	uint32_t blit_wbytes;
	uint32_t blit_rows;
	uint32_t blit_stride;
	uint32_t blit_fill;
	/* Host display mode (contract v1.4) */
	uint32_t host_w;
	uint32_t host_h;
	uint32_t host_hz;
} gcard_regs;

static podule *gcard_poduleinfo = NULL;

/**
 * Reset the card registers to their power-on defaults (contract v1).
 * Framebuffer contents are deliberately not touched here - they are
 * cleared once at first allocation (mem.c) and preserved across resets.
 */
static void
gcard_regs_reset(void)
{
	gcard_regs.ctrl = 0;
	gcard_regs.status = 0;
	gcard_regs.width = 640;
	gcard_regs.height = 480;
	gcard_regs.stride = 2560;
	gcard_regs.format = 0;

	/* Hardware pointer off, default RISC OS-ish palette (&00BBGGRR) */
	gcard_regs.ptr_ctrl = 0;
	gcard_regs.ptr_x = 0;
	gcard_regs.ptr_y = 0;
	gcard_regs.ptr_shape = 0;
	gcard_regs.ptr_width = 8;
	gcard_regs.ptr_height = 0;
	gcard_regs.ptr_pal[0] = 0x00ffff00; /* cyan-ish */
	gcard_regs.ptr_pal[1] = 0x000000ff; /* red */
	gcard_regs.ptr_pal[2] = 0x00000000; /* black */

	/* Display start + blit engine inert */
	gcard_regs.fb_offset = 0;
	gcard_regs.blit_src = 0;
	gcard_regs.blit_dst = 0;
	gcard_regs.blit_wbytes = 0;
	gcard_regs.blit_rows = 0;
	gcard_regs.blit_stride = 0;
	gcard_regs.blit_fill = 0;
}

/**
 * Execute a blit operation (BLIT_GO write). Runs synchronously on the
 * emulated CPU's thread at host speed - this is the entire point of
 * the engine: a row-wise memmove/fill here replaces millions of
 * emulated ARM instructions.
 *
 * Overlapping copies behave like memmove: row order is chosen by the
 * direction of the move and memmove handles overlap within a row.
 * Out-of-range operations are ignored (defensive; the driver computes
 * offsets from kernel-clipped rectangles).
 */
static void
gcard_blit(uint32_t op)
{
	const uint32_t wbytes = gcard_regs.blit_wbytes;
	const uint32_t rows = gcard_regs.blit_rows;
	const uint32_t stride = gcard_regs.blit_stride;
	uint8_t *vram = (uint8_t *) gcard_vram;
	uint32_t r;

	if (vram == NULL || wbytes == 0 || rows == 0 || stride < wbytes) {
		return;
	}
	/* Both rectangles must lie fully within VRAM */
	{
		const uint64_t span = (uint64_t) (rows - 1) * stride + wbytes;

		if ((uint64_t) gcard_regs.blit_dst + span > GCARD_VRAM_SIZE) {
			return;
		}
		if (op == GCARD_BLIT_COPY &&
		    (uint64_t) gcard_regs.blit_src + span > GCARD_VRAM_SIZE) {
			return;
		}
	}

	switch (op) {
	case GCARD_BLIT_COPY:
		if (gcard_regs.blit_dst > gcard_regs.blit_src) {
			/* Downward move: copy rows bottom-up */
			for (r = rows; r-- > 0; ) {
				memmove(vram + gcard_regs.blit_dst + (size_t) r * stride,
				        vram + gcard_regs.blit_src + (size_t) r * stride,
				        wbytes);
			}
		} else {
			for (r = 0; r < rows; r++) {
				memmove(vram + gcard_regs.blit_dst + (size_t) r * stride,
				        vram + gcard_regs.blit_src + (size_t) r * stride,
				        wbytes);
			}
		}
		break;

	case GCARD_BLIT_FILL: {
		const uint32_t fill = gcard_regs.blit_fill;
		const uint32_t wpix = wbytes >> 2;

		for (r = 0; r < rows; r++) {
			uint32_t *row = (uint32_t *) (vram + gcard_regs.blit_dst + (size_t) r * stride);
			uint32_t x;

			for (x = 0; x < wpix; x++) {
				row[x] = fill;
			}
		}
		break;
	}
	}
}

/**
 * 32-bit read of the card's register window (EASI space).
 */
static uint32_t
gcard_readl(podule *p, PoduleIoType io_type, uint32_t addr)
{
	NOT_USED(p);

	if (io_type != PODULE_IO_TYPE_EASI) {
		return 0xffffffff;
	}

	switch (addr & 0xfff) {
	case GCARD_REG_ID:        return GCARD_ID;
	case GCARD_REG_VERSION:   return GCARD_VERSION;
	case GCARD_REG_VRAM_SIZE: return GCARD_VRAM_SIZE;
	case GCARD_REG_FB_PHYS:   return GCARD_FB_PHYS;
	case GCARD_REG_CTRL:      return gcard_regs.ctrl;
	case GCARD_REG_STATUS:    return gcard_regs.status;
	case GCARD_REG_WIDTH:     return gcard_regs.width;
	case GCARD_REG_HEIGHT:    return gcard_regs.height;
	case GCARD_REG_STRIDE:    return gcard_regs.stride;
	case GCARD_REG_FORMAT:    return gcard_regs.format;

	case GCARD_REG_PTR_CTRL:   return gcard_regs.ptr_ctrl;
	case GCARD_REG_PTR_X:      return gcard_regs.ptr_x;
	case GCARD_REG_PTR_Y:      return gcard_regs.ptr_y;
	case GCARD_REG_PTR_SHAPE:  return gcard_regs.ptr_shape;
	case GCARD_REG_PTR_WIDTH:  return gcard_regs.ptr_width;
	case GCARD_REG_PTR_HEIGHT: return gcard_regs.ptr_height;
	case GCARD_REG_PTR_PAL1:   return gcard_regs.ptr_pal[0];
	case GCARD_REG_PTR_PAL2:   return gcard_regs.ptr_pal[1];
	case GCARD_REG_PTR_PAL3:   return gcard_regs.ptr_pal[2];

	case GCARD_REG_FB_OFFSET:   return gcard_regs.fb_offset;
	case GCARD_REG_BLIT_SRC:    return gcard_regs.blit_src;
	case GCARD_REG_BLIT_DST:    return gcard_regs.blit_dst;
	case GCARD_REG_BLIT_WBYTES: return gcard_regs.blit_wbytes;
	case GCARD_REG_BLIT_ROWS:   return gcard_regs.blit_rows;
	case GCARD_REG_BLIT_STRIDE: return gcard_regs.blit_stride;
	case GCARD_REG_BLIT_FILL:   return gcard_regs.blit_fill;
	case GCARD_REG_BLIT_GO:     return 0;

	case GCARD_REG_NET_ERRBLK:  return 0;

	case GCARD_REG_HOST_W:      return gcard_regs.host_w;
	case GCARD_REG_HOST_H:      return gcard_regs.host_h;
	case GCARD_REG_HOST_HZ:     return gcard_regs.host_hz;
	}
	return 0;
}

/**
 * Publish the host monitor's native mode (contract v1.4). Called by the GUI
 * once the host display is known. Survives machine reset deliberately: the
 * host monitor does not change when the guest reboots, and the driver reads
 * these registers early in its init.
 */
void
graphics_card_set_host_mode(int width, int height, int hz)
{
	gcard_regs.host_w = (uint32_t) width;
	gcard_regs.host_h = (uint32_t) height;
	gcard_regs.host_hz = (uint32_t) hz;

	Emulatorlog("graphics_card: host display mode published as %dx%d@%dHz\n",
	       width, height, hz);
}

/**
 * Read back what graphics_card_set_host_mode() last stashed. Returns non-zero
 * if the front-end has published a size; 0 if width/height are unset. Used by
 * the ROM's EDID-injection path (romload.c romload_inject_edid) so RISC OS
 * auto-detects the host monitor's native mode via the driver's EDID query.
 * Any pointer may be NULL if the caller doesn't want that field.
 */
int
graphics_card_get_host_mode(int *width, int *height, int *hz)
{
	if (gcard_regs.host_w == 0 || gcard_regs.host_h == 0) {
		return 0;
	}
	if (width)  *width  = (int) gcard_regs.host_w;
	if (height) *height = (int) gcard_regs.host_h;
	if (hz)     *hz     = (int) gcard_regs.host_hz;
	return 1;
}

/**
 * 32-bit write to the card's register window (EASI space).
 * Out-of-range values are clamped or ignored per the contract.
 */
static void
gcard_writel(podule *p, PoduleIoType io_type, uint32_t addr, uint32_t val)
{
	NOT_USED(p);

	if (io_type != PODULE_IO_TYPE_EASI) {
		return;
	}

	switch (addr & 0xfff) {
	case GCARD_REG_CTRL:
		gcard_regs.ctrl = val & (GCARD_CTRL_ENABLE | GCARD_CTRL_VSYNC_IRQ_EN);
		if ((gcard_regs.ctrl & GCARD_CTRL_VSYNC_IRQ_EN) == 0 &&
		    gcard_poduleinfo != NULL) {
			gcard_regs.status &= ~GCARD_STATUS_VSYNC;
			podule_irq_lower(gcard_poduleinfo);
		}
		break;

	case GCARD_REG_STATUS:
		/* Write-1-to-clear; clearing VSYNC drops the IRQ line */
		if (val & GCARD_STATUS_VSYNC) {
			gcard_regs.status &= ~GCARD_STATUS_VSYNC;
			if (gcard_poduleinfo != NULL) {
				podule_irq_lower(gcard_poduleinfo);
			}
		}
		break;

	case GCARD_REG_WIDTH:
		if (val >= GCARD_MIN_DIM && val <= GCARD_MAX_WIDTH) {
			gcard_regs.width = val;
		}
		break;

	case GCARD_REG_HEIGHT:
		if (val >= GCARD_MIN_DIM && val <= GCARD_MAX_HEIGHT) {
			gcard_regs.height = val;
		}
		break;

	case GCARD_REG_STRIDE:
		if (val >= 4 && val <= GCARD_VRAM_SIZE) {
			gcard_regs.stride = val;
		}
		break;

	case GCARD_REG_FORMAT:
		/* v1 supports XRGB32 only; unsupported values are ignored */
		if (val == 0) {
			gcard_regs.format = val;
		}
		break;

	case GCARD_REG_PTR_CTRL:
		gcard_regs.ptr_ctrl = val & GCARD_PTR_CTRL_ENABLE;
		break;

	case GCARD_REG_PTR_X:
		gcard_regs.ptr_x = val; /* signed; interpreted at latch */
		break;

	case GCARD_REG_PTR_Y:
		gcard_regs.ptr_y = val;
		break;

	case GCARD_REG_PTR_SHAPE:
		gcard_regs.ptr_shape = val;
		break;

	case GCARD_REG_PTR_WIDTH:
		if (val >= 1 && val <= 8) {
			gcard_regs.ptr_width = val;
		}
		break;

	case GCARD_REG_PTR_HEIGHT:
		if (val <= GCARD_PTR_MAX_H) {
			gcard_regs.ptr_height = val;
		}
		break;

	case GCARD_REG_PTR_PAL1:
		gcard_regs.ptr_pal[0] = val & 0x00ffffffu;
		break;

	case GCARD_REG_PTR_PAL2:
		gcard_regs.ptr_pal[1] = val & 0x00ffffffu;
		break;

	case GCARD_REG_PTR_PAL3:
		gcard_regs.ptr_pal[2] = val & 0x00ffffffu;
		break;

	case GCARD_REG_FB_OFFSET:
		gcard_regs.fb_offset = val & ~3u & (GCARD_VRAM_SIZE - 1);
		break;

	case GCARD_REG_BLIT_SRC:
		gcard_regs.blit_src = val & ~3u & (GCARD_VRAM_SIZE - 1);
		break;

	case GCARD_REG_BLIT_DST:
		gcard_regs.blit_dst = val & ~3u & (GCARD_VRAM_SIZE - 1);
		break;

	case GCARD_REG_BLIT_WBYTES:
		if (val <= GCARD_VRAM_SIZE) {
			gcard_regs.blit_wbytes = val & ~3u;
		}
		break;

	case GCARD_REG_BLIT_ROWS:
		if (val <= GCARD_MAX_HEIGHT * 2) {
			gcard_regs.blit_rows = val;
		}
		break;

	case GCARD_REG_BLIT_STRIDE:
		if (val <= GCARD_VRAM_SIZE) {
			gcard_regs.blit_stride = val & ~3u;
		}
		break;

	case GCARD_REG_BLIT_FILL:
		gcard_regs.blit_fill = val;
		break;

	case GCARD_REG_BLIT_GO:
		gcard_blit(val);
		break;

	case GCARD_REG_NET_ERRBLK:
		corev5te_net_set_errblk(val);
		break;
	}
}

/**
 * Register the card's podule (register window + IRQ line) and reset
 * its registers. CoreV5TE model only - the framebuffer region relies on
 * the CoreV5TE machine's full 32-bit physical decode.
 *
 * Called on machine reset (after podules_reset() has cleared the
 * podule table).
 */
void
graphics_card_reset(void)
{
	gcard_poduleinfo = NULL;
	gcard_regs_reset();

	if (machine.model != Model_RPCCoreV5TE) {
		return;
	}

	gcard_poduleinfo = addpodule(gcard_writel, NULL, NULL,
	                             gcard_readl, NULL, NULL,
	                             NULL, NULL);
	if (gcard_poduleinfo == NULL) {
		Emulatorlog("graphics_card: no free podule slot, card disabled\n");
		return;
	}

	Emulatorlog("graphics_card: CoreV5TEGraphics registered (64MB VRAM at 0x%08x)\n",
	       GCARD_FB_PHYS);
}

/**
 * Latched answer to "is RISC OS's screen actually inside card VRAM?".
 * Written only by graphics_card_update_screen_location() on the machine
 * thread; read from any thread via graphics_card_active().
 */
static volatile int gcard_screen_on_card = 0;

/**
 * Re-evaluate where RISC OS's ScreenStart points. MACHINE THREAD ONLY -
 * this reads guest memory and walks the guest MMU, which is only coherent
 * from the emulation thread. Called once per frame from drawscr().
 *
 * The ENABLE bit alone only says the driver switched the card on - it does
 * not say RISC OS is rendering into it. Those come apart whenever the driver
 * starts the card but the desktop stays on VIDC (SelectDevice never
 * completed, a mode change bounced the output back, or a boot file pins a
 * WimpMode the card never took). Presenting the card on ENABLE alone shows
 * its all-zero framebuffer: a black screen over a machine that is running
 * fine and drawing into VIDC memory the whole time.
 *
 * So ask the authoritative question instead: does ScreenStart translate to a
 * physical address inside card VRAM? This is the same test sprite_accel uses
 * to decide whether a plot can be accelerated.
 */
void
graphics_card_update_screen_location(void)
{
	uint32_t screenstart, screenphys;

	if ((gcard_regs.ctrl & GCARD_CTRL_ENABLE) == 0 ||
	    gcard_vram == NULL || gcard_poduleinfo == NULL) {
		/* Driver disabled the card (or it is gone): back to VIDC. */
		if (gcard_screen_on_card) {
			Emulatorlog("graphics_card: card disabled - display back on VIDC\n");
			gcard_screen_on_card = 0;
		}
		return;
	}

	if (gcard_screen_on_card) {
		/* Sticky. ScreenStart is the VDU driver's OUTPUT target, not
		   the displayed frame: the Wimp routinely points it at RAM
		   (redirected sprite rendering, drag buffers) while the card
		   is still displaying. Re-testing it every frame made the
		   presented image flap between the card and stale VIDC - the
		   "flickering pre-boot text" during window drags. Once the
		   desktop has landed on the card, only the driver disabling
		   the card hands the display back. */
		return;
	}

	screenstart = mem_read32(VDU_WORKSPACE + VDWS_SCREENSTART);
	if (cp15_peek_translate(screenstart, &screenphys) &&
	    screenphys >= GCARD_FB_PHYS &&
	    screenphys < GCARD_FB_PHYS + GCARD_VRAM_SIZE) {
		Emulatorlog("graphics_card: display moved onto the card\n");
		gcard_screen_on_card = 1;
	}
}

/**
 * HAL_CoreV5TE mode programming (CoreV5TE Box 3). Mirrors what a driver would
 * write through the EASI register window, with the same clamping, so the
 * HAL only ever has to know about the HAL device page.
 */
void
graphics_card_hal_set_mode(uint32_t width, uint32_t height, uint32_t stride)
{
	if (width < GCARD_MIN_DIM || width > GCARD_MAX_WIDTH ||
	    height < GCARD_MIN_DIM || height > GCARD_MAX_HEIGHT) {
		return;
	}
	if (stride < width * 4) {
		stride = width * 4;
	}
	if ((uint64_t) stride * height > GCARD_VRAM_SIZE) {
		return;
	}
	gcard_regs.width = width;
	gcard_regs.height = height;
	gcard_regs.stride = stride;
	gcard_regs.format = 0;          /* 32bpp XRGB, the only format */
	Emulatorlog("graphics_card: HAL set mode %ux%u stride %u\n",
	       width, height, stride);
}

void
graphics_card_hal_set_enable(int enable)
{
	if (enable) {
		gcard_regs.ctrl |= GCARD_CTRL_ENABLE;
	} else {
		gcard_regs.ctrl &= ~GCARD_CTRL_ENABLE;
	}
}

void
graphics_card_hal_set_fb_offset(uint32_t offset)
{
	gcard_regs.fb_offset = offset & ~3u & (GCARD_VRAM_SIZE - 1);
}

/**
 * Is the card currently driving the display? Cheap and thread-safe: returns
 * the answer last latched by graphics_card_update_screen_location().
 */
int
graphics_card_active(void)
{
	return (gcard_regs.ctrl & GCARD_CTRL_ENABLE) != 0 &&
	       gcard_vram != NULL &&
	       gcard_poduleinfo != NULL &&
	       gcard_screen_on_card;
}

/**
 * Latch a consistent, bounds-checked snapshot of the current mode.
 * Called by the video code with the vidc mutex held.
 */
void
graphics_card_latch(GCardMode *mode)
{
	uint32_t width = gcard_regs.width;
	uint32_t height = gcard_regs.height;
	uint32_t stride = gcard_regs.stride;

	/* Enforce contract invariants defensively */
	if (stride < width * 4) {
		stride = width * 4;
	}
	if ((uint64_t) stride * height > GCARD_VRAM_SIZE) {
		height = GCARD_VRAM_SIZE / stride;
	}

	/* Display start (contract v1.2): honour FB_OFFSET when the frame
	   still fits inside VRAM, else fall back to the base */
	{
		uint32_t off = gcard_regs.fb_offset;

		if ((uint64_t) off + (uint64_t) stride * height > GCARD_VRAM_SIZE) {
			off = 0;
		}
		mode->fb_base = GCARD_FB_PHYS + off;
	}
	mode->width = (int) width;
	mode->height = (int) height;
	mode->stride = (int) stride;
	mode->format = (int) gcard_regs.format;

	/* Hardware pointer snapshot (contract v1.1). Palette values are
	   &00BBGGRR; convert to the host image format 0xffRRGGBB here so
	   the video thread does no per-pixel conversion. */
	mode->ptr_enabled = (gcard_regs.ptr_ctrl & GCARD_PTR_CTRL_ENABLE) != 0 &&
	                    gcard_regs.ptr_shape != 0 &&
	                    gcard_regs.ptr_height > 0;
	mode->ptr_x = (int32_t) gcard_regs.ptr_x;
	mode->ptr_y = (int32_t) gcard_regs.ptr_y;
	mode->ptr_shape = gcard_regs.ptr_shape;
	mode->ptr_height = (int) gcard_regs.ptr_height;
	{
		int i;

		for (i = 0; i < 3; i++) {
			const uint32_t e = gcard_regs.ptr_pal[i];

			mode->ptr_pal[i] = 0xff000000u |
			                   ((e & 0xffu) << 16) |   /* R */
			                   (e & 0xff00u) |          /* G */
			                   ((e >> 16) & 0xffu);     /* B */
		}
	}
}

/**
 * Per-frame vertical sync: set the status bit and raise the podule IRQ
 * if the driver asked for vsync interrupts.
 * Called by the video code once per emulated frame while the card is
 * active.
 */
void
graphics_card_vsync(void)
{
	if ((gcard_regs.ctrl & GCARD_CTRL_VSYNC_IRQ_EN) != 0 &&
	    gcard_poduleinfo != NULL) {
		gcard_regs.status |= GCARD_STATUS_VSYNC;
		podule_irq_raise(gcard_poduleinfo);
	}
}
