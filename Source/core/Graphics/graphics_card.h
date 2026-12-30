/*
  Virtual CoreV5TE Box - CoreV5TEGraphics card (emulated graphics podule)

*/

#ifndef GRAPHICS_CARD_H
#define GRAPHICS_CARD_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Fixed physical location of the card's framebuffer (contract v1) */
#define GCARD_FB_PHYS   0x40000000u
#define GCARD_VRAM_SIZE 0x04000000u /* 64MB */

/* Interface identity (contract v1) */
#define GCARD_ID        0x4b474658u /* "KGFX" read as a little-endian word */
#define GCARD_VERSION   0x00010004u /* 1.4 - adds host display mode registers */

/* A consistent snapshot of the card's display state, latched once per
   frame by the video code while it holds the vidc mutex */
typedef struct {
	uint32_t fb_base;   /**< physical framebuffer base of this mode */
	int width;          /**< displayed width in pixels */
	int height;         /**< displayed height in pixels */
	int stride;         /**< bytes per scanline */
	int format;         /**< pixel format (0 = XRGB32, RISC OS byte order) */

	/* Hardware pointer (contract v1.1) */
	int ptr_enabled;      /**< composite the pointer this frame */
	int ptr_x;            /**< pointer x, pixels, signed */
	int ptr_y;            /**< pointer y, pixels, signed */
	uint32_t ptr_shape;   /**< physical address of 2bpp shape data (0 = none) */
	int ptr_height;       /**< shape height in pixels */
	uint32_t ptr_pal[3];  /**< shape colours 1-3 as host 0xffRRGGBB */
} GCardMode;

/* Publish the host monitor's native mode to the card (contract v1.4). The
   driver reads it and switches the desktop to it by itself, so the emulator
   never has to write anything into the guest's !Boot. Pass 0s if unknown. */
extern void graphics_card_set_host_mode(int width, int height, int hz);
/* Read back what graphics_card_set_host_mode() last stashed. Returns non-zero
   if the front-end has published a size; 0 if width/height are unset. Added
   for the EDID-injection path so RISC OS can auto-detect the host monitor. */
extern int  graphics_card_get_host_mode(int *width, int *height, int *hz);

/* Registers exposed for the emulator side; state lives in graphics_card.c */
extern void graphics_card_reset(void);
extern int graphics_card_active(void);
extern void graphics_card_update_screen_location(void); /* machine thread only */
extern void graphics_card_latch(GCardMode *mode);
extern void graphics_card_vsync(void);

/* Programming interface for HAL_CoreV5TE (CoreV5TE Box 3). The HAL reaches the
   card through the HAL device page rather than the podule's EASI window,
   so it needs no knowledge of which slot the card occupies. */
extern void graphics_card_hal_set_mode(uint32_t width, uint32_t height,
                                       uint32_t stride);
extern void graphics_card_hal_set_enable(int enable);
extern void graphics_card_hal_set_fb_offset(uint32_t offset);

/* Framebuffer host storage (allocated in mem.c for the CoreV5TE model) */
extern uint32_t *gcard_vram;

#ifdef __cplusplus
}
#endif

#endif /* GRAPHICS_CARD_H */
