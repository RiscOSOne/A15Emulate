
/*
  Metal display blitter (native AppKit port)

*/

#ifndef CoreV5TE_METAL_H
#define CoreV5TE_METAL_H

#include <stdint.h>

class CoreV5TEMetalPriv;

class CoreV5TEMetal {
public:
	/** Create a blitter that renders into the given NSView (sets the view's
	    backing layer to a CAMetalLayer). Returns NULL if Metal is
	    unavailable. */
	static CoreV5TEMetal *create(void *nsview);
	~CoreV5TEMetal();

	/** Track view size / backing-scale (Retina) changes. width/height are
	    in logical points. */
	void set_frame(int width, int height, double scale);

	/** Upload changed scanlines [yl, yh) of the guest's 32bpp XRGB frame.
	    RISC OS stores the word as R,G,B,X bytes in little-endian memory; the
	    raw texture preserves those bytes and the shader emits logical RGB. */
	void upload(const uint32_t *pixels, int width, int height,
	            int stride_bytes, int yl, int yh);
	void upload_raw32(const uint8_t *pixels, int width, int height,
	                  int stride_bytes, int yl, int yh);
	void upload_pointer(const uint8_t *pixels, int width, int height);

	/** Draw the texture at the destination rectangle (logical points within
	    the view); areas outside are cleared to black. smooth selects linear
	    vs nearest sampling. */
	void draw(int offset_x, int offset_y, int scaled_w, int scaled_h,
	          bool smooth, bool raw32 = false,
	          int pointer_x = -1, int pointer_y = -1,
	          int pointer_w = 0, int pointer_h = 0);

private:
	CoreV5TEMetal();
	CoreV5TEMetalPriv *priv;
};

#endif /* CoreV5TE_METAL_H */
