/*
  Virtual CoreV5TE Box - accelerated JPEG plotting

  Host-side implementation of SpriteExtend's JPEG_PlotScaled for the
  CoreV5TEGraphics card display: the emulated StrongARM's software JPEG
  decode is replaced by a native decode + scale straight into card
  VRAM. See jpeg_accel.c for the (strict) conditions under which the
  SWI is intercepted.

  Copyright (C) 2026 Martin Eastwood
*/

#ifndef JPEG_ACCEL_H
#define JPEG_ACCEL_H

#include <stdint.h>

/**
 * Offer a SWI in SpriteExtend's JPEG chunk (&49980-&49987) to the
 * accelerator.
 *
 * @param swinum SWI number with the X bit already masked off
 * @return 1 if the SWI was fully handled (skip the RISC OS handler),
 *         0 to run the normal RISC OS path
 */
extern int jpeg_accel_swi(uint32_t swinum);

#endif /* JPEG_ACCEL_H */
