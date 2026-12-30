/*
  Virtual CoreV5TE Box - accelerated sprite plotting

*/

#ifndef SPRITE_ACCEL_H
#define SPRITE_ACCEL_H

#include <stdint.h>

/**
 * Offer OS_SpriteOp to the accelerator.
 *
 * @param swinum SWI number with the X bit already masked off (0x2E)
 * @return 1 if the plot was fully handled (skip the RISC OS handler),
 *         0 to run the normal RISC OS path
 */
extern int sprite_accel_swi(uint32_t swinum);

#endif /* SPRITE_ACCEL_H */
