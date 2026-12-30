
/*
  Virtual CoreV5TE Box - native AppKit platform layer (seam to the C core)
*/

#ifndef CoreV5TE_PLATFORM_H
#define CoreV5TE_PLATFORM_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- input queue: enqueued on the main thread, drained on the emu thread ---- */
void corev5te_in_key_press(uint32_t keycode);
void corev5te_in_key_release(uint32_t keycode);
void corev5te_in_modifiers(unsigned mask);
void corev5te_in_modifiers_reset(void);
void corev5te_in_mouse_move(int x, int y);          /* mousehack: absolute (emu coords) */
void corev5te_in_mouse_move_rel(int dx, int dy);    /* capture:   relative */
void corev5te_in_mouse_press(int buttons);
void corev5te_in_mouse_release(int buttons);
void corev5te_in_mouse_wheel(int dy);
void corev5te_in_reset(void);                        /* GUI Reset menu */
void corev5te_apply_config(void *config_ptr, int model);  /* Config* built by the settings UI */
void corev5te_load_disc(int drive, const char *path);     /* load floppy image into drive 0/1 */
void corev5te_toggle(int which);                          /* 0=sound 1=mousehack 2=twobutton */
void corev5te_cd_load(const char *path);                  /* insert an ISO image into the CD drive */
void corev5te_cd_eject(void);                             /* empty the CD drive */
void corev5te_cd_disable(void);                           /* disable the CD drive */
void corev5te_nat_add(int type, int emu_port, int host_port);    /* type: 1=TCP 2=UDP */
void corev5te_nat_remove(int type, int emu_port, int host_port);

/* ---- frame handoff (filled by the video thread, read on the main thread) ---- */
/* Valid only inside corev5te_display_present(), which runs on the main thread while
   the backpressure flag is held. The display view implements corev5te_display_present
   and must call corev5te_frame_consumed() when done. */
extern const uint32_t *corev5te_frame_pixels;
extern int corev5te_frame_width;
extern int corev5te_frame_height;
extern int corev5te_frame_double_size;
extern int corev5te_frame_host_w;
extern int corev5te_frame_host_h;

void corev5te_display_present(void);   /* implemented in CoreV5TEDisplayView.mm */
void corev5te_frame_consumed(void);    /* view calls after drawing to release backpressure */

/* Move the host cursor (mousehack pointer-follow); dispatched to the main
   thread. Implemented in CoreV5TEDisplayView.mm. host coords are relative to the
   display view. */
void corev5te_move_host_cursor(int x, int y);

/* While the boot splash is up, RISC OS keeps re-parking its pointer, which
   would drag the host cursor around and feel like a freeze. Suppress the
   host-cursor warp until the desktop is up. Set 1 (suppress) on show-splash,
   0 (allow) once booted. */
void corev5te_set_host_warp_suppressed(int suppressed);

/* ---- lifecycle ---- */
void corev5te_emu_thread_start(void);  /* spawn the emulator loop pthread (call after CoreV5TE_start) */
void corev5te_emu_thread_stop(void);   /* set quited, join the emu thread (runs endCoreV5TE) */
int  CoreV5TE_choose_datadirectory(void);  /* NSOpenPanel folder chooser (returns 1 on success) */

#ifdef __cplusplus
}
#endif

#endif /* CoreV5TE_PLATFORM_H */
