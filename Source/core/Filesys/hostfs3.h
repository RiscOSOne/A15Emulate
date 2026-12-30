/*
  HostFS3 - host side of the CoreV5TE Box 3 paravirtual filing system.

  The guest module (hostfs3/s/HostFS3) registers with FileSwitch and
  turns each FSEntry_* call into a trap SWI in this chunk; everything
  the filing system actually does happens here, against a directory on
  the host.

  Copyright (C) 2026 Martin Eastwood

#ifndef HOSTFS3_H
#define HOSTFS3_H

#include <stdint.h>

/* SWI chunk claimed by the emulator for the FSEntry traps. The offset
   within the chunk is FileSwitch's own entry number: 0 Open, 1 GetBytes,
   2 PutBytes, 3 Args, 4 Close, 5 File, 6 Func, 7 GBPB. */
#define HOSTFS3_TRAP_BASE 0x56AC0u
#define HOSTFS3_TRAP_MASK (~0x7u)

extern void hostfs3_reset(void);

/* Service a HostFS3 trap. Returns non-zero if the SWI was ours (in which
   case registers and the V flag have been set for the return). */
extern int hostfs3_swi(uint32_t swinum);

#endif /* HOSTFS3_H */
