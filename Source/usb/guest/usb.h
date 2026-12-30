// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
#pragma once
/* ARM32 RISC OS user mode. Return 1 for a device, 0 at end, negative for errors. */
static inline int a15_usb_next(unsigned *id, unsigned *vidpid) {
    register unsigned a asm("r0")=0,b asm("r1")=0x41315542,c asm("r2")=*id,d asm("r3")=0;
    asm volatile("swi 0x7b13f\n\tmvnvs r0,#0":"+r"(a),"+r"(b),"+r"(c),"+r"(d)::"memory","cc","lr");
    if(a==1){*id=c;*vidpid=d;}
    return (int)a;
}
/* op 1 control, 2 bulk/interrupt, 3 return device to host. */
static inline int a15_usb_transfer(unsigned op,unsigned id,unsigned ep,void* data,unsigned size,unsigned setup,unsigned ms){
    register unsigned a asm("r0")=op,b asm("r1")=0x41315542,c asm("r2")=id,d asm("r3")=ep;
    register unsigned e asm("r4")=(unsigned)data,f asm("r5")=size,g asm("r6")=setup,h asm("r7")=ms;
    asm volatile("swi 0x7b13f\n\tmvnvs r0,#0":"+r"(a),"+r"(b),"+r"(c),"+r"(d),"+r"(e),"+r"(f),"+r"(g),"+r"(h)::"memory","cc","lr");
    return (int)a;
}
