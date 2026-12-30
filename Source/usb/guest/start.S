@ Copyright (c) RISC OS Technologies 2026. All rights reserved.
@ SPDX-License-Identifier: CDDL-1.0
.arm
.global _start
_start:
 swi 0x10
 bic sp,r1,#7
 mov r0,#200
 ldr r1,=0x4b534154
 adr r2,name
 swi 0x600c0
 bvs exit
 mov r8,r1
 bl report
 mov r0,r8
 ldr r1,=0x4b534154
 swi 0x600dd
exit:
 swi 0x11
name: .asciz "A15 USB"
