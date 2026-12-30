// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
.syntax unified
.arm
.text
.global _start
_start:
 nop
 nop
 nop
 b start
 swi 0x11
 .word end-_start,0,0,0,0,0x8000,0,32,0
 .org 0x80
start:
 mov r0,#0
 ldr r1,=0x41313550
 swi 0x7b13f
 bvs exit
 cmp r0,#0
 bne exit
 mvn r1,#0
 mov r2,#0xc00000
 mov r3,#0x70000000
 mov r4,#128
 mov r5,r2
 mov r6,#0
 mvn r7,#0
 adr r8,areaName
 swi 0x20066
 bvs exit
 mov r9,r3
 add r1,r3,#0xb00000
 adr r2,touch
 ldmia r2,{r4-r8,r10-r12}
 stmia r1,{r4-r8,r10-r12}
 add r2,r1,#32
 mov r0,#1
 swi 0x2006e
 mov r0,r9
 ldr r1,=0x41313550
 mov r2,#0xc00000
 swi 0x7b13f
exit:
 swi 0x11
// Touch only bytes within the destination, including a short last page.
// R0 destination, R1 length. The host writes every visible pixel on return.
touch:
 add r1,r1,r0
1:
 strb r0,[r0]
 add r0,r0,#4096
 cmp r0,r1
 blo 1b
 sub r1,r1,#1
 strb r1,[r1]
 bx lr
 .ltorg
areaName: .asciz "A15 Video"
.balign 4
end:
