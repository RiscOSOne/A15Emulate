@ Copyright (c) RISC OS Technologies 2026. All rights reserved.
@ SPDX-License-Identifier: CDDL-1.0
.arm
.text
header:
.word 0, init-header, final-header, 0, title-header, help-header
.word 0,0,0,0,0,0,flags-header
flags: .word 1
title: .asciz "A15USB"
help: .asciz "A15USB\t\t0.11 (30 Dec 2026)"
.align 2
error: .word 0
.asciz "A15USB: USB host or USBDriver API 80 unavailable"
.align 2
init:
 push {r4-r12,lr}
 mov r0,r12
 bl attach
 b result
final:
 push {r4-r12,lr}
 mov r0,r12
 bl detach
result:
 cmp r0,#0
 popeq {r4-r12,pc}
 adr r0,error
 mov r1,#0x80000000
 subs r1,r1,#1
 pop {r4-r12,pc}
.global timer, callback
timer:
 push {r0-r12,lr}
 mov r0,r12
 bl schedule
 pop {r0-r12,pc}
callback:
 push {r0-r12,lr}
 mov r0,r12
 bl poll
 pop {r0-r12,pc}
.global memory, release
memory:
 push {r4,lr}
 mov r3,r0
 mov r0,#6
 swi 0x2001e
 movvc r0,r2
 movvs r0,#0
 pop {r4,pc}
release:
 push {r4-r11,lr}
 mov r2,r0
 mov r0,#7
 swi 0x2001e
 pop {r4-r11,pc}
.global host
host:
 push {r4-r8,lr}
 mov r8,r0
 ldm r8,{r0-r7}
 ldr r1,=0x41314843
 swi 0x7b13f
 movvs r0,#-1
 stm r8,{r0-r7}
 pop {r4-r8,pc}
.macro simple name,num
.global \name
\name:
 push {r4-r11,lr}
 swi \num
 movvs r0,#0
 pop {r4-r11,pc}
.endm
simple regbus,0x74a40
simple unreg,0x74a41
simple queue,0x74a42
simple complete,0x74a43
simple repeat,0x2003c
simple cancel,0x2003d
simple later,0x20054
simple unlater,0x2005f
.global __aeabi_memclr8
__aeabi_memclr8:
 mov r2,#0
1: subs r1,r1,#1
 strbpl r2,[r0],#1
 bpl 1b
 bx lr
