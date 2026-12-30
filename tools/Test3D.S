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
 b main
 swi 0x11
 .word end-_start,0,0,0,0,0x8000,0,32,0
 .org 0x80
main:
 mov r0,#0
 ldr r1,=0x41313344
 swi 0x7b13f
 bvs fail
 cmp r0,#1
 bne fail
 adr r2,request
 adr r5,vertices
 str r5,[r2,#16]
 adr r5,texel
 str r5,[r2,#24]
 adr r5,output
 str r5,[r2,#36]
 mov r0,#1
 swi 0x7b13f
 bvs fail
 cmp r0,#0
 bne fail
 ldr r6,[r5,#544]
 ldr r7,=0xff008000
 cmp r6,r7
 bne fail
 ldr r6,[r5]
 ldr r7,=0xff332211
 cmp r6,r7
 bne fail
 mov r0,#1
 mov r3,#1
 str r3,[r2,#40]
 swi 0x7b13f
 cmn r0,#3
 bne fail
 ldr r6,[r5,#544]
 ldr r7,=0xff008000
 cmp r6,r7
 bne fail
 mov r0,#0
 ldr r1,=0x41313344
 swi 0x7b13f
 swi 0x11
fail:
 adr r0,bad
print:
 swi 0x02
 swi 0x03
 swi 0x11

bad: .asciz "A15ThreeD FAIL"
.balign 4
.ltorg
request:
 .word 52,1,16,16,0,6,0,1,1,0,1024,0xff332211,0
texel: .word 0xff4080ff
vertices:
 // Draw near green first. A later far red triangle must fail depth.
 .float -0.75,-0.75,-0.5,1,0,0,0,1,0,1
 .float  0.75,-0.75,-0.5,1,1,0,0,1,0,1
 .float 0,0.75,-0.5,1,0.5,1,0,1,0,1
 .float -0.75,-0.75,0.5,1,0,0,1,0,0,1
 .float  0.75,-0.75,0.5,1,1,0,1,0,0,1
 .float 0,0.75,0.5,1,0.5,1,1,0,0,1
.balign 16
output: .space 1024
end:
