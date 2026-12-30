@ Copyright (c) RISC OS Technologies 2026. All rights reserved.
@ SPDX-License-Identifier: CDDL-1.0
.arm
.global _start
_start:
 adr r0,bus
 swi 5
 adr r0,devices
 swi 5
 mov r8,#3
again:
 swi 0x42
 add r9,r0,#352
1:
 swi 0x42
 cmp r0,r9
 blo 1b
 swi 3
 adr r0,devices
 swi 5
 subs r8,r8,#1
 bne again
 swi 0x11
bus: .asciz "USBBuses"
.align 2
devices: .asciz "USBDevices"
