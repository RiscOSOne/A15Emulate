@ Copyright (c) RISC OS Technologies 2026. All rights reserved.
@ SPDX-License-Identifier: CDDL-1.0
.syntax unified
.arm
.text
.org 0x284
 add r1,pc,#0xb00
 add r1,r1,#0x74
.org 0x314
 add r1,pc,#0xa00
 add r1,r1,#0xe4
.org 0x324
 b cleanup
resume:
.org 0x694
drain:
.org 0xd34
 .word 0x7b8
.org 0xe00
@ Schedule the receive drain in SVC mode. DCIShim calls Internet 7
@ with a supervisor stack and cannot return on the TickerV IRQ stack.
tick:
 push {r0-r3,r12,lr}
 ldr r0,[r12,#0x7b4]
 cmp r0,#0
 bne done
 ldr r0,[r12]
 cmp r0,#0
 beq done
 ldr r0,[r0,#0x1c]
 cmp r0,#0
 beq done
 mov r1,r12
 mov r2,#1
 str r2,[r1,#0x7b4]
 adr r0,receive
 mrs r3,cpsr
 cpsid i,#0x13
 mrs r2,spsr
 push {r2,r3,r12,lr}
 svc #0x20054
 pop {r2,r3,r12,lr}
 msr spsr_fsxc,r2
 msr cpsr_c,r3
 ldrvs r1,[sp,#16]
 movvs r2,#0
 strvs r2,[r1,#0x7b4]
done:
 pop {r0-r3,r12,pc}
receive:
 push {r0,r1,r12,lr}
 mov lr,pc
 b drain
 pop {r0,r1,r12,lr}
 mov r0,#0
 str r0,[r12,#0x7b4]
 bx lr
cleanup:
 ldr r0,[r11,#0x7b4]
 cmp r0,#0
 beq finish
 adr r0,receive
 mov r1,r11
 svc #0x20055
finish:
 ldr r0,[r11]
 b resume
