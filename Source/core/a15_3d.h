// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
#ifndef A15_3D_H
#define A15_3D_H
#include <stdint.h>
#define A15_3D_MAGIC 0x41313344u
#define A15_3D_VERSION 1u
#define A15_3D_LINEAR 1u
#define A15_3D_BLEND 2u
#define A15_3D_NO_DEPTH 4u
// Homogeneous OpenGL clip coordinates, UV, and straight RGBA. One
// independent triangle per three vertices. No retained guest pointers.
typedef struct { float x,y,z,w,u,v,r,g,b,a; } A15Vertex;
typedef struct {
    uint32_t bytes,version,width,height;
    uint32_t vertices,count,texture,texWidth,texHeight;
    uint32_t destination,capacity,clearRGBA,flags;
} A15Draw;
#if defined(__arm__) && !defined(__aarch64__)
static inline int a15_3d_call(unsigned op,const A15Draw *draw){
    register uint32_t r0 __asm__("r0")=op;
    register uint32_t r1 __asm__("r1")=A15_3D_MAGIC;
    register const A15Draw *r2 __asm__("r2")=draw;
    __asm__ volatile("swi 0x7b13f\n\tmvnvs r0,#0"
        : "+r"(r0),"+r"(r1),"+r"(r2) :: "cc","memory","r3","r12","lr");
    return (int)r0;
}
#endif
#endif
