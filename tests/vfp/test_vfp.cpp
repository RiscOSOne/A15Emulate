// SPDX-License-Identifier: CDDL-1.0
// Copyright (c) 2026 Martin Eastwood
// Part of IyonixVM. See LICENSE and PROVENANCE.md for provenance rules.
// CoreV5TE - VFP/NEON integration tests.
//
// The VFP/NEON executors' arithmetic was already verified bit-exact against the
// host arm_neon.h; these cases verify the RE-HOME into CoreV5TE: that the CPU
// decodes cp10/cp11 + the unconditional NEON space, dispatches to the executor,
// and that the register + memory shims read/write the right places.
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <vector>
#include "../../Source/core/arm/arm.h"
#include "../../Source/core/arm/vfp.h"

using namespace corev5te;

struct FlatRam : Bus {
    std::vector<uint8_t> m;
    explicit FlatRam(size_t sz) : m(sz, 0) {}
    uint32_t mask(uint32_t a) { return a & (uint32_t)(m.size() - 1); }
    uint32_t read32(uint32_t a, Access* = nullptr) override { uint32_t v; memcpy(&v, &m[mask(a)], 4); return v; }
    uint16_t read16(uint32_t a, Access* = nullptr) override { uint16_t v; memcpy(&v, &m[mask(a)], 2); return v; }
    uint8_t  read8 (uint32_t a, Access* = nullptr) override { return m[mask(a)]; }
    void write32(uint32_t a, uint32_t v, Access* = nullptr) override { memcpy(&m[mask(a)], &v, 4); }
    void write16(uint32_t a, uint16_t v, Access* = nullptr) override { memcpy(&m[mask(a)], &v, 2); }
    void write8 (uint32_t a, uint8_t v, Access* = nullptr) override { m[mask(a)] = v; }
};

static int fails = 0, checks = 0;
static void chk(const char* name, uint64_t got, uint64_t want)
{
    checks++;
    if (got == want) printf("  ok   %-24s %016llx\n", name, (unsigned long long) got);
    else { fails++; printf("  FAIL %-24s got %016llx want %016llx\n", name,
                          (unsigned long long) got, (unsigned long long) want); }
}

int main()
{
    FlatRam ram(1u << 20);
    ARM cpu(ram);
    const uint32_t CODE = 0x1000;
    auto run = [&](uint32_t opcode) { ram.write32(CODE, opcode); cpu.set_reg(15, CODE); cpu.step(); };

    // --- VFP data-processing: VADD.F32 s2, s0, s1 (2.0 + 3.0 = 5.0) ---
    cpu.reset();
    vfp.regs.s[0] = 0x40000000;   // 2.0f
    vfp.regs.s[1] = 0x40400000;   // 3.0f
    run(0xEE301A20);              // VADD.F32 s2, s0, s1
    chk("VADD.F32 s2=s0+s1", vfp.regs.s[2], 0x40A00000);   // 5.0f

    // --- VFP transfer ARM->VFP: VMOV s0, r0 ---
    cpu.reset();
    cpu.set_reg(0, 0x42280000);   // 42.0f bits
    run(0xEE000A10);              // VMOV s0, r0
    chk("VMOV s0,r0", vfp.regs.s[0], 0x42280000);

    // --- VFP transfer VFP->ARM: VMOV r1, s2 (after loading s2) ---
    cpu.reset();
    vfp.regs.s[2] = 0xDEADBEEF;
    run(0xEE111A10);              // VMOV r1, s2
    chk("VMOV r1,s2", cpu.reg(1), 0xDEADBEEF);

    // --- VFP load (exercises the memory shim): VLDR s4, [r0] ---
    cpu.reset();
    ram.write32(0x2000, 0x40800000);   // 4.0f in memory
    cpu.set_reg(0, 0x2000);
    run(0xED902A00);              // VLDR s4, [r0, #0]
    chk("VLDR s4,[r0]", vfp.regs.s[4], 0x40800000);

    // --- NEON 3-same: VADD.I32 d2, d0, d1 (two 32-bit lanes) ---
    cpu.reset();
    vfp.regs.d[0] = 0x0000000200000001ull;   // lanes {1, 2}
    vfp.regs.d[1] = 0x000000140000000Aull;   // lanes {10, 20}
    run(0xF2202801);              // VADD.I32 d2, d0, d1
    chk("VADD.I32 d2=d0+d1", vfp.regs.d[2], 0x000000160000000Bull);   // {11, 22}

    // VBSL reads its destination as the selector. VBIT and VBIF instead
    // take their masks from the final source register.
    for (unsigned op=0; op<3; ++op) {
        cpu.reset();
        const uint64_t x=0x11223344aabbccddULL, y=0x1234567890abcdefULL;
        const uint64_t mask=0xffffffff00000000ULL;
        vfp.regs.d[6]=mask; vfp.regs.d[7]=~mask;
        vfp.regs.d[4]=vfp.regs.d[5]=x;
        vfp.regs.d[2]=vfp.regs.d[3]=y;
        run(0xf3146152u+(op<<20));
        for (int i=0;i<2;++i) {
            uint64_t old=i?~mask:mask;
            uint64_t want=op==0?((old&x)|(~old&y)):
                          op==1?((y&x)|(~y&old)):((~y&x)|(y&old));
            chk(op==0?"VBSL":op==1?"VBIT":"VBIF",vfp.regs.d[6+i],want);
        }
    }

    // Widen an eight-pixel mask in place. Both halves alias a legal source.
    cpu.reset();
    vfp.regs.d[28]=0xff80402010080402ULL;
    run(0xf3c8ca3c); // VMOVL.U8 q14,d28
    chk("mask expansion low",vfp.regs.d[28],0x0010000800040002ULL);
    chk("mask expansion high",vfp.regs.d[29],0x00ff008000400020ULL);
    vfp.regs.d[29]=0xff80402010080402ULL;
    run(0xf3c8ca3d); // VMOVL.U8 q14,d29
    chk("mask high alias low",vfp.regs.d[28],0x0010000800040002ULL);
    chk("mask high alias high",vfp.regs.d[29],0x00ff008000400020ULL);
    run(0xf2806a51); // VMOV.I16 q3,#256
    chk("alpha weight scale",vfp.regs.d[6],0x0100010001000100ULL);
    chk("alpha weight scale high",vfp.regs.d[7],0x0100010001000100ULL);

    run(0xf2810e52); // VMOV.I8 q0,#0x12
    chk("replicate byte",vfp.regs.d[0],0x1212121212121212ULL);
    run(0xf2810e72); // VMOV.I64 q0,#0xff0000ff00
    chk("expand bit mask",vfp.regs.d[1],0xff0000ff00ULL);
    run(0xf2810852); // VMOV.I16 q0,#0x12
    chk("replicate low byte",vfp.regs.d[0],0x0012001200120012ULL);
    vfp.regs.d[0]=0x8080808080808080ULL;
    run(0xf2810952); // VORR.I16 q0,#0x12
    chk("ORR preserves other bits",vfp.regs.d[0],0x8092809280928092ULL);
    run(0xf2810972); // VBIC.I16 q0,#0x12
    chk("BIC preserves other bits",vfp.regs.d[0],0x8080808080808080ULL);

    // --- NEON that writes back an ARM reg (post-index): VLD1.32 {d0}, [r0]! ---
    cpu.reset();
    ram.write32(0x3000, 0x11111111);
    ram.write32(0x3004, 0x22222222);
    cpu.set_reg(0, 0x3000);
    run(0xF420078D);              // VLD1.32 {d0}, [r0]!  (Rm=13 -> writeback by size)
    chk("VLD1.32 {d0},[r0]!", vfp.regs.d[0], 0x2222222211111111ull);
    chk("VLD1 writeback r0", cpu.reg(0), 0x3008);

    // A vector memset must clear stale lanes without changing CP10 state.
    cpu.set_arch_v7(true);
    cpu.reset();
    vfp.fpexc = 0x40000000;
    for (int n = 0; n < 4; ++n) vfp.regs.d[n] = ~0ull;
    cpu.set_reg(1, 0);
    cpu.set_reg(3, 0x4000);
    run(0xeee01b10); // VDUP.8 q0,r1
    run(0xeee21b10); // VDUP.8 q1,r1
    run(0xf403020d); // VST1.8 {d0-d3},[r3]!
    for (int n = 0; n < 8; ++n) chk("vector clear", ram.read32(0x4000+4*n), 0);
    chk("vector writeback",cpu.reg(3),0x4020);
    cpu.set_reg(1,0x1234ab89);
    run(0xeee81b10); // VDUP.8 q4,r1
    chk("VDUP preserves FPEXC",vfp.fpexc,0x40000000);
    chk("VDUP.8 upper D",vfp.regs.d[9],0x8989898989898989ull);
    run(0xee801bb0); // VDUP.16 d16,r1
    chk("VDUP.16 high bank",vfp.regs.d[16],0xab89ab89ab89ab89ull);
    run(0xeea01b10); // VDUP.32 q0,r1
    chk("VDUP.32",vfp.regs.d[1],0x1234ab891234ab89ull);
    run(0xee301b10); // VMOV.32 r1,d0[1]
    chk("VMOV.32 upper lane",cpu.reg(1),0x1234ab89);
    run(0xee501b10); // VMOV.S8 r1,d0[0]
    chk("VMOV.S8",cpu.reg(1),0xffffff89);
    run(0xeed01b10); // VMOV.U8 r1,d0[0]
    chk("VMOV.U8",cpu.reg(1),0x89);
    run(0xee201b70); // VMOV.16 d0[3],r1
    chk("VMOV.16 preserves lanes",vfp.regs.d[0],0x0089ab891234ab89ull);

    // GTK converts signed values with ten fractional bits to doubles.
    vfp.regs.d[16] = 0xdeadbeeffffffa00ull;
    run(0xeefa0bcb);
    chk("VCVT.F64.S32 -1536/1024",vfp.regs.d[16],0xbff8000000000000ull);
    vfp.regs.s[0] = 0x1234ffff;
    run(0xeebb0a47);
    chk("VCVT.F32.U16 65535/4",vfp.regs.s[0],0x467fff00);
    vfp.regs.s[0] = 0x1234ffff;
    run(0xeeba0a47);
    chk("VCVT.F32.S16 -1/4",vfp.regs.s[0],0xbe800000);

    vfp.regs.s[15] = 0xbfc00000;
    run(0xeefe7ac8); // VCVT.S32.F32 s15,s15,#16
    chk("WebKit signed 16.16",vfp.regs.s[15],0xfffe8000);
    vfp.regs.s[0] = 0x47800000;
    run(0xeebf0a47);
    chk("VCVT.U16 saturates",vfp.regs.s[0],0xffff);
    vfp.regs.d[0] = 0xbff8000000000000ull;
    run(0xeebe0bcb);
    chk("VCVT.S32.F64 -1.5",vfp.regs.d[0],0xfffffffffffffa00ull);

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // SPDX-License-Identifier: CDDL-1.0
    // Iris 2.00. Skia stores its clip extents in the high half of a Q
    // register. Updating the low D alone can turn a full frame into 1x1.
    cpu.reset();
    vfp.fpexc = 1u << 30;
    vfp.regs.d[20] = 0x3f80000000000000ull;
    vfp.regs.d[21] = 0xbf8000003f800000ull;
    vfp.regs.d[23] = ~0ull;
    vfp.regs.d[7] = 0x4451000044c80000ull; // 836,1600
    run(0xf3e469e7); // VMUL.F32 q11,q10,d7[1]
    chk("Skia height low",vfp.regs.d[22],0x4451000000000000ull);
    chk("Skia height high",vfp.regs.d[23],0xc451000044510000ull);
    vfp.regs.d[16] = vfp.regs.d[20];
    vfp.regs.d[17] = vfp.regs.d[21];
    vfp.regs.d[6] = vfp.regs.d[7];
    run(0xf3e009c6); // VMUL.F32 q8,q8,d6[0]
    chk("Skia width in place",vfp.regs.d[17],0xc4c8000044c80000ull);
    vfp.regs.d[0] = 0x4000000040400000ull;
    vfp.regs.d[1] = 0x400000003f800000ull;
    run(0xf3a00940); // VMUL.F32 q0,q0,d0[0], overlapping scalar
    chk("VMUL scalar alias",vfp.regs.d[1],0x40c0000040400000ull);
    run(0xf2a00946); // VMUL.F32 d0,d0,d6[0]
    chk("D form keeps d1",vfp.regs.d[1],0x40c0000040400000ull);
    vfp.regs.d[1] = 0x0000000300000002ull;
    vfp.regs.s[12] = 5;
    run(0xf3a00846); // VMUL.I32 q0,q0,d6[0]
    chk("VMUL.I32 high",vfp.regs.d[1],0x0000000f0000000aull);
    vfp.regs.s[12] = 0x40000000;
    run(0xf3a00d46); // VQRDMULH.S32 q0,q0,d6[0]
    chk("VQRDMULH high",vfp.regs.d[1],0x0000000800000005ull);

    // Image sampling needs the same row stride in all four lanes.
    cpu.set_reg(4,0x5000);
    ram.write32(0x5000,1600);
    ram.write32(0x5004,836);
    vfp.regs.d[25] = ~0ull;
    run(0xf4e48cbd); // VLD1.32 {d24[],d25[]},[r4:32]!
    chk("VLD1 dup low",vfp.regs.d[24],0x64000000640ull);
    chk("VLD1 dup high",vfp.regs.d[25],0x64000000640ull);
    chk("VLD1 single writeback",cpu.reg(4),0x5004);
    for (unsigned i=0;i<32;i++) ram.write8(0x6000+i,i);
    cpu.set_reg(0,0x6000);
    run(0xf420030d); // VLD2.8 {d0-d3},[r0]!
    chk("VLD2 even high",vfp.regs.d[1],0x1e1c1a1816141210ull);
    chk("VLD2 odd low",vfp.regs.d[2],0x0f0d0b0907050301ull);
    chk("VLD2 writeback",cpu.reg(0),0x6020);
    run(0xf400030d); // VST2.8 {d0-d3},[r0]!
    chk("VST2 round trip",ram.read32(0x603c),0x1f1e1d1c);
    vfp.regs.d[0]=0x800000003f800000ull;
    vfp.regs.d[1]=0x7fc00000bf800000ull;
    run(0xf3b904c0); // VCGE.F32 q0,q0,#0
    chk("VCGE positive and -0",vfp.regs.d[0],~0ull);
    chk("VCGE negative and NaN",vfp.regs.d[1],0);

    // Byte tail of the coverage rasteriser, including Rd == Rm.
    cpu.set_reg(5,0x80ff0300);
    cpu.set_reg(3,0x80800400);
    run(0xe6553f93); // UADD8 r3,r5,r3
    chk("UADD8 flags",cpu.cpsr() & 0xf0000,0xc0000);
    cpu.set_reg(3,0x01800400);
    uint32_t flags = cpu.cpsr();
    run(0xe6653ff3); // UQSUB8 r3,r5,r3
    chk("UQSUB8 independent",cpu.reg(3),0x7f7f0000);
    chk("UQSUB8 keeps flags",cpu.cpsr(),flags);
    cpu.set_reg(0,0x7f0180fe);
    cpu.set_reg(1,0xff818002);
    run(0xe6600f91); // UQADD8 r0,r0,r1
    chk("UQADD8 saturates",cpu.reg(0),0xff82ffff);

    // The space glyph width cache starts at -1.0f, not a raw imm8.
    run(0xf3c70f50); // VMOV.F32 q8,#-1.0
    chk("space width sentinel",vfp.regs.d[16],0xbf800000bf800000ull);
    chk("space width upper",vfp.regs.d[17],0xbf800000bf800000ull);
    // All NEON VMOV.F32 immediates must match scalar VMOV.F32.
    unsigned mismatch = 0;
    for (unsigned imm = 0; imm < 256; ++imm) {
        run(0xeeb00a00 | ((imm >> 4) << 16) | (imm & 15));
        run(0xf2c00f50 | ((imm & 128) << 17) | ((imm & 112) << 12) | (imm & 15));
        for (unsigned lane=32; lane<36; ++lane)
            mismatch += vfp.regs.s[lane] != vfp.regs.s[0];
    }
    chk("VMOV.F32 lane errors",mismatch,0);

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Register overlap observed in ARM32 WebP reconstruction and Skia.
    vfp.regs.d[16]=0x0807060504030201ull;
    vfp.regs.d[17]=0x1817161514131211ull;
    run(0xf3c000a1); // VADDL.U8 q8,d16,d17
    chk("VADDL low alias",vfp.regs.d[16],0x0018001600140012ull);
    chk("VADDL high alias",vfp.regs.d[17],0x0020001e001c001aull);
    vfp.regs.d[16]=0x0807060504030201ull;
    vfp.regs.d[22]=vfp.regs.d[23]=0x0001000100010001ull;
    run(0xf3c601a0); // VADDW.U8 q8,q11,d16
    chk("VADDW alias",vfp.regs.d[17],0x0009000800070006ull);
    vfp.regs.d[6]=0x0200018001000080ull;
    vfp.regs.d[7]=0x0400038003000280ull;
    run(0xf2897956); // VQRSHRN.S16 d7,q3,#7
    chk("VQRSHRN high alias",vfp.regs.d[7],0x0807060504030201ull);
    vfp.regs.d[16]=0x0000000200000001ull;
    vfp.regs.d[17]=0x0000000400000003ull;
    run(0xf3f61220); // VMOVN.I32 d17,q8
    chk("VMOVN high alias",vfp.regs.d[17],0x0004000300020001ull);

    vfp.regs.d[2]=0x123456789abcdef0ull;
    vfp.regs.d[3]=0x8765432100000000ull;
    run(0xf3b800d2); // VSHR.U64 q0,q1,#8
    chk("VSHR.64 low",vfp.regs.d[0],0x00123456789abcdeull);
    chk("VSHR.64 high",vfp.regs.d[1],0x0087654321000000ull);
    vfp.regs.d[0]=1;
    run(0xf3a00192); // VSRA.U64 d0,d2,#32
    chk("VSRA.64",vfp.regs.d[0],0x12345679ull);
    run(0xf3800492); // VSRI.64 d0,d2,#64
    chk("VSRI.64 full width",vfp.regs.d[0],0x12345679ull);
    run(0xf2840592); // VSHL.I64 d0,d2,#4
    chk("VSHL.64",vfp.regs.d[0],0x23456789abcdef00ull);

    // Iris JPEG IDCT reads all four source lanes before widening into q2.
    vfp.regs.d[0] = 3ull << 32;
    vfp.regs.d[4] = 0xfffc0003fffe0001ull;
    run(0xf2944a60); // VMULL.S16 q2,d4,d0[2]
    chk("VMULL scalar overlap low",vfp.regs.d[4],0xfffffffa00000003ull);
    chk("VMULL scalar overlap high",vfp.regs.d[5],0xfffffff400000009ull);
    vfp.regs.d[4] = 0x0004000300020001ull;
    vfp.regs.d[5] = 0;
    run(0xf2944260); // VMLAL.S16 q2,d4,d0[2]
    chk("VMLAL scalar overlap low",vfp.regs.d[4],0x0004000900020004ull);
    chk("VMLAL scalar overlap high",vfp.regs.d[5],0x0000000c00000009ull);

    // VSHLL by the full element width uses the misc encoding.
    vfp.regs.d[18] = 0x8877665544332211ull;
    run(0xf3fa2322); // VSHLL.I32 q9,d18,#32
    chk("VSHLL.I32 low",vfp.regs.d[18],0x4433221100000000ull);
    chk("VSHLL.I32 high",vfp.regs.d[19],0x8877665500000000ull);
    vfp.regs.d[18] = 0x8877665544332211ull;
    run(0xf3f62322); // VSHLL.I16 q9,d18,#16
    chk("VSHLL.I16 low",vfp.regs.d[18],0x4433000022110000ull);
    chk("VSHLL.I16 high",vfp.regs.d[19],0x8877000066550000ull);
    vfp.regs.d[19] = 0x8877665544332211ull;
    run(0xf3f22323); // VSHLL.I8 q9,d19,#8
    chk("VSHLL.I8 low",vfp.regs.d[18],0x4400330022001100ull);
    chk("VSHLL.I8 high",vfp.regs.d[19],0x8800770066005500ull);

    // RO5 clears FPEXC.EN for lazy task switching. First use traps and
    // retries after the OS has restored the new task's registers.
    for (uint32_t op : {0xeee01b10u, 0xf403020du, 0xed2d8b02u, 0xee301a20u}) {
        cpu.reset();
        cpu.set_reg(0,0);
        run(0xeee80a10); // VMSR FPEXC,r0
        cpu.set_reg(3,0x4000);
        run(op);
        chk("disabled vector traps",cpu.cpsr() & 31,MODE_UND);
        chk("disabled vector LR",cpu.reg(14),CODE+4);
        chk("no vector writeback",cpu.reg(3),0x4000);
        cpu.set_reg(0,1u<<30);
        run(0xeee80a10);
        chk("OS can re-enable VFP",vfp.fpexc,1u<<30);
    }

    printf("%s  %d/%d passed\n", fails ? "FAIL" : "PASS", checks - fails, checks);
    return fails ? 1 : 0;
}
