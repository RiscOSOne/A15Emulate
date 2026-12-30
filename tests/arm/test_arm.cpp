// SPDX-License-Identifier: CDDL-1.0
// Copyright (c) 2026 Martin Eastwood
// Part of IyonixVM. See LICENSE and PROVENANCE.md for provenance rules.
// CoreV5TE - ARM core unit tests.
//
// Each case pokes a real ARM opcode (encodings produced by an assembler) into a
// flat RAM, runs one step, and checks the result against the ARM ARM semantics.
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <vector>
#include <arm_neon.h>
#include "../../Source/core/arm/arm.h"
#include "../../Source/core/arm/cp15.h"
#include "../../Source/core/arm/mmu.h"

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
static void chk(const char* name, uint32_t got, uint32_t want)
{
    checks++;
    if (got == want) printf("  ok   %-22s %08x\n", name, got);
    else { fails++; printf("  FAIL %-22s got %08x want %08x\n", name, got, want); }
}

int main()
{
    FlatRam ram(1u << 20);   // 1 MiB, power-of-two for cheap masking
    ARM cpu(ram);
    const uint32_t CODE = 0x1000;

    auto run = [&](uint32_t opcode) {
        ram.write32(CODE, opcode);
        cpu.set_reg(15, CODE);
        cpu.step();
    };

    // Native Cortex-A15 has no classic FPA. Both arithmetic and status
    // transfers must reach the guest's undefined handler / FPEmulator.
    cpu.reset(); cpu.set_arch_v7(true); run(0xEE000100); // CDP p1
    chk("FPA arithmetic traps", cpu.reg(15), VEC_UNDEF);
    chk("FPA return address", cpu.reg(14), CODE + 4);
    cpu.reset(); cpu.set_reg(0, 0x12345678); run(0xEE100110); // MRC p1
    chk("FPA status traps", cpu.reg(15), VEC_UNDEF);
    chk("FPA preserves operand", cpu.reg(0), 0x12345678);
    cpu.set_arch_v7(false);

    // MOV r0,#5
    cpu.reset(); run(0xE3A00005); chk("mov r0,#5", cpu.reg(0), 5);
    // ADD r2,r0,#3   (r0=5 -> 8)
    cpu.reset(); cpu.set_reg(0, 5); run(0xE2802003); chk("add r2,r0,#3", cpu.reg(2), 8);
    // SUBS r3,r0,#10 (5-10 = 0xFFFFFFFB, N=1 C=0 Z=0 V=0)
    cpu.reset(); cpu.set_reg(0, 5); run(0xE250300A);
    chk("subs r3 result", cpu.reg(3), 0xFFFFFFFBu);
    chk("subs r3 N", (cpu.cpsr() >> 31) & 1, 1);
    chk("subs r3 C(borrow)", (cpu.cpsr() >> 29) & 1, 0);
    // LSL r4,r0,#2 (5<<2 = 20)
    cpu.reset(); cpu.set_reg(0, 5); run(0xE1A04100); chk("lsl r4,r0,#2", cpu.reg(4), 20);
    // ORR r5,r0,#0x100
    cpu.reset(); cpu.set_reg(0, 5); run(0xE3805C01); chk("orr r5", cpu.reg(5), 0x105);
    // MVN r6,#0
    cpu.reset(); run(0xE3E06000); chk("mvn r6,#0", cpu.reg(6), 0xFFFFFFFFu);
    // CMP r0,#5 (r0=5 -> Z=1 C=1 N=0 V=0)
    cpu.reset(); cpu.set_reg(0, 5); run(0xE3500005);
    chk("cmp Z", (cpu.cpsr() >> 30) & 1, 1);
    chk("cmp C(no borrow)", (cpu.cpsr() >> 29) & 1, 1);
    chk("cmp N", (cpu.cpsr() >> 31) & 1, 0);
    // MULS r7,r0,r4 (5*20 = 100)
    cpu.reset(); cpu.set_reg(0, 5); cpu.set_reg(4, 20); run(0xE0170490);
    chk("muls r7", cpu.reg(7), 100);
    chk("muls Z", (cpu.cpsr() >> 30) & 1, 0);
    // LDR r8,[r1]  (mem[0x2000] = 0xDEADBEEF)
    cpu.reset(); cpu.set_reg(1, 0x2000); ram.write32(0x2000, 0xDEADBEEFu); run(0xE5918000);
    chk("ldr r8", cpu.reg(8), 0xDEADBEEFu);
    // STR r0,[r1,#4]  (r0=0x55 -> mem[0x2004])
    cpu.reset(); cpu.set_reg(0, 0x55); cpu.set_reg(1, 0x2000); run(0xE5810004);
    chk("str -> mem", ram.read32(0x2004), 0x55);
    // LDRH r9,[r1,#8] (mem[0x2008] halfword 0x1234)
    cpu.reset(); cpu.set_reg(1, 0x2000); ram.write16(0x2008, 0x1234); run(0xE1D190B8);
    chk("ldrh r9", cpu.reg(9), 0x1234);
    // STRH r0,[r1,#10] (r0=0xABCD -> low halfword)
    cpu.reset(); cpu.set_reg(0, 0xABCD); cpu.set_reg(1, 0x2000); run(0xE1C100BA);
    chk("strh -> mem", ram.read16(0x200A), 0xABCD);
    // B .+16 : target = CODE + 8 + (2<<2) = CODE + 16
    cpu.reset(); run(0xEA000002); chk("b target", cpu.reg(15), CODE + 16);
    // BL .+32 : target = CODE + 8 + (6<<2) = CODE + 32 ; LR = CODE + 4
    cpu.reset(); run(0xEB000006);
    chk("bl target", cpu.reg(15), CODE + 32);
    chk("bl lr", cpu.reg(14), CODE + 4);

    // STMIA r1!,{r0,r2,r4} then LDMIA r1,{r10,r11,r12} round-trip
    cpu.reset();
    cpu.set_reg(0, 0x11); cpu.set_reg(2, 0x22); cpu.set_reg(4, 0x33); cpu.set_reg(1, 0x3000);
    run(0xE8A10015);
    chk("stm mem0", ram.read32(0x3000), 0x11);
    chk("stm mem1", ram.read32(0x3004), 0x22);
    chk("stm mem2", ram.read32(0x3008), 0x33);
    chk("stm writeback", cpu.reg(1), 0x300C);
    cpu.set_reg(1, 0x3000);
    run(0xE8911C00);
    chk("ldm r10", cpu.reg(10), 0x11);
    chk("ldm r11", cpu.reg(11), 0x22);
    chk("ldm r12", cpu.reg(12), 0x33);

    // Misaligned LDM/STM must IGNORE address bits[1:0] (ARMv4/StrongARM force the
    // transfer word-aligned). RISC OS's unaligned-word read/write helpers do e.g.
    // `LDM Rn,{r0,r1}` with Rn byte-aligned, then shift/merge - so the CPU must
    // read the aligned words, not the byte address. (This was the 0x300 boot wall.)
    cpu.reset();
    ram.write32(0x4000, 0x11223344);
    ram.write32(0x4004, 0x55667788);
    cpu.set_reg(0, 0x4002);                 // deliberately unaligned base
    run(0xE8900006);                        // LDMIA r0, {r1, r2}
    chk("ldm unaligned r1", cpu.reg(1), 0x11223344);   // must read [0x4000]
    chk("ldm unaligned r2", cpu.reg(2), 0x55667788);   // must read [0x4004]
    cpu.set_reg(1, 0xDEADBEEF); cpu.set_reg(0, 0x5002);
    run(0xE8800002);                        // STMIA r0, {r1}
    chk("stm unaligned", ram.read32(0x5000), 0xDEADBEEF);   // must write [0x5000]

    // Exception: SWI enters SVC at the vector with LR = instruction + 4
    cpu.reset(); cpu.set_cpsr_raw(MODE_USR);        // start in USR to see the mode switch
    ram.write32(CODE, 0xEF000000);                  // SWI #0
    cpu.set_reg(15, CODE); cpu.step();
    chk("swi -> vector", cpu.reg(15), VEC_SWI);
    chk("swi -> SVC mode", cpu.mode(), MODE_SVC);
    chk("swi lr", cpu.reg(14), CODE + 4);
    chk("swi spsr=USR", cpu.spsr() & PSR_MODE, MODE_USR);

    // ---- CP15 via MRC/MCR ----
    {
        CP15 cp15; ARM c2(ram); c2.set_cp15(&cp15);
        auto run2 = [&](uint32_t op) { ram.write32(CODE, op); c2.set_reg(15, CODE); c2.step(); };
        c2.reset();
        c2.set_reg(0, 0x71);                 // MCR r0 -> control (enable MMU bit)
        run2(0xEE010F10);
        run2(0xEE111F10);                    // MRC control -> r1
        chk("cp15 control r/w", c2.reg(1), 0x71);
        run2(0xEE102F10);                    // MRC ID -> r2
        chk("cp15 id", c2.reg(2), cp15.id);
        c2.set_reg(3, 0x00004000); run2(0xEE023F10);  // TTB
        chk("cp15 ttb", cp15.ttb(), 0x00004000u);
    }

    // ---- MMU translation (direct) ----
    {
        FlatRam pram(1u << 24);   // 16 MiB so section targets are distinct
        CP15 cp15; MMU mmu(pram, cp15);
        bool f;
        // MMU off -> identity
        chk("mmu off identity", mmu.translate(0x1234, Acc::Read, true, f), 0x1234);
        // FCSE: low addresses relocate by PID<<25
        cp15.write(0, 13, 0, 0, 0x02000000);   // PID = 1
        chk("fcse relocate", mmu.translate(0x00000010, Acc::Read, true, f), 0x02000010);
        chk("fcse above 32M", mmu.translate(0x03000000, Acc::Read, true, f), 0x03000000);
        cp15.write(0, 13, 0, 0, 0);             // PID back to 0
        // Build a 1 MB section: VA 1MB -> PA 2MB (bases are 1MB-aligned), dom 0 manager, AP=3.
        const uint32_t TTB = 0x4000;
        pram.write32(TTB + (1 << 2), 0x00200000u | (3u << 10) | 0x2);  // section descriptor
        cp15.write(0, 2, 0, 0, TTB);            // TTB
        cp15.write(0, 3, 0, 0, 0x3);            // domain 0 = manager
        cp15.write(0, 1, 0, 0, 0x71);           // enable MMU
        f = false;
        chk("mmu section xlate", mmu.translate(0x00100010, Acc::Write, true, f), 0x00200010);
        chk("mmu section no-fault", f ? 1 : 0, 0);
        // Unmapped section -> translation fault
        f = false; mmu.translate(0x00500000, Acc::Read, true, f);
        chk("mmu translation fault", f ? 1 : 0, 1);
        // Permission fault: domain client + AP=0 (no access)
        pram.write32(TTB + (2 << 2), 0x00300000u | (0u << 10) | 0x2);  // AP=0, domain 0
        cp15.write(0, 3, 0, 0, 0x1);            // domain 0 = client
        cp15.write(0, 1, 0, 0, 0x71);           // (S=R=0)
        f = false; mmu.translate(0x00200000, Acc::Read, true, f);
        chk("mmu permission fault", f ? 1 : 0, 1);
    }

    // ---- CPU load through the MMU ----
    {
        FlatRam pram(1u << 24);
        CP15 cp15; MMU mmu(pram, cp15); ARM c3(pram); c3.set_cp15(&cp15); c3.set_mmu(&mmu);
        const uint32_t TTB = 0x8000;
        pram.write32(TTB + (0 << 2), 0x00000000u | (3u << 10) | 0x2);   // VA 0-1MB identity (code + tables)
        pram.write32(TTB + (1 << 2), 0x00200000u | (3u << 10) | 0x2);   // VA 1MB -> PA 2MB
        pram.write32(0x00200010, 0xCAFEF00Du);                          // data at physical target
        c3.reset();
        cp15.write(0, 2, 0, 0, TTB);
        cp15.write(0, 3, 0, 0, 0x3);
        cp15.write(0, 1, 0, 0, 0x71);           // MMU on
        pram.write32(CODE, 0xE5910000);         // LDR r0,[r1]
        c3.set_reg(1, 0x00100010);              // VA -> PA 0x80010
        c3.set_reg(15, CODE); c3.step();
        chk("cpu ldr via mmu", c3.reg(0), 0xCAFEF00Du);
    }

    // ---- user-bank LDM (^): load into USER r13/r14 from a privileged mode ----
    {
        ARM c4(ram); c4.reset();               // SVC mode
        ram.write32(0x5000, 0xAAAA0013);
        ram.write32(0x5004, 0xBBBB0014);
        c4.set_reg(0, 0x5000);
        ram.write32(CODE, 0xE8D06000);          // LDMIA r0, {r13,r14}^
        c4.set_reg(15, CODE); c4.step();
        // Current (SVC) r13/r14 must be untouched; switching to USER shows the loaded values.
        c4.set_cpsr_raw(MODE_USR);
        chk("user-bank ldm r13", c4.reg(13), 0xAAAA0013u);
        chk("user-bank ldm r14", c4.reg(14), 0xBBBB0014u);
    }

    // ---------------------------------------------------------------------
    // ARMv5TE encodings must TRAP, not mis-execute.
    //
    // This core is ARMv3/v4. Every encoding below is ARMv5TE and unimplemented,
    // and each one previously decoded as an unrelated ARMv4 instruction and ran
    // it - corrupting state with no diagnostic. These check the encodings reach
    // the undefined vector, so that when a Tungsten ROM executes one we get a
    // reportable fault instead of a machine that has quietly gone wrong.
    //
    // Two distinct hazards:
    //   * the misc space (bits 27-25 = 000, opcodes 8..b, S=0, bits 7-4 != 0)
    //     shares its encoding with MRS/MSR, so these ran as MSR - writing an
    //     arbitrary register into CPSR *including the mode bits*.
    //   * LDRD/STRD share the load/store extension space with LDRH/LDRSB/LDRSH
    //     but have L=0, so they landed in the store arm and ran as STRH.
    {
        auto traps = [&](const char* name, uint32_t opcode) {
            cpu.reset();
            cpu.set_reg(0, 0x11111111);
            cpu.set_reg(1, CODE + 0x100);
            run(opcode);
            // Taking the undefined vector leaves PC there and mode = UND (0x1b).
            chk(name, cpu.reg(15) == VEC_UNDEF && (cpu.cpsr() & 0x1f) == 0x1b, 1);
        };


        // ...and the ARMv4 encodings sharing those spaces must still WORK.
        cpu.reset(); cpu.set_reg(0, 0);
        run(0xE10F0000);                       // MRS r0, CPSR
        chk("MRS still works", (cpu.reg(0) & 0x1f) != 0 && cpu.reg(15) != VEC_UNDEF, 1);

        cpu.reset(); cpu.set_reg(1, CODE + 0x200); cpu.set_reg(0, 0xABCD);
        run(0xE1C100B0);                       // STRH r0,[r1]  (ext=1011, L=0)
        chk("STRH still works", ram.read16(CODE + 0x200), 0xABCD);

        cpu.reset(); ram.write16(CODE + 0x200, 0x1234); cpu.set_reg(1, CODE + 0x200);
        run(0xE1D100B0);                       // LDRH r0,[r1]  (ext=1011, L=1)
        chk("LDRH still works", cpu.reg(0), 0x1234);

        cpu.reset(); ram.write8(CODE + 0x200, 0xFF); cpu.set_reg(1, CODE + 0x200);
        run(0xE1D100D0);                       // LDRSB r0,[r1] (ext=1101, L=1)
        chk("LDRSB still works", cpu.reg(0), 0xFFFFFFFFu);
    }

    // ---------------------------------------------------------------------
    // ARMv5 branch/count group: BX, BLX(reg), CLZ, BKPT.
    {
        // BX r1 -> jump to r1, clearing bit 0, staying in ARM state.
        cpu.reset(); cpu.set_reg(1, 0x2000);
        run(0xE12FFF11);                        // BX r1
        chk("BX target", cpu.reg(15), 0x2000);
        chk("BX stays ARM (T clear)", (cpu.cpsr() >> 5) & 1, 0);

        // BX to an odd address sets the Thumb bit (we have no Thumb decoder, so
        // this is recorded, not executed - the address is still cleared to even).
        cpu.reset(); cpu.set_reg(1, 0x2001);
        run(0xE12FFF11);
        chk("BX odd sets T", (cpu.cpsr() >> 5) & 1, 1);
        chk("BX odd clears bit0", cpu.reg(15), 0x2000);

        // BLX r2 -> like BX, but links the return address.
        cpu.reset(); cpu.set_reg(2, 0x3000);
        run(0xE12FFF32);                        // BLX r2  (at CODE=0x1000)
        chk("BLX target", cpu.reg(15), 0x3000);
        chk("BLX link = next insn", cpu.reg(14), CODE + 4);

        // CLZ across a range, checked against the host builtin (rule 4).
        for (uint32_t v : {0x00000001u, 0x80000000u, 0x00010000u, 0x0000FFFFu, 0xFFFFFFFFu}) {
            cpu.reset(); cpu.set_reg(1, v);
            run(0xE16F0F11);                    // CLZ r0, r1
            chk("CLZ vs __builtin_clz", cpu.reg(0), (uint32_t) __builtin_clz(v));
        }
        cpu.reset(); cpu.set_reg(1, 0);
        run(0xE16F0F11);
        chk("CLZ of 0 is 32", cpu.reg(0), 32);

        // BKPT takes the prefetch-abort vector (mode ABT = 0x17).
        cpu.reset();
        run(0xE1200070);                        // BKPT
        chk("BKPT -> prefetch abort", cpu.reg(15) == VEC_PABT && (cpu.cpsr() & 0x1f) == 0x17, 1);
    }

    // ---------------------------------------------------------------------
    // Saturating arithmetic QADD/QSUB/QDADD/QDSUB, checked against the HOST's
    // own vqadds_s32/vqsubs_s32 + FPSR QC bit - a genuinely independent oracle,
    // not hand-written expectations (which would encode the same misreading of
    // the operand order or doubling rule twice).
    {
        auto host_qc = []() { uint64_t f; __asm__ volatile("mrs %0,fpsr":"=r"(f)); return (int)((f>>27)&1); };
        auto host_clear = []() { uint64_t f; __asm__ volatile("mrs %0,fpsr":"=r"(f)); f &= ~(1u<<27); __asm__ volatile("msr fpsr,%0"::"r"(f)); };

        // op field is bits 22-21. Rn=19:16, Rd=15:12, Rm=3:0. Encode
        // QADD Rd,Rm,Rn = cccc 00010 op0 nnnn dddd 0000 0101 mmmm.
        auto enc = [](int op, int rd, int rm, int rn) {
            return 0xE1000050u | (op << 21) | (rn << 16) | (rd << 12) | rm;
        };

        struct { int op; int32_t rm, rn; } cs[] = {
            {0, 0x7fffffff, 1}, {0, 0x40000000, 0x40000000}, {0, (int32_t)0x80000000, -1}, {0, 5, 3},
            {1, (int32_t)0x80000000, 1}, {1, 0x7fffffff, -1}, {1, 10, 20},
        };
        for (auto &c : cs) {
            // Host reference for the non-doubling ops.
            host_clear();
            int32_t want = c.op == 0 ? vqadds_s32(c.rm, c.rn) : vqsubs_s32(c.rm, c.rn);
            int want_q = host_qc();

            cpu.reset();
            cpu.set_reg(1, (uint32_t) c.rm);   // Rm = r1
            cpu.set_reg(2, (uint32_t) c.rn);   // Rn = r2
            run(enc(c.op, 0, 1, 2));           // Q.. r0, r1, r2
            chk(c.op == 0 ? "QADD vs host" : "QSUB vs host", cpu.reg(0), (uint32_t) want);
            chk("  ...and Q flag", (cpu.cpsr() >> 27) & 1, (uint32_t) want_q);
        }

        // QDADD doubles Rn (not Rm): SAT(Rm + SAT(2*Rn)). 0x40000000 doubled
        // saturates to 0x7fffffff, so QDADD r0, #0, #0x40000000 = 0x7fffffff, Q set.
        cpu.reset();
        cpu.set_reg(1, 0);
        cpu.set_reg(2, 0x40000000);
        run(enc(2, 0, 1, 2));              // QDADD r0, r1, r2
        chk("QDADD doubles Rn", cpu.reg(0), 0x7fffffffu);
        chk("QDADD sets Q", (cpu.cpsr() >> 27) & 1, 1);

        // The Q flag is STICKY: a non-saturating op after a saturating one must
        // leave Q set.
        cpu.reset();
        cpu.set_reg(1, 0x7fffffff); cpu.set_reg(2, 1);
        run(enc(0, 0, 1, 2));              // QADD -> saturates, Q set
        chk("Q set after saturation", (cpu.cpsr() >> 27) & 1, 1);
        cpu.set_reg(1, 5); cpu.set_reg(2, 3);
        run(enc(0, 0, 1, 2));              // QADD 5+3, no saturation
        chk("Q stays set (sticky)", (cpu.cpsr() >> 27) & 1, 1);
        chk("  ...result still correct", cpu.reg(0), 8);
    }

    // ---------------------------------------------------------------------
    // LDRD/STRD (ARMv5TE): move a register PAIR to/from two consecutive words.
    {
        // STRD r0,r1 -> [r2] : mem[0x2000]=r0, mem[0x2004]=r1
        cpu.reset();
        cpu.set_reg(0, 0x11112222); cpu.set_reg(1, 0x33334444); cpu.set_reg(2, 0x2000);
        run(0xE1C200F0);                       // STRD r0, [r2]  (ext=1111, imm 0)
        chk("STRD low word",  ram.read32(0x2000), 0x11112222);
        chk("STRD high word", ram.read32(0x2004), 0x33334444);

        // LDRD r4,r5 <- [r2]
        cpu.reset();
        ram.write32(0x2000, 0xAAAABBBB); ram.write32(0x2004, 0xCCCCDDDD);
        cpu.set_reg(2, 0x2000);
        run(0xE1C240D0);                       // LDRD r4, [r2]  (ext=1101)
        chk("LDRD low -> r4",  cpu.reg(4), 0xAAAABBBB);
        chk("LDRD high -> r5", cpu.reg(5), 0xCCCCDDDD);

        // LDRD with immediate offset + writeback: LDRD r6,[r2,#8]!
        cpu.reset();
        ram.write32(0x2008, 0x01020304); ram.write32(0x200C, 0x05060708);
        cpu.set_reg(2, 0x2000);
        run(0xE1E260D8);                       // LDRD r6, [r2, #8]!
        chk("LDRD offset low",  cpu.reg(6), 0x01020304);
        chk("LDRD offset high", cpu.reg(7), 0x05060708);
        chk("LDRD writeback base", cpu.reg(2), 0x2008);

        // An odd Rt is UNPREDICTABLE - must trap, not corrupt r15.
        cpu.reset(); cpu.set_reg(2, 0x2000);
        run(0xE1C230D0);                       // LDRD r3 (odd) -> should trap
        chk("LDRD odd Rt traps", cpu.reg(15) == VEC_UNDEF && (cpu.cpsr() & 0x1f) == 0x1b, 1);
    }

    // ---------------------------------------------------------------------
    // DSP multiplies SMLAxy/SMULxy/SMLALxy/SMLAWy/SMULWy. Hand-computed values
    // (16x16 products are checkable by eye); Q via __builtin_add_overflow.
    // Encodings: Rd=19-16, Rn=15-12, Rs=11-8, Rm=3-0, x=bit5, y=bit6.
    //   op21=00 SMLA, 01 SMLAW/SMULW, 10 SMLAL, 11 SMUL.
    {
        auto enc = [](uint32_t op21, int x, int y, int rd, int rn, int rs, int rm) {
            return 0xE1000080u | (op21<<21) | (rd<<16) | (rn<<12) | (rs<<8)
                 | (y<<6) | (x<<5) | rm;
        };
        // SMULBB r0, r1, r2 : bottom(r1) * bottom(r2). 7 * 11 = 77.
        cpu.reset(); cpu.set_reg(1, 7); cpu.set_reg(2, 11);
        run(enc(3,0,0, 0,0,2,1));
        chk("SMULBB 7*11", cpu.reg(0), 77);
        // SMULTB: top(r1)=3 * bottom(r2)=11 = 33.  r1 = 3<<16 | 7.
        cpu.reset(); cpu.set_reg(1, (3u<<16)|7); cpu.set_reg(2, 11);
        run(enc(3,1,0, 0,0,2,1));
        chk("SMULTB top*bottom", cpu.reg(0), 33);
        // SMULBT: bottom(r1)=7 * top(r2)=5 = 35. r2 = 5<<16 | 11.
        cpu.reset(); cpu.set_reg(1, (3u<<16)|7); cpu.set_reg(2, (5u<<16)|11);
        run(enc(3,0,1, 0,0,2,1));
        chk("SMULBT bottom*top", cpu.reg(0), 35);
        // Signed halfword: bottom(r1) = -2 (0xFFFE), * 3 = -6.
        cpu.reset(); cpu.set_reg(1, 0xFFFE); cpu.set_reg(2, 3);
        run(enc(3,0,0, 0,0,2,1));
        chk("SMULBB signed -2*3", cpu.reg(0), (uint32_t)(-6));
        // SMLABB r0, r1, r2, r3 : 7*11 + 100 = 177.
        cpu.reset(); cpu.set_reg(1,7); cpu.set_reg(2,11); cpu.set_reg(3,100);
        run(enc(0,0,0, 0,3,2,1));
        chk("SMLABB 7*11+100", cpu.reg(0), 177);
        // SMLABB overflow sets Q: 0x40000000 + 0x40000000 (via 0x4000*0x10000... use acc).
        cpu.reset(); cpu.set_reg(1,0x4000); cpu.set_reg(2,0x4000); // 0x4000*0x4000=0x10000000
        cpu.set_reg(3,0x7fffffff);
        run(enc(0,0,0, 0,3,2,1));
        chk("SMLABB sets Q on overflow", (cpu.cpsr()>>27)&1, 1);
        // SMLALBB: RdHi:RdLo (r4:r0) += 7*11=77. start 0.
        cpu.reset(); cpu.set_reg(0,0); cpu.set_reg(4,0); cpu.set_reg(1,7); cpu.set_reg(2,11);
        run(enc(2,0,0, 4,0,2,1));   // RdHi=r4, RdLo=r0
        chk("SMLALBB lo", cpu.reg(0), 77);
        chk("SMLALBB hi", cpu.reg(4), 0);
        // SMULWB r0, r1, r2 : (r1 * bottom(r2)) >> 16.  r1=0x00020000, r2=3 -> 0x60000>>16=6.
        cpu.reset(); cpu.set_reg(1, 0x00020000); cpu.set_reg(2, 3);
        run(enc(1,1,0, 0,0,2,1));   // x=1 -> SMULW
        chk("SMULWB (0x20000*3)>>16", cpu.reg(0), 6);
    }

    // ---------------------------------------------------------------------
    // High vectors (CP15 r1 bit 13, the V bit). RISC OS sets HiProcVecs for
    // MACHINE=Tungsten, so its handlers live at 0xFFFF0000. Without this the
    // kernel boots fine and then spins forever at 0x0000000C on its first
    // exception, which looks nothing like a missing feature.
    {
        FlatRam r2(1u << 20);
        CP15 cp;
        ARM c2(r2);
        c2.set_cp15(&cp);

        // V clear: exceptions go to the low vectors.
        c2.reset();
        r2.write32(CODE, 0xE7FFFFFF);            // permanently undefined
        c2.set_reg(15, CODE);
        c2.step();
        chk("V=0 -> low vector", c2.reg(15), VEC_UNDEF);

        // V set: same exception goes to 0xFFFF0000 + vector.
        c2.reset();
        cp.write(0, 1, 0, 0, (1u << 13));        // CP15 r1 (op1=0,crn=1), V bit
        r2.write32(CODE, 0xE7FFFFFF);
        c2.set_reg(15, CODE);
        c2.step();
        chk("V=1 -> high vector", c2.reg(15), 0xFFFF0000u | VEC_UNDEF);
    }

    // ---------------------------------------------------------------------
    // CP15 CRn 0 holds several registers distinguished by op1/op2. Decoding on
    // crn alone returns the main ID for all of them, and RISC OS picks its
    // cache-maintenance routines from the CACHE TYPE register - so a core that
    // conflates them runs another CPU's cache code and faults far away.
    {
        CP15 cp;

        chk("CP15 main ID (op2=0)",    cp.read(0, 0, 0, 0), 0x69052420u);
        chk("CP15 cache type (op2=1)", cp.read(0, 0, 0, 1), 0x0B1AA1AAu);
        chk("ID and cache type differ", cp.read(0,0,0,0) != cp.read(0,0,0,1), 1);

        // The consequence the kernel actually acts on: ctype = bits 28:25.
        // 1 = WB_Crd (StrongARM), 5 = WB_Cal_LD (XScale).
        chk("ctype selects XScale (5)", (cp.read(0, 0, 0, 1) >> 25) & 0xF, 5);
        chk("kernel ID match &FFFFF700", cp.read(0,0,0,0) & 0xFFFFF700u, 0x69052400u);

        // ARMv6/v7 registers in the same CRn must read 0, not the main ID -
        // a non-zero cache level ID sends the kernel walking a cache hierarchy
        // this core does not have.
        chk("CLIDR (op1=1,op2=1) is 0", cp.read(1, 0, 0, 1), 0);
        chk("CSSELR (op1=2,op2=0) is 0", cp.read(2, 0, 0, 0), 0);
    }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Thumb-2 instructions observed in the ARM32 JavaScriptCore build.
    {
        cpu.set_arch_v7(true);cpu.reset();cpu.set_cpsr_raw(0x30);
        auto step=[&](unsigned h,unsigned l) {run(h|(l<<16));};
        cpu.set_reg(0,0x4000);ram.write32(0x4004,0xaabbccdd);
        step(0xe850,0x1f01);chk("LDREX offset",cpu.reg(1),0xaabbccdd);
        cpu.set_reg(2,42);step(0xe840,0x2301);
        chk("STREX status",cpu.reg(3),0);chk("STREX value",ram.read32(0x4004),42);
        step(0xe840,0x2301);chk("STREX consumed",cpu.reg(3),1);
        ram.write32(0x4000,0x12345678);
        step(0xe8d0,0x2f4f);chk("LDREXB",cpu.reg(2),0x78);
        step(0xf3bf,0x8f2f);step(0xe8c0,0x1f42);
        chk("CLREX STREXB",cpu.reg(2),1);chk("CLREX unchanged",ram.read32(0x4000),0x12345678);
        step(0xe8d0,0x2f5f);chk("LDREXH",cpu.reg(2),0x5678);
        step(0xe8c0,0x1f52);chk("STREXH",ram.read32(0x4000),0x1234ccdd);
        step(0xe8d0,0x267f);chk("LDREXD high",cpu.reg(6),42);
        cpu.set_reg(6,123);step(0xe8c0,0x2677);chk("STREXD high",ram.read32(0x4004),123);
        cpu.set_reg(0,1);ram.write8(CODE+5,7);step(0xe8df,0xf000);
        chk("TBB",cpu.reg(15),CODE+18);
        ram.write16(CODE+6,300);step(0xe8df,0xf010);
        chk("TBH",cpu.reg(15),CODE+604);
        cpu.set_reg(7,0xffffffff);cpu.set_reg(0,2);
        cpu.set_reg(6,4);cpu.set_reg(5,3);
        step(0xfbe7,0x6560); // UMAAL r6,r5,r7,r0
        chk("UMAAL low",cpu.reg(6),5);chk("UMAAL high",cpu.reg(5),2);
        step(0xfbc7,0x6500);
        chk("SMLAL signed low",cpu.reg(6),3);chk("SMLAL signed high",cpu.reg(5),2);
        cpu.set_reg(5,0x7fffffff);cpu.set_reg(0,3);
        step(0xfa80,0xf185);chk("RenderLayer QADD",cpu.reg(1),0x7fffffff);
        chk("Thumb QADD Q",cpu.cpsr()&PSR_Q,PSR_Q);
        cpu.set_reg(5,12);step(0xfa80,0xf1a5);chk("Thumb QSUB",cpu.reg(1),9);
        step(0xfa80,0xf195);chk("Thumb QDADD",cpu.reg(1),18);
        step(0xfa80,0xf1b5);chk("Thumb QDSUB",cpu.reg(1),6);
        chk("Thumb sticky Q",cpu.cpsr()&PSR_Q,PSR_Q);
        cpu.set_reg(0,0x40000000);cpu.set_reg(7,2);
        step(0xfb50,0xf117);chk("Skia SMMULR",cpu.reg(1),1);
        cpu.set_reg(0,0x80000001);step(0xf380,0x0208);chk("USAT negative",cpu.reg(2),0);
        step(0xf300,0x020f);chk("SSAT negative",cpu.reg(2),0xffff8000);
        cpu.set_reg(6,0x10500);step(0xf3a6,0x2308);chk("USAT ASR",cpu.reg(3),255);
        cpu.set_reg(0,0x20ff0080);cpu.set_reg(1,0x30fe0170);
        step(0xfac0,0xf051);chk("UQSUB8",cpu.reg(0),0x00010010);
        cpu.set_reg(7,0x4000);step(0xe8d7,0x267f);step(0xe8c7,0x0071);
        chk("STREXD same data",ram.read32(0x4004),0x00010010);
        // A generated Thumb-2 MOVW straddles a page. Respect the budget,
        // observe a rewritten instruction, and stop at an ARM return.
        ram.write16(0x1ffe,0xf240);ram.write16(0x2000,0x012a);
        ram.write16(0x2002,0x3101);ram.write16(0x2004,0x4700);
        cpu.set_reg(0,0x3000);cpu.set_reg(15,0x1ffe);
        chk("Thumb one step",cpu.jit_thumb_run(1),1);
        chk("Thumb split MOVW",cpu.reg(1),42);
        chk("Thumb budget",cpu.reg(15),0x2002);
        ram.write16(0x2002,0x3103);
        chk("Thumb BX stops burst",cpu.jit_thumb_run(64),2);
        chk("Thumb sees rewrite",cpu.reg(1),45);
        chk("Thumb BX target",cpu.reg(15),0x3000);
        chk("Thumb BX state",cpu.cpsr()&PSR_T,0);
        cpu.set_cpsr_raw(0x30);
        step(0xe8d0,0x2f6f);chk("reserved Thumb trap",cpu.mode(),0x1b);
    }

    printf("\n%d/%d passed%s\n", checks - fails, checks, fails ? "  <<< FAIL" : "");
    return fails ? 1 : 0;
}
