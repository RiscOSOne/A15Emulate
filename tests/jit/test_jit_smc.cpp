// SPDX-License-Identifier: CDDL-1.0
// Copyright (c) 2026 Martin Eastwood
// Part of IyonixVM. See LICENSE and PROVENANCE.md for provenance rules.
// CoreV5TE - self-modifying-code invalidation, over the REAL machine bus.
//
// Every other JIT test runs on a FlatRam harness that does not implement the
// SMC hooks at all (Bus::jit_mark_code_page and friends default to no-ops), so
// until this file existed the entire invalidation path - the thing standing
// between a guest that rewrites its own code and the JIT running a stale
// translation of it - had no test. Machine is the only Bus that implements it,
// so the test uses Machine.
//
// The initial tests use identity addressing. Native link and RAM tests
// below also exercise MMU permissions and remapping on the machine bus.
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <unistd.h>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#include <sys/stat.h>
#endif
#include <chrono>
#include <thread>

#include "../../Source/core/arm/arm.h"
#include "../../Source/core/arm/vfp.h"
#include "../../Source/core/jit/jit.h"
#include "../../Source/machine/machine.h"

using namespace corev5te;

static int fails = 0, checks = 0;
static void chk(const char *name, uint64_t got, uint64_t want)
{
    checks++;
    if (got == want) printf("  ok   %-46s %llx\n", name, (unsigned long long) got);
    else { fails++; printf("  FAIL %-46s got %llx want %llx\n", name,
                          (unsigned long long) got, (unsigned long long) want); }
}

// ARM ARM A5.1.3: MOV Rd, #imm8 (rotate 0) = cond 0011 1010 0000 Rd imm8.
static uint32_t mov_imm(int rd, uint8_t imm) { return 0xE3A00000u | ((uint32_t) rd << 12) | imm; }
static uint32_t branch_self() { return 0xEAFFFFFEu; }   // B . (offset -8 -> itself)

static bool slow_host_swi(uint32_t, ARM&, void *context)
{
    ++*static_cast<unsigned *>(context);
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    return true;
}

// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
static unsigned logical_branch_errors()
{
    Machine ram(16u<<20);
    ARM c(ram);
    c.set_arch_v7(true);
    c.reset();
    Jit j;
    unsigned pc=Machine::kRamBase+4096, errors=0, cases=0;
    for (unsigned op : {0u,1u,8u,9u,12u,13u,14u,15u})
    for (unsigned cond : {14u,0u,5u})
    for (unsigned branch=0;branch<15;++branch)
    for (unsigned arg : {0x02000000u,0x020000ffu,0x02000102u,0x02000201u,
                         1u,0x81u,0x21u,0x41u,0x61u,0x2e1u,0x211u,0x231u,0x251u,0x271u}) {
        unsigned dest=(op==8||op==9)?0u:3u;
        ram.write32(pc,(cond<<28)|(op<<21)|(1u<<20)|(dest<<12)|arg);
        ram.write32(pc+4,(branch<<28)|0x0a000003u);
        for (unsigned flags=0;flags<16;++flags)
        for (unsigned shift : {0u,1u,31u,32u,33u,255u,256u}) {
            unsigned expected[17];
            for (unsigned run=0;run<2;++run) {
                c.set_cpsr_raw(MODE_USR|((flags&1)?PSR_Q:0)|(flags<<28));
                for (unsigned r=0;r<15;++r)
                    c.set_reg(r,0xc370f58du*(r+1)^(flags*0x9e3779b9u));
                c.set_reg(2,shift);
                if (flags<4) c.set_reg(1,flags==0?0:flags==1?1:flags==2?0xffffffffu:0x80000000u);
                c.set_reg(15,pc);
                if (!run) { c.step(); c.step(); }
                else if (j.run(c,2)!=2) ++errors;
                for (unsigned r=0;r<17;++r) {
                    unsigned value=r==16?c.cpsr():c.reg(r);
                    if (!run) expected[r]=value;
                    else if (value!=expected[r]) ++errors;
                }
            }
            ++cases;
        }
        pc+=8;
    }
    printf("Logical operation and branch cases %u, native blocks %llu, differences %u\n",
           cases,(unsigned long long)j.blocks_executed(),errors);
    return errors+!j.blocks_executed();
}

// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
// Check single and double register lists against the interpreter. Include
// ascending and descending writeback, partial vectors, and boundary misses.
// Compare all 256 register bytes and both guard words on each side.
static unsigned vector_stream_errors()
{
    Machine ram(16u<<20);
    ARM c(ram); CP15 cp; MMU mmu(ram,cp);
    c.set_arch_v7(true); c.set_cp15(&cp); c.set_mmu(&mmu); c.reset();
    constexpr uint32_t base=Machine::kRamBase, table=base+0x4000;
    ram.write32(table,base|0xc02);
    cp.write(0,2,0,0,table); cp.write(0,3,0,0,5); cp.write(0,1,0,0,0x71);
    Jit j;
    unsigned pc=0x10000, cases=0, errors=0;
    const auto saved=vfp;
    vfp.fpexc=1u<<30;
    for(unsigned dp : {0u,1u})
    for(unsigned first : {0u,1u,4u,13u,16u,29u,31u})
    for(unsigned words=1;words<=32;++words)
    for(unsigned mode : {0x0c800000u,0x0ca00000u,0x0d200000u})
    for(unsigned load : {0u,1u}) {
        if ((dp && (words&1)) || first+(words>>dp)>32) continue;
        unsigned d=dp?first&15:first>>1, hi=dp?first>>4:first&1;
        unsigned op=0xe0030a00u|mode|(hi<<22)|(load<<20)|(d<<12)|(dp<<8)|words;
        ram.write32(base+pc,op); ram.write32(base+pc+4,0xeafffffeu);
        for(unsigned addr : {0x8000u,0x8004u,0x83fcu,0x8ffcu}) {
            unsigned expected[104]={};
            for(unsigned native=0;native<2;++native) {
                c.set_cpsr_raw(MODE_SVC|PSR_Q);
                c.set_reg(3,addr+((mode>>24)&1)*4*words); c.set_reg(15,pc);
                for(unsigned i=0;i<64;++i)vfp.regs.s[i]=0x81020304u*(i+3);
                for(unsigned i=0;i<36;++i)ram.write32(base+addr-8+i*4,0x7edcba98u*(i+5));
                uint32_t tmp=ram.read32(base+addr);
                bool fault=false; mmu.translate(addr,load?Acc::Read:Acc::Write,true,fault);
                if(fault || !c.vector_ram(addr,&tmp,4,load)){printf("Warm failed %x %x\n",addr,op);vfp=saved; return ~0u;}
                if(native) { if(j.run(c,2)!=2) ++errors; }
                else { c.step(); c.step(); }
                unsigned k=0;
                auto check=[&](unsigned x) {
                    if (!native) expected[k]=x;
                    else if(x!=expected[k])++errors;
                    ++k;
                };
                check(c.reg(3));check(c.reg(15));check(c.cpsr());check(vfp.fpexc);
                for(unsigned i=0;i<64;++i)check(vfp.regs.s[i]);
                for(unsigned i=0;i<36;++i)check(ram.read32(base+addr-8+4*i));
            }
            ++cases;
        }
        pc+=8;
    }
    vfp=saved;
    printf("Vector stream cases %u, blocks %llu, differences %u\n",cases,(unsigned long long)j.blocks_executed(),errors);
    return errors+!j.blocks_executed();
}

// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
// Compare flags, all registers, memory and fault address after one block.
// The second STREX must fail because the first consumes the reservation.
// Vary the byte lane, data overlap, arithmetic direction and page split.
static unsigned exclusive_update_errors()
{
    Machine ram(16u << 20);
    CP15 cp;
    MMU mmu(ram, cp);
    ARM c(ram);
    c.set_arch_v7(true);
    c.set_cp15(&cp);
    c.set_mmu(&mmu);
    c.reset();
    constexpr unsigned base = Machine::kRamBase, table = base + 0x4000, data = 0x1ffc;
    ram.write32(table, base | 0xc02);
    ram.write32(table + 4, 0);
    cp.write(0, 2, 0, 0, table);
    cp.write(0, 3, 0, 0, 1);
    cp.write(0, 1, 0, 0, 0x71);
    Jit j;
    unsigned cases = 0;
    for (unsigned kind = 0; kind < 32; ++kind) {
        unsigned width = (kind & 1) ? 0x400000 : 0, dest = (kind & 2) ? 2 : 1;
        unsigned pc = 0x20000 + kind * 8192 + ((kind & 8) ? 4092 : 64);
        unsigned code[] = {0xe1901f9f | width,
                           ((kind & 4) ? 0xe2410000 : 0xe2810000) | (dest << 12) |
                               ((kind & 16) ? 255 : 1),
                           0xe1803f90 | width | dest, 0xe1804f90 | width | dest, 0xeafffffa};
        for (unsigned k = 0; k < 5; ++k)
            ram.write32(base + pc + 4 * k, code[k]);
        for (unsigned i = 0; i < 128; ++i) {
            unsigned addr = data + (width ? (i & 3) : 0);
            if (i == 126)
                addr = 0x100000;
            unsigned answer[19] = {};
            for (unsigned jit = 0; jit < 2; ++jit) {
                ram.write32(base + data, (i % 5 == 0   ? 0xffffffffu
                                          : i % 5 == 1 ? 0
                                                       : i * 0x2397abcd));
                c.set_cpsr_raw(((i & 15) << 28) | MODE_USR);
                c.set_reg(0, addr);
                for (unsigned k = 1; k < 15; ++k)
                    c.set_reg(k, k + 200);
                c.set_reg(15, pc);
                if (jit)
                    j.run(c, 1);
                else
                    for (unsigned k = 0; k < 5 && c.mode() != MODE_ABT; ++k)
                        c.step();
                for (unsigned k = 0; k < 19; ++k) {
                    unsigned value = k < 16    ? c.reg(k)
                                     : k == 16 ? c.cpsr()
                                     : k == 17 ? cp.far()
                                               : ram.read32(base + data);
                    if (!jit)
                        answer[k] = value;
                    else if (answer[k] != value) {
                        printf("mismatch kind %u row %u r%u %x %x\n", kind, i, k, answer[k], value);
                        return 1;
                    }
                }
            }
            ++cases;
        }
    }
    printf("%u byte and word updates matched interpreter state and memory\n", cases);
    return cases != 4096 || !j.blocks_executed();
}

int main()
{
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // The diagnostic path deliberately routes RAM accesses through helpers.
    // Check that path too, retaining the same architectural expectations.
    const bool helper_ram = std::getenv("CoreV5TE_NO_INLINE_RAM") != nullptr;
    chk("exclusive byte and word updates vs interpreter",exclusive_update_errors(),0);
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Eight logs with the same offset in different MiB sections. The
    // second pass must either hit every write tag or miss on every log
    // with the original 256-slot configuration. Verify neighbouring data.
    {
        Machine ram(16u<<20);
        ARM c(ram); CP15 cp; MMU mmu(ram,cp); Jit j;
        c.set_arch_v7(true); c.set_cp15(&cp); c.set_mmu(&mmu); c.reset();
        constexpr unsigned base=Machine::kRamBase, table=base+0x4000;
        for (unsigned i=0;i<=8;++i) ram.write32(table+4*i,(base+(i<<20))|0xc02);
        cp.write(0,2,0,0,table); cp.write(0,3,0,0,1); cp.write(0,1,0,0,0x71);
        // The cache is scoped to a single Jit::run call. Keep both
        // passes in a single loop so the second one sees the first.
        for (unsigned i=0;i<8;++i) {
            ram.write32(base+0x1000+4*i,0xe8800006u|((3+i)<<16)); // STMIA Rn,{r1,r2}
            c.set_reg(3+i,((i+1)<<20)+0x6000);
        }
        ram.write32(base+0x1020,0xe2811001); // ADD r1,r1,#1
        ram.write32(base+0x1024,0xeafffff5); // B &1000
        c.set_reg(1,100); c.set_reg(2,0xcafebabe); c.set_reg(15,0x1000);
        chk("two write bank passes",j.run(c,20),20);
        chk("write pass counter",c.reg(1),102);
        bool miss=helper_ram || std::getenv("A15_SMALL_WRITES") ||
            std::getenv("CoreV5TE_NO_SCALAR_CACHE");
        if (!std::getenv("CoreV5TE_NO_BULK_TRANSFER"))
            chk("write bank transfer misses",c.jit_bulk_transfers(),miss?16:8);
        bool ok=true;
        for (unsigned i=1; i<=8; ++i) {
            const unsigned pa=base+(i<<20)+0x6000;
            ok &= ram.read32(pa)==101 && ram.read32(pa+4)==0xcafebabe &&
                  !ram.read32(pa-4) && !ram.read32(pa+8);
        }
        chk("eight independent write destinations",ok,1);
    }
    chk("VFP memory and writeback vs interpreter",vector_stream_errors(),0);
    chk("logical flags and branch predicates vs interpreter",logical_branch_errors(),0);
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Predicated BFI, BFC, SBFX and UBFX, including high bits and aliases.
    {
        Machine ram(16u<<20);
        ARM c(ram);
        c.set_arch_v7(true);
        c.reset();
        Jit j;
        unsigned pc=Machine::kRamBase+4096, errors=0;
        for (unsigned cond=0;cond<14;++cond) {
            for (unsigned op : {0x07d30018u,0x07df0f9fu,0x07a823d2u,0x07ff3053u}) {
                ram.write32(pc,(cond<<28)|op);
                ram.write32(pc+4,branch_self());
                for (unsigned flags=0;flags<16;++flags) {
                    unsigned expected[17];
                    for (unsigned run=0;run<2;++run) {
                        c.set_cpsr_raw(MODE_USR|PSR_Q|(flags<<28));
                        for (unsigned r=0;r<15;++r)
                            c.set_reg(r,0xc370f58du*(r+1)^(flags*0x9e3779b9u));
                        c.set_reg(15,pc);
                        if (run==0) { c.step(); c.step(); }
                        else if (j.run(c,2)!=2) ++errors;
                        for (unsigned r=0;r<17;++r) {
                            unsigned value=r==16?c.cpsr():c.reg(r);
                            if (run==0) expected[r]=value;
                            else if (value!=expected[r]) ++errors;
                        }
                    }
                }
                pc+=8;
            }
        }
        chk("predicated ARMv7 bit fields vs interpreter",errors,0);
    }
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Count two carries per sample. The load between ADDS and ADC must
    // not clobber the carry and a denied store cannot update its base.
    {
        Machine ram(16u<<20); CP15 cp; MMU mmu(ram,cp); ARM c(ram);
        c.set_arch_v7(true); c.set_cp15(&cp); c.set_mmu(&mmu); c.reset();
        Jit j;
        constexpr uint32_t base=Machine::kRamBase,table=base+0x4000;
        ram.write32(table,base|0xc02);ram.write32(table+4,(base+0x100000)|0xc02);
        cp.write(0,2,0,0,table);cp.write(0,3,0,0,1);cp.write(0,1,0,0,0x71);
        const uint32_t code[]={
            0xe4915004, // LDR r5,[r1],#4
            0xe0050594, // MUL r5,r4,r5
            0xe0955008, // ADDS r5,r5,r8
            0xe5920000, // LDR r0,[r2]
            0xe2a66000, // ADC r6,r6,#0
            0xe6f77075, // UXTAH r7,r7,r5
            0xe6ff9075, // UXTH r9,r5
            0xe0900005, // ADDS r0,r0,r5
            0xe4820004, // STR r0,[r2],#4
            0xe2a66000, // ADC r6,r6,#0
            0xe2533001, // SUBS r3,r3,#1
            0x1afffff3  // BNE start
        };
        for(unsigned k=0;k<12;k++)ram.write32(base+0x1000+4*k,code[k]);
        for(unsigned k=0;k<65;k++){
            ram.write32(base+0x6000+4*k,0x7fffffff);
            ram.write32(base+0x100000+4*k,0xffffffff);
        }
        c.set_cpsr_raw(MODE_USR|PSR_Q);c.set_reg(15,0x1000);
        c.set_reg(1,0x6000);c.set_reg(2,0x100000);c.set_reg(3,64);c.set_reg(4,2);
        c.set_reg(6,0);c.set_reg(7,0);c.set_reg(8,5);
        chk("carry loop budget",j.run(c,64*12),64*12);
        if (helper_ram) chk("carry uses scalar loads", j.read_blocks(), 0);
        else chk("carry block compiled",j.read_blocks(),1);
        chk("both carries retained",c.reg(6),128);
        chk("halfword accumulator",c.reg(7),192);
        chk("halfword extraction",c.reg(9),3);
        chk("carry input pointer",c.reg(1),0x6100);
        chk("carry output pointer",c.reg(2),0x100100);
        chk("carry final status",c.cpsr(),MODE_USR|PSR_Q|PSR_C|PSR_Z);
        unsigned bad=0;
        for(unsigned k=0;k<64;k++)bad+=ram.read32(base+0x100000+4*k)!=2;
        chk("stored each output",bad,0);
        ram.write32(table+4,(base+0x100000)|0x802);
        cp.write(0,8,7,0,0);
        c.set_reg(15,0x1000);c.set_reg(3,1);j.run(c,1);
        chk("revoked output write abort",c.mode(),MODE_ABT);
        chk("revoked output exception LR",c.reg(14),0x1028);
        chk("read pointer advanced once",c.reg(1),0x6104);
        chk("denied store no writeback",c.reg(2),0x100100);
        chk("no duplicated prefix",c.reg(6),129);
        chk("destination unchanged on abort",ram.read32(base+0x100100),0xffffffff);
    }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Scalar saturating instructions must keep NZCV and sticky Q, even
    // when the intermediate doubling alone saturates. Include aliases.
    {
        Machine ram(16u<<20); ARM c(ram); c.set_arch_v7(true); c.reset();
        Jit j;
        constexpr uint32_t pc=Machine::kRamBase+0x8000;
        const uint32_t data[]={0,1,0xffffffff,0x7fffffff,0x80000000,0x40000000,
            0xc0000000,0xbfffffff,0x3fffffff};
        unsigned errors=0;
        for(unsigned op=0;op<4;++op)for(unsigned rd=0;rd<3;++rd)
        for(unsigned pred=0;pred<15;++pred){
            const unsigned addr=pc+8*((op*3+rd)*15+pred);
            ram.write32(addr,(pred<<28)|0x01010050u|(op<<21)|(rd<<12));
            ram.write32(addr+4,branch_self());
            for(auto x:data)for(auto y:data)for(unsigned flags=0;flags<32;++flags){
                uint32_t expect[3]={},status=0;
                for(unsigned run=0;run<2;++run){
                    c.set_cpsr_raw(MODE_USR|(flags<<27));
                    c.set_reg(0,x);c.set_reg(1,y);c.set_reg(2,99);c.set_reg(15,addr);
                    if(!run){
                        c.step();c.step();status=c.cpsr();
                        for(unsigned i=0;i<3;i++)expect[i]=c.reg(i);
                    } else {
                        errors+=j.run(c,2)!=2;
                        errors+=c.cpsr()!=status || c.reg(15)!=addr+4;
                        for(unsigned i=0;i<3;i++)errors+=c.reg(i)!=expect[i];
                    }
                }
            }
        }
        chk("466560 saturating arithmetic comparisons",errors,0);
    }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Match each scalar operation separately, including overlapping registers.
    {
        Machine ram(16u<<20); ARM c(ram); c.set_arch_v7(true); c.reset();
        Jit j;
        constexpr uint32_t pc=Machine::kRamBase+0x5000;
        const uint32_t ops[]={0xeef81be7,0xeeb80b40,0xeeb70bc0,0xeef7faef,
            0xeeb40a60,0xeef40a40,0xeeb40bc1,0xeef40be1,0xeeb50ac0,0xeeb50b40,
            0x0eb40ac1,0x0eb71bc0,0xeef7fbef,0xeef8fbef};
        const uint64_t bits[]={0,0x8000000080000000ULL,0x7ff000007f800000ULL,
            0xfff00000ff800000ULL,0x7ff000017f800001ULL,0xfff800017fc00001ULL,
            0x3ff000003f800000ULL,1,0x7fefffffffffffffULL,0x800000007fffffffULL};
        unsigned errs=0;
        for(unsigned i=0;i<sizeof(ops)/sizeof(*ops);i++){
            const unsigned addr=pc+8*i;
            ram.write32(addr,ops[i]);ram.write32(addr+4,branch_self());
            for(unsigned k=0;k<100;k++) {
                VFP ref{};
                for(int run=0;run<2;run++){
                    c.set_cpsr_raw(MODE_USR|((k&1)?PSR_Z:0));c.set_reg(15,addr);
                    vfp_reset();vfp.fpscr=0xa8000010;
                    for(unsigned r=0;r<32;r++)vfp.regs.d[r]=bits[r%2?k/10:k%10];
                    if(!run){c.step();c.step();ref=vfp;}
                    else {
                        errs+=j.run(c,2)!=2;errs+=c.reg(15)!=addr+4;
                        errs+=vfp.fpscr!=ref.fpscr;
                        for(unsigned r=0;r<32;r++)errs+=vfp.regs.d[r]!=ref.regs.d[r];
                    }
                }
            }
        }
        chk("scalar conversions and comparisons",errs,0);
        vfp_reset();
    }

    // Compare the whole floating-point bank on normal, unordered and
    // skipped operations. A disabled VFP must trap before changing D1.
    {
        Machine ram(16u<<20); ARM c(ram); c.set_arch_v7(true); c.reset();
        Jit j;
        constexpr uint32_t pc=Machine::kRamBase+0x4000;
        const uint32_t words[]={
            0xee001b00, // VMLA.F64 D1,D0,D0
            0xee202b01, // VMUL.F64 D2,D0,D1
            0xee323b01, // VADD.F64 D3,D2,D1
            0xee334b42, // VSUB.F64 D4,D3,D2
            0x0e300b01, // VADDEQ.F64 D0,D0,D1
            0xf3b05584, // VMVN D5,D4
            0xf3b065c4, // VMVN Q3,Q2
            branch_self()
        };
        for(unsigned i=0;i<8;i++)ram.write32(pc+4*i,words[i]);
        for(unsigned k=0;k<4;k++){
            VFP reference{};
            for(unsigned run=0;run<2;run++){
                c.set_cpsr_raw(MODE_USR|((k&1)?PSR_Z:0));c.set_reg(15,pc);
                vfp_reset();vfp.fpscr=0x28000010;
                vfp.regs.d[0]=k<2?0x4000000000000000ULL:0x7ff0000000000001ULL;
                vfp.regs.d[1]=k<2?0x3ff0000000000000ULL:0x7ff8000000000066ULL;
                if(!run){
                    for(unsigned i=0;i<8;++i)c.step();
                    reference=vfp;
                } else {
                    chk("media guest budget",j.run(c,8),8);
                    chk("media final PC",c.reg(15),pc+28);
                    chk("media status",vfp.fpscr,reference.fpscr);
                    unsigned errs=0;
                    for(unsigned i=0;i<32;++i)errs+=vfp.regs.d[i]!=reference.regs.d[i];
                    chk("VFP and NEON register bank",errs,0);
                }
            }
        }
        c.set_reg(15,pc);vfp.fpexc=0;vfp.regs.d[1]=19;j.run(c,1);
        chk("disabled arithmetic traps",c.mode(),MODE_UND);
        chk("disabled arithmetic LR",c.reg(14),pc+4);
        chk("disabled arithmetic keeps destination",vfp.regs.d[1],19);
        vfp_reset();
    }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // A warm group can lose FPEXC.EN across task switches. The first
    // operation must fault with the correct PC and no register writes.
    {
        Machine ram(16u<<20); ARM c(ram); c.set_arch_v7(true); c.reset();
        Jit j; vfp_reset();
        constexpr uint32_t pc=Machine::kRamBase+0x2000;
        ram.write32(pc,0xe2800001);    // ADD r0,r0,#1
        ram.write32(pc+4,0xf3011011);  // VQADD.U8 D1,D1,D1
        ram.write32(pc+8,0xf3b10101);  // VCEQ.I8 D0,D1,#0
        ram.write32(pc+12,0xf3002050); // VQADD.U8 Q1,Q0,Q0
        ram.write32(pc+16,branch_self());
        c.set_reg(0,0);c.set_reg(15,pc);
        vfp.regs.d[1]=0x0080008000800080ULL;
        vfp.fpscr=0x20000000;
        j.run(c,5);
        chk("lane group compiled",j.lane_runs(),1);
        chk("odd lane saturation",vfp.regs.d[1],0x00ff00ff00ff00ffULL);
        chk("compare through alias",vfp.regs.d[0],0xff00ff00ff00ff00ULL);
        chk("even half forwarded",vfp.regs.d[2],vfp.regs.d[0]);
        chk("odd half forwarded",vfp.regs.d[3],vfp.regs.d[1]);
        chk("group cumulative saturation",vfp.fpscr,0x28000000);
        vfp.fpexc=0;vfp.regs.d[1]=123;vfp.fpscr=0;
        c.set_reg(15,pc);j.run(c,1);
        chk("disabled vector prefix committed",c.reg(0),2);
        chk("disabled group traps",c.mode(),MODE_UND);
        chk("disabled group first instruction LR",c.reg(14),pc+8);
        chk("disabled group no lane write",vfp.regs.d[1],123);
        chk("disabled group no QC",vfp.fpscr,0);
        c.set_cpsr_raw(MODE_SVC);
        vfp_reset();
        for(unsigned n=0;n<64;n++)ram.write32(pc+4*n,0xf3b10100);
        c.set_reg(15,pc);j.run(c,64);
        chk("64 vector ops reach limit",c.reg(15),pc+256);
        chk("64 vector toggles",vfp.regs.d[0],0);
        ram.write32(pc+252,0xf3b10101);
        c.set_reg(15,pc);j.run(c,64);
        chk("changed last lane instruction",vfp.regs.d[0],~uint64_t(0));
        vfp_reset();
    }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Checked read blocks must preserve flags across address probes and
    // abandon all speculative results before a late fault.
    {
        Machine ram(16u<<20); CP15 cp; MMU mmu(ram,cp); ARM c(ram);
        c.set_arch_v7(true); c.set_cp15(&cp); c.set_mmu(&mmu); c.reset();
        Jit j;
        constexpr uint32_t base=Machine::kRamBase, table=base+0x4000;
        ram.write32(table,base|0xc02);ram.write32(table+4,0);
        cp.write(0,2,0,0,table);cp.write(0,3,0,0,1);cp.write(0,1,0,0,0x71);
        const uint32_t code[]={
            0xe5994004, // LDR r4,[r9,#4]
            0xe0050794, // MUL r5,r4,r7
            0xe2866001, // ADD r6,r6,#1
            0xe1560008, // CMP r6,r8
            0xe79a0003, // LDR r0,[r10,r3]
            0xb0811005, // ADDLT r1,r1,r5
            0xe6ef2070, // UXTB r2,r0
            0xe02cc492, // MLA r12,r2,r4,r12
            0xe1a0b102, // MOV r11,r2,LSL #2
            0xe18bb007, // ORR r11,r11,r7
            0xe24bb002, // SUB r11,r11,#2
            0x1afffff3  // BNE start
        };
        for(unsigned k=0;k<12;k++)ram.write32(base+0x1000+4*k,code[k]);
        ram.write32(base+0x6004,11);ram.write32(base+0x7008,0x87654303);
        c.set_cpsr_raw(MODE_USR|PSR_Q); c.set_reg(9,0x6000); c.set_reg(10,0x7000);
        c.set_reg(6,0); c.set_reg(8,63); c.set_reg(7,5); c.set_reg(3,8);
        c.set_reg(1,0); c.set_reg(12,0); c.set_reg(15,0x1000);
        chk("resident input budget",j.run(c,63*12),63*12);
        if (helper_ram) chk("resident input prefix disabled", j.read_blocks(), 0);
        else chk("resident inputs compiled",j.read_blocks(),1);
        chk("resident input branch exit",c.reg(15),0x1030);
        chk("resident input signed predicate",c.reg(1),62*55);
        chk("resident input aliased accumulator",c.reg(12),63*33);
        chk("resident shifted byte",c.reg(11),11);
        chk("resident flags after second load",c.cpsr(),MODE_USR|PSR_Q|PSR_C|PSR_Z);
        c.set_reg(10,0x100000);c.set_reg(15,0x1000);c.set_reg(8,100);
        j.run(c,1);
        chk("late resident page fault",c.mode(),MODE_ABT);
        chk("resident fault precise LR",c.reg(14),0x1018);
        chk("resident prefix ran only once",c.reg(6),64);
        chk("resident suffix did not run",c.reg(1),62*55);
    }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // First back edge can jump directly to the current block. A changed
    // source must still be retranslated before a subsequent run.
    {
        Machine ram(16u<<20); ARM c(ram); CP15 cp; Jit j;
        c.set_arch_v7(true); c.set_cp15(&cp); c.reset();
        const uint32_t pc=Machine::kRamBase+4096;
        ram.write32(pc,0xe2811001);   // ADD r1,r1,#1
        ram.write32(pc+4,0xe0222001); // EOR r2,r2,r1
        ram.write32(pc+8,0xe2500001); // SUBS r0,r0,#1
        ram.write32(pc+12,0x1afffffb);// BNE start
        c.set_reg(15,pc); c.set_reg(0,16); c.set_reg(1,0); c.set_reg(2,0);
        c.set_cpsr_raw(MODE_SVC|PSR_Q|PSR_V|PSR_I);
        chk("cold native loop budget",j.run(c,64),64);
        chk("first back edge stays native",j.chained_blocks(),15);
        chk("single loop compiled",j.blocks_compiled(),1);
        chk("cold loop count",c.reg(1),16);
        chk("cold loop parity",c.reg(2),16);
        chk("cold loop exit",c.reg(15),pc+16);
        chk("zero and carry preserve lower status",c.cpsr(),MODE_SVC|PSR_Q|PSR_I|PSR_Z|PSR_C);
        ram.write32(pc,0xe2811002);
        c.set_reg(15,pc); c.set_reg(0,3);
        chk("back edge short budget",j.run(c,7),8);
        chk("modified loop count",c.reg(1),20);
        chk("modified loop branch",c.reg(15),pc);
        chk("modified loop recompiled",j.blocks_compiled(),2);
        // A predicated SUBS may not execute. The branch must see guest
        // flags even though testing the predicate involved a host branch.
        ram.write32(pc,0x12500001); // SUBSNE r0,r0,#1
        ram.write32(pc+4,0x0afffffd); // BEQ start
        c.set_cpsr_raw(MODE_SVC|PSR_Z); c.set_reg(0,100);
        j.run(c,16);
        chk("skipped SUBS unchanged",c.reg(0),100);
        chk("skipped SUBS branch",c.reg(15),pc);
    }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Check the first instruction in isolation so fallback cannot be
    // concealed by compiling the following branch.
    for (bool native : {false,true}) {
        Machine ram(16u<<20);
        ARM c(ram); CP15 cp; Jit j;
        c.set_arch_v7(true); c.set_cp15(&cp); c.reset();
        uint32_t pc=Machine::kRamBase+4096;
        const uint32_t flags=PSR_C|PSR_Q|PSR_Z;
        auto single=[&](uint32_t op, bool cps) {
            pc+=16;
            ram.write32(pc,op); ram.write32(pc+4,branch_self());
            c.set_reg(15,pc);
            if (!native) { c.step(); return; }
            auto before=j.blocks_compiled();
            j.run(c,1);
            chk(cps?"CPS executed in native block":"MLS executed in native block",
                j.blocks_compiled(),before+1);
        };
        c.set_cpsr_raw(flags|MODE_IRQ|PSR_I|PSR_F);
        c.set_reg(13,0x12345678);
        single(0xf10a00d3,true); // CPSIE if,#SVC
        chk("CPS changes mode and clears IF",c.cpsr(),flags|MODE_SVC);
        chk("CPS resumes after instruction",c.reg(15),pc+4);
        single(0xf10e01d2,true); // CPSID aif,#IRQ
        chk("CPS restores banked SP",c.reg(13),0x12345678);
        chk("CPS disables AIF",c.cpsr(),flags|MODE_IRQ|0x1c0);
        c.set_cpsr_raw(flags|MODE_USR|PSR_I);
        single(0xf10a00d3,true);
        chk("CPS ignored in user mode",c.cpsr(),flags|MODE_USR|PSR_I);
        c.set_cpsr_raw(flags|MODE_SVC|PSR_I);
        c.set_irq(true);
        single(0xf1080080,true);
        chk("CPSIE permits pending IRQ",c.take_pending_irq(),1);
        chk("CPSIE interrupt return",c.reg(14),pc+8);
        c.set_irq(false);
        for (uint32_t cond:{14u,0u,1u}) {
            c.set_cpsr_raw(flags|MODE_USR);
            c.set_reg(0,1); c.set_reg(2,3); c.set_reg(3,5);
            single((cond<<28)|0x00630392,false);
            chk("MLS aliased destination and predicate",c.reg(3),cond==1?5u:0xfffffff2u);
            chk("MLS preserves status",c.cpsr(),flags|MODE_USR);
        }
    }

    // Cortex-A15 with SCTLR.A clear must preserve byte offsets across words.
    for (bool native : {false, true}) {
        Machine ram(16u << 20);
        ARM c(ram);
        CP15 cp;
        c.set_arch_v7(true); c.set_cp15(&cp); c.reset();
        cp.write(0,1,0,0,0);
        Jit j;
        constexpr uint32_t code = Machine::kRamBase + 4096, data = code + 8192 - 4;
        ram.write32(data, 0x44332211); ram.write32(data+4, 0x88776655);
        ram.write32(code, 0xe5901000);     // LDR r1,[r0]
        ram.write32(code+4, 0xe5802000);   // STR r2,[r0]
        ram.write32(code+8, branch_self());
        c.set_reg(0,data+1); c.set_reg(2,0xaabbccdd); c.set_reg(15,code);
        if (native) {
            j.run(c,30);
            chk("unaligned block executed",j.blocks_executed()>0,1);
        } else { c.step(); c.step(); }
        chk("unaligned LDR",c.reg(1),0x55443322);
        chk("unaligned STR low",ram.read32(data),0xbbccdd11);
        chk("unaligned STR high",ram.read32(data+4),0x887766aa);

        ram.write32(code+16, 0xe1d030b0);  // LDRH r3,[r0]
        ram.write32(code+20, 0xe1d040f0);  // LDRSH r4,[r0]
        ram.write32(code+24, 0xe1c020b0);  // STRH r2,[r0]
        ram.write32(code+28, branch_self());
        c.set_reg(0,data+3); c.set_reg(15,code+16);
        if (native) j.run(c,30);
        else { c.step(); c.step(); c.step(); }
        chk("odd LDRH",c.reg(3),0xaabb);
        chk("odd LDRSH",c.reg(4),0xffffaabb);
        chk("odd STRH low",ram.read32(data),0xddccdd11);
        chk("odd STRH high",ram.read32(data+4),0x887766cc);
    }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // An assisted STRH rewrites the very next instruction.
    {
        Machine ram(16u << 20);
        ARM c(ram);
        CP15 cp;
        c.set_arch_v7(true); c.set_cp15(&cp); c.reset();
        Jit j;
        const uint32_t pc = Machine::kRamBase + 4096;
        ram.write32(pc,0xe1c010b0); // STRH r1,[r0]
        ram.write32(pc+4,mov_imm(2,1));
        ram.write32(pc+8,branch_self());
        c.set_reg(0,pc+4); c.set_reg(1,0x202a); c.set_reg(15,pc);
        j.run(c,8);
        chk("assisted store replaces following MOV",c.reg(2),42);
        chk("assisted store reported SMC",j.blocks_dropped()>0,1);

        ram.write32(pc+16,0xee070f35);
        ram.write32(pc+20,0xee070f3e);
        ram.write32(pc+24,0xf5dcf000); // PLD
        ram.write32(pc+28,0x01d010b0); // LDREQH with Z clear
        ram.write32(pc+32,0xf420078d); // VLD1 with FPEXC disabled
        ram.write32(pc+36,mov_imm(2,99));
        ram.write32(pc+40,branch_self());
        c.set_cpsr_raw(MODE_SVC); c.set_reg(15,pc+16);
        vfp.fpexc = 0;
        j.run(c,1);
        chk("cache operations reach lazy vector trap",c.mode(),MODE_UND);
        chk("lazy vector trap link",c.reg(14),pc+36);
        chk("conditional load skipped",c.reg(1),0x202a);
        chk("trap suppresses next MOV",c.reg(2),42);
        vfp_reset();
    }

    // Keep each multi-register load atomic with respect to its following
    // store. Include aliasing, opposing directions and a slice transition.
    for(unsigned n : {4u,8u,12u}) for(unsigned mode=0;mode<4;++mode) {
        Machine ram(16u<<20);
        CP15 cp; MMU mmu(ram,cp); ARM c(ram); Jit j;
        c.set_arch_v7(true); c.set_cp15(&cp); c.set_mmu(&mmu); c.reset();
        const unsigned base=Machine::kRamBase, table=base+0x4000;
        ram.write32(table,base|0xc02);
        cp.write(0,2,0,0,table);cp.write(0,3,0,0,5);cp.write(0,1,0,0,0x71);
        unsigned expect[512], values[12];
        for(unsigned i=0;i<512;++i)ram.write32(base+0x2000+4*i,expect[i]=i*103+7);
        unsigned src=mode==3?214:12,dst=mode==0?src+1:mode==1?236:mode==2?118:322;
        const unsigned mask=(1u<<n)-1;
        c.set_reg(13,0x2000+src*4);c.set_reg(14,0x2000+dst*4);
        for(unsigned i=0;i<12;++i) {
            ram.write32(base+0x1000+i*8,0xe8bd0000|mask);
            ram.write32(base+0x1004+i*8,(mode==1?0xe92e0000:0xe8ae0000)|mask);
            for(unsigned k=0;k<n;++k)values[k]=expect[src++];
            if(mode==1)dst-=n;
            for(unsigned k=0;k<n;++k)expect[dst+k]=values[k];
            if(mode!=1)dst+=n;
        }
        ram.write32(base+0x1060,branch_self());c.set_reg(15,0x1000);j.run(c,24);
        bool same=c.reg(13)==0x2000+src*4 && c.reg(14)==0x2000+dst*4;
        for(unsigned i=0;i<512;++i)same &= ram.read32(base+0x2000+4*i)==expect[i];
        for(unsigned i=0;i<n;++i)same &= c.reg(i)==values[i];
        chk("ordered block copies match word model",same,1);
        if (helper_ram) chk("copy fusion disabled", j.copy_runs(), 0);
        else chk("copy runs compiled",j.copy_runs(),3);
        if (helper_ram) chk("no fused long copy", c.jit_copy_hits(), 0);
        else chk("long copy uses checked RAM",c.jit_copy_hits()>0,1);
    }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // A full instruction slice, with a budget cut and an edited final store.
    // Use a word model that preserves group ordering even under aliasing.
    for (unsigned mode=0;mode<4;++mode) {
        Machine ram(16u<<20); CP15 cp; MMU mmu(ram,cp); ARM c(ram); Jit j;
        c.set_arch_v7(true); c.set_cp15(&cp); c.set_mmu(&mmu); c.reset();
        constexpr unsigned base=Machine::kRamBase, table=base+0x4000;
        ram.write32(table,base|0xc02);
        cp.write(0,2,0,0,table);cp.write(0,3,0,0,5);cp.write(0,1,0,0,0x71);
        const bool down=mode&1, reverse=mode&2;
        for(unsigned i=0;i<128;++i) {
            ram.write32(base+0x1000+i*8,(down?0xe93901fe:0xe8b901fe));
            ram.write32(base+0x1004+i*8,(reverse?0xe92a01fe:0xe8aa01fe));
        }
        const unsigned start=0x8000;
        unsigned model[3200],group[8];
        auto reset=[&](){
            for(unsigned i=0;i<3200;++i)ram.write32(base+start+4*i,model[i]=17*i+13);
            c.set_reg(9,start+4*(3+(down?1024:0)));
            c.set_reg(10,start+4*((mode==0?5:2011)+(reverse?1024:0)));
            c.set_reg(15,0x1000);
        };
        reset();j.run(c,256);reset();
        const auto before=j.blocks_executed();
        chk("long transfer budget",j.run(c,256),256);
        chk("long transfer enters native code",j.blocks_compiled()>0,1);
        if (helper_ram) chk("256 transfers use four 64-op blocks", j.blocks_executed()-before, 4);
        else chk("one native span on warm RAM",j.blocks_executed()-before,1);
        for(unsigned i=0;i<128;++i) {
            const auto src=3+8*(down?127-i:i),dst=(mode==0?5:2011)+8*(reverse?127-i:i);
            for(unsigned r=0;r<8;++r)group[r]=model[src+r];
            for(unsigned r=0;r<8;++r)model[dst+r]=group[r];
        }
        bool same=true;
        for(unsigned i=0;i<3200;++i)same &= ram.read32(base+start+4*i)==model[i];
        for(unsigned r=0;r<8;++r)same &= c.reg(1+r)==group[r];
        chk("span contents and last register group",same,1);
        reset();chk("short transfer budget",j.run(c,64),64);
        chk("short transfer PC",c.reg(15),0x1100);
        chk("short transfer writeback",c.reg(9),start+12+(down?3072:1024));
        ram.write32(base+0x13fc,0xe3a0002a);
        reset();c.set_reg(0,0);j.run(c,256);
        chk("span replacement at final word",c.reg(0),42);
    }

    // Two adjacent virtual pages mapped to nonadjacent, reversed frames.
    // Exercise both sides of the split and every addressing mode.
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Retain the short case and exercise a complete slice whose virtual
    // pages look adjacent, with a physical discontinuity in both ranges.
    // An early split takes one ordinary block and one contiguous tail.
    // A split in the last 32 pairs prevents each attempted extension.
    for(unsigned placement:{0u,1u,2u})
    for(unsigned mode=0;mode<16;++mode) {
        Machine ram(16u<<20);
        CP15 cp; MMU mmu(ram,cp); ARM c(ram); Jit j;
        c.set_arch_v7(true);c.set_cp15(&cp);c.set_mmu(&mmu);c.reset();
        constexpr unsigned base=Machine::kRamBase,table=base+0x4000,l2=base+0x8000;
        ram.write32(table,base|0xc02);ram.write32(table+4,l2|1);
        const uint32_t pages[]={base+0x30000,base+0x10000,base+0x70000,base+0x50000};
        cp.write(0,2,0,0,table);cp.write(0,3,0,0,1);cp.write(0,1,0,0,0x71);
        auto phys=[&](uint32_t va){return pages[(va-0x100000)>>12]+(va&4095);};
        for(unsigned i=0;i<4;++i) {
            ram.write32(l2+i*4,pages[i]|0x32);
            for(unsigned off=0;off<4096;off+=1024) {
                bool fault=false;
                mmu.translate(0x100000+i*4096+off,Acc::Read,true,fault);
            }
        }
        const bool up=mode&1,out=mode&4;
        const unsigned groups=placement?128:12;
        const int offset=placement==2?3696:96;
        uint32_t x=0x101000-12+(up?-offset:offset),y=0x103000-20+(out?-offset:offset);
        const uint32_t r9=x+(up?0:28)+(mode&2?(up?-4:4):0);
        const uint32_t r10=y+(out?0:28)+(mode&8?(out?-4:4):0);
        for(unsigned i=0;i<groups;++i) {
            ram.write32(base+0x1000+i*8,0xe83901fe|((mode&3)<<23));
            ram.write32(base+0x1004+i*8,0xe82a01fe|((mode>>2)<<23));
            for(unsigned k=0;k<8;++k)ram.write32(phys(x+i*(up?32:-32)+4*k),1+8*i+k);
        }
        ram.write32(base+0x1000+groups*8,branch_self());
        c.set_reg(9,r9);c.set_reg(10,r10);c.set_reg(15,0x1000);
        j.run(c,groups*2);
        bool same=c.reg(9)==r9+(up?groups*32:-groups*32) && c.reg(10)==r10+(out?groups*32:-groups*32);
        for(unsigned i=0;i<groups;++i)for(unsigned k=0;k<8;++k)
            same &= ram.read32(phys(y+i*(out?32:-32)+4*k))==1+8*i+k;
        chk("noncontiguous frame copy",same,1);
        if(groups==128) {
            if (helper_ram) chk("split span uses four 64-op blocks", j.blocks_executed(), 4);
            else chk("split span uses bounded groups",j.blocks_executed(),placement==2?4:2);
        }
        if (helper_ram) chk("split copy uses helpers", c.jit_bulk_transfers() >= groups && !c.jit_copy_hits(), 1);
        else chk("split group stays on checked path",c.jit_bulk_transfers()==0 && c.jit_copy_hits()>=3,1);
    }

    // A fault after four completed groups must point at the precise load
    // or store and retain the preceding instructions' writeback.
    for(bool store:{false,true}) {
        Machine ram(16u<<20);
        CP15 cp;MMU mmu(ram,cp);ARM c(ram);Jit j;
        c.set_arch_v7(true);c.set_cp15(&cp);c.set_mmu(&mmu);c.reset();
        constexpr unsigned base=Machine::kRamBase,table=base+0x4000;
        ram.write32(table,base|0xc02);ram.write32(table+4,0);
        cp.write(0,2,0,0,table);cp.write(0,3,0,0,1);cp.write(0,1,0,0,0x71);
        for(unsigned i=0;i<12;++i) {
            ram.write32(base+0x1000+i*8,0xe8b901fe);
            ram.write32(base+0x1004+i*8,0xe8aa01fe);
        }
        ram.write32(base+0x1060,branch_self());
        const unsigned x=store?0x9000:0xfff80,y=store?0xfff80:0x9000;
        c.set_reg(9,x);c.set_reg(10,y);c.set_reg(15,0x1000);j.run(c,1);
        chk("copy fault mode",c.mode(),MODE_ABT);
        chk("copy fault address",cp.far(),0x100000);
        chk("copy fault return",c.reg(14),store?0x102c:0x1028);
        chk("copy fault source",c.reg(9),x+(store?160:128));
        chk("copy fault destination",c.reg(10),y+128);
        if (helper_ram) chk("no fused copy before abort", c.jit_copy_hits(), 0);
        else chk("copy ran before abort",c.jit_copy_hits()>0,1);
    }

    // Repeated odd-sized lists exercise both directions and a final word.
    for (unsigned mode=0; mode<4; ++mode) {
        Machine ram(16u << 20);
        CP15 cp;
        MMU mmu(ram,cp);
        ARM c(ram);
        c.set_arch_v7(true); c.set_cp15(&cp); c.set_mmu(&mmu); c.reset();
        Jit j;
        constexpr uint32_t base = Machine::kRamBase, table = base + 0x4000;
        ram.write32(table,base | 0xc02);
        cp.write(0,2,0,0,table); cp.write(0,3,0,0,5); cp.write(0,1,0,0,0x71);
        ram.write32(base+0x1000,0xe830000e | (mode<<23)); // LDM r0!,{r1-r3}
        ram.write32(base+0x1004,0xe824000e | (mode<<23)); // STM r4!,{r1-r3}
        ram.write32(base+0x1008,0xeafffffc);
        const int delta = (mode&1) ? 12 : -12;
        const int offset = (mode&1) ? (mode&2 ? 4 : 0) : (mode&2 ? -12 : -8);
        for (int i=0; i<16; ++i)
            for (int k=0; k<3; ++k)
                ram.write32(base+0x2200+offset+i*delta+4*k,1+i*3+k);
        c.set_reg(0,0x2200); c.set_reg(4,0x3200); c.set_reg(15,0x1000);
        j.run(c,48);
        chk("bulk load writeback",c.reg(0),0x2200+16*delta);
        chk("bulk store writeback",c.reg(4),0x3200+16*delta);
        if (helper_ram) chk("two bulk helpers per iteration", c.jit_bulk_transfers(), 32);
        else chk("bulk hits bypass helpers",c.jit_bulk_transfers()<10,1);
        bool same=true;
        for (int i=0; i<16; ++i)
            for (int k=0; k<3; ++k)
                same &= ram.read32(base+0x3200+offset+i*delta+4*k)==uint32_t(1+i*3+k);
        chk("all repeated bulk words",same,1);
    }

    // Warm both tags before crossing into non-adjacent physical memory.
    {
        Machine ram(16u << 20);
        CP15 cp;
        MMU mmu(ram,cp);
        ARM c(ram);
        c.set_arch_v7(true); c.set_cp15(&cp); c.set_mmu(&mmu); c.reset();
        Jit j;
        constexpr uint32_t base = Machine::kRamBase, table = base + 0x4000;
        ram.write32(table,base | 0xc02);
        ram.write32(table+4,(base+0x200000) | 0xc02);
        ram.write32(table+8,(base+0x300000) | 0xc02);
        ram.write32(table+12,(base+0x500000) | 0xc02);
        cp.write(0,2,0,0,table); cp.write(0,3,0,0,5); cp.write(0,1,0,0,0x71);
        ram.write32(base+0x1000,0xe8b0000e); // LDMIA r0!,{r1-r3}
        ram.write32(base+0x1004,0xe8a4000e); // STMIA r4!,{r1-r3}
        ram.write32(base+0x1008,0xeafffffc);
        ram.write32(base+0xffffc,0x11);
        ram.write32(base+0x200000,0x22);
        ram.write32(base+0x200004,0x33);
        ram.write32(base+0x400000,0x44);
        c.set_reg(0,0xffffc-36); c.set_reg(4,0x2ffffc-36); c.set_reg(15,0x1000);
        j.run(c,12);
        chk("cross-boundary first word",ram.read32(base+0x3ffffc),0x11);
        chk("cross-boundary second word",ram.read32(base+0x500000),0x22);
        chk("cross-boundary third word",ram.read32(base+0x500004),0x33);
        chk("cross-boundary adjacent memory intact",ram.read32(base+0x400000),0x44);
    }

    // Fold known operands, then overwrite one with a live-in value.
    {
        Machine ram(16u << 20);
        ARM c(ram), ref(ram);
        c.set_arch_v7(true); ref.set_arch_v7(true);
        Jit j;
        const uint32_t pc = Machine::kRamBase+4096;
        const uint32_t ops[] = {0xe3e01000,0xe3a02003,0xe0010291,0xe2811004,
                                0xe0213002,0xe1a02004,0xe0833002,0xe1c35001};
        unsigned n=0;
        for (auto op : ops) ram.write32(pc+4*n++,op);
        ram.write32(pc+4*n,branch_self());
        for (uint32_t input : {0u,0x80000001u,0xffffffffu}) {
            for (ARM *cpu : {&c,&ref}) {
                cpu->reset(); cpu->set_reg(4,input); cpu->set_reg(15,pc);
            }
            for (unsigned i=0; i<n; ++i) ref.step();
            j.run(c,1);
            bool same = c.cpsr()==ref.cpsr();
            for (int i=0; i<16; ++i) same &= c.reg(i)==ref.reg(i);
            chk("constant run agrees with interpreter",same,1);
        }
    }

    // A hot translation may serve a whole contiguous VFP or NEON register
    // list, but never the next MMU slice, a code store or a revoked mapping.
    {
        Machine ram(16u << 20);
        ARM c(ram);
        CP15 cp;
        MMU mmu(ram, cp);
        c.set_arch_v7(true); c.set_cp15(&cp); c.set_mmu(&mmu); c.reset();
        constexpr uint32_t base = Machine::kRamBase, table = base + 0x4000;
        ram.write32(table,base | 0xc02);
        cp.write(0,2,0,0,table); cp.write(0,3,0,0,5); cp.write(0,1,0,0,0x71);
        uint32_t words[8]={1,2,3,4,5,6,7,8};
        bool fault=false;
        mmu.translate(0x2000,Acc::Write,true,fault);
        chk("hot vector RAM store",c.vector_ram(0x2000,words,32,false),1);
        chk("vector last word",ram.read32(base+0x201c),8);
        ram.write32(base+0x2004,0xab123456);
        chk("hot vector RAM load",c.vector_ram(0x2000,words,32,true),1);
        chk("vector register contents",words[1],0xab123456);
        chk("vector slice crossing declined",c.vector_ram(0x23f0,words,32,false),0);
        chk("vector unaligned declined",c.vector_ram(0x2001,words,32,true),0);
        ram.jit_mark_code_page(base+0x2004);
        chk("vector mixed code store declined",c.vector_ram(0x2000,words,32,false),0);
        cp.write(0,3,0,0,0);
        chk("vector revoked domain declined",c.vector_ram(0x2000,words,32,true),0);
        cp.write(0,3,0,0,5);
        cp.write(0,8,7,0,0);
        chk("vector invalidated mapping declined",c.vector_ram(0x2000,words,32,true),0);
    }

// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
    // Compare the Iris pixel and string loops with the interpreter. Warm
    // both directions before entry, including a partial hit at a slice end.
    for (unsigned pos : {0x2100u,0x23f0u,0x2101u}) {
        uint32_t expected[64+15+32];
        for (bool compiled : {false,true}) {
            Machine ram(16u << 20);
            ARM c(ram);
            CP15 cp;
            MMU mmu(ram,cp);
            c.set_arch_v7(true); c.set_cp15(&cp); c.set_mmu(&mmu); c.reset();
            constexpr uint32_t base=Machine::kRamBase,table=base+0x4000;
            ram.write32(table,base|0xc02);
            cp.write(0,2,0,0,table);cp.write(0,3,0,0,5);cp.write(0,1,0,0,0x71);
            uint32_t seed=0x9abd77;
            auto value=[&]() { return seed=1664525u*seed+1013904223u; };
            for(auto &word:vfp.regs.s)word=value();
            for(unsigned k=0;k<32;k++)ram.write32(base+(pos&~3u)+4*k,value());
            for(unsigned k=0;k<15;k++)c.set_reg(k,value());
            c.set_reg(0,pos); c.set_reg(1,pos+32); c.set_reg(12,16); c.set_reg(13,pos+96);
            constexpr uint32_t ops[]={
                0xf4200a1d,0xf3b11101,0xf3b10100,0xee103a10,0xee104a90,
                0xeee01b10,0xee055a90,0xf3c84c87,0xf3d8225a,0xf3880424,0xf3c8e4a4,
                0xf3c66c87,0xf401022c,0xf4a170ed,0xf48070ed,0xf4a174dd,0xf48074dd,
                0xed2d8b04,0xecbd8b04,0xed900b02,0xed011a01,0xecf19a01,
                0xf460c02f,0xee1c6b90,0xf441c00d
            };
            const uint64_t source=vfp.regs.d[22],factor=vfp.regs.d[7];
            unsigned pc=0x1000;
            for(auto op:ops){ram.write32(base+pc,op);pc+=4;}
            ram.write32(base+pc,branch_self());
            Jit j;
            c.set_reg(15,0x1000);
            bool fault=false;
            mmu.translate(pos,Acc::Write,true,fault);
            uint32_t tmp=0;
            chk("warm vector read",c.vector_ram(pos&~3u,&tmp,4,true),1);
            chk("warm vector write",c.vector_ram(pos&~3u,&tmp,4,false),1);
            if(compiled)j.run(c,1);
            else for(unsigned i=0;i<sizeof(ops)/4;i++)c.step();
            chk("vector block completion",c.reg(15),pc);
            for(unsigned lane=0;lane<8;lane++)
                chk("VMULL overlapping source", (vfp.regs.d[22+lane/4]>>(16*(lane%4)))&65535,
                    ((source>>(8*lane))&255)*((factor>>(8*lane))&255));
            unsigned i=0,diff=0;
            auto check=[&](uint32_t x){
                if(!compiled)expected[i]=x;
                else if(x!=expected[i]){++diff;printf("vector mismatch %u %x %x\n",i,x,expected[i]);}
                ++i;
            };
            for(auto word:vfp.regs.s)check(word);
            for(unsigned k=0;k<15;k++)check(c.reg(k));
            for(unsigned k=0;k<32;k++)check(ram.read32(base+(pos&~3u)+4*k));
            if(compiled)chk("Iris SIMD matches interpreter",diff,0);
        }
    }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // A single v7 physical page can supply all four adjacent slices.
    // Permissions are independent by mode and direction, and an alias
    // that replaces this TLB slot cannot inherit earlier access rights.
    {
        struct Counted : Machine {
            Counted() : Machine(16u<<20) {}
            unsigned reads=0,writes=0;
            const uint8_t *host_ptr(uint32_t pa) override {
                ++reads;return Machine::host_ptr(pa);
            }
            uint8_t *host_ptr_mut(uint32_t pa) override {
                ++writes;return Machine::host_ptr_mut(pa);
            }
        } ram;
        ARM c(ram);CP15 cp;MMU mmu(ram,cp);
        c.set_arch_v7(true);c.set_cp15(&cp);c.set_mmu(&mmu);c.reset();
        constexpr uint32_t base=Machine::kRamBase,table=base+0x4000,l2=base+0x8000;
        ram.write32(table,l2|1);
        ram.write32(l2+8,(base+0x2000)|0x32);
        ram.write32(table+64,(base+0x100000)|0x402);
        cp.write(0,2,0,0,table);cp.write(0,3,0,0,1);cp.write(0,1,0,0,0x71);
        bool fault=false;uint32_t pa=0;
        mmu.translate(0x2000,Acc::Read,false,fault);
        ram.reads=ram.writes=0;
        bool correct=true;
        for(unsigned k : {3456u,0u,1024u,2176u,4095u}) {
            auto *w=mmu.direct_write(0x2000+k,pa,false);
            if(!w || pa!=base+0x2000+k){correct=false;break;}
            *w=uint8_t(k+41);
            auto *p=mmu.direct_read(0x2000+k,&pa,false);
            correct &= p==w && pa==base+0x2000+k && ram.read8(pa)==uint8_t(k+41);
        }
        chk("v7 nonsequential page offsets",correct,1);
        chk("one host read mapping for four slices",ram.reads,1);
        chk("one host write mapping for four slices",ram.writes,1);
        mmu.translate(0x1002000,Acc::Read,true,fault);
        chk("colliding TLB entry denies unprivileged read",mmu.direct_read(0x1002000,&pa,false)==nullptr,1);
        chk("colliding TLB entry denies unprivileged write",mmu.direct_write(0x1002000,pa,false)==nullptr,1);
        chk("colliding TLB entry supervisor access",mmu.direct_write(0x1002000,pa,true)!=nullptr && pa==base+0x102000,1);
        chk("supervisor write cannot prime user write",mmu.direct_write(0x1002000,pa,false)==nullptr,1);
        cp.write(0,3,0,0,0);
        chk("domain change revokes cached access",mmu.direct_write(0x1002000,pa,true)==nullptr,1);
        cp.write(0,3,0,0,1);
        mmu.translate(0x2000,Acc::Write,false,fault);
        chk("user permission restored on original page",mmu.direct_write(0x2000,pa,false)!=nullptr,1);
        ram.write32(l2+8,(base+0x2000)|0x12);
        cp.write(0,8,7,1,0x2000);
        mmu.translate(0x2000,Acc::Read,true,fault);
        chk("same address permission downgrade",mmu.direct_write(0x2000,pa,false)==nullptr,1);
        chk("same address privileged read remains valid",mmu.direct_read(0x2000,&pa,true)!=nullptr,1);
    }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Different 16 MiB regions frequently use the same low page numbers.
    // Keep both translations, but force an actual collision with a third
    // address and verify its supervisor permission from the descriptor.
    {
        Machine ram(16u<<20); ARM c(ram); CP15 cp; MMU mmu(ram,cp);
        c.set_arch_v7(true); c.set_cp15(&cp); c.set_mmu(&mmu); c.reset();
        constexpr uint32_t base=Machine::kRamBase,table=base+0x4000;
        ram.write32(table,base|0xc02);
        ram.write32(table+64,(base+0x100000)|0x402);
        cp.write(0,2,0,0,table);cp.write(0,3,0,0,1);cp.write(0,1,0,0,0x71);
        bool fault=false;uint32_t pa=0;
        mmu.translate(0x2000,Acc::Read,false,fault);
        mmu.translate(0x1002000,Acc::Read,true,fault);
        chk("low page bits coexist",mmu.direct_read(0x2000,&pa,false)!=nullptr && pa==base+0x2000,1);
        chk("second region physical address",mmu.direct_read(0x1002000,&pa,true)!=nullptr && pa==base+0x102000,1);
        mmu.translate(0x1012000,Acc::Read,true,fault);
        chk("reused slot denies user access",mmu.direct_read(0x1012000,&pa,false)==nullptr,1);
        chk("old slot cannot alias a new section",mmu.direct_read(0x2000,&pa,false)==nullptr,1);
        chk("reused slot has new host offset",mmu.direct_read(0x1012000,&pa,true)!=nullptr && pa==base+0x112000,1);
    }
    // Change the physical mapping, invalidate a different 4 KiB part of
    // the same descriptor and check that both cached pointers disappear.
    for(unsigned bits:{16u,20u,24u}) for(unsigned op:{1u,3u}) {
        Machine ram(32u<<20);ARM c(ram);CP15 cp;MMU mmu(ram,cp);
        c.set_arch_v7(true); c.set_cp15(&cp);c.set_mmu(&mmu); c.reset();
        constexpr uint32_t base=Machine::kRamBase,table=base+0x4000,l2=base+0x8000;
        auto map=[&](unsigned phys) {
            if(bits==16) {
                ram.write32(table,l2|1);
                for(unsigned k=0;k<16;++k)ram.write32(l2+4*k,phys|0x31);
            } else for(unsigned k=0;k<(bits==24?16u:1u);++k)
                ram.write32(table+4*k,phys|(bits==24?0x40c02u:0xc02u));
        };
        map(base);
        cp.write(0,2,0,0,table);cp.write(0,3,0,0,1);cp.write(0,1,0,0,0x71);
        bool fault=false;uint32_t pa=0;
        chk("large mapping physical",mmu.translate(0x2000,Acc::Read,true,fault),base+0x2000);
        chk("warm large mapping",mmu.direct_write(0x2000,pa,true)!=nullptr,1);
        cp.write(0,8,7,op,0x21002000);
        chk("unrelated page leaves large read hot",mmu.direct_read(0x2000,&pa,true)!=nullptr,1);
        chk("unrelated page leaves large write hot",mmu.direct_write(0x2000,pa,true)!=nullptr,1);
        map(base+0x1000000);
        cp.write(0,8,7,op,(1u<<bits)-4096);
        chk("last slice retires first cached read",mmu.direct_read(0x2000,&pa,true)==nullptr,1);
        chk("last slice retires first cached write",mmu.direct_write(0x2000,pa,true)==nullptr,1);
        chk("large mapping redirected",mmu.translate(0x2000,Acc::Read,true,fault),base+0x1002000);
        cp.write(0,8,7,0,0);
        chk("all mappings flush",mmu.direct_read(0x2000,&pa,true)==nullptr,1);
    }

    // Wimp task switches replace small application pages frequently.
    // Exercise all four direct-pointer slices and both MVA forms.
    {
        Machine ram(16u<<20);
        ARM c(ram); CP15 cp; MMU mmu(ram,cp);
        c.set_arch_v7(true); c.set_cp15(&cp); c.set_mmu(&mmu); c.reset();
        constexpr uint32_t base=Machine::kRamBase,table=base+0x4000,l2=base+0x8000;
        ram.write32(table,l2|1);
        for(unsigned k=1;k<=3;k++)ram.write32(l2+4*k,(base+k*4096)|0x32);
        cp.write(0,2,0,0,table);cp.write(0,3,0,0,1);cp.write(0,1,0,0,0x71);
        bool fault=false;
        uint32_t pa=0;
        mmu.translate(0x3000,Acc::Read,true,fault);
        for(unsigned op:{1u,3u}) {
            const uint32_t page=op==1?0x2000:0x9000;
            mmu.translate(0x2000,Acc::Read,true,fault);
            for(unsigned k=0;k<4096;k+=1024) {
                ram.write32(base+page+k,op+k/1024);
                const auto *ptr=mmu.direct_read(0x2000+k,&pa,true);
                chk("v7 direct subregion",ptr?*ptr:0,op+k/1024);
                chk("v7 subregion physical address",pa,base+page+k);
            }
            ram.write32(l2+8,(base+0x9000)|0x32);
            cp.write(0,8,7,op,0x2000);
            chk("MVA invalidates selected page",mmu.direct_read(0x2000,&pa,true)==nullptr,1);
            chk("MVA keeps independent mapping",mmu.direct_read(0x3000,&pa,true)!=nullptr,1);
        }
        cp.write(0,8,7,0,0);
        chk("global TLB flush",mmu.direct_read(0x3000,&pa,true)==nullptr,1);
        ram.write32(base+0x9000,42);
        // Prime both RAM directions, then test success, retry without a
        // new reservation, a mismatched address and conditional MOVW.
        const uint32_t ops[]={
            0xe5940000,0xe5840000,0xe1943f9f,0xe1841f92,0xe1845f92,
            0xe1946f9f,0xe1878f92,0xe10f9000,0x1300a055,0x0300a011,
            0x1340a066,0xf57ff05b
        };
        uint32_t pc=0x1000;
        for(auto op:ops){ram.write32(base+pc,op);pc+=4;}
        ram.write32(base+pc,branch_self());
        Jit j; c.set_cpsr_raw(MODE_SVC);c.set_reg(4,0x2000);
        c.set_reg(7,0x2004);c.set_reg(2,76);c.set_reg(15,0x1000);
        j.run(c,1);
        chk("exclusive original value",c.reg(3),42);
        chk("exclusive success",c.reg(1),0);
        chk("exclusive consumed",c.reg(5),1);
        chk("exclusive new value",c.reg(6),76);
        chk("exclusive wrong address",c.reg(8),1);
        chk("status read",c.reg(9),MODE_SVC);
        chk("conditional MOVW and MOVT",c.reg(10),0x660055);
        chk("exclusive block reaches end",c.reg(15),pc);
    }

    // A lazy page must fault before vector writeback, then allow a retry.
    for (bool compiled : {false,true}) for (uint32_t op : {0xf403000du, 0xf423000du, 0xf403020du, 0xf423020du, 0xeca30b08u, 0xecb30b08u, 0xeca30b10u, 0xecb30b10u, 0xeca30b20u, 0xecb30b20u}) {
        Machine ram(16u << 20);
        ARM c(ram);
        CP15 cp;
        MMU mmu(ram, cp);
        c.set_arch_v7(true); c.set_cp15(&cp); c.set_mmu(&mmu); c.reset();
        constexpr uint32_t base = Machine::kRamBase, table = base + 0x4000;
        ram.write32(table, base | 0xc02);
        ram.write32(table+4, 0);
        cp.write(0,2,0,0,table); cp.write(0,3,0,0,5); cp.write(0,1,0,0,0x71);
        Jit j;
        ram.write32(base+0x1000, op);
        ram.write32(base+0x1004,branch_self());
        c.set_reg(3,0x100000); c.set_reg(15,0x1000);
        if (compiled) j.run(c,1); else c.step();
        if (compiled) chk("vector abort in translated block",j.blocks_executed(),1);
        chk("vector data abort",c.cpsr() & 31,MODE_ABT);
        chk("vector abort LR",c.reg(14),0x1008);
        chk("vector abort suppresses writeback",c.reg(3),0x100000);
        chk("vector fault address",cp.far(),0x100000);
        if (op == 0xf423000du)
            for(unsigned i=0;i<32;++i) ram.write8(base+0x100000+i,i);
        if (op == 0xf403000du)
            for(unsigned i=0;i<4;++i) vfp.regs.d[i]=0x0706050403020100ULL+i*0x1010101010101010ULL;
        ram.write32(table+4, (base+0x100000) | 0xc02);
        cp.write(0,8,7,0,0);
        c.set_reg(15,0x1000);
        if (compiled) j.run(c,1); else c.step();
        chk("vector retry advances once",c.reg(3),0x100000+((op>>28)==14 ? 4*(op&255) : 32));
        if (op == 0xf423000du)
            for(unsigned i=0;i<32;++i)
                chk("VLD4 channel byte",(vfp.regs.d[i%4]>>(8*(i/4)))&255,i);
        if (op == 0xf403000du)
            for(unsigned i=0;i<32;++i)
                chk("VST4 pixel byte",ram.read8(base+0x100000+i),16*(i%4)+i/4);
        if (op == 0xf423020du) {
            // Last byte of one section followed by a non-adjacent section.
            ram.write32(table+4,(base+0x200000) | 0xc02);
            cp.write(0,8,7,0,0);
            ram.write8(base+0xfffff,0x11);
            ram.write32(base+0x200000,0x55443322);
            c.set_reg(3,0xfffff); c.set_reg(15,0x1000); c.step();
            ram.write32(base+0x1004,0xf403020d);
            c.set_reg(3,0x2000); c.step();
            chk("VLD1 crosses disjoint sections",ram.read32(base+0x2000),0x44332211);
        }
    }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    {
        Machine ram(16u<<20); CP15 cp; MMU mmu(ram,cp); ARM c(ram); Jit j;
        c.set_arch_v7(true); c.set_cp15(&cp); c.set_mmu(&mmu); c.reset();
        constexpr unsigned pc=4096, base=Machine::kRamBase, table=base+0x4000;
        ram.write32(table,base|0xc02);ram.write32(table+4,0);
        cp.write(0,2,0,0,table); cp.write(0,3,0,0,1); cp.write(0,1,0,0,0x71);
        const unsigned code[]={0x2cb14b08,0x4cb12b04,0x2ca04b08,0x4ca02b04,
                               0x2cb17b02,0x4cf16a01,0x2ca07b02,0x4ce06a01,branch_self()};
        for(unsigned i=0;i<9;++i)ram.write32(base+pc+4*i,code[i]);
        const auto saved=vfp;
        unsigned cases=0;
        for(unsigned bits=0;bits<16;++bits)for(unsigned off:{0u,4u,976u,1020u,4084u})
        for(unsigned gap:{0u,4u,20u,0x2000u}){
            const unsigned src=0x8000+off,dst=src+gap;
            unsigned expected[64],data[16];
            for(unsigned i=0;i<32;++i)ram.write32(base+src+4*i,0x100031u*(i+1));
            if(gap>=128)for(unsigned i=0;i<16;++i)ram.write32(base+dst+4*i,0xacedu);
            for(unsigned i=0;i<16;++i)data[i]=ram.read32(base+dst+4*i);
            for(unsigned i=0;i<64;++i)vfp.regs.s[i]=expected[i]=0xabc00000u+i;
            unsigned n=0;
            for(unsigned i=0;i<4;++i)if(bits&((i&1)?8:2)){
                unsigned reg=i==0?8:i==1?4:i==2?14:13;
                for(unsigned k=0;k<(8u>>i);++k)expected[reg+k]=ram.read32(base+src+4*(n+k));
                for(unsigned k=0;k<(8u>>i);++k)data[n+k]=expected[reg+k];
                n+=8u>>i;
                if((i==1 || (i==0 && !(bits&8))) && gap<128)for(unsigned k=0;k<n;++k)ram.write32(base+dst+4*k,data[k]);
            }
            for(unsigned i=0;i<32;++i)ram.write32(base+src+4*i,0x100031u*(i+1));
            c.set_cpsr_raw(MODE_SVC|PSR_I|(bits<<28)); vfp.fpexc=1u<<30;
            c.set_reg(0,dst);c.set_reg(1,src);c.set_reg(15,pc);
            c.jit_load32(src,pc);c.jit_store32(dst,ram.read32(base+dst),pc);
            j.run(c,9);
            bool ok=c.reg(0)==dst+4*n && c.reg(1)==src+4*n && (c.cpsr()>>28)==bits;
            for(unsigned i=0;i<64;++i)ok&=vfp.regs.s[i]==expected[i];
            for(unsigned i=0;i<16;++i)ok&=ram.read32(base+dst+4*i)==data[i];
            cases+=ok;
        }
        chk("VFP tail flags, overlap and crossings",cases,320);
        c.set_cpsr_raw(MODE_SVC|PSR_I|PSR_C|PSR_N);
        c.set_reg(1,0x8000);c.set_reg(0,0x100000);c.set_reg(15,pc);
        j.run(c,9);
        chk("VFP tail store abort",c.mode(),MODE_ABT);
        chk("VFP tail fault address",cp.far(),0x100000);
        chk("VFP tail source committed",c.reg(1),0x8030);
        chk("VFP tail destination held",c.reg(0),0x100000);
        chk("VFP tail abort link",c.reg(14),pc+16);
        c.set_cpsr_raw(MODE_SVC|PSR_I|PSR_N);vfp.fpexc=0;c.set_reg(15,pc);j.run(c,9);
        chk("VFP tail disabled trap",c.mode(),MODE_UND);
        chk("VFP tail first active link",c.reg(14),pc+8);
        vfp=saved;
    }

    // Upper D registers, including a final vector at byte 240.
    // Repeat across a 1 KiB boundary to exercise the assist, then
    // check both copies and the untouched bytes on either side.
    for (unsigned offset : {0u, 960u}) {
        Machine ram(16u<<20);
        ARM c(ram);
        CP15 cp;
        MMU mmu(ram,cp);
        c.set_arch_v7(true); c.set_cp15(&cp); c.set_mmu(&mmu); c.reset();
        constexpr uint32_t base=Machine::kRamBase, table=base+0x4000;
        ram.write32(table,base|0xc02);
        cp.write(0,2,0,0,table); cp.write(0,3,0,0,5); cp.write(0,1,0,0,0x71);
        Jit j;
        ram.write32(base+0x1000,0xe5931000); // warm read
        ram.write32(base+0x1004,0xe5841000); // warm write
        ram.write32(base+0x1008,0xecf30b20); // VLDMIA r3!,{d16-d31}
        ram.write32(base+0x100c,0xece40b20); // VSTMIA r4!,{d16-d31}
        ram.write32(base+0x1010,branch_self());
        const uint32_t src=0x8000+offset, dst=src+4096;
        for(unsigned i=0;i<32;++i)ram.write32(base+src+4*i,0x56ab1234u+i);
        ram.write32(base+dst-4,81);ram.write32(base+dst+128,82);
        c.set_reg(3,src);c.set_reg(4,dst);c.set_reg(15,0x1000);
        j.run(c,5);
        chk("VLDM 128 writeback",c.reg(3),src+128);
        chk("VSTM 128 writeback",c.reg(4),dst+128);
        for(unsigned i=0;i<32;++i)chk("wide VFP data",ram.read32(base+dst+4*i),0x56ab1234u+i);
        chk("VSTM low guard",ram.read32(base+dst-4),81);
        chk("VSTM high guard",ram.read32(base+dst+128),82);
    }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // A checked exclusive pair should populate separate read and write tags.
    {
        Machine ram(16u<<20);
        ARM c(ram); CP15 cp; MMU mmu(ram,cp);
        c.set_arch_v7(true); c.set_cp15(&cp); c.set_mmu(&mmu); c.reset();
        constexpr uint32_t base=Machine::kRamBase, table=base+0x4000, data=0x8000;
        ram.write32(table,base|0xc02);ram.write32(table+4,0);
        cp.write(0,2,0,0,table);cp.write(0,3,0,0,1);cp.write(0,1,0,0,0x71);
        ram.write32(base+data,41);
        constexpr unsigned load=0xe1943f9f, store=0xe1841f92;
        c.set_reg(4,data);c.set_reg(2,42);
        c.jit_load32(data,0x1008);c.jit_begin_words();
        // Preserve the MMU translation, but require the exclusive pair
        // itself to populate the JIT tags when inline RAM is enabled.
        c.jit_forget_words();
        c.jit_assist(load,0x1000);
        chk("exclusive assist reads memory",c.reg(3),41);
        chk("exclusive assist read no fault",c.jit_take_fault(),0);
        c.jit_assist(store,0x1004);
        chk("exclusive assist writes memory",ram.read32(base+data),42);
        chk("exclusive assist success",c.reg(1),0);
        chk("exclusive assist store no fault",c.jit_take_fault(),0);
        if(!getenv("CoreV5TE_NO_VECTOR_RAM") && !getenv("CoreV5TE_WWATCH") &&
           !getenv("CoreV5TE_NO_SCALAR_CACHE") && !getenv("CoreV5TE_NO_INLINE_RAM")) {
            chk("exclusive read tag",c.jit_words().last_read,data);
            chk("exclusive write tag",c.jit_words().last_write,data);
        } else if (helper_ram) {
            chk("scalar exclusive read leaves tag cold", c.jit_words().last_read, UINT64_MAX);
            chk("scalar exclusive write leaves tag cold", c.jit_words().last_write, UINT64_MAX);
        }
        c.set_reg(2,43);c.jit_assist(store,0x1008);
        chk("reservation consumed",c.reg(1),1);
        chk("second store suppressed",ram.read32(base+data),42);
        c.jit_assist(load,0x1000);
        c.set_reg(4,data+4);c.jit_assist(store,0x1004);
        chk("mismatched reservation",c.reg(1),1);
        chk("mismatched address unchanged",ram.read32(base+data+4),0);
        c.set_reg(4,data);c.jit_assist(load,0x1000);c.set_reg(1,55);
        ram.write32(table,0);cp.write(0,8,7,0,0);
        c.jit_assist(store,0x1004);
        chk("revoked exclusive store fault",c.jit_take_fault(),1);
        chk("revoked exclusive mode",c.mode(),MODE_ABT);
        chk("revoked exclusive return",c.reg(14),0x100c);
        chk("revoked exclusive status",c.reg(1),55);
        chk("revoked exclusive memory",ram.read32(base+data),42);
    }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Interrupts and reset must not carry reservations into the next task.
    {
        Machine ram(16u<<20); ARM c(ram); c.set_arch_v7(true); c.reset();
        const uint32_t addr=Machine::kRamBase+0x8000;
        for(unsigned kind=0;kind<3;++kind) {
            c.set_cpsr_raw(MODE_SVC); c.set_reg(4,addr); ram.write32(addr,12);
            c.jit_assist(0xe1943f9f,0x1000);
            if(kind==0)c.reset();
            else {
                if(kind==1)c.set_irq(true);else c.set_fiq(true);
                chk("interrupt delivered",c.take_pending_irq(),true);
            }
            c.set_reg(4,addr);c.set_reg(2,51);c.set_reg(1,0);
            c.jit_assist(0xe1841f92,0x1004);
            chk("reservation cleared on reset or exception",c.reg(1),1);
            chk("stale store suppressed",ram.read32(addr),12);
        }
    }

    // GLib reference counts can live on a demand-paged heap.
    {
        Machine ram(16u << 20);
        ARM c(ram);
        CP15 cp;
        MMU mmu(ram, cp);
        c.set_arch_v7(true); c.set_cp15(&cp); c.set_mmu(&mmu); c.reset();
        constexpr uint32_t base = Machine::kRamBase, table = base + 0x4000;
        ram.write32(table, base | 0xc02);
        ram.write32(table+4, 0);
        cp.write(0,2,0,0,table); cp.write(0,3,0,0,5); cp.write(0,1,0,0,0x71);
        ram.write32(base+0x1000,0xe1943f9f); // LDREX r3,[r4]
        ram.write32(base+0x1004,0xe1841f92); // STREX r1,r2,[r4]
        c.set_reg(3,99); c.set_reg(4,0x100000); c.set_reg(15,0x1000);
        c.step();
        chk("LDREX on absent page traps",c.cpsr() & 31,MODE_ABT);
        chk("LDREX preserves destination",c.reg(3),99);
        ram.write32(table+4,(base+0x100000) | 0xc02);
        ram.write32(base+0x100000,2);
        cp.write(0,8,7,0,0);
        c.set_reg(15,0x1000); c.step();
        chk("retried LDREX",c.reg(3),2);
        ram.write32(table+4,0); cp.write(0,8,7,0,0);
        c.set_reg(1,77); c.set_reg(2,1); c.step();
        chk("STREX abort return",c.reg(14),0x100c);
        chk("STREX cannot report false success",c.reg(1),77);
    }

    // Exercise image-channel extraction and conditional returns encountered
    // in WebKit. Compare all registers and flags against the interpreter.
    {
        Machine ram(16u << 20);
        ARM c(ram), ref(ram);
        c.set_arch_v7(true); ref.set_arch_v7(true);
        Jit j;
        const uint32_t base = Machine::kRamBase+4096;
        unsigned ordinal=0;
        for (auto op : {0xe6f7c07cu,0xe6ff3073u,0xe7e73853u,0xe6af0473u,
                        0xe6bf0873u,0xe6e30c73u,0xe7af0853u,0xe7ff0053u,
                        0xe6ff1f33u,0xe6bf1fb3u,0xe6bf1f33u,0xe16f1f13u,
                        0xe0812397u,0xe0a3c397u,0xe0c12397u,0xe0e3c397u,
                        0x012fff1eu,0x112fff3eu}) {
            for (bool zero : {false,true}) {
                const uint32_t pc=base+16*ordinal++;
                ram.write32(pc,op); ram.write32(pc+4,branch_self());
                for (auto *cpu : {&c,&ref}) {
                    cpu->reset(); cpu->set_cpsr_raw(MODE_SVC|PSR_C|(zero?PSR_Z:0));
                    cpu->set_reg(3,0x80feb3c4); cpu->set_reg(7,0xfffff000);
                    cpu->set_reg(12,0xaabbccdd); cpu->set_reg(14,base+513);
                    cpu->set_reg(15,pc);
                }
                ref.step();
                auto before=j.blocks_executed();
                j.run(c,1);
                bool same=c.cpsr()==ref.cpsr();
                for (int r=0;r<16;++r) same &= c.reg(r)==ref.reg(r);
                chk("image operation agrees with interpreter",same,1);
                chk("image operation executed natively",j.blocks_executed()-before,1);
            }
        }
    }

    // Conditional branches must retire even when taken. A finite loop
    // distinguishes a budget exit from silently running to completion.
    {
        Machine ram(16u << 20);
        ARM c(ram);
        c.set_arch_v7(true); c.reset();
        Jit j;
        const uint32_t code = Machine::kRamBase+4096;
        ram.write32(code,0xe2500001); // SUBS r0,r0,#1
        ram.write32(code+4,0x1afffffd); // BNE code
        ram.write32(code+8,branch_self());
        c.set_reg(0,20); c.set_reg(15,code);
        j.run(c,16);
        chk("taken branch retires within budget",c.reg(0),12);
        chk("taken branch loop PC",c.reg(15),code);
        chk("taken branches train links",j.chained_blocks()>4,1);
        j.run(c,24);
        chk("untaken branch falls through",c.reg(15),code+8);
        ram.write32(code,0x1b000000); // BLNE code+8
        c.set_reg(15,code); c.set_reg(14,123);
        c.set_cpsr_raw(MODE_SVC | PSR_Z);
        j.run(c,1);
        chk("skipped BL retains LR",c.reg(14),123);
        chk("skipped BL advances PC",c.reg(15),code+4);
        c.set_reg(15,code); c.set_cpsr_raw(MODE_SVC);
        j.run(c,1);
        chk("taken BL sets LR",c.reg(14),code+4);
        chk("taken BL selects target",c.reg(15),code+8);
        ram.write32(code,0xe3053678); // MOVW r3,#0x5678
        ram.write32(code+4,0xe3413234); // MOVT r3,#0x1234
        ram.write32(code+8,0xe12fff3e); // BLX lr (read target before link)
        ram.write32(code+16,0xe12fff1e); // BX lr
        c.set_reg(15,code); c.set_reg(14,code+16);
        auto before=j.blocks_executed();
        j.run(c,4);
        chk("wide immediate pair",c.reg(3),0x12345678);
        chk("exchange link and return",c.reg(15),code+12);
        chk("native call and return",j.blocks_executed()-before,2);
        c.set_reg(14,code+33); c.set_reg(15,code+16);
        j.run(c,1);
        chk("exchange selects Thumb at budget boundary",c.cpsr() & PSR_T,PSR_T);
        chk("exchange clears target bit zero",c.reg(15),code+32);
    }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Verify that the read shortcut works for either ROM window, never
    // grants writes and does not widen the direct RAM interface.
    {
        Machine ram(16u<<20);
#ifdef _WIN32
        char name[]="a15-rom-read-XXXXXX";
        int fd=_mktemp_s(name,sizeof name)?-1:
            _open(name,_O_BINARY|_O_WRONLY|_O_CREAT|_O_EXCL,_S_IREAD|_S_IWRITE);
#else
        char name[]="/tmp/a15-rom-read-XXXXXX";
        int fd=mkstemp(name);
#endif
        uint32_t image[2048]={};
        image[1024]=0x12345678;image[2047]=0xabcd4321;
        bool wrote=fd>=0 && write(fd,image,sizeof image)==sizeof image;
        if(fd>=0)close(fd);
        bool loaded=wrote && ram.load_rom(name);
        if(fd>=0)unlink(name);
        chk("ROM fixture loaded",loaded,true);
        CP15 cp; MMU mmu(ram,cp); ARM c(ram);
        c.set_arch_v7(true);c.set_cp15(&cp);c.set_mmu(&mmu);c.reset();
        for(uint32_t alias:{0u,Machine::kRomAlias}) {
            const uint32_t a=alias+4096;
            c.jit_begin_words();
            chk("ROM first word",c.jit_load32(a,8),0x12345678);
            if(!getenv("CoreV5TE_NO_SCALAR_CACHE")) chk("ROM read recorded",c.jit_words().last_read,a);
            chk("ROM last byte",c.jit_load8(a+4095,8),0xab);
            chk("ROM bulk excluded",ram.jit_direct_ram(a,false)==Bus::DirectRam::None,true);
            chk("ROM store excluded",ram.jit_direct_ram(a,true)==Bus::DirectRam::None,true);
            chk("ROM no mutable pointer",ram.host_ptr_mut(a)==nullptr,true);
            chk("ROM following page",ram.jit_scalar_read(a+4096)==Bus::DirectRam::None,true);
            chk("ROM unchanged by bus store",(ram.write32(a,0),ram.read32(a)),0x12345678);
        }
    }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Independent unsigned loop and CMP flag oracle. Include wrap, zero,
    // entry predicates unrelated to the operands and partial budgets.
    {
        Machine ram(16u<<20); ARM c(ram); CP15 cp; Jit j;
        c.set_arch_v7(true); c.set_cp15(&cp); c.reset();
        constexpr uint32_t pc=Machine::kRamBase+0x1000;
        ram.write32(pc,0x91a02082);
        ram.write32(pc+4,0xe15200a1);
        ram.write32(pc+8,0x9afffffc);
        uint32_t seed=1893;
        auto next=[&](){return seed=seed*1664525u+1013904223u;};
        unsigned passed=0;
        for(unsigned t=0;t<8192;++t) {
            const unsigned budget=1+(t/16)%104;
            uint32_t x=next()>>(t%32), y=next();
            if(t%8==0)x=0;
            if(t%8==1)x=0x80000000u;
            if(t%8==2)x=1,y=0xffffffffu;
            if(t%8==3)y=0;
            if(t%8==4)x=y>>1;
            if(t%8==5)x=0xffffffffu;
            const uint32_t low=MODE_SVC|PSR_I|PSR_Q;
            uint32_t flags=low|((t/8&15)<<28);
            c.set_cpsr_raw(flags);
            c.set_reg(1,y);c.set_reg(2,x);c.set_reg(15,pc);
            const uint32_t limit=y>>1;
            unsigned used=0;
            do {
                if(!(flags&PSR_C) || (flags&PSR_Z)) x<<=1;
                const uint32_t diff=x-limit;
                flags=low|(diff&PSR_N)|(x==limit?PSR_Z:0)|(x>=limit?PSR_C:0)|
                    (((x^limit)&(x^diff)&PSR_N)?PSR_V:0);
                used+=3;
            } while(x<=limit && used<budget);
            const auto before=j.blocks_executed();
            const auto ran=j.run(c,std::min(used,budget));
            if(unsigned(ran)==used && j.blocks_executed()-before==used/3 &&
               c.reg(1)==y && c.reg(2)==x && c.cpsr()==flags &&
               c.reg(15)==(x<=limit?pc:pc+12)) ++passed;
        }
        chk("conditional scaling and budget",passed,8192);
        chk("scaling uses translated block",j.blocks_compiled(),1);
    }
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // A pre-indexed byte search stops at a NUL or returns via BX.
    {
        Machine ram(16u<<20); CP15 cp; MMU mmu(ram,cp); ARM c(ram); Jit j;
        c.set_arch_v7(true); c.set_cp15(&cp); c.set_mmu(&mmu); c.reset();
        constexpr unsigned pc=4096, base=Machine::kRamBase, table=base+0x8000;
        ram.write32(table,base|0xc02); ram.write32(table+4,0);
        cp.write(0,2,0,0,table); cp.write(0,3,0,0,1); cp.write(0,1,0,0,0x71);
        const uint32_t code[]={0xe1510003,0x012fff1e,0xe5f03001,0xe3530000,0x1afffffa};
        for(unsigned i=0;i<5;++i)ram.write32(base+pc+4*i,code[i]);
        constexpr unsigned flags=MODE_SVC|PSR_I|PSR_Q;
        auto start=[&](unsigned x,unsigned key) {
            c.set_cpsr_raw(flags|PSR_V);c.set_reg(15,pc);c.set_reg(0,x);
            c.set_reg(1,key);c.set_reg(3,77);c.set_reg(14,0x3001);
        };
        unsigned passed=0;
        for(unsigned n=1;n<=64;++n) {
            const unsigned x=0xfffff-n;
            for(unsigned i=1;i<=n;++i)ram.write8(base+x+i,i==n?0:i);
            for(unsigned k=1;k<=n;++k) {
                start(x,k);
                const auto before=j.blocks_executed();
                if(unsigned(j.run(c,5*k))==5*k && c.reg(0)==x+k && c.reg(3)==(k==n?0:k)
                   && c.cpsr()==(flags|PSR_C|(k==n?PSR_Z:0)) && c.reg(15)==(k==n?pc+20:pc)
                   && j.blocks_executed()-before==2*k)++passed;
            }
        }
        chk("byte search exact budgets and final byte",passed,2080);
        start(0xfffff-64,63);j.run(c,317);
        chk("byte search BX address",c.reg(15),0x3000);
        chk("byte search BX flags",c.cpsr(),flags|PSR_T|PSR_C|PSR_Z);
        ram.write8(base+0xfffff,98);
        start(0xfffff-64,99);j.run(c,323);
        chk("byte search abort",c.mode(),MODE_ABT);
        chk("byte search fault address",cp.far(),0x100000);
        chk("byte search fault writeback",c.reg(0),0xfffff);
        chk("byte search last good value",c.reg(3),98);
        ram.write32(base+pc+16,0x0afffffa);
        start(0xfffff-64,99);j.run(c,5);
        chk("byte search branch patch",c.reg(15),pc+20);
    }
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Compare two independently aligned streams through the final mismatch.
    // Repeated trips use checked translations within the same JIT slice.
    {
        Machine ram(16u<<20); CP15 cp; MMU mmu(ram,cp); ARM c(ram); Jit j;
        c.set_arch_v7(true); c.set_cp15(&cp); c.set_mmu(&mmu); c.reset();
        constexpr unsigned pc=4096, base=Machine::kRamBase, table=base+0x8000;
        ram.write32(table,base|0xc02); ram.write32(table+4,0);
        cp.write(0,2,0,0,table); cp.write(0,3,0,0,1); cp.write(0,1,0,0,0x71);
        const uint32_t code[]={0xe3530000,0x0a000005,0xe4d13001,0xe4d20001,0xe1530000,0x0afffff9};
        for(unsigned i=0;i<6;++i)ram.write32(base+pc+4*i,code[i]);
        unsigned passed=0;
        for(unsigned n=0;n<512;++n) {
            const unsigned x=pc+8192+1016+(n&3),y=pc+16384+1016+((n>>2)&3);
            const unsigned length=3+(n>>4);
            const bool less=n&1;
            for(unsigned i=0;i<length;++i) {
                ram.write8(base+x+i,i+1==length?(less?0:255):i+1);
                ram.write8(base+y+i,i+1==length?(less?255:0):i+1);
            }
            const unsigned flags=MODE_SVC|PSR_Q|PSR_I;
            c.set_reg(15,pc);c.set_reg(3,1);c.set_reg(1,x);c.set_reg(2,y);c.set_cpsr_raw(flags|PSR_V);
            const auto before=j.blocks_executed();
            if(unsigned(j.run(c,length*6))==length*6 && c.reg(15)==pc+24 &&
               c.reg(1)==x+length && c.reg(2)==y+length &&
               c.reg(3)==(less?0:255) && c.reg(0)==(less?255:0) &&
               c.cpsr()==(flags|(less?PSR_N:PSR_C)) &&
               j.blocks_executed()-before==2*length) ++passed;
        }
        chk("post-index byte pairs, flags and address boundaries",passed,512);
        chk("paired byte block translated",j.blocks_compiled(),2);
        // Copyright (c) RISC OS Technologies 2026. All rights reserved.
        // Stop at each possible block boundary in strings ending in NUL.
        // Place both terminators directly before an inaccessible section.
        constexpr unsigned flags=MODE_SVC|PSR_I|PSR_Q;
        unsigned precise=0;
        for(unsigned n=1;n<=64;++n) {
            const unsigned x=0x100000-n,y=0xa000-n;
            for(unsigned i=0;i<n;++i) {
                ram.write8(base+x+i,i+1<n?i+1:0);
                ram.write8(base+y+i,i+1<n?i+1:0);
            }
            for(unsigned k=0;k<=n;++k) {
                c.set_reg(15,pc); c.set_reg(3,1); c.set_reg(0,42);
                c.set_reg(1,x); c.set_reg(2,y); c.set_cpsr_raw(flags|PSR_V);
                const auto before=j.blocks_executed();
                const unsigned budget=6*k+2;
                const auto steps=j.run(c,budget);
                const unsigned byte=k==n?0:k;
                if(unsigned(steps)==budget && c.reg(15)==(k==n?pc+32:pc+8) &&
                   c.reg(1)==x+k && c.reg(2)==y+k &&
                   c.reg(3)==(k?byte:1) && c.reg(0)==(k?byte:42) &&
                   c.cpsr()==(flags|PSR_C|(k==n?PSR_Z:0)) &&
                   j.blocks_executed()-before==2*k+1)++precise;
            }
        }
        chk("string NUL, partial budgets and final mapped byte",precise,2144);
        // Two equal bytes warm both translations. At the third pair
        // one source crosses into an unmapped section.
        for (unsigned fault=1;fault<=2;++fault) {
            const unsigned x=fault==1?0xffffe:0x9000;
            const unsigned y=fault==2?0xffffe:0x9000;
            ram.write32(base+0x9000,0x00f2a171);
            ram.write16(base+0xffffe,0xa171);
            c.set_cpsr_raw(MODE_SVC|PSR_I); c.set_reg(15,pc);
            c.set_reg(3,1);c.set_reg(1,x); c.set_reg(2,y);
            j.run(c,15);
            chk("paired byte fault mode",c.mode(),MODE_ABT);
            chk("paired byte fault address",cp.far(),0x100000);
            chk("paired byte fault LR",c.reg(14),pc+(fault==1?16:20));
            chk("first byte exactly once",c.reg(1),x+(fault==1?2:3));
            chk("second byte not committed",c.reg(2),y+2);
            chk("first result on later fault",c.reg(3),fault==1?0xa1:0xf2);
            chk("last successful second result",c.reg(0),0xa1);
        }
        // Patch only the last word, outside the first two instructions.
        // Both inputs still match. BNE must now fall through on byte one.
        ram.write32(base+pc+20,0x1afffff9);
        ram.write32(base+0x9000,0x00776655);
        ram.write32(base+0xa000,0x00776655);
        c.set_cpsr_raw(flags); c.set_reg(15,pc); c.set_reg(3,1);
        c.set_reg(1,0x9000); c.set_reg(2,0xa000);
        j.run(c,6);
        chk("string comparison branch patch",c.reg(15),pc+24);
        chk("patched loop consumed one byte",c.reg(1),0x9001);
    }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    {
        Machine ram(16u<<20); CP15 cp; MMU mmu(ram,cp); ARM c(ram); Jit j;
        c.set_arch_v7(true); c.set_cp15(&cp); c.set_mmu(&mmu); c.reset();
        constexpr unsigned pc=4096, base=Machine::kRamBase, table=base+0x8000;
        ram.write32(table,base|0xc02); ram.write32(table+4,0);
        cp.write(0,2,0,0,table); cp.write(0,3,0,0,1); cp.write(0,1,0,0,0x71);
        const uint32_t code[]={0xe15c0002,0x0a000007,0xe79c4001,0xe08cc004,0xe15c000a,0xbafffff9};
        for(unsigned i=0;i<6;++i)ram.write32(base+pc+4*i,code[i]);
        constexpr unsigned flags=MODE_SVC|PSR_I|PSR_Q;
        auto start=[&](unsigned x,unsigned idx,unsigned end,unsigned lim){
            c.set_cpsr_raw(flags|PSR_V); c.set_reg(15,pc);
            c.set_reg(12,x); c.set_reg(1,idx); c.set_reg(2,end); c.set_reg(10,lim);
            c.set_reg(4,42);
        };
        unsigned correct=0;
        for(unsigned n=0;n<2048;++n){
            const unsigned len=2+n/32, stride=4+4*(n%4), mode=(n/4)%8;
            const unsigned addr=0x3fc0+(n&3)*4;
            const unsigned x=mode==5?0x80000000u:mode==6?0xfffffff0u:0x7000u;
            const unsigned step=mode==4?0:mode==3?0-stride:stride;
            for(unsigned i=0;i<len;++i)ram.write32(base+addr+i*step,step);
            const unsigned final=x+len*step;
            const unsigned limit=mode==0?final:mode==5?5u:0x60000000u;
            const unsigned sentinel=mode==1?final:0x11111111u;
            const unsigned budget=6*len+((mode==1 || mode==2)?2:0);
            start(x,addr-x,sentinel,limit);
            const auto before=j.blocks_executed();
            const auto steps=j.run(c,budget);
            const unsigned y=budget%6?sentinel:limit, diff=final-y;
            const unsigned nzcv=(diff&PSR_N)|(diff?0:PSR_Z)|(final>=y?PSR_C:0)|
                (((final^y)&(final^diff)&PSR_N)?PSR_V:0);
            if(unsigned(steps)==budget && c.reg(12)==final && c.reg(4)==step &&
               c.cpsr()==(flags|nzcv) && j.blocks_executed()-before==2*len+!!(budget%6) &&
               c.reg(15)==pc+(mode==0?24:mode==1?40:mode==2?8:0))++correct;
        }
        chk("offset walk signed limits, sentinels and budgets",correct,2048);
        // The second delta makes the third effective address
        // unaligned in an otherwise warm span. Use normal byte handling.
        for(unsigned offset=1;offset<=3;++offset) {
            ram.write32(base+0x9000,4); ram.write32(base+0x9004,4+offset);
            ram.write32(base+0x9008,7u<<(8*offset)); ram.write32(base+0x900c,0);
            start(0x9000,0,0,0x900f);
            j.run(c,18);
            chk("offset walk unaligned delta",c.reg(4),7);
            chk("offset walk unaligned pointer",c.reg(12),0x900f+offset);
            chk("offset walk unaligned exit",c.reg(15),pc+24);
        }
        ram.write32(base+0xffff8,4); ram.write32(base+0xffffc,4);
        start(0xffff8,0,0,0x200000);
        j.run(c,15);
        chk("offset walk precise fault",c.mode(),MODE_ABT);
        chk("offset walk fault address",cp.far(),0x100000);
        chk("offset walk abort link",c.reg(14),pc+16);
        chk("offset walk fault pointer",c.reg(12),0x100000);
        chk("offset walk last load",c.reg(4),4);
        ram.write32(base+pc+20,0xaafffff9);
        start(0xffff8,0,0,0x200000);
        j.run(c,6);
        chk("offset walk rewritten final branch",c.reg(15),pc+24);
    }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Compare carry-based division with single stepping, including
    // resumptions, overflowing high words and non-standard quotient seeds.
    {
        Machine ram(16u<<20); ARM c(ram); CP15 cp; Jit j;
        c.set_arch_v7(true);c.set_cp15(&cp);c.reset();
        constexpr uint32_t pc=Machine::kRamBase+0x1000;
        const uint32_t code[]={0xe0944004,0xe0a55005,0xe1550006,0x20455006,0xe0b77007,0x3afffff9};
        for(unsigned i=0;i<6;i++)ram.write32(pc+4*i,code[i]);
        uint32_t seed=351;
        auto next=[&](){return seed=seed*1664525u+1013904223u;};
        unsigned passed=0;
        for(unsigned t=0;t<8192;t++) {
            uint32_t lo=next(), d=(next()>>1)+1, hi=next()%d, q=1;
            unsigned budget=192;
            switch(t%16) {
                case 0:d=0;break;
                case 1:hi=d;break;
                case 2:d=0x80000000u;hi=d-1;break;
                case 3:d=0xffffffffu;hi=0;break;
                case 4:d=0x80000001u;hi=d-1;break;
                case 5:q=next();break;
                case 6:q=0;break;
                case 7:lo=0;hi=0;break;
                case 8:budget=186;break;
                case 9:budget=187;break;
                case 10:case 11:budget=next()%191+1;break;
                case 12:d=1;hi=0;break;
                case 13:q=2;break;
                case 14:q=3;break;
                case 15:q=(next()>>(t/16%32))|1;break;
            }
            auto reset=[&](){
                c.set_cpsr_raw(MODE_SVC|PSR_I|PSR_Q|PSR_V);
                c.set_reg(4,lo);c.set_reg(5,hi);c.set_reg(6,d);c.set_reg(7,q);c.set_reg(15,pc);
            };
            reset();
            unsigned used=0;
            do {
                for(int i=0;i<6;i++)c.step();
                used+=6;
            }while(c.reg(15)==pc && used<budget);
            const auto l=c.reg(4),h=c.reg(5),v=c.reg(7),flags=c.cpsr(),target=c.reg(15);
            reset();
            const auto before=j.blocks_executed();
            if(unsigned(j.run(c,std::min(used,budget)))==used &&
               c.reg(4)==l && c.reg(5)==h && c.reg(6)==d && c.reg(7)==v &&
               c.cpsr()==flags && c.reg(15)==target && j.blocks_executed()-before==used/6)++passed;
        }
        chk("carry division matches interpreter",passed,8192);
        chk("carry division single translated block",j.blocks_compiled(),1);
    }
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Compare byte streams with a conditional difference destination.
    // Exercise zero in either operand, adjacent mapped slices and early stops.
    {
        Machine ram(16u<<20); CP15 cp; MMU mmu(ram,cp); ARM c(ram); Jit j;
        c.set_arch_v7(true); c.set_cp15(&cp); c.set_mmu(&mmu); c.reset();
        constexpr unsigned pc=4096, base=Machine::kRamBase, table=base+0x8000;
        ram.write32(table,base|0xc02); ram.write32(table+4,0);
        cp.write(0,2,0,0,table); cp.write(0,3,0,0,1); cp.write(0,1,0,0,0x71);
        const uint32_t code[]={0xe4d1e001,0xe4d38001,0xe35e0000,0x01a0400e,
                               0xe05e9008,0x11a04009,0xe35e0000,0x0a000001,
                               0xe15e0008,0x0afffff5};
        for(unsigned i=0;i<10;++i)ram.write32(base+pc+4*i,code[i]);
        // The NUL exit has two spare instructions. Consume those in
        // a distinct block to check the exact fast-path debit.
        ram.write32(base+pc+40,0xe1a00000);
        ram.write32(base+pc+44,branch_self());
        constexpr unsigned flags=MODE_SVC|PSR_I|PSR_Q;
        unsigned precise=0;
        for(unsigned n=0;n<2048;++n) {
            const unsigned x=0x3ff0+(n&3),y=0x5ff0+((n>>2)&3);
            const unsigned length=2+(n>>6);
            const unsigned a[]={0,0,1,2,255,5,5,5},b[]={0,255,0,255,2,5,5,5};
            const unsigned k=(n>>3)&7, u=a[k],v=b[k];
            for(unsigned i=0;i<length;++i) {
                ram.write8(base+x+i,i+1<length?47:u);
                ram.write8(base+y+i,i+1<length?47:v);
            }
            c.set_cpsr_raw(flags|PSR_V); c.set_reg(15,pc); c.set_reg(4,42);
            c.set_reg(1,x); c.set_reg(3,y);
            const auto before=j.blocks_executed();
            const bool half=k==7;
            const unsigned budget=10*length-(half?2:0);
            const auto steps=j.run(c,budget);
            const unsigned nzcv=(!u || u==v)?PSR_Z|PSR_C:(u<v?PSR_N:PSR_C);
            if(unsigned(steps)==budget &&
               c.reg(15)==(half?pc+32:(!u?pc+44:(u==v?pc:pc+40))) &&
               c.reg(1)==x+length && c.reg(3)==y+length && c.reg(14)==u &&
               c.reg(8)==v && c.reg(4)==(u && u==v?42:u-v) && c.reg(9)==u-v &&
               c.cpsr()==(flags|(half?PSR_C:nzcv)) &&
               j.blocks_executed()-before==2*length-half)++precise;
        }
        chk("conditional difference flags and partial blocks",precise,2048);
        // An abort banks the original LR holding the loaded byte.
        // Restore the original register bank before checking it.
        for(unsigned fault=1;fault<=2;++fault) {
            const unsigned x=fault==1?0xffffe:0x9000;
            const unsigned y=fault==2?0xffffe:0x9000;
            ram.write32(base+0x9000,0x00f2a171);
            ram.write16(base+0xffffe,0xa171);
            c.set_cpsr_raw(flags); c.set_reg(15,pc); c.set_reg(4,42);
            c.set_reg(1,x); c.set_reg(3,y);
            j.run(c,21);
            chk("difference abort",c.mode(),MODE_ABT);
            chk("difference faulting byte",cp.far(),0x100000);
            chk("difference fault LR",c.reg(14),pc+(fault==1?8:12));
            c.set_cpsr_raw(flags);
            chk("first pointer committed once",c.reg(1),x+(fault==1?2:3));
            chk("second pointer held",c.reg(3),y+2);
            chk("first byte in original LR",c.reg(14),fault==1?0xa1:0xf2);
            chk("last second byte",c.reg(8),0xa1);
            chk("difference held",c.reg(4),42);
        }
        ram.write32(base+pc+36,0x1afffff5);
        c.set_reg(1,0x9000); c.set_reg(3,0x9001);
        c.set_reg(15,pc); c.set_cpsr_raw(flags);
        j.run(c,10);
        chk("difference branch rewrite",c.reg(15),pc);
    }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // The end pointer can be either input and either CMP operand.
    // Embedded NULs in counted data are ordinary bytes.
    for(unsigned form=0;form<8;++form) {
        Machine ram(16u<<20); CP15 cp; MMU mmu(ram,cp); ARM c(ram); Jit j;
        c.set_arch_v7(true); c.set_cp15(&cp); c.set_mmu(&mmu); c.reset();
        constexpr unsigned pc=4096, base=Machine::kRamBase, table=base+0x8000;
        ram.write32(table,base|0xc02); ram.write32(table+4,0);
        cp.write(0,2,0,0,table); cp.write(0,3,0,0,1); cp.write(0,1,0,0,0x71);
        unsigned ptr=(form&1)?2:1;
        const uint32_t code[]={(form&2)?0xe1540000u|ptr:0xe1500004u|(ptr<<16),
            0x0a000005,0xe4d13001,0xe4d20001,(form&4)?0xe1500003u:0xe1530000u,
            0x0afffff9,branch_self(),branch_self(),branch_self()};
        for(unsigned i=0;i<9;++i)ram.write32(base+pc+4*i,code[i]);
        constexpr unsigned flags=MODE_SVC|PSR_I|PSR_Q;
        unsigned precise=0;
        for(unsigned n=1;n<=80;++n) {
            const unsigned x=0x100000-n,y=0xb007-n;
            for(unsigned i=0;i<n;++i) {
                const unsigned byte=(i*127)&255;
                ram.write8(base+x+i,byte);
                ram.write8(base+y+i,byte);
            }
            for(unsigned k=0;k<=n;++k) {
                c.set_cpsr_raw(flags|PSR_V); c.set_reg(15,pc);
                c.set_reg(1,x); c.set_reg(2,y); c.set_reg(3,33); c.set_reg(0,99);
                c.set_reg(4,(ptr==1?x:y)+n);
                const auto before=j.blocks_executed();
                const unsigned budget=6*k+2;
                const auto steps=j.run(c,budget);
                const unsigned byte=((k-1)*127)&255;
                const unsigned nzcv=(k==n)?PSR_C|PSR_Z:(form&2)?PSR_C:PSR_N;
                if(unsigned(steps)==budget && c.reg(15)==(k==n?pc+32:pc+8) &&
                   c.reg(1)==x+k && c.reg(2)==y+k &&
                   c.reg(3)==(k?byte:33) && c.reg(0)==(k?byte:99) &&
                   c.cpsr()==(flags|nzcv) && j.blocks_executed()-before==2*k+1)++precise;
            }
            ram.write8(base+x+n-1,0xff);
            ram.write8(base+y+n-1,0);
            c.set_reg(15,pc); c.set_reg(1,x); c.set_reg(2,y); c.set_cpsr_raw(flags);
            if(j.run(c,6*n)==int(6*n) && c.reg(15)==pc+24 &&
               c.reg(1)==x+n && c.reg(2)==y+n && c.reg(3)==255 && c.reg(0)==0 &&
               c.cpsr()==(flags|((form&4)?PSR_N:PSR_C)))++precise;
        }
        chk("bounded byte pairs, limits and comparison order",precise,3400);
    }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Contrast full division with short budgets, arbitrary shifts and
    // zero divisors. Every case uses the interpreter as the oracle.
    {
        Machine ram(16u<<20);
        ARM c(ram); CP15 cp;
        c.set_arch_v7(true);c.set_cp15(&cp);c.reset();
        Jit j;
        constexpr uint32_t pc=Machine::kRamBase+0x1000;
        const uint32_t body[]={0xe1510002,0x20411002,0xe1a020a2,0xe1520003,0x2afffffa};
        for(unsigned i=0;i<5;i++)ram.write32(pc+4*i,body[i]);
        uint32_t seed=2253;
        auto next=[&](){return seed=seed*1664525u+1013904223u;};
        unsigned passed=0;
        for(unsigned t=0;t<4096;t++) {
            unsigned k=(t>>3)&31;
            uint32_t divisor=(next()>>k)|1u, shifted=divisor<<k, value=next();
            if(t%8==0)divisor=0;
            if(t%8==1)shifted=next();
            if(t%8==2)shifted=0;
            if(t%8==3)value=0xffffffff;
            if(t%8==4)value=shifted;
            if(t%8==5)divisor=1,shifted=1u<<31;
            unsigned budget=t&4?175:1+next()%159;
            auto reset=[&](){
                c.set_cpsr_raw(MODE_SVC|PSR_I|PSR_Q|PSR_Z);
                c.set_reg(1,value);c.set_reg(2,shifted);c.set_reg(3,divisor);c.set_reg(15,pc);
            };
            reset();
            unsigned used=0;
            do {
                for(int i=0;i<5;++i)c.step();
                used+=5;
            }while(c.reg(15)==pc && used<budget);
            const auto v=c.reg(1),d=c.reg(2),target=c.reg(15),flags=c.cpsr();
            reset();
            auto before=j.blocks_executed();
            auto actual=j.run(c,std::min(used,budget));
            if(unsigned(actual)==used && c.reg(1)==v && c.reg(2)==d && c.reg(3)==divisor &&
               c.reg(15)==target && c.cpsr()==flags && j.blocks_executed()-before==used/5)++passed;
        }
        chk("restoring remainder matches interpreter",passed,4096);
    }
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Compare native induction loops to ARM::step, including a stop on
    // a taken branch, wrapping arithmetic, signed overflow and zero steps.
    {
        Machine ram(16u<<20);
        ARM c(ram); CP15 cp;
        c.set_arch_v7(true);c.set_cp15(&cp);c.reset();
        Jit j;
        constexpr uint32_t pc=Machine::kRamBase+0x1000;
        auto start=[&](uint32_t n,uint32_t step,uint32_t end) {
            c.set_cpsr_raw(MODE_SVC|PSR_Q|PSR_I|PSR_C);
            c.set_reg(15,pc);c.set_reg(3,n);c.set_reg(7,step);c.set_reg(9,end);
        };
        auto program=[&](uint32_t prefix,unsigned cc) {
            uint32_t a=pc;
            if(prefix){ram.write32(a,prefix);a+=4;}
            ram.write32(a,0xe0833007);       // ADD r3,r3,r7
            ram.write32(a+4,0xe1530009);     // CMP r3,r9
            ram.write32(a+8,(cc<<28)|(prefix?0x0afffffbu:0x0afffffcu));
        };
        program(0xee073f3e,1);
        start(0,32,4096);
        chk("induction budget stops after two branches",j.run(c,8),8);
        chk("induction counter on taken exit",c.reg(3),64);
        chk("induction taken exit PC",c.reg(15),pc);
        if(!getenv("A15_NO_INDUCTION") && !getenv("CoreV5TE_NO_CHAIN"))
            chk("first pass executes both iterations natively",j.chained_blocks(),1);
        chk("induction nonmultiple budget",j.run(c,5),8);
        chk("induction nonmultiple counter",c.reg(3),128);
        chk("induction exact tail budget",j.run(c,496),496);
        chk("induction finished PC",c.reg(15),pc+16);
        chk("induction final flags",c.cpsr(),MODE_SVC|PSR_Q|PSR_I|PSR_Z|PSR_C);
        unsigned correct=0;
        for(uint32_t mcr:{0u,0xee073f35u,0xee073f3eu})for(unsigned cc=0;cc<14;++cc) {
            program(mcr,cc);
            for(uint32_t n:{0u,0xfffffffeu,0x7ffffffeu,0x80000000u})
            for(uint32_t stride:{0u,1u,32u,0xffffffffu}) {
                start(n,stride,2);
                unsigned count=0;
                do {
                    for(unsigned k=0;k<(mcr?4u:3u);++k){c.step();++count;}
                } while(c.reg(15)==pc && count<24);
                const uint32_t target=c.reg(15),value=c.reg(3),flags=c.cpsr();
                start(n,stride,2);
                if(unsigned(j.run(c,count))==count && c.reg(3)==value && c.cpsr()==flags &&
                   c.reg(7)==stride && c.reg(9)==2 && c.reg(15)==target)++correct;
            }
        }
        chk("all loop conditions agree with interpreter",correct,672);
        // Copyright (c) RISC OS Technologies 2026. All rights reserved.
        // Include overflow, zero stride, unsigned bounds and budgets
        // ending between individual guest instructions.
        unsigned matches=0, cases=0;
        uint32_t random=0x715da62f;
        auto next=[&](){random=random*1664525u+1013904223u;return random;};
        for(unsigned prefix:{0u,0xee073f35u,0xee073f3eu}) for(unsigned cc:{1u,3u}) {
            program(prefix,cc);
            for(unsigned t=0;t<512;t++) {
                const uint32_t n=next(), stride=t%5==0?0:t%5==1?next():1+(next()&255);
                const uint32_t end=t%7==0?n:n+stride*(1+next()%175)+(t&1);
                const unsigned budget=1+(next()%600);
                start(n,stride,end);
                unsigned count=0;
                do {
                    for(unsigned k=0;k<(prefix?4u:3u);++k){c.step();++count;}
                } while(c.reg(15)==pc && count<budget);
                const auto flags=c.cpsr(),value=c.reg(3),target=c.reg(15);
                start(n,stride,end);
                const auto before=j.blocks_executed();
                const auto used=j.run(c,std::min(budget,count));
                ++cases;
                if(unsigned(used)==count && c.cpsr()==flags && c.reg(3)==value &&
                   c.reg(7)==stride && c.reg(9)==end && c.reg(15)==target &&
                   j.blocks_executed()-before==count/(prefix?4:3)) ++matches;
            }
        }
        chk("stride skip matches interpreter including budget and blocks",matches,cases);
        program(0xee073f3e,1);start(0x80000000,1,0x80000000);
        const auto before=j.blocks_executed();
        chk("cyclic skip bounded by remaining budget",j.run(c,4000001),4000004);
        chk("cyclic skip retains branch",c.reg(15),pc);
        chk("cyclic skip counter",c.reg(3),0x80000000u+1000001);
        chk("cyclic skip exact block count",j.blocks_executed()-before,1000001);
        program(0xee073f35,1);start(0,1,8);
        j.run(c,8);
        ram.write32(pc+4,0xe0833003); // ADD r3,r3,r3, alias excludes fusion
        j.run(c,8);
        chk("edited increment no longer uses old loop",c.reg(3),8);
        chk("edited loop fallthrough",c.reg(15),pc+16);
    }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Reuse translations across flags, banks, interrupt lines and VFP enable changes.
    {
        Machine ram(16u<<20); ARM c(ram); CP15 cp;
        c.set_arch_v7(true); c.set_cp15(&cp); c.reset(); Jit j;
        constexpr uint32_t pc=Machine::kRamBase+0x1000;
        ram.write32(pc,0x016ff00e);      // MSREQ SPSR_fsxc,LR
        ram.write32(pc+4,0xe1a0e000);    // MOV LR,R0
        ram.write32(pc+8,0x01b0f00e);    // MOVSEQ PC,LR
        ram.write32(pc+12,mov_imm(7,88));
        ram.write32(pc+16,branch_self());
        for (unsigned pass=0;pass<6;++pass) {
            bool taken=pass&1;
            c.set_cpsr_raw(MODE_USR); c.set_reg(14,101);
            c.set_cpsr_raw(MODE_SVC|PSR_I|(taken?PSR_Z:0u));
            const auto prior=c.spsr();
            c.set_reg(14,MODE_USR|PSR_V|PSR_T); c.set_reg(0,pc+160);
            c.set_reg(15,pc); c.set_reg(7,0);
            auto before=j.blocks_executed();
            chk("status prefix budget",j.run(c,1),taken?3:5);
            chk("single compiled status block",j.blocks_executed()-before,1);
            chk("status target",c.reg(15),taken?pc+160:pc+16);
            chk("status mode",c.cpsr(),taken?(MODE_USR|PSR_V|PSR_T):(MODE_SVC|PSR_I));
            chk("banked LR",c.reg(14),taken?101:pc+160);
            chk("suppress fallthrough",c.reg(7),taken?0:88);
            if (!taken) chk("skipped SPSR write",c.spsr(),prior);
        }
        ram.write32(pc+32,0xe321f093);   // MSR CPSR_c,#0x93
        ram.write32(pc+36,0xe121f00a);   // MSR CPSR_c,R10
        ram.write32(pc+40,mov_imm(5,99));
        ram.write32(pc+44,branch_self());
        c.set_cpsr_raw(MODE_USR|PSR_C); c.set_reg(15,pc+32);
        j.run(c,1); chk("user cannot enter SVC",c.cpsr(),MODE_USR|PSR_C);
        c.set_cpsr_raw(MODE_IRQ|PSR_Q); c.set_reg(15,pc+32);
        j.run(c,1); chk("privileged immediate",c.cpsr(),0x93|PSR_Q);
        c.set_reg(10,0xff000013); c.set_irq(true);
        chk("unmask then IRQ",j.run(c,2),2);
        chk("IRQ before next MOV",c.reg(15),VEC_IRQ);
        chk("only control byte changed",c.spsr(),MODE_SVC|PSR_Q);
        chk("pending IRQ suppressed MOV",c.reg(5),0); c.set_irq(false);
        ram.write32(pc+64,0xeef1fa10);   // VMRS APSR_nzcv,FPSCR
        ram.write32(pc+68,0x03a06009);   // MOVEQ R6,#9
        ram.write32(pc+72,branch_self());
        vfp_reset(); vfp.fpscr=0x6fffffff;
        c.set_cpsr_raw(MODE_SVC|PSR_I|PSR_Q|PSR_V); c.set_reg(15,pc+64);
        j.run(c,1);
        chk("VMRS flags only",c.cpsr(),0x68000093);
        chk("VMRS condition consumed",c.reg(6),9);
        vfp.fpexc=0; c.set_reg(15,pc+64); c.set_reg(6,0); j.run(c,1);
        chk("disabled VMRS traps",c.mode(),MODE_UND);
        chk("disabled VMRS LR",c.reg(14),pc+68);
        chk("disabled VMRS suppresses MOV",c.reg(6),0); vfp_reset();
        ram.write32(pc+96,0xe1943f9f); ram.write32(pc+100,0xf57ff01f);
        ram.write32(pc+104,0xe1841f92); ram.write32(pc+108,branch_self());
        c.set_cpsr_raw(MODE_SVC); c.set_reg(4,pc+512); c.set_reg(2,42);
        ram.write32(pc+512,123); c.set_reg(15,pc+96); j.run(c,1);
        chk("CLREX cancelled STREX",c.reg(1),1);
        chk("CLREX protected word",ram.read32(pc+512),123);
    }

    // Check both engines against explicit results including sticky Q and aliasing.
    {
        Machine ram(16u<<20); ARM c(ram); CP15 cp;
        c.set_arch_v7(true); c.set_cp15(&cp); c.reset(); Jit j;
        uint32_t pc=Machine::kRamBase+0x1000;
        auto media=[&](uint32_t op,uint32_t src,uint32_t dst,uint32_t result,bool clip) {
            ram.write32(pc,op); ram.write32(pc+4,branch_self());
            for (unsigned sticky=0;sticky<2;++sticky) for (unsigned native=0;native<2;++native) {
                const uint32_t flags=MODE_SVC|PSR_I|PSR_C|PSR_V|(sticky ? PSR_Q : 0u);
                c.set_cpsr_raw(flags); c.set_reg(0,dst); c.set_reg(1,src); c.set_reg(15,pc);
                if (native) {
                    const auto before=j.blocks_executed(); j.run(c,1);
                    chk("compiled media",j.blocks_executed()-before,1);
                } else c.step();
                chk("media value",c.reg(0),result);
                chk("media flags",c.cpsr(),flags|(clip ? PSR_Q : 0u));
                chk("media pc",c.reg(15),pc+4);
            }
            pc+=8;
        };
        media(0xe6e80011,256,0,255,true);
        media(0xe6e80011,255,0,255,false);
        media(0xe6e80010,0,0xffffffff,0,true);
        media(0xe6e00011,1,0,0,true);
        media(0xe6ff0011,0x7fffffff,0,0x7fffffff,false);
        media(0xe6a70091,64,0,127,true);
        media(0xe6a700d1,-258,0,-128,true);
        media(0xe6a00051,0x80000000,0,-1,false);
        media(0xe6bf0011,0x80000000,0,0x80000000,false);
        media(0xe7cf0411,0x1de,0x12345678,0x1234de78,false);
        media(0xe7cf0410,0,0x12345678,0x12347878,false);
        media(0xe7df0f9f,0,0xffffffff,0x7fffffff,false);
        media(0xe7df0011,42,0,42,false);
    }
    // BLX with the halfword bit set enters Thumb at +10. Return via BX LR.
    {
        Machine ram(16u << 20);
        ARM c(ram);
        c.set_arch_v7(true); c.reset();
        Jit j;
        const uint32_t code = Machine::kRamBase+4096;
        ram.write32(code,0xfb000000);
        ram.write32(code+4,branch_self());
        ram.write32(code+8,0x2006e7fe); // trap loop at +8, MOVS r0,#6 at +10
        ram.write32(code+12,0x0107f240); // MOVW r1,#7
        ram.write32(code+16,0x47704348); // MULS r0,r1; BX lr
        c.set_reg(15,code);
        j.run(c,30);
        chk("Thumb call result",c.reg(0),42);
        chk("BLX link",c.reg(14),code+4);
        chk("BX returns ARM",c.cpsr() & PSR_T,0);
        chk("resumes compiled caller",j.blocks_executed()>0,1);
    }

    // An ARM callee pops a Thumb return address. Exercise both dispatchers.
    for (bool compiled : {false, true}) {
        Machine ram(16u << 20);
        ARM c(ram);
        c.set_arch_v7(true); c.reset();
        Jit j;
        const uint32_t code = Machine::kRamBase+4096;
        ram.write32(code,0x28004798);   // BLX r3; CMP r0,#0
        ram.write32(code+4,0x212abf0c); // ITE EQ; MOVEQ r1,#42
        ram.write32(code+8,0x47102101); // MOVNE r1,#1; BX r2
        ram.write32(code+12,0xe92d4000); // PUSH {lr}
        ram.write32(code+16,0xe8bd8000); // POP {pc}
        ram.write32(code+20,branch_self());
        c.set_reg(0,0); c.set_reg(2,code+20); c.set_reg(3,code+12);
        c.set_reg(13,code+4096); c.set_reg(15,code);
        c.set_cpsr_raw(c.cpsr()|PSR_T);
        if (compiled) j.run(c,40);
        else for (int i=0; i<8; ++i) c.step();
        chk("Thumb conditional after ARM POP",c.reg(1),42);
        chk("interwork stack balanced",c.reg(13),code+4096);
        chk("interwork target",c.reg(15),code+20);
        chk("IT and Thumb cleared",c.cpsr() & (PSR_T|0x0600fc00u),0);
    }

    // Generated Thumb-2 arithmetic and a deliberate UDF after NOP.W.
    {
        Machine ram(16u << 20);
        ARM c(ram);
        c.set_arch_v7(true); c.reset();
        const uint32_t code = Machine::kRamBase+4096;
        const uint32_t ops[] = {
            0x8000f3af, 0xf2f1fb90, 0xf3f1fbb0, // NOP.W; SDIV; UDIV
            0x4501fb80, 0x6701fba0,             // SMULL; UMULL
            0x2807f3c0, 0x2907f340, 0x2a0ff361, // UBFX; SBFX; BFI
            0xde00de00
        };
        for (unsigned i=0; i<sizeof(ops)/sizeof(*ops); ++i) ram.write32(code+4*i,ops[i]);
        c.set_reg(0,-8u); c.set_reg(1,2); c.set_reg(10,0x12345678);
        c.set_reg(15,code); c.set_cpsr_raw(c.cpsr()|PSR_T);
        for (int i=0; i<9; ++i) c.step();
        chk("Thumb signed quotient",c.reg(2),-4u);
        chk("Thumb unsigned quotient",c.reg(3),0x7ffffffc);
        chk("Thumb signed product low",c.reg(4),-16u);
        chk("Thumb signed product high",c.reg(5),~0u);
        chk("Thumb unsigned product low",c.reg(6),-16u);
        chk("Thumb unsigned product high",c.reg(7),1);
        chk("Thumb unsigned extract",c.reg(8),255);
        chk("Thumb signed extract",c.reg(9),~0u);
        chk("Thumb bitfield insert",c.reg(10),0x12340278);
        chk("Thumb UDF enters undefined mode",c.mode(),MODE_UND);
        chk("Thumb UDF link",c.reg(14),code+34);
        chk("Thumb UDF saved T",c.spsr() & PSR_T,PSR_T);
        chk("Thumb UDF clears T",c.cpsr() & PSR_T,0);
    }

    Machine mc(16u << 20);
    ARM cpu(mc);
    Jit jit;
    if (!jit.ok()) { printf("test_jit_smc: JIT buffer unavailable (codesign?)\n"); return 0; }

    const uint32_t A = Machine::kRamBase + 0x1000;   // page A
    const uint32_t B = Machine::kRamBase + 0x5000;   // page B, far from A

    // Run `budget` instructions starting at pc. Both programs below end in a
    // self-branch, so the budget just has to exceed the useful instructions.
    auto run_at = [&](uint32_t pc, int budget) {
        cpu.set_reg(15, pc);
        int done = 0;
        while (done < budget) done += jit.run(cpu, budget - done);
    };

    // ---- a write to a page invalidates the block compiled from it ----------
    mc.write32(A + 0, mov_imm(0, 0x11));
    mc.write32(A + 4, branch_self());
    run_at(A, 32);
    chk("block executed", cpu.reg(0), 0x11);
    uint64_t after_first = jit.blocks_compiled();
    chk("something was compiled", after_first > 0, 1);

    // Data can share a cache line with code. A store must not enqueue
    // invalidation work unless it overlaps a fetched instruction.
    mc.write32(A + 8, 0xfeedbeef);
    chk("adjacent literal leaves code clean", mc.jit_code_dirty_and_clear(), 0);
    run_at(A, 32);
    chk("adjacent literal preserves translation", jit.blocks_compiled(), after_first);
    mc.write8(A, 0x19);
    run_at(A, 32);
    chk("byte patch changes compiled immediate", cpu.reg(0), 0x19);
    mc.write32(A + 8, mov_imm(0, 0x37));
    mc.write32(A + 12, branch_self());
    run_at(A + 8, 32);
    chk("literal becomes executable", cpu.reg(0), 0x37);
    mc.write16(A + 7, 0x42ea);
    run_at(A + 8, 32);
    chk("straddling patch changes next instruction", cpu.reg(0), 0x42);
    mc.write32(A, mov_imm(0, 0x11));
    run_at(A, 32);
    after_first = jit.blocks_compiled();

    // Re-running must hit the cache, not recompile - otherwise the "no
    // recompile" assertions below would prove nothing.
    cpu.set_reg(0, 0);
    run_at(A, 32);
    chk("cached: same block reused", jit.blocks_compiled(), after_first);
    chk("cached: still correct", cpu.reg(0), 0x11);

    // Now rewrite the instruction. The JIT must notice and translate again; a
    // stale translation would leave r0 at the OLD value, which is exactly the
    // bug this whole mechanism exists to prevent.
    mc.write32(A + 0, mov_imm(0, 0x22));
    cpu.set_reg(0, 0);
    run_at(A, 32);
    chk("SMC: new instruction took effect", cpu.reg(0), 0x22);
    chk("SMC: block was recompiled", jit.blocks_compiled() > after_first, 1);

    // ---- invalidation is PER PAGE, not global -----------------------------
    // This is the performance property: a write to page A must not throw away
    // page B's blocks. With a whole-cache flush this check fails.
    mc.write32(B + 0, mov_imm(0, 0x33));
    mc.write32(B + 4, branch_self());
    run_at(B, 32);
    chk("page B executed", cpu.reg(0), 0x33);
    uint64_t after_b = jit.blocks_compiled();

    mc.write32(A + 0, mov_imm(0, 0x44));      // touch page A only
    cpu.set_reg(0, 0);
    run_at(B, 32);
    chk("write to A left B's block alone", jit.blocks_compiled(), after_b);
    chk("page B still correct", cpu.reg(0), 0x33);
    // ...and page A itself did get invalidated by that same write.
    cpu.set_reg(0, 0);
    run_at(A, 32);
    chk("page A picked up its new value", cpu.reg(0), 0x44);

    // ---- a block straddling two pages is invalidated from EITHER page ------
    // MAXLEN is 64 instructions = 256 bytes, so a block can cover two pages.
    // It is indexed under both; a write to the second page must still drop it.
    const uint32_t X = Machine::kRamBase + 0x9000 - 4;   // last word of a page
    mc.write32(X + 0, mov_imm(0, 0x55));                 // page N
    mc.write32(X + 4, mov_imm(1, 0x66));                 // page N+1
    mc.write32(X + 8, branch_self());
    run_at(X, 32);
    chk("cross-page block: first half", cpu.reg(0), 0x55);
    chk("cross-page block: second half", cpu.reg(1), 0x66);

    mc.write32(X + 4, mov_imm(1, 0x77));                 // write to the SECOND page
    cpu.set_reg(1, 0);
    run_at(X, 32);
    chk("cross-page block invalidated via page 2", cpu.reg(1), 0x77);

    // ---- a write INSIDE a block that does not start on a granule boundary --
    // The bus reports dirty addresses rounded down to a 32-byte granule. If the
    // JIT tested that granule start as a point rather than as a range, a write
    // inside a block starting mid-granule would look like it missed the block,
    // and the stale translation would keep running. This is the case that
    // catches it.
    {
        const uint32_t C = Machine::kRamBase + 0xD018;   // 0x18 into a granule
        mc.write32(C + 0, mov_imm(0, 0x61));
        mc.write32(C + 4, branch_self());
        run_at(C, 32);
        chk("offset block executed", cpu.reg(0), 0x61);

        mc.write32(C + 0, mov_imm(0, 0x62));            // same granule, inside the block
        cpu.set_reg(0, 0);
        run_at(C, 32);
        chk("offset block invalidated", cpu.reg(0), 0x62);
    }

    // Repeated data writes beside code must not repeatedly scan the page's
    // block index. Later compiling into that data range must restore SMC.
    {
        const uint32_t data = A + 0x200;
        const uint64_t scans = jit.pages_invalidated();
        for (int i = 0; i < 100; ++i) {
            mc.write32(data, (uint32_t)i);
            run_at(A, 16);
        }
        chk("data stores require no index scans", jit.pages_invalidated() - scans, 0);
        mc.write32(data + 8, mov_imm(0, 0x71));
        mc.write32(data + 12, branch_self());
        run_at(data + 8, 16);
        chk("new code in former data granule", cpu.reg(0), 0x71);
        mc.write8(data + 8, 0x72);
        run_at(data + 8, 16);
        chk("former data granule regains SMC", cpu.reg(0), 0x72);
    }

    // Actual JIT LDM/STM code must use the checked bulk path and retain SMC.
    {
        const uint32_t code = Machine::kRamBase + 0xF000;
        const uint32_t src = Machine::kRamBase + 0x15000;
        const uint32_t dst = Machine::kRamBase + 0x17000;
        for (unsigned i = 0; i < 8; ++i) mc.write32(src + i * 4, 0x12340000u + i);
        mc.write32(code, 0xE8B901FE);     // LDMIA r9!,{r1-r8}
        mc.write32(code + 4, 0xE92A01FE); // STMDB r10!,{r1-r8}
        mc.write32(code + 8, branch_self());
        cpu.set_reg(9, src); cpu.set_reg(10, dst + 32);
        const uint64_t fast = cpu.jit_bulk_transfers();
        run_at(code, 16);
        chk("LDM/STM use checked bulk access", cpu.jit_bulk_transfers() - fast, 2);
        for (unsigned i = 0; i < 8; ++i)
            chk("bulk copy matches original word", mc.read32(dst + i * 4), 0x12340000u + i);
        chk("bulk load writeback", cpu.reg(9), src + 32);
        chk("bulk store writeback", cpu.reg(10), dst);
        mc.write32(code, 0xE8A90006);     // STMIA r9!,{r1-r2}
        mc.write32(code + 4, branch_self());
        cpu.set_reg(9, B); cpu.set_reg(1, mov_imm(0, 0x78)); cpu.set_reg(2, branch_self());
        run_at(code, 16);
        run_at(B, 16);
        chk("bulk code write retains SMC", cpu.reg(0), 0x78);
        // Only the second word of this pair was fetched.
        mc.write32(dst + 4, mov_imm(0, 0x23));
        mc.write32(dst + 8, branch_self());
        run_at(dst + 4, 16);
        cpu.set_reg(9, dst); cpu.set_reg(2, mov_imm(0, 0x67));
        run_at(code, 16);
        run_at(dst + 4, 16);
        chk("bulk second word invalidates code", cpu.reg(0), 0x67);
    }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Finish the scheduling slice on both sides of the loop exit.
    {
        Machine ram(16u<<20);
        ARM core(ram);
        core.set_arch_v7(true);
        core.reset();
        Jit runner;
        const uint32_t code = Machine::kRamBase + 0x19200;
        const uint32_t ops[] = {
            0xe04111a1, // SUB r1,r1,r1,LSR #3
            0xe6f11072, // UXTAH r1,r1,r2
            0xe2500001, // SUBS r0,r0,#1
            0xe2822071, // ADD r2,r2,#113
            0xe08331a1, // ADD r3,r3,r1,LSR #3
            0x1afffff9  // BNE back six instructions
        };
        for (unsigned i=0;i<6;++i) ram.write32(code+i*4,ops[i]);
        const auto saved=core.cpsr();
        const auto before=runner.countdowns();
        for (unsigned trips : {1u,2u,4u,5u}) {
            core.set_cpsr_raw(saved | PSR_Q);
            core.set_reg(0,5);core.set_reg(1,0xffffffffu);
            core.set_reg(2,65530);core.set_reg(3,0);
            core.set_reg(15,code);
            chk("countdown instructions",runner.run(core,6*trips),6*trips);
            uint32_t x=0xffffffffu,sum=0;
            for(unsigned i=0;i<trips;++i) {
                x=x-(x>>3)+((65530+i*113)&65535);
                sum+=x>>3;
            }
            chk("countdown wrapped value",core.reg(1),x);
            chk("countdown sum",core.reg(3),sum);
            chk("countdown counter",core.reg(0),5-trips);
            chk("countdown flags",core.cpsr(),(saved & 0x0fffffffu)|PSR_C|PSR_Q|(trips==5?PSR_Z:0));
            chk("countdown slice PC",core.reg(15),code+(trips==5?24:0));
        }
        chk("compiled countdown",runner.countdowns()-before,std::getenv("A15_NO_COUNTDOWN")?0:1);
        core.set_cpsr_raw(saved);
    }

    // Independent unsigned arithmetic oracle for straight-line runs.
    {
        const uint32_t code = Machine::kRamBase + 0x19000;
        const uint32_t ops[] = {
            0xe0812000, // ADD r2,r1,r0
            0xe0223001, // EOR r3,r2,r1
            0xe2433007, // SUB r3,r3,#7
            0xe0040093, // MUL r4,r3,r0
            0xe3a02501, // MOV r2,#1 ROR 10
            0xe0845002, // ADD r5,r4,r2
            0xe3550000, // CMP r5,#0 (flags barrier)
            0x12855001, // ADDNE r5,r5,#1
            branch_self()
        };
        for (unsigned i = 0; i < sizeof(ops)/4; ++i) mc.write32(code + 4*i, ops[i]);
        const auto before = jit.blocks_executed();
        const auto runs = jit.register_runs();
        const uint32_t x = 0xfffffffdu, y = 0x1234abcdu;
        cpu.set_reg(0,x); cpu.set_reg(1,y);
        run_at(code, 16);
        uint32_t v = ((x+y)^y)-7u;
        uint32_t sum = v*x + (1u<<22);
        chk("compiled register run executed", jit.blocks_executed()>before && jit.register_runs()>runs, 1);
        chk("overwritten intermediate", cpu.reg(2), 1u<<22);
        chk("dependent arithmetic", cpu.reg(3), v);
        chk("wrapped multiply", cpu.reg(4), v*x);
        chk("conditional sees committed value", cpu.reg(5), sum + (sum!=0));
    }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // A32 APCS stack saves must use this instruction's PC+8 even when
    // the actual register file PC points at the beginning of the block.
    for(unsigned mode=0;mode<4;++mode) {
        Machine ram(16u<<20); CP15 cp; MMU mmu(ram,cp); ARM c(ram); Jit j;
        c.set_arch_v7(true);c.set_cp15(&cp);c.set_mmu(&mmu);c.reset();
        constexpr unsigned base=Machine::kRamBase,table=base+0x4000;
        ram.write32(table,base|0xc02);ram.write32(table+4,(base+0x100000)|0x402);
        cp.write(0,2,0,0,table);cp.write(0,3,0,0,1);cp.write(0,1,0,0,0x71);
        const unsigned list=(mode&1)?0xd8f0:0xd800;
        const unsigned bytes=4*__builtin_popcount(list);
        const bool up=mode&1,pre=mode&2;
        const unsigned sp=0x101200,first=sp+(up?(pre?4:0):((pre?0:4)-bytes));
        // Warm the slot by storing a word, then save, restore SP and loop.
        ram.write32(base+0x1000,0xe58d0080);
        ram.write32(base+0x1004,0xe82d0000|(mode<<23)|list);
        ram.write32(base+0x1008,(up?0xe24dd000:0xe28dd000)|bytes);
        ram.write32(base+0x100c,0xeafffffb);
        for(unsigned k=0;k<15;++k)c.set_reg(k,0x9000+k);
        c.set_reg(13,sp);c.set_reg(15,0x1000);
        chk("APCS save retires whole loop",j.run(c,400),400);
        if (helper_ram) chk("all PC saves use helpers", c.jit_bulk_transfers(), 100);
        else chk("checked PC saves avoid block helper",c.jit_bulk_transfers()<5,1);
        chk("APCS stack restored",c.reg(13),sp);
        unsigned pos=first;
        for(unsigned k=0;k<16;++k) if(list&(1u<<k)) {
            chk("APCS saved value",ram.read32(base+pos),k==15?0x100c:0x9000+k);
            pos+=4;
        }
        c.set_cpsr_raw(MODE_USR);c.set_reg(13,sp);c.set_reg(15,0x1004);
        j.run(c,1);
        chk("user stack save faults on privileged mapping",c.mode(),MODE_ABT);
        chk("stack save abort address",cp.far(),first);
    }
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Warm an adjacent stack word but fault on the PC word of STMIA.
    // An untaken EQ save at the same address must leave memory untouched.
    {
        Machine ram(16u<<20); CP15 cp; MMU mmu(ram,cp); ARM c(ram); Jit j;
        c.set_arch_v7(true);c.set_cp15(&cp);c.set_mmu(&mmu);c.reset();
        constexpr unsigned base=Machine::kRamBase,table=base+0x4000;
        ram.write32(table,base|0xc02);ram.write32(table+4,0);
        cp.write(0,2,0,0,table);cp.write(0,3,0,0,1);cp.write(0,1,0,0,0x71);
        ram.write32(base+0x1000,0xe50d0004); // STR r0,[sp,#-4]
        ram.write32(base+0x1004,0x08add800); // STMEQIA sp!,{fp,ip,lr,pc}
        ram.write32(base+0x1008,0xe8a5d800); // STMIA r5!,{fp,ip,lr,pc}
        ram.write32(base+0x100c,0xeafffffe);
        ram.write32(base+0x100000,0xfeedbeef);
        c.set_cpsr_raw(MODE_SVC);
        c.set_reg(0,0x9876);c.set_reg(5,0xffff4);c.set_reg(13,0xfff00);
        c.set_reg(11,111);c.set_reg(12,222);c.set_reg(14,333);c.set_reg(15,0x1000);
        j.run(c,3);
        chk("untaken stack save leaves guard",ram.read32(base+0xfff00),0);
        chk("last stack word faults",c.mode(),MODE_ABT);
        chk("stack crossing fault address",cp.far(),0x100000);
        chk("stack crossing suppresses writeback",c.reg(5),0xffff4);
        chk("sparse prefix first",ram.read32(base+0xffff4),111);
        chk("sparse prefix middle",ram.read32(base+0xffff8),222);
        chk("sparse prefix last",ram.read32(base+0xffffc),333);
        chk("unmapped PC word not stored",ram.read32(base+0x100000),0xfeedbeef);
        ram.jit_mark_code_page(base+0x200c);
        c.set_reg(5,0x2000);
        c.jit_block_transfer(0xe8a5d800,0x3400);
        chk("mixed page PC save value",ram.read32(base+0x200c),0x3408);
        chk("sparse PC word marks code dirty",ram.jit_code_pending(),1);
    }
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // A stack and two image buffers should all stay hot. AP=1 forces
    // the full permission check before a privileged mapping can be used.
    {
        struct Probe : Machine {
            Probe() : Machine(16u << 20) {}
            mutable unsigned checks = 0;
            bool softload_boot() const override { ++checks; return false; }
        } ram;
        CP15 cp;
        MMU mmu(ram,cp);
        ARM c(ram);
        c.set_arch_v7(true); c.set_cp15(&cp); c.set_mmu(&mmu); c.reset();
        Jit j;
        constexpr uint32_t base = Machine::kRamBase, table = base+0x4000;
        ram.write32(table,base|0xc02);
        ram.write32(table+4,(base+0x100000)|0x422);
        cp.write(0,2,0,0,table); cp.write(0,3,0,0,5); cp.write(0,1,0,0,0x71);
        const uint32_t code[] = {
            0xe1c020d8, // LDRD r2,r3,[r0,#8]
            0xe14420f8, // STRD r2,r3,[r4,#-8]
            0xe5956000, // LDR r6,[r5]
            0xe8940182, // LDMIA r4,{r1,r7,r8}
            0xe8850182, // STMIA r5,{r1,r7,r8}
            0xeafffff9  // B start
        };
        for (unsigned k=0;k<6;++k) ram.write32(base+0x1000+k*4,code[k]);
        ram.write32(base+0x100008,0xabcdef01);
        ram.write32(base+0x10000c,0x98765432);
        for (unsigned k=0;k<3;++k) ram.write32(base+0x101008+k*4,71+k);
        c.set_reg(0,0x100000); c.set_reg(4,0x101008); c.set_reg(5,0x102000);
        c.set_reg(15,0x1000);
        chk("pair loop stays compiled",j.run(c,600),600);
        chk("pair and sparse list count",j.blocks_executed(),100);
        if (helper_ram) chk("pair loop checks mapping on each pass", ram.checks >= 100, 1);
        else chk("independent checked mappings stay hot",ram.checks<30,1);
        chk("negative-offset STRD low",ram.read32(base+0x101000),0xabcdef01);
        chk("negative-offset STRD high",ram.read32(base+0x101004),0x98765432);
        chk("sparse load/store first",c.reg(6),71);
        chk("sparse load/store middle",ram.read32(base+0x102004),72);
        chk("sparse load/store last",ram.read32(base+0x102008),73);
        c.set_cpsr_raw(MODE_USR); c.set_reg(2,19);
        j.run(c,1);
        chk("user cannot reuse privileged pair",c.mode(),MODE_ABT);
        chk("permission failure preserves register",c.reg(2),19);
        chk("pair permission FAR",cp.far(),0x100008);
    }

    // A pair can straddle two different sections. Prime the first
    // mapping within the same block, then fault on the second word.
    for (bool store : {false,true}) {
        Machine ram(16u<<20);
        CP15 cp;
        MMU mmu(ram,cp);
        ARM c(ram);
        c.set_arch_v7(true); c.set_cp15(&cp); c.set_mmu(&mmu); c.reset();
        Jit j;
        constexpr uint32_t base = Machine::kRamBase, table = base+0x4000;
        ram.write32(table,base|0xc02); ram.write32(table+4,0);
        cp.write(0,2,0,0,table); cp.write(0,3,0,0,1); cp.write(0,1,0,0,0x71);
        ram.write32(base+0x1000,store ? 0xe5001004 : 0xe5101004);
        ram.write32(base+0x1004,store ? 0xe1c020f0 : 0xe1c020d0);
        ram.write32(base+0x1008,mov_imm(5,77));
        ram.write32(base+0x100c,branch_self());
        ram.write32(base+0xffffc,31); ram.write32(base+0x100000,32);
        c.set_reg(0,0xffffc); c.set_reg(2,33); c.set_reg(3,34);
        c.set_reg(15,0x1000);
        j.run(c,1);
        // Copyright (c) RISC OS Technologies 2026. All rights reserved.
        // The first access can end the block when inline RAM is disabled.
        // In that case the pair at 0x1004 has not executed yet.
        if (c.reg(15)==0x1004 && c.mode()==MODE_SVC) j.run(c,1);
        chk("second word abort",c.mode(),MODE_ABT);
        chk("second word address",cp.far(),0x100000);
        chk("second word abort LR",c.reg(14),0x100c);
        chk("second word abort suppresses successor",c.reg(5),0);
        chk("fault preserves first register",c.reg(2),33);
        chk("fault preserves second register",c.reg(3),34);
        chk("partial store first word",ram.read32(base+0xffffc),store ? 33 : 31);
        chk("partial store next section untouched",ram.read32(base+0x100000),32);
    }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    for (bool eq : {false,true}) {
        Machine ram(16u<<20);
        CP15 cp;
        MMU mmu(ram,cp);
        ARM c(ram);
        c.set_arch_v7(true); c.set_cp15(&cp); c.set_mmu(&mmu); c.reset();
        Jit j;
        constexpr uint32_t base=Machine::kRamBase,table=base+0x4000,pc=0x1100;
        ram.write32(table,base|0xc02);
        cp.write(0,2,0,0,table); cp.write(0,3,0,0,1); cp.write(0,1,0,0,0x71);
        cp.set_fault(0x123,0xdeadbeef);
        const uint32_t ops[]={
            0xee161f10,0xee152f10,0x1e153f11, // FAR, FSR, conditional FSR
            0x016f4f15,0x116f6f15,0x96ef7075, // CLZEQ, CLZNE, UXTBLS
            0xed9f0b02,0xed1f1a0a,branch_self()
        };
        for(unsigned i=0;i<9;++i) ram.write32(base+pc+i*4,ops[i]);
        ram.write32(base+pc+44,0x3ff00000);
        vfp_reset();
        for(unsigned n=1;n<=2;++n) {
            ram.write32(base+pc+40,n);
            ram.write32(base+pc-4,0x12340000+n);
            c.set_reg(5,0x184); c.set_reg(15,pc);
            c.set_cpsr_raw(MODE_SVC | (eq?0x60000000:0x20000000));
            j.run(c,9);
            chk("read FAR",c.reg(1),0xdeadbeef);
            chk("read FSR",c.reg(2),0x123);
            chk("conditional FSR",c.reg(3),eq?0:0x123);
            chk("CLZEQ",c.reg(4),eq?23:0);
            chk("CLZNE",c.reg(6),eq?0:23);
            chk("UXTBLS",c.reg(7),eq?0x84:0);
            chk("literal double low",uint32_t(vfp.regs.d[0]),n);
            chk("literal double high",vfp.regs.d[0]>>32,0x3ff00000);
            chk("negative literal single",vfp.regs.s[2],0x12340000+n);
        }
        vfp.fpexc=0; c.set_reg(15,pc+24); j.run(c,1);
        chk("disabled literal load",c.mode(),MODE_UND);
        vfp_reset();
    }

    // The same small-page descriptor permits the whole page on ARMv7 but
    // only the first KiB on ARMv5. The next page has independent permissions.
    for (bool v7 : {false,true}) {
        Machine ram(16u<<20); CP15 cp; MMU mmu(ram,cp); ARM c(ram);
        c.set_arch_v7(v7); c.set_cp15(&cp); c.set_mmu(&mmu); c.reset(); Jit j;
        constexpr uint32_t base=Machine::kRamBase, table=base+0x4000, l2=base+0x9000;
        constexpr uint32_t pc=0x1000, data=0x100000, physical=base+0x30000;
        ram.write32(table,base|0xc02);
        ram.write32(table+4,l2|1);
        ram.write32(l2,physical|0x32);
        ram.write32(l2+4,(base+0x58000)|0x12);
        cp.write(0,2,0,0,table); cp.write(0,3,0,0,1); cp.write(0,1,0,0,0x71);
        for (bool store : {false,true}) {
            uint32_t op=store ? 0xe5801000 : 0xe5901000;
            ram.write32(base+pc,op);
            ram.write32(base+pc+4,op|0x400);
            ram.write32(base+pc+8,op|0xffc);
            ram.write32(base+pc+12,(op&~0xf0000u)|0x20000);
            ram.write32(base+pc+16,branch_self());
            ram.write32(physical,11); ram.write32(physical+1024,12);
            ram.write32(physical+4092,13); ram.write32(base+0x58000,14);
            c.set_cpsr_raw(MODE_USR); c.set_reg(0,data); c.set_reg(1,42);
            c.set_reg(2,data+4096); c.set_reg(15,pc);
            j.run(c,1);
            chk("page permission abort",c.mode(),MODE_ABT);
            chk("page fault VA",cp.far(),data+(v7 ? 4096 : 1024));
            chk("page fault link",c.reg(14),pc+(v7 ? 20 : 12));
            chk("page prior loads",c.reg(1),store ? 42 : v7 ? 13 : 11);
            chk("page first store",ram.read32(physical),store ? 42 : 11);
            chk("page subpage store",ram.read32(physical+1024),store && v7 ? 42 : 12);
            chk("page last store",ram.read32(physical+4092),store && v7 ? 42 : 13);
            chk("protected neighbour",ram.read32(base+0x58000),14);
        }
    }

    {
        ARM::WordCache cache;
        uint8_t data[4] = {};
        cache.remember(0x2000,data,Bus::DirectRam::Slice,false);
        cache.remember(0x2000,data,Bus::DirectRam::Slice,true);
        chk("aligned RAM addresses cached",cache.last_read == 0x2000 && cache.last_write == 0x2000,1);
        cache.forget();
        chk("exact entries invalidated",cache.last_read == UINT64_MAX && cache.last_write == UINT64_MAX,1);
        cache.remember(0x2000,data,Bus::DirectRam::Slice,false);
        cache.remember(0x2000,data,Bus::DirectRam::Slice,true);
        const auto old = cache.write_epoch;
        cache.forget_writes();
        chk("translation keeps checked read",cache.last_read == 0x2000 && cache.read[0x2000 >> ARM::WordCache::shift].tag>>32 == cache.epoch,1);
        chk("translation retires write",cache.last_write == UINT64_MAX && old != cache.write_epoch,1);
        using Bank = ARM::WordCache;
        cache.remember(0x302000,data,Bus::DirectRam::Slice,false);
        auto high = Bank::index(0x302000,false);
        chk("high read index",high,Bank::index_bits(false)>=10 ? 770 : 2);
        chk("write bank index",Bank::index(0x302000,true),std::getenv("A15_SMALL_WRITES") ? 2 : 770);
        chk("read alias selection",uint32_t(cache.read[2].tag),high==2 ? 0x302000 : 0x2000);
        cache.remember(0x702000,data,Bus::DirectRam::Slice,false);
        // Copyright (c) RISC OS Technologies 2026. All rights reserved.
        chk("4 MiB read alias",uint32_t(cache.read[high].tag),
            Bank::index_bits(false)>10 ? 0x302000 : 0x702000);
        cache.remember(0x1f02000,data,Bus::DirectRam::Slice,false);
        auto upper=Bank::index(0x1f02000,false);
        chk("upper read slot",upper,Bank::index_bits(false)==13 ? 7938 : high);
        chk("upper tag",uint32_t(cache.read[upper].tag),0x1f02000);
        cache.remember(0x2302000,data,Bus::DirectRam::Slice,false);
        chk("collision replaces complete read tag",uint32_t(cache.read[high].tag),0x2302000);
        cache.write_epoch = cache.epoch = UINT32_MAX;
        cache.forget();
        chk("generation wrap clears upper reads",cache.read[upper].tag,0);
        chk("generation wrap clears both permissions",cache.read[0x2000 >> ARM::WordCache::shift].tag | cache.write[0x2000 >> ARM::WordCache::shift].tag,0);
    }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    {
        Machine ram(16u<<20); ARM c(ram); CP15 cp; MMU mmu(ram,cp); Jit j;
        c.set_arch_v7(true); c.set_cp15(&cp); c.set_mmu(&mmu); c.reset();
        constexpr unsigned pc=4096,base=Machine::kRamBase,table=base+0x4000;
        ram.write32(table,base|0xc02); ram.write32(table+4,0);
        cp.write(0,2,0,0,table); cp.write(0,3,0,0,1); cp.write(0,1,0,0,0x71);
        // Prime both caches at R6, then reserve R4 and attempt stores
        // at R5 and R4. Even a failed store consumes the reservation.
        const unsigned code[]={0xe5967000,0xe5867000,0xe1d43f9f,0xe1c51f92,0xe1c40f92,branch_self()};
        for(unsigned i=0;i<6;i++)ram.write32(base+pc+i*4,code[i]);
        unsigned matched=0;
        for(unsigned i=0;i<256;i++) {
            const unsigned word=0x81fe2743, lane=i&3,shift=lane*8;
            const unsigned a=0xaffc+lane,b=0xaffc+((i>>2)&3);
            ram.write32(base+0xaffc,word);
            c.set_reg(2,0x55110000|i);c.set_reg(4,a);c.set_reg(5,b);c.set_reg(6,0xaffc);c.set_reg(15,pc);
            j.run(c,6);
            matched+=c.reg(3)==((word>>shift)&255) && c.reg(1)==(a!=b) && c.reg(0)==1 &&
                ram.read32(base+0xaffc)==(a==b?((word&~(255u<<shift))|(i<<shift)):word);
        }
        chk("byte exclusive exact lanes and consumed reservation",matched,256);
        // Copyright (c) RISC OS Technologies 2026. All rights reserved.
        // No preceding scalar load or store on this page.
        constexpr unsigned q=pc+64;
        ram.write32(base+q,0xe1d43f9f); ram.write32(base+q+4,0xe1c41f92);
        ram.write32(base+q+8,branch_self());
        for (unsigned pass=0;pass<2;pass++) {
            ram.write32(base+0xc000,0x66778899);
            c.set_reg(4,0xc001);c.set_reg(2,0xabcd);c.set_reg(15,q);
            j.run(c,3);
            chk("cold byte load lane",c.reg(3),0x88);
            chk("cold byte store status",c.reg(1),0);
            chk("cold byte store exact lane",ram.read32(base+0xc000),0x6677cd99);
        }
        c.set_reg(3,0xfefe); c.set_reg(4,0x100003); c.set_reg(15,pc);
        j.run(c,3);
        chk("byte exclusive absent page",c.mode(),MODE_ABT);
        chk("byte exclusive fault address",cp.far(),0x100003);
        chk("byte exclusive fault preserves register",c.reg(3),0xfefe);
        chk("byte exclusive exception link",c.reg(14),pc+16);
    }
    {
        Machine ram(16u<<20); ARM c(ram); Jit j;
        c.set_arch_v7(true);c.reset();
        constexpr unsigned pc=Machine::kRamBase+0x3000;
        unsigned matched=0;
        for(unsigned d=0;d<32;++d) {
            unsigned ext=(d&15)|((d&16)<<1),q=pc+16*d;
            ram.write32(q,0x0c432b10|ext); ram.write32(q+4,0xec554b10|ext);
            ram.write32(q+8,branch_self());
            for(unsigned z : {0u,unsigned(PSR_Z)}) {
                vfp.fpexc=1u<<30;vfp.fpscr=0x18000011;
                vfp.regs.d[d]=0x7ff1234587654321ull;
                c.set_reg(2,0x89abcdef);c.set_reg(3,0xffeeddcc);
                c.set_cpsr_raw(MODE_SVC|z);c.set_reg(15,q);j.run(c,3);
                matched+=c.reg(4)==(z?0x89abcdefu:0x87654321u) && c.reg(5)==(z?0xffeeddccu:0x7ff12345u) &&
                    vfp.fpscr==0x18000011 && c.cpsr()==(MODE_SVC|z);
            }
        }
        chk("all VMOV double pairs and predicates",matched,64);
        vfp.fpexc=0;c.set_reg(15,pc);j.run(c,1);
        chk("VMOV pair lazy trap",c.mode(),MODE_UND);
        chk("VMOV pair exception link",c.reg(14),pc+4);
        vfp_reset();
    }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Check CPSR_fc against the interpreter including a banked source,
    // a failed condition, protected control bits, and nonzero middle bytes.
    for (unsigned mode : {unsigned(MODE_USR),unsigned(MODE_SVC)}) {
        Machine ram(16u<<20); ARM c(ram),ref(ram); Jit j;
        constexpr uint32_t pc=Machine::kRamBase+0x1000;
        ram.write32(pc,0x0129f00e); // MSREQ CPSR_fc,lr
        ram.write32(pc+4,branch_self());
        for (unsigned z : {0u,unsigned(PSR_Z)}) {
            for (ARM* cpu : {&ref,&c}) {
                cpu->set_arch_v7(true);cpu->reset();
                cpu->set_cpsr_raw(mode|z|0x80050080u);
                cpu->set_reg(14,0x28ffff00u|(mode==MODE_USR?MODE_SVC:MODE_USR));
                cpu->set_reg(15,pc);
            }
            ref.step(); j.run(c,1);
            chk("conditional fc status",c.cpsr(),ref.cpsr());
            chk("conditional fc banked LR",c.reg(14),ref.reg(14));
            chk("conditional fc successor",c.reg(15),ref.reg(15));
        }
    }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Reuse one native block with different data faults, different IFSR,
    // conditional reads and a replaced system coprocessor.
    {
        Machine ram(16u<<20); ARM c(ram); CP15 cp[2]; Jit j;
        c.set_arch_v7(true); c.set_cp15(&cp[0]); c.reset();
        constexpr uint32_t pc=Machine::kRamBase+0x1000;
        ram.write32(pc,0xee161f10);
        ram.write32(pc+4,0xee152f10);
        ram.write32(pc+8,0x1e153f11);
        ram.write32(pc+12,branch_self());
        for (unsigned i=0;i<4;++i) {
            auto &regs=cp[i/2];
            c.set_cp15(&regs);
            regs.set_fault(7+i*0x400,0x81808000+i);
            regs.set_ifault(0x59,0x9999);
            c.set_cpsr_raw(MODE_ABT|PSR_C|((i&1)?PSR_Z:0));
            c.set_reg(3,0x55); c.set_reg(15,pc);
            j.run(c,4);
            chk("live fault address",c.reg(1),regs.read(0,6,0,0));
            chk("live fault status",c.reg(2),regs.read(0,5,0,0));
            chk("conditional live fault",c.reg(3),(i&1)?0x55:regs.read(0,5,1,0));
            chk("MRC preserves carry",c.cpsr()&PSR_C,PSR_C);
        }
    }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // RGB triples to opaque pixels. The source address lives in a row slot.
    for (unsigned sample=0;sample<9;++sample) {
        Machine ram(16u<<20); CP15 cp; MMU mmu(ram,cp); ARM c(ram); Jit j;
        c.set_arch_v7(true);c.set_cp15(&cp);c.set_mmu(&mmu);c.reset();
        constexpr unsigned base=Machine::kRamBase,table=base+0x4000,pc=0x1100;
        ram.write32(table,base|0xc02); ram.write32(table+4,0);
        cp.write(0,2,0,0,table); cp.write(0,3,0,0,1); cp.write(0,1,0,0,0x71);
        constexpr uint32_t body[]={
            0xe5947000, // R7 = row pointer at [R4]
            0xe0879006, // R9 = R7 + byte offset R6
            0xe7d7a006, // R10 = red
            0xe2866003, // advance offset
            0xe5d97001, // R7 = green
            0xe5d99002, // R9 = blue
            0xe1a07407, // green << 8
            0xe187780a, // merge red << 16
            0xe1877009, // merge blue
            0xe38774ff, // alpha
            0xe4857004, // store and advance R5
            0xe1550008, // endpoint R8
            0x1afffff2  // back to row lookup
        };
        for(unsigned i=0;i<13;++i)ram.write32(base+pc+4*i,body[i]);
        ram.write32(base+pc+52,branch_self());
        if(sample==5)ram.write32(base+pc+36,0xe38774fe);
        const unsigned src=sample==4?0xfffd0:0x22000+sample%3;
        const unsigned dst=sample==2?0x22004:sample==6?0xfffc0:0x241e0;
        const unsigned pixels=sample==3?23:(sample==7||sample==2)?16:sample==8?1:513;
        const unsigned slot=sample==7?dst+60:0x31000;
        const unsigned budget=sample==3?97:pixels*13;
        const unsigned span=sample==4||sample==6?16:pixels;
        unsigned expected[16],status=0,output[513];
        for(unsigned run=0;run<2;++run) {
            for(unsigned i=0;i<span;++i)ram.write32(base+dst+i*4,0x55555555);
            for(unsigned i=0;i<span*3;++i)ram.write8(base+src+i,(i*79+23)&255);
            ram.write32(base+slot,src-5);
            c.set_cpsr_raw(MODE_USR|PSR_V);
            for(unsigned i=0;i<15;++i)c.set_reg(i,0);
            c.set_reg(4,slot);c.set_reg(5,dst);c.set_reg(6,5);c.set_reg(8,dst+4*pixels);c.set_reg(15,pc);
            if(!run) {
                for(unsigned i=0;i<((budget+12)/13)*13 && c.mode()==MODE_USR;++i)c.step();
                for(unsigned i=0;i<16;++i)expected[i]=c.reg(i);
                status=c.cpsr();
                for(unsigned i=0;i<span;++i)output[i]=ram.read32(base+dst+i*4);
            } else {
                if(sample==4 || sample==6) {
                    chk("triples before fault",j.run(c,208),208);
                    chk("triples fault boundary",c.reg(15),pc);
                    j.run(c,1);
                    chk("triples fault address",cp.far(),0x100000);
                } else chk("triples budget",j.run(c,budget),((budget+12)/13)*13);
                chk("triples compiled",j.blocks_compiled()>0,1);
                for(unsigned i=0;i<16;++i)chk("triples register",c.reg(i),expected[i]);
                chk("triples flags",c.cpsr(),status);
                unsigned errors=0;
                for(unsigned i=0;i<span;++i){
                    const auto word=ram.read32(base+dst+i*4);
                    errors+=word!=output[i];
                    if(sample<2) {
                        unsigned v=i*237+23;
                        errors+=word!=(0xff000000u|((v&255)<<16)|(((v+79)&255)<<8)|((v+158)&255));
                    }
                }
                chk("triples output",errors,0);
                if(sample<2) {
                    if (helper_ram) chk("triples uses scalar pixel path", c.jit_rgb_words(), 0);
                    else chk("triples accelerated",c.jit_rgb_words()>400,1);
                }
                if(sample==2 || sample==5 || sample==7 || sample==8)
                    chk("triples scalar",c.jit_rgb_words(),0);
            }
        }
    }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Independent guest row with Y in R4, Cr in R12, Cb in R14.
    for (unsigned sample=0;sample<13;++sample) {
        Machine ram(16u<<20); CP15 cp; MMU mmu(ram,cp); ARM c(ram); Jit j;
        c.set_arch_v7(true);c.set_cp15(&cp);c.set_mmu(&mmu);c.reset();
        constexpr unsigned base=Machine::kRamBase,table=base+0x4000,pc=0x1100;
        ram.write32(table,base|0xc02); ram.write32(table+4,0);
        cp.write(0,2,0,0,table); cp.write(0,3,0,0,1); cp.write(0,1,0,0,0x71);
        constexpr uint32_t body[]={
            0xe5fc0001, // Cr
            0xe2822003, // advance RGB cursor
            0xe5f43001, // Y
            0xe5fe1001, // Cb
            0xe0863003, // clip base plus Y
            0xe1550004, // end compared to current Y address
            0xe797b100, // red correction
            0xe6bf1071, // extend Cb
            0xe7d3b00b, // clip red
            0xe542b006, // store red
            0xe799b100, // first green correction
            0xe79a0101, // second green correction
            0xe080000b, // combine
            0xe7d30840, // clip green, ASR 16
            0xe5420005, // store green
            0xe7981101, // blue correction
            0xe7d33001, // clip blue
            0xe5423004, // store blue
            0x1affffec  // BNE to row head
        };
        for(unsigned i=0;i<19;++i)ram.write32(base+pc+4*i,body[i]);
        ram.write32(base+pc+76,branch_self());
        if(sample==5)ram.write32(base+pc+13*4,0xe7d307c0); // ASR 15
        const unsigned count=sample==2||sample==7||sample==10?32:sample==8?1:513;
        const unsigned budget=sample==3?156:count*19;
        const unsigned span=sample==4||sample==6||sample==12?32:count;
        const unsigned y=sample==4?0xfffe0:0x22103,cr=0x26005,cb=0x27008;
        const unsigned clip=0x28030,rt=sample>=11?0xffe00:0x29e04,bt=0x2aefc,gt=0x2bed0,ht=0x2cf98;
        const unsigned dst=sample==10?y-64:sample==2?y+2:sample==6?0xfffa0:sample==7?rt-93:0x24381;
        unsigned expected[16],status=0;uint8_t output[3*513];
        for(unsigned run=0;run<2;++run) {
            for(unsigned i=0;i<3*span;++i)ram.write8(base+dst+i,0xa5);
            for(unsigned i=0;i<256;++i){
                ram.write32(base+rt+i*4,sample==9?700:i-100);
                ram.write32(base+bt+i*4,140-i);
                ram.write32(base+gt+i*4,i*32768);
                ram.write32(base+ht+i*4,0u-i*32768);
            }
            for(int i=-256;i<1024;++i)
                ram.write8(base+clip+i,sample==1?uint8_t(i*13):i<0?0:i>255?255:i);
            for(unsigned i=0;i<(sample==12?span+1:span);++i){
                ram.write8(base+y+i,(i*37+7)&255);
                ram.write8(base+cr+i,sample==11?(i&127):sample==12?i*4:(i*11+3)&255);
                ram.write8(base+cb+i,(i*19+5)&255);
            }
            c.set_cpsr_raw(MODE_USR|PSR_V);
            for(unsigned i=0;i<15;++i)c.set_reg(i,0);
            c.set_reg(2,dst+3);c.set_reg(4,y-1);c.set_reg(5,y+count-1);
            c.set_reg(6,clip);c.set_reg(7,rt);c.set_reg(8,bt);c.set_reg(9,gt);c.set_reg(10,ht);
            c.set_reg(12,cr-1);c.set_reg(14,cb-1);c.set_reg(15,pc);
            if(!run) {
                for(unsigned i=0;i<((budget+18)/19)*19 && c.mode()==MODE_USR;++i)c.step();
                for(unsigned i=0;i<16;++i)expected[i]=c.reg(i);
                status=c.cpsr();
                for(unsigned i=0;i<span*3;++i)output[i]=ram.read8(base+dst+i);
            } else {
                if(sample==4||sample==6||sample==12) {
                    chk("table row before fault",j.run(c,608),608);
                    chk("table row boundary",c.reg(15),pc);
                    j.run(c,1);
                    chk("table fault address",cp.far(),0x100000);
                } else chk("table row budget",j.run(c,budget),((budget+18)/19)*19);
                chk("table row compiled",j.blocks_compiled()>0,1);
                for(unsigned i=0;i<16;++i)chk("table row register",c.reg(i),expected[i]);
                chk("table row flags",c.cpsr(),status);
                unsigned errors=0;
                for(unsigned i=0;i<3*span;++i){
                    unsigned value=ram.read8(base+dst+i);
                    errors+=value!=output[i];
                    if(sample<2) {
                        int n=i/3,l=(n*37+7)&255,r=(n*11+3)&255,b=(n*19+5)&255;
                        int v=l+(i%3==0?r-100:i%3==1?(r-b)/2:140-b);
                        errors+=value!=unsigned(sample==1?uint8_t(v*13):v<0?0:v>255?255:v);
                    }
                }
                chk("table row exact output",errors,0);
                if(sample==12) {
                    if (helper_ram) chk("partial uses scalar pixel path", c.jit_rgb_words(), 0);
                    else chk("partial table batched before fault",c.jit_rgb_words()>0,1);
                }
                if(sample<2||sample==11) {
                    if (helper_ram) chk("table uses scalar pixel path", c.jit_rgb_words(), 0);
                    else chk("table row batched",c.jit_rgb_words()>450,1);
                }
                if(sample==2) {
                    if (helper_ram) chk("row uses scalar pixel path", c.jit_rgb_words(), 0);
                    else chk("row resumes batching after overlap",c.jit_rgb_words(),21);
                }
                if(sample==5||(sample>=7&&sample<=10))chk("table row scalar",c.jit_rgb_words(),0);
            }
        }
    }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Independently encoded R4 to R5 packed pixel loop. Compare complete
    // CPU state with the scalar interpreter and an independent color oracle.
    for (unsigned sample=0;sample<7;++sample) {
        Machine ram(16u<<20); CP15 cp; MMU mmu(ram,cp); ARM c(ram); Jit j;
        c.set_arch_v7(true);c.set_cp15(&cp);c.set_mmu(&mmu);c.reset();
        constexpr unsigned base=Machine::kRamBase,table=base+0x4000,pc=0x1100;
        ram.write32(table,base|0xc02);
        ram.write32(table+4,0);
        cp.write(0,2,0,0,table); cp.write(0,3,0,0,1); cp.write(0,1,0,0,0x71);
        constexpr uint32_t body[]={
            0xe4946004, // LDR r6,[r4],#4
            0xe2067cff, // AND r7,r6,#0xff00
            0xe1540008, // CMP r4,r8
            0xe1a09806, // LSL r9,r6,#16
            0xe7e76856, // UBFX r6,r6,#16,#8
            0xe20998ff, // AND r9,r9,#0xff0000
            0xe1866009, // ORR r6,r6,r9
            0xe1866007, // ORR r6,r6,r7
            0xe5a56004, // STR r6,[r5,#4]!
            0x1afffff5  // BNE back ten instructions
        };
        for(unsigned i=0;i<10;++i)ram.write32(base+pc+4*i,body[i]);
        ram.write32(base+pc+40,branch_self());
        if(sample==5)ram.write32(base+pc+4,0xe2067cfe); // different mask
        const unsigned src=sample==4?0xfffc0:0x22000;
        const unsigned dst=sample==1?src:sample==2?src+4:sample==6?0xfffc0:0x241e0;
        const unsigned pixels=sample==3?9:513;
        const unsigned budget=sample==3?43:pixels*10;
        const unsigned span=sample==4||sample==6?16:pixels;
        unsigned expected[16],status=0,output[513];
        for(unsigned run=0;run<2;++run) {
            for(unsigned i=0;i<span;++i)ram.write32(base+dst+i*4,0x55555555);
            for(unsigned i=0;i<span;++i)ram.write32(base+src+i*4,0x81020304u+i*0x1527a9u);
            c.set_cpsr_raw(MODE_USR|PSR_V);
            for(unsigned i=0;i<15;++i)c.set_reg(i,0);
            c.set_reg(4,src);c.set_reg(5,dst-4);c.set_reg(8,src+4*pixels);c.set_reg(15,pc);
            if(!run) {
                for(unsigned i=0;i<((budget+9)/10)*10 && c.mode()==MODE_USR;++i)c.step();
                for(unsigned i=0;i<16;++i)expected[i]=c.reg(i);
                status=c.cpsr();
                for(unsigned i=0;i<span;++i)output[i]=ram.read32(base+dst+i*4);
            } else {
                if(sample==4 || sample==6) {
                    chk("RGB prefix before fault",j.run(c,160),160);
                    if (helper_ram) chk("RGB uses scalar pixel path", c.jit_rgb_words(), 0);
                    else chk("RGB prefix accelerated",c.jit_rgb_words()>0,1);
                    chk("RGB prefix at boundary",c.reg(15),pc);
                    j.run(c,1);
                    chk("RGB next section fault",cp.far(),0x100000);
                } else chk("RGB retired count",j.run(c,budget),((budget+9)/10)*10);
                for(unsigned i=0;i<16;++i)chk("RGB register",c.reg(i),expected[i]);
                chk("RGB flags",c.cpsr(),status);
                unsigned errors=0;
                for(unsigned i=0;i<span;++i){
                    const auto result=ram.read32(base+dst+i*4);
                    errors+=result!=output[i];
                    if(sample==0 || sample==1) {
                        const unsigned x=0x81020304u+i*0x1527a9u;
                        errors+=result!=(((x&255)<<16)|(x&0xff00)|((x>>16)&255));
                    }
                }
                chk("RGB exact output",errors,0);
                if(sample<2) {
                    if (helper_ram) chk("RGB uses scalar pixel path", c.jit_rgb_words(), 0);
                    else chk("RGB batched",c.jit_rgb_words()>400,1);
                }
                if(sample==2 || sample==5)chk("RGB scalar fallback",c.jit_rgb_words(),0);
            }
        }
    }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Independently encoded R4 to R5 packed pixel loop. Compare complete
    // CPU state with the scalar interpreter and an independent color oracle.
    for (unsigned sample=0;sample<7;++sample) {
        Machine ram(16u<<20); CP15 cp; MMU mmu(ram,cp); ARM c(ram); Jit j;
        c.set_arch_v7(true);c.set_cp15(&cp);c.set_mmu(&mmu);c.reset();
        constexpr unsigned base=Machine::kRamBase,table=base+0x4000,pc=0x1100;
        ram.write32(table,base|0xc02);
        ram.write32(table+4,0);
        cp.write(0,2,0,0,table); cp.write(0,3,0,0,1); cp.write(0,1,0,0,0x71);
        constexpr uint32_t body[]={
            0xe5b46008, 0xe2855008, 0xe1550008,
            0xe38664ff, 0xe5947004, 0xe5056008,
            0xe38774ff, 0xe5057004, 0x1afffff6
        };
        for(unsigned i=0;i<9;++i)ram.write32(base+pc+4*i,body[i]);
        ram.write32(base+pc+36,branch_self());
        if(sample==5)ram.write32(base+pc+4,0xe2067cfe); // different mask
        const unsigned src=sample==4?0xfffc0:0x22000;
        const unsigned dst=sample==1?src:sample==2?src+4:sample==6?0xfffc0:0x241e0;
        const unsigned pixels=sample==3?10:514;
        const unsigned budget=sample==3?43:pixels/2*9;
        const unsigned span=sample==4||sample==6?16:pixels;
        unsigned expected[16],status=0,output[514];
        for(unsigned run=0;run<2;++run) {
            for(unsigned i=0;i<span;++i)ram.write32(base+dst+i*4,0x55555555);
            for(unsigned i=0;i<span;++i)ram.write32(base+src+i*4,0x81020304u+i*0x1527a9u);
            c.set_cpsr_raw(MODE_USR|PSR_V);
            for(unsigned i=0;i<15;++i)c.set_reg(i,0);
            c.set_reg(4,src-8);c.set_reg(5,dst);c.set_reg(8,dst+4*pixels);c.set_reg(15,pc);
            if(!run) {
                for(unsigned i=0;i<((budget+8)/9)*9 && c.mode()==MODE_USR;++i)c.step();
                for(unsigned i=0;i<16;++i)expected[i]=c.reg(i);
                status=c.cpsr();
                for(unsigned i=0;i<span;++i)output[i]=ram.read32(base+dst+i*4);
            } else {
                if(sample==4 || sample==6) {
                    chk("Opaque prefix before fault",j.run(c,72),72);
                    if (helper_ram) chk("Opaque uses scalar pixel path", c.jit_rgb_words(), 0);
                    else chk("Opaque prefix accelerated",c.jit_rgb_words()>0,1);
                    chk("Opaque prefix at boundary",c.reg(15),pc);
                    j.run(c,1);
                    chk("Opaque next section fault",cp.far(),0x100000);
                } else chk("Opaque retired count",j.run(c,budget),((budget+8)/9)*9);
                for(unsigned i=0;i<16;++i)chk("Opaque register",c.reg(i),expected[i]);
                chk("Opaque flags",c.cpsr(),status);
                unsigned errors=0;
                for(unsigned i=0;i<span;++i){
                    const auto result=ram.read32(base+dst+i*4);
                    errors+=result!=output[i];
                    if(sample==0 || sample==1) {
                        const unsigned x=0x81020304u+i*0x1527a9u;
                        errors+=result!=(x|0xff000000);
                    }
                }
                chk("Opaque exact output",errors,0);
                if(sample<2) {
                    if (helper_ram) chk("Opaque uses scalar pixel path", c.jit_rgb_words(), 0);
                    else chk("Opaque batched",c.jit_rgb_words()>400,1);
                }
                if(sample==2 || sample==5)chk("Opaque scalar fallback",c.jit_rgb_words(),0);
            }
        }
    }

    // Calls made from generated code still run host hooks, charge only
    // the executed prefix and deliver unhandled calls to the guest vector.
    {
        Machine ram(16u<<20);ARM c(ram);c.set_arch_v7(true);c.reset();Jit j;
        constexpr uint32_t pc=Machine::kRamBase+0x1000;
        ram.write32(pc,mov_imm(0,11)); ram.write32(pc+4,0x0f020040);
        ram.write32(pc+8,mov_imm(0,22));ram.write32(pc+12,branch_self());
        unsigned calls=0;
        c.set_swi_hook(slow_host_swi,&calls);
        c.set_cpsr_raw(MODE_USR);c.set_reg(15,pc);j.run(c,4);
        chk("SWIEQ skipped",calls,0);
        chk("skipped SWI successor",c.reg(0),22);
        c.set_cpsr_raw(MODE_USR|PSR_Z);c.set_reg(15,pc);
        chk("slow SWI prefix charge",j.run(c,128),2);
        chk("slow SWI invokes host once",calls,1);
        chk("slow SWI stops before successor",c.reg(0),11);
        chk("host SWI return PC",c.reg(15),pc+8);
        c.set_swi_hook(nullptr,nullptr);
        c.set_reg(15,pc);j.run(c,2);
        chk("exception enters supervisor",c.mode(),MODE_SVC);
        chk("SWI return LR",c.reg(14),pc+8);
        chk("SWI saves user status",c.spsr(),MODE_USR|PSR_Z);
        chk("SWI vector",c.reg(15)&0xfff,8);
        ram.write32(pc+32,0xe129f004); // MSR CPSR_fc,r4
        ram.write32(pc+36,branch_self());
        c.set_reg(4,MODE_USR|PSR_Z);c.set_reg(15,pc+32);j.run(c,1);
        chk("MSR changes mode and flags",c.cpsr(),MODE_USR|PSR_Z);
        c.set_reg(4,MODE_SVC|PSR_C);c.set_reg(15,pc+32);j.run(c,1);
        chk("user MSR cannot change privilege",c.cpsr(),MODE_USR|PSR_C);
    }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // The guest SWI vector stores three registers on supervisor-only RAM
    // and returns to user code. Repeated calls should keep both RAM views.
    for(unsigned access=0;access<3;++access) {
        Machine ram(16u<<20); CP15 cp; MMU mmu(ram,cp); ARM c(ram); Jit j;
        c.set_arch_v7(true);c.set_cp15(&cp);c.set_mmu(&mmu);c.reset();
        constexpr unsigned base=Machine::kRamBase,table=base+0x4000;
        ram.write32(table,base|0xc02);
        ram.write32(table+4,(base+0x100000)|0x402);
        cp.write(0,2,0,0,table);cp.write(0,3,0,0,1);cp.write(0,1,0,0,0x71);
        ram.write32(base+8,0xe88d1c00); // STMIA sp,{r10-r12}
        ram.write32(base+12,0xe59d0000); // LDR r0,[sp]
        ram.write32(base+16,0xe1b0f00e); // MOVS pc,lr
        ram.write32(base+0x1000,0xe88d01c0); // STMIA sp,{r6-r8}
        ram.write32(base+0x1004,0xef000123); // SWI
        ram.write32(base+0x1008,access==2?0xe5845000:access==1?0xe5945000:0xeafffffc);
        ram.write32(base+0x100c,branch_self());
        c.set_cpsr_raw(MODE_SVC);c.set_reg(13,0x102000);
        c.set_cpsr_raw(MODE_USR);c.set_reg(13,0x2000);
        c.set_reg(4,0x102000);c.set_reg(5,55);c.set_reg(6,66);
        c.set_reg(10,123);c.set_reg(12,321);c.set_reg(15,0x1000);
        j.run(c,access?6:600);
        chk("user stack independent",ram.read32(base+0x2000),66);
        chk("supervisor stack independent",ram.read32(base+0x102000),123);
        chk("supervisor stack read",c.reg(0),123);
        chk("supervisor stack last word",ram.read32(base+0x102008),321);
        if(access) {
            chk("user cannot reuse supervisor cache",c.mode(),MODE_ABT);
            chk("privilege isolation FAR",cp.far(),0x102000);
            chk("private read leaves old value",c.reg(5),55);
        } else {
            chk("guest SWI returns to user",c.mode(),MODE_USR);
            if (helper_ram) chk("SWI loop uses both stack helpers", c.jit_bulk_transfers(), 200);
            else chk("SWI loop warms both stacks",c.jit_bulk_transfers()<10,1);
        }
    }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // The supervisor remaps user data and invalidates it while the user
    // bank is dormant. Returning from the SWI must not revive either
    // exact-address shortcut, or the adjacent checked slice.
    {
        Machine ram(16u<<20); CP15 cp; MMU mmu(ram,cp); ARM c(ram); Jit j;
        c.set_arch_v7(true);c.set_cp15(&cp);c.set_mmu(&mmu);c.reset();
        constexpr unsigned base=Machine::kRamBase, table=base+0x4000;
        ram.write32(table,base|0xc02);
        ram.write32(table+4,(base+0x100000)|0xc02);
        cp.write(0,2,0,0,table);cp.write(0,3,0,0,1);cp.write(0,1,0,0,0x71);
        ram.write32(base+8,0xe5867000);  // STR r7,[r6] replace section
        ram.write32(base+12,0xee084f73); // invalidate by r4
        ram.write32(base+16,0xe1b0f00e);
        ram.write32(base+0x1000,0xe5840000);
        ram.write32(base+0x1004,0xe5941000);
        ram.write32(base+0x1008,0xef000123);
        ram.write32(base+0x100c,0xe5942000);
        ram.write32(base+0x1010,0xe5843000);
        ram.write32(base+0x1014,0xe5945004);
        ram.write32(base+0x1018,branch_self());
        ram.write32(base+0x202000,0x88);
        ram.write32(base+0x202004,0x99);
        c.set_cpsr_raw(MODE_USR);c.set_reg(0,0x55);c.set_reg(3,0x77);
        c.set_reg(4,0x102000);c.set_reg(6,0x4004);
        c.set_reg(7,(base+0x200000)|0xc02);c.set_reg(15,0x1000);
        j.run(c,10);
        chk("inactive bank original value",c.reg(1),0x55);
        chk("inactive bank remapped read",c.reg(2),0x88);
        chk("inactive bank remapped neighbor",c.reg(5),0x99);
        chk("inactive bank old page unchanged",ram.read32(base+0x102000),0x55);
        chk("inactive bank write redirected",ram.read32(base+0x202000),0x77);
        chk("inactive bank returns to user",c.mode(),MODE_USR);
    }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Change both the physical destination and register list while keeping
    // the same virtual loop address. Alternate zero and non-zero patterns.
    {
        Machine ram(16u<<20); ARM c(ram); CP15 cp; MMU mmu(ram,cp);
        c.set_arch_v7(true);c.set_cp15(&cp);c.set_mmu(&mmu);c.reset();Jit j;
        constexpr uint32_t base=Machine::kRamBase,table=base+0x4000,code=0x1000,data=0x100000;
        ram.write32(table,base|0xc02);
        cp.write(0,2,0,0,table);cp.write(0,3,0,0,1);cp.write(0,1,0,0,0x71);
        unsigned bad=0;
        for(unsigned pass=0;pass<64;pass++) {
            const unsigned frame=base+data*(1+(pass&1));
            ram.write32(table+4,frame|0xc02);cp.write(0,8,7,0,0);
            const unsigned list=(pass&2)?0x1fd0u:0x1050u;
            const unsigned width=__builtin_popcount(list),step=width*8;
            const unsigned start=(pass&4)?4016:16,count=48;
            const unsigned iterations=(pass&8)?19:count;
            const unsigned budget=iterations*4-((pass>>4)&3);
            ram.write32(base+code,0xe8a00000u|list);
            ram.write32(base+code+4,0xe8a00000u|list);
            ram.write32(base+code+8,0xe1300002);
            ram.write32(base+code+12,0x1afffffb);
            for(unsigned off=0;off<=step*count;off+=4)
                ram.write32(frame+start+off,0xaaaa5555);
            uint32_t values[16];unsigned n=0;
            for(unsigned r=0;r<15;r++)if(list&(1u<<r)) {
                values[n]=(pass&16)?0:0x12340000u+pass*16+r;
                c.set_reg(r,values[n++]);
            }
            c.set_cpsr_raw(MODE_SVC|PSR_V|PSR_C);
            c.set_reg(0,data+start);c.set_reg(2,data+start+step*count);c.set_reg(15,code);
            bad+=j.run(c,budget)!=int(4*iterations);
            bad+=c.reg(0)!=data+start+iterations*step;
            bad+=c.reg(15)!=code+(iterations==count?16:0);
            bad+=c.cpsr()!=(MODE_SVC|PSR_V|PSR_C|(iterations==count?PSR_Z:0));
            for(unsigned k=0;k<=2*width*count;k++)
                bad+=ram.read32(frame+start+k*4)!=(k<2*width*iterations?values[k%width]:0xaaaa5555);
        }
        chk("store pair remap, flags, budget and sentinels",bad,0);
        if (!getenv("A15_NO_STORE_PAIRS") && !getenv("CoreV5TE_NO_BULK_TRANSFER") &&
            !getenv("A15_NO_INDUCTION") && !getenv("CoreV5TE_NO_CHAIN") &&
            !getenv("CoreV5TE_NO_INLINE_RAM") && !getenv("CoreV5TE_NO_SCALAR_CACHE") &&
            !getenv("CoreV5TE_WWATCH") && !getenv("A15_NO_RAM_RUNS") &&
            !getenv("CoreV7_PCRING") && !getenv("CoreV7_NOJIT_LO"))
            chk("store batches used",c.jit_store_trips()>0,1);
        else chk("store batches disabled",c.jit_store_trips(),0);
    }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Finish exactly sixteen pairs, then fault on the next section.
    {
        Machine ram(16u<<20); ARM c(ram); CP15 cp; MMU mmu(ram,cp);
        c.set_arch_v7(true); c.set_cp15(&cp); c.set_mmu(&mmu); c.reset(); Jit j;
        constexpr uint32_t base=Machine::kRamBase,table=base+0x4000,code=0x1000;
        ram.write32(table,base|0xc02); ram.write32(table+4,0);
        cp.write(0,2,0,0,table);cp.write(0,3,0,0,1);cp.write(0,1,0,0,0x71);
        ram.write32(base+code,0xe8a11fd0);ram.write32(base+code+4,0xe8a11fd0);
        ram.write32(base+code+8,0xe1310003);ram.write32(base+code+12,0x1afffffb);
        ram.write32(base+0x100000,0xa55a);
        c.set_cpsr_raw(MODE_USR|PSR_C);c.set_reg(1,0xffc00);c.set_reg(3,0x100400);
        c.set_reg(12,0x11223344);c.set_reg(15,code);
        chk("store batch stops on first fault",j.run(c,65),65);
        chk("store pair takes abort",c.mode(),MODE_ABT);
        chk("store pair precise fault address",cp.far(),0x100000);
        chk("store pair last good register",ram.read32(base+0xffffc),0x11223344);
        chk("store pair missing mapping untouched",ram.read32(base+0x100000),0xa55a);
        chk("store pair preserves faulting base",c.reg(1),0x100000);
    }

    // Bound the number of retired slots even when none is revisited.
    // Each yield consumes the dirty notification before the next patch.
    {
        Machine ram(16u<<20); ARM c(ram); c.set_arch_v7(true); c.reset(); Jit j;
        constexpr uint32_t base=Machine::kRamBase,loop=base+0x1000,first=base+0x20000;
        constexpr unsigned count=32768;
        ram.write32(loop,branch_self());
        c.set_reg(15,loop); j.run(c,8);
        const auto initial=j.flushes_gen();
        for(unsigned i=0;i<count;++i) {
            const uint32_t pc=first+8*i;
            ram.write32(pc,branch_self());
            c.set_reg(15,pc);j.run(c,1);
            ram.write32(pc,mov_imm(7,i&255));
            ram.write32(pc+4,branch_self());
            c.set_reg(15,loop);j.run(c,1);
        }
        chk("retired slot count triggers collection",j.flushes_gen()-initial,1);
        chk("each replaced block retired",j.blocks_dropped(),count);
        chk("independent loop after collection",c.reg(15),loop);
        unsigned bad=0;
        for(unsigned i=0;i<count;i+=113) {
            c.set_reg(15,first+8*i); j.run(c,2);
            if(c.reg(7)!=(i&255))++bad;
        }
        chk("fresh instructions after collection",bad,0);
    }

    // A local code write must leave a completely unrelated loop linked.
    {
        Machine ram(16u<<20); ARM c(ram); c.set_arch_v7(true); c.reset(); Jit j;
        constexpr uint32_t a=Machine::kRamBase+0x1000,b=a+4096,d=b+4096;
        auto jump=[](uint32_t at,uint32_t to){return 0xea000000u|(((to-at-8)>>2)&0xffffff);};
        ram.write32(a,jump(a,b));ram.write32(b,jump(b,a));
        ram.write32(d,mov_imm(5,11));ram.write32(d+4,branch_self());
        c.set_reg(15,d);j.run(c,2);
        c.set_reg(15,a);j.run(c,16);
        ram.write32(d,mov_imm(5,22));
        auto count=j.chained_blocks();
        j.run(c,2);
        chk("unrelated patch preserves first edge",j.chained_blocks()-count,1);
        c.set_reg(15,d);j.run(c,2);
        chk("retired slot refetched",c.reg(5),22);
        for(unsigned i=0;i<64;++i) {
            ram.write32(b,mov_imm(4,i));
            ram.write32(b+4,jump(b+4,a));
            c.set_reg(15,a);
            j.run(c,3);
            chk("incoming edge checks modified body",c.reg(4),i);
            chk("patched successor returns",c.reg(15),a);
        }
        j.flush(); c.set_reg(15,a); j.run(c,3);
        chk("full flush clears all links",c.reg(15),a);
    }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Same low PC bits, different ASIDs and physical code. Evict one
    // source, repopulate it, and revisit both permission modes.
    {
        Machine ram(16u<<20);ARM c(ram);CP15 cp;MMU mmu(ram,cp);
        c.set_arch_v7(true);c.set_cp15(&cp);c.set_mmu(&mmu);c.reset();Jit j;
        constexpr uint32_t base=Machine::kRamBase,table=base+0x4000;
        ram.write32(table,base|0xc02);
        cp.write(0,2,0,0,table);cp.write(0,3,0,0,1);cp.write(0,1,0,0,0x71);
        for(unsigned id=1;id<=2;++id) for(unsigned k=1;k<=8;++k) {
            unsigned addr=base+id*0x100000+k*0x10000;
            ram.write32(addr,mov_imm(4,id*10+k));
            ram.write32(addr+4,branch_self());
        }
        for(unsigned round=0;round<4;++round) {
            if(round==2) ram.write32(base+0x230000,mov_imm(4,99));
            for(unsigned id:{1u,2u}) {
                ram.write32(table,(base+id*0x100000)|0xc02);
                cp.write(0,13,0,1,id);
                for(auto mode:{MODE_USR,MODE_SVC}) {
                    c.set_cpsr_raw(mode);
                    for(unsigned k=1;k<=8;++k) {
                        c.set_reg(4,0);c.set_reg(15,k*0x10000);j.run(c,2);
                        chk("block index isolates ASID and PC",c.reg(4),
                            round>=2 && id==2 && k==3 ? 99 : id*10+k);
                    }
                }
            }
        }
    }

    // Retain a source while its target switches between two physical
    // frames and a translation fault, then restore the original frame.
    {
        Machine ram(16u<<20);ARM c(ram);CP15 cp;MMU mmu(ram,cp);
        c.set_arch_v7(true);c.set_cp15(&cp);c.set_mmu(&mmu);c.reset();Jit j;
        constexpr uint32_t base=Machine::kRamBase,table=base+0x4000,a=0x1000,b=0x100000;
        ram.write32(table,base|0xc02);
        ram.write32(table+4,(base+b)|0xc02);
        cp.write(0,2,0,0,table);cp.write(0,3,0,0,1);cp.write(0,1,0,0,0x71);
        ram.write32(base+a,0xe12fff10); // BX r0
        for(unsigned i=1;i<=2;++i) {
            ram.write32(base+i*b,mov_imm(1,i));
            ram.write32(base+i*b+4,0xe12fff12); // BX r2
        }
        c.set_reg(0,b);c.set_reg(2,a);c.set_reg(15,a);j.run(c,30);
        chk("first mapping linked",c.reg(1),1);
        ram.write32(table+4,(base+2*b)|0xc02);cp.write(0,8,3,3,b);j.run(c,3);
        chk("linked target remapped",c.reg(1),2);
        ram.write32(table+4,0);cp.write(0,8,3,3,b);j.run(c,2);
        chk("retired link fetch abort",c.mode(),MODE_ABT);
        chk("aborted fetch leaves value",c.reg(1),2);
        ram.write32(table+4,(base+b)|0xc02);cp.write(0,8,3,3,b);
        c.set_cpsr_raw(MODE_SVC);c.set_reg(15,a);j.run(c,3);
        chk("link recovered after abort",c.reg(1),1);
    }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Indirect exits reload the selected PC. Cycle between two trained
    // destinations, a third target, and a rewritten secondary block.
    {
        Machine ram(16u<<20); ARM c(ram); Jit j;
        c.set_arch_v7(true); c.reset();
        constexpr uint32_t pc=Machine::kRamBase+0x2000;
        ram.write32(pc,0xe1a0f000); // MOV pc,r0
        unsigned totals[3]={};
        for(unsigned i=0;i<3;++i) {
            const uint32_t dst=pc+0x1000*(i+1);
            ram.write32(dst,0xe2811001+i*0x11000);
            ram.write32(dst+4,0xeafffffe);
        }
        bool correct=true;
        for(unsigned i=0;i<384;++i) {
            unsigned n=i<128 ? i%2 : (i%7)%3;
            if(i==256)ram.write32(pc+0x2000,0xe2822007);
            c.set_reg(0,pc+(n+1)*0x1000);
            c.set_reg(15,pc);
            j.run(c,2);
            totals[n]+=(i>=256 && n==1)?7:1;
            correct &= c.reg(15)==pc+(n+1)*0x1000+4;
            for(unsigned r=0;r<3;++r)correct &= c.reg(r+1)==totals[r];
        }
        chk("indirect target rotation and secondary invalidation",correct,1);
    }

    // Both outcomes of an alternating branch must stay linked. Change
    // just one target after training to detect dangling secondary links.
    {
        Machine ram(16u<<20);
        ARM c(ram);
        c.set_arch_v7(true); c.reset();
        Jit j;
        constexpr uint32_t pc = Machine::kRamBase+0x1000;
        ram.write32(pc,0xe2300001);      // EORS r0,r0,#1
        ram.write32(pc+4,0x0a000001);    // BEQ pc+16
        ram.write32(pc+8,0xe2811001);    // ADD r1,r1,#1
        ram.write32(pc+12,0xeafffffb);   // B start
        ram.write32(pc+16,0xe2822001);   // ADD r2,r2,#1
        ram.write32(pc+20,0xeafffff9);   // B start
        c.set_reg(15,pc);
        j.run(c,400);
        chk("both branch outcomes stay linked",j.chained_blocks()>185,1);
        chk("alternating first arm",c.reg(1),50);
        chk("alternating second arm",c.reg(2),50);
        ram.write32(pc+8,0xe2811003);
        j.run(c,400);
        chk("retrained target after code write",c.reg(1),200);
        chk("other target after code write",c.reg(2),100);
        // Copyright (c) RISC OS Technologies 2026. All rights reserved.
        // Retire the taken arm too, then replace the branch instruction
        // itself. BLNE and BEQ must not share a stale target or link value.
        ram.write32(pc+16,0xe2822005);
        j.run(c,400);
        chk("retired taken arm",c.reg(2),350);
        chk("fallthrough after taken patch",c.reg(1),350);
        ram.write32(pc+4,0x1b000001); // BLNE pc+16
        c.set_reg(0,0);c.set_reg(14,0x1234);
        j.run(c,2);
        chk("new BLNE target",c.reg(15),pc+16);
        chk("new BLNE return",c.reg(14),pc+8);
        c.set_reg(15,pc);c.set_reg(0,1);c.set_reg(14,0x1234);
        j.run(c,2);
        chk("untaken BLNE fallthrough",c.reg(15),pc+8);
        chk("untaken BLNE leaves LR",c.reg(14),0x1234);
        ram.write32(pc+4,0x0a000001);
        c.set_reg(15,pc);c.set_reg(0,0);
        j.run(c,400);
        chk("reactivated BEQ target",c.reg(2),600);
        chk("reactivated BEQ fallthrough",c.reg(1),500);
        chk("reactivated BEQ leaves LR",c.reg(14),0x1234);
    }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Check both budget paths, the last source word and reloads after
    // writes. The extended run must still perform all 64 read-modify-writes.
    {
        Machine ram(16u<<20); ARM c(ram); CP15 cp;
        c.set_arch_v7(true); c.set_cp15(&cp); c.reset(); Jit j;
        constexpr uint32_t pc=Machine::kRamBase+0x2000, data=pc+0x4000;
        MMU mmu(ram,cp); c.set_mmu(&mmu);
        constexpr uint32_t table=Machine::kRamBase+0x8000;
        ram.write32(table+4*(pc>>20),Machine::kRamBase|0xc02);
        cp.write(0,2,0,0,table); cp.write(0,3,0,0,1); cp.write(0,1,0,0,0x71);
        for (unsigned i=0;i<256;i+=4) {
            ram.write32(pc+4*i,0xe2811001);     // ADD r1,r1,#1
            ram.write32(pc+4*i+4,0xe5942000);  // LDR r2,[r4]
            ram.write32(pc+4*i+8,0xe2822003);  // ADD r2,r2,#3
            ram.write32(pc+4*i+12,0xe5842000); // STR r2,[r4]
        }
        ram.write32(pc+1024,0xeafffefe); // B start
        c.set_reg(4,data); c.set_reg(15,pc); c.set_reg(1,0);
        c.set_cpsr_raw(MODE_SVC|PSR_C|PSR_Q); ram.write32(data,7);
        chk("warm guarded loop",j.run(c,257),257);
        const auto before=j.blocks_executed();
        chk("extended run charges all instructions",j.run(c,257*4),257*4);
        if (helper_ram) chk("four runs of five ordinary blocks", j.blocks_executed()-before, 20);
        else chk("extended runs reduce block count",j.blocks_executed()-before<20,1);
        chk("extended counter",c.reg(1),320);
        chk("extended write order",ram.read32(data),967);
        chk("extended flags",c.cpsr(),MODE_SVC|PSR_C|PSR_Q);
        chk("short final budget",j.run(c,257+64),321);
        chk("short final pc",c.reg(15),pc+256);
        chk("short final stores",ram.read32(data),1207);
        ram.write32(pc+255*4,0xe5841000); // store r1 in place of r2
        c.set_reg(15,pc); c.set_reg(1,0);
        chk("last word invalidation",j.run(c,257*3),771);
        chk("replaced last store",ram.read32(data),192);
        chk("load sees prior iteration",c.reg(2),320);
        ram.write32(pc+128*4,0xe2844004); // ADD r4,r4,#4 changes the base
        ram.write32(data+4,9); c.set_reg(15,pc); c.set_reg(4,data);
        chk("base write ends extension",j.run(c,257),257);
        chk("prior pointer no longer used",ram.read32(data),288);
        chk("new pointer used",ram.read32(data+4),255);
        chk("new pointer loaded",c.reg(2),105);
    }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Revalidate executable permissions at each page and after remapping
    // identical bytes. A read-only diagnostic probe is still allowed.
    for (bool native : {false,true}) {
        Machine ram(16u<<20); ARM c(ram);CP15 cp;MMU mmu(ram,cp);Jit j;
        c.set_arch_v7(true);c.set_cp15(&cp);c.set_mmu(&mmu);c.reset();
        constexpr uint32_t base=Machine::kRamBase,table=base+0x8000,l2=base+0xc000;
        ram.write32(table,l2|1);
        ram.write32(l2+4,(base+0x1000)|0x32);
        ram.write32(l2+8,(base+0x5000)|0x32);
        ram.write32(base+0x1ff8,mov_imm(1,1));
        ram.write32(base+0x1ffc,mov_imm(2,2));
        ram.write32(base+0x5000,mov_imm(3,3));
        ram.write32(base+0x5004,branch_self());
        cp.write(0,2,0,0,table);cp.write(0,3,0,0,1);cp.write(0,1,0,0,0x71);
        auto run=[&](){
            c.set_cpsr_raw(MODE_USR);c.set_reg(15,0x1ff8);
            for(unsigned k=1;k<=3;k++)c.set_reg(k,0);
            if(native) j.run(c,3); else for(int i=0;i<3;i++)c.step();
        };
        run();chk("noncontiguous fetch",c.reg(3),3);
        ram.write32(l2+8,(base+0x5000)|0x33);cp.write(0,8,7,3,0x2000);
        bool fault=false;
        chk("XN diagnostic read",c.jit_read_code(0x2000,fault),mov_imm(3,3));
        chk("XN readable",fault,0);
        run();
        chk("XN first word",c.reg(1),1);chk("XN prior word",c.reg(2),2);
        chk("XN no execution",c.reg(3),0);chk("XN exception",c.mode(),MODE_ABT);
        chk("XN return address",c.reg(14),0x2004);
        chk("XN fault address",cp.read(0,6,0,2),0x2000);
        ram.write32(l2+8,(base+0x5000)|0x32);cp.write(0,8,7,3,0x2000);
        ram.write32(base+0x1ffc,mov_imm(2,9));
        run();chk("second source word tracked",c.reg(2),9);chk("execute restored",c.reg(3),3);
    }
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Constant and computed values alias one RAM word. An intervening
    // unknown store must invalidate the known value even across reloads.
    {
        Machine ram(16u<<20); CP15 cp; MMU mmu(ram,cp); ARM c(ram);
        c.set_arch_v7(true);c.set_cp15(&cp);c.set_mmu(&mmu);c.reset();Jit j;
        constexpr uint32_t base=Machine::kRamBase, table=base+0x8000;
        constexpr uint32_t pc=0x2000, data=0x100000;
        ram.write32(table,base|0xc02);ram.write32(table+4,(base+data)|0xc02);
        cp.write(0,2,0,0,table);cp.write(0,3,0,0,1);cp.write(0,1,0,0,0x71);
        const uint32_t code[]={
            0xe3a01031,0xe58a1000,0xe3a02030,0xe2822001, // equal via ADD
            0xe58a2000,0xe59a3000,0xe58a7000,0xe59a4000, // unknown store
            0xe58a1000,0xe59a5000,0xe3a06052,0xe58a6000, // restore, change
            0xe58a6000,0xe59a8000,0xe2877001,0xe58a6000};
        for(unsigned i=0;i<256;i++)ram.write32(base+pc+4*i,code[i%16]);
        ram.write32(base+pc+1024,0xeafffefe);
        for(unsigned rounds:{1u,3u,6u}) {
            auto reset=[&]() {
                c.set_cpsr_raw(MODE_SVC|PSR_I|PSR_V);
                for(unsigned i=0;i<10;i++)c.set_reg(i,i+rounds);
                c.set_reg(10,data);c.set_reg(15,pc);
                ram.write32(base+data,~rounds);
            };
            reset();for(unsigned i=0;i<257*rounds;i++)c.step();
            uint32_t regs[16];for(unsigned i=0;i<16;i++)regs[i]=c.reg(i);
            auto flags=c.cpsr(),last=ram.read32(base+data);
            reset();chk("repeat word budget",j.run(c,257*rounds),257*rounds);
            for(unsigned i=0;i<16;i++)chk("repeat word registers",c.reg(i),regs[i]);
            chk("repeat word flags",c.cpsr(),flags);
            chk("repeat word result",ram.read32(base+data),last);
        }
    }
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Differential test with repeated constants, discarded reads and
    // live reloads. Use the same mappings, data and starting register file.
    {
        Machine ram(16u<<20); CP15 cp; MMU mmu(ram,cp); ARM c(ram);
        c.set_arch_v7(true); c.set_cp15(&cp); c.set_mmu(&mmu); c.reset(); Jit j;
        constexpr uint32_t base=Machine::kRamBase, table=base+0x8000;
        constexpr uint32_t pc=0x2000, data=0x100000;
        ram.write32(table,base|0xc02);
        ram.write32(table+4,(base+data)|0x822);
        cp.write(0,2,0,0,table); cp.write(0,3,0,0,5); cp.write(0,1,0,0,0x71);
        uint32_t seed=0x152617;
        auto next=[&](){ seed=1664525u*seed+1013904223u; return seed; };
        for (unsigned pass=0;pass<16;++pass) {
            for (unsigned i=0;i<256;i+=8) {
                const unsigned r=(next()>>24)&7, s=(r+1)&7;
                uint32_t insns[]={
                    0xe59a0000u|(r<<12),             // LDR r,[r10]
                    0xe3a00017u|(r<<12),             // MOV r,#23
                    0xe58a0000u|(r<<12),             // STR r,[r10]
                    0xe59a0000u|(s<<12),             // LDR s,[r10]
                    0xe0800000u|(s<<16)|(r<<12)|8u, // ADD r,s,r8
                    0xe58a0000u|(r<<12),
                    0xe59a0000u|(r<<12),
                    0xe0200000u|(r<<16)|(8u<<12)|s  // EOR r8,r,s
                };
                // Copyright (c) RISC OS Technologies 2026. All rights reserved.
                // Overwrite the store source before the reload. The reload
                // must recover the stored value, after the register changes.
                if (pass>=12) {
                    insns[2]=0xe58a0000u|(r<<12);
                    insns[3]=0xe3a0002au|(r<<12);
                    insns[4]=0xe59a0000u|(s<<12);
                    insns[5]=0xe0800000u|(s<<16)|(r<<12)|8u;
                    insns[6]=0xe58a0000u|(r<<12);
                    insns[7]=0xe59a8000u;
                }
                for (unsigned k=0;k<8;++k) ram.write32(base+pc+(i+k)*4,insns[k]);
            }
            ram.write32(base+pc+1024,0xeafffefe);
            const auto initial=next();
            auto start=[&]() {
                c.set_cpsr_raw(MODE_SVC|PSR_I|PSR_Z|PSR_V);
                for(unsigned k=0;k<10;++k)c.set_reg(k,initial+k);
                c.set_reg(10,data); c.set_reg(15,pc);
                ram.write32(base+data,initial);
            };
            start();
            for(unsigned k=0;k<257*5;++k)c.step();
            uint32_t regs[16];
            for (unsigned k=0;k<16;++k) regs[k]=c.reg(k);
            const auto value=ram.read32(base+data), flags=c.cpsr();
            start();
            chk("differential run budget",j.run(c,257*5),257*5);
            for(unsigned k=0;k<16;++k)chk("differential run register",c.reg(k),regs[k]);
            chk("differential run flags",c.cpsr(),flags);
            chk("differential run data",ram.read32(base+data),value);
        }
        ram.write32(base+data,0x1234); c.set_reg(15,pc); c.set_cpsr_raw(MODE_USR);
        j.run(c,1);
        chk("unprivileged store abort",c.mode(),MODE_ABT);
        chk("protected data unchanged",ram.read32(base+data),0x1234);
        chk("precise store address",cp.far(),data);
        chk("precise fault link",c.reg(14),pc+16);
    }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Repeated memory accesses through one register, then a different
    // base in the same block. Every load must see the preceding store.
    {
        Machine ram(16u<<20);
        CP15 cp;
        MMU mmu(ram,cp);
        ARM c(ram);
        c.set_arch_v7(true); c.set_cp15(&cp); c.set_mmu(&mmu); c.reset();
        Jit j;
        constexpr uint32_t base = Machine::kRamBase, table = base+0x4000;
        ram.write32(table,base|0xc02);
        ram.write32(table+4,(base+0x100000)|0x822);
        cp.write(0,2,0,0,table); cp.write(0,3,0,0,5); cp.write(0,1,0,0,0x71);
        const uint32_t code[] = {
            0xe1a00004, // MOV r0,r4
            0xe5901000, // LDR r1,[r0]
            0xe2812003, // ADD r2,r1,#3
            0xe5802000, // STR r2,[r0]
            0xe5903000, // LDR r3,[r0]
            0xe2800004, // ADD r0,r0,#4
            0xe5801000, // STR r1,[r0]
            0xe5905000, // LDR r5,[r0]
            0xeafffff6  // B start
        };
        for(unsigned k=0;k<9;++k) ram.write32(base+0x1000+k*4,code[k]);
        c.set_cpsr_raw(MODE_SVC); c.set_reg(4,0x100000); c.set_reg(15,0x1000);
        ram.write32(base+0x100000,7);
        j.run(c,900);
        chk("guarded store order",ram.read32(base+0x100000),307);
        chk("guarded read after write",c.reg(3),307);
        chk("changed address guard",ram.read32(base+0x100004),304);
        chk("changed base reload",c.reg(5),304);
        j.flush();
        ram.write32(base+0x1008,0xe2812005);
        j.run(c,9);
        chk("shared entry rebuilt after flush",c.reg(3),312);
        c.set_cpsr_raw(MODE_USR);
        j.run(c,1);
        chk("guarded read before fault",c.reg(1),312);
        chk("guarded write permission fault",c.mode(),MODE_ABT);
        chk("fault blocks remaining stores",ram.read32(base+0x100004),307);
        chk("fault original address",cp.far(),0x100000);
    }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // A predicated LDM may restore its own frame pointer and the PC.
    // Test hot, skipped and faulting paths on an ARMv7 short descriptor.
    {
        Machine ram(16u<<20);
        ARM c(ram);
        CP15 cp;
        MMU mmu(ram,cp);
        c.set_arch_v7(true); c.set_cp15(&cp); c.set_mmu(&mmu); c.reset();
        constexpr uint32_t base=Machine::kRamBase, table=base+0x4000;
        ram.write32(table,base|0xc02); ram.write32(table+4,0);
        cp.write(0,2,0,0,table); cp.write(0,3,0,0,5); cp.write(0,1,0,0,0x71);
        Jit j;
        ram.write32(base+0x1000,0xe5940000); // LDR r0,[r4]
        ram.write32(base+0x1004,0x091ba9f0); // LDMDBeq r11,{r4-r8,r11,r13,pc}
        ram.write32(base+0x1008,0xe8940030); // LDMIA r4,{r4,r5}
        ram.write32(base+0x100c,branch_self());
        for(unsigned k=0;k<8;++k)ram.write32(base+0x8000+k*4,100+k);
        ram.write32(base+0x801c,0x2000);
        c.set_reg(4,0x8000); c.set_reg(11,0x8020); c.set_reg(15,0x1000);
        c.set_cpsr_raw(MODE_SVC|PSR_Z);
        j.run(c,2);
        chk("LDM frame compiled together",j.blocks_executed(),1);
        chk("LDM frame restored",c.reg(11),105);
        chk("LDM stack restored",c.reg(13),106);
        chk("LDM return",c.reg(15),0x2000);
        c.set_cpsr_raw(MODE_SVC); c.set_reg(11,0x100020); c.set_reg(15,0x1004);
        j.run(c,1);
        chk("skipped return does not fault",c.reg(15),0x1008);
        chk("skipped return preserves base",c.reg(11),0x100020);
        ram.write32(base+0xffffc,0xdecafbad);
        c.set_reg(4,0xffffc);
        j.run(c,1);
        chk("base in list fault",c.mode(),MODE_ABT);
        chk("base in list survives abort",c.reg(4),0xffffc);
        chk("base in list next page fault",cp.far(),0x100000);
        chk("base in list abort return",c.reg(14),0x1010);
        ram.write32(table+4,(base+0x200000)|0xc02);
        cp.write(0,8,7,0,0);
        ram.write32(base+0x200000,0x12345678);
        c.set_cpsr_raw(MODE_SVC);c.set_reg(15,0x1008);
        j.run(c,1);
        chk("base in list retry commits base",c.reg(4),0xdecafbad);
        chk("base in list retry noncontiguous",c.reg(5),0x12345678);
    }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // A cold signed byte should warm a mapping for register-offset transfers.
    {
        Machine ram(16u<<20);
        CP15 cp;
        MMU mmu(ram,cp);
        ARM c(ram);
        c.set_arch_v7(true); c.set_cp15(&cp); c.set_mmu(&mmu); c.reset();
        Jit j;
        constexpr uint32_t base=Machine::kRamBase,table=base+0x4000;
        ram.write32(table,base|0xc02);
        ram.write32(table+4,(base+0x100000)|0xc02);
        ram.write32(table+8,0);
        cp.write(0,2,0,0,table); cp.write(0,3,0,0,1); cp.write(0,1,0,0,0x71);
        const uint32_t ops[]={
            0xe1d010d3,0xe19020b3,0xe11450f3,0xe18060b3,0xe19030d3,branch_self()
        };
        for(unsigned i=0;i<6;++i)ram.write32(base+0x1000+i*4,ops[i]);
        ram.write32(base+0x100000,0x8abcff77);
        c.set_reg(0,0x100000);c.set_reg(3,2);c.set_reg(4,0x100004);
        c.set_reg(6,0x11aa);c.set_reg(15,0x1000);j.run(c,6);
        chk("cold signed byte",c.reg(1),0xffffff8a);
        chk("register indexed half",c.reg(2),0x8abc);
        chk("negative indexed signed half",c.reg(5),0xffff8abc);
        chk("register half store",ram.read32(base+0x100000),0x11aaff77);
        chk("signed byte overlaps index",c.reg(3),0xffffffaa);
        c.set_reg(3,0x100000);c.set_reg(15,0x1004);j.run(c,1);
        chk("indexed fault",c.mode(),MODE_ABT);
        chk("indexed fault destination",c.reg(2),0x8abc);
        chk("indexed fault address",cp.far(),0x200000);
        c.set_cpsr_raw(MODE_SVC);
        ram.write32(base+0x2000,0xe5901000);
        ram.write32(base+0x2004,0xee080f73); // TLBI by MVA
        ram.write32(base+0x2008,0xe5902000);
        ram.write32(base+0x200c,branch_self());
        ram.write32(base+0x200000,0x76543210);
        ram.write32(table+4,(base+0x200000)|0xc02);
        c.set_reg(15,0x2000);j.run(c,4);
        chk("mapping before guest TLBI",c.reg(1),0x11aaff77);
        chk("mapping after guest TLBI",c.reg(2),0x76543210);
        // Copyright (c) RISC OS Technologies 2026. All rights reserved.
        // Warm one ordinary mapping, then force a split slice and an abort.
        ram.write32(base+0x3400,0xe8ddbfff);
        ram.write32(base+0x3500,branch_self());
        for (unsigned sp : {0x7000u,0x73e0u,0x1fffe0u}) {
            c.set_cpsr_raw(MODE_USR);
            c.set_reg(13,0x8000);c.set_reg(14,0x9123);
            c.set_cpsr_raw(MODE_IRQ);
            c.set_reg(13,sp);c.set_reg(14,0xdead);
            c.set_spsr_raw(MODE_USR|PSR_Z);
            for(unsigned i=0;i<15;++i)
                ram.write32(base+sp+i*4,i==14?0x3500:0xab00+i);
            c.jit_load32(sp,0x3408);
            c.set_reg(15,0x3400);
            chk("frame cost",j.run(c,1),1);
            if (sp==0x1fffe0) {
                chk("frame abort",c.mode(),MODE_ABT);
                chk("frame fault address",cp.far(),0x200000);
                c.set_cpsr_raw(MODE_IRQ);
                chk("fault preserves IRQ stack",c.reg(13),sp);
            } else {
                chk("frame status",c.cpsr(),MODE_USR|PSR_Z);
                chk("frame PC",c.reg(15),0x3500);
                chk("frame user SP",c.reg(13),0x8000);
                chk("frame user LR",c.reg(14),0x9123);
                for(int i=0;i<13;++i) chk("frame register",c.reg(i),0xab00+i);
                c.set_cpsr_raw(MODE_IRQ);
                chk("frame IRQ SP",c.reg(13),0xab0d);
                chk("frame IRQ LR",c.reg(14),0xdead);
            }
            c.set_cpsr_raw(MODE_SVC);
        }
        ram.write32(base+0x3000,mov_imm(6,33));
        ram.write32(base+0x3004,0xe8d08006); // LDMIA r0,{r1,r2,pc}^
        ram.write32(base+0x3008,mov_imm(6,44));
        ram.write32(base+0x3100,branch_self());
        ram.write32(base+0x6000,7);ram.write32(base+0x6004,8);ram.write32(base+0x6008,0x3100);
        c.set_reg(0,0x6000);c.set_spsr_raw(MODE_USR|0x40000000);c.set_reg(15,0x3000);
        chk("return prefix charged",j.run(c,2),2);
        chk("return to user mode",c.cpsr(),MODE_USR|0x40000000);
        chk("restored PC",c.reg(15),0x3100);
        chk("return preserved prefix",c.reg(6),33);
        chk("return register 1",c.reg(1),7);
        chk("return register 2",c.reg(2),8);
        c.set_cpsr_raw(MODE_SVC);c.set_spsr_raw(MODE_USR);
        c.set_reg(0,0x200000);c.set_reg(15,0x3004);j.run(c,1);
        chk("LDM return faults before restore",c.mode(),MODE_ABT);
        chk("LDM fault return address",c.reg(14),0x300c);
    }
    for (bool compiled : {false,true}) for (bool wide : {false,true}) {
        Machine ram(16u<<20); ARM c(ram);
        c.set_arch_v7(true); c.reset(); Jit j;
        constexpr uint32_t pc=Machine::kRamBase+0x1000;
        ram.write32(pc,wide?0xf342e07e:0xf342e03e);
        ram.write32(pc+4,branch_self());
        auto run=[&](){c.set_reg(15,pc);if(compiled)j.run(c,1);else c.step();};
        vfp_reset(); vfp.fpscr=0x20000000;
        vfp.regs.d[2]=0x0102030405060708ULL;vfp.regs.d[3]=0x0101010101010101ULL;
        vfp.regs.d[30]=1;vfp.regs.d[31]=2;run();
        chk("VQADD no saturation",vfp.fpscr,0x20000000);
        chk("VQADD low lanes",vfp.regs.d[30],0x0102030405060709ULL);
        chk("VQADD high lanes",vfp.regs.d[31],wide?0x0101010101010103ULL:2);
        vfp.regs.d[30]=0xfefd00ff;run();
        chk("VQADD clamped bytes",uint32_t(vfp.regs.d[30]),0xffff07ff);
        chk("VQADD sets QC",vfp.fpscr,0x28000000);
        vfp.regs.d[30]=0;run();
        chk("VQADD retains QC",vfp.fpscr,0x28000000);
        vfp.fpexc=0;run();chk("disabled VQADD",c.mode(),MODE_UND);
        vfp_reset();
    }

    // Warm both permissions, then access the upper halfword and a signed
    // byte in the same word. A conditional store must still be skipped.
    {
        Machine ram(16u<<20);
        CP15 cp;
        MMU mmu(ram,cp);
        ARM c(ram);
        c.set_arch_v7(true); c.set_cp15(&cp); c.set_mmu(&mmu); c.reset();
        Jit j;
        constexpr uint32_t base = Machine::kRamBase, table = base+0x4000;
        ram.write32(table,base|0xc02);
        ram.write32(table+4,(base+0x100000)|0x822);
        cp.write(0,2,0,0,table); cp.write(0,3,0,0,5); cp.write(0,1,0,0,0x71);
        const uint32_t code[] = {
            0xe5801000, // STR r1,[r0]
            0xe5902000, // LDR r2,[r0]
            0xe1c030b2, // STRH r3,[r0,#2]
            0xe1d040b2, // LDRH r4,[r0,#2]
            0xe1d050f2, // LDRSH r5,[r0,#2]
            0xe1d060d3, // LDRSB r6,[r0,#3]
            0x01c010b2, // STRHEQ r1,[r0,#2]
            branch_self()
        };
        for (unsigned k=0;k<8;++k) ram.write32(base+0x1000+k*4,code[k]);
        c.set_cpsr_raw(MODE_SVC); c.set_reg(0,0x100000);
        c.set_reg(1,0xaabbccdd); c.set_reg(3,0x8765);
        c.set_reg(15,0x1000);
        j.run(c,8);
        chk("upper half store and predicate",ram.read32(base+0x100000),0x8765ccdd);
        chk("upper half unsigned",c.reg(4),0x8765);
        chk("upper half sign extension",c.reg(5),0xffff8765);
        chk("high byte sign extension",c.reg(6),0xffffff87);
        uint32_t pa;
        chk("user read permitted",mmu.direct_read(0x100000,&pa,false)!=nullptr,1);
        chk("user store refused",mmu.direct_write(0x100000,pa,false)==nullptr,1);
        chk("supervisor store permitted",mmu.direct_write(0x100000,pa,true)!=nullptr,1);
        c.set_cpsr_raw(MODE_USR); c.set_reg(15,0x1000);
        j.run(c,1);
        chk("mode change invalidates write permission",c.mode(),MODE_ABT);
        chk("revoked write leaves memory intact",ram.read32(base+0x100000),0x8765ccdd);
    }

    // Real page tables and a two-block loop. Count scalar helper checks
    // separately from native links, and verify arithmetic without an interpreter.
    {
        struct Probe : Machine {
            Probe() : Machine(16u << 20) {}
            mutable unsigned checks = 0;
            bool softload_boot() const override { ++checks; return false; }
        } ram;
        CP15 cp;
        MMU mmu(ram, cp);
        ARM c(ram);
        c.set_cp15(&cp); c.set_mmu(&mmu); c.reset();
        Jit j;
        constexpr uint32_t base = Machine::kRamBase, table = base + 0x4000;
        constexpr uint32_t code = 0x1000, data = 0x100000;
        ram.write32(table, base | 0xc02);
        ram.write32(table+4, (base+data) | 0xc22);
        cp.write(0,2,0,0,table); cp.write(0,3,0,0,5); cp.write(0,1,0,0,0x71);
        ram.write32(base+code, 0xe5901000);    // LDR r1,[r0]
        ram.write32(base+code+4, 0xe2811003);  // ADD r1,r1,#3
        ram.write32(base+code+8, 0xe5801000);  // STR r1,[r0]
        ram.write32(base+code+12, 0xeaffffff); // B next
        ram.write32(base+code+16, 0xeafffffa); // B start
        ram.write32(base+data, 0xfffffffe);
        c.set_reg(0,data); c.set_reg(15,code);
        chk("linked loop budget", j.run(c,500),500);
        chk("linked loop PC", c.reg(15),code);
        chk("linked result wraps", ram.read32(base+data), 0xfffffffeu+300u);
        if (helper_ram) chk("only branch-only block can chain", j.chained_blocks() > 0 && j.chained_blocks() <= 100, 1);
        else chk("native successors taken", j.chained_blocks()>150,1);
        if (helper_ram) chk("load and store check RAM every time", ram.checks, 200);
        else chk("RAM hits skip scalar helpers", ram.checks<20,1);
        chk("all blocks accounted", j.blocks_executed(),200);
        // Same instructions at a new physical address can share native code.
        // The new physical page must own SMC tracking, including interior words.
        const uint32_t alias = base + 3*data;
        for (unsigned i=0; i<20; i+=4)
            ram.write32(alias+code+i,ram.read32(base+code+i));
        auto compiled = j.blocks_compiled();
        ram.write32(table,alias | 0xc02);
        cp.write(0,8,7,1,code);
        j.run(c,10);
        chk("remap reuses unchanged native code",j.blocks_compiled(),compiled);
        chk("remapped loop runs",ram.read32(base+data),304);
        ram.write32(alias+code+4,0xe2811009);
        j.run(c,10);
        chk("new mapping tracks interior patch",ram.read32(base+data),322);
        ram.write32(table,base | 0xc02);
        cp.write(0,8,7,0,0);
        j.run(c,10);
        chk("full invalidation compares all instructions",ram.read32(base+data),328);
        ram.write32(base+data,298);
        ram.write32(base+code+4,0xe2811007);
        j.run(c,10);
        chk("patched linked target",ram.read32(base+data),312);
        ram.write32(table+4,(base+2*data)|0xc22);
        cp.write(0,8,7,1,data);
        j.run(c,50);
        chk("remap redirects cached stores",ram.read32(base+2*data),70);
        chk("previous page untouched",ram.read32(base+data),312);
        // A streaming copy spans two 1 KiB TLB slices. Separate source
        // and destination so a stale page offset cannot pass by accident.
        ram.write32(base+code, 0xe4901004);   // LDR r1,[r0],#4
        ram.write32(base+code+4, 0xe4821004); // STR r1,[r2],#4
        ram.write32(base+code+8, 0xeafffffc); // B start
        for (unsigned n=0; n<512; ++n)
            ram.write32(base+2*data+4*n, 0xf00d0000u+n);
        c.set_reg(0,data); c.set_reg(2,data+4096);
        ram.checks=0;
        chk("stream budget",j.run(c,1536),1536);
        bool copied=true;
        for (unsigned n=0; n<512; ++n)
            copied &= ram.read32(base+2*data+4096+4*n)==0xf00d0000u+n;
        chk("stream copied both slices", copied,1);
        if (helper_ram) chk("word stream calls both helpers", ram.checks, 2*512);
        else chk("stream uses cached RAM slices",ram.checks<24,1);
        chk("stream source writeback",c.reg(0),data+2048);
        chk("stream destination writeback",c.reg(2),data+6144);

        // Exercise unaligned byte lanes and cross the 1 KiB boundary.
        ram.write32(base+code,0xe4d01001);   // LDRB r1,[r0],#1
        ram.write32(base+code+4,0xe4c21001); // STRB r1,[r2],#1
        c.set_reg(0,data+1); c.set_reg(2,data+8195); c.set_reg(15,code);
        ram.checks=0;
        chk("byte copy budget",j.run(c,3*1050),3*1050);
        if (helper_ram) chk("byte stream calls both helpers", ram.checks, 2*1050);
        else chk("byte stream uses inline RAM",ram.checks<24,1);
        bool bytes_ok=true;
        for (unsigned n=0;n<1050;++n)
            bytes_ok &= ram.read8(base+2*data+8195+n)==ram.read8(base+2*data+1+n);
        chk("byte lanes and slice crossing",bytes_ok,1);
        chk("byte copy retains leading guard",ram.read8(base+2*data+8194),0);
        chk("byte copy retains trailing guard",ram.read8(base+2*data+9245),0);
        // Touch a new slice on every iteration to force RAM helpers.
        ram.write32(base+code,0xe4901400);   // LDR r1,[r0],#1024
        ram.write32(base+code+4,0xe4821400); // STR r1,[r2],#1024
        c.set_reg(0,data); c.set_reg(2,data+0x40000); c.set_reg(15,code);
        // Prime the MMU. First-touch page walks must retain the barrier.
        j.run(c,3*64);
        c.set_reg(0,data); c.set_reg(2,data+0x40000); c.set_reg(15,code);
        auto prior=j.chained_blocks();
        j.run(c,3*64);
        if (helper_ram) chk("scalar barriers stop strided links", j.chained_blocks()-prior, 0);
        else chk("checked RAM helpers preserve chaining",j.chained_blocks()-prior>50,1);
        chk("strided copy writes back",c.reg(2),data+0x50000);

        // Copyright (c) RISC OS Technologies 2026. All rights reserved.
        // Warm a store away from the code, then promote its neighbour to
        // an instruction and patch it through the already translated writer.
        {
            const uint32_t writer=code+0x400, literal=code+0x800;
            ram.write32(base+writer,0xe5801000); // STR r1,[r0]
            ram.write32(base+writer+4,0xe5802004); // STR r2,[r0,#4]
            ram.write32(base+writer+8,0xe1a0f003); // MOV pc,r3
            ram.write32(base+literal+8,branch_self());
            c.set_reg(0,literal); c.set_reg(1,0xabcdef);
            c.set_reg(2,mov_imm(4,0x32)); c.set_reg(3,literal+4);
            c.set_reg(15,writer);
            j.run(c,3);
            const bool regions=!std::getenv("A15_NO_RAM_REGIONS");
            chk("region end eligible",ram.jit_direct_ram(base+literal+252,true)==Bus::DirectRam::Region,regions);
            auto &entry=c.jit_words().write[ARM::WordCache::index(literal,true)];
            chk("region mask retains alignment",entry.mask,regions ? ~252u : ~0u);
            chk("region first store",ram.read32(base+literal),0xabcdef);
            const auto epoch=c.jit_words().write_epoch;
            j.run(c,4);
            chk("execute promoted word",c.reg(4),0x32);
            chk("promotion revokes region",c.jit_words().write_epoch!=epoch,1);
            chk("executable word excluded",ram.jit_direct_ram(base+literal+4,true)==Bus::DirectRam::None,1);
            chk("adjacent word now exact",ram.jit_direct_ram(base+literal,true)==Bus::DirectRam::Word,1);
            c.set_reg(2,mov_imm(4,0x64));c.set_reg(15,writer);
            j.run(c,8);
            chk("patch after promotion",c.reg(4),0x64);
        }

        // A cached store to a literal must not bless the adjacent
        // executable word. Execute the target before and after patching.
        const uint32_t target = code + 0x104;
        ram.write32(base+target,mov_imm(4,0x11));
        ram.write32(base+target+4,branch_self());
        c.set_reg(15,target);
        j.run(c,5);
        chk("mixed page target primed",c.reg(4),0x11);
        ram.write32(base+code+64,0xe5801000); // STR r1,[r0]
        ram.write32(base+code+68,0xe5801000); // STR r1,[r0]
        ram.write32(base+code+72,0xe5802004); // STR r2,[r0,#4]
        ram.write32(base+code+76,0xe1a0f003); // MOV pc,r3
        c.set_reg(0,target-4); c.set_reg(2,mov_imm(4,0x55));
        c.set_reg(3,target); c.set_reg(15,code+64);
        j.run(c,8);
        chk("mixed page stores invalidate adjacent code",c.reg(4),0x55);

        // Prime a literal byte next to an instruction and patch the opcode.
        // Repeated runs first train a link to the target. A subsequent RAM
        // load in the same block must not undo the code-write barrier.
        ram.write32(base+code+64,0xe5c01001); // STRB r1,[r0,#1]
        ram.write32(base+code+68,0xe5c01002); // STRB r1,[r0,#2]
        ram.write32(base+code+72,0x15c02004); // STRBNE r2,[r0,#4]
        ram.write32(base+code+76,0xe5956000); // LDR r6,[r5]
        ram.write32(base+code+80,0xe1a0f003); // MOV pc,r3
        c.set_reg(5,data);
        for (unsigned val : {0x66u,0x77u}) {
            c.set_cpsr_raw(MODE_SVC | PSR_Z); // skip the patch to train the link
            c.set_reg(15,code+64);
            j.run(c,8);
            c.set_cpsr_raw(MODE_SVC);
            c.set_reg(15,code+64); c.set_reg(2,val);
            j.run(c,8);
            chk("byte patch invalidates linked target",c.reg(4),val);
        }

        // Take a fault in a linked successor. Account for the successful
        // first block and the faulting instruction only, without writeback.
        ram.write32(base+code+96,0xeaffffff);  // B next
        ram.write32(base+code+100,0xe4901004); // LDR r1,[r0],#4
        ram.write32(base+code+104,0xeafffffc); // B start
        c.set_reg(0,data); c.set_reg(15,code+96);
        j.run(c,30);
        const auto links = j.chained_blocks();
        c.set_reg(0,0x300000); // unmapped
        chk("linked abort budget", j.run(c,2),2);
        chk("fault reached through link", j.chained_blocks()>links,1);
        chk("linked abort PC", c.reg(15),VEC_DABT);
        chk("linked abort LR", c.reg(14),code+108);
        chk("linked abort no writeback", c.reg(0),0x300000);
        c.set_cpsr_raw(MODE_SVC | PSR_I);
        c.set_reg(0,data);

        // Warm a branch, change its condition and verify the old successor
        // is rejected even though the code itself was never modified.
        ram.write32(base+code+32,0xe2533001); // SUBS r3,r3,#1
        ram.write32(base+code+36,0x1afffffd); // BNE back
        ram.write32(base+code+40,mov_imm(4,0x7a));
        ram.write32(base+code+44,branch_self());
        c.set_reg(15,code+32); c.set_reg(3,9);
        chk("conditional link budget",j.run(c,20),20);
        chk("conditional exits trained loop",c.reg(4),0x7a);
        c.set_cpsr_raw(MODE_SVC);
        c.set_irq(true);
        chk("interrupt charges one",j.run(c,1),1);
        chk("interrupt beats trained link",c.reg(15),VEC_IRQ);
        c.set_cpsr_raw(MODE_SVC | PSR_I);
        c.set_reg(15,code);
        cp.write(0,3,0,0,1); // revoke data domain only, keep code executable
        j.run(c,1);
        chk("revoked domain stops cached load",c.reg(15),VEC_DABT);
    }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Both PCs hash to the same bucket. First spans a page boundary.
    {
        constexpr uint32_t first=Machine::kRamBase+0x100fc0;
        constexpr uint32_t other=Machine::kRamBase+0x265394;
        constexpr auto hash=[](uint32_t pc){return ((pc>>2)*2654435761u)>>14;};
        static_assert(hash(first)==hash(other));
        for (uint32_t pc : {first,other}) {
            for (unsigned i=0; i<63; ++i) mc.write32(pc+4*i,0xe2833001); // ADD r3,r3,#1
            mc.write32(pc+252,branch_self());
            cpu.set_reg(3,0);
            run_at(pc,64);
            chk("long block initial result",cpu.reg(3),63);
        }
        const auto compiled=jit.blocks_compiled();
        for (uint32_t pc : {first,other}) {
            mc.write32(pc+248,0xe2833001);
            cpu.set_reg(3,0);
            run_at(pc,64);
            chk("revalidated long block",cpu.reg(3),63);
            chk("colliding translation retained",jit.blocks_compiled(),compiled);
        }
        mc.write32(first+248,0xe2833009);
        cpu.set_reg(3,0);
        run_at(first,64);
        chk("changed word 63 invalidates cached body",cpu.reg(3),71);
        chk("late patch recompiles",jit.blocks_compiled()>compiled,1);
        const auto patched=jit.blocks_compiled();
        jit.flush();
        cpu.set_reg(3,0);
        run_at(other,64);
        chk("flush retires both ways",jit.blocks_compiled()>patched,1);
        chk("source arena starts fresh",cpu.reg(3),63);
    }

    // ---- too many dirty pages falls back to a full flush ------------------
    // Machine can only remember a bounded number of dirty pages; past that it
    // must say so rather than hand back a partial list, because acting on a
    // partial list would leave stale blocks running.
    uint64_t smc_before = jit.flushes_smc();
    const uint32_t MANY = Machine::kRamBase + 0x20000;
    for (int i = 0; i < 70; i++) {
        uint32_t p = MANY + (uint32_t) i * 4096;
        mc.write32(p + 0, mov_imm(0, (uint8_t) (0x80 + i)));
        mc.write32(p + 4, branch_self());
        run_at(p, 16);                                   // compile a block on each page
    }
    for (int i = 0; i < 70; i++)                         // now dirty all 70 at once
        mc.write32(MANY + (uint32_t) i * 4096, mov_imm(0, 0x01));
    cpu.set_reg(0, 0);
    run_at(MANY, 32);
    chk("overflow forced a full flush", jit.flushes_smc() > smc_before, 1);
    chk("overflow still executed new code", cpu.reg(0), 0x01);

    // Host rendering can take milliseconds while retiring just one SWI. A
    // long instruction budget must still yield so the caller can poll timers.
    const uint32_t slow = Machine::kRamBase + 0x90000;
    mc.write32(slow, 0xef000000u); // intercepted SWI
    mc.write32(slow+4, 0xeafffffdu); // branch back to SWI
    unsigned host_calls = 0;
    cpu.set_swi_hook(slow_host_swi, &host_calls);
    cpu.set_reg(15, slow);
    const int retired = jit.run(cpu, 32);
    chk("slow host SWI yields before instruction budget", retired < 32, 1);
    chk("caller can tick after first slow host call", host_calls, 1);
    cpu.set_swi_hook(nullptr, nullptr);

    printf("\ntest_jit_smc: %d/%d passed%s\n", checks - fails, checks, fails ? "  <<< FAIL" : "");
    return fails ? 1 : 0;
}
