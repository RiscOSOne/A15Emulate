// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
// Thumb and Thumb-2 interpreter. Included inside namespace corev5te.
// A user-mode Thumb burst cannot write translation controls. Cache the
// mapping only inside this call, never the contents of generated code.
int ARM::jit_thumb_run(int budget)
{
    CodeWindow window;
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Keep common unpredicated instructions out of the full Thumb decoder.
    // Re-read code on every iteration, including after a guest store.
    static const bool direct = !getenv("CoreV5TE_NO_SCALAR_CACHE");
    auto small = [&](uint32_t pc) __attribute__((always_inline)) -> bool {
        if (!window.host || (pc & ~4095u)!=window.va || (cpsr_&0x0600fc00u)) return false;
        uint16_t h;
        memcpy(&h,window.host+(pc&4095),2);
        unsigned d=h&7, m=(h>>3)&7, t=(h>>8)&7;
        unsigned next=pc+2;
        auto arith=[&](uint32_t x,uint32_t y,bool sub) {
            uint32_t z=sub?x-y:x+y;
            set_nz(z);
            set_flag(PSR_C,sub ? x>=y : z<x);
            set_flag(PSR_V,((sub?x^y:~(x^y))&(x^z))>>31);
            return z;
        };
        if (h>=0x2000 && h<0x4000) {
            unsigned op=(h>>11)&3;
            if(!op) { r_[t]=h&255; set_nz(r_[t]); }
            else {
                auto z=arith(r_[t],h&255,op!=2);
                if(op!=1)r_[t]=z;
            }
        } else if((h&0xf800)==0x1800) {
            unsigned n=(h>>6)&7;
            r_[d]=arith(r_[m],(h&1024)?n:r_[n],h&512);
        } else if ((h&0xffc0)==0x4280) {
            arith(r_[d],r_[m],true);
        } else if((h&0xff00)==0x4600 || (h&0xff00)==0x4400) {
            d|=(h>>4)&8; m=(h>>3)&15;
            if(d==15 || m==15)return false;
            r_[d]=(h&512)?r_[m]:r_[d]+r_[m];
        } else if(h>=0xd000 && h<0xde00) {
            if(cond_passes((h>>8)&15))next=pc+4+2*int8_t(h);
        } else if((h&0xf800)==0xe000) {
            next=pc+4+2*(int(h&2047)-(h&1024?2048:0));
        } else if((h&0xf500)==0xb100) {
            if(bool(r_[d])==bool(h&2048))next=pc+4+((h>>3)&64)+((h>>2)&62);
        } else if ((h>=0x6000 && h<0x8000) || (h&0xf000)==0x9000) {
            const bool stack=h>=0x9000, byte=!stack && (h&4096);
            const unsigned rt=stack?t:d;
            uint32_t addr=stack?r_[13]+4*(h&255):r_[m]+(byte?1:4)*((h>>6)&31);
            if(!direct || addr<4096 || (!byte&&(addr&3)) || !mmu_ || bus_.softload_boot())return false;
            if(h&2048) {
                auto p=mmu_->direct_read(addr,nullptr,false);
                if(!p)return false;
                if(byte)r_[rt]=*p;
                else memcpy(&r_[rt],p,4);
            } else {
                static const bool watch=getenv("CoreV5TE_WWATCH")!=nullptr;
                if(watch)return false;
                uint32_t pa;
                auto p=mmu_->direct_write(addr,pa,false);
                if(!p)return false;
                if(byte)*p=uint8_t(r_[rt]);
                else memcpy(p,&r_[rt],4);
                bus_.jit_note_write(pa);
            }
        } else if ((h&0xff00)==0x4500) {
            d|=(h>>4)&8; m=(h>>3)&15;
            if(d==15 || m==15)return false;
            arith(r_[d],r_[m],true);
        } else if (h<0x800) {
            unsigned shift=(h>>6)&31;
            auto a=r_[m];
            if(shift)set_flag(PSR_C,(a>>(32-shift))&1);
            r_[d]=a<<shift;
            set_nz(r_[d]);
        } else if ((h&0xff07)==0x4700 && ((h>>3)&15)<15) {
            uint32_t dest=r_[(h>>3)&15];
            if (!(dest&1)) return false; // Interworking stays in the decoder.
            if (h&128) r_[14]=next|1;
            next=dest-1;
        } else if(h>=0xe800 && (pc&4095)<=4092) {
            // Never fetch a second halfword across a translation boundary.
            uint16_t l;
            memcpy(&l,window.host+(pc&4095)+2,2);
            unsigned rn=h&15,rd=(l>>8)&15,rm=l&15;
            // Wide Thumb branches. BLX and system encodings use step_thumb.
            next=pc+4;
            if ((h&0xf800)==0xf000 && (l&0x8000)) {
                unsigned sign=(h>>10)&1, j=(l>>13)&1, k=(l>>11)&1;
                if (l&0x1000) {
                    unsigned delta=((h&1023)<<12)|((l&2047)<<1)|
                        ((1^sign^j)<<23)|((1^sign^k)<<22);
                    if (l&0x4000) r_[14]=next|1;
                    next+=delta-(sign<<24);
                } else {
                    unsigned cond=(h>>6)&15;
                    if ((l&0x4000) || cond>=14) return false;
                    if (cond_passes(cond))
                        next+=((k<<19)|(j<<18)|((h&63)<<12)|((l&2047)<<1))-(sign<<20);
                }
            } else if((h&0xfff0)==0xf8d0 || (h&0xfff0)==0xf890) {
                unsigned rt=l>>12;
                if(rt>=13 || rn==15 || !direct || !mmu_ || bus_.softload_boot())return false;
                uint32_t addr=r_[rn]+(l&4095);
                bool byte=!(h&64);
                if(addr<4096 || (!byte && (addr&3)))return false;
                auto p=mmu_->direct_read(addr,nullptr,false);
                if(!p)return false;
                if(byte)r_[rt]=*p;
                else memcpy(&r_[rt],p,4);
            } else if((h&0xfff0)==0xeb00 && !(l&0x8030) && rn<15 && rd<13 && rm<13) {
                unsigned shift=((l>>10)&28)|((l>>6)&3);
                r_[rd]=r_[rn]+(r_[rm]<<shift);
            } else if((h&0xfb70)==0xf240 && !(l&0x8000) && rd<13) {
                unsigned val=(rn<<12)|((h&1024)<<1)|((l>>4)&0x700)|(l&255);
                r_[rd]=(h&128)?(r_[rd]&65535)|(val<<16):val;
            } else return false;
        } else return false;
        r_[15]=next;
        return true;
    };

    int count=0;
    do {
        if (((!irq_line_ && !fiq_line_) || !take_pending_irq()) && !small(r_[15])) step_thumb(r_[15], &window);
        ++count;
    } while (count<budget && (cpsr_ & PSR_T) && !is_privileged() && !(r_[15]&1));
    return count;
}

void ARM::step_thumb(uint32_t pc, CodeWindow* window)
{
    auto fetch = [&](uint32_t va, uint16_t &out) {
        if (window && window->host && (va & ~4095u)==window->va) {
            memcpy(&out,window->host+(va&4095u),2);
            return true;
        }
        bool fault = false;
        uint32_t pa = mmu_ ? mmu_->translate(va, Acc::Fetch, is_privileged(), fault) : va;
        if (!fault && window && direct_slice_bytes()==4096 &&
            bus_.jit_scalar_read(pa)==Bus::DirectRam::Slice) {
            if (auto ptr=bus_.host_ptr(pa & ~4095u)) {
                *window={ptr,va & ~4095u,pa & ~4095u};
                memcpy(&out,ptr+(pa&4095u),2);
                return true;
            }
        }
        Access ab = Access::Ok;
        if (!fault) out = bus_.read16(pa, &ab);
        if (!fault && ab == Access::Ok) return true;
        if (cp15_) cp15_->set_ifault(fault ? cp15_->fsr() : 8, va);
        take_exception(VEC_PABT, MODE_ABT, pc+4, false);
        return false;
    };
    uint16_t h = 0, l = 0;
    if (!fetch(pc,h)) return;
    const bool wide = h >= 0xe800;
    if (wide && !fetch(pc+2,l)) return;
    const uint32_t next = pc + (wide ? 4 : 2);
    const uint32_t it = ((cpsr_ >> 8) & 0xfc) | ((cpsr_ >> 25) & 3);
    uint32_t new_it = (it & 7) ? (it & 0xe0) | ((it << 1) & 31) : 0;
    auto finish = [&](uint32_t target) {
        cpsr_ = (cpsr_ & ~0x0600fc00u) | ((new_it & 0xfc) << 8) | ((new_it & 3) << 25);
        r_[15] = target;
    };
    if (it && !cond_passes(it >> 4)) { finish(next); return; }
    auto exchange = [&](uint32_t target) {
        set_flag(PSR_T, target & 1);
        finish(target & ((target & 1) ? ~1u : ~3u));
    };
    auto invalid = [&]() {
        static const bool trace = getenv("CoreV5TE_UNDEFTRACE");
        static unsigned count;
        if (trace && count++ < 32)
            fprintf(stderr,"Thumb undefined pc=%08x %04x %04x lr=%08x\n",pc,h,l,r_[14]);
        take_exception(VEC_UNDEF,MODE_UND,next,false);
    };
    auto sign = [](uint32_t x,unsigned bits) { return uint32_t(int32_t(x << (32-bits)) >> (32-bits)); };
    auto add = [&](uint32_t a,uint32_t b,bool carry,bool flags) {
        uint64_t sum = uint64_t(a)+b+carry;
        uint32_t result = uint32_t(sum);
        if (flags) {
            set_nz(result);
            set_flag(PSR_C,sum>>32);
            set_flag(PSR_V,(a^result)&(b^result)&0x80000000u);
        }
        return result;
    };
    auto shift = [&](uint32_t a,unsigned type,unsigned n,bool &carry) {
        if (!n) return a;
        switch (type) {
        case 0: carry = n<=32 && ((a>>(32-n))&1); return n<32 ? a<<n : 0u;
        case 1: carry = n<=32 && ((a>>(n-1))&1); return n<32 ? a>>n : 0u;
        case 2: if (n>31) n=32;
            carry = (a>>(n-1))&1; return uint32_t(int32_t(a)>>(n==32 ? 31 : n));
        default: n &= 31; carry = (a>>((n+31)&31))&1; return (a>>n)|(a<<((32-n)&31));
        }
    };
    auto abort = [&]() { take_exception(VEC_DABT,MODE_ABT,pc+8,false); };
    auto transfer = [&](unsigned rt,uint32_t addr,unsigned size,bool load,bool sx=false,
                        int wb=-1,uint32_t base=0) {
        Access ab=Access::Ok;
        uint32_t value=r_[rt];
        if (load) {
            if (size==1) value=mem_read8(addr,ab);
            else if (addr & (size-1)) value=read_misaligned(addr,size,ab);
            else if (size==2) value=mem_read16(addr,ab);
            else value=mem_read32(addr,ab);
            if (sx) value=sign(value,size*8);
        } else if (size==1) mem_write8(addr,value,ab);
        else if (addr & (size-1)) write_misaligned(addr,size,value,ab);
        else if (size==2) mem_write16(addr,value,ab);
        else mem_write32(addr,value,ab);
        if (ab==Access::Abort) { abort(); return; }
        if (wb>=0) r_[wb]=base;
        if (load && rt==15) { exchange(value); return; }
        if (load) r_[rt]=value;
        finish(next);
    };
    auto multiple = [&](unsigned rn,unsigned list,bool load,bool down,bool wb) {
        // Stack transfers can use the same checked, single-slice RAM path
        // as vector transfers. Commit register updates only after success.
        static const bool cached = !getenv("CoreV5TE_NO_SCALAR_CACHE");
        if (window && cached && !it && rn==13 && wb && down!=load &&
            list && !(list&0x2000) && (load || !(list&0x8000)) &&
            !is_privileged()) {
            uint32_t words[16];
            unsigned bytes=4*__builtin_popcount(list);
            uint32_t addr=down?r_[13]-bytes:r_[13];
            if (addr<=UINT32_MAX-bytes) {
                unsigned i=0;
                if (!load)
                    for(unsigned mask=list; mask; mask&=mask-1)
                        words[i++]=r_[__builtin_ctz(mask)];
                if (vector_ram(addr,words,bytes,load)) {
                    if (load)
                        for(unsigned mask=list&0x7fff; mask; mask&=mask-1)
                            r_[__builtin_ctz(mask)]=words[i++];
                    r_[13]=load?addr+bytes:addr;
                    branched_=false;
                    if (list&0x8000) exchange(words[i]);
                    else finish(next);
                    return;
                }
            }
        }
        // Reuse the ARM transfer engine, including its restartable data aborts.
        r_[15]=pc+8;
        branched_=false;
        op_block_data_transfer((down ? 0xe9000000u : 0xe8800000u) | (wb<<21) |
                               (load<<20) | (rn<<16) | list);
        if (!branched_) finish(next);
        else if (cpsr_ & PSR_T) exchange(r_[15]);
    };
    auto reg = [&](unsigned i) { return i==15 ? pc+4 : r_[i]; };
    if (!wide) {
        const unsigned d=h&7, m=(h>>3)&7, n=(h>>6)&7, t=(h>>8)&7;
        if (h<0x1800) {
            unsigned type=h>>11, k=(h>>6)&31;
            bool co=c();
            r_[d]=shift(r_[m],type,k||!type ? k : 32,co);
            if (!it) { set_nz(r_[d]); set_flag(PSR_C,co); }
        } else if (h<0x2000) {
            uint32_t b=(h&1024) ? n : r_[n];
            bool sub=h&512;
            r_[d]=add(r_[m],sub ? ~b : b,sub,!it);
        } else if (h<0x4000) {
            uint32_t b=h&255;
            switch ((h>>11)&3) {
            case 0: r_[t]=b; if(!it) set_nz(b); break;
            case 1: add(r_[t],~b,true,true); break;
            case 2: r_[t]=add(r_[t],b,false,!it); break;
            case 3: r_[t]=add(r_[t],~b,true,!it); break;
            }
        } else if (h<0x4400) {
            unsigned op=(h>>6)&15;
            uint32_t a=r_[d], b=r_[m], z=0;
            bool co=c(), write=true, logical=true;
            switch (op) {
            case 0: z=a&b; break;
            case 1: z=a^b; break;
            case 2: case 3: case 4: case 7: z=shift(a,op==7?3:op-2,b&255,co); break;
            case 5: z=add(a,b,c(),!it); logical=false; break;
            case 6: z=add(a,~b,c(),!it); logical=false; break;
            case 8: z=a&b; write=false; break;
            case 9: z=add(0,~b,true,!it); logical=false; break;
            case 10: case 11: add(a,op==10?~b:b,op==10,true); write=logical=false; break;
            case 12: z=a|b; break;
            case 13: z=a*b; break;
            case 14: z=a&~b; break;
            case 15: z=~b; break;
            }
            if (logical && (!it || !write)) { set_nz(z); set_flag(PSR_C,co); }
            if (write) r_[d]=z;
        } else if (h<0x4800) {
            unsigned op=(h>>8)&3, rd=d|((h>>4)&8);
            uint32_t b=reg((h>>3)&15);
            if (op==3) { if(h&128) r_[14]=next|1; exchange(b); return; }
            if (op==1) add(reg(rd),~b,true,true);
            else {
                if (!op) b+=reg(rd);
                if (rd==15) { finish(b&~1u); return; }
                r_[rd]=b;
            }
        } else if (h<0x5000) {
            transfer(t,((pc+4)&~3u)+4*(h&255),4,true); return;
        } else if (h<0x6000) {
            static constexpr unsigned sizes[]={4,2,1,1,4,2,1,2};
            unsigned op=(h>>9)&7;
            transfer(d,r_[m]+r_[n],sizes[op],op>=3,op==3||op==7); return;
        } else if (h<0x9000) {
            unsigned size=h<0x7000?4:h<0x8000?1:2;
            transfer(d,r_[m]+size*((h>>6)&31),size,h&2048); return;
        } else if (h<0xa000) {
            transfer(t,r_[13]+4*(h&255),4,h&2048); return;
        } else if (h<0xb000) r_[t]=((h&2048)?r_[13]:((pc+4)&~3u))+4*(h&255);
        else if ((h&0xff00)==0xb000) r_[13]+=(h&128)?-4*(h&127):4*(h&127);
        else if ((h&0xffc0)==0xba00) r_[d]=__builtin_bswap32(r_[m]);
        else if ((h&0xffc0)==0xba40) r_[d]=((r_[m]&0xff00ff)<<8)|((r_[m]>>8)&0xff00ff);
        else if ((h&0xf500)==0xb100) {
            if (bool(r_[d])==bool(h&2048)) { finish(pc+4+((h>>3)&0x40)+((h>>2)&62)); return; }
        } else if ((h&0xff00)==0xb200) {
            unsigned bits=(h&64)?8:16;
            r_[d]=(h&128)? r_[m]&((1u<<bits)-1) : sign(r_[m],bits);
        } else if ((h&0xf600)==0xb400) {
            bool pop=h&2048;
            multiple(13,(h&255)|((h&256)?(pop?0x8000:0x4000):0),pop,!pop,true); return;
        } else if ((h&0xff00)==0xbf00) {
            if (h&15) new_it=h&255;
        } else if (h<0xc000) { invalid(); return; }
        else if (h<0xd000) {
            multiple(t,h&255,h&2048,false,!(h&2048)||!(h&(1<<t))); return;
        } else if (h<0xde00) {
            if (cond_passes((h>>8)&15)) { finish(pc+4+sign((h&255)<<1,9)); return; }
        } else if (h>=0xe000) { finish(pc+4+sign((h&2047)<<1,12)); return; }
        else { invalid(); return; }
        finish(next);
        return;
    }
    const unsigned rn=h&15, rd=(l>>8)&15, rt=l>>12, rm=l&15;
    const unsigned imm12=((h&1024)<<1)|((l>>4)&0x700)|(l&255);
    const unsigned amount=((l>>10)&28)|((l>>6)&3);
    const uint32_t literal=(pc+4)&~3u;
    if ((h&0xff10)==0xf900 || (h&0xef00)==0xef00) {
        if (!(vfp.fpexc & (1u<<30))) { invalid(); return; }
        uint32_t op=(uint32_t(h&255)<<16)|l;
        if ((h&0xff10)==0xf900) op|=0xf4000000;
        else op|=0xf2000000|((uint32_t(h)&4096)<<12);
        r_[15]=pc+8;
        branched_=false;
        neon_opcode(*this,op);
        if (branched_) return;
        finish(next);
        return;
    }
    // Thumb-2 table branches use PC+4, including halfword-aligned PCs.
    if ((h&0xfff0)==0xe8d0 && (l&0xffe0)==0xf000) {
        if (rn==13 || rm==13 || rm==15) { invalid(); return; }
        const bool half=l&16;
        const uint32_t addr=(rn==15 ? pc+4 : r_[rn])+(r_[rm]<<half);
        Access ab=Access::Ok;
        const uint32_t offset=half ? mem_read16(addr,ab) : mem_read8(addr,ab);
        if (ab==Access::Abort) { abort(); return; }
        finish(pc+4+2*offset); return;
    }
    if (h==0xf3bf && l==0x8f2f) {
        excl_valid_=false; finish(next); return;
    }
    if ((h&0xffe0)==0xe840 || (h&0xffe0)==0xe8c0) {
        const bool load=h&16,word=!(h&128);
        const unsigned kind=(l>>4)&15;
        const unsigned status=word ? rd : rm;
        const bool pair=!word && kind==7;
        auto bad=[](unsigned r){return r==13 || r==15;};
        if (rn==15 || bad(rt) || (load ? status!=15 : bad(status) || status==rn || status==rt) ||
            (!word && (pair ? bad(rd) || (load && rd==rt) || (!load && rd==status)
                             : (kind!=4 && kind!=5) || rd!=15))) {
            invalid(); return;
        }
        const unsigned size=word ? 0 : pair ? 1 : kind-2;
        const uint32_t addr=r_[rn]+(word ? (l&255)*4 : 0);
        branched_=false;
        r_[15]=pc+8;
        exclusive_access(addr,size,load,status,rt,rd);
        if (!branched_) finish(next);
        return;
    }
    // ARMv7 application status register access, without privileged bits.
    if (h==0xf3ef && (l&0xf0ff)==0x8000 && rd!=15 && rd!=13) {
        r_[rd]=cpsr_&0xf80f0000u;
        finish(next);return;
    }
    if ((h&0xfff0)==0xf380 && (l&0xf3ff)==0x8000 && (l&0xc00) && rn!=13 && rn!=15) {
        const uint32_t mask=((l&2048)?0xf8000000u:0)|((l&1024)?0xf0000u:0);
        cpsr_=(cpsr_&~mask)|(r_[rn]&mask);
        finish(next);return;
    }
    if ((h&0xf800)==0xf000 && (l&0x8000)) {
        // NOP.W and barriers on the single-core, ordered memory model.
        if ((h==0xf3af && l==0x8000) ||
            (h==0xf3bf && l>=0x8f40 && l<=0x8f6f)) { finish(next); return; }
        unsigned s=(h>>10)&1,j1=(l>>13)&1,j2=(l>>11)&1;
        if ((l&0x5000)==0) {
            unsigned cond=(h>>6)&15;
            if (cond>=14) { invalid(); return; }
            unsigned off=(s<<20)|(j2<<19)|(j1<<18)|((h&63)<<12)|((l&2047)<<1);
            finish(cond_passes(cond)?pc+4+sign(off,21):next);
        } else {
            unsigned off=(s<<24)|((1^j1^s)<<23)|((1^j2^s)<<22)|((h&1023)<<12)|((l&2047)<<1);
            if (l&0x4000) r_[14]=next|1;
            if (l&0x1000) finish(pc+4+sign(off,25));
            else exchange(literal+sign(off,25));
        }
        return;
    }
    if ((h&0xfbf0)==0xf240 || (h&0xfbf0)==0xf2c0) {
        uint32_t val=(rn<<12)|imm12;
        r_[rd]=(h&128)? (r_[rd]&65535)|(val<<16) : val;
    } else if ((h&0xfbf0)==0xf200 || (h&0xfbf0)==0xf2a0) {
        r_[rd]=(rn==15?literal:r_[rn])+((h&128)?-imm12:imm12);
    } else if ((h&0xfa00)==0xf000 || (h&0xfe00)==0xea00) {
        // Modified constants and shifted register operands use the same ALU.
        bool co=c(), flags=h&16;
        unsigned op=(h>>5)&15;
        uint32_t a=reg(rn), b=0, z=0;
        if ((h&0xfe00)==0xea00) {
            unsigned type=(l>>4)&3;
            if (type==3 && !amount) {
                b=(r_[rm]>>1)|(uint32_t(co)<<31);
                co=r_[rm]&1;
            } else b=shift(r_[rm],type,amount||!type?amount:32,co);
        } else if (imm12<1024) {
            static constexpr uint32_t pattern[]={1,0x10001,0x1000100,0x1010101};
            b=(imm12&255)*pattern[imm12>>8];
        } else b=shift(128|(imm12&127),3,imm12>>7,co);
        switch(op) {
        case 0: z=a&b; break;
        case 1: z=a&~b; break;
        case 2: z=rn==15?b:a|b; break;
        case 3: z=rn==15?~b:a|~b; break;
        case 4: z=a^b; break;
        case 6: // PKHBT / PKHTB
            if ((h&0xfff0)!=0xeac0 || (l&0x8010) || rd==15) { invalid(); return; }
            z=(l&32) ? (a&0xffff0000u)|(b&65535) : (b&0xffff0000u)|(a&65535);
            break;
        case 8: z=add(a,b,false,flags); break;
        case 10: z=add(a,b,c(),flags); break;
        case 11: z=add(a,~b,c(),flags); break;
        case 13: z=add(a,~b,true,flags); break;
        case 14: z=add(b,~a,true,flags); break;
        default: invalid(); return;
        }
        if (flags && op<8) { set_nz(z); set_flag(PSR_C,co); }
        if (rd!=15) r_[rd]=z;
    } else if ((h&0xfe00)==0xf800) {
        unsigned width=(h>>5)&3;
        bool load=h&16, sx=h&256;
        if (width==3 || (sx && (!load||width==2))) { invalid(); return; }
        if (rt==15 && width<2 && load) { finish(next); return; } // prefetch hint
        uint32_t base=rn==15?literal:r_[rn], addr=base;
        int wb=-1;
        if (rn==15) addr+=(h&128)?(l&4095):-(l&4095);
        else if (h&128) addr+=l&4095;
        else if (l&2048) {
            base+=(l&512)?(l&255):-(l&255);
            if (l&1024) addr=base;
            if (l&256) wb=rn;
        } else addr+=r_[rm]<<((l>>4)&3);
        transfer(rt,addr,1u<<width,load,sx,wb,base); return;
    } else if ((h&0xfe40)==0xe800) {
        multiple(rn,l,h&16,h&256,h&32); return;
    } else if ((h&0xfe40)==0xe840 && (h&0x120)) {
        unsigned rt2=(l>>8)&15;
        uint32_t addr=rn==15?literal:r_[rn];
        uint32_t base=addr+((h&128)?4*(l&255):-4*(l&255));
        if (h&256) addr=base;
        Access ab=Access::Ok;
        if (h&16) {
            uint32_t a=mem_read32(addr,ab);
            if (ab==Access::Abort) { abort(); return; }
            uint32_t b=mem_read32(addr+4,ab);
            if (ab==Access::Ok) { r_[rt]=a; r_[rt2]=b; }
        } else {
            mem_write32(addr,r_[rt],ab);
            if (ab==Access::Ok) mem_write32(addr+4,r_[rt2],ab);
        }
        if (ab==Access::Abort) { abort(); return; }
        if (h&32) r_[rn]=base;
    } else if ((h&0xff50)==0xf300 && !(l&0x8020) && (!(h&32) || amount)) {
        // SSAT and USAT shift before applying saturation. Q stays set.
        if (rd==15 || rn==15) { invalid(); return; }
        const int64_t val=(h&32) ? (int32_t(r_[rn])>>amount) : int32_t(r_[rn]<<amount);
        const int64_t limit=int64_t(1)<<(l&31);
        const int64_t lower=(h&128)?0:-limit;
        const int64_t result=val<lower?lower:(val>=limit?limit-1:val);
        if (result!=val) cpsr_|=PSR_Q;
        r_[rd]=uint32_t(result);
    } else if ((h&0xff70)==0xf340 && !(l&0x20)) {
        // SBFX / UBFX
        unsigned bits=(l&31)+1;
        if (amount+bits>32) { invalid(); return; }
        uint32_t value=r_[rn]>>amount;
        r_[rd]=(h&128)?value&(~0u>>(32-bits)):sign(value,bits);
    } else if ((h&0xfff0)==0xf360 && !(l&0x20)) {
        // BFI / BFC
        unsigned high=l&31;
        if (high<amount) { invalid(); return; }
        uint32_t mask=(~0u>>(31-high)) & (~0u<<amount);
        r_[rd]=(r_[rd]&~mask)|((rn==15?0:r_[rn]<<amount)&mask);
    } else if ((h&0xfff0)==0xfb10 && !(l&0xf0)) {
        // SMULBB / SMLABB
        const int32_t product=int16_t(r_[rn])*int16_t(r_[rm]);
        const int64_t sum=int64_t(product)+(rt==15?0:int32_t(r_[rt]));
        if (sum!=int32_t(sum)) cpsr_|=1u<<27;
        r_[rd]=uint32_t(sum);
    } else if ((h&0xfff0)==0xfb50 && !(l&0xe0)) {
        // SMMUL / SMMLA with optional rounding
        const int64_t product=int64_t(int32_t(r_[rn]))*int32_t(r_[rm]);
        r_[rd]=uint32_t((uint64_t(product)+((l&16)?0x80000000ULL:0))>>32)+(rt==15?0:r_[rt]);
    } else if ((h&0xfff0)==0xfa30 && (l&0xf0c0)==0xf080) {
        unsigned n=8*((l>>4)&3);
        uint32_t v=(r_[rm]>>n)|(r_[rm]<<((32-n)&31));
        uint32_t a=rn==15?0:r_[rn];
        r_[rd]=((a+(v&255))&65535)|((a+(v&0xff0000))&0xffff0000);
    } else if ((((h&0xffd0)==0xfb80 || (h&0xffd0)==0xfbc0) && !(l&0xf0)) ||
               ((h&0xfff0)==0xfbe0 && (l&0xf0)==0x60)) {
        if(rt==rd || rt==15 || rd==15 || rn==15 || rm==15) { invalid(); return; }
        // SMULL / UMULL, SMLAL / UMLAL and UMAAL. Read all operands first.
        uint64_t product=(h&32)?uint64_t(r_[rn])*r_[rm]:
            uint64_t(int64_t(int32_t(r_[rn]))*int32_t(r_[rm]));
        if (l&0x60) product+=uint64_t(r_[rt])+r_[rd];
        else if (h&64) product+=(uint64_t(r_[rd])<<32)|r_[rt];
        r_[rt]=uint32_t(product);
        r_[rd]=uint32_t(product>>32);
    } else if ((h&0xffd0)==0xfb90 && (l&0xf0f0)==0xf0f0) {
        // SDIV / UDIV. Widen to avoid host overflow on INT_MIN / -1.
        uint32_t a=r_[rn], b=r_[rm];
        r_[rd]=!b?0:(h&32)?a/b:uint32_t(int64_t(int32_t(a))/int32_t(b));
    } else if ((h&0xfff0)==0xfb00 && !(l&0xe0)) {
        uint32_t product=r_[rn]*r_[rm], acc=rt==15?0:r_[rt];
        r_[rd]=(l&16)?acc-product:acc+product;
    } else if ((h&0xfff0)==0xfac0 && (l&0xf0f0)==0xf050) {
        // UQSUB8 does not affect Q or GE.
        uint32_t value=0;
        for (unsigned shift=0;shift<32;shift+=8) {
            unsigned a=(r_[rn]>>shift)&255,b=(r_[rm]>>shift)&255;
            if(a>b)value|=(a-b)<<shift;
        }
        r_[rd]=value;
    } else if ((h&0xfff0)==0xfa80 && (l&0xf0c0)==0xf080) {
        // QADD, QDADD, QSUB, QDSUB. Thumb swaps the double and subtract bits.
        if (rn==15 || rm==15 || rd==15) { invalid(); return; }
        op_saturating(((l&0x20)<<16)|((l&0x10)<<18)|(rn<<16)|(rd<<12)|rm);
    } else if ((h&0xfff0)==0xfa80 && (l&0xf0f0)==0xf040) {
        // Copyright (c) RISC OS Technologies 2026. All rights reserved.
        // SPDX-License-Identifier: CDDL-1.0
        uint32_t o=0,ge=0;
        for (unsigned i=0;i<4;i++){
            unsigned x=((r_[rn]>>(i*8))&255)+((r_[rm]>>(i*8))&255);
            ge|=(x>>8)<<(16+i);
            o|=(x&255)<<(i*8);
        }
        cpsr_=(cpsr_&~0xf0000u)|ge;
        r_[rd]=o;
    } else if ((h&0xfff0)==0xfaa0 && (l&0xf0f0)==0xf080) {
        uint32_t o=0;
        for (unsigned i=0;i<4;i++) o|=r_[cpsr_&(1u<<(16+i))?rn:rm]&(255u<<(8*i));
        r_[rd]=o;
    } else if ((h&0xff80)==0xfa00 && (l&0xf0c0)==0xf080 && !(h&32)) {
        unsigned n=8*((l>>4)&3);
        uint32_t b=r_[rm];
        b=(b>>n)|(b<<((32-n)&31));
        unsigned bits=(h&64)?8:16;
        b=(h&16)?b&((1u<<bits)-1):sign(b,bits);
        r_[rd]=b+(rn==15?0:r_[rn]);
    } else if ((h&0xfff0)==0xfa90 && (l&0xf0f0)==0xf080) {
        r_[rd]=__builtin_bswap32(r_[rm]);
    } else if ((h&0xfff0)==0xfa90 && (l&0xf0f0)==0xf090) {
        r_[rd]=((r_[rm]&0xff00ff)<<8)|((r_[rm]>>8)&0xff00ff);
    } else if ((h&0xff80)==0xfa00 && (l&0xf0f0)==0xf000) {
        bool co=c();
        r_[rd]=shift(r_[rn],(h>>5)&3,r_[rm]&255,co);
        if (h&16) { set_nz(r_[rd]); set_flag(PSR_C,co); }
    } else if ((h&0xfff0)==0xfa90 && (l&0xf0f0)==0xf0a0) {
        r_[rd]=__builtin_bitreverse32(r_[rm]);
    } else if ((h&0xfff0)==0xfab0 && (l&0xf0f0)==0xf080) {
        r_[rd]=r_[rm]?__builtin_clz(r_[rm]):32;
    } else if (((h&0xfc00)==0xec00) && ((l>>9)&7)==5 && h<0xf000) {
        // VFP shares the A32 encoding. Use the architectural abort LR.
        if (!(vfp.fpexc & (1u<<30))) { invalid(); return; }
        r_[15]=pc+8;
        branched_=false;
        uint32_t op=(uint32_t(h)<<16)|l;
        if (rn==15 && (h&0xff00)==0xed00) {
            // VLDR literal uses aligned Thumb PC. Select a temporary base.
            uint32_t saved=r_[0];
            r_[0]=literal;
            bool ok=vfp_opcode(*this,op&~0xf0000u);
            r_[0]=saved;
            if (!ok) { invalid(); return; }
        } else if (!vfp_opcode(*this,op)) { invalid(); return; }
        if (branched_) return;
    } else { invalid(); return; }
    finish(next);
}
