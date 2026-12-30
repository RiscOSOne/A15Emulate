// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
// IMG1 is a fixed 16-word guest packet. Never expose guest RAM to Metal.
static bool codec_request(ARM &cpu,Machine &mc,uint32_t *r)
{
    const char *disable=std::getenv("CoreV5TE_CODEC_DISABLE");
    if(disable && std::atoi(disable))return false;
    auto read=[&](uint64_t va,void *data,unsigned bytes) {
        if(va+bytes>0x100000000ull)return false;
        auto *p=static_cast<uint8_t *>(data);
        while(bytes) {
            uint32_t pa,n=std::min(bytes,1024u-(uint32_t(va)&1023u));
            if(!cpu.try_user_phys(uint32_t(va),false,pa) ||
               mc.jit_direct_ram(pa&~3u,false)!=Bus::DirectRam::Slice)return false;
            auto *src=mc.host_ptr(pa);
            if(!src)return false;
            memcpy(p,src,n);
            va+=n; p+=n; bytes-=n;
        }
        return true;
    };
    if(!read(cpu.reg(1),r,64))return false;
    CodecParams p{r[0],r[1],r[2],1,0,0};
    if(!p.w || p.w>8192 || !p.h || p.h>32 || p.mode<1 || p.mode>4)return false;
    static thread_local uint8_t input[codec_capacity],output[codec_capacity];
    unsigned bytes=p.w*p.h*4;
    if(p.mode==1) {
        p.c=r[5];
        if(!p.c || p.c>4)return false;
        bytes=(p.w*p.c+1)*p.h;
        if(!read(r[3],input,bytes) || !read(r[4],input+bytes,p.w*p.c))return false;
    } else if(p.mode==2) {
        p.prior=r[9]; p.more=r[10];
        if(p.prior>1 || p.more>1 || (p.more && p.h%2))return false;
        bytes=p.w*(p.h+p.prior-p.more)*4;
        unsigned offset=0;
        for(unsigned k=0;k<3;++k) {
            const unsigned w=k ? (p.w+1)/2 : p.w;
            const unsigned h=k ? (p.h+1)/2 : p.h-p.more;
            const unsigned stride=k ? r[8] : r[7];
            if(stride<w)return false;
            if(p.prior) {
                if(!read(r[11+k],input+offset,w))return false;
                offset+=w;
            }
            for(unsigned y=0;y<h;++y) {
                if(!read(r[4+k]+uint64_t(y)*stride,input+offset,w))return false;
                offset+=w;
            }
        }
    } else if(!read(r[4],input,bytes))return false;

    // Validate every output slice before committing any decoded pixels.
    struct Span { uint8_t *dst; uint32_t pa,n; };
    Span spans[codec_capacity/1024+1];
    uint32_t va=r[3],used=0;
    if(uint64_t(va)+bytes>0x100000000ull)return false;
    for(unsigned left=bytes;left;) {
        uint32_t pa,n=std::min(left,1024u-(va&1023u));
        if(!cpu.try_user_phys(va,true,pa) ||
           mc.jit_direct_ram(pa&~3u,true)!=Bus::DirectRam::Slice)return false;
        auto *dst=mc.host_ptr_mut(pa);
        if(!dst)return false;
        spans[used++]={dst,pa,n};
        va+=n; left-=n;
    }
    if(!codec_gpu(p,input,output))return false;
    unsigned offset=0;
    for(unsigned i=0;i<used;++i) {
        auto &s=spans[i];
        memcpy(s.dst,output+offset,s.n);
        cpu.bus().jit_note_write_range(s.pa,s.n);
        offset+=s.n;
    }
    cpu.jit_forget_words();
    return true;
}
