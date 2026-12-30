// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
#include <assert.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#define PT_NONE 0
#define PT_MBR 1
struct pt_part {int used; uint64_t first,last; unsigned char mbr_type,mbr_active;};
#define HF_MAX_DEVS 16
#define BlockDevice_ConnectionType_USB 3
#define BlockDevice_InterfaceType_IDE 1
#define BlockDevice_InterfaceType_SCSI 2
#define HF_HEALTH_NONE 0
#define SCSIFS_Partitions_SWI 0x40995
#define _INR(a,b) (b)
#define _OUTR(a,b) 0
#define _IN(a) 0
#define _OUT(a) 0
struct hf_dev {
    struct {int scheme,hybrid,slots; unsigned char mbr_rec[64];struct pt_part p[4];} t; int table_error; int scsi_id, interface, connection, health, read_only;
    struct {int kind;} whole; int boot; unsigned id, ss;
    uint64_t lbas;
    char name[24],model[64];
};
static int hf_count;
static struct hf_dev *hf_devs[HF_MAX_DEVS];
#define OS_ReadVarVal 35
#define OS_CLI 5
#define FS_ERROR 19
typedef struct {int number; char errmess[80];} _kernel_oserror;
static _kernel_oserror fail={1,"failed"};
static unsigned legacy_record[16]={ [0]=9,[4]=1992294400 };
static int writes,bad,short_io,boot,locked,capacity_change,offset;
static unsigned char media[512];
#ifdef REAL_LAYOUT
static unsigned char *disk;
static unsigned reads;
#endif
static _kernel_oserror *_swix(int swi,int mask,...)
{
    va_list a;
    va_start(a,mask);
    int result=0;
    switch(swi) {
    case OS_ReadVarVal: {
        (void)va_arg(a,char *);
        char *buf=va_arg(a,char *);
        strcpy(buf,boot?"ADFS::4.$.!Boot":"HostFS3:$.!Boot");
        for(int i=0;i<3;i++)(void)va_arg(a,int);
        *va_arg(a,unsigned *)=strlen(buf);break;
    }
    case OS_CLI:
        assert(!strcmp(va_arg(a,char *),"-ADFS-%Dismount :4"));
        result=locked;break;
    case 0x403c1: {
        assert(va_arg(a,int)==2 && va_arg(a,unsigned)==0);
        unsigned *info=va_arg(a,unsigned *);
        info[0]=0; info[2]=3891199+capacity_change; info[3]=512;
        break;
    }
    case SCSIFS_Partitions_SWI: {
        int reason=va_arg(a,int);
        assert(va_arg(a,unsigned)==0);
        if(reason==1) {
            assert(!va_arg(a,int)); *va_arg(a,unsigned *)=0;
        } else {
            assert(reason==2);
            *va_arg(a,unsigned *)=0; *va_arg(a,unsigned *)=offset;
        }
        break;
    }
    case 0x40242: *va_arg(a,unsigned *)=2; break;
    case 0x40985: {
        assert(!strcmp(va_arg(a,char *),":0"));
        memcpy(va_arg(a,unsigned *),legacy_record,40);break;
    }
    case 0x40245: {
        const char *name=va_arg(a,char *);
        unsigned *r=va_arg(a,unsigned *);
        r[0]=9; r[9]=2;
        if (strcmp(name,":4")) result=1;
        break;
    }
    case 0x40254: {
        int op=va_arg(a,int);assert(op==1||op==2);
        unsigned *addr=va_arg(a,unsigned *);
        assert(addr[0]==4 && ((addr[1]==512 && addr[2]==1) || (addr[2]==0 && (addr[1]==0 || addr[1]==3072))));
        void *data=va_arg(a,void *);
        if(op==2){assert(mask==6 && addr[2]==1); writes++; memcpy(media,data,512);}
        else if(addr[2]){memcpy(data,media,512);if(bad)((unsigned char*)data)[0]^=1;}
        else memset(data,0,512);
        assert(va_arg(a,unsigned)==512);
        (void)va_arg(a,unsigned *);
        if(mask==6)assert(va_arg(a,int)==0);
        *va_arg(a,unsigned *)=short_io;
        break;
    }
#ifdef REAL_LAYOUT
    case 0x40994: {
        int op=va_arg(a,int);
        unsigned *addr=va_arg(a,unsigned *);
        void *buf=va_arg(a,void *);
        unsigned n=va_arg(a,unsigned);
        (void)va_arg(a,unsigned *);
        assert(!va_arg(a,int));
        assert(!addr[0] && !addr[2] && n<=16384 && addr[1]<=1992294400-n);
        if(op==2){ writes++;memcpy(disk+addr[1],buf,n); }
        else {assert(op==1);reads++;memcpy(buf,disk+addr[1],n);if(bad)((unsigned char*)buf)[n-1]^=1;}
        *va_arg(a,unsigned *)=short_io;
        break;
    }
#endif
    case 0x40982: result=1; break;
    default: abort();
    }
    va_end(a);
    return result?&fail:NULL;
}
#include "filecore.inc"
static void read_disc(struct hf_dev *d) {
    unsigned char data[512];
    assert(!legacy_read(legacy_for(d),8388609,1,data));
}
#include "fcformat.h"
static unsigned char hf_scratch[65536];
static unsigned hf_random(void){return 5;}
#ifndef REAL_LAYOUT
int fcf_shape(uint64_t n,struct fcf_shape *s){return n!=16777216 && n!=3891200;}
int fcf_format(uint64_t n,const char *name,uint32_t id,int whole,fcf_io io,void *ctx,
    uint8_t *scratch,uint32_t size,struct fcf_shape *out,const char **why){
    assert(whole && size==65536);
    memset(scratch,42,512);
    assert(io(ctx,n*512,scratch,512,1));
    assert(io(ctx,1,scratch,512,1));
    return io(ctx,0x100000200ull,scratch,512,1);
}
#include "format.inc"
int main(void) {
    scan_legacy();
    assert(hf_count==1 && !strcmp(hf_devs[0]->name,"ADFS::4"));
    assert(hf_devs[0]->lbas==16777216 && hf_devs[0]->read_only);
    struct hf_dev *d=hf_devs[0];
    boot=1; assert(hf_native_format(d,"Test")); boot=0;
    locked=1; assert(hf_native_format(d,"Test")); locked=0;
    short_io=1; assert(hf_native_format(d,"Test")); short_io=0;
    d->t.scheme=PT_MBR; d->t.slots=4;
    assert(!legacy_layout(d));
    d->t.p[0]=(struct pt_part){1,2048,100000,12,0};
    assert(legacy_layout(d) && hf_native_format(d,"Test"));
    d->t.p[1]=d->t.p[0];assert(!legacy_layout(d));d->t.p[1].used=0;
    d->t.p[0].last=d->lbas;assert(!legacy_layout(d));d->t.p[0].last=100000;
    d->t.p[0].mbr_type=238;assert(!legacy_layout(d));
    d->t.p[0].mbr_type=5;assert(!legacy_layout(d));
    d->t.scheme=0; puts("PASS FAT primary and refusal of additional, out-of-bounds, protective and extended entries");
    legacy_for(d)->identity[5]=1; assert(hf_native_format(d,"Test"));
    legacy_for(d)->identity[5]=0; assert(!writes);
    bad=1; assert(hf_native_format(d,"Test") && writes==1); bad=0;
    assert(!hf_native_format(d,"Test") && writes==2);
    puts("PASS simulated ADFS write and verify, boot/dismount/short/table/media/compare guards");
    // Mounted 2 GB FAT16 UDisk. Raw SCSI unavailable, FileCore mapped at zero.
    struct legacy_disc *l=legacy_for(d);
    l->drive=l->scsi=l->raw=0;
    memcpy(l->record,legacy_record,sizeof legacy_record);
    d->lbas=3891200; d->t.scheme=PT_MBR;
    d->t.p[0]=(struct pt_part){1,64,3891199,6,0};
    unsigned info[4]={0,0,3891199,512};
    assert(hf_native_check(d));
    l->mapped_capacity=capacity_matches(info,d->lbas,d->ss);
    assert(l->mapped_capacity && !hf_native_check(d));
    offset=64; assert(hf_native_check(d)); offset=0;
    assert(!capacity_matches(info,d->lbas-1,d->ss));
    assert(!capacity_matches(info,d->lbas,4096));
    capacity_change=1;
    assert(hf_native_format(d,"Test") && writes==2);
    puts("PASS mapped UDisk 3891200 x 512 FAT16 LBA64, shifted mapping and capacity change refused");
    free(hf_devs[0]);
    puts("PASS ADFS 8 GiB, DiscOp64 beyond 4 GiB and absent drive");
}

#else
#include "format.inc"
#include <sys/mman.h>
int main(void) {
    (void)read_disc;
    scan_legacy();
    struct hf_dev *d=hf_devs[0];
    struct legacy_disc *l=legacy_for(d);
    l->scsi=l->drive=0;
    static struct format_session f;
    f.l=l;
    unsigned char *ref=NULL;
    for(int pass=0; pass<2; pass++) {
        d->lbas=3891200;
        disk=mmap(NULL,1992294400,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON,-1,0);
        assert(disk!=MAP_FAILED);
        reads=writes=0;
        const char *why=NULL;
        assert(!fcf_format(d->lbas,"Test",5,1,pass?format_io:verified_io,&f,
                           hf_scratch,65536,NULL,&why));
        assert(!flush_maps(&f));
        printf("2GB layout batch=%d writes=%d reads=%u\n",pass,writes,reads);
        if(!pass) ref=disk;
        else {
            assert(writes<100 && reads==writes+1);
            for(size_t i=0;i<1992294400;i+=4096)
                assert(!memcmp(ref+i,disk+i,4096));
            munmap(ref,1992294400);
        }
    }
    bad=1;
    assert(!format_io(&f,8192,hf_scratch,512,1));
    assert(flush_maps(&f));
    munmap(disk,1992294400);
    free(d);
    puts("PASS full disc bytes and final-sector corruption refusal");
}
#endif
