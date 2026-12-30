// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
#include <assert.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#define HF_MAX_DEVS 16
#define BlockDevice_ConnectionType_USB 3
#define BlockDevice_InterfaceType_IDE 1
#define BlockDevice_InterfaceType_SCSI 2
#define HF_HEALTH_NONE 0
#define SCSIFS_Partitions_SWI 0x40995
#define _INR(a,b) 0
#define _OUTR(a,b) 0
#define _IN(a) 0
#define _OUT(a) 0
struct hf_dev {
    int scsi_id, interface, connection, health, read_only;
    unsigned id, ss;
    uint64_t lbas;
    char name[24],model[64];
};
static int hf_count;
static struct hf_dev *hf_devs[HF_MAX_DEVS];
static int _swix(int swi,int mask,...)
{
    va_list a;
    va_start(a,mask);
    int result=0;
    switch(swi) {
    case 0x40242: *va_arg(a,unsigned *)=2; break;
    case 0x40245: {
        const char *name=va_arg(a,char *);
        unsigned *r=va_arg(a,unsigned *);
        r[0]=9; r[9]=2;
        if (strcmp(name,":4")) result=1;
        break;
    }
    case 0x40254: {
        assert(va_arg(a,int)==1);
        unsigned *addr=va_arg(a,unsigned *);
        assert(addr[0]==4 && addr[1]==512 && addr[2]==1);
        (void)va_arg(a,void *);
        assert(va_arg(a,unsigned)==512);
        (void)va_arg(a,unsigned *);
        *va_arg(a,unsigned *)=0;
        break;
    }
    case 0x40982: result=1; break;
    default: abort();
    }
    va_end(a);
    return result;
}
#include "filecore.inc"
static void read_disc(struct hf_dev *d) {
    unsigned char data[512];
    assert(!legacy_read(legacy_for(d),8388609,1,data));
}
int main(void) {
    scan_legacy();
    assert(hf_count==1 && !strcmp(hf_devs[0]->name,"ADFS::4"));
    assert(hf_devs[0]->lbas==16777216 && hf_devs[0]->read_only);
    free(hf_devs[0]);
    puts("PASS ADFS 8 GiB, DiscOp64 beyond 4 GiB and absent drive");
}
