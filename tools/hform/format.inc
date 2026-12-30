// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
// Only this private format callback may issue native writes. General
// partition management, command line and queue paths remain read-only.
#include "fcformat.h"
struct format_session {
    struct legacy_disc *l;
    unsigned rec[16];
    unsigned char compare[16384];
    struct map_run {
        uint64_t start;
        unsigned used;
        unsigned char data[16384];
    } run[2];
    char error[144];
};

int hf_native(const struct hf_dev *d) { return legacy_for(d)!=NULL; }

static int mapped_drive(struct legacy_disc *l)
{
    if (l->scsi==256) return l->drive>=4 && l->drive<=7;
    unsigned drive=~0u, id=~0u, base=~0u;
    return !_swix(SCSIFS_Partitions_SWI,_INR(0,2)|_OUT(2),1,l->scsi,0,&drive)
        && drive==l->drive
        && !_swix(SCSIFS_Partitions_SWI,_INR(0,1)|_OUTR(1,2),2,drive,&id,&base)
        && id==l->scsi && base==0;
}

static int native_sector(struct format_session *f, uint64_t offset, void *p,
                         unsigned n, int write)
{
    struct legacy_disc *l=f->l;
    unsigned addr[3]={l->drive,(unsigned)offset,(unsigned)(offset>>32)}, left=n;
    if (!mapped_drive(l)) {
        snprintf(f->error,sizeof f->error,"Drive mapping changed. Rescan first.");
        return -1;
    }
    _kernel_oserror *e=_swix(l->scsi==256?0x40254:0x40994,
        _INR(1,6)|_OUT(4),write?2:1,addr,p,n,f->rec,0,&left);
    if (!e && !left) return 0;
    snprintf(f->error,sizeof f->error,"%s: %.110s",write?"Write failed":"Read failed",
             e?e->errmess:"Short transfer");
    return -1;
}

static int verified_io(void *ctx,uint64_t at,void *buf,uint32_t bytes,int write)
{
    struct format_session *f=ctx;
    uint64_t limit=f->l->dev->lbas*512;
    if (at>limit || bytes>limit-at || ((at|bytes)&511)) return -1;
    unsigned char *p=buf;
    while (bytes) {
        unsigned n=bytes>sizeof f->compare?sizeof f->compare:bytes;
        if (native_sector(f,at,p,n,write)) return -1;
        if (write) {
            if (native_sector(f,at,f->compare,n,0)) return -1;
            if (memcmp(f->compare,p,n)) {
                snprintf(f->error,sizeof f->error,"Written sectors did not verify");
                return -1;
            }
        }
        at+=n; p+=n; bytes-=n;
    }
    return 0;
}

// FileCore alternates one sector at a time between two consecutive maps.
// Group only the SCSI map writes. Never defer a read or a boot/root write.
static int flush_maps(struct format_session *f)
{
    for (unsigned i=0;i<2;i++) {
        struct map_run *r=&f->run[i];
        if (r->used && verified_io(f,r->start,r->data,r->used,1)) return -1;
        r->used=0;
    }
    return 0;
}

static int format_io(void *ctx,uint64_t at,void *buf,uint32_t bytes,int write)
{
    struct format_session *f=ctx;
    if (write && bytes==512 && f->l->scsi!=256 && at>=4096 &&
        !(at&511) && at/512 < f->l->dev->lbas) {
        struct map_run *dest=NULL;
        for (unsigned i=0;i<2;i++) {
            struct map_run *r=&f->run[i];
            if (!r->used) { if (!dest) dest=r; continue; }
            if (at>=r->start && at<r->start+r->used) { dest=NULL; break; }
            if (at==r->start+r->used && r->used<sizeof r->data) dest=r;
        }
        if (!dest) {
            if (flush_maps(f)) return -1;
            dest=&f->run[0];
        }
        if (!dest->used) dest->start=at;
        memcpy(dest->data+dest->used,buf,bytes);
        dest->used+=bytes;
        if (f->run[0].used==sizeof dest->data && f->run[1].used==sizeof dest->data)
            return flush_maps(f);
        return 0;
    }
    if (flush_maps(f)) return -1;
    return verified_io(ctx,at,buf,bytes,write);
}

static int boot_conflict(struct legacy_disc *l)
{
    char boot[256];
    unsigned n=0;
    if (_swix(OS_ReadVarVal,_INR(0,4)|_OUT(2),"Boot$Dir",boot,255,0,0,&n)
        || n<5 || n>255) return 1;
    boot[n]=0;
    char *colon=strchr(boot,':');
    if (!colon || (colon[1]!=':' && colon[1]!='$')) return 1;
    *colon=0;
    for (char *s=boot;*s;s++) if (*s>='a' && *s<='z') *s-='a'-'A';
    return !strcmp(boot,l->scsi==256?"ADFS":"SCSI") ||
           !strcmp(boot,"USB") || !strcmp(boot,"SCSIFS");
}

const char *hf_native_check(struct hf_dev *d)
{
    struct legacy_disc *l=legacy_for(d);
    struct fcf_shape shape;
    if (!l || d->boot || boot_conflict(l))
        return "Cannot exclude the boot drive.";
    if (!legacy_layout(d) || d->whole.kind==FS_ERROR)
        return "Use an unpartitioned drive or one primary FAT partition on a whole SCSI drive.";
    if (d->t.scheme!=PT_NONE && !l->raw && !l->mapped_capacity)
        return "Cannot verify the physical capacity of this partitioned disc.";
    if (d->ss!=512 || d->lbas>FCF_MAX_SECTORS || fcf_shape(d->lbas,&shape))
        return "FileCore needs 512-byte sectors and a supported size up to 256 GiB.";
    if (!mapped_drive(l)) return "Cannot confirm a whole drive at offset zero.";
    if (l->raw) {
        // MODE SENSE(6) header, no block descriptors. Some USB targets
        // reject this optional command. Never retry a failed write.
        unsigned char cmd[6]={0x1a,8,0x3f,0,4,0}, hdr[4]={0};
        if (!scsi_read_only(l->scsi,cmd,6,hdr,4) && hdr[0]>=3 && (hdr[2]&128))
            return "The SCSI device reports write protection.";
    }
    if (!l->snapshot) return "Could not identify this medium. Rescan first.";
    return NULL;
}

const char *hf_native_format(struct hf_dev *d,const char *name)
{
    static struct format_session f;
    const char *why=hf_native_check(d);
    if (why) return why;
    memset(&f,0,sizeof f);
    struct legacy_disc *l=f.l=legacy_for(d);
    if (!name || !*name || strlen(name)>10) return "Enter a name of 1 to 10 characters.";
    for (const char *s=name;*s;s++)
        if (!((*s>='0' && *s<='9') || (*s>='a' && *s<='z') ||
              (*s>='A' && *s<='Z') || *s=='_' || *s=='-'))
            return "Use letters, numbers, hyphen and underscore only.";
    if (l->raw) {
        uint64_t blocks; unsigned ss;
        if (raw_capacity(l->scsi,&blocks,&ss) || blocks!=d->lbas || ss!=512)
            return "The medium changed. Rescan first.";
        struct fcf_shape shape;
        if (fcf_shape(blocks,&shape)) return "Invalid geometry.";
        f.rec[0]=9|(shape.spt<<8)|(shape.heads<<16);
        f.rec[2]=1;
        f.rec[4]=(unsigned)(blocks<<9);
        f.rec[9]=(unsigned)(blocks>>23);
    } else {
        char spec[3]={':','0'+l->drive,0};
        if (_swix(l->scsi==256?0x40245:0x40985,_INR(0,1),spec,f.rec) ||
            memcmp(l->record,f.rec,40)) return "The drive record changed. Rescan first.";
    }
    if (l->mapped_capacity) {
        unsigned info[32]={0};
        if (_swix(0x403c1,_INR(0,2),2,l->scsi,info) ||
            !capacity_matches(info,d->lbas,d->ss))
            return "SCSI capacity changed. Rescan first.";
    }
    char cmd[40];
    snprintf(cmd,sizeof cmd,"-%s-%%Dismount :%u",l->scsi==256?"ADFS":"SCSI",l->drive);
    _kernel_oserror *e=_swix(OS_CLI,_IN(0),cmd);
    if (e) {
        snprintf(f.error,sizeof f.error,"Cannot dismount: %.110s",e->errmess);
        return f.error;
    }
    // No Wimp polling or event dispatch between dismount and final readback.
    if (native_sector(&f,0,f.compare,512,0) ||
        native_sector(&f,3072,f.compare+512,512,0)) return f.error;
    if (memcmp(l->identity,f.compare,1024)) return "Medium changed since scan. Nothing written.";
    int rc=fcf_format(d->lbas,name,(unsigned)hf_random()&65535,1,format_io,&f,
                       hf_scratch,65536,NULL,&why);
    if (!rc && flush_maps(&f)) rc=-1;
    e=_swix(OS_CLI,_IN(0),cmd);
    if (rc) return f.error[0]?f.error:why?why:"FileCore layout failed.";
    if (e) return "Layout written and verified, but the final dismount failed.";
    return NULL;
}
