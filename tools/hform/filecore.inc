// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
// ARM32 HForm disc.c overlay. FileCore drive numbers are not BlockDevice IDs.
struct legacy_disc {
    struct hf_dev *dev;
    unsigned drive, scsi, raw, mapped_capacity;
    unsigned record[16], snapshot;
    unsigned char identity[1024];
};
static struct legacy_disc legacy[HF_MAX_DEVS];
static void read_disc(struct hf_dev *);

static struct legacy_disc *legacy_for(const struct hf_dev *dev)
{
    for (unsigned i=0; i<HF_MAX_DEVS; ++i)
        if (legacy[i].dev == dev) return &legacy[i];
    return NULL;
}

static unsigned be_word(const unsigned char *p)
{
    return ((unsigned)p[0]<<24) | ((unsigned)p[1]<<16) | (p[2]<<8) | p[3];
}

static int scsi_read_only(unsigned id, unsigned char *cmd, unsigned len,
                          void *buffer, unsigned bytes)
{
    unsigned left = bytes;
    return _swix(0x403c3, _INR(0,5)|_IN(8)|_OUT(4),
                 id | (1u<<24) | (1u<<27), len, cmd, buffer, bytes, 500, 0, &left)
           != NULL || left != 0;
}

static int raw_capacity(unsigned id, uint64_t *blocks, unsigned *ss)
{
    unsigned char cmd[16] = {0x25}, result[32] = {0};
    if (scsi_read_only(id, cmd, 10, result, 8)) return -1;
    uint64_t last = be_word(result);
    *ss = be_word(result+4);
    if (last == UINT32_MAX) {
        cmd[0]=0x9e; cmd[1]=0x10; cmd[13]=32;
        if (scsi_read_only(id, cmd, 16, result, 32)) return -1;
        last = ((uint64_t)be_word(result)<<32) | be_word(result+4);
        *ss = be_word(result+8);
    }
    *blocks = last+1;
    return 0;
}

static int legacy_read(struct legacy_disc *l, uint64_t at, unsigned n, void *buf)
{
    unsigned bytes = n*l->dev->ss;
    if (l->raw) {
        unsigned char cmd[16]={0};
        int wide = at+n-1 > UINT32_MAX;
        unsigned end = wide ? 9 : 5;
        cmd[0] = wide ? 0x88 : 0x28;
        for (unsigned i=end; i>=2; --i) {cmd[i]=at; at>>=8;}
        cmd[wide?12:7]=n>>8; cmd[wide?13:8]=n;
        return scsi_read_only(l->scsi,cmd,wide?16:10,buf,bytes);
    }
    uint64_t offset=at*l->dev->ss;
    unsigned addr[3]={l->drive,(unsigned)offset,(unsigned)(offset>>32)};
    unsigned left=bytes;
    return _swix(l->scsi==256 ? 0x40254 : 0x40994, _INR(1,5)|_OUT(4),
                 1,addr,buf,bytes,l->record,&left)!=NULL || left!=0;
}

// Only a whole drive or a single ordinary FAT primary on a raw SCSI
// device. No extended, hybrid, GPT, overlapping or additional entries.
static int legacy_layout(const struct hf_dev *d)
{
    if (d->table_error) return 0;
    if (d->t.scheme==PT_NONE) return 1;
    if (d->t.scheme!=PT_MBR || d->t.slots!=4 || d->t.hybrid) return 0;
    unsigned count=0;
    for (unsigned i=0;i<4;i++) {
        const struct pt_part *p=&d->t.p[i];
        if (!p->used) {
            if (d->t.mbr_rec[16*i+4]) return 0;
            continue;
        }
        if (!p->first || p->last<p->first || p->last>=d->lbas ||
            (p->mbr_active!=0 && p->mbr_active!=128)) return 0;
        switch (p->mbr_type) {
        case 1: case 4: case 6: case 11: case 12: case 14: break;
        default: return 0;
        }
        ++count;
    }
    return count==1;
}

// SCSIFS may already own this target. SCSI_Initialise 2 reports capacity
// without a raw SCSI_Op claim. Keep reads and writes on the mapped drive.
static int capacity_matches(const unsigned *info,uint64_t blocks,unsigned ss)
{
    return !(info[0]&255) && info[2] && info[2]!=UINT32_MAX &&
           (uint64_t)info[2]+1==blocks && info[3]==ss;
}

static void legacy_add(unsigned drive, unsigned id, const unsigned *info)
{
    if (hf_count>=HF_MAX_DEVS || drive>7) return;
    const int adfs=id==256;
    if (!adfs) {
        for (int i=0;i<hf_count;i++) {
            struct hf_dev *found=hf_devs[i];
            if (found->scsi_id==(int)id) {
                snprintf(found->name,sizeof found->name,"%sSCSI::%u",
                    found->connection==BlockDevice_ConnectionType_USB?"USB ":"",drive);
                return;
            }
        }
    }
    struct legacy_disc *l=&legacy[hf_count];
    char spec[3]={':',(char)('0'+drive),0};
    unsigned ss=0;
    uint64_t blocks=0;
    memset(l,0,sizeof *l);
    // An unformatted removable medium can receive FileCore's default floppy
    // geometry. Ask the SCSI target for its actual physical capacity first.
    if (!adfs && !raw_capacity(id,&blocks,&ss)) {
        l->raw=1;
    } else if (_swix(adfs?0x40245:0x40985,_INR(0,1),spec,l->record)==NULL) {
        unsigned shift=l->record[0]&255;
        if (shift<9 || shift>12) return;
        ss=1u<<shift;
        uint64_t size=((uint64_t)l->record[9]<<32)|l->record[4];
        if (size%ss) return;
        blocks=size/ss;
        if (!adfs && capacity_matches(info,blocks,ss)) l->mapped_capacity=1;
    } else return;
    if (ss<512 || ss>4096 || (ss&(ss-1)) || !blocks || blocks>UINT64_MAX/ss)
        return;
    struct hf_dev *d=calloc(1,sizeof *d);
    if (!d) return;
    l->dev=d; l->drive=drive; l->scsi=id;
    d->id=0xf1000000u+(adfs?256+drive:id);
    d->scsi_id=adfs?-1:(int)id;
    d->ss=ss; d->lbas=blocks; d->read_only=1;
    d->interface=adfs?BlockDevice_InterfaceType_IDE:BlockDevice_InterfaceType_SCSI;
    d->health=HF_HEALTH_NONE;
    snprintf(d->name,sizeof d->name,"%s::%u",adfs?"ADFS":"SCSI",drive);
    snprintf(d->model,sizeof d->model,"%s",adfs?"ADFS FileCore":"SCSIFS / USB");
    read_disc(d);
    if (ss==512 && blocks>7 && legacy_layout(d) && (l->raw || l->mapped_capacity || d->t.scheme==PT_NONE))
        l->snapshot=!legacy_read(l,0,1,l->identity) &&
                    !legacy_read(l,6,1,l->identity+512);
    hf_devs[hf_count++]=d;
}

static void scan_legacy(void)
{
    unsigned fixed=0;
    if (!_swix(0x40242,_OUT(2),&fixed))
        for (unsigned i=0;i<fixed && i<4;i++) legacy_add(4+i,256,NULL);
    unsigned removable=0;
    if (_swix(0x40982,_OUTR(1,2),&removable,&fixed) || (!removable && !fixed)) return;
    // Ask SCSIFS which drive belongs to this bus/target/LUN. Never guess
    // identity from a label, capacity or order of enumeration.
    for (unsigned target=0;target<32;target++) {
        for (unsigned id=target;id<256;id+=32) {
            unsigned inquiry[32]={0x7f},drive=~0u;
            if (_swix(0x403c1,_INR(0,2),2,id,inquiry)) {
                if (id==target) break;
                continue;
            }
            if ((inquiry[0]&255)!=0) continue;
            if (!_swix(SCSIFS_Partitions_SWI,_INR(0,2)|_OUT(2),1,id,0,&drive)
                && drive<8) legacy_add(drive,id,inquiry);
        }
    }
}
