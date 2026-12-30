// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
// A15 virtual root hub. USBDriver 1.33 controller ABI (API 80).
typedef unsigned U;
typedef unsigned char B;
typedef unsigned short H;
typedef struct Bus Bus;
typedef struct {Bus *bus; U pad; B address,config,depth,speed; U reserved[3]; B *port;} Device;
typedef struct {U iface; Device *dev; B **endpoint; U reserved[7]; B repeat; B pad[3]; U interval; U *methods;} Pipe;
typedef struct {Pipe *pipe; U arg; B *buffer; U len,actual; H flags,pad; U timeout,status,cb; B done,busy,align[2],type,request; H value,index,size; U frames,count; Device *dev; B *dma; U reserved[32];} Transfer;
typedef struct {U handle,speed,config,status,changes;} Port;
struct Bus {
    U header[11],priv,*methods,pipeSize,root,devices[128],state,ctl,stats[4],intr,events,callbacks,revision;
    U spare[32],ops[11],pipes[6],registered,queued,running;
    Port ports[8];
    Transfer *volatile interrupt[32],*volatile bulk[32];
    U cursor;
};
extern void *memory(U);
extern void release(void*);
extern __attribute__((visibility("hidden"))) void timer(void),callback(void);
extern U regbus(Bus*,U),queue(Transfer*);
extern void unreg(U),complete(Transfer*),repeat(U,void*,Bus*),cancel(void*,Bus*),later(void*,Bus*),unlater(void*,Bus*);
extern int host(U*);
_Static_assert(__builtin_offsetof(Bus,revision)==608,"USBDriver bus");
_Static_assert(__builtin_offsetof(Pipe,methods)==48,"USBDriver pipe");
_Static_assert(__builtin_offsetof(Transfer,type)==40,"USBDriver request");
_Static_assert(__builtin_offsetof(Transfer,dma)==60,"USBDriver DMA");
static void *claim(U n){
    B *p=memory(n);
    if(p)for(U i=0;i<n;i++)p[i]=0;
    return p;
}
static int call(U op,U id,U ep,U dst,U len,U arg,U ms){
    U a[]={op,0,id,ep,dst,len,arg,ms};
    return host(a);
}
#ifdef TRACE
#define debug(a,b,c,d) call(99,a,(U)(b),(U)(c),(U)(d),0,0)
#else
#define debug(a,b,c,d) ((void)0)
#endif
static U allocbuf(Bus*b,B**out,U n){*out=memory(n);return *out?0:5;}
static void freebuf(Bus*b,B**out){debug(8,out,*out,0);if(*out)release(*out);*out=0;debug(9,0,0,0);}
static void *allocx(Bus*b){return claim(sizeof(Transfer));}
static void freex(Bus*b,void*x){release(x);}
static void noop(void*x){debug(10,x,0,0);}
static U openpipe(Pipe *p){
    debug(1,p,p->dev,p->dev->bus);
    p->methods=p->dev->bus->pipes;return 0;
}
static int copy(Transfer*x,const B*data,U n){
    if(n>x->len)n=x->len;
    for(U i=0;i<n;i++)x->dma[i]=data[i];
    return n;
}
static int hub(Bus*b,Transfer*x){
    static const B dev[]={18,1,0,2,9,0,1,64,0,0,0,0,0,1,0,0,0,1};
    static const B config[]={9,2,25,0,1,1,0,192,0,9,4,0,0,1,9,0,0,0,7,5,129,3,1,0,12};
    static const B hubdesc[]={9,41,7,9,0,1,0,0,255};
    U p=x->index,v=x->value;
    switch((x->request<<8)|x->type){
    case 0x680:
        if(v==256)return copy(x,dev,sizeof dev);
        if(v==512)return copy(x,config,sizeof config);
        break;
    case 0x6a0:return copy(x,hubdesc,sizeof hubdesc);
    case 0x500:case 0x900:case 0xb01:case 0x102:return 0;
    case 0x880:case 0x80:return copy(x,(B[]){1,0},2);
    case 0xa0:return copy(x,(B[]){0,0,0,0},4);
    case 0xa3:case 0x323:case 0x123:{
        if(!p||p>7)return -9;
        Port*t=b->ports+p;
        if(!x->request){
            U w=t->status|(t->changes<<16);
            return copy(x,(B*)&w,4);
        }
        if(v>=32)return -9;
        if(x->request==1){
            if(v>=16)t->changes&=~(1u<<(v-16));
            else t->status&=~(1u<<v);
        }else if(v==4){if(t->handle)t->status|=2;t->changes|=16;}
        else if(v==8||v==2)t->status|=1u<<v;
        return 0;
    }}
    return -9;
}
static Port *port(Device*d){
    U p=d->port?d->port[6]:0;
    return p&&p<=7?d->bus->ports+p:0;
}
static int transfer(Transfer*x){
    Device*d=x->pipe->dev;
    if(!d->depth)return hub(d->bus,x);
    Port*t=port(d);
    if(!t||!t->handle)return -4;
    U ep=(*x->pipe->endpoint)[2],ms=x->timeout?x->timeout:500;
    if(ep && ((*x->pipe->endpoint)[3]&3)==1)return -9;
    if(ep)return call(2,t->handle,ep,(U)x->dma,x->len,0,(( *x->pipe->endpoint)[3]&3)==3?1:ms);
    U req=x->type|(x->request<<8);
    if(req==0x500)return 0;
    if(req==0x900)return x->value==t->config?0:-9;
    if(req==0xb01)return x->value?-9:0;
    if(req==0x102&&!x->value)return call(5,t->handle,x->index,0,0,0,0);
    return call(1,t->handle,req,(U)x->dma,x->len,x->value|(U)x->index<<16,ms);
}
static void finish(Transfer*x,int n){
    x->actual=n<0?0:n;
    x->status=n==-9?17:n==-7?15:n<0?13:0;
    debug(5,x,x->dma,x->actual);complete(x);debug(6,x,0,0);
}
// The ticker can run while a client submits or cancels a transfer.
static U lock_irq(void){
    U flags;
    __asm__ volatile("mrs %0,cpsr\n\tcpsid i":"=r"(flags)::"memory");
    return flags;
}
static void restore_irq(U flags){
    if(!(flags&128))__asm__ volatile("cpsie i":::"memory");
}
static U start(Transfer*x){
    Bus*b=x->pipe->dev->bus;
    debug(2,x->type|(x->request<<8),x->value,x->len);
    debug(7,x->pipe->endpoint, *x->pipe->endpoint,x->pipe->dev->depth);
    // An asynchronous client may free its transfer on completion. Always
    // remove queued work before calling complete().
    U kind=(*x->pipe->endpoint)[3]&3; debug(11,kind,x->flags,x);
    if(kind==3 || !(x->flags&2)){
        Transfer *volatile *slots=kind==2?b->bulk:b->interrupt;
        U flags=lock_irq();
        for(U i=0;i<32;i++)if(!slots[i]){slots[i]=x;restore_irq(flags);return 1;}
        restore_irq(flags);
        finish(x,-1);
    }else finish(x,transfer(x));
    return 1;
}
static U submit(Transfer*x){U rc=queue(x);return rc?rc:start(x);}
static void abortx(Transfer*x){
    Bus*b=x->pipe->dev->bus;
    U flags=lock_irq();
    for(U i=0;i<32;i++)if(b->interrupt[i]==x)b->interrupt[i]=0;
    for(U i=0;i<32;i++)if(b->bulk[i]==x)b->bulk[i]=0;
    x->actual=0;x->status=6;restore_irq(flags);complete(x);
}
void schedule(Bus*b){
    // SCSISoftUSB can wait inside a callback for the next BOT phase.
    // OS_AddCallBack cannot run there. Complete at most one queued bulk
    // transfer per ticker event, rotating across devices and directions.
    for(U j=0;j<32;j++){
        U i=(b->cursor+j)&31;
        Transfer*x=b->bulk[i];if(!x)continue;
        b->bulk[i]=0;b->cursor=(i+1)&31;
        finish(x,transfer(x));break;
    }
    if(!b->queued&&!b->running){b->queued=1;later(callback,b);}
}
void poll(Bus*b){
    b->queued=0;b->running=1;
    volatile U found[8];for(U k=0;k<8;k++)found[k]=0;U id=0;
    for(U i=0;i<7;i++){
        U a[]={0,0,id,0,0,0,0,0};
        if(host(a)!=1)break;
        id=a[2];
        U j=1;
        while(j<=7&&b->ports[j].handle!=id)j++;
        if(j>7){
            j=1;
            while(j<=7&&(b->ports[j].handle||b->ports[j].changes))j++;
            if(j>7)continue;
            Port*t=b->ports+j;
            t->handle=id;t->config=a[5];t->speed=a[4];t->changes=1;
            t->status=257|(a[4]==1?512:a[4]>=3?1024:0);
            debug(3,j,id,t->status);
        }
        found[j]=1;
    }
    B changes=0;
    for(U j=1;j<=7;j++){
        Port*t=b->ports+j;
        if(!found[j]&&t->handle){t->changes=1;t->status=256;t->handle=0;}
        if(t->changes)changes|=1<<j;
    }
    for(U i=0;i<32;i++){
        Transfer*x=b->interrupt[i];
        if(!x)continue;
        int n;
        if(!x->pipe->dev->depth){
            if(!changes)continue;
            n=copy(x,&changes,1);
        }else {n=transfer(x);if(n==-7&&x->pipe->repeat)continue;}
        if(!x->pipe->repeat)b->interrupt[i]=0;
        finish(x,n);
    }
    b->running=0;
}
int attach(Bus**pw){
    if(call(4,0,0,0,0,0,0)!=0x4155)return 1;
    Bus*b=claim(sizeof(Bus));if(!b)return 1;
    *pw=b;b->methods=b->ops;b->pipeSize=sizeof(Pipe);b->revision=4;
    b->ops[0]=(U)openpipe;b->ops[1]=b->ops[2]=(U)noop;
    b->ops[3]=(U)allocbuf;b->ops[4]=(U)freebuf;b->ops[5]=(U)allocx;b->ops[6]=(U)freex;
    b->pipes[0]=(U)submit;b->pipes[1]=(U)start;b->pipes[2]=(U)abortx;
    b->pipes[3]=b->pipes[4]=b->pipes[5]=(U)noop;
    debug(0,b,b->ops[0],&b->revision);
    b->registered=regbus(b,80);
    debug(4,b->registered,b->root,b->interrupt[0]);
    if(!b->registered||!b->root||!b->interrupt[0]){if(b->registered)unreg(b->registered);release(b);*pw=0;return 1;}
    repeat(2,timer,b);return 0;
}
int detach(Bus**pw){
    Bus*b=*pw;if(!b)return 0;
    if(b->running)return 1;
    cancel(timer,b);if(b->queued)unlater(callback,b);
    unreg(b->registered);release(b);*pw=0;return 0;
}
