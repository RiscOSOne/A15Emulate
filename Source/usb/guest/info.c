// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
#include "usb.h"
static char* text(char *out,const char *s){while(*s)*out++=*s++;return out;}
static char* hex(char *out,unsigned v){
    for(int i=12;i>=0;i-=4)*out++="0123456789ABCDEF"[(v>>i)&15];
    return out;
}
void report(void){
    struct {unsigned error;char msg[252];} box;
    box.error=0;
    unsigned id=0,vp=0,n=0;
    char *p=box.msg;
    while(n<7){
        int rc=a15_usb_next(&id,&vp);
        if(rc!=1){
            if(!n)p=text(p,rc==0?"No devices assigned. Plug in a USB device and choose A15.":"A15 USB bridge unavailable.");
            break;
        }
        unsigned char data[18];
        int len=a15_usb_transfer(1,id,0x0680,data,sizeof data,0x0100,300);
        if(n++)p=text(p,"   ");
        p=hex(p,vp>>16);*p++=':';p=hex(p,vp);
        p=text(p,len==18&&data[0]==18&&data[1]==1?" OK":" no descriptor");
    }
    *p=0;
    register void *r0 asm("r0")=&box;
    register unsigned r1 asm("r1")=1;
    register const char *r2 asm("r2")="A15 USB";
    asm volatile("swi 0x600df":"+r"(r0),"+r"(r1),"+r"(r2)::"memory","cc","lr");
}
