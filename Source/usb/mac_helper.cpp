// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
// One foreground-authorized removable device. No daemon or persistent rights.
#include "mac_storage.h"
#include <unistd.h>
#include <signal.h>
#include <grp.h>
#include <pwd.h>
#include <cstdlib>
#include <cstdio>
#include <algorithm>
#include <memory>

static bool sendResult(int32_t result){
    return fwrite(&result,sizeof result,1,stdout)==1 && !fflush(stdout);
}
static int serve(libusb_device* dev,uid_t owner){
    a15usb::MacStorage disk;
    if(!disk.identify(dev))return LIBUSB_ERROR_ACCESS;
    libusb_config_descriptor* config=nullptr;
    int rc=libusb_get_active_config_descriptor(dev,&config);
    if(rc)return rc;
    std::unique_ptr<libusb_config_descriptor,decltype(&libusb_free_config_descriptor)> cleanup(config,libusb_free_config_descriptor);
    if(config->bNumInterfaces!=1 || !config->interface[0].num_altsetting)return LIBUSB_ERROR_NOT_SUPPORTED;
    auto& iface=config->interface[0].altsetting[0];
    if(iface.bInterfaceClass!=8 || iface.bInterfaceProtocol!=80 || iface.bAlternateSetting)return LIBUSB_ERROR_NOT_SUPPORTED;
    bool endpoint[256]={};
    for(int i=0;i<iface.bNumEndpoints;i++){
        auto& e=iface.endpoint[i];
        if((e.bmAttributes&3)==2)endpoint[e.bEndpointAddress]=true;
    }
    if(!disk.unmount())return LIBUSB_ERROR_BUSY;
    libusb_device_handle* h=nullptr;
    if((rc=libusb_open(dev,&h)))return rc;
    const int number=iface.bInterfaceNumber;
    bool captured=false,claimed=false;
    rc=libusb_detach_kernel_driver(h,number);
    if(!rc){
        captured=true;
        rc=libusb_claim_interface(h,number);
        claimed=!rc;
    }
    if(!rc){
        auto account=getpwuid(owner);
        if(!account || !account->pw_gid || setgroups(0,nullptr) || setgid(account->pw_gid) ||
           setuid(owner) || geteuid()!=owner || getuid()!=owner)rc=LIBUSB_ERROR_ACCESS;
    }
    if(!rc && sendResult(0)){
        uint32_t q[5];
        unsigned char bytes[65536];
        while(fread(q,sizeof q,1,stdin)==1){
            auto op=q[0],ep=q[1],n=q[2],arg=q[3],timeout=q[4];
            if(!op)break;
            if(n>65535 || timeout<1 || timeout>500)break;
            if(!(ep&128)&&n&&fread(bytes,1,n,stdin)!=n)break;
            int result=LIBUSB_ERROR_NOT_SUPPORTED;
            if(op==1 && (ep==0x680 || ep==0x80 || ep==0x81 || ep==0x82 ||
                         ep==0x880 || ep==0xa81 || ep==0xfea1 || ep==0xff21))
                result=libusb_control_transfer(h,ep&255,ep>>8,arg&65535,arg>>16,bytes,n,timeout);
            else if(ep<256 && endpoint[ep]){
                if(op==5)result=libusb_clear_halt(h,ep);
                else if(op==2){
                    int done=0;
                    result=libusb_bulk_transfer(h,ep,bytes,n,&done,timeout);
                    if(!result || (result==LIBUSB_ERROR_TIMEOUT && done))result=done;
                }
            }
            if(!sendResult(result))break;
            if((ep&128)&&result>0 && (fwrite(bytes,1,result,stdout)!=(size_t)result||fflush(stdout)))break;
        }
    }
    if(claimed)libusb_release_interface(h,number);
    if(captured)libusb_attach_kernel_driver(h,number);
    libusb_close(h);
    return rc;
}
int main(int argc,char**argv){
    signal(SIGPIPE,SIG_IGN);
    if(argc!=3 || geteuid()!=0)return 1;
    unsigned long id=strtoul(argv[1],nullptr,10),user=strtoul(argv[2],nullptr,10);
    if(!id || user<501 || user>=UINT32_MAX)return 1;
    libusb_context* ctx=nullptr;
    int rc=libusb_init(&ctx);
    if(!rc){
        libusb_device** list=nullptr;
        auto count=libusb_get_device_list(ctx,&list);
        rc=LIBUSB_ERROR_NO_DEVICE;
        for(int i=0;i<count;i++)if(libusb_get_session_data(list[i])==id){rc=serve(list[i],user);break;}
        if(count>=0)libusb_free_device_list(list,1);
        libusb_exit(ctx);
    }
    sendResult(rc);
    return rc?1:0;
}
