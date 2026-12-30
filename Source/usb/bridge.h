// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
#pragma once
#include "router.h"
#include "../core/arm/arm.h"
#ifdef interface
#undef interface
#endif
#include <cstdio>
#include <libusb.h>
#ifdef __APPLE__
#include "mac_client.h"
#endif
#include <chrono>
#include <string>
namespace a15usb {
using U=uint32_t;
using Device=libusb_device;
using Ref=std::shared_ptr<Device>;
struct Session {
    libusb_device_handle* handle=nullptr;
    std::vector<int> claimed;
    std::map<unsigned,int> endpoints;
    U identity=0, speed=0, configValue=0;
#ifdef __APPLE__
    MacClient helper;
#endif
    ~Session(){
        if(!handle)return;
        for(int n:claimed)libusb_release_interface(handle,n);
        libusb_close(handle);
    }
    int open(Device* dev){
        libusb_device_descriptor desc{};
        int rc=libusb_get_device_descriptor(dev,&desc);
        if(rc<0)return rc;
        identity=U(desc.idVendor)<<16|desc.idProduct;
        libusb_config_descriptor* raw=nullptr;
        rc=libusb_get_active_config_descriptor(dev,&raw);
        if(rc<0)return rc;
        std::unique_ptr<libusb_config_descriptor,decltype(&libusb_free_config_descriptor)> config(raw,libusb_free_config_descriptor);
        speed=libusb_get_device_speed(dev);
        configValue=raw->bConfigurationValue;
        if(!raw->bNumInterfaces)return LIBUSB_ERROR_NOT_SUPPORTED;
        rc=libusb_open(dev,&handle);
        if(rc<0)return rc;
        // Only the explicitly selected removable Mac disk can be captured.
        for(unsigned i=0;i<raw->bNumInterfaces;i++){
            const auto& iface=raw->interface[i];
            if(!iface.num_altsetting)return LIBUSB_ERROR_NOT_SUPPORTED;
            auto& a=iface.altsetting[0];
            if(a.bInterfaceClass==LIBUSB_CLASS_HUB || a.bAlternateSetting)return LIBUSB_ERROR_NOT_SUPPORTED;
            if(libusb_kernel_driver_active(handle,a.bInterfaceNumber)==1){
#ifdef __APPLE__
                if(raw->bNumInterfaces!=1 || a.bInterfaceClass!=LIBUSB_CLASS_MASS_STORAGE ||
                   a.bInterfaceProtocol!=0x50)return LIBUSB_ERROR_BUSY;
                rc=helper.open(dev);
                if(rc<0)return rc;
                for(unsigned j=0;j<a.bNumEndpoints;j++)
                    endpoints[a.endpoint[j].bEndpointAddress]=a.endpoint[j].bmAttributes&3;
                return 0;
#else
                return LIBUSB_ERROR_BUSY;
#endif
            }
            rc=libusb_claim_interface(handle,a.bInterfaceNumber);
            if(rc<0)return rc;
            claimed.push_back(a.bInterfaceNumber);
            for(unsigned j=0;j<a.bNumEndpoints;j++)
                endpoints[a.endpoint[j].bEndpointAddress]=a.endpoint[j].bmAttributes&3;
        }
        return 0;
    }
};
struct Bridge {
    libusb_context* ctx=nullptr;
    Arrivals<Device> monitor;
    std::mutex lock;
    std::map<U,std::unique_ptr<Session>> active;
    U serial=0;
    std::chrono::steady_clock::time_point next{};
    Bridge(){if(libusb_init(&ctx)<0)ctx=nullptr;}
    ~Bridge(){active.clear();monitor.known.clear();if(ctx)libusb_exit(ctx);}
    bool scan(std::vector<Ref>& result){
        Device** list=nullptr;
        auto len=libusb_get_device_list(ctx,&list);
        if(len<0)return false;
        for(decltype(len) i=0;i<len;i++){
            libusb_device_descriptor desc{};
            if(!libusb_get_device_descriptor(list[i],&desc)&&desc.bDeviceClass!=LIBUSB_CLASS_HUB)
                result.emplace_back(libusb_ref_device(list[i]),libusb_unref_device);
        }
        libusb_free_device_list(list,1);
        return true;
    }
    // Re-offer only unclaimed storage, without opening or detaching it.
    void reconsiderStorage(){
        monitor.reconsider([&](Device* dev){
            {
                std::lock_guard<std::mutex> guard(lock);
                for(auto& pair:active)
                    if(libusb_get_device(pair.second->handle)==dev)return false;
            }
            libusb_config_descriptor* raw=nullptr;
            if(libusb_get_active_config_descriptor(dev,&raw))return false;
            std::unique_ptr<libusb_config_descriptor,decltype(&libusb_free_config_descriptor)> config(raw,libusb_free_config_descriptor);
            for(int i=0;i<raw->bNumInterfaces;i++){
                const auto& iface=raw->interface[i];
                for(int j=0;j<iface.num_altsetting;j++)
                    if(iface.altsetting[j].bInterfaceClass==LIBUSB_CLASS_MASS_STORAGE)return true;
            }
            return false;
        });
        next={};
    }
    template<class Ask,class Error>void tick(Ask ask,Error error){
        auto now=std::chrono::steady_clock::now();
        if(now<next)return;
        next=now+std::chrono::milliseconds(750);
        if(!ctx){if(!monitor.ready){monitor.ready=true;error("USB service unavailable");}return;}
        monitor.poll([&](auto& v){return scan(v);},[&](Device* dev){
            libusb_device_descriptor d{};
            if(libusb_get_device_descriptor(dev,&d))return false;
            char name[128];
            snprintf(name,sizeof name,"USB %04X:%04X  (bus %u, port %u)",d.idVendor,d.idProduct,
                     libusb_get_bus_number(dev),libusb_get_port_number(dev));
            return ask(name);
        },[&](Device* dev){
            bool full;
            { std::lock_guard<std::mutex> guard(lock); full=active.size()>=7; }
            if(full){error("All seven A15 USB ports are in use");return;}
            auto s=std::make_unique<Session>();
            int rc=s->open(dev);
            if(rc){s.reset();error(libusb_error_name(rc));return;}
            std::lock_guard<std::mutex> guard(lock);
            active.emplace(++serial,std::move(s));
        },[&](Device* dev){
            std::lock_guard<std::mutex> guard(lock);
            for(auto i=active.begin();i!=active.end();)
                if(libusb_get_device(i->second->handle)==dev)i=active.erase(i);else ++i;
        });
    }
    void release(){std::lock_guard<std::mutex> g(lock);active.clear();}
};
inline Bridge& bridge(){static Bridge b;return b;}
}
namespace a15usb {
constexpr U signature=0x41315542;
inline bool service(corev5te::ARM& c){
    using namespace corev5te;
    bool hcd=c.mode()==MODE_SVC && c.reg(1)==0x41314843;
    if(!hcd && (c.mode()!=MODE_USR||!c.arch_v7()||c.reg(1)!=signature))return false;
    auto finish=[&](int rc){c.set_reg(0,U(rc));c.set_cpsr_raw(c.cpsr()&~PSR_V);return true;};
    Bridge& b=bridge();
    std::lock_guard<std::mutex> guard(b.lock);
    U op=c.reg(0),id=c.reg(2);
    if(hcd && op==4)return finish(0x4155);
#ifdef A15_USB_TEST
    static Session mock;
    if(hcd && op==99){fprintf(stderr,"HCD %x %x %x %x\n",id,c.reg(3),c.reg(4),c.reg(5));return finish(0);}
    if(hcd && !op && !id && getenv("A15_TEST_PORT") && !access(getenv("A15_TEST_PORT"),F_OK)){
        c.set_reg(2,0xffffffff); c.set_reg(3,0x1209a155); c.set_reg(4,2); c.set_reg(5,1);return finish(1);
    }
#endif
    if(!op){
        auto i=b.active.upper_bound(id);
        if(i==b.active.end())return finish(0);
        c.set_reg(2,i->first);
        c.set_reg(3,i->second->identity);
        if(hcd){c.set_reg(4,i->second->speed);c.set_reg(5,i->second->configValue);}
        return finish(1);
    }
    auto i=b.active.find(id);
    Session *session=i==b.active.end()?nullptr:i->second.get();
#ifdef A15_USB_TEST
    if(hcd && id==0xffffffff)session=&mock;
#endif
    if(!session)return finish(LIBUSB_ERROR_NO_DEVICE);
#ifdef __APPLE__
    if(hcd && op==5 && session->helper.channel && session->endpoints.count(c.reg(3)))
        return finish(session->helper.request(5,c.reg(3),nullptr,0,0,500));
#endif
    if(hcd && op==5 && session->endpoints.count(c.reg(3)) && session->handle)
        return finish(libusb_clear_halt(session->handle,c.reg(3)));
    if(op==3&&!hcd){b.active.erase(i);return finish(0);}
    Session& s=*session;
    U ep=c.reg(3),addr=c.reg(4),n=c.reg(5),arg=c.reg(6);
    if(n>65535||(n&&(!addr||addr>UINT32_MAX-n)))return finish(LIBUSB_ERROR_INVALID_PARAM);
    if(op==1){
        // No standard requests changing address, configuration or ownership.
        if(ep>65535||((ep&96)==0 && !((ep&128)&&((ep>>8)==6||(ep>>8)==0||(ep>>8)==8||(ep>>8)==10)))
            ||(ep&96)==96||(ep&31)>2)return finish(LIBUSB_ERROR_INVALID_PARAM);
    }else if(op!=2||!n||!s.endpoints.count(ep)||
             (s.endpoints.at(ep)!=2&&s.endpoints.at(ep)!=3))return finish(LIBUSB_ERROR_NOT_SUPPORTED);
    struct Segment{uint8_t* host;U pa,offset,length;};
    std::vector<Segment> spans;
    std::vector<uint8_t> data(n);
    bool input=ep&128;
    for(U j=0;j<n;){
        U va=addr+j,pa=0,len=std::min(n-j,1024-(va&1023));
        if(!(hcd?c.try_phys(va,pa):c.try_user_phys(va,input,pa)))return finish(LIBUSB_ERROR_INVALID_PARAM);
        auto ptr=c.bus().host_ram_span(pa,len);
        if(!ptr)return finish(LIBUSB_ERROR_INVALID_PARAM);
        spans.push_back({ptr,pa,j,len});
        if(!input)memcpy(data.data()+j,ptr,len);
        j+=len;
    }
    U timeout=std::clamp<U>(c.reg(7),1,500);
    int count=0,rc=0;
#ifdef __APPLE__
    if(s.helper.channel){
        count=s.helper.request(op,ep,data.data(),n,arg,timeout);
        if(count<0)return finish(count);
    }else
#endif
    if(op==1){
        #ifdef A15_USB_TEST
        if(&s==&mock){
            static constexpr uint8_t dev[]={18,1,0,2,0,0,0,64,9,18,85,161,0,1,0,0,0,1};
            static constexpr uint8_t cfg[]={9,2,18,0,1,1,0,128,25,9,4,0,0,0,255,0,0,0};
            if(ep!=0x680 || (arg!=0x100 && arg!=0x200))return finish(-9);
            count=std::min<U>(n,18); memcpy(data.data(),arg==0x100?dev:cfg,count);
        }else
#endif
        count=libusb_control_transfer(s.handle,ep&255,ep>>8,arg&65535,arg>>16,data.data(),n,timeout);
        if(count<0)return finish(count);
    }else{
        auto transfer=s.endpoints.at(ep)==2?libusb_bulk_transfer:libusb_interrupt_transfer;
        rc=transfer(s.handle,ep,data.data(),n,&count,timeout);
        if(rc<0&&!(rc==LIBUSB_ERROR_TIMEOUT&&count>0))return finish(rc);
    }
    if(count<0||U(count)>n)return finish(LIBUSB_ERROR_OVERFLOW);
    if(input)for(auto& span:spans){
        if(span.offset>=U(count))break;
        U len=std::min(span.length,U(count)-span.offset);
        memcpy(span.host,data.data()+span.offset,len);
        c.bus().jit_note_write_range(span.pa,len);
    }
    return finish(count);
}
}
