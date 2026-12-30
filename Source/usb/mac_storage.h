// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
#pragma once
#include <DiskArbitration/DiskArbitration.h>
#include <IOKit/IOKitLib.h>
#include <dispatch/dispatch.h>
#include <vector>
#include <libusb.h>

namespace a15usb {
// Use the live USB session, never a volume name or VID/PID, as disk identity.
struct MacStorage {
    DASessionRef session=nullptr;
    DADiskRef whole=nullptr;
    std::vector<DADiskRef> mounted;
    bool restore=false;
    struct Result {
        dispatch_semaphore_t done=dispatch_semaphore_create(0);
        bool ok=false;
        ~Result(){
#if !OS_OBJECT_USE_OBJC
            dispatch_release(done);
#endif
        }
    };
    static void completed(DADiskRef,DADissenterRef dissent,void* ctx){
        auto& r=*static_cast<Result*>(ctx);
        r.ok=!dissent;
        dispatch_semaphore_signal(r.done);
    }
    static bool wait(Result& r){
        dispatch_semaphore_wait(r.done,DISPATCH_TIME_FOREVER);
        return r.ok;
    }
    bool identify(libusb_device* dev){
        auto id=libusb_get_session_data(dev);
        if(!id || session)return false;
        session=DASessionCreate(nullptr);
        if(!session)return false;
        DASessionSetDispatchQueue(session,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0));
        io_iterator_t iter=0;
        if(IOServiceGetMatchingServices(kIOMainPortDefault,IOServiceMatching("IOMedia"),&iter))return false;
        bool safe=true;
        while(auto media=IOIteratorNext(iter)){
            auto value=IORegistryEntrySearchCFProperty(media,kIOServicePlane,CFSTR("sessionID"),nullptr,
                kIORegistryIterateParents|kIORegistryIterateRecursively);
            int64_t n=0;
            if(value && CFGetTypeID(value)==CFNumberGetTypeID())
                CFNumberGetValue((CFNumberRef)value,kCFNumberSInt64Type,&n);
            if(value)CFRelease(value);
            if((uint64_t)n==id){
                auto disk=DADiskCreateFromIOMedia(nullptr,session,media);
                auto info=disk?DADiskCopyDescription(disk):nullptr;
                if(!info)safe=false;
                else {
                    auto get=[&](CFStringRef k){return CFDictionaryGetValue(info,k);};
                    if(get(kDADiskDescriptionMediaWholeKey)==kCFBooleanTrue){
                        if(whole || get(kDADiskDescriptionDeviceInternalKey)!=kCFBooleanFalse ||
                           get(kDADiskDescriptionMediaRemovableKey)!=kCFBooleanTrue)safe=false;
                        else {whole=disk;CFRetain(disk);}
                    }
                    if(get(kDADiskDescriptionVolumePathKey)){mounted.push_back(disk);CFRetain(disk);}
                    CFRelease(info);
                }
                if(disk)CFRelease(disk);
            }
            IOObjectRelease(media);
        }
        safe=safe && IOIteratorIsValid(iter);
        IOObjectRelease(iter);
        return safe && whole;
    }
    bool unmount(){
        if(!whole)return false;
        Result r;
        restore=true;
        DADiskUnmount(whole,kDADiskUnmountOptionWhole,completed,&r);
        return wait(r);
    }
    ~MacStorage(){
        for(auto d:mounted){
            if(restore){
                auto info=DADiskCopyDescription(d);
                if(info && !CFDictionaryGetValue(info,kDADiskDescriptionVolumePathKey)){
                    Result r;
                    DADiskMount(d,nullptr,kDADiskMountOptionDefault,completed,&r);
                    wait(r);
                }
                if(info)CFRelease(info);
            }
            CFRelease(d);
        }
        if(whole)CFRelease(whole);
        if(session){DASessionSetDispatchQueue(session,nullptr);CFRelease(session);}
    }
};
}
