// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
#pragma once
#include <Security/Authorization.h>
#include <mach-o/dyld.h>
#include <unistd.h>
#include <fcntl.h>
#include <cerrno>
#include <poll.h>
#include <string>
#include "mac_storage.h"

namespace a15usb {
struct MacClient {
    FILE* channel=nullptr;
    bool failed=false;
    bool io(void* ptr,size_t len,bool receive){
        if(failed || !channel)return false;
        int fd=fileno(channel);
        auto bytes=static_cast<unsigned char*>(ptr);
        while(len){
            pollfd check{fd,short(receive?POLLIN:POLLOUT),0};
            int ready=poll(&check,1,5000);
            if(ready<0 && errno==EINTR)continue;
            if(ready<=0){failed=true;return false;}
            ssize_t n=receive?read(fd,bytes,len):write(fd,bytes,len);
            if(n<0 && errno==EINTR)continue;
            if(n<=0){failed=true;return false;}
            bytes+=n;len-=n;
        }
        return true;
    }
    ~MacClient(){
        if(channel){
            uint32_t stop[5]={};
            int32_t ack;
            if(io(stop,sizeof stop,false))io(&ack,sizeof ack,true);
            fclose(channel);
        }
    }
    int open(libusb_device* dev){
        MacStorage check;
        if(!check.identify(dev))return LIBUSB_ERROR_BUSY;
        char path[PATH_MAX],resolved[PATH_MAX];
        uint32_t size=sizeof path;
        if(_NSGetExecutablePath(path,&size)||!realpath(path,resolved))return LIBUSB_ERROR_ACCESS;
        std::string helper(resolved);
        helper.resize(helper.find_last_of('/')+1);
        helper+="A15USBStorage";
        if(access(helper.c_str(),X_OK))return LIBUSB_ERROR_NOT_SUPPORTED;
        AuthorizationRef auth=nullptr;
        if(AuthorizationCreate(nullptr,kAuthorizationEmptyEnvironment,kAuthorizationFlagDefaults,&auth))
            return LIBUSB_ERROR_ACCESS;
        char sid[32],uid[32];
        snprintf(sid,sizeof sid,"%lu",libusb_get_session_data(dev));
        snprintf(uid,sizeof uid,"%u",getuid());
        char* args[]={sid,uid,nullptr};
        // One session only. No shell, password handling, launch agent or installed service.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        OSStatus status=AuthorizationExecuteWithPrivileges(auth,helper.c_str(),kAuthorizationFlagDefaults,args,&channel);
#pragma clang diagnostic pop
        AuthorizationFree(auth,kAuthorizationFlagDestroyRights);
        if(status || !channel){channel=nullptr;return LIBUSB_ERROR_ACCESS;}
        int fd=fileno(channel);
        fcntl(fd,F_SETFD,FD_CLOEXEC);
        fcntl(fd,F_SETNOSIGPIPE,1);
        int32_t result;
        return io(&result,sizeof result,true)?result:LIBUSB_ERROR_IO;
    }
    int request(uint32_t op,uint32_t ep,unsigned char* data,uint32_t n,uint32_t arg,uint32_t timeout){
        uint32_t message[]={op,ep,n,arg,timeout};
        int32_t result;
        if(!io(message,sizeof message,false) || (!(ep&128)&&!io(data,n,false)) ||
           !io(&result,sizeof result,true))return LIBUSB_ERROR_IO;
        if(result>0 && (uint32_t(result)>n || ((ep&128)&&!io(data,result,true))))return LIBUSB_ERROR_IO;
        return result;
    }
};
}
