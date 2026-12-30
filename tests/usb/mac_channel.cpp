// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
#include "usb/bridge.h"
#include <cassert>
#include <thread>
#include <sys/socket.h>
int main(){
    int sockets[2];
    assert(!socketpair(AF_UNIX,SOCK_STREAM,0,sockets));
    std::thread peer([&]{
        uint32_t q[5];
        auto receive=[&]{assert(recv(sockets[1],q,sizeof q,MSG_WAITALL)==sizeof q);};
        auto respond=[&](int32_t r){assert(write(sockets[1],&r,sizeof r)==sizeof r);};
        receive();assert(q[0]==1&&q[1]==0x680&&q[2]==18&&q[3]==256);
        respond(2);assert(write(sockets[1],"ab",2)==2);
        receive();assert(q[0]==2&&q[1]==2&&q[2]==2);
        char bytes[2];assert(recv(sockets[1],bytes,2,MSG_WAITALL)==2&&!memcmp(bytes,"ab",2));
        respond(2);
        receive();assert(q[0]==5);respond(0);
        receive();respond(-9);
        receive();assert(!q[0]);respond(0);
        close(sockets[1]);
    });
    {
        a15usb::MacClient c;
        c.channel=fdopen(sockets[0],"r+");assert(c.channel);
        unsigned char bytes[18]={};
        assert(c.request(1,0x680,bytes,18,256,500)==2);
        assert(c.request(2,2,bytes,2,0,500)==2);
        assert(!c.request(5,2,nullptr,0,0,500));
        assert(c.request(2,0x81,bytes,18,0,500)==-9);
    }
    peer.join();
}
