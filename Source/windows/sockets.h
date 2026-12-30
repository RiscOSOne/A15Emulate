// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
#pragma once
#define FD_SETSIZE 1024
#include <winsock2.h>
#include <ws2tcpip.h>
#include <iphlpapi.h>
#include <stdexcept>
#undef far
#undef near
namespace corev5te::net {
static_assert(sizeof(NativeSocket) == sizeof(SOCKET));
static void set_nonblocking(NativeSocket fd) {
    u_long on=1;
    ioctlsocket(fd,FIONBIO,&on);
}
static void suppress_sigpipe(NativeSocket) {}
static void socket_close(NativeSocket fd) { closesocket(fd); }
static int wake_send(NativeSocket fd, const char *b,int n) { return ::send(fd,b,n,0); }
static int wake_recv(NativeSocket fd,char *b,int n) { return ::recv(fd,b,n,0); }
// select on Windows can only wait on sockets. Bind to the loopback
// adapter and connect both directions to restrict wakeups to this pair.
static int make_wake_pair(NativeSocket* pair) {
    sockaddr_in address[2]{};
    for(int i=0;i<2;++i) {
        address[i].sin_family=AF_INET;
        address[i].sin_addr.s_addr=htonl(INADDR_LOOPBACK);
        pair[i]=::socket(AF_INET,SOCK_DGRAM,IPPROTO_UDP);
        int len=sizeof(address[i]);
        if(pair[i]<0 || ::bind(pair[i],(sockaddr*)&address[i],len) ||
            getsockname(pair[i],(sockaddr*)&address[i],&len)) goto fail;
    }
    for(int i=0;i<2;++i)
        if(::connect(pair[i],(sockaddr*)&address[1-i],sizeof(address[0]))) goto fail;
    return 0;
fail:
    for(int i=0;i<2;++i) {
        if(pair[i]>=0) closesocket(pair[i]);
        pair[i]=-1;
    }
    return -1;
}
static void init_winsock(std::vector<uint32_t>& servers) {
    WSADATA w{};
    if(WSAStartup(MAKEWORD(2,2),&w)!=0) throw std::runtime_error("Winsock startup failed");
    ULONG len=0;
    if(GetNetworkParams(nullptr,&len)!=ERROR_BUFFER_OVERFLOW) return;
    std::vector<uint8_t> bytes(len);
    auto config=reinterpret_cast<FIXED_INFO*>(bytes.data());
    if(GetNetworkParams(config,&len)!=NO_ERROR) return;
    for(auto p=&config->DnsServerList;p;p=p->Next) {
        in_addr a{};
        if(inet_pton(AF_INET,p->IpAddress.String,&a)==1 && a.s_addr)
            servers.push_back(ntohl(a.s_addr));
    }
}
static bool would_block() { return WSAGetLastError()==WSAEWOULDBLOCK; }
static bool connecting_now() { return would_block() || WSAGetLastError()==WSAEINPROGRESS; }
}
