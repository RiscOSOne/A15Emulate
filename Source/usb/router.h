// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
#pragma once
#include <map>
#include <set>
#include <vector>
#include <memory>
#include <mutex>
#include <cstdint>
#include <cstring>
#include <algorithm>
namespace a15usb {
// Identities stay alive while a dialog is up. A new device at the same port
// must receive a new decision. Existing devices belong to the host.
template<class Device> struct Arrivals {
    using Ref=std::shared_ptr<Device>;
    std::map<Device*,Ref> known;
    bool ready=false, busy=false;
    template<class Scan,class Ask,class Attach,class Remove>
    void poll(Scan scan,Ask ask,Attach attach,Remove remove){
        if(busy)return;
        busy=true;
        struct Guard{bool& flag;~Guard(){flag=false;}} guard{busy};
        std::vector<Ref> devices;
        if(!scan(devices))return;
        std::map<Device*,Ref> next;
        for(auto& d:devices)next.emplace(d.get(),d);
        for(auto& k:known)if(!next.count(k.first))remove(k.first);
        bool first=!ready;ready=true;
        next.swap(known);
        if(first)return;
        for(auto& k:known){
            if(next.count(k.first))continue;
            std::vector<Ref> current;
            if(!scan(current)||std::find(current.begin(),current.end(),k.second)==current.end())continue;
            if(!ask(k.first))continue;
            current.clear();
            if(scan(current)&&std::find(current.begin(),current.end(),k.second)!=current.end())attach(k.first);
        }
    }
};
}
