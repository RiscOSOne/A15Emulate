// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
#include "usb/bridge.h"
#include <cassert>
#include <iostream>
int main(){
    using R=a15usb::Arrivals<int>;
    R m;
    auto d=std::make_shared<int>(1);
    std::vector<R::Ref> bus{d};
    int questions=0,attached=0,removed=0;
    bool consent=false,removeDuring=false,scanOk=true;
    auto tick=[&]{
        m.poll([&](auto& out){out=bus;return scanOk;},
          [&](int*){questions++;if(removeDuring)bus.clear();return consent;},
          [&](int*){attached++;},[&](int*){removed++;});
    };
    tick();tick();assert(!questions);
    bus.push_back(std::make_shared<int>(2));
    tick();tick();assert(questions==1&&!attached);
    scanOk=false;tick();assert(!removed);scanOk=true;
    consent=true;bus.push_back(std::make_shared<int>(3));tick();tick();
    assert(attached==1&&questions==2);
    bus.pop_back();tick();assert(removed==1);
    bus.push_back(std::make_shared<int>(3));tick();assert(attached==2&&questions==3);
    removeDuring=true;bus.push_back(std::make_shared<int>(4));tick();tick();
    assert(attached==2&&questions==4&&removed==5);
    // Manual scan offers only selected existing devices, once.
    removeDuring=false;consent=false;bus={d};tick();
    m.reconsider([](int* p){return *p==1;});
    tick();tick();assert(questions==6&&attached==2);
    bus.push_back(std::make_shared<int>(5));
    int scans=0;
    m.poll([&](auto& out){out=bus;return ++scans!=2;},
           [](int*){abort();return false;},[](int*){abort();},[](int*){abort();});
    tick();tick();assert(questions==7&&attached==2);
    a15usb::Bridge b;
    assert(b.ctx);
    std::vector<a15usb::Ref> devices;
    assert(b.scan(devices));
    b.tick([](const char*){assert(false);return false;},[](const char*){assert(false);});
    assert(b.active.empty());
    std::cout<<"Routing simulation passed. Host enumeration: "<<devices.size()<<" non-hub devices, zero claims.\n";
}
