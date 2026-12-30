// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
#pragma once
#include <condition_variable>
#include <mutex>
#include <thread>
#include <array>
#include <algorithm>
#include <cstdint>
namespace corev5te::a15jobs {
inline unsigned capacity() {
    static const auto limit=std::min(4u,std::max(1u,std::thread::hardware_concurrency()/2));
    return limit;
}
// One pool per emulator, owned by the emulation thread. Guest workers and
// native data-parallel kernels share lane identities and a completion barrier.
class Pool {
    std::mutex mu;
    std::condition_variable ready,finished;
    std::array<std::thread,4> workers;
    unsigned width=0,pending=0;
    uint64_t generation=0;
    bool done=false;
    void *arg=nullptr;
    void (*call)(void*,unsigned)=nullptr;
    void loop(unsigned id) {
        uint64_t seen=0;
        std::unique_lock<std::mutex> lock(mu);
        for(;;) {
            ready.wait(lock,[&]{return done||generation!=seen;});
            if(done)return;
            seen=generation;
            if(id>=width)continue;
            auto fn=call;
            auto data=arg;
            lock.unlock();
            fn(data,id);
            lock.lock();
            if(!--pending)finished.notify_one();
        }
    }
public:
    ~Pool(){
        {std::lock_guard<std::mutex> lock(mu);done=true;}
        ready.notify_all();
        for(auto& w:workers)if(w.joinable())w.join();
    }
    template<class F> bool run(unsigned n,F task) {
        if(!n||n>capacity())return false;
        std::unique_lock<std::mutex> lock(mu);
        try {
            for(unsigned i=0;i<n;++i)
                if(!workers[i].joinable())workers[i]=std::thread(&Pool::loop,this,i);
        } catch(...) {return false;}
        arg=&task;
        call=[](void *p,unsigned id){(*static_cast<F*>(p))(id);};
        pending=width=n;
        ++generation;
        ready.notify_all();
        finished.wait(lock,[&]{return pending==0;});
        arg=nullptr;
        return true;
    }
};
inline Pool& pool(){static thread_local Pool p;return p;}
}
