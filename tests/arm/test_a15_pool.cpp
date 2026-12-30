// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
#include "core/a15_pool.h"
#include <atomic>
#include <cassert>
#include <cstdio>
#include <cstdlib>
using namespace corev5te::a15jobs;
int main() {
    Pool p;
    assert(!p.run(0, [](unsigned){std::abort();}));
    assert(!p.run(capacity()+1, [](unsigned){std::abort();}));
    std::array<std::atomic<unsigned>,4> counts{};
    std::array<std::thread::id,4> ids{};
    for(unsigned i=0;i<10000;++i){
        unsigned n=1+((i*13+i/7)%capacity());
        bool ok=p.run(n,[&](unsigned lane){
            assert(lane<n);
            assert(++counts[lane]==1);
            if(ids[lane]==std::thread::id{})ids[lane]=std::this_thread::get_id();
            assert(ids[lane]==std::this_thread::get_id());
        });
        assert(ok);
        for(unsigned j=0;j<4;++j)assert(counts[j].exchange(0)==unsigned(j<n));
    }
    std::puts("PASS 10000 worker barriers and lane reuse");
}
