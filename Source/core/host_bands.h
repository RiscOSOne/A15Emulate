// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
#pragma once
#include <cstdlib>
#include <cstring>
#include <algorithm>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif
namespace corev5te {
// Only independent, prevalidated host storage may be accessed by the lanes.
// CPU state, translations and dirty tracking stay on the calling thread.
template<class F>
inline void host_bands(size_t rows,size_t bytes,F task) {
#ifdef __APPLE__
    static const bool serial=std::getenv("A15_SERIAL_DESKTOP")!=nullptr;
    if(!serial && rows>=4 && bytes>=2097152){
        const size_t n=bytes>=4194304?4:2;
        struct Job { F &fn; size_t rows,n; } job{task,rows,n};
        dispatch_apply_f(n,DISPATCH_APPLY_AUTO,&job,[](void *arg,size_t i){
            auto &s=*static_cast<Job*>(arg);
            s.fn(i,s.rows*i/s.n,s.rows*(i+1)/s.n);
        });
        return;
    }
#endif
    (void)bytes;
    task(0,0,rows);
}
// Retain the last submitted pixels in unified memory. Compare coarse chunks
// and merge touching differences into one copy. Never read stride padding.
inline size_t update_row(uint8_t *dst,const uint8_t *src,size_t bytes)
{
	constexpr size_t chunk=256;
	size_t first=0, end=bytes;
	while (end-first>=chunk && !std::memcmp(dst+first,src+first,chunk)) first+=chunk;
	while (end-first>=chunk && !std::memcmp(dst+end-chunk,src+end-chunk,chunk)) end-=chunk;
	if (first==end || (end-first<chunk && !std::memcmp(dst+first,src+first,end-first))) return 0;
	std::memcpy(dst+first,src+first,end-first);
	return end-first;
}

inline size_t scan_rows(uint8_t *dst,size_t pitch,const uint8_t *pixels,size_t stride_bytes,
                        int width,int yl,int yh){
    size_t totals[4]={};
    corev5te::host_bands(yh-yl,size_t(yh-yl)*width*4,[&](size_t lane,size_t start,size_t end){
        size_t bytes=0;
        for(size_t y=yl+start;y<yl+end;++y)
            bytes+=update_row(dst+pitch*y,pixels+size_t(stride_bytes)*y,size_t(width)*4);
        totals[lane]=bytes;
    });
    const size_t copied=totals[0]+totals[1]+totals[2]+totals[3];
    return copied;
}
}
