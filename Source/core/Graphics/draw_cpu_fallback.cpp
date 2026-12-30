// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
// Error recovery for Draw calls accepted before a deferred GPU failure.
#include "draw_gpu.h"
#include <algorithm>
#include <cstring>
namespace corev5te {
namespace {
struct Fraction {int64_t n,d;int ex,ey;};
int compare(Fraction a,Fraction b) {
    int64_t v=a.n*b.d-b.n*a.d;
    if(v)return v>0?1:-1;
    v=int64_t(a.ex)*b.d-int64_t(b.ex)*a.d;
    if(v)return v>0?1:-1;
    v=int64_t(a.ey)*b.d-int64_t(b.ey)*a.d;
    return v>0?1:(v<0?-1:0);
}
bool diamond(const DrawGpuEdge &e,int64_t x,int64_t y) {
    if(e.x0==e.x1 && e.y0==e.y1)return false;
    Fraction low{0,1,0,0},high{1,1,0,0};
    for(unsigned axis=0;axis<2;++axis) {
        const int64_t a=axis?int64_t(e.x0)-e.y0-x+y:int64_t(e.x0)+e.y0-x-y;
        const int64_t d=axis?int64_t(e.x1)-e.y1-e.x0+e.y0:int64_t(e.x1)+e.y1-e.x0-e.y0;
        if(!d) {if(a< -128 || a>=128)return false;continue;}
        Fraction f{-128-a,d,-1,axis?1:-1},g{128-a,d,-1,axis?1:-1};
        if(d<0) {
            f={-f.n,-f.d,-f.ex,-f.ey};g={-g.n,-g.d,-g.ex,-g.ey};
            std::swap(f,g);
        }
        if(compare(f,low)>0)low=f;
        if(compare(g,high)<0)high=g;
        if(compare(low,high)>0)return false;
    }
    return true;
}
}
void draw_cpu_raster(uint8_t *frame,const std::vector<DrawGpuEdge> &edges,const DrawGpuParams &p) {
    for(uint32_t y=p.bottom;y<p.bottom+p.height;++y)for(uint32_t x=p.left;x<p.left+p.width;++x) {
        const int64_t cx=int64_t(x)*256+128,cy=int64_t(y)*256+128;
        bool covered=false;int winding=0;
        for(const auto &e:edges) {
            if(p.stroke) {
                if(e.boundary && cx>=std::min(e.x0,e.x1)-256 && cx<=std::max(e.x0,e.x1)+256 &&
                   cy>=std::min(e.y0,e.y1)-256 && cy<=std::max(e.y0,e.y1)+256 && diamond(e,cx,cy)) {
                    covered=true;break;
                }
            } else {
                const int64_t dx=int64_t(e.x1)-e.x0,dy=int64_t(e.y1)-e.y0;
                if(!dy || cy<=std::min(e.y0,e.y1) || cy>std::max(e.y0,e.y1))continue;
                const int64_t cross=(cx-e.x0)*dy-(cy-e.y0)*dx;
                if((dy>0 && cross<=0) || (dy<0 && cross>=0))winding+=dy>0?1:-1;
            }
        }
        if(!p.stroke)covered=p.rule==2 ? (winding&1)!=0 : winding!=0;
        if(covered) {
            const size_t offset=p.fb_offset+size_t(p.screen_height-1-y)*p.stride+x*4;
            memcpy(frame+offset,&p.colour,4);
        }
    }
}
}
