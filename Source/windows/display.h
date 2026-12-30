// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
#pragma once
#include "guest.h"
#include <d2d1.h>
#include <windowsx.h>
#include <algorithm>
namespace a15win {
inline RECT bounds(HWND window, const Frame& frame) {
    RECT client{};
    GetClientRect(window,&client);
    if(!frame.width || !frame.height) return client;
    double ratio=std::min(double(client.right)/frame.width,double(client.bottom)/frame.height);
    LONG w=LONG(frame.width*ratio+.5), h=LONG(frame.height*ratio+.5);
    LONG x=(client.right-w)/2,y=(client.bottom-h)/2;
    return RECT{x,y,x+w,y+h};
}
struct Display {
    ID2D1Factory* factory=nullptr;
    ID2D1HwndRenderTarget* target=nullptr;
    ID2D1Bitmap* bitmap=nullptr;
    uint64_t uploaded=0;
    bool hardware=false;
    Display() { D2D1CreateFactory(D2D1_FACTORY_TYPE_SINGLE_THREADED,&factory); }
    Display(const Display&)=delete;
    Display& operator=(const Display&)=delete;
    void drop() {
        if(bitmap) bitmap->Release();
        if(target) target->Release();
        target=nullptr; bitmap=nullptr; uploaded=0;
    }
    ~Display() { drop(); if(factory) factory->Release(); }
    bool render(HWND w,const Frame& f,RECT dst) {
        if(!factory || f.pixels.empty()) return false;
        RECT r{}; GetClientRect(w,&r);
        auto size=D2D1::SizeU(r.right,r.bottom);
        if(!size.width || !size.height) return true;
        if(!target) {
            auto params=D2D1::HwndRenderTargetProperties(w,size);
            for(auto mode:{D2D1_RENDER_TARGET_TYPE_HARDWARE,D2D1_RENDER_TARGET_TYPE_SOFTWARE}) {
                auto props=D2D1::RenderTargetProperties(mode);
                props.dpiX=props.dpiY=96;
                if(SUCCEEDED(factory->CreateHwndRenderTarget(props,params,&target))) {
                    hardware=mode==D2D1_RENDER_TARGET_TYPE_HARDWARE; break;
                }
            }
            if(!target) return false;
        }
        auto prior=target->GetPixelSize();
        if((prior.width!=size.width || prior.height!=size.height) && FAILED(target->Resize(size))) return false;
        if(bitmap && (bitmap->GetPixelSize().width!=f.width || bitmap->GetPixelSize().height!=f.height)) {
            bitmap->Release(); bitmap=nullptr;
        }
        if(!bitmap) {
            auto props=D2D1::BitmapProperties(D2D1::PixelFormat(DXGI_FORMAT_B8G8R8A8_UNORM,D2D1_ALPHA_MODE_IGNORE));
            if(FAILED(target->CreateBitmap(D2D1::SizeU(f.width,f.height),f.pixels.data(),f.width*4,props,&bitmap)))
                return false;
        } else if(uploaded!=f.serial && FAILED(bitmap->CopyFromMemory(nullptr,f.pixels.data(),f.width*4))) return false;
        uploaded=f.serial;
        target->BeginDraw(); target->Clear(D2D1::ColorF(0.f,0.f,0.f));
        auto rect=D2D1::RectF(float(dst.left),float(dst.top),float(dst.right),float(dst.bottom));
        auto filter=UINT(dst.right-dst.left)==f.width?D2D1_BITMAP_INTERPOLATION_MODE_NEAREST_NEIGHBOR:
                                                        D2D1_BITMAP_INTERPOLATION_MODE_LINEAR;
        target->DrawBitmap(bitmap,rect,1.f,filter);
        return SUCCEEDED(target->EndDraw());
    }
    void paint(HWND w,HDC dc,const Frame& f) {
        auto dst=bounds(w,f);
        if(render(w,f,dst)) return;
        drop();
        RECT r{}; GetClientRect(w,&r); FillRect(dc,&r,(HBRUSH)GetStockObject(BLACK_BRUSH));
        if(f.pixels.empty()) return;
        BITMAPINFO bi{};
        bi.bmiHeader={sizeof(BITMAPINFOHEADER),LONG(f.width),-LONG(f.height),1,32,BI_RGB,0,0,0,0,0};
        SetStretchBltMode(dc,HALFTONE); SetBrushOrgEx(dc,0,0,nullptr);
        StretchDIBits(dc,dst.left,dst.top,dst.right-dst.left,dst.bottom-dst.top,0,0,f.width,f.height,
                      f.pixels.data(),&bi,DIB_RGB_COLORS,SRCCOPY);
    }
};
inline int guest_key(WPARAM vk,LPARAM flags) {
    static constexpr int letters[]={0x3c,0x52,0x50,0x3e,0x29,0x3f,0x40,0x41,0x2e,0x42,0x43,0x44,0x54,
        0x53,0x2f,0x30,0x27,0x2a,0x3d,0x2b,0x2d,0x51,0x28,0x4f,0x2c,0x4e};
    static constexpr int keypad[]={0x65,0x5a,0x5b,0x5c,0x48,0x49,0x4a,0x37,0x38,0x39};
    if(vk>='A' && vk<='Z') return letters[vk-'A'];
    if(vk>='0' && vk<='9') return vk=='0'?0x1a:0x10+int(vk-'0');
    if(vk>=VK_F1 && vk<=VK_F12) return int(vk-VK_F1)+1;
    if(vk>=VK_NUMPAD0 && vk<=VK_NUMPAD9) return keypad[vk-VK_NUMPAD0];
    bool ext=(flags&(1<<24))!=0;
    switch(vk) {
    case VK_ESCAPE:return 0; case VK_SPACE:return 0x5f; case VK_TAB:return 0x26;
    case VK_RETURN:return ext?0x67:0x47; case VK_BACK:return 0x1e;
    case VK_SHIFT:return ((flags>>16)&255)==0x36?0x58:0x4c;
    case VK_CONTROL:return ext?0x61:0x3b; case VK_MENU:return ext?0x60:0x5e;
    case VK_LWIN:return 0x68; case VK_RWIN:return 0x69; case VK_CAPITAL:return 0x5d;
    case VK_LEFT:return 0x62; case VK_RIGHT:return 0x64; case VK_UP:return 0x59; case VK_DOWN:return 0x63;
    case VK_DELETE:return 0x34; case VK_INSERT:return 0x1f; case VK_HOME:return 0x20;
    case VK_END:return 0x35; case VK_PRIOR:return 0x21; case VK_NEXT:return 0x36;
    case VK_OEM_PERIOD:return 0x56; case VK_OEM_COMMA:return 0x55; case VK_OEM_2:return 0x57;
    case VK_OEM_1:return 0x45; case VK_OEM_7:return 0x46; case VK_OEM_MINUS:return 0x1b;
    case VK_OEM_PLUS:return 0x1c; case VK_OEM_4:return 0x31; case VK_OEM_6:return 0x32;
    case VK_OEM_5:case VK_OEM_102:return 0x33; case VK_OEM_3:case VK_OEM_8:return 0x10;
    case VK_ADD:return 0x4b; case VK_SUBTRACT:return 0x3a; case VK_MULTIPLY:return 0x24;
    case VK_DIVIDE:return 0x23; case VK_DECIMAL:return 0x66; case VK_NUMLOCK:return 0x22;
    default:return -1;
    }
}
}
