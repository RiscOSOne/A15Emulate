// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
#include "display.h"
#include <shellapi.h>
#ifdef A15_USB
#include <commctrl.h>
#endif
#include <memory>
#include <cstdio>
#if !defined(_WIN32) || !defined(__aarch64__) || defined(__arm64ec__)
#error A15Emulate for Windows requires native ARM64
#endif
namespace a15win {
constexpr int restartId=101, screenId=102, quitId=103, folderId=104, ramId=200;
constexpr unsigned memory[]={1024,1536,2048,3072,4096};
struct Desktop {
    Guest& guest;
    Display display;
    Frame frame;
    HWND window=nullptr;
    HMENU menu=nullptr;
    bool fullscreen=false;
    WINDOWPLACEMENT placement{};
    LONG_PTR style=0;
    bool held[128]{}, mouse[3]{};
    int wheel=0;
    explicit Desktop(Guest& g):guest(g) {}
    void release() {
        for(int i=0;i<128;i++) if(held[i]) { guest.machine.hal().push_key(false,i); held[i]=false; }
        for(int i=0;i<3;i++) if(mouse[i]) { guest.machine.hal().push_pointer_button(i,false); mouse[i]=false; }
    }
    void full() {
        if(!fullscreen) {
            placement.length=sizeof placement;
            GetWindowPlacement(window,&placement);
            style=GetWindowLongPtrW(window,GWL_STYLE);
            MONITORINFO monitor{}; monitor.cbSize=sizeof monitor;
            GetMonitorInfoW(MonitorFromWindow(window,MONITOR_DEFAULTTONEAREST),&monitor);
            auto r=monitor.rcMonitor;
            SetMenu(window,nullptr);
            SetWindowLongPtrW(window,GWL_STYLE,style&~WS_OVERLAPPEDWINDOW);
            SetWindowPos(window,HWND_TOP,r.left,r.top,r.right-r.left,r.bottom-r.top,SWP_FRAMECHANGED);
        } else {
            SetWindowLongPtrW(window,GWL_STYLE,style);
            SetMenu(window,menu); SetWindowPlacement(window,&placement);
            SetWindowPos(window,nullptr,0,0,0,0,SWP_FRAMECHANGED|SWP_NOSIZE|SWP_NOMOVE|SWP_NOZORDER);
        }
        fullscreen=!fullscreen;
    }
    void pointer(LPARAM l) {
        auto rect=bounds(window,frame);
        if(!frame.width || rect.right==rect.left || rect.bottom==rect.top) return;
        int x=MulDiv(GET_X_LPARAM(l)-rect.left,frame.width,rect.right-rect.left);
        int y=MulDiv(GET_Y_LPARAM(l)-rect.top,frame.height,rect.bottom-rect.top);
        guest.machine.hal().push_pointer_move(std::clamp(x,0,int(frame.width)-1)*2,
                                    (int(frame.height)-1-std::clamp(y,0,int(frame.height)-1))*2);
    }
    LRESULT event(UINT m,WPARAM w,LPARAM l) {
        auto& hal=guest.machine.hal();
        switch(m) {
        case WM_TIMER:
#ifdef A15_USB
            if(w==2){
                a15usb::bridge().tick([this](const char* label){
                    release();
                    std::wstring text(label,label+strlen(label));
                    text+=L"\nHost keeps the device in Windows. A15 requires a compatible guest driver.";
                    TASKDIALOG_BUTTON buttons[]={{101,L"Host"},{102,L"A15"}};
                    TASKDIALOGCONFIG cfg{};cfg.cbSize=sizeof(cfg);cfg.hwndParent=window;
                    cfg.dwFlags=TDF_ALLOW_DIALOG_CANCELLATION;
                    cfg.pszWindowTitle=L"A15Emulate";
                    cfg.pszMainInstruction=L"Where should this USB device connect?";
                    cfg.pszContent=text.c_str();cfg.cButtons=2;cfg.pButtons=buttons;cfg.nDefaultButton=101;
                    int chosen=0;
                    return SUCCEEDED(TaskDialogIndirect(&cfg,&chosen,nullptr,nullptr)) && chosen==102;
                },[this](const char* why){
                    std::string text="A15 could not claim the USB device. Check the Windows driver and device access. ";
                    MessageBoxA(window,(text+why).c_str(),"A15Emulate USB",MB_ICONWARNING);
                });
                return 0;
            }
#endif
            if(guest.failed) {
                KillTimer(window,1);
                MessageBoxW(window,L"Guest execution stopped unexpectedly.",L"A15Emulate",MB_ICONERROR);
                DestroyWindow(window);
            } else if(!IsIconic(window) && guest.fetch(frame)) InvalidateRect(window,nullptr,FALSE);
            return 0;
        case WM_PAINT: {
            PAINTSTRUCT ps{}; HDC dc=BeginPaint(window,&ps); display.paint(window,dc,frame); EndPaint(window,&ps);
            return 0;
        }
        case WM_SIZE:InvalidateRect(window,nullptr,FALSE); return 0;
        case WM_DPICHANGED: {
            RECT r=*reinterpret_cast<RECT*>(l);
            SetWindowPos(window,nullptr,r.left,r.top,r.right-r.left,r.bottom-r.top,SWP_NOZORDER|SWP_NOACTIVATE);
            return 0;
        }
        case WM_ERASEBKGND:return 1;
        case WM_SETCURSOR:
            if(LOWORD(l)==HTCLIENT && frame.width && GetForegroundWindow()==window) {
                SetCursor(nullptr); return TRUE;
            }
            break;
        case WM_MOUSEMOVE:pointer(l);return 0;
        case WM_LBUTTONDOWN:case WM_RBUTTONDOWN:case WM_MBUTTONDOWN:
        case WM_LBUTTONUP:case WM_RBUTTONUP:case WM_MBUTTONUP: {
            bool down=m==WM_LBUTTONDOWN || m==WM_RBUTTONDOWN || m==WM_MBUTTONDOWN;
            unsigned i=m==WM_LBUTTONDOWN || m==WM_LBUTTONUP?0:m==WM_MBUTTONDOWN || m==WM_MBUTTONUP?1:2;
            if(down) { SetFocus(window); SetCapture(window); }
            pointer(l); mouse[i]=down; hal.push_pointer_button(i,down);
            if(!mouse[0] && !mouse[1] && !mouse[2]) ReleaseCapture();
            return 0;
        }
        case WM_CAPTURECHANGED:
            for(int i=0;i<3;i++) if(mouse[i]) { mouse[i]=false; hal.push_pointer_button(i,false); }
            return 0;
        case WM_MOUSEWHEEL:
            wheel+=GET_WHEEL_DELTA_WPARAM(w);
            while(std::abs(wheel)>=WHEEL_DELTA) {
                int k=wheel>0?0x59:0x63;
                if(!held[k]) { hal.push_key(true,k); hal.push_key(false,k); }
                wheel+=wheel>0?-WHEEL_DELTA:WHEEL_DELTA;
            }
            return 0;
        case WM_KILLFOCUS:case WM_ENTERMENULOOP:release();return 0;
        case WM_SYSKEYDOWN:case WM_KEYDOWN:case WM_KEYUP:case WM_SYSKEYUP: {
            bool down=m==WM_KEYDOWN || m==WM_SYSKEYDOWN;
            bool alt=l&(1LL<<29);
            if(alt && w==VK_F4) break;
            if(down && (l&(1LL<<30))) return 0;
            if(alt && w==VK_RETURN) { if(down) { release(); full(); } return 0; }
            int k=guest_key(w,l);
            if(k>=0 && held[k]!=down) { held[k]=down; hal.push_key(down,k); }
            return 0;
        }
        case WM_COMMAND: {
            unsigned id=LOWORD(w);
#ifdef A15_USB
            if(id==restartId || id==105)a15usb::bridge().release();
            if(id==105)return 0;
#endif
            if(id==restartId) { release(); guest.reset=true; }
            if(id==screenId) full();
            if(id==folderId) ShellExecuteW(window,L"open",L"HostFS",nullptr,nullptr,SW_SHOWNORMAL);
            if(id==quitId) SendMessageW(window,WM_CLOSE,0,0);
            if(id>=ramId && id<ramId+std::size(memory)) {
                auto value=std::to_wstring(memory[id-ramId]);
                if(WritePrivateProfileStringW(L"A15Emulate",L"MemoryMiB",value.c_str(),L".\\A15Emulate.ini"))
                    CheckMenuRadioItem(menu,ramId,ramId+std::size(memory)-1,id,MF_BYCOMMAND);
                else MessageBoxW(window,L"Unable to save the memory setting.",L"A15Emulate",MB_ICONERROR);
            }
            return 0;
        }
        case WM_DESTROY:
            KillTimer(window,1); release();
            if(fullscreen) DestroyMenu(menu);
            PostQuitMessage(guest.failed?1:0); return 0;
        }
        return DefWindowProcW(window,m,w,l);
    }
    static LRESULT CALLBACK route(HWND hwnd,UINT m,WPARAM w,LPARAM l) {
        auto self=reinterpret_cast<Desktop*>(GetWindowLongPtrW(hwnd,GWLP_USERDATA));
        if(m==WM_NCCREATE) {
            self=static_cast<Desktop*>(reinterpret_cast<CREATESTRUCTW*>(l)->lpCreateParams);
            self->window=hwnd; SetWindowLongPtrW(hwnd,GWLP_USERDATA,reinterpret_cast<LONG_PTR>(self));
        }
        return self?self->event(m,w,l):DefWindowProcW(hwnd,m,w,l);
    }
    int run(HINSTANCE app,int cmd,unsigned mb) {
        WNDCLASSW c{}; c.hInstance=app; c.lpfnWndProc=route; c.lpszClassName=L"A15Emulate";
        c.hCursor=LoadCursorW(nullptr,IDC_ARROW); c.hIcon=LoadIconW(app,MAKEINTRESOURCEW(1));
        if(!RegisterClassW(&c)) throw std::runtime_error("Cannot register the desktop window.");
        menu=CreateMenu();
        auto machine=CreatePopupMenu(),ram=CreatePopupMenu();
        AppendMenuW(menu,MF_POPUP,UINT_PTR(machine),L"&Machine");
        AppendMenuW(machine,MF_STRING,restartId,L"&Reset");
        AppendMenuW(machine,MF_STRING,screenId,L"&Full screen\tAlt+Enter");
        AppendMenuW(machine,MF_STRING,folderId,L"&Open HostFS");
        for(unsigned i=0;i<std::size(memory);++i) {
            auto name=std::to_wstring(memory[i])+L" MiB";
            AppendMenuW(ram,MF_STRING|(memory[i]==mb?MF_CHECKED:0),ramId+i,name.c_str());
        }
        AppendMenuW(machine,MF_POPUP,UINT_PTR(ram),L"&Memory on next launch");
        AppendMenuW(machine,MF_SEPARATOR,0,nullptr); AppendMenuW(machine,MF_STRING,quitId,L"E&xit\tAlt+F4");
        int width=std::min(1600,GetSystemMetrics(SM_CXSCREEN)*9/10);
        width=std::min(width,GetSystemMetrics(SM_CYSCREEN)*14/10);
        RECT r{0,0,width,width*9/16}; AdjustWindowRect(&r,WS_OVERLAPPEDWINDOW,TRUE);
        if(!CreateWindowExW(0,c.lpszClassName,L"A15Emulate  |  RISC OS 5",WS_OVERLAPPEDWINDOW,
            CW_USEDEFAULT,CW_USEDEFAULT,r.right-r.left,r.bottom-r.top,nullptr,menu,app,this))
            throw std::runtime_error("Cannot open the desktop window.");
#ifdef A15_USB
        AppendMenuW(machine,MF_STRING,105,L"Return USB devices to &Host");
        SetTimer(window,2,750,nullptr);
        SendMessageW(window,WM_TIMER,2,0);
#endif
        ShowWindow(window,cmd); SetTimer(window,1,16,nullptr);
        MSG msg{};
        while(GetMessageW(&msg,nullptr,0,0)>0) DispatchMessageW(&msg);
        return int(msg.wParam);
    }
};
}

namespace a15win {
static void require(bool ok,const char* message) { if(!ok) throw std::runtime_error(message); }
static void selftest(FILE* log) {
    corev5te::JitBuffer code(65536);
    require(code.ok(),"JIT memory unavailable");
    for(uint32_t i:{15u,531u}) {
        code.reset();
        const uint32_t routine[]={0x52800000u|(i<<5),0xd65f03c0u};
        auto run=reinterpret_cast<unsigned(*)()>(code.commit(routine,2));
        require(run && run()==i,"ARM64 JIT reuse failed");
    }
    for(auto name:{"~CDReinit","LPT1","a:b",".","a?b","a\\b","trailing ","name."})
        require(riscos_leaf(windows_leaf(name))==name,"HostFS name conversion failed");
    require(!permitted_path("HostFS/../riscos.rom"),"HostFS parent accepted");
    require(guest_key('A',0)==0x3c && guest_key(VK_F12,0)==12,"Keyboard mapping failed");
    fprintf(log,"PASS ARM64 JIT execute and reuse, filename round trips, key map\n");
    auto dir=corev5te::opendir("HostFS");
    require(dir!=nullptr,"Cannot enumerate HostFS");
    bool boot=false;
    while(auto e=corev5te::readdir(dir)) if(e->d_name=="!Boot") boot=true;
    corev5te::closedir(dir);
    require(boot,"HostFS !Boot absent");
    struct corev5te::stat st{};
    require(!corev5te::stat("HostFS/!Boot/!Run,feb",&st) && st.st_size>0,"Cannot stat !Boot.!Run");
    fprintf(log,"PASS HostFS enumeration, typed startup file %lld bytes\n",(long long)st.st_size);
    corev5te::net::Nat network;
    network.service(1);
    fprintf(log,"PASS NAT construction and service\n"); fflush(log);
}
static int smoke(Guest& guest,FILE* log) {
    Frame frame;
    auto start=GetTickCount64();
    uint64_t since=0;
    while(GetTickCount64()-start<120000) {
        Sleep(30);
        if(guest.failed) break;
        guest.fetch(frame);
        if(frame.width==1920 && frame.height==1080 && guest.polls>1000) {
            if(!since) since=GetTickCount64();
            if(GetTickCount64()-since>5000) {
                bool varied=false;
                for(size_t p=4;p+3<frame.pixels.size();p+=124)
                    if(memcmp(&frame.pixels[p],frame.pixels.data(),3)) { varied=true; break; }
                if(!varied) continue;
                BITMAPFILEHEADER fh{}; fh.bfType=0x4d42;
                fh.bfOffBits=sizeof(fh)+sizeof(BITMAPINFOHEADER); fh.bfSize=fh.bfOffBits+DWORD(frame.pixels.size());
                BITMAPINFOHEADER bi{sizeof bi,LONG(frame.width),-LONG(frame.height),1,32,BI_RGB,0,0,0,0,0};
                auto file=std::fopen("A15Smoke.bmp","wb");
                require(file,"Cannot create smoke test image");
                bool ok=std::fwrite(&fh,sizeof fh,1,file)==1 && std::fwrite(&bi,sizeof bi,1,file)==1 &&
                    std::fwrite(frame.pixels.data(),frame.pixels.size(),1,file)==1;
                require(!std::fclose(file)&&ok,"Cannot write smoke test image");
                fprintf(log,"PASS 1920x1080, %llu input polls, %zu MiB mapped. Inspect A15Smoke.bmp for desktop state.\n",
                        (unsigned long long)guest.polls.load(),guest.machine.ram_bytes()>>20);
                return 0;
            }
        } else since=0;
    }
    fprintf(log,"FAIL mode %u x %u, %llu polls\n",frame.width,frame.height,(unsigned long long)guest.polls.load());
    return 3;
}
}
int WINAPI wWinMain(HINSTANCE app,HINSTANCE,PWSTR args,int cmd) {
    using namespace a15win;
    wchar_t location[32768]{};
    auto len=GetModuleFileNameW(nullptr,location,std::size(location));
    if(!len || len>=std::size(location) || !wcsrchr(location,L'\\')) return 2;
    wcsrchr(location,L'\\')[1]=0;
    if(!SetCurrentDirectoryW(location)) return 2;
    auto lock=CreateFileW(L"A15Emulate.lock",GENERIC_READ|GENERIC_WRITE,0,nullptr,OPEN_ALWAYS,
                          FILE_ATTRIBUTE_TEMPORARY|FILE_FLAG_DELETE_ON_CLOSE,nullptr);
    if(lock==INVALID_HANDLE_VALUE) {
        MessageBoxW(nullptr,L"Use a writable folder and open only one copy per desktop.",L"A15Emulate",MB_ICONERROR);
        return 2;
    }
    bool test=!wcscmp(args,L"--selftest"), boot=!wcscmp(args,L"--smoke");
    auto log=std::fopen(test||boot?"A15Test.log":"A15Emulate.log","wb");
    if(!log) { CloseHandle(lock); return 2; }
    int result=1;
    HRESULT com=CoInitializeEx(nullptr,COINIT_APARTMENTTHREADED);
    try {
        _putenv_s("IYONIXVM_NETWORK","nat");
        if(test||boot) selftest(log);
        if(test) result=0;
        else {
            if(GetFileAttributesW(L"nvram.bin")==INVALID_FILE_ATTRIBUTES)
                require(CopyFileW(L"coreV7-default-cmos.bin",L"nvram.bin",TRUE),"Cannot initialise CMOS.");
            auto mb=GetPrivateProfileIntW(L"A15Emulate",L"MemoryMiB",4096,L".\\A15Emulate.ini");
            if(std::find(std::begin(memory),std::end(memory),mb)==std::end(memory)) mb=4096;
            fprintf(log,"A15Emulate native ARM64, memory %u MiB\n",mb); fflush(log);
            auto guest=std::make_unique<Guest>(mb);
            if(boot) result=smoke(*guest,log);
            else {
                Desktop ui(*guest); result=ui.run(app,cmd,mb);
                fprintf(log,"Last renderer %s\n",ui.display.target?(ui.display.hardware?"Direct2D hardware":"Direct2D software"):"GDI");
            }
        }
    } catch(const std::exception& ex) {
        fprintf(log,"FAIL %s\n",ex.what());
        if(!test && !boot) MessageBoxA(nullptr,ex.what(),"A15Emulate",MB_ICONERROR);
    }
    if(SUCCEEDED(com)) CoUninitialize();
    std::fclose(log); CloseHandle(lock);
    return result;
}
