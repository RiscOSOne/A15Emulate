// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
#pragma once
#include <windows.h>
#undef far
#undef near
#include <cstring>
#include <cstdint>
namespace corev5te {
// Windows on ARM64. The CPU thread owns the cache. Only the executable
// mapping is used for entry points, including directly chained blocks.
class JitBuffer {
    HANDLE section_ = nullptr;
    uint8_t *rw_ = nullptr, *rx_ = nullptr;
    size_t size_, used_ = 0;
public:
    explicit JitBuffer(size_t bytes = 64u << 20) : size_(bytes) {
        section_ = CreateFileMappingW(INVALID_HANDLE_VALUE,nullptr,PAGE_EXECUTE_READWRITE,
                                      DWORD(bytes >> 32),DWORD(bytes),nullptr);
        if (!section_) return;
        rw_ = static_cast<uint8_t*>(MapViewOfFile(section_,FILE_MAP_WRITE|FILE_MAP_READ,0,0,bytes));
        rx_ = static_cast<uint8_t*>(MapViewOfFile(section_,FILE_MAP_EXECUTE|FILE_MAP_READ,0,0,bytes));
    }
    JitBuffer(const JitBuffer&)=delete;
    JitBuffer& operator=(const JitBuffer&)=delete;
    ~JitBuffer() {
        if(rx_) UnmapViewOfFile(rx_);
        if(rw_) UnmapViewOfFile(rw_);
        if(section_) CloseHandle(section_);
    }
    bool ok() const { return rw_ && rx_; }
    size_t remaining() const { return size_-used_; }
    void reset() { used_=0; }
    void *commit(const uint32_t* words, size_t count) {
        if(!ok() || !count || count>remaining()/4) return nullptr;
        auto start=rx_+used_;
        std::memcpy(rw_+used_,words,count*4);
        if(!FlushInstructionCache(GetCurrentProcess(),start,count*4)) return nullptr;
        used_+=count*4;
        return start;
    }
};
}
