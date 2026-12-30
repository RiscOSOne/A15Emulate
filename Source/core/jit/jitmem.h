// SPDX-License-Identifier: CDDL-1.0
// Copyright (c) 2026 Martin Eastwood
// Part of IyonixVM. See LICENSE and PROVENANCE.md for provenance rules.
// CoreV5TE - JIT executable-memory buffer (Apple Silicon / arm64 macOS).
//
// A bump-allocated MAP_JIT region that translated blocks are copied into. On
// Apple Silicon a JIT page is either writable or executable per-thread (W^X),
// toggled with pthread_jit_write_protect_np(); we assemble a block into a plain
// std::vector<uint32_t> first, then commit() copies it in under a brief write
// window and hands back an executable function pointer.
//
// From Apple's "Porting Just-In-Time Compilers to Apple Silicon" docs.
#pragma once
#include <cstdint>
#include <cstddef>
#ifdef _WIN32
#include "../../windows/jit_buffer.h"
#else
#include <sys/mman.h>
#include <pthread.h>
#include <libkern/OSCacheControl.h>

namespace corev5te {

class JitBuffer {
public:
    explicit JitBuffer(size_t bytes = 64u << 20) : cap_(bytes) {
        mem_ = static_cast<uint8_t*>(mmap(nullptr, cap_,
                   PROT_READ | PROT_WRITE | PROT_EXEC,
                   MAP_PRIVATE | MAP_ANON | MAP_JIT, -1, 0));
        if (mem_ == MAP_FAILED) mem_ = nullptr;
    }
    ~JitBuffer() { if (mem_) munmap(mem_, cap_); }

    bool ok() const { return mem_ != nullptr; }

    // Space remaining; a translator checks this and flushes (reset) when low.
    size_t remaining() const { return cap_ - used_; }

    // Copy `n` code words into the buffer, returning the entry pointer (nullptr
    // if out of room). Handles the W^X toggle and I-cache invalidation.
    void* commit(const uint32_t* code, size_t n) {
        size_t bytes = n * 4;
        if (used_ + bytes > cap_) return nullptr;
        uint8_t* dst = mem_ + used_;
        pthread_jit_write_protect_np(0);            // -> writable
        for (size_t i = 0; i < n; i++)
            reinterpret_cast<uint32_t*>(dst)[i] = code[i];
        pthread_jit_write_protect_np(1);            // -> executable
        sys_icache_invalidate(dst, bytes);
        used_ += bytes;
        return dst;
    }

    // Drop all compiled code (used on a coarse cache flush).
    void reset() { used_ = 0; }

private:
    uint8_t* mem_ = nullptr;
    size_t   cap_ = 0;
    size_t   used_ = 0;
};

} // namespace corev5te

#endif
