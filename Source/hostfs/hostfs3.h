// SPDX-License-Identifier: CDDL-1.0
// Copyright (c) 2026 Martin Eastwood
// Part of IyonixVM. See LICENSE and PROVENANCE.md for provenance rules.
//
// HostFS3 - the HOST half of the paravirtual filing system.
//
// The guest half is Sources/FileSys/HostFS3 (an Apache-2.0 RISC OS module that
// registers with FileSwitch and forwards each FSEntry_* call to SWI &56AC0+op).
// This class implements those 8 SWIs against a directory on the Mac, so the
// guest gets a real filing system with no disc controller and no image file.
//
// Register conventions are from the RISC OS 3 PRM, "Writing a filing system"
// (riscos.com/support/developers/prm/writefs.html) - the FSEntry_* sections.
// They are NOT guessed: every op below cites the entry it implements.
//
// Filename mapping (the long-standing HostFS convention):
//   RISC OS  $.Boot.Foo     <->  host  <root>/Boot/Foo
//   '.' is the RISC OS directory separator, '/' the host one - so they swap.
//   A host suffix ",xxx" carries the RISC OS filetype: "!Boot,feb" is an Obey
//   file of type &FEB and appears to the guest simply as "!Boot".

#ifndef CoreV5TE_HOSTFS3_H
#define CoreV5TE_HOSTFS3_H

#include "iris_cache.h"
#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

namespace corev5te {

class ARM;

class HostFS3 {
public:
    // SWI chunk the guest module traps to (must match HostFS3Trap in the
    // module source). op = swi - kSwiBase, matching FileSwitch's own numbering.
    static constexpr uint32_t kSwiBase = 0x56AC0;
    static constexpr uint32_t kNumOps  = 8;

    // Serve this host directory as the filing system root ($).
    void set_root(const std::string &path) { root_ = path; iris_cache_ = {}; }
    const std::string &root() const { return root_; }
    bool enabled() const { return !root_.empty(); }

    // Handle a SWI. Returns true if it was ours (and the CPU should NOT take
    // the SWI exception). Safe to call for every SWI.
    bool swi(uint32_t number, ARM &cpu);

    // Static trampoline for ARM::set_swi_hook.
    static bool hook(uint32_t number, ARM &cpu, void *ctx)
    { return static_cast<HostFS3 *>(ctx)->swi(number, cpu); }

private:
    // One open file. FileSwitch refers to it by the handle we hand back.
    struct OpenFile {
        bool written = false;
        FILE       *fp = nullptr;
        std::string host_path;
        uint32_t    extent = 0;   // current length
        uint32_t    alloc  = 0;   // allocated space we advertised
    };

    // --- the eight FSEntry veneers ---------------------------------------
    void op_open    (ARM &cpu);   // 0
    void op_getbytes(ARM &cpu);   // 1
    void op_putbytes(ARM &cpu);   // 2
    void op_args    (ARM &cpu);   // 3
    void op_close   (ARM &cpu);   // 4
    void op_file    (ARM &cpu);   // 5
    void op_func    (ARM &cpu);   // 6
    void op_gbpb    (ARM &cpu);   // 7

    // --- guest memory helpers (all MMU-aware via ARM::ld8/st8) -----------
    // Make every page of [addr, addr+len) present before touching it. Returns
    // false if it could not be: the CPU has then taken a data abort and this
    // whole SWI will be re-executed, so the caller must return at once having
    // changed nothing. See the implementation for why this is not optional.
    bool ensure_mapped(ARM &cpu, uint32_t addr, uint32_t len, bool for_write);
    // Setting a RISC OS filetype means renaming the host file's ",xxx" suffix,
    // because on this filing system the type IS part of the name.
    void set_host_filetype(const std::string &host_base, uint32_t type);
    std::string read_string(ARM &cpu, uint32_t addr);
    void        write_string(ARM &cpu, uint32_t addr, const std::string &s);
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    std::vector<uint8_t> transfer_;
    size_t load_stream(ARM&, FILE*, uint32_t addr, uint32_t count, bool pad);
    size_t save_stream(ARM&, FILE*, uint32_t addr, uint32_t count);
    void        write_bytes(ARM &cpu, uint32_t addr, const uint8_t *p, size_t n);
    void        read_bytes(ARM &cpu, uint32_t addr, uint8_t *p, size_t n);
    void        write_word(ARM &cpu, uint32_t addr, uint32_t v);

    // --- path / metadata helpers -----------------------------------------
    // Map a RISC OS pathname to a host path. Returns false if it escapes root.
    bool  to_host(const std::string &riscos, std::string &out) const;
    // Find the on-disc file for a RISC OS name, resolving any ",xxx" suffix.
    bool  read_path(const std::string &, std::string &, uint32_t &) const;
    bool  resolve(const std::string &host_base, std::string &found,
                  uint32_t &type) const;
    // Catalogue info for a host path. type_out: 0 none, 1 file, 2 directory.
    void  stat_object(const std::string &host_path, uint32_t &type_out,
                      uint32_t &load, uint32_t &exec, uint32_t &len,
                      uint32_t &attr) const;

    // Set by ensure_mapped() when it had to take a data abort: the CPU is at the
    // abort vector, not in our SWI any more, so swi() must leave its state alone.
    bool faulted_ = false;

    IrisCache iris_cache_;
    std::string root_;
#if defined(__APPLE__) || defined(_WIN32)
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Bounded spelling hints. Never retain open files, file metadata,
    // directory misses or guest addresses across filing system calls.
    struct Spellings {
        uint64_t device, inode;
        int64_t mt, mn, ct, cn;
        std::map<std::string,std::string> names;
    };
    mutable std::map<std::string,Spellings> spellings_;
#endif
    std::map<uint32_t, OpenFile> files_;
    uint32_t next_handle_ = 1;
    std::string cwd_ = "$";        // guest's current directory, RISC OS form
};

} // namespace corev5te

#endif // CoreV5TE_HOSTFS3_H
