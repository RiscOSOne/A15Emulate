// SPDX-License-Identifier: CDDL-1.0
// Copyright (c) 2026 Martin Eastwood
// Part of IyonixVM. See LICENSE and PROVENANCE.md for provenance rules.
//
// HostFS3 host side. See hostfs3.h for the contract and the PRM citations.
//
// Deliberate simplification for bring-up: this implementation NEVER returns a
// RISC OS error. Returning one means handing FileSwitch a pointer to an error
// block, which would need a guest-writable scratch buffer we do not own. Every
// documented "failure" here is expressed instead through the PRM's own
// non-error channels - FSEntry_File 5 object type 0 ("not found"),
// FSEntry_Func 14/15/19 with R3=0 and R4=-1, FSEntry_Open with R1=0. Those are
// all explicitly valid returns, so FileSwitch produces the right user-visible
// error itself.

#include "hostfs3.h"

#include "../core/arm/arm.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#ifndef _WIN32
#include <dirent.h>
#endif
#include <fcntl.h>
#include <cerrno>
#include <sys/stat.h>
#ifndef _WIN32
#include <sys/statvfs.h>
#endif
#include <unistd.h>
#include <ctime>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif

namespace corev5te {
#ifdef _WIN32
static const auto fs_seek=&_fseeki64;
static const auto fs_tell=&_ftelli64;
#else
static const auto fs_seek=&fseeko;
static const auto fs_tell=&ftello;
#endif

static const bool g_fstrace = getenv("CoreV5TE_FSTRACE") != nullptr;

// HostFS3 has no removable medium on which FileSwitch could store a boot
// option. Keep it as part of the emulated filing-system state and expose the
// normal FSEntry_Func 27/28 interface. RISC OS asks this during power-on;
// returning zero made it stop before !Boot and forced the front-end to type a
// command at the supervisor prompt. The platform default is desktop boot (2).
static uint32_t g_boot_option = 2;

// RISC OS dates are centiseconds since 00:00:00 1st Jan 1900, held as a 5-byte
// value: the low 4 bytes in the execution address, the top byte in the low byte
// of the load address (PRM, FileSwitch: "File types and date stamps").
static constexpr uint64_t kEpoch1900to1970 = 2208988800ull;

// Case-insensitive string equality - RISC OS filenames ignore case.
static bool ieq(const std::string &a, const std::string &b)
{
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); i++)
        if (tolower((unsigned char) a[i]) != tolower((unsigned char) b[i])) return false;
    return true;
}

// Host metadata that must never be visible to the guest.
//
// This is not tidiness, it is a crash fix. RISC OS's PreDesk boot stage runs
// EVERY file in Choices.Boot.PreDesk, and macOS drops a binary .DS_Store into
// every directory the Finder has ever looked at. The guest duly loaded that
// blob and branched into it, which is where the stream of "Internal error:
// abort on instruction fetch at &80000013" came from - &80000013 is not code,
// it is whatever word the junk happened to leave in the PC.
//
// A leading '.' cannot appear in a legal RISC OS leafname anyway ('.' is the
// directory separator), so anything starting with one is host-side metadata by
// definition: .DS_Store, ._AppleDouble sidecars, .Spotlight-V100, .fseventsd,
// .Trashes, .localized, and the . / .. entries themselves.
static bool is_host_metadata(const std::string &leaf)
{
    if (leaf.empty()) return true;
    // UNIXFont uses a real, meaningful sidecar named ".uuid".  It is not
    // Finder metadata and must be visible to RISC OS (the directory mapper
    // presents its leading dot as the usual leading slash in a leafname).
    if (leaf.size() == 5 && leaf[0] == '.' &&
        tolower((unsigned char)leaf[1]) == 'u' &&
        tolower((unsigned char)leaf[2]) == 'u' &&
        tolower((unsigned char)leaf[3]) == 'i' &&
        tolower((unsigned char)leaf[4]) == 'd') return false;
    return leaf[0] == '.';
}

static uint32_t type_from_suffix(const std::string &leaf);

// Remove every host spelling of one logical RISC OS object.  A filetype is
// encoded as a `,xxx` sibling, so deleting only the spelling selected by
// resolve() leaves stale data behind when a file has been retyped or saved
// over.  Matching is case-insensitive, as RISC OS names are.
static bool remove_object_spelling(const std::string &host_base)
{
    size_t slash = host_base.rfind('/');
    if (slash == std::string::npos) return false;
    const std::string dir = host_base.substr(0, slash);
    const std::string leaf = host_base.substr(slash + 1);
    DIR *d = opendir(dir.c_str());
    if (!d) return false;

    std::vector<std::string> matches;
    while (struct dirent *e = readdir(d)) {
        std::string n = e->d_name;
        if (is_host_metadata(n)) continue;
        bool match = ieq(n, leaf);
        if (!match && n.size() == leaf.size() + 4 &&
            ieq(n.substr(0, leaf.size()), leaf) && n[leaf.size()] == ',') {
            match = type_from_suffix(n) != 0;
        }
        if (match) matches.push_back(dir + "/" + n);
    }
    closedir(d);

    bool removed = false;
    for (const std::string &path : matches)
        if (remove(path.c_str()) == 0) removed = true;
    return removed;
}

static bool remove_object_tree(const std::string &path)
{
    struct stat st{};
    if (lstat(path.c_str(), &st) != 0) return false;
    if (!S_ISDIR(st.st_mode)) return remove(path.c_str()) == 0;

    DIR *d = opendir(path.c_str());
    if (!d) return false;
    std::vector<std::string> children;
    while (struct dirent *e = readdir(d)) {
        std::string n = e->d_name;
        if (n == "." || n == "..") continue;
        children.push_back(path + "/" + n);
    }
    closedir(d);
    bool ok = true;
    for (const std::string &child : children)
        if (!remove_object_tree(child)) ok = false;
    if (!ok) return false;
    return rmdir(path.c_str()) == 0;
}

static uint64_t riscos_time(time_t unix_secs)
{
    return ((uint64_t) unix_secs + kEpoch1900to1970) * 100ull;
}

// ---------------------------------------------------------------------------
// guest memory helpers
// ---------------------------------------------------------------------------

// Fault in every page of a guest buffer before touching it.
//
// RISC OS 5 maps the pages of an application slot LAZILY (Kernel AMBControl,
// AMB_LazyMapIn in s/AMBControl/Options): a page of the current task's slot can
// have no page-table entry at all until something touches it, whereupon the
// kernel's data-abort handler calls AMB_LazyFixUp, maps the page, and RESTARTS
// the faulting instruction. That is normal, expected behaviour, not an error.
//
// ARM::ld8/st8 - the plain accessors the rest of this file uses - have no way to
// restart anything, so on a translation fault they silently do nothing: reads
// yield 0 and writes are discarded. An OS_File 255 load into application space
// therefore delivered only the bytes up to the first not-yet-mapped page and
// dropped the rest, with FileSwitch none the wiser. (Concretely: !Boot's
// AddSprites BASIC program DIMs a 32K block, loads !PlayIt.Sprites22 into it,
// and re-saves it through <Wimp$Scrap> for *IconSprites. 2936 of 15892 bytes
// arrived, the rest of the "sprite file" was zeros, and the Wimp merged that
// wreckage into its sprite pool - which is where SpriteExtend's 17,000
// "abort on data transfer at &FC038264" came from, reading a sprite offset word
// that was not a sprite offset word.)
//
// So touch each page first through the CPU's *aborting* access path, quoting our
// own SWI's return address. If the page is absent the CPU takes a real data
// abort, the kernel maps it in, and execution resumes at the SWI - re-running
// this entire operation. Every op that calls this must therefore probe before it
// changes anything, host-side or guest-side.
bool HostFS3::ensure_mapped(ARM &cpu, uint32_t addr, uint32_t len, bool for_write)
{
    if (len == 0) return true;

    // In the SWI hook r15 is still the SWI's pc+8, which is exactly the data
    // abort convention (the kernel's handler does SUB lr,lr,#8 to retry).
    const uint32_t ret_pc = cpu.reg(15);
    const uint32_t last   = addr + len - 1;

    for (uint32_t a = addr;; a = (a & ~0xFFFu) + 0x1000u) {
        // Read-probe, then (for a destination buffer) write the same byte back:
        // enough to fault the page in without disturbing its contents.
        uint32_t v = cpu.jit_load8(a, ret_pc);
        if (cpu.jit_take_fault()) { faulted_ = true; return false; }
        if (for_write) {
            cpu.jit_store8(a, v, ret_pc);
            if (cpu.jit_take_fault()) { faulted_ = true; return false; }
        }
        if ((a | 0xFFFu) >= last) break;
    }
    return true;
}

// FileSwitch terminates the names it passes with a control character - which
// may be NUL or CR depending on the caller - so stop at anything below space.
std::string HostFS3::read_string(ARM &cpu, uint32_t addr)
{
    std::string s;
    if (addr == 0) return s;
    for (int i = 0; i < 1024; i++) {
        uint8_t c = cpu.ld8(addr + i);
        if (c < 32) break;
        s.push_back((char) c);
    }
    return s;
}

void HostFS3::write_string(ARM &cpu, uint32_t addr, const std::string &s)
{
    if (addr == 0) return;
    for (size_t i = 0; i < s.size(); i++) cpu.st8(addr + (uint32_t) i, (uint8_t) s[i]);
    cpu.st8(addr + (uint32_t) s.size(), 0);
}

void HostFS3::write_bytes(ARM &cpu, uint32_t addr, const uint8_t *p, size_t n)
{
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Keep the fault-in pass before any I/O and use scalar bus accesses
    // where permissions, devices or code tracking preclude a whole slice.
    const unsigned slice = cpu.direct_slice_bytes();
    while (n) {
        const size_t len = std::min<size_t>(n, slice - (addr & (slice-1)));
        uint32_t pa;
        auto *dst = cpu.try_data_slice(addr, true, pa) ? cpu.bus().host_ptr_mut(pa) : nullptr;
        if (dst) {
            memcpy(dst, p, len);
            cpu.bus().jit_note_write_range(pa, uint32_t(len));
        } else {
            for (size_t i = 0; i < len; ++i) cpu.st8(addr + uint32_t(i), p[i]);
        }
        p += len;
        n -= len;
        addr += uint32_t(len);
    }
}

void HostFS3::read_bytes(ARM &cpu, uint32_t addr, uint8_t *p, size_t n)
{
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Keep the fault-in pass before any I/O and use scalar bus accesses
    // where permissions, devices or code tracking preclude a whole slice.
    const unsigned slice = cpu.direct_slice_bytes();
    while (n) {
        const size_t len = std::min<size_t>(n, slice - (addr & (slice-1)));
        uint32_t pa;
        const auto *src = cpu.try_data_slice(addr, false, pa) ? cpu.bus().host_ptr(pa) : nullptr;
        if (src) memcpy(p, src, len);
        else for (size_t i = 0; i < len; ++i) p[i] = cpu.ld8(addr + uint32_t(i));
        p += len;
        n -= len;
        addr += uint32_t(len);
    }
}

void HostFS3::write_word(ARM &cpu, uint32_t addr, uint32_t v)
{
    cpu.st8(addr + 0, (uint8_t)(v        & 0xFF));
    cpu.st8(addr + 1, (uint8_t)((v >> 8)  & 0xFF));
    cpu.st8(addr + 2, (uint8_t)((v >> 16) & 0xFF));
    cpu.st8(addr + 3, (uint8_t)((v >> 24) & 0xFF));
}

// ---------------------------------------------------------------------------
// path mapping
// ---------------------------------------------------------------------------

// RISC OS "$.Boot.Foo" -> "<root>/Boot/Foo".
// '.' separates directories on RISC OS and '/' on the host, so the two swap
// within each element. A leading "$" (or "@"/"&") is the root. A leading
// "HostFS3:" or "HostFS3::disc." prefix is stripped if FileSwitch left one on.
bool HostFS3::to_host(const std::string &riscos, std::string &out) const
{
    std::string p = riscos;

    // Strip a filing-system prefix if present.
    size_t colon = p.find(':');
    if (colon != std::string::npos && colon < 24) p = p.substr(colon + 1);
    while (!p.empty() && p[0] == ':') p.erase(0, 1);

    // HostFS3 presents the served directory as the platform's virtual hard
    // drive 4. Accept both the ordinary "$" spelling and the explicit
    // HostFS3::4.$ spelling used by Filer/Configure Drive; drive 4 is an
    // identity component, not a host subdirectory.
    if (p.rfind("4.$", 0) == 0) p.erase(0, 2);

    // A leading dot is meaningful in the UnixFont resource tree.  Normally a
    // RISC OS '/' inside a leaf is translated to a host '.', but the final
    // '/.uuid' is a real host directory separator followed by a dotfile; if
    // it went through the ordinary dot-splitting below, the dot would be
    // mistaken for another RISC OS directory separator and become 'uuid'.
    static constexpr const char *kUuid = "/.uuid";
    if (p.size() >= 6 && p.compare(p.size() - 6, 6, kUuid) == 0) {
        std::string parent;
        if (!to_host(p.substr(0, p.size() - 6), parent)) return false;
        out = parent + "/.uuid";
        return true;
    }

    // Split on '.' into elements.
    std::vector<std::string> parts;
    std::string cur;
    for (char c : p) {
        if (c == '.') { parts.push_back(cur); cur.clear(); }
        else            cur.push_back(c);
    }
    parts.push_back(cur);

    std::string host = root_;
    for (size_t i = 0; i < parts.size(); i++) {
        std::string e = parts[i];
        if (e.empty()) continue;
        // Root / CSD / URD markers contribute nothing to the host path.
        if (e == "$" || e == "@" || e == "&" || e == "%") continue;
        if (e == "^") {   // parent
            size_t s = host.rfind('/');
            if (s == std::string::npos || host.size() <= root_.size()) return false;
            host.erase(s);
            continue;
        }
        // Guard against escaping the served root.
        if (e == "..") return false;
        // Within an element, host '.' and RISC OS '/' swap.
        // Copyright (c) RISC OS Technologies 2026. All rights reserved.
        // FileSwitch uses a hard space inside a leaf. Preserve 0xa0 when
        // it is a continuation byte in an existing UTF-8 name.
        unsigned remaining=0;
        for (char &c : e) {
            const auto byte=static_cast<unsigned char>(c);
            if (remaining && (byte&0xc0)==0x80) { --remaining; continue; }
            remaining=byte<0xc2 || byte>0xf4 ? 0 : byte<0xe0 ? 1 : byte<0xf0 ? 2 : 3;
            if (byte==0xa0) c=' ';
            else if (c=='/') c='.';
        }
        host += "/";
#ifdef _WIN32
        if(e=="." || e=="..") return false;
        host += windows_leaf(e);
#else
        host += e;
#endif
    }
    out = host;
    return true;
}

// A host file with no ",xxx" suffix has no RISC OS filetype, and calling it
// Data is what makes a file copied in from the Mac useless: a JPEG typed &FFD
// cannot be dragged to the Pinboard, previewed, or opened by the application
// that owns it, which presents as the file being corrupt rather than mistyped.
//
// So fall back to the host's own convention and read the extension. Only
// unambiguous, well-known mappings are listed; anything not here stays Data,
// because guessing wrong is worse than not guessing (a mistyped file is handed
// to an application that will not understand it).
//
// The extension is deliberately LEFT in the RISC OS name. Stripping it would
// make "Wallpaper.jpg" appear as "Wallpaper", and a guest saving that name back
// would create "Wallpaper,c85" beside the original rather than replacing it.
// Keeping it means the mapping stays reversible.
// A trailing ",xxx" (three hex digits) is the AUTHORITATIVE RISC OS filetype -
// it is how a type is round-tripped through a host filesystem. It must be tested
// before any host-extension guesswork: "Wallpaper.jpg,c85" has a host extension
// of "jpg,c85", which matches nothing, and "RISCOSOne,aff" has no extension at
// all, so both silently degraded to Data when only the extension was consulted.
// Returns 0 if the leaf carries no valid type suffix.
static uint32_t type_from_suffix(const std::string &leaf)
{
    if (leaf.size() < 5 || leaf[leaf.size() - 4] != ',') return 0;
    uint32_t t = 0;
    for (size_t i = leaf.size() - 3; i < leaf.size(); i++) {
        char c = (char) tolower((unsigned char) leaf[i]);
        if (c >= '0' && c <= '9')      t = (t << 4) | (uint32_t)(c - '0');
        else if (c >= 'a' && c <= 'f') t = (t << 4) | (uint32_t)(c - 'a' + 10);
        else return 0;                 // not hex: a real comma in the name
    }
    return t ? t : 0;
}

static uint32_t type_from_extension(const std::string &leaf)
{
    size_t dot = leaf.rfind('.');
    if (dot == std::string::npos || dot + 1 >= leaf.size()) return 0;
    std::string ext = leaf.substr(dot + 1);
    for (char &c : ext) c = (char) tolower((unsigned char) c);

    struct Map { const char *ext; uint32_t type; };
    // The RISC OS type <-> host extension convention, as used by the VirtualRPC
    // family (its extensions.txt is the de-facto list). Two of these were wrong
    // when written from memory: zip is &DDC (Archive), not &A91, and rtf is
    // &C32, not Text.
    static const Map kMap[] = {
        // Images
        {"jpg",  0xC85}, {"jpeg", 0xC85}, {"jfif", 0xC85},
        {"png",  0xB60}, {"gif",  0x695}, {"bmp",  0x69C},
        {"tif",  0xFF0}, {"tiff", 0xFF0}, {"ico",  0x685},
        {"tga",  0x69D}, {"targa", 0x69D}, {"pcx", 0x697},
        {"pbm",  0x69E}, {"eps",  0xB2D}, {"ai",   0xB2D},
        {"wmf",  0xB2F}, {"ps",   0xFF5}, {"pdf",  0xADF},
        // RISC OS native types, which a file arriving from the Mac often
        // carries as a plain extension rather than a ",xxx" suffix.
        {"draw", 0xAFF}, {"aff",  0xAFF}, {"spr",  0xFF9}, {"ff9",  0xFF9},
        {"oby",  0xFEB}, {"obey", 0xFEB}, {"feb",  0xFEB},
        {"bas",  0xFFB}, {"ffb",  0xFFB}, {"fff",  0xFFF}, {"ffd",  0xFFD},
        // Documents and text
        {"txt",  0xFFF}, {"text", 0xFFF}, {"dat",  0xFFD},
        {"csv",  0xDFE}, {"rtf",  0xC32}, {"tex",  0x2A7}, {"tfm",  0x2AC},
        {"htm",  0xFAF}, {"html", 0xFAF}, {"htl",  0xFAF},
        {"css",  0xF79}, {"xml",  0xF80}, {"json", 0xF87},
        {"dxf",  0xDEA}, {"xls",  0xBA6},
        // Archives - all of these are Spark/Archive on RISC OS
        {"zip",  0xDDC}, {"spk",  0xDDC}, {"spark", 0xDDC}, {"arc", 0xDDC},
        {"hqx",  0xDDC}, {"zoo",  0xDDC}, {"uu",   0xDDC},
        {"gz",   0xF89}, {"tar",  0xC46},
        // Audio and video
        {"wav",  0xFB1}, {"mp3",  0x1AD}, {"mid",  0xFD4},
        {"mpg",  0xBF8}, {"mpeg", 0xBF8},
    };
    for (const Map &m : kMap)
        if (ext == m.ext) return m.type;
    return 0;
}

// A RISC OS object "Foo" may be stored on the host as "Foo" or, carrying its
// filetype, as "Foo,feb". Find whichever exists and report the type.
bool HostFS3::resolve(const std::string &host_base, std::string &found,
                      uint32_t &type) const
{
    struct stat st;
    {   // A hidden host file must not be reachable by name either, or the guest
        // can still open what enumeration refuses to list.
        size_t s = host_base.rfind('/');
        if (is_host_metadata(s == std::string::npos ? host_base
                                                    : host_base.substr(s + 1)))
            return false;
    }
    // Exact match first. An untyped file falls back to its host extension, and
    // to Data only if that says nothing.
    if (stat(host_base.c_str(), &st) == 0) {
        found = host_base;
        if (S_ISDIR(st.st_mode)) {
            type = 0xFFFu;
        } else {
            size_t s = host_base.rfind('/');
            std::string leaf = (s == std::string::npos) ? host_base : host_base.substr(s + 1);
            // ",xxx" wins; only then guess from the host extension; Data last.
            uint32_t suffixed = type_from_suffix(leaf);
            if (suffixed) {
                type = suffixed;
            } else {
                uint32_t inferred = type_from_extension(leaf);
                type = inferred ? inferred : 0xFFDu;
            }
        }
        return true;
    }
    // Otherwise look for a ",xxx" suffixed sibling.
    size_t slash = host_base.rfind('/');
    if (slash == std::string::npos) return false;
    std::string dir  = host_base.substr(0, slash);
    std::string leaf = host_base.substr(slash + 1);

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
#if defined(__APPLE__) || defined(_WIN32)
    // FileSwitch repeatedly looks up the same typed names while booting.
    // The bare name still wins. Verify directory identity and timestamps,
    // and check the actual candidate even on a stamp hit (coarse clocks).
    auto fold=[](std::string name) {
        for (char &c : name) c = char(tolower((unsigned char)c));
        return name;
    };
    Spellings *collect = nullptr;
    struct stat info{};
    if (stat(dir.c_str(), &info)==0 && S_ISDIR(info.st_mode)) {
        if (spellings_.size() >= 128 && !spellings_.count(dir)) spellings_.clear();
        auto &slot=spellings_[dir];
        Spellings key{uint64_t(info.st_dev), uint64_t(info.st_ino),
#ifdef _WIN32
                      info.modified_ticks,0,0,0,{}};
#else
                      info.st_mtimespec.tv_sec, info.st_mtimespec.tv_nsec,
                      info.st_ctimespec.tv_sec, info.st_ctimespec.tv_nsec, {}};
#endif
        if (slot.device==key.device && slot.inode==key.inode &&
            slot.mt==key.mt && slot.mn==key.mn && slot.ct==key.ct && slot.cn==key.cn) {
            auto it=slot.names.find(fold(leaf));
            if (it!=slot.names.end()) {
                const auto &n=it->second;
                std::string candidate=dir+"/"+n;
                if (lstat(candidate.c_str(), &st)==0) {
                    found=candidate;
                    type=uint32_t(strtoul(n.c_str()+n.size()-3,nullptr,16));
                    return true;
                }
                slot.names.erase(it);
            }
        } else {
            slot=std::move(key);
            collect=&slot;
        }
    }
#endif
    DIR *d = opendir(dir.c_str());
    if (!d) return false;
    bool ok = false;
    while (struct dirent *e = readdir(d)) {
        std::string n = e->d_name;
        if (n.size()<5 || n[n.size()-4]!=',' || is_host_metadata(n)) continue;
        const auto base=n.substr(0,n.size()-4);
#if defined(__APPLE__) || defined(_WIN32)
        // Keep readdir order for duplicate logical names. Bound the cost
        // in very large directories and rescan uncached names normally.
        if (collect && collect->names.size()<256) collect->names.emplace(fold(base),n);
        else if (ok) break;
#endif
        if (ok || !ieq(base,leaf)) continue;
        found = dir + "/" + n;
        type = uint32_t(strtoul(n.c_str()+n.size()-3,nullptr,16));
        ok = true;
#if defined(__APPLE__) || defined(_WIN32)
        if (!collect) {
            auto i=spellings_.find(dir);
            if (i!=spellings_.end() && i->second.names.size()<256)
                i->second.names.emplace(fold(base),n);
            break;
        }
#else
        break;
#endif
    }
    closedir(d);
    return ok;
}

// Give a host file the ",xxx" suffix for a RISC OS filetype, replacing whatever
// suffix it has (or adding one). The file may be on disc under its bare name or
// under an existing suffix, so find it the same way a lookup would.
void HostFS3::set_host_filetype(const std::string &host_base, uint32_t type)
{
    std::string found;
    uint32_t cur = 0;
    if (!resolve(host_base, found, cur)) return;
    if (cur == type) return;                      // already right, do not churn
    struct stat st;
    if (stat(found.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) return;  // not for directories

    char sfx[8];
    snprintf(sfx, sizeof(sfx), ",%03x", type & 0xFFFu);
    std::string want = host_base + sfx;
    if (found == want) return;
    if (rename(found.c_str(), want.c_str()) != 0 && g_fstrace)
        fprintf(stderr, "  FS  set type: rename %s -> %s FAILED\n", found.c_str(), want.c_str());
    else if (g_fstrace)
        fprintf(stderr, "  FS  set type &%03x: %s -> %s\n", type & 0xFFFu,
                found.c_str(), want.c_str());
}

// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
// Optional first entry in SharedLibs$Path. This virtual directory never
// participates in updates. FileSwitch tries the original path on a miss.
bool HostFS3::read_path(const std::string &base, std::string &found,
                        uint32_t &type) const
{
    constexpr char key[] = "/!SharedLibs/A15View/lib/armeabihf/";
    const auto pos = base.rfind(key);
    if (pos == std::string::npos || pos < root_.size()) return resolve(base, found, type);

    const auto leaf = base.substr(pos + sizeof(key) - 1);
    const auto root = base.substr(0, pos) + "/!SharedLibs/";
    struct stat st{};
    if (lstat((root+"A15View").c_str(), &st)==0 || errno!=ENOENT)
        return resolve(base,found,type);
    auto valid = [](const std::string &s) {
        return s.size() <= 245 && s.compare(0,3,"lib")==0 &&
               s.find(".so.") != std::string::npos &&
               s.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_+.-")==std::string::npos;
    };
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // RISC OS shared libraries can also be installed directly under
    // their SONAME. Never expose a bare file or a native symlink.
    static const bool exact = !std::getenv("A15_NO_EXACT_VIEW");
    const auto unversioned = [](const std::string &s) {
        return s.size()>6 && s.size()<=245 && s.compare(0,3,"lib")==0 &&
               s.compare(s.size()-3,3,".so")==0 &&
               s.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_+.-")==std::string::npos;
    };
    const bool ordinary=valid(leaf);
    if (!ordinary && !(exact && unversioned(leaf))) return false;
    const auto dir = root+"lib/armeabihf/";
    // A newly installed bare file takes precedence over a typed sibling.
    if (lstat((dir+leaf).c_str(), &st)==0 || errno!=ENOENT) return false;
    int fd = open((dir+leaf+",1c8").c_str(),O_RDONLY|O_NONBLOCK|O_NOFOLLOW);
    if (fd<0) {
        if (!exact || errno!=ENOENT) return false;
        const auto target=dir+leaf+",e1f";
        if (lstat(target.c_str(),&st)!=0 || !S_ISREG(st.st_mode)) return false;
        found=target;
        type=0xE1F;
        return true;
    }
    if (!ordinary) { close(fd); return false; }
    unsigned char buf[256];
    const ssize_t n = fstat(fd,&st)==0 && S_ISREG(st.st_mode)
                      ? read(fd,buf,sizeof(buf)) : -1;
    close(fd);
    if (n<=8 || n!=st.st_size || n>=256 || memcmp(buf,"LINK",4) ||
        buf[4]!=n-8 || buf[5] || buf[6] || buf[7]) return false;
    std::string dest(reinterpret_cast<const char*>(buf+8),n-8);
    for (auto &c : dest) {
        if (c=='.') return false;
        if (c=='/') c='.';
    }
    if (!valid(dest) || dest.compare(0,leaf.size()+1,leaf+".")!=0) {
        // libNAME.so.A may link to libNAME.A.B.C.so. Require the same
        // ABI and numeric version components. All other forms fall back.
        const auto split=leaf.find(".so.");
        const auto major=leaf.substr(split+4);
        if (!exact || !unversioned(dest) || major.empty() ||
            major.find_first_not_of("0123456789")!=std::string::npos) return false;
        const auto prefix=leaf.substr(0,split)+"."+major+".";
        if (dest.size()<=prefix.size()+3 || dest.compare(0,prefix.size(),prefix)!=0) return false;
        auto minor=dest.substr(prefix.size(),dest.size()-prefix.size()-3);
        if (minor.front()=='.' || minor.back()=='.' || minor.find("..")!=std::string::npos ||
            minor.find_first_not_of("0123456789.")!=std::string::npos) return false;
    }
    const auto target = dir+dest+",e1f";
    if (lstat(target.c_str(),&st)!=0 || !S_ISREG(st.st_mode)) return false;
    found=target;
    type=0xE1F;
    return true;
}

// PRM FSEntry_File 5: object type 0 not found / 1 file / 2 directory, plus
// load, exec, length and attributes.
void HostFS3::stat_object(const std::string &host_path, uint32_t &type_out,
                          uint32_t &load, uint32_t &exec, uint32_t &len,
                          uint32_t &attr) const
{
    type_out = 0; load = 0; exec = 0; len = 0; attr = 0;

    std::string found;
    uint32_t ftype = 0xFFD;
    if (!read_path(host_path, found, ftype)) return;

    struct stat st;
    if (stat(found.c_str(), &st) != 0) return;

    uint64_t t = riscos_time(st.st_mtime);
    if (S_ISDIR(st.st_mode)) {
        type_out = 2;
        len      = 0;
        // Directories are datestamped too; type bits are not meaningful.
        load = 0xFFF00000u | ((uint32_t)((t >> 32) & 0xFF));
        exec = (uint32_t)(t & 0xFFFFFFFFu);
        // Bit 3 is the RISC OS lock flag. Pinboard rejects locked Choices.
        attr = 0x03;                 // owner read + write, as for files
    } else {
        type_out = 1;
        len      = (uint32_t) st.st_size;
        // &FFFtttdd : top 12 bits set marks a typed+datestamped file.
        load = 0xFFF00000u | ((ftype & 0xFFF) << 8) | ((uint32_t)((t >> 32) & 0xFF));
        exec = (uint32_t)(t & 0xFFFFFFFFu);
        attr = 0x03;                 // owner read + write
    }
}

// ---------------------------------------------------------------------------
// dispatch
// ---------------------------------------------------------------------------

bool HostFS3::swi(uint32_t number, ARM &cpu)
{
    // Ignore the X bit: the module deliberately uses non-X SWIs, but be liberal.
    uint32_t n = number & ~0x20000u;
    if (!enabled()) return false;
    if (n < kSwiBase || n >= kSwiBase + kNumOps) return false;

    uint32_t op = n - kSwiBase;
    if (g_fstrace)
        fprintf(stderr, "  FS  op=%u r0=%08X r1=%08X r2=%08X r3=%08X r4=%08X\n",
                op, cpu.reg(0), cpu.reg(1), cpu.reg(2), cpu.reg(3), cpu.reg(4));

    faulted_ = false;
    switch (op) {
    case 0: op_open(cpu);     break;
    case 1: op_getbytes(cpu); break;
    case 2: op_putbytes(cpu); break;
    case 3: op_args(cpu);     break;
    case 4: op_close(cpu);    break;
    case 5: op_file(cpu);     break;
    case 6: op_func(cpu);     break;
    case 7: op_gbpb(cpu);     break;
    default: return false;
    }

    // A guest buffer page had to be faulted in: the CPU is in the abort handler
    // now and will re-enter this SWI afterwards. Leave its mode and flags alone.
    if (faulted_) return true;

    // We never raise a RISC OS error (see the file header), so always return
    // with V clear - FileSwitch reads that as "the call succeeded".
    cpu.set_cpsr_raw(cpu.cpsr() & ~(1u << 28));
    return true;
}

// ---------------------------------------------------------------------------
// FSEntry_Open (PRM: R0 reason, R1 name, R3 FileSwitch handle, R6 special;
// out R0 info word, R1 our handle, R2 buffer size, R3 extent, R4 allocated)
// ---------------------------------------------------------------------------
void HostFS3::op_open(ARM &cpu)
{
    uint32_t reason = cpu.reg(0);
    std::string name = read_string(cpu, cpu.reg(1));

    std::string host;
    if (!to_host(name, host)) { cpu.set_reg(1, 0); return; }

    std::string found;
    uint32_t ftype = 0xFFD;
    bool exists = reason == 0 ? read_path(host, found, ftype) : resolve(host, found, ftype);

    struct stat st{};
    bool isdir = exists && stat(found.c_str(), &st) == 0 && S_ISDIR(st.st_mode);

    if (isdir) {
        // "If a directory is opened for reading, then bytes will not be
        // requested from it" - used by callers to test existence.
        OpenFile f; f.host_path = found; f.fp = nullptr; f.extent = 0; f.alloc = 0;
        uint32_t h = next_handle_++;
        files_[h] = f;
        cpu.set_reg(0, (1u << 30) | (1u << 29));  // read permitted, is directory
        cpu.set_reg(1, h);
        cpu.set_reg(2, 0);
        cpu.set_reg(3, 0);
        cpu.set_reg(4, 0);
        return;
    }

    const char *mode = nullptr;
    if (reason == 0)      mode = exists ? "rb"  : nullptr;   // open for read
    else if (reason == 1) mode = "w+b";                      // create + update
    else                  mode = exists ? "r+b" : nullptr;   // open for update

    if (!mode) { cpu.set_reg(1, 0); return; }

    std::string path = exists ? found : host;
    // A newly created file gets type &FFD (Data) per the PRM, which in the
    // host naming convention means no ",xxx" suffix at all.
    FILE *fp = fopen(path.c_str(), mode);
    if (!fp) { cpu.set_reg(1, 0); return; }

    OpenFile f;
    f.fp = fp; f.host_path = path;
    fs_seek(fp, 0, SEEK_END);
    f.extent = (uint32_t) fs_tell(fp);
    fs_seek(fp, 0, SEEK_SET);
    // R2 must be a power of two between 64 and 1024; R4 a multiple of it.
    const uint32_t kBuf = 1024;
    f.alloc = ((f.extent + kBuf - 1) / kBuf) * kBuf;

    uint32_t h = next_handle_++;
    files_[h] = f;

    uint32_t info = (1u << 30);                 // read permitted
    if (reason != 0) info |= (1u << 31);        // write permitted

    cpu.set_reg(0, info);
    cpu.set_reg(1, h);
    cpu.set_reg(2, kBuf);
    cpu.set_reg(3, f.extent);
    cpu.set_reg(4, f.alloc);

    if (g_fstrace)
        fprintf(stderr, "  FS  open '%s' -> handle %u extent %u\n",
                path.c_str(), h, f.extent);
}

// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// FileSwitch calls are synchronous. Reuse one bounded buffer per filesystem.
// Call only after the entire guest range has passed the restartable probe.
static constexpr size_t kTransferLimit = 256u << 10;

// Avoid the bounce buffer only for a continuous run of authorized RAM.
// A virtual run may include unrelated physical pages or a bank boundary.
static uint8_t *stream_span(ARM &cpu, uint32_t addr, uint32_t bytes, bool store, uint32_t &first, uint32_t *run = nullptr)
{
    static const bool disabled = getenv("A15_NO_DIRECT_FILES") != nullptr;
    if (disabled || bytes < 4096 || uint64_t(addr) + bytes > (1ull << 32)) return nullptr;
    const unsigned slice = cpu.direct_slice_bytes();
    for (uint32_t i = 0; i < bytes; ) {
        uint32_t pa;
        if (!cpu.try_data_slice(addr+i, store, pa) ||
            (i && uint64_t(first) + i != pa)) {
            if (!run || i < 4096) return nullptr;
            bytes = i;
            break;
        }
        if (!i) first = pa;
        i += slice - ((addr+i) & (slice-1));
    }
    auto *p = cpu.bus().host_ram_span(first, bytes);
    if (p && run) *run = bytes;
    return p;
}

// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// File 255 always owns its descriptor. Keep offsets independent of stdio
// buffering and report the exact prefix written on a short read.
static size_t read_at(int fd, uint8_t *dst, size_t n, size_t offset)
{
    size_t got = 0;
    while (got < n) {
        const ssize_t r = pread(fd, dst + got, n - got, off_t(offset + got));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) break;
        got += size_t(r);
    }
    return got;
}

// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// Validate the complete transfer before touching the file or guest memory.
// A failed translation leaves the restartable SWI path in charge. These
// pointers are valid only while the emulated CPU is stopped in this SWI.
struct FilePlan {
    struct Run { uint32_t first, bytes, offset; uint8_t *ram; };
    Run runs[128];
    unsigned used;
    bool prepare(ARM &cpu, uint32_t addr, uint32_t count, bool load);
};

bool FilePlan::prepare(ARM &cpu, uint32_t addr, uint32_t count, bool load)
{
    static const bool disabled = getenv("A15_NO_FILE_PLAN") || getenv("A15_NO_DIRECT_FILES") ||
                                 getenv("CoreV5TE_WWATCH");
    if (disabled || count < 65536 || uint64_t(addr)+count > (1ull<<32) ||
        cpu.direct_slice_bytes()!=4096 || cpu.bus().softload_boot()) return false;
    const uint32_t total=count;
    used=0;
    while (count) {
        uint32_t write_pa, dst;
        if (!cpu.try_data_slice(addr,false,dst) ||
            (load && (!cpu.try_data_slice(addr,true,write_pa) || write_pa!=dst))) return false;
        const uint32_t part=std::min(count,4096u-(addr&4095u));
        if (used && uint64_t(runs[used-1].first)+runs[used-1].bytes==dst &&
            runs[used-1].bytes+part <= (2u<<20)) {
            runs[used-1].bytes+=part;
        } else {
            if (used==sizeof(runs)/sizeof(runs[0])) return false;
            runs[used++]={dst,part,total-count,nullptr};
        }
        addr+=part; count-=part;
    }
    for (unsigned i=0;i<used;++i) {
        auto &r=runs[i];
        r.ram=cpu.bus().host_ram_span(r.first,r.bytes);
        if (!r.ram) return false;
    }
    return true;
}

#ifdef __APPLE__
// The file descriptor is private to this call. Positioned writes never
// change the shared seek position. Only reuse a file whose extent already matches.
static size_t write_at(int fd, const uint8_t *src, size_t n, size_t offset)
{
    size_t put=0;
    while (put<n) {
        const ssize_t r=pwrite(fd,src+put,n-put,off_t(offset+put));
        if (r<0 && errno==EINTR) continue;
        if (r<=0) break;
        put+=size_t(r);
    }
    return put;
}

static bool split_file(uint32_t size)
{
    static const bool disabled=getenv("A15_NO_PARALLEL_FILES")!=nullptr;
    return !disabled && size>=(3u<<20) && size<=(32u<<20);
}

struct FileBatch {
    const FilePlan::Run *runs;
    int fd;
    uint8_t *buffer;
    size_t done[128];
    static void clear(void *context,size_t i) {
        const auto &r=static_cast<FileBatch *>(context)->runs[i];
        memset(r.ram,0,r.bytes);
    }
    // Only the first read may publish to RAM until we know exactly
    // which prefix is valid, including on I/O errors or host truncation.
    static void read(void *context,size_t i) {
        auto &b=*static_cast<FileBatch *>(context);
        const auto &r=b.runs[i];
        b.done[i]=read_at(b.fd,i ? b.buffer+r.offset : r.ram,r.bytes,r.offset);
    }
    static void commit(void *context,size_t i) {
        auto &b=*static_cast<FileBatch *>(context);
        const auto &r=b.runs[i+1];
        memcpy(r.ram,b.buffer+r.offset,b.done[i+1]);
    }
    // Compare against the descriptor itself, never against a cached guest
    // pointer or a timestamp. Stop at the first changed block in each run.
    static void compare(void *context,size_t i) {
        auto &b=*static_cast<FileBatch *>(context);
        const auto &r=b.runs[i];
        size_t n=0;
        uint8_t *buf=b.buffer+r.offset;
        while (n<r.bytes) {
            const size_t block=std::min<size_t>(r.bytes-n,256u<<10);
            if (read_at(b.fd,buf,block,r.offset+n)!=block ||
                memcmp(buf,r.ram+n,block)) break;
            n+=block;
        }
        b.done[i]=n;
    }
    static void write(void *context,size_t i) {
        auto &b=*static_cast<FileBatch *>(context);
        const auto &r=b.runs[i];
        const size_t skip=b.done[i];
        if (skip<r.bytes)
            b.done[i]+=write_at(b.fd,r.ram+skip,r.bytes-skip,r.offset+skip);
    }
    size_t prefix(unsigned count) const {
        size_t n=0;
        for (unsigned i=0;i<count;++i) {
            n+=done[i];
            if (done[i]!=runs[i].bytes) break;
        }
        return n;
    }
    static bool independent(const FilePlan &p) {
        for (unsigned i=1;i<p.used;++i) {
            const auto &a=p.runs[i];
            for (unsigned j=0;j<i;++j) {
                const auto &b=p.runs[j];
                if (uint64_t(a.first)+a.bytes>b.first && uint64_t(b.first)+b.bytes>a.first)
                    return false;
            }
        }
        return true;
    }
};

// FileSwitch owns the source until all workers join. Recheck the file
// metadata before the first write. No assumptions survive this SWI.
static void update_file(const FilePlan &plan, int fd, uint32_t len,
                        std::vector<uint8_t> &scratch)
{
    FileBatch b{plan.runs,fd,nullptr,{}};
    struct stat before{},after{};
    const int flags=fcntl(b.fd,F_GETFL);
    if (flags>=0 && (flags&O_ACCMODE)==O_RDWR && fstat(b.fd,&before)==0) {
        if (scratch.size()<len) scratch.resize(len);
        b.buffer=scratch.data();
        dispatch_apply_f(plan.used,DISPATCH_APPLY_AUTO,&b,FileBatch::compare);
        // External changes while comparing invalidate all skips.
        if (fstat(b.fd,&after)!=0 || before.st_size!=len || after.st_size!=len ||
            before.st_mtimespec.tv_sec!=after.st_mtimespec.tv_sec ||
            before.st_mtimespec.tv_nsec!=after.st_mtimespec.tv_nsec ||
            before.st_ctimespec.tv_sec!=after.st_ctimespec.tv_sec ||
            before.st_ctimespec.tv_nsec!=after.st_ctimespec.tv_nsec) {
            std::fill_n(b.done,plan.used,0);
        }
    }
    if (b.prefix(plan.used)==len) {
        // Keep normal save timestamps and write notifications even
        // when all bytes matched the current contents on disk.
        const auto &last=plan.runs[plan.used-1];
        const size_t tail=std::min<size_t>(4096,last.bytes);
        b.done[plan.used-1]-=tail;
        FileBatch::write(&b,plan.used-1);
    } else {
        dispatch_apply_f(plan.used,DISPATCH_APPLY_AUTO,&b,FileBatch::write);
    }
    const size_t put=b.prefix(plan.used);
    // Drop any later out-of-order writes after a failed extent.
    if (put<len) (void)ftruncate(b.fd,off_t(put));
}
#endif

static bool planned_load(ARM &cpu, FILE *fp, uint32_t addr, uint32_t count,
                         size_t &got, std::vector<uint8_t> &scratch)
{
    FilePlan p;
    if (!p.prepare(cpu,addr,count,true)) return false;
    const int fd=fileno(fp);
#ifdef __APPLE__
    if (split_file(count) && FileBatch::independent(p)) {
        // Sparse files created by ftruncate can contain no allocated data.
        // Ask the open descriptor about holes on every call. A block count
        // alone cannot distinguish a hole from compressed or delayed data.
        struct stat extent{};
        if (fstat(fd,&extent)==0 && extent.st_size==count && !extent.st_blocks &&
            lseek(fd,0,SEEK_HOLE)==0 && lseek(fd,0,SEEK_DATA)==-1 && errno==ENXIO) {
            FileBatch zeros{p.runs,fd,nullptr,{}};
            dispatch_apply_f(p.used,DISPATCH_APPLY_AUTO,&zeros,FileBatch::clear);
            for (unsigned i=0;i<p.used;++i)
                cpu.bus().jit_note_write_range(p.runs[i].first,p.runs[i].bytes);
            got=count;
            return true;
        }
        if (scratch.size()<count) scratch.resize(count);
        FileBatch b{p.runs,fd,scratch.data(),{}};
        dispatch_apply_f(p.used,DISPATCH_APPLY_AUTO,&b,FileBatch::read);
        got=b.prefix(p.used);
        unsigned valid=0;
        while (valid<p.used && p.runs[valid].offset<got) ++valid;
        if (valid>1) dispatch_apply_f(valid-1,DISPATCH_APPLY_AUTO,&b,FileBatch::commit);
        for (unsigned i=0;i<valid;++i)
            cpu.bus().jit_note_write_range(p.runs[i].first,uint32_t(b.done[i]));
        return true;
    }
#else
    (void)scratch;
#endif
    // Preserve file order where guest addresses alias one another.
    got=0;
    for (unsigned i=0;i<p.used;++i) {
        const auto &r=p.runs[i];
        const size_t n=read_at(fd,r.ram,r.bytes,got);
        if (n) cpu.bus().jit_note_write_range(r.first,uint32_t(n));
        got+=n;
        if (n<r.bytes) break;
    }
    return true;
}

size_t HostFS3::load_stream(ARM &cpu, FILE *fp, uint32_t addr, uint32_t count, bool pad)
{
    size_t total = 0;
    bool ended = false;
    while (count) {
        // Copyright (c) RISC OS Technologies 2026. All rights reserved.
        // File 255 owns a fresh descriptor. Read each contiguous authorized
        // prefix directly, retaining the smaller buffer for fragmented RAM.
        // GetBytes shares a seekable stream and keeps its stdio position.
        uint32_t n = std::min<uint32_t>(count, kTransferLimit);
        uint32_t first = 0;
        auto *direct = stream_span(cpu, addr, pad ? n : std::min(count, 2u << 20),
                                   true, first, pad ? nullptr : &n);
        if (!direct && transfer_.size() < n) transfer_.resize(n);
        auto *p = direct ? direct : transfer_.data();
        size_t got = 0;
        if (pad) {
            if (!ended) got = fread(p, 1, n, fp);
        } else {
            got = read_at(fileno(fp),p,n,total);
        }
        total += got;
        ended = got < n;
        // GetBytes zero-fills past EOF. File 255 leaves unread bytes alone.
        if (ended && pad) memset(p + got, 0, n - got);
        const size_t written = pad ? n : got;
        if (!direct) write_bytes(cpu, addr, p, written);
        // Copyright (c) RISC OS Technologies 2026. All rights reserved.
        // stream_span already checked every translation and required a
        // continuous physical run. Only the bytes actually stored count.
        else if (written) cpu.bus().jit_note_write_range(first, uint32_t(written));
        if (ended && !pad) break;
        addr += uint32_t(n);
        count -= uint32_t(n);
    }
    return total;
}

size_t HostFS3::save_stream(ARM &cpu, FILE *fp, uint32_t addr, uint32_t count)
{
    size_t total = 0;
    while (count) {
        const size_t n = std::min<size_t>(count, kTransferLimit);
        uint32_t first = 0;
        const auto *p = stream_span(cpu, addr, uint32_t(n), false, first);
        if (!p) {
            if (transfer_.size() < n) transfer_.resize(n);
            read_bytes(cpu, addr, transfer_.data(), n);
            p = transfer_.data();
        }
        const size_t put = fwrite(p, 1, n, fp);
        total += put;
        if (put != n) break;
        addr += uint32_t(n);
        count -= uint32_t(n);
    }
    return total;
}

// FSEntry_GetBytes, buffered: R1 handle, R2 buffer, R3 count, R4 file offset.
void HostFS3::op_getbytes(ARM &cpu)
{
    auto it = files_.find(cpu.reg(1));
    if (it == files_.end() || !it->second.fp) return;
    uint32_t addr = cpu.reg(2), count = cpu.reg(3), off = cpu.reg(4);
    if (count == 0) return;
    if (!ensure_mapped(cpu, addr, count, true)) return;

    fs_seek(it->second.fp, off, SEEK_SET);
    load_stream(cpu, it->second.fp, addr, count, true);
}

// FSEntry_PutBytes, buffered: R1 handle, R2 buffer, R3 count, R4 file offset.
void HostFS3::op_putbytes(ARM &cpu)
{
    auto it = files_.find(cpu.reg(1));
    if (it == files_.end() || !it->second.fp) return;
    uint32_t addr = cpu.reg(2), count = cpu.reg(3), off = cpu.reg(4);
    if (count == 0) return;
    if (!ensure_mapped(cpu, addr, count, false)) return;

    fs_seek(it->second.fp, off, SEEK_SET);
    const auto put = uint32_t(save_stream(cpu, it->second.fp, addr, count));
    fflush(it->second.fp);
    if (put) it->second.written=true;
    if (put && off + put > it->second.extent) it->second.extent = off + put;
}

// FSEntry_Args: R0 selects the action, R1 is the handle.
void HostFS3::op_args(ARM &cpu)
{
    auto it = files_.find(cpu.reg(1));
    uint32_t reason = cpu.reg(0);
    if (it == files_.end()) { if (reason == 2 || reason == 4) cpu.set_reg(2, 0); return; }
    OpenFile &f = it->second;

    switch (reason) {
    case 2:  cpu.set_reg(2, f.extent); break;         // read extent
    case 3:                                            // write extent
        if (f.fp) {
            uint32_t want = cpu.reg(2);
            fflush(f.fp);
            if (ftruncate(fileno(f.fp), (off_t) want) == 0) f.extent = want;
        }
        break;
    case 4:  cpu.set_reg(2, f.alloc ? f.alloc : f.extent); break;  // read alloc
    case 9:
        // "If your filing system returned ... with R2 and R3 both zero ... you
        // should not try to restamp the file." We keep host mtime, so do that.
        cpu.set_reg(2, 0); cpu.set_reg(3, 0);
        break;
    case 255: if (f.fp) fflush(f.fp); break;           // flush
    default: break;
    }
}

// FSEntry_Close: R1 handle, R2 new load, R3 new exec.
void HostFS3::op_close(ARM &cpu)
{
    auto it = files_.find(cpu.reg(1));
    if (it == files_.end()) return;
    if (it->second.fp) {
        fflush(it->second.fp);
        if (it->second.written) {
            iris_cache_.written(root_,it->second.host_path,it->second.extent,[this](const struct stat &st){
                for (const auto &entry:files_) {
                    struct stat live{};
                    if (entry.second.fp && !fstat(fileno(entry.second.fp),&live) &&
                        live.st_dev==st.st_dev && live.st_ino==st.st_ino) return true;
                }
                return false;
            },g_fstrace);
        }
        fclose(it->second.fp);
    }
    if (g_fstrace) fprintf(stderr, "  FS  close handle %u\n", cpu.reg(1));
    files_.erase(it);
}

// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// A full overwrite need not discard and reallocate the existing blocks.
// Check the opened object, not an earlier directory lookup. Restrict this
// to regular files with a single name and no change in extent. POSIX
// fdopen("wb") leaves the descriptor's existing extent intact.
static FILE *same_size_output(const std::string &path, uint32_t size, bool compare)
{
    static const bool disabled = getenv("A15_TRUNCATE_SAVES") != nullptr;
    if (disabled || size < (64u << 10)) return nullptr;
    int fd=-1;
#ifdef __APPLE__
    static const bool delta_save=getenv("A15_NO_DELTA_SAVE")==nullptr;
    if (compare && delta_save)
        fd=open(path.c_str(),O_RDWR | O_NOFOLLOW | O_NONBLOCK);
#else
    (void)compare;
#endif
    if (fd<0) fd=open(path.c_str(), O_WRONLY | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) return nullptr;
    struct stat st{};
    if (fstat(fd, &st) == 0 && S_ISREG(st.st_mode) &&
        st.st_nlink == 1 && st.st_size == off_t(size)
#ifndef _WIN32
        && fcntl(fd, F_SETFL, 0) == 0
#endif
        ) {
        if (FILE *fp = fdopen(fd, "wb")) {
            // Keep short writes visible to the caller before closing, so
            // a failure cannot leave the old suffix attached to a prefix.
            if (setvbuf(fp, nullptr, _IONBF, 0) == 0) return fp;
            fclose(fp);
            return nullptr;
        }
    }
    close(fd);
    return nullptr;
}

// FSEntry_File: R0 selects the whole-file operation.
void HostFS3::op_file(ARM &cpu)
{
    uint32_t reason = cpu.reg(0);
    std::string name = read_string(cpu, cpu.reg(1));
    std::string host;
    bool mapped = to_host(name, host);

    switch (reason) {
    case 0: {   // Save file: R2 load, R3 exec, R4 start, R5 end -> R6 leafname
        if (!mapped) return;
        uint32_t start = cpu.reg(4), end = cpu.reg(5);
        uint32_t len = end > start ? end - start : 0;
#ifdef __APPLE__
        FilePlan plan;
        const bool prepared=split_file(len) && plan.prepare(cpu,start,len,false);
#else
        const bool prepared=false;
#endif
        if (!prepared && !ensure_mapped(cpu, start, len, false)) return;
        // Carry the filetype from the load address into a ",xxx" suffix.
        std::string out = host;
        uint32_t load = cpu.reg(2);
        if ((load & 0xFFF00000u) == 0xFFF00000u) {
            char sfx[8];
            snprintf(sfx, sizeof(sfx), ",%03x", (load >> 8) & 0xFFF);
            out += sfx;
        }
        // The RISC OS name does not include the host-side ",xxx" suffix.
        // Replace an existing typed spelling when saving over an object;
        // otherwise a save with a changed (or removed) type leaves the old
        // sibling behind and later resolve() calls can select the wrong data.
        std::string old;
        uint32_t old_type = 0;
        const bool exists = resolve(host, old, old_type);
        const bool replace_old = exists && old != out;
        FILE *reuse = exists && !replace_old ? same_size_output(out, len, prepared) : nullptr;
#ifdef __APPLE__
        if (reuse && prepared) {
            update_file(plan,fileno(reuse),len,transfer_);
            fclose(reuse);
            cpu.set_reg(6,cpu.reg(1));
            break;
        }
#endif
        if (FILE *fp = reuse ? reuse : fopen(out.c_str(), "wb")) {
            const size_t put = save_stream(cpu, fp, start, len);
            const bool complete = put == len && !ferror(fp);
            if (reuse && !complete) {
                const int fd = fileno(fp);
                const off_t pos = lseek(fd, 0, SEEK_CUR);
                if (pos >= 0 && pos < off_t(len)) (void)ftruncate(fd, pos);
            }
            if (fclose(fp) == 0 && complete && replace_old) remove(old.c_str());
        }
        cpu.set_reg(6, cpu.reg(1));      // leafname for *OPT 1: reuse the name
        break;
    }
    // Write catalogue information. RISC OS sets a file's TYPE after creating
    // it - a save through OS_Find/OS_BPut, or the Filer copying a file, leaves
    // an untyped file and then stamps the type on. Ignoring these left the file
    // as Data for ever, which is how a perfectly good Obey file ends up as
    // ",ffd" and `Filer_Run` on it reports error &409, "An application that
    // loads a file of this type has not been found by the Filer". On this host
    // the type IS the name, so setting it means renaming the file.
    //
    //   1 = load + exec (+ attributes)   2 = load only
    //   3 = exec only                    4 = attributes only
    // Only the load address carries the filetype (&FFFtttXX), so 3 and 4 have
    // nothing to do here but must still not fall through to "unsupported".
    case 1:
    case 2: {
        if (!mapped) return;
        uint32_t load = cpu.reg(2);
        if ((load & 0xFFF00000u) != 0xFFF00000u) break;   // not a typed file
        set_host_filetype(host, (load >> 8) & 0xFFFu);
        break;
    }
    case 3:
    case 4:
        break;

    case 5: {   // Read catalogue information
        uint32_t type = 0, load = 0, exec = 0, len = 0, attr = 0;
        if (mapped) stat_object(host, type, load, exec, len, attr);
        cpu.set_reg(0, type);
        cpu.set_reg(2, load);
        cpu.set_reg(3, exec);
        cpu.set_reg(4, len);
        cpu.set_reg(5, attr);
        if (g_fstrace)
            fprintf(stderr, "  FS  File5 '%s' -> type %u len %u\n",
                    name.c_str(), type, len);
        break;
    }
    case 6: {   // Delete object
        uint32_t type = 0, load = 0, exec = 0, len = 0, attr = 0;
        if (mapped) {
            stat_object(host, type, load, exec, len, attr);
            if (type == 2) {
                // Filer deletion of an application directory is recursive;
                // a plain rmdir() leaves !Iris behind as soon as it contains
                // a file (including a UNIXFont .uuid sidecar).
                remove_object_tree(host);
            } else if (type == 1) {
                // Remove the bare spelling and every ,xxx sibling.  The
                // resolved spelling is intentionally not used here: it is
                // only one representation of the logical RISC OS object.
                remove_object_spelling(host);
            }
        }
        cpu.set_reg(0, type);
        cpu.set_reg(2, load);
        cpu.set_reg(3, exec);
        cpu.set_reg(4, len);
        cpu.set_reg(5, attr);
        break;
    }
    case 7: {   // Create an extent without reading guest data.
        // Copyright (c) RISC OS Technologies 2026. All rights reserved.
        // FileSwitch supplies pseudo-start and end addresses, even for
        // OS_File 11. A zero length is valid. Never probe these addresses.
        const uint32_t first=cpu.reg(4), end=cpu.reg(5), load=cpu.reg(2);
        if (!mapped || end<first) return;
        std::string out=host, old;
        if ((load & 0xfff00000u)==0xfff00000u) {
            char suffix[8];
            snprintf(suffix,sizeof suffix,",%03x",(load>>8)&0xfff);
            out+=suffix;
        }
        uint32_t type=0;
        const bool exists=resolve(host,old,type);
        struct stat st{};
        if (exists && (stat(old.c_str(),&st)!=0 || !S_ISREG(st.st_mode))) return;
        // Stage the sparse file beside its destination. Failure to size it
        // must not destroy the prior contents or remove a typed sibling.
        std::string tmp=host+".create.XXXXXX";
        const int fd=mkstemp(tmp.data());
        if (fd<0) return;
        bool ok=ftruncate(fd,off_t(end-first))==0;
        if (exists && ok) ok=fchmod(fd,st.st_mode&0777)==0;
        if (close(fd)!=0) ok=false;
        if (!ok || rename(tmp.c_str(),out.c_str())!=0) {
            unlink(tmp.c_str());
            return;
        }
        if (exists && old!=out) {
            struct stat now{}, prior{};
            if (!stat(out.c_str(),&now) && !stat(old.c_str(),&prior) &&
                (now.st_dev!=prior.st_dev || now.st_ino!=prior.st_ino))
                unlink(old.c_str());
        }
        cpu.set_reg(6,cpu.reg(1));
        break;
    }
    case 8:     // Create directory
        if (mapped) mkdir(host.c_str(), 0755);
        break;
    case 255: { // Load file: R2 = address to load at
        if (!mapped) { cpu.set_reg(0, 0); return; }
        std::string found; uint32_t ftype = 0xFFD;
        if (!read_path(host, found, ftype)) { cpu.set_reg(0, 0); return; }
        FILE *fp = fopen(found.c_str(), "rb");
        if (!fp) { cpu.set_reg(0, 0); return; }
        struct stat st;
        if (fstat(fileno(fp), &st) != 0 || !S_ISREG(st.st_mode)) {
            fclose(fp);
            cpu.set_reg(0, 0);
            return;
        }
        const off_t sz = st.st_size;
        uint32_t dest = cpu.reg(2);
        // Probe before reading a byte of the file: an absent page restarts the
        // whole SWI, so nothing may have happened yet.
        if (sz < 0 || sz > UINT32_MAX) { fclose(fp); cpu.set_reg(0, 0); return; }
        size_t got=0;
        if (!planned_load(cpu,fp,dest,uint32_t(sz),got,transfer_)) {
            if (!ensure_mapped(cpu, dest, (uint32_t) sz, true)) { fclose(fp); return; }
            got = load_stream(cpu, fp, dest, uint32_t(sz), false);
        }
        fclose(fp);

        uint32_t type = 0, load = 0, exec = 0, len = 0, attr = 0;
        stat_object(host, type, load, exec, len, attr);
        cpu.set_reg(2, load);
        cpu.set_reg(3, exec);
        cpu.set_reg(4, len);
        cpu.set_reg(5, attr);
        cpu.set_reg(6, cpu.reg(1));
        if (g_fstrace)
            fprintf(stderr, "  FS  File255 load '%s' %zu bytes -> %08X\n",
                    found.c_str(), got, dest);
        break;
    }
    default:
        break;
    }
}

// FSEntry_Func: R0 selects the action.
void HostFS3::op_func(ARM &cpu)
{
    uint32_t reason = cpu.reg(0);

    switch (reason) {
    case 0: {   // Set current directory
        std::string d = read_string(cpu, cpu.reg(1));
        if (!d.empty()) cwd_ = d;
        if (g_fstrace) fprintf(stderr, "  FS  Func0 set dir '%s'\n", cwd_.c_str());
        break;
    }
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // FSEntry_Func 8. R1 must be zero only once the name has changed.
    case 8: {
        const auto from = read_string(cpu, cpu.reg(1));
        if (faulted_) return;
        const auto to = read_string(cpu, cpu.reg(2));
        if (faulted_) return;
        cpu.set_reg(1, 1);
        std::string src, dst;
        if (!to_host(from,src) || !to_host(to,dst)) break;
        // Walk parents relative to the mount, without following links.
        struct Parent {
            int fd = -1;
            std::string leaf;
            ~Parent() { if (fd>=0) close(fd); }
        } a,b;
        const auto parent = [&](const std::string &path, Parent &d) {
            if (path.compare(0,root_.size()+1,root_+"/")!=0) return false;
            const int flags = O_RDONLY | O_DIRECTORY | O_CLOEXEC;
            d.fd = open(root_.c_str(),flags);
            size_t pos = root_.size()+1;
            while (d.fd>=0) {
                auto end = path.find('/',pos);
                auto part = path.substr(pos,end-pos);
                if (is_host_metadata(part) || part=="." || part=="..") return false;
                if (end==std::string::npos) { d.leaf=part; return true; }
                int child = openat(d.fd,part.c_str(),flags|O_NOFOLLOW);
                close(d.fd); d.fd=child; pos=end+1;
            }
            return false;
        };
        if (!parent(src,a) || !parent(dst,b)) break;
        // Look up logical names, including typed siblings. Never replace
        // an existing object or silently orphan a duplicate spelling.
        const auto typed = [](const std::string &n) {
            return n.size()>4 && n[n.size()-4]==',' &&
                n.find_first_not_of("0123456789abcdefABCDEF",n.size()-3)==std::string::npos;
        };
        if (typed(b.leaf)) break;
        const auto lookup = [&](const Parent &d, std::string &name) {
            int copy = dup(d.fd);
            if (copy<0) return false;
            DIR *dir = fdopendir(copy);
            if (!dir) { close(copy); return false; }
            bool ok = true;
            for (;;) {
                errno=0;
                auto *entry = readdir(dir);
                if (!entry) { ok=errno==0; break; }
                std::string n=entry->d_name;
                if (is_host_metadata(n)) continue;
                if (!ieq(n,d.leaf) && !(typed(n) && ieq(n.substr(0,n.size()-4),d.leaf))) continue;
                if (!name.empty()) { ok=false; break; }
                name=n;
            }
            closedir(dir);
            return ok;
        };
        std::string name,existing;
        if (!lookup(a,name) || name.empty() || !lookup(b,existing) || !existing.empty()) break;
        struct stat st{};
        if (fstatat(a.fd,name.c_str(),&st,AT_SYMLINK_NOFOLLOW) ||
            (!S_ISREG(st.st_mode) && !S_ISDIR(st.st_mode)) || !(st.st_mode&S_IWUSR)) break;
        bool busy=false;
        for (const auto &entry:files_) {
            const auto &file=entry.second;
            struct stat info{};
            if (file.fp && !fstat(fileno(file.fp),&info) &&
                info.st_dev==st.st_dev && info.st_ino==st.st_ino) busy=true;
            if (S_ISDIR(st.st_mode) && file.host_path.compare(0,src.size()+1,src+"/")==0) busy=true;
        }
        if (busy) break;
        if (S_ISREG(st.st_mode)) {
            if (typed(name)) b.leaf+=name.substr(name.size()-4);
            else {
                const auto oldType=type_from_extension(name),newType=type_from_extension(b.leaf);
                if ((oldType?oldType:0xffd)!=(newType?newType:0xffd)) {
                    char suffix[8]; snprintf(suffix,sizeof suffix,",%03x",oldType?oldType:0xffd);
                    b.leaf+=suffix;
                }
            }
        }
#ifdef __APPLE__
        if (renameatx_np(a.fd,name.c_str(),b.fd,b.leaf.c_str(),RENAME_EXCL)!=0) break;
        spellings_.clear();
#elif defined(_WIN32)
        if (move_exclusive(a.fd,name.c_str(),b.fd,b.leaf.c_str())!=0) break;
        spellings_.clear();
#elif defined(__linux__) && defined(RENAME_NOREPLACE)
        if (renameat2(a.fd,name.c_str(),b.fd,b.leaf.c_str(),RENAME_NOREPLACE)!=0) break;
#else
        break;
#endif
        cpu.set_reg(1,0);
        if (g_fstrace) fprintf(stderr,"  FS  Func8 %s -> %s\n",src.c_str(),dst.c_str());
        break;
    }
    case 14:    // Read directory entries (names only)
    case 15:    // Read directory entries and information
    case 19: {  // Read directory entries and information (with datestamp)
        std::string dirname = read_string(cpu, cpu.reg(1));
        if (dirname.empty()) dirname = cwd_;
        uint32_t buf   = cpu.reg(2);
        uint32_t want  = cpu.reg(3);
        uint32_t start = cpu.reg(4);
        uint32_t buflen= cpu.reg(5);

        std::string host;
        if (!to_host(dirname, host)) { cpu.set_reg(3, 0); cpu.set_reg(4, 0xFFFFFFFFu); return; }
        if (!ensure_mapped(cpu, buf, buflen, true)) return;

        // Collect and sort so the offset cursor R4 is stable across calls.
        std::vector<std::string> names;
        if (DIR *d = opendir(host.c_str())) {
            while (struct dirent *e = readdir(d)) {
                std::string n = e->d_name;
                if (is_host_metadata(n)) continue;
                names.push_back(n);
            }
            closedir(d);
        } else {
            cpu.set_reg(3, 0); cpu.set_reg(4, 0xFFFFFFFFu); return;
        }
        std::sort(names.begin(), names.end());

        uint32_t written = 0, pos = buf, idx = start;
        for (; idx < names.size() && written < want; idx++) {
            std::string raw = names[idx];
            // Strip the ",xxx" filetype suffix for the guest-visible name, and
            // swap host '.' back to RISC OS '/'.
            std::string leaf = raw;
            // Only strip a suffix that is really a filetype (three hex digits),
            // so an ordinary name containing a comma survives intact.
            if (type_from_suffix(leaf)) leaf.erase(leaf.size() - 4);
#ifdef _WIN32
            leaf=riscos_leaf(leaf);
#endif
            // Keep a leading dot: .uuid is a real UnixFont sidecar, while
            // dots elsewhere in the host leaf encode RISC OS separators.
            // Copyright (c) RISC OS Technologies 2026. All rights reserved.
            for (size_t i = 0; i < leaf.size(); i++) {
                if (i && leaf[i] == '.') leaf[i] = '/';
                else if (leaf[i] == ' ') leaf[i] = static_cast<char>(0xa0);
            }

            uint32_t type = 0, load = 0, exec = 0, len = 0, attr = 0;
            stat_object(host + "/" + raw, type, load, exec, len, attr);

            if (reason == 14) {
                if (pos + leaf.size() + 1 > buf + buflen) break;
                write_string(cpu, pos, leaf);
                pos += (uint32_t) leaf.size() + 1;
            } else if (reason == 15) {
                // &00 load, &04 exec, &08 length, &0C attributes, &10 type,
                // &14 name. Records are word-aligned.
                uint32_t need = 0x14 + (uint32_t) leaf.size() + 1;
                need = (need + 3) & ~3u;
                if (pos + need > buf + buflen) break;
                write_word(cpu, pos + 0x00, load);
                write_word(cpu, pos + 0x04, exec);
                write_word(cpu, pos + 0x08, len);
                write_word(cpu, pos + 0x0C, attr);
                write_word(cpu, pos + 0x10, type);
                write_string(cpu, pos + 0x14, leaf);
                pos += need;
            } else {   // 19
                // 0 load, 4 exec, 8 length, 12 attr, 16 type, 20 internal name,
                // 24 datestamp, 29 object name. Word-aligned records.
                uint32_t need = 29 + (uint32_t) leaf.size() + 1;
                need = (need + 3) & ~3u;
                if (pos + need > buf + buflen) break;
                write_word(cpu, pos + 0,  load);
                write_word(cpu, pos + 4,  exec);
                write_word(cpu, pos + 8,  len);
                write_word(cpu, pos + 12, attr);
                write_word(cpu, pos + 16, type);
                write_word(cpu, pos + 20, 0);            // internal name
                write_word(cpu, pos + 24, exec);         // date low
                cpu.st8(pos + 28, (uint8_t)(load & 0xFF));
                write_string(cpu, pos + 29, leaf);
                pos += need;
            }
            written++;
        }

        cpu.set_reg(3, written);
        cpu.set_reg(4, idx >= names.size() ? 0xFFFFFFFFu : idx);
        if (g_fstrace)
            fprintf(stderr, "  FS  Func%u dir '%s' -> %u names (next %d)\n",
                    reason, host.c_str(), written,
                    idx >= names.size() ? -1 : (int) idx);
        break;
    }
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Private A15F query. Only report space on the mounted HostFS volume.
    // The complement guards against accidental use by ordinary FS clients.
    case 0x41313546u: {
        if (cpu.reg(1) != ~0x41313546u || cpu.reg(2) != 0) break;
        struct statvfs st{};
        if (statvfs(root_.c_str(), &st) != 0 || !st.f_frsize ||
            (st.f_flag & ST_RDONLY) || st.f_bavail > UINT64_MAX / st.f_frsize)
            break;
        const uint64_t bytes = uint64_t(st.f_bavail) * st.f_frsize;
        iris_cache_.enable(root_);
        cpu.set_reg(0, 0x41313552u);
        cpu.set_reg(1, uint32_t(bytes));
        cpu.set_reg(2, uint32_t(bytes >> 32));
        if (g_fstrace) fprintf(stderr, "  FS  available=%llu\n",(unsigned long long)bytes);
        break;
    }
    case 27:    // Read boot option (*Opt 4)
        cpu.set_reg(2, g_boot_option);
        break;
    case 28:    // Write boot option (*Opt 4,n)
        g_boot_option = cpu.reg(2) & 0xFFu;
        break;
    default:
        // Everything else is either optional or a no-op for a flat host
        // directory. Returning with V clear tells FileSwitch it succeeded.
        break;
    }
}

// FSEntry_GBPB. We advertise buffered files with bit 28 of the file
// information word clear, so FileSwitch does its own block handling through
// GetBytes/PutBytes and should not call this. Present as a safe no-op.
void HostFS3::op_gbpb(ARM &cpu)
{
    (void) cpu;
}

} // namespace corev5te
