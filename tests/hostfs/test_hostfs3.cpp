// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// Closed source - not for redistribution.
//
// HostFS3 against a guest whose destination buffer is not fully mapped.
//
// RISC OS 5 maps application-slot pages LAZILY (Kernel s/AMBControl,
// AMB_LazyMapIn): a page can have no page-table entry until something touches
// it, at which point the kernel's data-abort handler maps it and restarts the
// faulting instruction. HostFS3 writes guest memory from the host side, where
// there is no instruction to restart, so a translation fault used to be
// swallowed silently - an OS_File 255 load into application space delivered
// only the bytes up to the first unmapped page and FileSwitch was told it had
// all of them. Downstream that produced a truncated sprite file and 17,000
// "abort on data transfer" errors out of SpriteExtend.
//
// The contract this test pins down:
//   1. HostFS3 must NOT silently drop the tail. It must take a real data abort
//      whose return address is the HostFS3 SWI itself.
//   2. Once the page is mapped (as the kernel's handler would) and the SWI
//      re-executes, every byte of the file must arrive.
//   3. With the whole buffer mapped, the load is exact and takes no abort.

#include <filesystem>
#include <sys/time.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>
#include <algorithm>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include "../../Source/core/arm/arm.h"
#include "../../Source/core/arm/cp15.h"
#include "../../Source/core/arm/mmu.h"
#include "../../Source/hostfs/hostfs3.h"

using namespace corev5te;

static int passed = 0, total = 0;
static void chk(const char *name, uint64_t got, uint64_t want)
{
    total++;
    if (got == want) { passed++; printf("  ok   %-46s %llx\n", name, (unsigned long long) got); }
    else printf("  FAIL %-46s got %llx want %llx\n", name,
                (unsigned long long) got, (unsigned long long) want);
}

// Flat physical RAM, big enough for the page tables and the data window.
struct FlatRam : Bus {
    std::vector<uint8_t> m;
    explicit FlatRam(size_t sz) : m(sz, 0) {}
    uint32_t mask(uint32_t a) { return a & (uint32_t)(m.size() - 1); }
    uint32_t read32(uint32_t a, Access* = nullptr) override { uint32_t v; memcpy(&v, &m[mask(a)], 4); return v; }
    uint16_t read16(uint32_t a, Access* = nullptr) override { uint16_t v; memcpy(&v, &m[mask(a)], 2); return v; }
    uint8_t  read8 (uint32_t a, Access* = nullptr) override { return m[mask(a)]; }
    void write32(uint32_t a, uint32_t v, Access* = nullptr) override { memcpy(&m[mask(a)], &v, 4); }
    void write16(uint32_t a, uint16_t v, Access* = nullptr) override { memcpy(&m[mask(a)], &v, 2); }
    void write8 (uint32_t a, uint8_t v, Access* = nullptr) override { m[mask(a)] = v; }
    bool pages = false;
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    unsigned spans = 0, probe_writes = 0;
    bool reject_span = false;
    // Count actual byte stores independently of cached host pointers.
    uint64_t range_bytes=0;
    bool range_active=false;
    void jit_note_write(uint32_t) override { if (!range_active) ++probe_writes; }
    void jit_note_write_range(uint32_t pa, uint32_t bytes) override {
        range_bytes+=bytes;
        range_active=true;
        Bus::jit_note_write_range(pa,bytes);
        range_active=false;
    }
    uint8_t* host_ram_span(uint32_t pa, uint32_t bytes) override {
        ++spans;
        if (reject_span) return nullptr;
        return uint64_t(pa)+bytes <= m.size() ? m.data()+pa : nullptr;
    }
    bool jit_full_ram_pages() const override { return pages; }
    // Alternate direct and scalar transfers within each OS page.
    DirectRam jit_direct_ram(uint32_t pa, bool) const override {
        return (!pages && (pa & 1024)) ? DirectRam::None : DirectRam::Slice;
    }
    uint8_t* host_ptr_mut(uint32_t phys) override { return m.data() + mask(phys); }
    const uint8_t* host_ptr(uint32_t phys) override { return m.data() + mask(phys); }
};

// Physical / virtual layout. Identity mapped, so VA == PA everywhere.
static const uint32_t CODE  = 0x001000;   // in the 1 MB section at 0: code + vectors
static const uint32_t APP   = 0x100000;   // "application space": coarse-mapped 4 KB pages
static const uint32_t TTB   = 0x300000;   // level-1 table
static const uint32_t L2    = 0x304000;   // level-2 coarse table for the APP megabyte
static const uint32_t NAMEP = 0x002000;   // filename buffer (inside the section at 0)

static const uint32_t kPages   = 8;               // pages of APP we describe
static const uint32_t kHolePg  = 2;               // the one we leave "lazily unmapped"
static const uint32_t kFileLen = 5 * 4096 + 137;  // spans the hole comfortably

static void map_page(FlatRam &ram, uint32_t page, bool present)
{
    // 4 KB small page, AP=3 in all four sub-pages, per the ARM ARM.
    uint32_t l2 = present ? (((APP + page * 0x1000u) & 0xFFFFF000u) | (3u << 10) | (3u << 8)
                             | (3u << 6) | (3u << 4) | 0x2u)
                          : 0u;               // 0 = translation fault, i.e. not mapped
    ram.write32(L2 + page * 4, l2);
}

struct World {
    FlatRam ram{16u << 20};
    CP15    cp15;
    MMU     mmu{ram, cp15};
    ARM     cpu{ram};
    World() { cpu.set_cp15(&cp15); cpu.set_mmu(&mmu); }
};

static void mmu_setup(World &w, bool hole)
{
    // Section 0: code, vectors, filename buffer. AP=3, domain 0.
    w.ram.write32(TTB + 0 * 4, (0x000000u & 0xFFF00000u) | (3u << 10) | 0x2u);
    // Section for APP: coarse second-level table (type 1), domain 0.
    w.ram.write32(TTB + (APP >> 20) * 4, (L2 & 0xFFFFFC00u) | 0x1u);
    for (uint32_t p = 0; p < kPages; p++)
        map_page(w.ram, p, !(hole && p == kHolePg));

    w.cpu.reset();
    w.cp15.write(0, 2, 0, 0, TTB);    // TTB
    w.cp15.write(0, 3, 0, 0, 0x1);    // domain 0 = client
    w.cp15.write(0, 1, 0, 0, 0x71);   // MMU on, S=R=0, low vectors

    // "B ." at the data-abort vector: once an abort is taken the CPU parks
    // there, which is a stable state to assert about.
    w.ram.write32(VEC_DABT, 0xEAFFFFFEu);
}

// SWI &56AC5 = HostFS3 op 5 (FSEntry_File).
static const uint32_t SWI_FILE = 0xEF000000u | (HostFS3::kSwiBase + 5);

int main()
{
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Default bus notification includes each partially touched word.
    {
        struct Watch : FlatRam {
            Watch() : FlatRam(16) {}
            std::vector<uint32_t> touched;
            void jit_note_write(uint32_t p) override { touched.push_back(p); }
        } watch;
        watch.jit_note_write_range(3,0);
        chk("empty default bus notification",watch.touched.size(),0);
        watch.jit_note_write_range(4095,6);
        chk("all partial words at page boundary",
            watch.touched==std::vector<uint32_t>{4092,4096,4100},1);
        watch.touched.clear();
        watch.jit_note_write_range(0xfffffffeu,2);
        chk("last physical word",watch.touched==std::vector<uint32_t>{0xfffffffcu},1);
    }
    // ---- a host directory with one known file --------------------------
    char tmpl[] = "/tmp/hostfs3testXXXXXX";
    const char *root = mkdtemp(tmpl);
    if (!root) { printf("  FAIL could not make a temp root\n"); return 1; }
    std::vector<uint8_t> want(kFileLen);
    for (size_t i = 0; i < want.size(); i++) want[i] = (uint8_t)(i * 7 + (i >> 8));
    {
        // ",ff9" is the RISC OS filetype suffix HostFS carries on disc; the
        // guest asks for "Sprites" and must get "Sprites,ff9".
        std::string p = std::string(root) + "/Sprites,ff9";
        FILE *f = fopen(p.c_str(), "wb");
        fwrite(want.data(), 1, want.size(), f);
        fclose(f);
    }

    HostFS3 fs;
    fs.set_root(root);

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    {
        World w;
        auto query = [&](HostFS3 &mount, uint32_t cookie, uint32_t reserved) {
            w.cpu.set_reg(0,0x41313546u);
            w.cpu.set_reg(1,cookie);
            w.cpu.set_reg(2,reserved);
            w.cpu.set_reg(3,0x87654321u);
            return mount.swi(0x76ac6u,w.cpu);
        };
        const auto cookie=~0x41313546u;
        HostFS3 absent;
        chk("no available space call without a mount",query(absent,cookie,0),false);
        absent.set_root(std::string(root)+"/missing");
        query(absent,cookie,0);
        chk("missing root leaves query unanswered",w.cpu.reg(0),0x41313546u);
        query(fs,cookie^1,0);
        chk("unrecognized cookie",w.cpu.reg(0),0x41313546u);
        query(fs,cookie,1);
        chk("reserved field must be zero",w.cpu.reg(0),0x41313546u);
        chk("private volume query intercepted",query(fs,cookie,0),true);
        chk("volume availability acknowledgement",w.cpu.reg(0),0x41313552u);
        chk("preserves r3",w.cpu.reg(3),0x87654321u);
        struct statvfs volume{};
        chk("read test volume",statvfs(root,&volume),0);
        const uint64_t got=(uint64_t(w.cpu.reg(2))<<32)|w.cpu.reg(1);
        const uint64_t expected=uint64_t(volume.f_frsize)*volume.f_bavail;
        // Other processes can allocate between the two observations.
        chk("64-bit free bytes within 16 MiB", (got>expected?got-expected:expected-got)<(16u<<20),true);
    }

    // ---- scenario 1: the destination straddles an unmapped page ---------
    {
        World w;
        mmu_setup(w, /*hole=*/true);
        w.cpu.set_swi_hook(HostFS3::hook, &fs);

        const char *name = "$.Sprites";
        for (uint32_t i = 0; name[i]; i++) w.ram.write8(NAMEP + i, (uint8_t) name[i]);
        w.ram.write8(NAMEP + (uint32_t) strlen(name), 0);

        // Load at the very start of APP: the file runs through the hole.
        const uint32_t dest = APP;
        w.ram.write32(CODE, SWI_FILE);
        w.cpu.set_reg(15, CODE);
        w.cpu.set_reg(0, 255);          // FSEntry_File 255: load file
        w.cpu.set_reg(1, NAMEP);
        w.cpu.set_reg(2, dest);
        w.cpu.set_reg(3, 0);

        w.cpu.step();                   // executes the SWI -> HostFS3

        // (1) It must have taken a data abort, not silently truncated.
        chk("unmapped page -> data abort", w.cpu.mode(), MODE_ABT);
        chk("abort vector entered", w.cpu.reg(15), (uint64_t) VEC_DABT);
        chk("abort returns to the SWI", w.cpu.reg(14), (uint64_t)(CODE + 8));
        chk("faulting address is the hole",
            w.cpu.reg(14) ? (w.mmu.fcse_pid(), (uint64_t)(APP + kHolePg * 0x1000u)) : 0,
            (uint64_t)(APP + kHolePg * 0x1000u));

        // Nothing before the hole may have been written either: the operation
        // is restarted wholesale, so it must not have started.
        uint32_t written = 0;
        for (uint32_t i = 0; i < kHolePg * 0x1000u; i++)
            if (w.ram.read8(APP + i) != 0) written++;
        chk("no partial write before the abort", written, 0);

        // (2) Now do what the kernel's AMB_LazyFixUp does: map the page, flush
        // the TLB, and return to the aborted instruction - our SWI.
        map_page(w.ram, kHolePg, true);
        w.cp15.write(0, 8, 7, 0, 0);                  // invalidate TLB
        w.cpu.set_cpsr_raw((w.cpu.spsr() & ~0x1Fu) | MODE_SVC);
        w.cpu.set_reg(15, CODE);
        w.cpu.set_reg(0, 255);
        w.cpu.set_reg(1, NAMEP);
        w.cpu.set_reg(2, dest);
        w.cpu.set_reg(3, 0);
        w.cpu.step();

        chk("SWI completed after fix-up", w.cpu.mode(), MODE_SVC);
        size_t bad = 0, first_bad = (size_t) -1;
        for (size_t i = 0; i < want.size(); i++)
            if (w.ram.read8(dest + (uint32_t) i) != want[i]) {
                if (first_bad == (size_t) -1) first_bad = i;
                bad++;
            }
        chk("every byte of the file arrived", bad, 0);
        chk("first bad byte (none)", first_bad, (uint64_t)(size_t) -1);
        chk("R4 reports the true file length", w.cpu.reg(4), kFileLen);
    }

    // ---- scenario 2: fully mapped buffer, no abort, exact bytes ---------
    {
        World w;
        mmu_setup(w, /*hole=*/false);
        w.cpu.set_swi_hook(HostFS3::hook, &fs);

        const char *name = "$.Sprites";
        for (uint32_t i = 0; name[i]; i++) w.ram.write8(NAMEP + i, (uint8_t) name[i]);
        w.ram.write8(NAMEP + (uint32_t) strlen(name), 0);

        const uint32_t dest = APP + 0x400;   // deliberately unaligned to a page
        w.ram.write32(CODE, SWI_FILE);
        w.cpu.set_reg(15, CODE);
        w.cpu.set_reg(0, 255);
        w.cpu.set_reg(1, NAMEP);
        w.cpu.set_reg(2, dest);
        w.cpu.set_reg(3, 0);
        w.cpu.step();

        chk("mapped buffer: no abort", w.cpu.mode(), MODE_SVC);
        size_t bad = 0;
        for (size_t i = 0; i < want.size(); i++)
            if (w.ram.read8(dest + (uint32_t) i) != want[i]) bad++;
        chk("mapped buffer: exact contents", bad, 0);
        chk("V clear on return", (w.cpu.cpsr() >> 28) & 1, 0);
    }

    // ---- scenario 3: setting a filetype must RENAME the host file --------
    // RISC OS routinely creates a file untyped and stamps the type on
    // afterwards (a save via OS_Find/OS_BPut, or the Filer copying a file). On
    // this filing system the type IS part of the name, so ignoring
    // FSEntry_File 1/2 leaves the file as Data for ever - which is how a
    // working Obey file became ",ffd" in hostroot, and Filer_Run on it then
    // reported &409, "no application loads a file of this type".
    {
        std::string base = std::string(root) + "/Script";
        { FILE *f = fopen((base + ",ffd").c_str(), "wb"); fputs("Echo hi", f); fclose(f); }

        World w;
        mmu_setup(w, /*hole=*/false);
        w.cpu.set_swi_hook(HostFS3::hook, &fs);

        const char *nm = "$.Script";
        for (uint32_t i = 0; nm[i]; i++) w.ram.write8(NAMEP + i, (uint8_t) nm[i]);
        w.ram.write8(NAMEP + (uint32_t) strlen(nm), 0);

        w.ram.write32(CODE, SWI_FILE);
        w.cpu.set_reg(15, CODE);
        w.cpu.set_reg(0, 1);                 // write catalogue information
        w.cpu.set_reg(1, NAMEP);
        w.cpu.set_reg(2, 0xFFFFEB00u);       // load address carrying type &FEB (Obey)
        w.cpu.set_reg(3, 0);
        w.cpu.step();

        struct stat st;
        chk("set type: renamed to ,feb", ::stat((base + ",feb").c_str(), &st) == 0, 1);
        chk("set type: old ,ffd gone",   ::stat((base + ",ffd").c_str(), &st) != 0, 1);

        // ...and the guest must now SEE it as Obey.
        w.cpu.set_reg(15, CODE);
        w.cpu.set_reg(0, 5);                 // read catalogue information
        w.cpu.set_reg(1, NAMEP);
        w.cpu.step();
        chk("set type: reads back as a file", w.cpu.reg(0), 1);
        chk("set type: filetype is &FEB", (w.cpu.reg(2) >> 8) & 0xFFF, 0xFEB);

        remove((base + ",feb").c_str());
    }

    // ---- filetype inferred from a host extension ------------------------
    // A file copied in from the Mac has no ",xxx" suffix. Reporting it as Data
    // makes a perfectly good JPEG unusable in the desktop - it cannot be
    // dragged to the Pinboard or opened by its owning application - which looks
    // to the user like the file arrived corrupted.
    {
        World w;
        mmu_setup(w, /*hole=*/false);
        w.cpu.set_swi_hook(HostFS3::hook, &fs);

        struct Case { const char *host; const char *risc; uint32_t type; const char *what; };
        const Case cases[] = {
            {"Wallpaper.jpg",  "$.Wallpaper/jpg",  0xC85, "jpg  -> JPEG"},
            {"Photo.JPEG",     "$.Photo/JPEG",     0xC85, "JPEG -> JPEG (case folded)"},
            {"Icon.png",       "$.Icon/png",       0xB60, "png  -> PNG"},
            {"Page.html",      "$.Page/html",      0xFAF, "html -> HTML"},
            {"Notes.txt",      "$.Notes/txt",      0xFFF, "txt  -> Text"},
            {"Blob.wibble",    "$.Blob/wibble",    0xFFD, "unknown stays Data"},
            {"Plain",          "$.Plain",          0xFFD, "no extension stays Data"},
        };

        for (const Case &c : cases) {
            std::string p2 = std::string(root) + "/" + c.host;
            FILE *f = fopen(p2.c_str(), "wb");
            fwrite("x", 1, 1, f);
            fclose(f);

            for (uint32_t i = 0; c.risc[i]; i++) w.ram.write8(NAMEP + i, (uint8_t) c.risc[i]);
            w.ram.write8(NAMEP + (uint32_t) strlen(c.risc), 0);
            w.ram.write32(CODE, SWI_FILE);
            w.cpu.set_reg(15, CODE);
            w.cpu.set_reg(0, 5);
            w.cpu.set_reg(1, NAMEP);
            w.cpu.step();
            chk(c.what, (w.cpu.reg(0) == 1) ? ((w.cpu.reg(2) >> 8) & 0xFFF) : 0xDEAD, c.type);
            remove(p2.c_str());
        }

        // An explicit ",xxx" suffix must still win over the extension: the
        // suffix is what RISC OS itself wrote, and it is authoritative.
        std::string p3 = std::string(root) + "/Override.jpg,fff";
        FILE *f = fopen(p3.c_str(), "wb");
        fwrite("x", 1, 1, f);
        fclose(f);
        const char *nm = "$.Override/jpg";
        for (uint32_t i = 0; nm[i]; i++) w.ram.write8(NAMEP + i, (uint8_t) nm[i]);
        w.ram.write8(NAMEP + (uint32_t) strlen(nm), 0);
        w.cpu.set_reg(15, CODE);
        w.cpu.set_reg(0, 5);
        w.cpu.set_reg(1, NAMEP);
        w.cpu.step();
        chk("explicit ,xxx beats the extension", (w.cpu.reg(2) >> 8) & 0xFFF, 0xFFF);
        remove(p3.c_str());
    }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Exercise external changes through the same FileSwitch SWI as !Boot.
    {
        World w;
        mmu_setup(w,false);
        w.cpu.set_swi_hook(HostFS3::hook,&fs);
        const std::string base=std::string(root)+"/Mixed";
        auto query=[&](const char *name) {
            for(unsigned i=0;i<=strlen(name);++i) w.ram.write8(NAMEP+i,name[i]);
            w.ram.write32(CODE,SWI_FILE);
            w.cpu.set_reg(15,CODE); w.cpu.set_reg(0,5); w.cpu.set_reg(1,NAMEP);
            w.cpu.step();
            return w.cpu.reg(0)==1 ? ((w.cpu.reg(2)>>8)&4095u) : 0xdeadU;
        };
        auto put=[](std::string path) {
            FILE *f=fopen(path.c_str(),"wb");
            if(f) { fputs("a",f); fclose(f); }
        };
        // Copyright (c) RISC OS Technologies 2026. All rights reserved.
        // SPDX-License-Identifier: CDDL-1.0
        namespace dir = std::filesystem;
        const auto home=dir::path(root)/"!SharedLibs";
        const auto libs=home/"lib/armeabihf";
        dir::create_directories(libs);
        const auto link=libs/"libsample.so.1,1c8";
        auto store=[](dir::path file,std::string bytes) {
            auto f=fopen(file.c_str(),"wb");
            if(!f) std::abort();
            fwrite(bytes.data(),1,bytes.size(),f);
            fclose(f);
        };
        auto record=[](std::string s) {
            std::string data("LINK\0\0\0\0",8);
            data[4]=char(s.size());
            return data+s;
        };
        const char *view="$.!SharedLibs.A15View.lib.armeabihf.libsample/so/1";
        // Copyright (c) RISC OS Technologies 2026. All rights reserved.
        const bool exact=!std::getenv("A15_NO_EXACT_VIEW");
        store(libs/"libsample.so.1,e1f","1234");
        chk("direct versioned ELF",query(view),exact?0xe1f:0xdead);
        dir::remove(libs/"libsample.so.1,e1f");
        chk("removed versioned ELF",query(view),0xdead);
        store(libs/"libsample.so,e1f","1234");
        chk("direct ELF",query("$.!SharedLibs.A15View.lib.armeabihf.libsample/so"),exact?0xe1f:0xdead);
        dir::create_symlink("libsample.so,e1f",libs/"libsample.so.1,e1f");
        chk("direct symlink excluded",query(view),0xdead);
        dir::remove(libs/"libsample.so.1,e1f");
        store(libs/"libsample.1.2.3.so,e1f","abcd");
        store(link,record("libsample/1/2/3/so"));
        chk("version before suffix",query(view),exact?0xe1f:0xdead);
        for(auto bad: {"libsample/2/9/so","libsample/1//9/so","libsample/1/x/so","libother/1/9/so"}) {
            std::string leaf=bad;
            for(auto &ch:leaf) if(ch=='/') ch='.';
            store(libs/(leaf+",e1f"),"invalid");
            store(link,record(bad));
            chk("invalid ABI fallback",query(view),0xdead);
        }
        const char *original="$.!SharedLibs.lib.armeabihf.libsample/so/1";
        store(libs/"libsample.so.1.0,e1f","abc");
        store(libs/"libsample.so.1.1,e1f","updated");
        auto v0=record("libsample/so/1/0"),v1=record("libsample/so/1/1");
        store(link,v0);
        chk("ordinary path retains link",query(original),0x1c8);
        chk("virtual ELF type",query(view),0xe1f);
        chk("first extent",w.cpu.reg(4),3);
        for (unsigned reason : {1u,2u}) {
            w.ram.write32(CODE,0xef000000u|HostFS3::kSwiBase);
            w.cpu.set_reg(15,CODE);w.cpu.set_reg(0,reason);w.cpu.set_reg(1,NAMEP);
            w.cpu.step();
            chk("no write via view",w.cpu.reg(1),0);
        }
        store(libs/"libsample.so.1","bare");
        chk("bare file disables alias",query(view),0xdead);
        dir::remove(libs/"libsample.so.1");
        store(libs/"next",v1);
        dir::rename(libs/"next",link);
        chk("retarget immediately",query(view),0xe1f);
        chk("new extent",w.cpu.reg(4),7);
        dir::remove(libs/"libsample.so.1.1,e1f");
        chk("no stale target",query(view),0xdead);
        dir::create_symlink("libsample.so.1.0,e1f",libs/"libsample.so.1.1,e1f");
        chk("no native symlink target",query(view),0xdead);
        for(auto s:{v0+"x",v0.substr(0,7),record("libsample/so/1/../../x"),record("other/so/1/0"),std::string("bad")}) {
            store(link,s);chk("invalid link fallback",query(view),0xdead);
        }
        store(link,v0);
        dir::create_directory(home/"A15View");
        chk("physical tree wins",query(view),0xdead);
        dir::remove_all(home);
        put(base+",fea");
        chk("first spelling scan",query("$.mixed"),0xfea);
        chk("cached folded spelling",query("$.MIXED"),0xfea);
        rename((base+",fea").c_str(),(base+",ffa").c_str());
        chk("Finder changed type",query("$.mixed"),0xffa);
        put(base);
        chk("bare file overrides cached type",query("$.Mixed"),0xffd);
        remove(base.c_str());
        chk("typed file visible again",query("$.Mixed"),0xffa);
        remove((base+",ffa").c_str());
        chk("external delete",query("$.Mixed"),0xdead);
        put(base+",feb");
        chk("recreate after miss",query("$.Mixed"),0xfeb);
        remove((base+",feb").c_str());
    }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Save through the real SWI. An unaligned payload crosses two 256 KiB
    // boundaries. Change all bytes on each pass, including the final byte.
    {
        const std::string path=std::string(root)+"/Overwrite,ffd";
        World w;
        mmu_setup(w,false);
        w.cpu.set_swi_hook(HostFS3::hook,&fs);
        const char name[]="$.Overwrite";
        for (unsigned i=0;i<sizeof name;++i) w.ram.write8(NAMEP+i,name[i]);
        w.ram.write32(CODE,SWI_FILE);
        constexpr uint32_t src=0x10003, extent=524319;
        unsigned pass=0;
        auto save=[&](uint32_t size) {
            ++pass;
            std::vector<uint8_t> data(size), result(size+1);
            for (uint32_t i=0;i<size;++i) {
                data[i]=uint8_t(i*71+(i>>8)+pass*29);
                w.ram.write8(src+i,data[i]);
            }
            w.cpu.set_reg(15,CODE);w.cpu.set_reg(0,0);
            w.cpu.set_reg(1,NAMEP);w.cpu.set_reg(2,0xfffffd00u);
            w.cpu.set_reg(4,src);w.cpu.set_reg(5,src+size);
            w.cpu.step();
            FILE *fp=fopen(path.c_str(),"rb");
            if (!fp) return false;
            const size_t got=fread(result.data(),1,result.size(),fp);
            const bool ok=feof(fp) && !ferror(fp) && got==size &&
                          (!size || !memcmp(data.data(),result.data(),size));
            fclose(fp);
            return ok;
        };
        chk("multi-chunk initial save",save(extent),1);
        chk("equal length replacement changes every byte",save(extent),1);
        chk("shorter replacement leaves no stale tail",save(extent-8193),1);
        chk("larger replacement extends the object",save(extent+65536),1);
        chk("save exactly one block",save(65536),1);
        chk("replace exactly one block",save(65536),1);
        chk("empty replacement",save(0),1);
        remove(path.c_str());
    }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Exercise whole files across non-adjacent sections, including a short
    // final run. Verify real host bytes after each save and guest bytes
    // after each load. The last two cases test late source/destination faults.
    for (int layout : {0,1,2,3}) {
        World w;
        w.ram.pages=true;
        w.cpu.set_arch_v7(true);
        mmu_setup(w,false);
        w.cpu.set_swi_hook(HostFS3::hook,&fs);
        constexpr uint32_t mb=1u<<20, start=4*mb+123, extent=8*mb+513;
        const std::string path=std::string(root)+"/StripeData,ffd";
        const char name[]="$.StripeData";
        memcpy(&w.ram.m[NAMEP],name,sizeof name);
        w.ram.write32(CODE,SWI_FILE);
        auto pa=[&](uint32_t va){
            const uint32_t sec=va>>20;
            if (layout==1 && (sec==6 || sec==10)) return va^(12u<<20);
            if (layout==2 && sec==11) return va-6*mb;
            return va;
        };
        for (unsigned i=4;i<=12;++i)
            w.ram.write32(TTB+4*i,(layout==3 && i==12)?0:pa(i*mb)|0xc02);
        std::vector<uint8_t> bytes(extent),back(extent+1);
        auto invoke=[&](bool load){
            w.cpu.set_reg(15,CODE);
            w.cpu.set_reg(0,load?255:0);
            w.cpu.set_reg(1,NAMEP);
            w.cpu.set_reg(2,load?start:0xfffffd00u);
            w.cpu.set_reg(4,start);
            w.cpu.set_reg(5,start+extent);
            w.cpu.step();
        };
        auto matches=[&](){
            FILE *f=fopen(path.c_str(),"rb");
            if(!f) return false;
            const auto n=fread(back.data(),1,back.size(),f);
            const bool ok=feof(f)&&!ferror(f)&&n==extent&&!memcmp(bytes.data(),back.data(),extent);
            fclose(f);
            return ok;
        };
        auto verify_load=[&](){
            memset(&w.ram.m[start-1],0xa5,extent+2);
            auto expected=w.ram.m;
            for(unsigned j=0;j<extent;++j) expected[pa(start+j)]=bytes[j];
            w.ram.range_bytes=0;
            invoke(true);
            chk("large load completed",w.cpu.mode(),MODE_SVC);
            chk("large load contents and both guards",
                !memcmp(&expected[start-1],&w.ram.m[start-1],extent+2),1);
            if(!getenv("A15_NO_DIRECT_FILES") && !getenv("A15_NO_FILE_PLAN") &&
               !getenv("CoreV5TE_WWATCH")) chk("large load JIT notification length",w.ram.range_bytes,extent);
        };
        FILE *fp=fopen(path.c_str(),"wb");
        chk("sparse fixture",fp && !ftruncate(fileno(fp),extent),1);
        if(fp) fclose(fp);
        if(layout==3) {
            memset(&w.ram.m[start],0x53,extent);
            invoke(false);
            chk("late save fault",w.cpu.mode(),MODE_ABT);
            chk("late save fault leaves host file intact",matches(),1);
            w.cpu.reset();
            w.cpu.set_reg(15,CODE);
            invoke(true);
            chk("late load fault",w.cpu.mode(),MODE_ABT);
            chk("late load fault leaves RAM intact",
                std::count(w.ram.m.begin()+start,w.ram.m.begin()+start+extent,0x53),extent);
        } else {
            verify_load();
            fp=fopen(path.c_str(),"r+b");
            if (fp) { fseek(fp,extent-1,SEEK_SET);fputc(0x91,fp);fclose(fp); }
            bytes.back()=0x91;
            verify_load();
            for (unsigned i=0;i<extent;++i) bytes[i]=uint8_t((i*71)^(i>>13)^(i>>20));
            fp=fopen(path.c_str(),"wb");
            chk("nonzero fixture",fp&&fwrite(bytes.data(),1,extent,fp)==extent,1);
            if(fp) fclose(fp);
            verify_load();
            for(int pass=0;pass<6;++pass) {
                if(pass==1) w.ram.m[pa(start)]^=0x81;
                if(pass==2) w.ram.m[pa(start+extent/2)]^=0x24;
                if(pass==3) w.ram.m[pa(start+extent-1)]^=0x63;
                if(pass==4) {
                    fp=fopen(path.c_str(),"r+b");
                    if(fp) { fseek(fp,mb+32,SEEK_SET);fputc(bytes[mb+32]^255,fp);fclose(fp); }
                    chk("host side edit detected",matches(),0);
                }
                if(pass==5) for(unsigned j=0;j<extent;++j) w.ram.m[start+j]^=0x55;
                for(unsigned j=0;j<extent;++j) bytes[j]=w.ram.m[pa(start+j)];
                invoke(false);
                chk("same-size save completed",w.cpu.mode(),MODE_SVC);
                chk("same-size save exact including external edits",matches(),1);
            }
            verify_load();
        }
        remove(path.c_str());
    }

    // ---- whole-file save probes lazy-mapped source and replaces type ------
    {
        const std::string base = std::string(root) + "/SaveMe";
        { FILE *f = fopen((base + ",fff").c_str(), "wb"); fputs("old", f); fclose(f); }

        World w;
        mmu_setup(w, /*hole=*/false);
        w.cpu.set_swi_hook(HostFS3::hook, &fs);
        const char *nm = "$.SaveMe";
        for (uint32_t i = 0; nm[i]; i++) w.ram.write8(NAMEP + i, (uint8_t) nm[i]);
        w.ram.write8(NAMEP + (uint32_t) strlen(nm), 0);
        const uint32_t src = APP + 0x800;
        const char payload[] = "new contents";
        for (uint32_t i = 0; i < sizeof(payload) - 1; i++) w.ram.write8(src + i, payload[i]);
        w.ram.write32(CODE, SWI_FILE);
        w.cpu.set_reg(15, CODE);
        w.cpu.set_reg(0, 0);                 // save
        w.cpu.set_reg(1, NAMEP);
        w.cpu.set_reg(2, 0xFFFFEB00u);       // filetype &FEB (typed save)
        w.cpu.set_reg(4, src);
        w.cpu.set_reg(5, src + (uint32_t)sizeof(payload) - 1);
        w.cpu.step();

        FILE *f = fopen((base + ",feb").c_str(), "rb");
        char got[sizeof(payload)] = {};
        size_t n = f ? fread(got, 1, sizeof(payload) - 1, f) : 0;
        if (f) fclose(f);
        chk("save writes the complete source", n == sizeof(payload) - 1 && !memcmp(got, payload, n), 1);
        struct stat st;
        chk("save replaces the old filetype sibling", ::stat((base + ",fff").c_str(), &st) != 0, 1);
        remove((base + ",feb").c_str());
    }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // FSEntry_File 7 uses pseudo-addresses. No source page is needed.
    {
        World w;
        mmu_setup(w,true);
        w.cpu.set_swi_hook(HostFS3::hook,&fs);
        const std::string base=std::string(root)+"/Extent";
        const char nm[]="$.Extent";
        for (unsigned i=0;i<sizeof nm;++i) w.ram.write8(NAMEP+i,nm[i]);
        w.ram.write32(CODE,SWI_FILE);
        auto create=[&](uint32_t start,uint32_t end,uint32_t load) {
            w.cpu.set_reg(15,CODE);
            w.cpu.set_reg(0,7); w.cpu.set_reg(1,NAMEP); w.cpu.set_reg(2,load);
            w.cpu.set_reg(4,start); w.cpu.set_reg(5,end);
            w.cpu.step();
        };
        create(0x40000000,0x40100000,0xfffffd00);
        struct stat st{};
        const auto typed=base+",ffd";
        chk("create typed extent",stat(typed.c_str(),&st)==0,1);
        chk("create nonzero pseudo-start",st.st_size,1u<<20);
        FILE *f=fopen(typed.c_str(),"rb");
        chk("first byte readable",f?fgetc(f):-1,0);
        if(f) fseek(f,-1,SEEK_END);
        chk("last byte readable",f?fgetc(f):-1,0);
        chk("EOF follows extent",f && fgetc(f)==EOF,1);
        if(f)fclose(f);
        create(20,19,0);
        chk("invalid extent preserves old file",!stat(typed.c_str(),&st)&&st.st_size==(1u<<20),1);
        create(0,0,0);
        chk("empty untyped replacement",!stat(base.c_str(),&st)&&!st.st_size,1);
        chk("old typed file removed",stat(typed.c_str(),&st)!=0,1);
        remove(base.c_str()); remove(typed.c_str());
    }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Stream over two chunk boundaries, then reuse the same buffer at EOF.
    for (int variant : {0,1,2}) {
        const bool large = variant != 0;
        const bool fragmented = variant == 2;
        World w;
        w.ram.pages = large;
        w.cpu.set_arch_v7(large);
        mmu_setup(w, false);
        for (unsigned i=0; i<256; ++i)
            w.ram.write32(L2+i*4,(APP+i*4096)|(large ? 0x32 : 0xff2));
        if (fragmented) w.ram.write32(L2+8,(APP+200*4096)|0x32);
        w.cpu.set_swi_hook(HostFS3::hook,&fs);
        const char name[]="$.Stream";
        for (unsigned i=0; i<sizeof name; ++i) w.ram.write8(NAMEP+i,name[i]);
        constexpr uint32_t start=APP+4093, len=524327;
        auto pattern=[](unsigned i){return uint8_t((i*13)^(i>>14));};
        auto call=[&](unsigned op,unsigned reason,unsigned handle,unsigned dest,unsigned n,unsigned off) {
            w.ram.write32(CODE,0xef000000u|(HostFS3::kSwiBase+op));
            w.cpu.set_reg(15,CODE);
            w.cpu.set_reg(0,reason); w.cpu.set_reg(1,handle);
            w.cpu.set_reg(2,dest); w.cpu.set_reg(3,n); w.cpu.set_reg(4,off);
            w.cpu.step();
            chk("stream SWI completed",w.cpu.mode(),MODE_SVC);
        };
        chk("stream mapping granule",w.cpu.direct_slice_bytes(),large?4096:1024);
        for(unsigned i=0;i<len;++i)w.ram.write8(start+i,pattern(i));
        call(0,1,NAMEP,0,0,0);
        const auto h=w.cpu.reg(1);
        chk("stream handle opened",h!=0,1);
        if (fragmented) memset(&w.ram.m[APP+200*4096],0x56,4096);
        call(2,0,h,start,len,3);
        chk("only continuous authorized chunks use direct writes",w.ram.spans,
            !large || getenv("A15_NO_DIRECT_FILES") ? 0 : fragmented ? 1 : 2);
        if (fragmented) memset(&w.ram.m[APP+200*4096],0xab,4096);
        memset(&w.ram.m[start-1],0xab,len+12);
        call(1,0,h,start,len+10,3);
        unsigned bad=0;
        for(unsigned i=0;i<len;++i) {
            const auto a=start+i;
            if (fragmented && (a>>12)==(APP>>12)+2) {
                bad+=w.ram.read8(a)!=0xab || w.ram.read8(a+198*4096)!=0x56;
            } else bad+=w.ram.read8(a)!=pattern(i);
        }
        chk("all streamed bytes match",bad,0);
        chk("unaligned first guard",w.ram.read8(start-1),0xab);
        chk("EOF padding",w.ram.read8(start+len+9),0);
        chk("unaligned last guard",w.ram.read8(start+len+10),0xab);
        call(1,0,h,start,len,len+2);
        chk("last file byte",w.ram.read8(start),pattern(len-1));
        bad=0;
        for(unsigned i=1;i<len;++i) {
            const auto a=start+i;
            bad+=w.ram.read8(fragmented && (a>>12)==(APP>>12)+2 ? a+198*4096 : a)!=0;
        }
        chk("no stale data past EOF across chunks",bad,0);
        call(4,0,h,0,0,0);
        // Copyright (c) RISC OS Technologies 2026. All rights reserved.
        // File 255 uses an independent offset for each contiguous guest run.
        // Generate the input independently of the guest write path.
        std::vector<uint8_t> source(len);
        for(unsigned i=0;i<len;++i) source[i]=pattern(i);
        FILE *src=fopen((std::string(root)+"/Stream").c_str(),"wb");
        chk("whole-file fixture",src && fwrite(source.data(),1,len,src)==len,1);
        if(src) fclose(src);
        memset(&w.ram.m[start-1],0x91,len+2);
        if(fragmented) memset(&w.ram.m[APP+200*4096],0x91,4096);
        w.ram.spans=0;
        w.ram.probe_writes=0;w.ram.range_bytes=0;
        call(5,255,NAMEP,start,0,0);
        if (large && !getenv("A15_NO_DIRECT_FILES") && !getenv("CoreV5TE_WWATCH"))
            chk("planned File255 avoids probe stores",w.ram.probe_writes==0,!getenv("A15_NO_FILE_PLAN"));
        if (large && !getenv("A15_NO_DIRECT_FILES"))
            chk("whole-file notification length",w.ram.range_bytes,len);
        chk("whole-file size",w.cpu.reg(4),len);
        chk("whole-file run count",w.ram.spans,
            !large || getenv("A15_NO_DIRECT_FILES") ? 0 : fragmented ? 3 : 1);
        bad=0;
        for(unsigned i=0;i<len;++i) {
            const auto a=start+i;
            if(fragmented && (a>>12)==(APP>>12)+2) {
                bad+=w.ram.read8(a)!=0x91 || w.ram.read8(a+198*4096)!=source[i];
            } else bad+=w.ram.read8(a)!=source[i];
        }
        chk("whole-file offsets across disjoint physical pages",bad,0);
        chk("whole-file leading guard",w.ram.read8(start-1),0x91);
        chk("whole-file trailing guard",w.ram.read8(start+len),0x91);
        if (large && !fragmented) {
            // A refused span must restart on the ordinary page path.
            w.ram.reject_span=true;
            memset(&w.ram.m[start],0x57,len);
            call(5,255,NAMEP,start,0,0);
            chk("refused span uses buffered load",memcmp(&w.ram.m[start],source.data(),len)==0,1);
            w.ram.reject_span=false;
            memset(&w.ram.m[start],0x63,len);
            // Abort near the end of a large load. The preceding bytes
            // must be untouched, even after earlier runs were validated.
            w.ram.write32(L2+4*126,0);
            w.cp15.write(0,8,7,0,0);
            w.ram.write32(CODE,SWI_FILE);
            w.cpu.set_reg(15,CODE);
            w.cpu.set_reg(0,255);w.cpu.set_reg(1,NAMEP);w.cpu.set_reg(2,start);
            w.cpu.step();
            chk("large late hole abort",w.cpu.mode(),MODE_ABT);
            chk("large late hole FAR",w.cp15.far(),APP+126*4096);
            chk("large late hole restart PC",w.cpu.reg(14),CODE+8);
            chk("large late hole no partial data",std::count(w.ram.m.begin()+start,
                 w.ram.m.begin()+start+len,uint8_t(0x63)),len);
        }
        remove((std::string(root)+"/Stream").c_str());
    }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    {
        World w; mmu_setup(w,false); w.cpu.set_swi_hook(HostFS3::hook,&fs);
        const auto move=[&](const char *from,const char *to) {
            for(unsigned i=0;i<=strlen(from);i++)w.ram.write8(NAMEP+i,from[i]);
            for(unsigned i=0;i<=strlen(to);i++)w.ram.write8(NAMEP+256+i,to[i]);
            w.ram.write32(CODE,SWI_FILE+1);w.cpu.set_reg(15,CODE);
            w.cpu.set_reg(0,8);w.cpu.set_reg(1,NAMEP);w.cpu.set_reg(2,NAMEP+256);
            w.cpu.step();return w.cpu.reg(1)==0;
        };
        std::string dir=std::string(root)+"/Cache";
        mkdir(dir.c_str(),0755);
        auto put=[](std::string p){if(auto f=fopen(p.c_str(),"wb")){fputs("font",f);fclose(f);}};
        put(dir+"/fc.cache-8.NEW");
        chk("publish dot-separated cache",move("$.Cache.fc/cache-8/NEW","$.Cache.fc/cache-8"),1);
        chk("cache file arrived",access((dir+"/fc.cache-8").c_str(),F_OK),0);
        chk("cannot replace existing file",move("$.Sprites","$.Cache.fc/cache-8"),0);
        chk("typed sibling collision",move("$.Cache.fc/cache-8","$.SPRITES"),0);
        chk("missing destination parent",move("$.Sprites","$.Absent.File"),0);
        chk("invalid source",move("$.Gone","$.Cache.None"),0);
        chk("escape via dots refused",move("$.Sprites","$.//.Outside"),0);
        chk("typed object moved",move("$.Sprites","$.Cache.Bitmap"),1);
        chk("type suffix retained",access((dir+"/Bitmap,ff9").c_str(),F_OK),0);
        chk("typed object restored",move("$.Cache.Bitmap","$.Sprites"),1);
        chk("move directory",move("$.Cache","$.Updated"),1);
        chk("restore directory",move("$.Updated","$.Cache"),1);
        remove((dir+"/fc.cache-8").c_str());rmdir(dir.c_str());
    }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // A RISC OS hard space is one byte. Test a directory created by the
    // guest, a host-created typed file and all three enumeration formats.
    {
        World w; mmu_setup(w,false); w.cpu.set_swi_hook(HostFS3::hook,&fs);
        const std::string parent=std::string(root)+"/WebKitCache";
        const std::string dir=parent+"/Version 16";
        mkdir(parent.c_str(),0755);
        const std::string hard="$.WebKitCache.Version\xa0" "16";
        auto call=[&](const std::string &name,unsigned reason,bool list=false){
            for(unsigned i=0;i<=name.size();++i)w.ram.write8(NAMEP+i,name[i]);
            w.ram.write32(CODE,SWI_FILE+unsigned(list));w.cpu.set_reg(15,CODE);
            w.cpu.set_reg(0,reason);w.cpu.set_reg(1,NAMEP);w.cpu.set_reg(2,APP);
            w.cpu.set_reg(3,1);w.cpu.set_reg(4,0);w.cpu.set_reg(5,1024);
            w.cpu.step();
            return w.cpu.reg(list?3:0);
        };
        call(hard,8);
        chk("hard space creates host folder",access(dir.c_str(),F_OK)==0,1);
        mkdir(dir.c_str(),0755);
        chk("hard space directory visible",call(hard,5),2);
        chk("writable directory is not locked",w.cpu.reg(5)&8,0);
        chk("directory owner can write",w.cpu.reg(5)&2,2);
        const auto file=dir+"/ Example image.png,c85";
        if(auto fp=fopen(file.c_str(),"wb"))fclose(fp);
        const std::string leaf="\xa0" "Example\xa0" "image/png";
        chk("leading and internal hard space",call(hard+"."+leaf,5),1);
        for(unsigned reason:{14,15,19}){
            chk("spaced folder enumerated",call(hard,reason,true),1);
            unsigned at=APP+(reason==14?0:reason==15?20:29);
            std::string found;
            for(unsigned i=0;i<256 && w.ram.read8(at+i);++i)found+=char(w.ram.read8(at+i));
            chk("hard spaces survive listing",found==leaf,1);
            chk("listed file reopens",call(hard+"."+found,5),1);
        }
        remove(file.c_str());rmdir(dir.c_str());
        auto utf=parent+"/A\xc2\xa0" "B";
        if(auto fp=fopen(utf.c_str(),"wb"))fclose(fp);
        chk("preserve UTF8 continuation",call("$.WebKitCache.A\xc2\xa0" "B",5),1);
        remove(utf.c_str());rmdir((parent+"/Version\xa0" "16").c_str());rmdir(parent.c_str());
    }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // Sparse fixtures in this test's private mkdtemp tree.
    {
        namespace path=std::filesystem;
        const auto records=path::path(root)/"!Boot/Choices/WWW/Iris/cache/WebKitCache/Version 16/Records";
        const auto partition=records/std::string(40,'A');
        const auto folder=partition/"Resource";
        path::create_directories(folder);
        auto create=[&](unsigned id,unsigned mib) {
            const auto file=folder/(std::string(40,"0123456789ABCDEF"[id])+",fff");
            const unsigned char key[]={16,0,0,0,0,0,0,0,1,8,0,0,0,1,'R','e','s','o','u','r','c','e',
                8,0,0,0,1,'h','t','t','p',':','/','/','x',255,255,255,255};
            FILE *fp=fopen(file.c_str(),"wb");
            if (!fp) abort();
            fwrite(key,1,sizeof key,fp);
            for(int i=0;i<20;i++) fputc(17*id,fp);
            for(int i=0;i<20;i++) fputc(170,fp);
            fflush(fp);
            if(ftruncate(fileno(fp),mib<<20)) abort();
            fclose(fp);
            return file;
        };
        const auto old=create(1,40), recent=create(2,32), held=create(3,38);
        const timeval then[2]={{100,0},{100,0}};
        if(utimes(old.c_str(),then) || utimes(held.c_str(),then)) abort();
        const auto bad=create(4,150);
        if(utimes(bad.c_str(),then)) abort();
        path::rename(bad,folder/(std::string(40,'5')+",fff"));
        const auto hard=create(6,1);
        path::create_hard_link(hard,partition/"keep");
        path::create_symlink(held,folder/(std::string(40,'7')+",fff"));
        const auto other=records/std::string(40,'B');
        path::create_directory_symlink(partition,other);
        const auto notes=folder/"notes,fff";
        fclose(fopen(notes.c_str(),"wb"));
        struct stat pinned{};
        stat(held.c_str(),&pinned);
        auto active=[&](const struct stat &st){return pinned.st_ino==st.st_ino;};
        IrisCache cache;
        cache.written(root,recent.string(),1,active,false);
        chk("cache requires volume handshake",path::exists(old),1);
        cache.enable(root);
        cache.written(root,notes.string(),1,active,false);
        chk("unrelated write ignores cache",path::exists(old),1);
        cache.written(root,recent.string(),1,active,false);
        chk("evict oldest record",path::exists(old),0);
        chk("preserve recent record",path::exists(recent),1);
        chk("open record survives",path::exists(held),1);
        chk("mismatched key survives",path::exists(folder/(std::string(40,'5')+",fff")),1);
        chk("preserve hard link",path::hard_link_count(hard),2);
        chk("preserve leaf symlink",path::is_symlink(folder/(std::string(40,'7')+",fff")),1);
        chk("preserve directory link",path::is_symlink(other),1);
        chk("unrelated file preserved",path::exists(notes),1);
        cache.enable(root);
        cache.written(root,recent.string(),1,active,false);
        chk("invalid record cannot trigger eviction",path::exists(recent),1);
        path::remove_all(path::path(root)/"!Boot");
    }

    // ---- tidy up --------------------------------------------------------
    {
        std::string p = std::string(root) + "/Sprites,ff9";
        remove(p.c_str());
        rmdir(root);
    }

    printf("test_hostfs3: %d/%d passed\n", passed, total);
    return passed == total ? 0 : 1;
}
