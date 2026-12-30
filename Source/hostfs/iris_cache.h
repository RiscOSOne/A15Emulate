// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#ifdef _WIN32
#include "../windows/host_fs.h"
#else
#include <dirent.h>
#endif
#include <fcntl.h>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace corev5te {
// WebKit 2.40 estimates a few KiB per record at startup. On Iris the
// response body is inline, so periodically reconcile with the actual sizes.
class IrisCache {
    struct Dir {
        DIR *stream;
        explicit Dir(int parent, const char *name) : stream(nullptr) {
            int fd=openat(parent,name,O_DIRECTORY|O_RDONLY|O_NOFOLLOW|O_CLOEXEC);
            if (fd>=0 && !(stream=fdopendir(fd))) close(fd);
        }
        Dir(const Dir&)=delete;
        ~Dir() { if (stream) closedir(stream); }
        int fd() const { return stream ? dirfd(stream) : -1; }
    };
    struct Entry {
        std::string partition, name;
        struct stat info;
    };
    static constexpr uint64_t high=100ull<<20, low=80ull<<20;
    uint64_t remaining=0;
    std::string base;

    static bool hex40(const std::string &s) {
        return s.size()>=40 && s.find_first_not_of("0123456789ABCDEF")>=40;
    }
    static bool shape(const std::string &s) {
        return s.size()==44 && hex40(s) && s.compare(40,4,",fff")==0;
    }
    static bool same(const struct stat &a,const struct stat &b) {
        return S_ISREG(b.st_mode) && b.st_nlink==1 && a.st_dev==b.st_dev &&
               a.st_ino==b.st_ino && a.st_size==b.st_size && a.st_mtime==b.st_mtime;
    }
    static bool matches(const uint8_t *p,const std::string &name) {
        constexpr char digits[]="0123456789ABCDEF";
        for (int i=0;i<20;i++)
            if (name[2*i]!=digits[p[i]>>4] || name[2*i+1]!=digits[p[i]&15]) return false;
        return true;
    }
    static bool record(int fd,const Entry &e) {
        // Accept only complete v16 HTTP resource keys matching BOTH the
        // on-disc record name and its enclosing partition. Never follow links.
        uint8_t h[35],keys[44];
        static constexpr uint8_t prefix[]={16,0,0,0,0,0,0,0,1,8,0,0,0,1,'R','e','s','o','u','r','c','e'};
        struct stat st{};
        if (fstat(fd,&st) || !same(e.info,st) || pread(fd,h,sizeof h,0)!=sizeof h ||
            memcmp(h,prefix,sizeof prefix) || h[26]!=1 ||
            (memcmp(h+27,"https://",8) && memcmp(h+27,"http://",7))) return false;
        uint32_t len=0;
        memcpy(&len,h+22,4);
        if (len<8 || len>65536 || st.st_size<off_t(len)+120 ||
            pread(fd,keys,sizeof keys,27+len)!=sizeof keys) return false;
        return !memcmp(keys,"\xff\xff\xff\xff",4) && matches(keys+4,e.name) && matches(keys+24,e.partition);
    }
    template<class InUse>
    void reconcile(int root,InUse active,bool trace) {
        Dir records(root,"Records");
        if (!records.stream) return;
        std::vector<Entry> files;
        uint64_t total=0;
        while (auto *part=readdir(records.stream)) {
            std::string id(part->d_name);
            if (id.size()!=40 || !hex40(id)) continue;
            Dir partition(records.fd(),id.c_str());
            if (!partition.stream) continue;
            Dir resources(partition.fd(),"Resource");
            if (!resources.stream) continue;
            while (auto *item=readdir(resources.stream)) {
                std::string name(item->d_name);
                struct stat st{};
                if (!shape(name) || fstatat(resources.fd(),name.c_str(),&st,AT_SYMLINK_NOFOLLOW) ||
                    !S_ISREG(st.st_mode) || st.st_nlink!=1 || st.st_size<=0) continue;
                total+=st.st_size;
                files.push_back({id,name,st});
            }
        }
        if (total>high) {
            // A matching filename alone is not evidence of disk pressure.
            // Only pay for key reads if the inexpensive size pass reached
            // the threshold. Check again at removal in case a file changed.
            files.erase(std::remove_if(files.begin(),files.end(),[&](const Entry &e){
                Dir partition(records.fd(),e.partition.c_str());
                Dir resources(partition.fd(),"Resource");
                const int fd=resources.stream ?
                    openat(resources.fd(),e.name.c_str(),O_RDONLY|O_NOFOLLOW|O_NONBLOCK|O_CLOEXEC) : -1;
                const bool valid=fd>=0 && record(fd,e);
                if (fd>=0) close(fd);
                if (!valid) total-=e.info.st_size;
                return !valid;
            }),files.end());
            if (total<=high) { remaining=high-total; return; }
            std::sort(files.begin(),files.end(),[](const Entry &a,const Entry &b){
                return std::max(a.info.st_mtime,a.info.st_atime)<std::max(b.info.st_mtime,b.info.st_atime);
            });
            unsigned removed=0;
            for (const auto &e:files) {
                if (total<=low) break;
                if (active(e.info)) continue;
                Dir partition(records.fd(),e.partition.c_str());
                if (!partition.stream) continue;
                Dir resources(partition.fd(),"Resource");
                if (!resources.stream) continue;
                int fd=openat(resources.fd(),e.name.c_str(),O_RDONLY|O_NOFOLLOW|O_NONBLOCK|O_CLOEXEC);
                if (fd<0) continue;
                struct stat last{};
                if (record(fd,e) && !fstatat(resources.fd(),e.name.c_str(),&last,AT_SYMLINK_NOFOLLOW)
                    && same(e.info,last) && !unlinkat(resources.fd(),e.name.c_str(),0)) {
                    total-=e.info.st_size;
                    removed++;
                }
                close(fd);
            }
            if (trace) fprintf(stderr,"  FS  Iris cache evicted=%u remaining=%llu\n",removed,(unsigned long long)total);
        }
        remaining=total<high ? high-total : 0;
    }
public:
    void enable(const std::string &root) {
        base=root+"/!Boot/Choices/WWW/Iris/cache/WebKitCache/Version 16/Records/";
        remaining=0;
    }
    template<class InUse>
    void written(const std::string &root,const std::string &path,uint64_t size,InUse active,bool trace) {
        if (base.empty() || !size || path.size()!=base.size()+94 ||
            path.compare(0,base.size(),base) || path.compare(base.size()+40,10,"/Resource/") ||
            !shape(path.substr(path.size()-44))) return;
        if (size<=remaining) { remaining-=size; return; }
        // Walk each component relative to a pinned directory descriptor.
        int fd=open(root.c_str(),O_DIRECTORY|O_RDONLY|O_NOFOLLOW|O_CLOEXEC);
        for (const char *part:{"!Boot","Choices","WWW","Iris","cache","WebKitCache","Version 16"}) {
            if (fd<0) return;
            int next=openat(fd,part,O_DIRECTORY|O_RDONLY|O_NOFOLLOW|O_CLOEXEC);
            close(fd);
            fd=next;
        }
        if (fd>=0) { reconcile(fd,active,trace); close(fd); }
    }
};
}
