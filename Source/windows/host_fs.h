// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
#pragma once
#include <windows.h>
#undef far
#undef near
#include <io.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <cstdio>
#include <cerrno>
#include <cstdint>
#include <string>
#include "leaf.h"

namespace corev5te {
constexpr int O_DIRECTORY=0x40000000, O_NOFOLLOW=0, O_NONBLOCK=0, O_CLOEXEC=0;
constexpr int AT_SYMLINK_NOFOLLOW=0, ST_RDONLY=1;
#ifndef S_IWUSR
constexpr int S_IWUSR=_S_IWRITE;
#endif
// Keep native NTFS file identities. CRT st_ino does not distinguish files.
struct stat {
    uint64_t st_dev, st_ino;
    int64_t st_size, st_mtime, st_atime;
    unsigned st_mode, st_nlink;
    int64_t modified_ticks;
};
struct statvfs { uint64_t f_frsize, f_bavail, f_flag; };
inline int statvfs(const char* path,struct statvfs* info) {
    ULARGE_INTEGER free{};
    if(!GetDiskFreeSpaceExA(path,&free,nullptr,nullptr)) return -1;
    *info={1,free.QuadPart,0};
    return 0;
}
inline HANDLE os_file(int fd) { return reinterpret_cast<HANDLE>(_get_osfhandle(fd)); }
inline bool permitted_path(const std::string& path,bool missing=false) {
    // Operate under the portable directory only. Reject junctions at any
    // level including HostFS itself, even on a create or a recursive delete.
    if(path!="HostFS" && path.compare(0,7,"HostFS/")) { errno=EACCES; return false; }
    if(path.find_first_of("\\:")!=std::string::npos) { errno=EACCES; return false; }
    for(size_t at=0;;) {
        auto end=path.find('/',at);
        auto part=path.substr(at,end-at);
        if(part.empty() || part.back()=='.' || part.back()==' ') { errno=EACCES; return false; }
        DWORD flags=GetFileAttributesA(path.substr(0,end).c_str());
        if(flags==INVALID_FILE_ATTRIBUTES) {
            DWORD e=GetLastError();
            errno=(e==ERROR_FILE_NOT_FOUND || e==ERROR_PATH_NOT_FOUND)?ENOENT:EACCES;
            return missing && end==std::string::npos && errno==ENOENT;
        }
        if(flags&FILE_ATTRIBUTE_REPARSE_POINT) { errno=EACCES; return false; }
        if(end==std::string::npos) return true;
        at=end+1;
    }
}
inline int file_info(HANDLE h,struct stat* st) {
    BY_HANDLE_FILE_INFORMATION i{};
    if(!GetFileInformationByHandle(h,&i) || (i.dwFileAttributes&FILE_ATTRIBUTE_REPARSE_POINT)) return -1;
    const auto stamp=[](FILETIME t) {
        return int64_t(((uint64_t(t.dwHighDateTime)<<32)|t.dwLowDateTime)/10000000)-11644473600LL;
    };
    st->modified_ticks=(int64_t(i.ftLastWriteTime.dwHighDateTime)<<32)|i.ftLastWriteTime.dwLowDateTime;
    st->st_dev=i.dwVolumeSerialNumber;
    st->st_ino=(uint64_t(i.nFileIndexHigh)<<32)|i.nFileIndexLow;
    st->st_size=(int64_t(i.nFileSizeHigh)<<32)|i.nFileSizeLow;
    st->st_atime=stamp(i.ftLastAccessTime); st->st_mtime=stamp(i.ftLastWriteTime);
    st->st_mode=(i.dwFileAttributes&FILE_ATTRIBUTE_DIRECTORY)?_S_IFDIR:_S_IFREG;
    if(!(i.dwFileAttributes&FILE_ATTRIBUTE_READONLY)) st->st_mode|=S_IWUSR;
    st->st_nlink=i.nNumberOfLinks;
    return 0;
}
inline int fstat(int fd,struct stat* st) { return file_info(os_file(fd),st); }
inline int stat(const char* path,struct stat* st) {
    if(!permitted_path(path)) return -1;
    HANDLE h=CreateFileA(path,FILE_READ_ATTRIBUTES,FILE_SHARE_READ|FILE_SHARE_WRITE|FILE_SHARE_DELETE,
        nullptr,OPEN_EXISTING,FILE_FLAG_BACKUP_SEMANTICS|FILE_FLAG_OPEN_REPARSE_POINT,nullptr);
    if(h==INVALID_HANDLE_VALUE) return -1;
    int r=file_info(h,st); CloseHandle(h); return r;
}
inline int lstat(const char* path,struct stat* st) { return stat(path,st); }
inline int open(const char* path,int flags) {
    if(!permitted_path(path)) return -1;
    bool directory=flags&O_DIRECTORY,writeable=flags&O_WRONLY;
    HANDLE h=CreateFileA(path,writeable?GENERIC_WRITE:GENERIC_READ,
        FILE_SHARE_READ|FILE_SHARE_WRITE|FILE_SHARE_DELETE,nullptr,OPEN_EXISTING,
        FILE_FLAG_OPEN_REPARSE_POINT|FILE_FLAG_BACKUP_SEMANTICS,nullptr);
    if(h==INVALID_HANDLE_VALUE) return -1;
    struct stat st{};
    if(!file_info(h,&st) && bool(S_ISDIR(st.st_mode))==directory && (!writeable||st.st_nlink==1)) {
        int fd=_open_osfhandle(intptr_t(h),_O_BINARY|_O_NOINHERIT|(writeable?_O_WRONLY:_O_RDONLY));
        if(fd>=0) return fd;
    }
    CloseHandle(h); return -1;
}
inline FILE* fopen(const char* path,const char* mode) {
    if(!permitted_path(path,mode[0]=='w')) return nullptr;
    if(mode[0]=='w'||strchr(mode,'+')) {
        struct stat st{};
        if(!stat(path,&st) && st.st_nlink>1) return nullptr;
    }
    return std::fopen(path,mode);
}
inline int remove(const char* path) { return permitted_path(path)&&DeleteFileA(path)?0:-1; }
inline int unlink(const char* path) { return remove(path); }
inline int rmdir(const char* path) { return permitted_path(path)&&RemoveDirectoryA(path)?0:-1; }
inline int mkdir(const char* path,int) { return permitted_path(path,true)&&CreateDirectoryA(path,nullptr)?0:-1; }
inline int rename(const char* from,const char* to) {
    return permitted_path(from)&&permitted_path(to,true)&&MoveFileExA(from,to,MOVEFILE_REPLACE_EXISTING)?0:-1;
}
inline int mkstemp(char* path) {
    if(!permitted_path(path,true) || _mktemp_s(path,strlen(path)+1)) return -1;
    return _open(path,_O_BINARY|_O_NOINHERIT|_O_RDWR|_O_CREAT|_O_EXCL,_S_IREAD|_S_IWRITE);
}
inline int fchmod(int fd,int mode) {
    FILE_BASIC_INFO info{};
    if(!GetFileInformationByHandleEx(os_file(fd),FileBasicInfo,&info,sizeof info)) return -1;
    if(mode&S_IWUSR) info.FileAttributes&=~FILE_ATTRIBUTE_READONLY;
    else info.FileAttributes|=FILE_ATTRIBUTE_READONLY;
    if(!info.FileAttributes) info.FileAttributes=FILE_ATTRIBUTE_NORMAL;
    return SetFileInformationByHandle(os_file(fd),FileBasicInfo,&info,sizeof info)?0:-1;
}
inline int ftruncate(int fd,int64_t length) { return _chsize_s(fd,length)?-1:0; }
inline ssize_t pread(int fd,void* data,size_t n,int64_t pos) {
    // HostFS has a single owner. Preserve the CRT cursor for later buffered I/O.
    auto old=_telli64(fd);
    if(old<0 || _lseeki64(fd,pos,SEEK_SET)<0) return -1;
    int r=_read(fd,data,unsigned(n>INT_MAX?INT_MAX:n));
    return _lseeki64(fd,old,SEEK_SET)<0?-1:r;
}
inline std::string relative_target(int parent,const char* leaf) {
    if(parent<0 || !*leaf || strpbrk(leaf,"/\\:") || !strcmp(leaf,".") || !strcmp(leaf,"..")) return {};
    char dir[32768],root[32768];
    DWORD n=GetFinalPathNameByHandleA(os_file(parent),dir,sizeof dir,FILE_NAME_NORMALIZED);
    DWORD len=GetFullPathNameA("HostFS",sizeof root,root,nullptr);
    if(!n || n>=sizeof dir || !len || len>=sizeof root) return {};
    std::string path(dir);
    if(!path.compare(0,4,"\\\\?\\")) path.erase(0,4);
    if(_strnicmp(path.c_str(),root,len) || (path.size()!=len && path[len]!='\\')) return {};
    path="HostFS"+path.substr(len)+"/"+leaf;
    for(auto& c:path) if(c=='\\') c='/';
    return path;
}
inline int openat(int fd,const char* leaf,int flags) { return open(relative_target(fd,leaf).c_str(),flags); }
inline int fstatat(int fd,const char* leaf,struct stat* st,int) { return stat(relative_target(fd,leaf).c_str(),st); }
inline int unlinkat(int fd,const char* leaf,int) { return remove(relative_target(fd,leaf).c_str()); }
inline int move_exclusive(int a,const char* from,int b,const char* to) {
    std::string src=relative_target(a,from),dst=relative_target(b,to);
    return permitted_path(src)&&permitted_path(dst,true)&&MoveFileExA(src.c_str(),dst.c_str(),0)?0:-1;
}
struct dirent { std::string d_name; };
struct DIR { int fd; HANDLE search; WIN32_FIND_DATAA entry; bool first; dirent current; };
inline DIR* fdopendir(int fd) {
    if(fd<0) return nullptr;
    std::string pattern=relative_target(fd,"*");
    if(pattern.empty()) return nullptr;
    auto d=new DIR{fd,INVALID_HANDLE_VALUE,{},true,{}};
    d->search=FindFirstFileExA(pattern.c_str(),FindExInfoBasic,&d->entry,FindExSearchNameMatch,nullptr,0);
    if(d->search==INVALID_HANDLE_VALUE && GetLastError()!=ERROR_FILE_NOT_FOUND) { delete d; return nullptr; }
    return d;
}
inline DIR* opendir(const char* path) {
    int fd=open(path,O_DIRECTORY);
    if(fd<0) return nullptr;
    DIR* d=fdopendir(fd);
    if(!d) _close(fd);
    return d;
}
inline dirent* readdir(DIR* d) {
    if(d->search==INVALID_HANDLE_VALUE) { errno=0; return nullptr; }
    do {
        if(!d->first && !FindNextFileA(d->search,&d->entry)) {
            errno=GetLastError()==ERROR_NO_MORE_FILES?0:EIO; return nullptr;
        }
        d->first=false;
    } while(d->entry.dwFileAttributes&FILE_ATTRIBUTE_REPARSE_POINT);
    d->current.d_name=d->entry.cFileName;
    return &d->current;
}
inline int dirfd(DIR* d) { return d->fd; }
inline int closedir(DIR* d) {
    if(d->search!=INVALID_HANDLE_VALUE) FindClose(d->search);
    int rc=_close(d->fd); delete d; return rc;
}
}
