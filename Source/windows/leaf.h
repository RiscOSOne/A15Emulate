// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
#pragma once
#include <string>
#include <cstring>
#include <cctype>
namespace corev5te {
// A reversible byte encoding for RISC OS leaf names. Keep the optional
// ,xxx filetype outside this conversion. Encoded separators are data.
inline std::string windows_leaf(const std::string &name) {
    std::string stem=name.substr(0,name.find('.'));
    for(char& c:stem) c=char(std::toupper((unsigned char)c));
    while(!stem.empty() && stem.back()==' ') stem.pop_back();
    bool device=stem=="AUX" || stem=="NUL" || stem=="CON" || stem=="PRN" ||
        stem=="CONIN$" || stem=="CONOUT$" ||
        (stem.size()==4 && (stem.substr(0,3)=="COM" || stem.substr(0,3)=="LPT") &&
         stem[3]>='0' && stem[3]<='9');
    const char *hex="0123456789ABCDEF";
    std::string result;
    for(size_t i=0;i<name.size();++i) {
        unsigned char c=name[i];
        if((!i && device) || c<32 || c>=127 || std::strchr("~<>:\"/\\|?*",c) ||
           (i+1==name.size() && (c=='.'||c==' '))) {
            result+='~'; result+=hex[c>>4]; result+=hex[c&15];
        } else result+=char(c);
    }
    return result;
}
inline std::string riscos_leaf(const std::string &name) {
    std::string result;
    const char *hex="0123456789ABCDEF";
    for(size_t i=0;i<name.size();++i) {
        if(name[i]=='~' && i+2<name.size()) {
            auto a=std::strchr(hex,name[i+1]), b=std::strchr(hex,name[i+2]);
            if(a && b && (a!=hex || b!=hex)) {
                result+=char((a-hex)*16+(b-hex)); i+=2; continue;
            }
        }
        result+=name[i];
    }
    return result;
}
}
