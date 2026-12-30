// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
#include "../Source/windows/leaf.h"
#include <iostream>
#include <sstream>
int main() {
    unsigned count=0;
    for(std::string line;std::getline(std::cin,line);) {
        size_t pos=line.find('\t');
        if(pos==std::string::npos)return 2;
        std::string raw;
        for(size_t n=0;n<pos;n+=2) raw+=char(std::stoul(line.substr(n,2),nullptr,16));
        auto encoded=corev5te::windows_leaf(raw);
        if(line.substr(pos+1)!=encoded || corev5te::riscos_leaf(encoded)!=raw) {
            std::cerr<<"Name mismatch at input "<<count<<"\n";return 1;
        }
        ++count;
    }
    std::cout<<count<<" Windows leaf encodings and round trips verified\n";
    return count?0:1;
}
