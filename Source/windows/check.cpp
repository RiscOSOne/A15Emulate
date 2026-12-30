// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
#include <cstdio>
#include <cstring>
extern int test_arm(), test_vfp(), test_a64(), test_jit(), test_jit_mmu(),
           test_jit_stress(),test_jit_smc(),test_view_layout();
int main(int argc,char** argv) {
    struct Check { const char* name; int (*run)(); };
    Check checks[]={{"arm",test_arm},{"vfp",test_vfp},{"a64",test_a64},{"jit",test_jit},
        {"mmu",test_jit_mmu},{"stress",test_jit_stress},{"smc",test_jit_smc},{"layout",test_view_layout}};
    if(argc==2) for(auto c:checks) if(!strcmp(c.name,argv[1])) return c.run();
    std::fprintf(stderr,"Run A15Check.exe with arm, vfp, a64, jit, mmu, stress, smc or layout.\n");
    return 2;
}
