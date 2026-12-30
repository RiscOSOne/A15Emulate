# Copyright (c) RISC OS Technologies 2026. All rights reserved.
# SPDX-License-Identifier: CDDL-1.0
set -eu
cd "$(dirname "$0")"
export PATH=/opt/homebrew/opt/llvm/bin:/opt/homebrew/bin:/usr/bin:/bin
clang --target=armv7-none-eabi -marm -mcpu=cortex-a15 -mfloat-abi=soft -ffreestanding -O2 -c start.S info.c
ld.lld --image-base=0 -Ttext=0x8000 --oformat=binary start.o info.o -o '!A15USB/!RunImage,ff8'
