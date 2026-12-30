# Copyright (c) RISC OS Technologies 2026. All rights reserved.
# SPDX-License-Identifier: CDDL-1.0
set -eu
cd "$(dirname "$0")"
export PATH=/opt/homebrew/opt/llvm/bin:/opt/homebrew/bin:/usr/bin:/bin
clang --target=armv7-none-eabi -marm -mcpu=cortex-a15 -mfloat-abi=soft -fpie -ffreestanding -Os -fno-jump-tables -fno-unwind-tables -fvisibility=hidden -Wall -Werror -c hcd.S -o header.o
clang --target=armv7-none-eabi -marm -mcpu=cortex-a15 -mfloat-abi=soft -fpie -ffreestanding -Os -fno-jump-tables -fno-unwind-tables -fvisibility=hidden -Wall -Werror -c hcd.c -o driver.o
ld.lld --image-base=0 -Ttext=0 --oformat=binary header.o driver.o -o A15USB,ffa
