// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
extern int hf_native(const struct hf_dev *);
extern const char *hf_native_check(struct hf_dev *);
extern const char *hf_native_format(struct hf_dev *,const char *);
static uint32_t native_target;
static unsigned scan_generation, native_generation;
