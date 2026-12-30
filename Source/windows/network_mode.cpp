// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
#include "../net/bridge.h"
// NAT is the only supported Ethernet backend for Windows.
namespace corev5te::net {
Bridge::Bridge() = default;
Bridge::~Bridge() = default;
bool Bridge::start(const uint8_t*) { return false; }
void Bridge::stop() {}
bool Bridge::transmit(const uint8_t*,size_t) { return false; }
bool Bridge::receive(std::vector<uint8_t>&) { return false; }
}
