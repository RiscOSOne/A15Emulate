// SPDX-License-Identifier: CDDL-1.0
// Copyright (c) 2026 Martin Eastwood
// Part of IyonixVM. See LICENSE and PROVENANCE.md for provenance rules.
// macOS raw Ethernet backend for EtherV7.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace corev5te::net {

class Bridge {
public:
    Bridge();
    ~Bridge();
    Bridge(const Bridge &) = delete;
    Bridge &operator=(const Bridge &) = delete;

    // Open the host interface and begin polling.  The interface is selected
    // from IYONIXVM_BRIDGE_IFACE, or the first active non-loopback interface.
    bool start(const uint8_t guest_mac[6]);
    void stop();
    bool active() const { return fd_ >= 0; }

    bool transmit(const uint8_t *frame, size_t len);
    bool receive(std::vector<uint8_t> &frame);
    uint64_t rx_frames() const { return rx_frames_; }
    uint64_t tx_frames() const { return tx_frames_; }
    const std::string &interface_name() const { return iface_; }

private:
    int fd_ = -1;
    unsigned buffer_len_ = 0;
    std::string iface_;
    std::vector<uint8_t> rxbuf_;
    size_t rx_len_ = 0;
    size_t rx_off_ = 0;
    uint64_t rx_frames_ = 0, tx_frames_ = 0;
};

} // namespace corev5te::net
