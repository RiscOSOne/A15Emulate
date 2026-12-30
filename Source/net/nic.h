// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// Closed source - not for redistribution.
//
// EtherV7: the guest's network interface, as a 4 KB MMIO register block.
//
// This is a paravirtual NIC, not a model of real silicon. The alternative was
// to emulate the Intel e1000 used by legacy hardware, because the ROM
// already has a driver for it (EtherK is the FreeBSD `em` driver) - which would
// have needed no guest-side code at all. It was rejected: this machine has no
// PCI at all, and the ROM's PCI Manager expects a real IOP321 address
// translation unit. Emulating a PCI host bridge plus descriptor rings, an
// EEPROM and an MII PHY is a large amount of work whose only benefit is
// avoiding a driver module we can write in a few hundred lines.
//
// So the register block follows the idiom already established by the CoreV5TEGfx
// card at 0x95000000: word-only MMIO, a magic ID to probe for, and a driver
// module on the guest side.
//
// Frames are carried in windows INSIDE this register page rather than by DMA to
// guest physical addresses. That is a deliberate simplification with a real
// safety argument: a driver handing us physical addresses would have to
// translate its own workspace out of the RMA and guarantee the buffer does not
// straddle a page boundary, since a logically contiguous buffer need not be
// physically contiguous. Getting that subtly wrong yields corrupted frames
// rather than an error. With windows there is no address to get wrong, and the
// NIC cannot touch guest memory at all.
//
// Access is word-only, like every other device page in this machine.

#pragma once
#include <cstdint>
#include <cstddef>
#include <deque>
#include <string>
#include <vector>

#include "nat.h"
#include "bridge.h"

namespace corev5te::net {

class Nic {
public:
    static constexpr uint32_t kRegsPhys = 0x95100000u;
    static constexpr uint32_t kRegsSize = 0x1000u;

    // 'CNET'. The driver probes for this before touching anything else, so a
    // ROM built for a machine without a NIC simply finds nothing and gives up.
    static constexpr uint32_t kMagic = 0x434E4554u;
    static constexpr uint32_t kVersion = 1;

    // Layout of the 4 KB page: registers, then a transmit window, then a
    // receive window, exactly filling it.
    static constexpr uint32_t kTxWindow  = 0x400;
    static constexpr uint32_t kRxWindow  = 0xA00;
    static constexpr uint32_t kWindowMax = 0x600;   // 1536 bytes: MTU + header + slack

    enum Reg : uint32_t {
        kID        = 0x00,   // RO  'CNET'
        kVERSION   = 0x04,   // RO
        kCTRL      = 0x08,   // RW  bit0 enable, bit1 IRQ enable
        kSTATUS    = 0x0C,   // RO  bit0 link up, bit1 RX frame waiting
        kMAC_HI    = 0x10,   // RO  MAC bytes 0,1 in bits 15..0
        kMAC_LO    = 0x14,   // RO  MAC bytes 2..5
        kMTU       = 0x18,   // RO
        kRX_QUEUED = 0x1C,   // RO  frames waiting
        kTX_LEN    = 0x24,   // RW  writing a length sends the TX window
        kRX_FETCH  = 0x30,   // WO  write 1: load next frame into the RX window
        kRX_LEN    = 0x34,   // RO  bytes in the RX window (0 = none available)
        kIRQ_ACK   = 0x38,   // WO  write 1 to clear the interrupt
        kTX_ERRORS = 0x3C,   // RO
        kRX_DROPS  = 0x40,   // RO
    };

    enum Ctrl : uint32_t { kCtrlEnable = 1u << 0, kCtrlIrqEnable = 1u << 1 };
    enum Status : uint32_t { kStatLink = 1u << 0, kStatRxReady = 1u << 1 };

    // All the NIC needs from the machine now is its interrupt line.
    struct Host {
        virtual ~Host() = default;
        virtual void set_irq(bool asserted) = 0;
    };

    explicit Nic(Host *host) : host_(host) { }

    uint32_t read(uint32_t off);
    void     write(uint32_t off, uint32_t v);

    // Move anything the NAT has produced into the receive queue and update the
    // interrupt. Called from the machine's tick.
    void poll();

    void start();
    void stop();

    // Settle the guest identity before it is started. The persistent machine
    // directory is stable across launches and distinct between machines, so a
    // hash of it gives bridging the property NAT used to get from isolation:
    // two simultaneous guests do not claim the same MAC.
    void set_machine_identity(const std::string &data_dir);

    // Auto-bridge drops to NAT once the guest has asked for a lease and has
    // not itself requested/used an address. A LAN BOOTREPLY is not enough:
    // the guest can ignore an offer, and neighbour DHCP traffic must not
    // cancel the fallback.
    static constexpr uint64_t kAutoDhcpTimeoutMs = 5000;
    static bool should_fallback_from_auto_bridge(bool dhcp_tx, bool dhcp_rx,
                                                 uint64_t started_ms,
                                                 uint64_t now_ms);
    // A DHCP BOOTREPLY counts as our lease only when BOOTP chaddr is this
    // guest. Broadcast ACKs for other hosts on a live LAN must not cancel the
    // NAT fallback.
    static bool dhcp_reply_for_mac(const uint8_t *frame, size_t len,
                                   const uint8_t mac[6], uint32_t *yiaddr = nullptr);

    Nat &nat() { return nat_; }
    bool bridge_active() const { return bridge_.active(); }
    const std::string &bridge_interface() const { return bridge_.interface_name(); }
    const uint8_t *mac() const { return mac_; }
    bool enabled() const { return (ctrl_ & kCtrlEnable) != 0; }

    uint64_t tx_frames() const { return tx_frames_; }
    uint64_t rx_frames() const { return rx_frames_; }
    uint64_t rx_drops()  const { return rx_drops_; }

private:
    void refresh_irq();

    Host *host_;
    Nat   nat_;
    Bridge bridge_;

    // The frame windows themselves.
    std::vector<uint8_t> txwin_ = std::vector<uint8_t>(kWindowMax, 0);
    std::vector<uint8_t> rxwin_ = std::vector<uint8_t>(kWindowMax, 0);

    // Locally administered and unicast (IEEE 802-2014 s8.1). The low four
    // octets are a stable per-machine hash; see set_machine_identity().
    uint8_t mac_[6] = {0x06, 0x02, 0x81, 0x1C, 0x9D, 0xC5};

    uint32_t ctrl_ = 0;
    uint32_t rx_len_ = 0;
    bool irq_asserted_ = false;

    std::deque<std::vector<uint8_t>> rxq_;
    // Bounded: a guest that stops fetching must not let the host queue grow
    // without limit. Dropping is what a real NIC does when its ring fills.
    static constexpr size_t kMaxRxQueue = 2048;

    uint64_t tx_frames_ = 0, rx_frames_ = 0, rx_drops_ = 0, tx_errors_ = 0;
    uint64_t bridge_started_ms_ = 0;
    bool bridge_dhcp_tx_ = false, bridge_dhcp_rx_ = false;
};

} // namespace corev5te::net
