// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// Closed source - not for redistribution.

#include "nic.h"
#include "netpkt.h"

#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <chrono>

namespace corev5te::net {

static uint64_t monotonic_ms()
{
    using namespace std::chrono;
    return (uint64_t) duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
}

static bool dhcp_frame(const uint8_t *f, size_t len, uint16_t src_port, uint16_t dst_port)
{
    if (!f || len < 14 + 20 + 8 || f[12] != 0x08 || f[13] != 0x00) return false;
    size_t ihl = (f[14] & 0x0f) * 4;
    if (ihl < 20 || len < 14 + ihl + 8 || f[23] != 17) return false;
    size_t u = 14 + ihl;
    uint16_t sp = (uint16_t) ((f[u] << 8) | f[u + 1]);
    uint16_t dp = (uint16_t) ((f[u + 2] << 8) | f[u + 3]);
    return sp == src_port && dp == dst_port;
}

static uint8_t dhcp_msg_type(const uint8_t *f, size_t len, uint16_t sport, uint16_t dport)
{
    if (!dhcp_frame(f, len, sport, dport)) return 0;
    size_t ihl = (f[14] & 0x0f) * 4;
    size_t bootp = 14 + ihl + 8;
    if (len < bootp + 241) return 0;
    if (rd32(f + bootp + 236) != 0x63825363u) return 0;
    for (size_t i = bootp + 240; i + 1 < len; ) {
        uint8_t o = f[i];
        if (o == 255) break;
        if (o == 0) { i++; continue; }
        uint8_t ol = f[i + 1];
        if (i + 2 + ol > len) break;
        if (o == 53 && ol >= 1) return f[i + 2];
        i += 2 + ol;
    }
    return 0;
}

static uint32_t ipv4_src(const uint8_t *f, size_t len)
{
    if (!f || len < 34 || f[12] != 0x08 || f[13] != 0x00) return 0;
    return rd32(f + 26);
}

static void log_ipv4(const char *prefix, uint32_t ip)
{
    std::fprintf(stderr, "%s%u.%u.%u.%u\n", prefix,
                 (ip >> 24) & 255, (ip >> 16) & 255, (ip >> 8) & 255, ip & 255);
}

bool Nic::dhcp_reply_for_mac(const uint8_t *f, size_t len, const uint8_t mac[6],
                             uint32_t *yiaddr)
{
    if (!f || !mac || !dhcp_frame(f, len, 67, 68)) return false;
    size_t ihl = (f[14] & 0x0f) * 4;
    size_t bootp = 14 + ihl + 8;
    // op, htype/hlen/hops, xid, secs/flags, ci/yi/si/gi, then 16-byte chaddr.
    if (len < bootp + 44) return false;
    if (f[bootp] != 2) return false; // BOOTREPLY
    if (std::memcmp(f + bootp + 28, mac, 6) != 0) return false;
    if (yiaddr) *yiaddr = rd32(f + bootp + 16);
    return true;
}

bool Nic::should_fallback_from_auto_bridge(bool dhcp_tx, bool dhcp_rx,
                                           uint64_t started_ms, uint64_t now_ms)
{
    return dhcp_tx && !dhcp_rx && started_ms != 0 &&
           now_ms - started_ms > kAutoDhcpTimeoutMs;
}

void Nic::set_machine_identity(const std::string &data_dir)
{
    // FNV-1a is small, deterministic and specified byte-for-byte here. It is
    // not a security hash: it only has to make accidental MAC collisions
    // require equal 32-bit results instead of being the default for every VM.
    uint32_t hash = 2166136261u;
    for (unsigned char c : data_dir) {
        hash ^= (uint32_t) c;
        hash *= 16777619u;
    }

    mac_[0] = 0x06; // locally administered, unicast
    mac_[1] = 0x02;
    mac_[2] = (uint8_t) (hash >> 24);
    mac_[3] = (uint8_t) (hash >> 16);
    mac_[4] = (uint8_t) (hash >> 8);
    mac_[5] = (uint8_t) hash;
}

void Nic::start()
{
    std::fprintf(stderr,
                 "EtherV7: NIC enabled (mode=%s, MAC "
                 "%02x:%02x:%02x:%02x:%02x:%02x)\n",
                 std::getenv("IYONIXVM_NETWORK") ? std::getenv("IYONIXVM_NETWORK") : "nat",
                 mac_[0], mac_[1], mac_[2], mac_[3], mac_[4], mac_[5]);
    // NAT is the reliable default: it supplies a guest DHCP lease and a real
    // default route, while Nat's AUN relay keeps ShareFS visible to machines on
    // the host LAN.  Raw bridging remains available explicitly for networks
    // that provide DHCP to the emulated MAC.
    const char *mode = std::getenv("IYONIXVM_NETWORK");
    bool want_bridge = mode && (!std::strcmp(mode, "bridge") || !std::strcmp(mode, "auto"));
    if (want_bridge) {
        if (bridge_.start(mac_)) {
            bridge_started_ms_ = monotonic_ms();
            bridge_dhcp_tx_ = bridge_dhcp_rx_ = false;
            std::fprintf(stderr, "EtherV7: DCI4-visible bridge backend ready\n");
            return;
        }
        std::fprintf(stderr, "EtherV7: bridge unavailable; using NAT/ShareFS relay\n");
    }
    nat_.start();
}

void Nic::stop()
{
    bridge_.stop();
    nat_.stop();
    bridge_started_ms_ = 0;
    bridge_dhcp_tx_ = bridge_dhcp_rx_ = false;
}

// Word access into a frame window. Out-of-range offsets read zero and swallow
// writes, matching how the rest of this machine treats unmapped device space.
static uint32_t win_read(const std::vector<uint8_t> &w, uint32_t off)
{
    if (off + 4 > w.size()) return 0;
    // Little-endian: the guest is an ARM running little-endian, and it will
    // treat these words as the byte sequence of the frame.
    return (uint32_t) w[off] | ((uint32_t) w[off + 1] << 8) |
           ((uint32_t) w[off + 2] << 16) | ((uint32_t) w[off + 3] << 24);
}

static void win_write(std::vector<uint8_t> &w, uint32_t off, uint32_t v)
{
    if (off + 4 > w.size()) return;
    w[off + 0] = (uint8_t) v;
    w[off + 1] = (uint8_t) (v >> 8);
    w[off + 2] = (uint8_t) (v >> 16);
    w[off + 3] = (uint8_t) (v >> 24);
}

uint32_t Nic::read(uint32_t off)
{
    if (off >= kRxWindow) return win_read(rxwin_, off - kRxWindow);
    if (off >= kTxWindow) return win_read(txwin_, off - kTxWindow);

    switch (off) {
    case kID:        return kMagic;
    case kVERSION:   return kVersion;
    case kCTRL:      return ctrl_;
    case kSTATUS: {
        uint32_t s = kStatLink;                  // the link is up by definition
        if (!rxq_.empty()) s |= kStatRxReady;
        return s;
    }
    case kMAC_HI:    return ((uint32_t) mac_[0] << 8) | mac_[1];
    case kMAC_LO:    return ((uint32_t) mac_[2] << 24) | ((uint32_t) mac_[3] << 16) |
                            ((uint32_t) mac_[4] << 8) | mac_[5];
    case kMTU:       return nat_.config().mtu;
    case kRX_QUEUED: return (uint32_t) rxq_.size();
    case kRX_LEN:    return rx_len_;
    case kTX_ERRORS: return (uint32_t) tx_errors_;
    case kRX_DROPS:  return (uint32_t) rx_drops_;
    default:         return 0;
    }
}

void Nic::write(uint32_t off, uint32_t v)
{
    if (off >= kRxWindow) return;                // receive window is read-only
    if (off >= kTxWindow) { win_write(txwin_, off - kTxWindow, v); return; }

    switch (off) {
    case kCTRL:
        ctrl_ = v;
        // Start the host-side service thread the moment the guest first turns
        // the NIC on, and never before. A machine whose guest has no network
        // driver - and every unit test that builds a Machine - then never
        // spawns a thread or touches a socket at all.
        if (ctrl_ & kCtrlEnable) start();
        // Dropping enable discards anything queued: the driver is telling us it
        // is no longer able to receive, and delivering stale frames when it
        // comes back would look like a network glitch rather than a restart.
        if (!(ctrl_ & kCtrlEnable)) {
            rxq_.clear();
            stop();
        }
        refresh_irq();
        break;

    case kTX_LEN: {
        if (!(ctrl_ & kCtrlEnable)) { tx_errors_++; break; }
        // Bounded on both sides: too short is not a frame, and too long would
        // read past the window.
        if (v < eth::kLen || v > kWindowMax) { tx_errors_++; break; }
        bool accepted = true;
        if (bridge_.active()) {
            if (dhcp_frame(txwin_.data(), v, 68, 67)) {
                // Queue the discover/request so NAT can answer it if the
                // watchdog trips. The watchdog clock starts at the first
                // discover, not at NIC enable: EtherV7 comes up during
                // ModuleInit, minutes of boot before InetSetup runs.
                if (!bridge_dhcp_tx_) {
                    bridge_started_ms_ = monotonic_ms();
                    std::fprintf(stderr, "EtherV7: guest DHCP on bridge; waiting for a lease\n");
                }
                bridge_dhcp_tx_ = true;
                if (dhcp_msg_type(txwin_.data(), v, 68, 67) == 3) {
                    if (!bridge_dhcp_rx_)
                        std::fprintf(stderr, "EtherV7: guest DHCP request; keeping the bridge\n");
                    bridge_dhcp_rx_ = true;
                }
                nat_.from_guest(txwin_.data(), v);
            }
            uint32_t src = ipv4_src(txwin_.data(), v);
            if (src != 0) {
                if (!bridge_dhcp_rx_)
                    log_ipv4("EtherV7: guest sourced ", src);
                bridge_dhcp_rx_ = true;
            }
            accepted = bridge_.transmit(txwin_.data(), v);
        } else {
            nat_.from_guest(txwin_.data(), v);
        }
        if (accepted) tx_frames_++;
        else tx_errors_++;
        break;
    }

    case kRX_FETCH: {
        rx_len_ = 0;
        if (!v || rxq_.empty()) { refresh_irq(); break; }
        auto &f = rxq_.front();
        // A frame too large for the window is dropped rather than truncated. A
        // truncated frame is worse than no frame: it fails a checksum somewhere
        // deep in the guest's stack instead of simply not arriving.
        if (f.size() > kWindowMax) {
            rx_drops_++;
        } else {
            std::memcpy(rxwin_.data(), f.data(), f.size());
            rx_len_ = (uint32_t) f.size();
            rx_frames_++;
        }
        rxq_.pop_front();
        refresh_irq();
        break;
    }

    case kIRQ_ACK:
        // The interrupt is level-driven off the queue, so acknowledging it while
        // frames remain must NOT deassert - the driver would then sleep with
        // work outstanding. refresh_irq re-evaluates rather than clearing.
        refresh_irq();
        break;

    default: break;
    }
}

void Nic::poll()
{
    if (bridge_.active()) {
        std::vector<uint8_t> f;
        // If the guest has nowhere to receive a frame, leave the persistent
        // BPF cursor untouched. Consuming here would silently discard the
        // frame immediately before the driver asks for it.
        while ((ctrl_ & kCtrlEnable) && rxq_.size() < kMaxRxQueue &&
               bridge_.receive(f)) {
            uint32_t yi = 0;
            if (dhcp_reply_for_mac(f.data(), f.size(), mac_, &yi)) {
                uint8_t msg = dhcp_msg_type(f.data(), f.size(), 67, 68);
                std::fprintf(stderr,
                             "EtherV7: LAN DHCP %s for this guest %u.%u.%u.%u\n",
                             msg == 5 ? "ACK" : msg == 2 ? "OFFER" : "reply",
                             (yi >> 24) & 255, (yi >> 16) & 255,
                             (yi >> 8) & 255, yi & 255);
                // Do not treat a LAN OFFER as a bound guest. RISC OS ignored
                // the local DHCP lease (ARP never completed);
                // only a guest REQUEST or a non-zero source IP counts.
            }
            rxq_.push_back(std::move(f));
            f.clear();
        }
        const char *mode = std::getenv("IYONIXVM_NETWORK");
        if (bridge_.active() && mode && !std::strcmp(mode, "auto") &&
            should_fallback_from_auto_bridge(bridge_dhcp_tx_, bridge_dhcp_rx_,
                                             bridge_started_ms_, monotonic_ms())) {
            // A live LAN almost always delivers *some* frames (ARP, mDNS,
            // other hosts' DHCP). Those are not a lease. Staying on the
            // bridge without an address left the guest with no default route,
            // so internet and OmniClient both failed. NAT still relays AUN.
            std::fprintf(stderr,
                         "EtherV7: no DHCP reply after %llums (%llu other frames); "
                         "falling back to NAT/ShareFS relay\n",
                         (unsigned long long) kAutoDhcpTimeoutMs,
                         (unsigned long long) bridge_.rx_frames());
            bridge_.stop();
            nat_.start();
            bridge_started_ms_ = 0;
        }
    }
    // In auto/bridge mode NAT is only a DHCP safety net.  Do not deliver its
    // private 10.0.2.x lease while the guest is still attached to the real LAN:
    // that leaves ShareFS frames with an unroutable source and produces the
    // guest's "Network error (65)".  If the bridge watchdog falls back, the
    // next poll drains the queued NAT reply normally.
    if (!bridge_.active()) {
        std::vector<uint8_t> f;
        while (nat_.to_guest(f)) {
            if (!(ctrl_ & kCtrlEnable)) { rx_drops_++; continue; }
            if (rxq_.size() >= kMaxRxQueue) { rx_drops_++; continue; }
            rxq_.push_back(std::move(f));
            f.clear();
        }
    }
    refresh_irq();
}

void Nic::refresh_irq()
{
    bool want = !rxq_.empty() && (ctrl_ & kCtrlEnable) && (ctrl_ & kCtrlIrqEnable);
    if (want == irq_asserted_) return;
    irq_asserted_ = want;
    host_->set_irq(want);
}

} // namespace corev5te::net
