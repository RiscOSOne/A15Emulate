// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// Closed source - not for redistribution.
//
// User-mode NAT: the guest's Ethernet segment, terminated in this process.
//
// WHY NOT BRIDGING. The obvious way to put a guest on the network is to bridge
// its frames onto a host interface with BPF. That works on wired Ethernet and
// fails on Wi-Fi: an AP in client (3-address) mode will not forward a frame
// whose source MAC is not the associated station's, and frames addressed to the
// guest's MAC never reach the station at all. The Mac this runs on is on Wi-Fi.
// So the guest gets a private segment instead, and we translate.
//
// WHAT THIS IS. A complete but small TCP/IP peer. The guest believes it is on
// 10.0.2.0/24 with a router at 10.0.2.2 and a resolver at 10.0.2.3; neither
// exists. Frames the guest sends are parsed here and re-issued as ordinary host
// sockets, so nothing needs elevated privilege - no BPF, no tun/tap, no raw
// sockets, no helper tool. That is the whole reason for the design: it works
// for any user on any network without setup.
//
// The cost is that this must actually implement TCP, because the guest is a
// real TCP peer and will not tolerate a sloppy one. Sequence arithmetic is
// therefore RFC 1982 serial comparison throughout, unacknowledged data is kept
// for retransmission, and the guest's advertised window is honoured. Where this
// simplifies deliberately, it says so at the point of simplification.
//
// Written from RFCs 826/791/792/768/793/2131 (cited per site in netpkt.h and
// below). No code, table or structure is taken from any other network stack.

#pragma once
#include <cstdint>
#include <cstddef>
#include <atomic>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace corev5te::net {
#ifdef _WIN32
using NativeSocket = intptr_t;
#else
using NativeSocket = int;
#endif

// Dotted-quad helper: build(10,0,2,15) reads as the address it is.
constexpr uint32_t ipv4(uint8_t a, uint8_t b, uint8_t c, uint8_t d)
{
    return ((uint32_t) a << 24) | ((uint32_t) b << 16) | ((uint32_t) c << 8) | d;
}

std::string ip_to_string(uint32_t ip);

class Nat {
public:
    struct Config {
        // The guest's private segment. 10.0.2.0/24 by convention for user-mode
        // VM networking; it is invisible outside this process either way.
        uint32_t network = ipv4(10, 0, 2, 0);
        uint32_t netmask = ipv4(255, 255, 255, 0);
        uint32_t guest   = ipv4(10, 0, 2, 15);
        uint32_t gateway = ipv4(10, 0, 2, 2);
        uint32_t dns     = ipv4(10, 0, 2, 3);
        // MAC for every address we synthesise. Locally-administered (bit 1 of
        // the first octet), unicast (bit 0 clear) - IEEE 802-2014 s8.1 - so it
        // cannot collide with a real vendor assignment.
        uint8_t  gw_mac[6] = {0x02, 0x52, 0x4F, 0x54, 0x00, 0x02};
        uint32_t lease_secs = 86400;
        uint16_t mtu = 1500;
    };

    struct Stats {
        uint64_t from_guest_frames = 0, from_guest_bytes = 0;
        uint64_t to_guest_frames = 0, to_guest_bytes = 0;
        uint64_t dropped = 0;             // malformed or unroutable
        uint64_t tcp_opened = 0, tcp_closed = 0, tcp_refused = 0;
        uint64_t udp_flows = 0, icmp_echoes = 0, dhcp_acks = 0;
        uint64_t broadcast_relays = 0;
    };

    // Config has default member initialisers, so `Config{}` cannot be spelled
    // as a default argument here - a default argument is parsed in an
    // incomplete-class context. A delegating constructor body is not.
    Nat() : Nat(Config{}) { }
    explicit Nat(const Config &cfg);
    ~Nat();

    Nat(const Nat &) = delete;
    Nat &operator=(const Nat &) = delete;

    // Hand over one Ethernet frame the guest transmitted (no FCS).
    void from_guest(const uint8_t *frame, size_t len);

    // Take the next frame queued for the guest. False when there is none.
    bool to_guest(std::vector<uint8_t> &out);
    bool has_pending() const;

    // Run the background service thread (host sockets, timers). The NIC calls
    // from_guest/to_guest from the CPU thread; everything is mutex-guarded.
    void start();
    void stop();

    Stats stats() const;
    const Config &config() const { return cfg_; }

    // Service one round of host I/O and timers. start() calls this in a loop;
    // it is public so tests can drive the engine deterministically without a
    // thread.
    void service(int timeout_ms);

private:
    struct TcpConn;
    struct UdpFlow;
    struct IcmpFlow;

    // --- inbound dispatch (service thread only) ---
    void handle_arp(const uint8_t *f, size_t len);
    void handle_ipv4(const uint8_t *f, size_t len);
    void handle_udp(const uint8_t *ih, const uint8_t *uh, size_t ulen);
    void handle_tcp(const uint8_t *ih, const uint8_t *th, size_t tlen);
    void handle_icmp(const uint8_t *ih, const uint8_t *ph, size_t plen);
    void handle_dhcp(const uint8_t *payload, size_t len);
    bool send_broadcasts(NativeSocket fd, uint16_t port, const uint8_t *payload, size_t len);

    // --- outbound frame construction (service thread; queue_frame locks) ---
    void queue_frame(std::vector<uint8_t> &&frame);
    void send_ipv4(uint8_t proto, uint32_t src, uint32_t dst,
                   const uint8_t *transport, size_t tlen);
    void send_udp(uint32_t src, uint16_t sport, uint32_t dst, uint16_t dport,
                  const uint8_t *payload, size_t plen);
    void send_tcp(TcpConn &c, uint8_t flags, const uint8_t *payload, size_t plen,
                  uint32_t seq, bool with_mss = false);
    void send_icmp_unreachable(const uint8_t *orig_ip_hdr, size_t orig_len, uint8_t code);

    // --- TCP ---
    TcpConn *find_tcp(uint32_t gip, uint16_t gport, uint32_t hip, uint16_t hport);
    void tcp_open(const uint8_t *ih, const uint8_t *th);
    void tcp_pump(TcpConn &c);        // host->guest data, within the guest window
    void tcp_drain(TcpConn &c);       // guest->host buffered data
    void tcp_reset(const uint8_t *ih, const uint8_t *th);
    void tcp_close(TcpConn &c);

    void service_locked(int timeout_ms);
    void expire_flows(uint64_t now_ms);
    void open_broadcast_listeners();
    void close_broadcast_listeners();

    Config cfg_;

    // Threading. The service thread OWNS every connection, socket and counter
    // below; the CPU thread only ever touches inq_/outq_ under lock_. That is
    // what makes this safe without holding a lock across select(): if the CPU
    // thread could create sockets directly, the fd set built for select() could
    // be stale by the time it blocks, and a closed fd in a select() set is a
    // hard error rather than a race you can retry.
    mutable std::mutex lock_;
    std::deque<std::vector<uint8_t>> inq_;       // guest -> us, awaiting service
    std::deque<std::vector<uint8_t>> outq_;      // us -> guest, awaiting the NIC
    Stats stats_;

    uint8_t guest_mac_[6] = {0, 0, 0, 0, 0, 0};
    bool    guest_mac_known_ = false;

    std::vector<TcpConn *> tcp_;
    std::vector<UdpFlow *> udp_;
    std::vector<IcmpFlow *> icmp_;
    // Sockets bound to the AUN/ShareFS well-known ports before the guest has
    // sent its first discovery packet.  ShareFS announcements are periodic;
    // requiring the guest to win the race by transmitting first made a freshly
    // booted machine miss peers until the next announcement.
    struct BroadcastListener { uint16_t port; NativeSocket fd; };
    std::vector<BroadcastListener> broadcast_listeners_;
    std::vector<uint32_t> resolvers_;            // host nameservers, host order

    std::thread worker_;
    std::atomic<bool> running_{false};
    NativeSocket wake_pipe_[2] = {-1, -1};                // service() wakeup on new work
    uint16_t ip_id_ = 1;

    // Bound so a guest that opens connections in a loop cannot exhaust host fds.
    static constexpr size_t kMaxTcp = 256, kMaxUdp = 128, kMaxIcmp = 32;
    static constexpr size_t kMaxOutQueue = 4096; // absorb a full-rate host burst
};

} // namespace corev5te::net
