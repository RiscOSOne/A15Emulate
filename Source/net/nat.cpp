// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// Closed source - not for redistribution.
//
// User-mode NAT implementation. See nat.h for the design and why it is not a
// bridge. RFC citations are at the point of use.

#include "nat.h"
#include "netpkt.h"

#include <cerrno>
#include <chrono>
#include <ctime>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <csignal>
#include <type_traits>

#ifdef _WIN32
#include "../windows/sockets.h"
#else
#include <fcntl.h>
#include <unistd.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <arpa/inet.h>
#include <sys/socket.h>
#include <sys/select.h>
#include <ifaddrs.h>
#include <net/if.h>

#endif
namespace corev5te::net {

// ---------------------------------------------------------------------------
#ifdef _WIN32
static constexpr int kSendSide=SD_SEND;
#else
static constexpr int kSendSide=SHUT_WR;
#endif
static uint64_t now_ms()
{
    using namespace std::chrono;
    return (uint64_t) duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
}

std::string ip_to_string(uint32_t ip)
{
    char b[16];
    std::snprintf(b, sizeof b, "%u.%u.%u.%u", (ip >> 24) & 0xFF, (ip >> 16) & 0xFF,
                  (ip >> 8) & 0xFF, ip & 0xFF);
    return b;
}

// Host order (our uint32_t) <-> sockaddr_in, which wants network order.
static sockaddr_in sockaddr_for(uint32_t ip, uint16_t port)
{
    sockaddr_in sa{};
    sa.sin_family = AF_INET;
    sa.sin_port = htons(port);
    sa.sin_addr.s_addr = htonl(ip);
    return sa;
}

#ifndef _WIN32
static int make_wake_pair(int *pair) { return pipe(pair); }
static void socket_close(int fd) { ::close(fd); }
static ssize_t wake_send(int fd,const char *b,int n) { return ::write(fd,b,n); }
static ssize_t wake_recv(int fd,char *b,int n) { return ::read(fd,b,n); }
static bool would_block() { return errno == EAGAIN || errno == EWOULDBLOCK; }
static bool connecting_now() { return errno == EINPROGRESS; }
static void set_nonblocking(NativeSocket fd)
{
    int fl = fcntl(fd, F_GETFL, 0);
    if (fl >= 0) fcntl(fd, F_SETFL, fl | O_NONBLOCK);
}

// SIGPIPE on a closed socket terminates the process by default, which would
// take the whole emulator down because a remote server closed a connection.
// Both belt and braces: SO_NOSIGPIPE covers this socket, the global handler
// covers anything that slips through (a write inside a library, say).
static void suppress_sigpipe(NativeSocket fd)
{
    int on = 1;
    setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, (const char*)&on, sizeof on);
}

// ---------------------------------------------------------------------------
#endif
// Per-flow state. Kept in the .cpp because nothing outside needs the layout.

struct Nat::TcpConn {
    uint32_t gip = 0, hip = 0;
    uint16_t gport = 0, hport = 0;
    NativeSocket fd = -1;

    bool connecting = true;      // host connect() still in flight
    bool established = false;    // guest has ACKed our SYN-ACK
    bool guest_fin = false;      // guest sent FIN and we ACKed it
    bool guest_fin_pending = false;   // ...but we still owe the host the data
    bool host_eof = false;       // host read() returned 0
    bool fin_sent = false;       // we sent FIN to the guest
    uint32_t fin_seq = 0;
    bool dead = false;

    uint32_t snd_una = 0;        // oldest byte we sent the guest and it has not ACKed
    uint32_t snd_nxt = 0;        // next sequence number we will send
    uint32_t rcv_nxt = 0;        // next sequence number we expect from the guest
    uint16_t guest_win = 0;      // the guest's advertised receive window

    std::vector<uint8_t> to_host;    // guest data not yet written to the socket
    std::vector<uint8_t> to_guest;   // host data sent-or-pending
    size_t to_guest_off = 0;         // acknowledged prefix (avoids erase/memmove)

    uint64_t last_tx_ms = 0;     // for the retransmission timer
    uint64_t last_act_ms = 0;
};

struct Nat::UdpFlow {
    uint32_t gip = 0, hip = 0;
    uint16_t gport = 0, hport = 0;
    NativeSocket fd = -1;
    bool dns = false;            // guest aimed this at our synthetic resolver
    bool broadcast = false;      // AUN/ShareFS discovery relay
    bool shared_socket = false;  // fd belongs to the pre-bound listener
    uint64_t last_act_ms = 0;
};

struct Nat::IcmpFlow {
    uint32_t gip = 0;
    uint16_t gid = 0;            // the identifier the GUEST used
    NativeSocket fd = -1;
    uint64_t last_act_ms = 0;
};

// ---------------------------------------------------------------------------
Nat::Nat(const Config &cfg) : cfg_(cfg)
{
#ifdef _WIN32
    init_winsock(resolvers_);
#else
    std::signal(SIGPIPE, SIG_IGN);

    // The guest's resolver is synthetic, so queries to it have to be forwarded
    // somewhere real. /etc/resolv.conf on macOS is maintained by the system
    // from whatever the active interface learned, so it tracks the host.
    if (FILE *f = std::fopen("/etc/resolv.conf", "r")) {
        char line[256];
        while (std::fgets(line, sizeof line, f)) {
            char addr[64];
            if (std::sscanf(line, " nameserver %63s", addr) == 1) {
                in_addr a{};
                if (inet_pton(AF_INET, addr, &a) == 1)
                    resolvers_.push_back(ntohl(a.s_addr));
            }
        }
        std::fclose(f);
    }
#endif
    // A machine with no usable resolv.conf still needs to resolve. This is a
    // fallback, not a preference: the host's own resolver is always tried first
    // so split-horizon and VPN DNS keep working.
    if (resolvers_.empty()) resolvers_.push_back(ipv4(1, 1, 1, 1));

    if (make_wake_pair(wake_pipe_) == 0) {
        set_nonblocking(wake_pipe_[0]);
        set_nonblocking(wake_pipe_[1]);
    }
}

Nat::~Nat()
{
    stop();
    for (auto *c : tcp_)  { if (c->fd >= 0) socket_close(c->fd); delete c; }
    // A flow that claimed a pre-bound AUN listener owns that descriptor now;
    // close it here just like an ordinary flow socket.
    for (auto *u : udp_)  { if (u->fd >= 0) socket_close(u->fd); delete u; }
    for (auto *i : icmp_) { if (i->fd >= 0) socket_close(i->fd); delete i; }
    close_broadcast_listeners();
    if (wake_pipe_[0] >= 0) socket_close(wake_pipe_[0]);
    if (wake_pipe_[1] >= 0) socket_close(wake_pipe_[1]);
#ifdef _WIN32
    WSACleanup();
#endif
}

void Nat::start()
{
    if (running_.exchange(true)) return;
    open_broadcast_listeners();
    worker_ = std::thread([this] {
        // The wake pipe makes guest traffic and socket readiness immediate;
        // select() still supplies the idle wait when the network is quiet.
        // A short upper bound keeps retransmission and DNS timers responsive
        // without burning a core in a tight polling loop.
        while (running_.load()) service(10);
    });
}

void Nat::stop()
{
    if (!running_.exchange(false)) return;
    if (wake_pipe_[1] >= 0) { char b = 0; ssize_t n = wake_send(wake_pipe_[1], &b, 1); (void) n; }
    if (worker_.joinable()) worker_.join();
    close_broadcast_listeners();
}

void Nat::open_broadcast_listeners()
{
    /* AUN/Access+ discovery is broadcast and periodic.  Keep one socket per
       well-known port alive from boot so an announcement can be received even
       before the guest has emitted its first query. */
    // ShareFS/AUN builds in the wild use both the classic 0x8000/0x8001 pair
    // and the newer 32770 discovery/data port. Keep all of them pre-bound so
    // announcements are not lost before the guest has sent a query.
    static constexpr uint16_t ports[] = {0x8000, 0x8001, 32770, 520};
    for (uint16_t port : ports) {
        NativeSocket fd = ::socket(AF_INET, SOCK_DGRAM, 0);
        if (fd < 0) continue;
        set_nonblocking(fd);
        suppress_sigpipe(fd);
        int on = 1;
        setsockopt(fd, SOL_SOCKET, SO_BROADCAST, (const char*)&on, sizeof on);
        setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, (const char*)&on, sizeof on);
        // Do not use SO_REUSEPORT here.  A test peer (and some ShareFS tools)
        // legitimately bind the same well-known port briefly; with reuseport
        // enabled the kernel may hash the announcement to that transient
        // socket instead of this permanent listener, losing discovery.
        sockaddr_in local = sockaddr_for(0, port);
        if (::bind(fd, (sockaddr *) &local, sizeof local) != 0) {
            // A silent failure here disables discovery for that port with no
            // symptom other than announcements never arriving, so say so.
            if (std::getenv("IYONIXVM_NETTRACE"))
                std::fprintf(stderr, "EtherV7: listener bind %u failed: %s\n",
                             port, std::strerror(errno));
            socket_close(fd);
            continue;
        }
        broadcast_listeners_.push_back({port, fd});
    }
}

void Nat::close_broadcast_listeners()
{
    for (auto &l : broadcast_listeners_) {
        if (l.fd >= 0) socket_close(l.fd);
        l.fd = -1;
    }
    broadcast_listeners_.clear();
}

Nat::Stats Nat::stats() const
{
    std::lock_guard<std::mutex> g(lock_);
    return stats_;
}

// ---------------------------------------------------------------------------
// Queue endpoints - the only two functions the CPU thread calls.

void Nat::from_guest(const uint8_t *frame, size_t len)
{
    if (len < eth::kLen || len > eth::kMaxFrame) return;
    {
        std::lock_guard<std::mutex> g(lock_);
        stats_.from_guest_frames++;
        stats_.from_guest_bytes += len;
        inq_.emplace_back(frame, frame + len);
    }
    if (wake_pipe_[1] >= 0) { char b = 0; ssize_t n = wake_send(wake_pipe_[1], &b, 1); (void) n; }
}

bool Nat::to_guest(std::vector<uint8_t> &out)
{
    std::lock_guard<std::mutex> g(lock_);
    if (outq_.empty()) return false;
    out = std::move(outq_.front());
    outq_.pop_front();
    return true;
}

bool Nat::has_pending() const
{
    std::lock_guard<std::mutex> g(lock_);
    return !outq_.empty();
}

void Nat::queue_frame(std::vector<uint8_t> &&frame)
{
    // Pad to the minimum Ethernet frame size. A real MAC does this in hardware
    // and some drivers assume it has happened.
    if (frame.size() < eth::kMinFrame) frame.resize(eth::kMinFrame, 0);
    std::lock_guard<std::mutex> g(lock_);
    if (outq_.size() >= kMaxOutQueue) { stats_.dropped++; return; }
    stats_.to_guest_frames++;
    stats_.to_guest_bytes += frame.size();
    outq_.push_back(std::move(frame));
}

// ---------------------------------------------------------------------------
void Nat::service(int timeout_ms) { service_locked(timeout_ms); }

void Nat::service_locked(int timeout_ms)
{
    // 1. Take everything the guest sent and process it with no lock held.
    std::deque<std::vector<uint8_t>> pending;
    {
        std::lock_guard<std::mutex> g(lock_);
        pending.swap(inq_);
    }
    for (auto &f : pending) {
        const uint8_t *p = f.data();
        size_t len = f.size();
        if (!guest_mac_known_ && !eth::is_multicast(p + eth::kOffSrc)) {
            std::memcpy(guest_mac_, p + eth::kOffSrc, eth::kAddrLen);
            guest_mac_known_ = true;
        }
        switch (eth::type(p)) {
        case eth::kTypeARP:  handle_arp(p, len); break;
        case eth::kTypeIPv4: handle_ipv4(p, len); break;
        default: break;      // IPv6 and everything else: no route, drop quietly
        }
    }

    // 2. Wait for host socket activity.
    fd_set rd, wr;
    FD_ZERO(&rd);
    FD_ZERO(&wr);
#ifndef _WIN32
    int maxfd = -1;
#endif
    auto watch = [&](fd_set *s, NativeSocket fd) {
#ifdef _WIN32
        if(fd>=0 && s->fd_count < FD_SETSIZE) FD_SET(SOCKET(fd),s);
#else
        if (fd < 0 || fd >= FD_SETSIZE) return;
        FD_SET(fd, s);
        if (fd > maxfd) maxfd = fd;
#endif
    };
    watch(&rd, wake_pipe_[0]);
    for (auto *c : tcp_) {
        if (c->dead) continue;
        if (c->connecting) watch(&wr, c->fd);          // connect() completion
        else {
            if (c->established && !c->host_eof &&
                c->to_guest.size()-c->to_guest_off < (2u << 20)) watch(&rd, c->fd);
            if (!c->to_host.empty()) watch(&wr, c->fd);
        }
    }
    for (const auto &l : broadcast_listeners_) watch(&rd, l.fd);
    for (auto *u : udp_) watch(&rd, u->fd);
    for (auto *i : icmp_) watch(&rd, i->fd);

    timeval tv{timeout_ms / 1000, (timeout_ms % 1000) * 1000};
#ifdef _WIN32
    fd_set failures=wr;
    if(!rd.fd_count && !wr.fd_count) { Sleep(timeout_ms); return; }
    if(select(0,&rd,&wr,&failures,&tv)==SOCKET_ERROR) return;
    for(u_int i=0;i<failures.fd_count;++i) FD_SET(failures.fd_array[i],&wr);
#else
    int n = select(maxfd + 1, &rd, &wr, nullptr, &tv);
    if (n < 0 && errno != EINTR) return;

#endif
    if (wake_pipe_[0] >= 0 && FD_ISSET(wake_pipe_[0], &rd)) {
        char drain[256];
        while (wake_recv(wake_pipe_[0], drain, sizeof drain) > 0) { }
    }

    uint64_t now = now_ms();

    // 3. TCP: connect completion, host->guest data, guest->host drain.
    for (auto *c : tcp_) {
        if (c->dead) continue;
        if (c->connecting) {
            if (!FD_ISSET(c->fd, &wr)) continue;
            int err = 0;
            socklen_t elen = sizeof err;
            getsockopt(c->fd, SOL_SOCKET, SO_ERROR, (char*)&err, &elen);
            if (err) {
                // Refused/unreachable: tell the guest properly with a RST so it
                // fails fast instead of retrying until its own timeout.
                send_tcp(*c, tcp::kRST | tcp::kACK, nullptr, 0, c->snd_nxt);
                c->dead = true;
                std::lock_guard<std::mutex> g(lock_);
                stats_.tcp_refused++;
                continue;
            }
            c->connecting = false;
            // SYN occupies one sequence number (RFC 793 s3.3).
            send_tcp(*c, tcp::kSYN | tcp::kACK, nullptr, 0, c->snd_nxt, true);
            c->snd_nxt++;
            c->last_tx_ms = now;
            continue;
        }

        if (!c->to_host.empty() && FD_ISSET(c->fd, &wr)) tcp_drain(*c);

        if (!c->host_eof && FD_ISSET(c->fd, &rd)) {
            uint8_t buf[65536];
            for (;;) {
                ssize_t got = ::recv(c->fd, (char*)buf, sizeof buf, 0);
                if (got > 0) {
                    c->to_guest.insert(c->to_guest.end(), buf, buf + got);
                    c->last_act_ms = now;
                    // Stop reading once we are well ahead of the guest's window;
                    // otherwise a fast server plus a slow guest grows this
                    // buffer without bound.
                    if (c->to_guest.size() > 2 * 1024 * 1024) break;
                    continue;
                }
                if (got == 0) { c->host_eof = true; break; }
                if (would_block()) break;
                c->host_eof = true;
                break;
            }
        }
        tcp_pump(*c);
    }

    // 4. Host ShareFS announcements received before a guest flow exists.
    // They are addressed to the guest's well-known AUN port, with the host
    // sender retained as the source so the RISC OS stack can answer it.
    for (const auto &l : broadcast_listeners_) {
        if (l.fd < 0 || !FD_ISSET(l.fd, &rd)) continue;
        uint8_t buf[65536];
        for (;;) {
            sockaddr_in from{};
            socklen_t flen = sizeof from;
            ssize_t got = ::recvfrom(l.fd, (char*)buf, sizeof buf, 0,
                                     (sockaddr *) &from, &flen);
            if (got < 0) break;
            if (got == 0) continue;
            send_udp(ntohl(from.sin_addr.s_addr), ntohs(from.sin_port),
                     cfg_.guest, l.port, buf, (size_t) got);
        }
    }

    // 5. UDP replies.
    for (auto *u : udp_) {
        if (u->fd < 0 || !FD_ISSET(u->fd, &rd)) continue;
        uint8_t buf[65536];
        for (;;) {
            sockaddr_in from{};
            socklen_t flen = sizeof from;
            ssize_t got = ::recvfrom(u->fd, (char*)buf, sizeof buf, 0, (sockaddr *) &from, &flen);
            if (got < 0) break;
            u->last_act_ms = now;
            // A DNS answer must appear to come from the resolver the guest
            // asked, not from the real one we forwarded to, or the guest's
            // resolver discards it as an off-path reply.
            uint32_t src = u->dns ? cfg_.dns : ntohl(from.sin_addr.s_addr);
            uint16_t sport = u->dns ? u->hport : ntohs(from.sin_port);
            send_udp(src, sport, u->gip, u->gport, buf, (size_t) got);
        }
    }

    // 6. ICMP echo replies.
    for (auto *i : icmp_) {
        if (i->fd < 0 || !FD_ISSET(i->fd, &rd)) continue;
        uint8_t buf[65536];
        for (;;) {
            sockaddr_in from{};
            socklen_t flen = sizeof from;
            ssize_t got = ::recvfrom(i->fd, (char*)buf, sizeof buf, 0, (sockaddr *) &from, &flen);
            if (got < (ssize_t) icmp::kLen) break;
            i->last_act_ms = now;

            // macOS hands back the WHOLE IP packet on a SOCK_DGRAM ICMP socket,
            // header and all; Linux hands back just the ICMP message.
            //
            // Detect on STRUCTURE, not by validating the header: BSD hands the
            // length and fragment-offset fields back in HOST byte order for raw
            // and ICMP sockets, so a genuine reply fails both the total-length
            // check and the header checksum. Version 4 + a sane IHL + protocol
            // ICMP is decisive on its own, and a bare ICMP message cannot look
            // like that - its first byte is the type, which is 0 for an echo
            // reply, so the version nibble cannot read as 4.
            uint8_t *msg = buf;
            size_t mlen = (size_t) got;
            if (mlen >= ip::kMinLen && (buf[ip::kOffVerIhl] >> 4) == 4 &&
                buf[ip::kOffProto] == ip::kProtoICMP) {
                size_t hl = ip::ihl(buf);
                if (hl >= ip::kMinLen && mlen > hl) { msg = buf + hl; mlen -= hl; }
            }
            if (mlen < icmp::kLen) break;

            // The kernel rewrites the identifier to the socket's own port on the
            // way out, so the reply carries that value and not the guest's. Put
            // the guest's identifier back or its ping ignores the reply.
            net::wr16(msg + icmp::kOffId, i->gid);
            icmp::finish(msg, mlen);
            send_ipv4(ip::kProtoICMP, ntohl(from.sin_addr.s_addr), i->gip, msg, mlen);
        }
    }

    // 6. Retransmit and reap.
    for (auto *c : tcp_) {
        if (c->dead || c->connecting) continue;
        // A fresh transmission can be newer than the select() timestamp.
        if (now <= c->last_tx_ms || now-c->last_tx_ms <= 500) continue;
        if (!c->established) {
            send_tcp(*c,tcp::kSYN | tcp::kACK,nullptr,0,c->snd_una,true);
            c->last_tx_ms=now;
            continue;
        }
        if (!c->guest_win) {
            // Ask for a fresh window update if the last update was lost.
            if (c->to_guest.size()!=c->to_guest_off || c->host_eof) {
                send_tcp(*c,tcp::kACK,nullptr,0,c->snd_una-1);
                c->last_tx_ms=now;
            }
            continue;
        }
        // Go-Back-N: if anything has been unacknowledged for a full RTO, rewind
        // and send it again. Simple, and correct for a link whose only loss is
        // the guest's own receive queue overflowing.
        if (tcp::seq_lt(c->snd_una, c->snd_nxt)) {
            c->snd_nxt = c->snd_una;
            c->fin_sent = false;
            tcp_pump(*c);
        }
    }
    expire_flows(now);
}

// ---------------------------------------------------------------------------
// ARP (RFC 826)

void Nat::handle_arp(const uint8_t *f, size_t len)
{
    const uint8_t *a = f + eth::kLen;
    if (!arp::valid_ipv4(a, len - eth::kLen)) return;
    if (arp::op(a) != arp::kOpRequest) return;

    // Answer for anything on the guest's segment except the guest itself. The
    // guest only actually needs the gateway, but answering the whole subnet
    // costs nothing and avoids a silent failure if it is configured statically
    // with a different router address.
    uint32_t want = arp::tpa(a);
    if (want == cfg_.guest) return;
    if ((want & cfg_.netmask) != (cfg_.network & cfg_.netmask)) return;

    std::vector<uint8_t> f2(eth::kLen + arp::kLen, 0);
    size_t o = eth::write(f2.data(), f + eth::kOffSrc, cfg_.gw_mac, eth::kTypeARP);
    uint8_t *r = f2.data() + o;
    wr16(r + arp::kOffHtype, arp::kHtypeEthernet);
    wr16(r + arp::kOffPtype, eth::kTypeIPv4);
    r[arp::kOffHlen] = eth::kAddrLen;
    r[arp::kOffPlen] = 4;
    wr16(r + arp::kOffOp, arp::kOpReply);
    std::memcpy(r + arp::kOffSha, cfg_.gw_mac, eth::kAddrLen);
    wr32(r + arp::kOffSpa, want);
    std::memcpy(r + arp::kOffTha, a + arp::kOffSha, eth::kAddrLen);
    wr32(r + arp::kOffTpa, arp::spa(a));
    queue_frame(std::move(f2));
}

// ---------------------------------------------------------------------------
void Nat::handle_ipv4(const uint8_t *f, size_t len)
{
    const uint8_t *ih = f + eth::kLen;
    size_t iplen = len - eth::kLen;
    if (!ip::valid(ih, iplen)) {
        std::lock_guard<std::mutex> g(lock_);
        stats_.dropped++;
        return;
    }
    size_t hl = ip::ihl(ih);
    size_t total = ip::total_len(ih);
    const uint8_t *payload = ih + hl;
    size_t plen = total - hl;

    switch (ip::proto(ih)) {
    case ip::kProtoUDP:  handle_udp(ih, payload, plen); break;
    case ip::kProtoTCP:  handle_tcp(ih, payload, plen); break;
    case ip::kProtoICMP: handle_icmp(ih, payload, plen); break;
    default: {
        std::lock_guard<std::mutex> g(lock_);
        stats_.dropped++;
        break;
    }
    }
}

void Nat::send_ipv4(uint8_t proto, uint32_t src, uint32_t dst,
                    const uint8_t *transport, size_t tlen)
{
    if (!guest_mac_known_) return;
    std::vector<uint8_t> f(eth::kLen + ip::kMinLen + tlen);
    size_t o = eth::write(f.data(), guest_mac_, cfg_.gw_mac, eth::kTypeIPv4);
    ip::write(f.data() + o, proto, src, dst, tlen, ip_id_++);
    std::memcpy(f.data() + o + ip::kMinLen, transport, tlen);
    queue_frame(std::move(f));
}

void Nat::send_udp(uint32_t src, uint16_t sport, uint32_t dst, uint16_t dport,
                   const uint8_t *payload, size_t plen)
{
    if (plen > 65507) return;
    std::vector<uint8_t> t(udp::kLen + plen);
    udp::write(t.data(), sport, dport, src, dst, payload, plen);
    send_ipv4(ip::kProtoUDP, src, dst, t.data(), t.size());
}

// ---------------------------------------------------------------------------
// UDP, including DHCP and the synthetic resolver.

void Nat::handle_udp(const uint8_t *ih, const uint8_t *uh, size_t ulen)
{
    if (ulen < udp::kLen) return;
    uint16_t sport = udp::src_port(uh), dport = udp::dst_port(uh);
    const uint8_t *payload = uh + udp::kLen;
    size_t plen = ulen - udp::kLen;
    uint32_t gip = ip::src(ih), dst = ip::dst(ih);

    // NetTime is commonly started before DNS/Internet is fully ready. Answer
    // NTP locally from the host clock so startup time-setting never depends on
    // an external UDP/123 server or a resolver retry.
    if (dport == 123 && plen >= 4) {
        uint8_t ntp[48]{};
        ntp[0] = 0x24;                 // LI=0, version 4, server mode
        ntp[1] = 2;                    // stratum: secondary reference
        ntp[2] = 6; ntp[3] = 0xEC;     // poll/precision
        if (plen >= 48) std::memcpy(ntp + 24, payload + 40, 8); // originate timestamp
        auto put32 = [](uint8_t *p, uint32_t v) {
            p[0] = (uint8_t)(v >> 24); p[1] = (uint8_t)(v >> 16);
            p[2] = (uint8_t)(v >> 8); p[3] = (uint8_t)v;
        };
#ifdef _WIN32
        const auto elapsed=std::chrono::system_clock::now().time_since_epoch();
        const auto seconds=std::chrono::duration_cast<std::chrono::seconds>(elapsed);
        timespec ts{seconds.count(),long(std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed-seconds).count())};
#else
        struct timespec ts{}; clock_gettime(CLOCK_REALTIME, &ts);
#endif
        uint64_t sec = (uint64_t)ts.tv_sec + 2208988800ULL;
        uint32_t frac = (uint32_t)(((uint64_t)ts.tv_nsec << 32) / 1000000000ULL);
        put32(ntp + 16, (uint32_t)sec); put32(ntp + 20, frac);
        put32(ntp + 32, (uint32_t)sec); put32(ntp + 36, frac);
        put32(ntp + 40, (uint32_t)sec); put32(ntp + 44, frac);
        send_udp(dst, 123, gip, sport, ntp, sizeof ntp);
        return;
    }

    // DHCP is answered locally; it is how the guest learns its address at all.
    if (dport == 67) { handle_dhcp(payload, plen); return; }

    // Aim queries for our synthetic resolver at a real one.
    bool dns = (dst == cfg_.dns && dport == 53);
    uint32_t real_dst = dns ? resolvers_[0] : dst;

    const bool broadcast = !dns && (dst == 0xFFFFFFFFu || (dst | ~cfg_.netmask) == dst);

    // ShareFS uses the AUN UDP data/ATP ports.  The guest is behind a private
    // segment, so ordinary NAT cannot carry its Ethernet broadcast.  Relay the
    // datagram through a host UDP socket instead; replies arrive on the same
    // source port and are converted back into guest Ethernet frames below.
    // Restricting this to AUN's well-known ports keeps unrelated broadcast
    // chatter (mDNS/NetBIOS) from escaping the VM.
    const bool aun_broadcast = broadcast &&
        (dport == 0x8000 || dport == 0x8001 || dport == 32770 || dport == 520);
    if (broadcast && !aun_broadcast) return;

    UdpFlow *fl = nullptr;
    for (auto *u : udp_)
        if (u->gip == gip && u->gport == sport && u->hip == dst && u->hport == dport) { fl = u; break; }

    if (!fl) {
        if (udp_.size() >= kMaxUdp) return;
        NativeSocket fd = -1;
        bool shared_socket = false;
        if (aun_broadcast) {
            for (auto &l : broadcast_listeners_) {
                if (l.port == dport && l.fd >= 0) {
                    fd = l.fd;
                    l.fd = -1;       // the flow now owns this listener
                    shared_socket = true;
                    break;
                }
            }
        }
        if (fd < 0) fd = ::socket(AF_INET, SOCK_DGRAM, 0);
        if (fd < 0) return;
        if (!shared_socket) {
            set_nonblocking(fd);
            suppress_sigpipe(fd);
        }
        bool bound = false;
        if (aun_broadcast) {
            int on = 1;
            setsockopt(fd, SOL_SOCKET, SO_BROADCAST, (const char*)&on, sizeof on);
            setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, (const char*)&on, sizeof on);
            // AUN replies to the source port. Bind it explicitly so frames
            // from a real RISC OS host can reach this relay.
            if (shared_socket) {
                bound = true;
            } else {
                sockaddr_in local = sockaddr_for(0, sport);
                bound = (::bind(fd, (sockaddr *) &local, sizeof local) == 0);
            }
            if (!bound) {
                socket_close(fd);
                return;
            }
        }
        fl = new UdpFlow{gip, dst, sport, dport, fd, dns, aun_broadcast,
                         shared_socket, now_ms()};
        udp_.push_back(fl);
        std::lock_guard<std::mutex> g(lock_);
        stats_.udp_flows++;
    }
    fl->last_act_ms = now_ms();

    if (aun_broadcast) {
        // AUN/Access owns this datagram once a real LAN broadcast was sent;
        // never pass the same payload into a second NAT path.
        if (send_broadcasts(fl->fd, dport, payload, plen)) {
            std::lock_guard<std::mutex> g(lock_);
            stats_.broadcast_relays++;
        }
    } else {
        sockaddr_in to = sockaddr_for(real_dst, dport);
        ssize_t sent = ::sendto(fl->fd, (const char*)payload, plen, 0, (sockaddr *) &to, sizeof to);
        if (sent < 0 && std::getenv("IYONIXVM_NETTRACE"))
            std::fprintf(stderr, "EtherV7: UDP sendto %u -> %u failed: %s\n",
                         sport, dport, std::strerror(errno));
    }
}

bool Nat::send_broadcasts(NativeSocket fd, uint16_t port, const uint8_t *payload, size_t len)
{
    // Directed broadcasts are accepted by wired LANs and by the host's
    // virtual interfaces, whereas 255.255.255.255 is commonly filtered. Use
    // the same active LAN interface selected by the bridge, rather than
    // flooding every virtual adapter (which duplicates ShareFS announcements).
    bool sent_any = false;
#ifdef _WIN32
    // Winsock selects the broadcast interface for INADDR_BROADCAST.
#else
    const char *forced = std::getenv("IYONIXVM_BRIDGE_IFACE");
    std::string selected;
    ifaddrs *ifs = nullptr;
    if (getifaddrs(&ifs) == 0) {
        if (!forced || !*forced) {
            for (ifaddrs *it = ifs; it; it = it->ifa_next) {
                if (!it->ifa_name || !it->ifa_addr || it->ifa_addr->sa_family != AF_INET) continue;
                unsigned flags = it->ifa_flags;
                if ((flags & IFF_UP) && (flags & IFF_RUNNING) && !(flags & IFF_LOOPBACK)) {
                    selected = it->ifa_name;
                    break;
                }
            }
        }
        for (ifaddrs *it = ifs; it; it = it->ifa_next) {
            if (!it->ifa_addr || !it->ifa_broadaddr ||
                it->ifa_addr->sa_family != AF_INET ||
                !(it->ifa_flags & IFF_UP) || !(it->ifa_flags & IFF_BROADCAST)) continue;
            // Unit-test/headless hosts may have only loopback. Keep that
            // fallback usable; on a real host `selected` is the active LAN.
            if (!selected.empty() && (!(it->ifa_flags & IFF_RUNNING) ||
                                       (it->ifa_flags & IFF_LOOPBACK))) continue;
            if ((forced && *forced && std::strcmp(it->ifa_name, forced) != 0) ||
                (!selected.empty() && std::strcmp(it->ifa_name, selected.c_str()) != 0)) continue;
            auto *ba = (sockaddr_in *) it->ifa_broadaddr;
            sockaddr_in to = *ba;
            to.sin_port = htons(port);
            if (::sendto(fd, (const char*)payload, len, 0, (sockaddr *) &to, sizeof to) >= 0)
                sent_any = true;
            else if (std::getenv("IYONIXVM_NETTRACE"))
                std::fprintf(stderr, "EtherV7: AUN broadcast sendto %s:%u failed: %s\n",
                             inet_ntoa(ba->sin_addr), port, std::strerror(errno));
        }
        freeifaddrs(ifs);
    }
#endif
    if (!sent_any) {
        sockaddr_in to = sockaddr_for(0xFFFFFFFFu, port);
        sent_any = ::sendto(fd, (const char*)payload, len, 0, (sockaddr *) &to, sizeof to) >= 0;
    }
    return sent_any;
}

// ---------------------------------------------------------------------------
// DHCP (RFC 2131 s2, s4.3; options per RFC 2132)

void Nat::handle_dhcp(const uint8_t *p, size_t len)
{
    // BOOTP fixed area is 236 bytes, then a 4-byte magic cookie (RFC 2131 s3).
    constexpr size_t kFixed = 236;
    if (len < kFixed + 4) return;
    if (p[0] != 1) return;                       // op = BOOTREQUEST
    if (rd32(p + kFixed) != 0x63825363u) return; // magic cookie

    uint32_t xid = rd32(p + 4);
    const uint8_t *chaddr = p + 28;

    // Walk the options for the message type (option 53).
    uint8_t msgtype = 0;
    for (size_t i = kFixed + 4; i + 1 < len;) {
        uint8_t opt = p[i];
        if (opt == 255) break;                   // End
        if (opt == 0) { i++; continue; }         // Pad
        uint8_t olen = p[i + 1];
        if (i + 2 + olen > len) break;
        if (opt == 53 && olen >= 1) msgtype = p[i + 2];
        i += 2 + olen;
    }
    // 1 = DISCOVER -> OFFER(2), 3 = REQUEST -> ACK(5). Nothing else is
    // answered: a DECLINE or RELEASE needs no reply, and replying anyway would
    // confuse the client's state machine.
    uint8_t reply_type;
    if (msgtype == 1) reply_type = 2;
    else if (msgtype == 3) reply_type = 5;
    else return;

    std::vector<uint8_t> r(kFixed + 4, 0);
    r[0] = 2;                                    // BOOTREPLY
    r[1] = 1;                                    // Ethernet
    r[2] = 6;                                    // hardware address length
    wr32(r.data() + 4, xid);
    wr32(r.data() + 16, cfg_.guest);             // yiaddr - the offered address
    wr32(r.data() + 20, cfg_.gateway);           // siaddr - next server
    std::memcpy(r.data() + 28, chaddr, 6);
    wr32(r.data() + kFixed, 0x63825363u);

    auto opt = [&r](uint8_t code, std::initializer_list<uint8_t> bytes) {
        r.push_back(code);
        r.push_back((uint8_t) bytes.size());
        for (uint8_t b : bytes) r.push_back(b);
    };
    auto opt_ip = [&](uint8_t code, uint32_t ip) {
        opt(code, {(uint8_t) (ip >> 24), (uint8_t) (ip >> 16), (uint8_t) (ip >> 8), (uint8_t) ip});
    };

    opt(53, {reply_type});
    opt_ip(54, cfg_.gateway);                    // server identifier
    opt(51, {(uint8_t) (cfg_.lease_secs >> 24), (uint8_t) (cfg_.lease_secs >> 16),
             (uint8_t) (cfg_.lease_secs >> 8), (uint8_t) cfg_.lease_secs});
    opt_ip(1, cfg_.netmask);
    opt_ip(3, cfg_.gateway);                     // router
    opt_ip(6, cfg_.dns);                         // DNS server
    // RFC 3442 classless default route.  RISC OS 5's DHCP/Internet pair
    // accepts the traditional option 3, but older builds only install a
    // default route when the classless form is present.  Supplying both is
    // harmless and makes the lease usable across the ROM variants we ship.
    opt(121, {0, (uint8_t) (cfg_.gateway >> 24), (uint8_t) (cfg_.gateway >> 16),
              (uint8_t) (cfg_.gateway >> 8), (uint8_t) cfg_.gateway});
    opt(26, {(uint8_t) (cfg_.mtu >> 8), (uint8_t) cfg_.mtu});
    r.push_back(255);                            // End

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // RFC 1542 section 2.1. The RO5 client checks for the full 64-byte
    // vendor area, including the cookie. Pad after END before framing UDP.
    if (r.size() < kFixed + 64) r.resize(kFixed + 64, 0);

    // Reply broadcast. The client has no address yet, so a unicast reply would
    // need an ARP entry it cannot answer for.
    send_udp(cfg_.gateway, 67, 0xFFFFFFFFu, 68, r.data(), r.size());
    std::lock_guard<std::mutex> g(lock_);
    stats_.dhcp_acks++;
    if (std::getenv("IYONIXVM_NETTRACE"))
        std::fprintf(stderr, "EtherV7: NAT DHCP %s for %s\n",
                     reply_type == 2 ? "OFFER" : "ACK", ip_to_string(cfg_.guest).c_str());
}

// ---------------------------------------------------------------------------
// ICMP (RFC 792)

void Nat::handle_icmp(const uint8_t *ih, const uint8_t *ph, size_t plen)
{
    if (plen < icmp::kLen || icmp::type(ph) != icmp::kEchoRequest) return;
    uint32_t gip = ip::src(ih), dst = ip::dst(ih);

    // Anything on the guest's own segment is us, so answer it here rather than
    // going out to the network. This is what makes "ping the gateway" work as a
    // first diagnostic even with no route to the internet at all.
    if ((dst & cfg_.netmask) == (cfg_.network & cfg_.netmask)) {
        std::vector<uint8_t> r(ph, ph + plen);
        r[icmp::kOffType] = icmp::kEchoReply;
        icmp::finish(r.data(), r.size());
        send_ipv4(ip::kProtoICMP, dst, gip, r.data(), r.size());
        return;
    }

    uint16_t gid = icmp::id(ph);
    IcmpFlow *fl = nullptr;
    for (auto *i : icmp_) if (i->gip == gip && i->gid == gid) { fl = i; break; }
    if (!fl) {
        if (icmp_.size() >= kMaxIcmp) return;
        // SOCK_DGRAM + IPPROTO_ICMP is the unprivileged ping path: it needs no
        // root and no raw socket. The kernel owns the identifier field.
        NativeSocket fd = ::socket(AF_INET, SOCK_DGRAM, IPPROTO_ICMP);
        if (fd < 0) return;
        set_nonblocking(fd);
        fl = new IcmpFlow{gip, gid, fd, now_ms()};
        icmp_.push_back(fl);
        std::lock_guard<std::mutex> g(lock_);
        stats_.icmp_echoes++;
    }
    fl->last_act_ms = now_ms();
    sockaddr_in to = sockaddr_for(dst, 0);
    ssize_t n = ::sendto(fl->fd, (const char*)ph, plen, 0, (sockaddr *) &to, sizeof to);
    (void) n;
}

// ---------------------------------------------------------------------------
// TCP (RFC 793)

Nat::TcpConn *Nat::find_tcp(uint32_t gip, uint16_t gport, uint32_t hip, uint16_t hport)
{
    for (auto *c : tcp_)
        if (!c->dead && c->gip == gip && c->gport == gport && c->hip == hip && c->hport == hport)
            return c;
    return nullptr;
}

void Nat::handle_tcp(const uint8_t *ih, const uint8_t *th, size_t tlen)
{
    if (tlen < tcp::kMinLen) return;
    size_t doff = tcp::data_off(th);
    if (doff < tcp::kMinLen || doff > tlen) return;

    uint32_t gip = ip::src(ih), hip = ip::dst(ih);
    uint16_t gport = tcp::src_port(th), hport = tcp::dst_port(th);
    uint8_t fl = tcp::flags(th);

    TcpConn *c = find_tcp(gip, gport, hip, hport);
    if (!c) {
        if (fl & tcp::kSYN) tcp_open(ih, th);
        else if (!(fl & tcp::kRST)) tcp_reset(ih, th);   // no such connection
        return;
    }

    if (fl & tcp::kRST) { tcp_close(*c); return; }

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // This endpoint negotiates no window scaling. The queue in the NIC
    // cannot extend the receive space actually available to the guest.
    c->last_act_ms = now_ms();

    // A retransmitted SYN for a connection we are still opening: stay quiet,
    // the SYN-ACK goes out when connect() completes.
    if ((fl & tcp::kSYN) && c->connecting) return;

    if (fl & tcp::kACK) {
        uint32_t a = tcp::ack(th);
        if (tcp::seq_le(c->snd_una,a) && tcp::seq_le(a,c->snd_nxt) &&
            !tcp::seq_lt(tcp::seq(th),c->rcv_nxt)) {
            if (c->guest_win && !tcp::window(th)) c->last_tx_ms=now_ms();
            c->guest_win=tcp::window(th);
        }
        if (tcp::seq_gt(a, c->snd_una) && tcp::seq_le(a, c->snd_nxt)) {
            size_t acked = a - c->snd_una;
            // The SYN and the FIN each occupy a sequence number but no byte of
            // to_guest, so clamp before erasing or this walks off the front.
            size_t avail = c->to_guest.size() - c->to_guest_off;
            size_t drop = acked < avail ? acked : avail;
            c->to_guest_off += drop;
            if (c->to_guest_off == c->to_guest.size()) {
                c->to_guest.clear(); c->to_guest_off = 0;
            } else if (c->to_guest_off >= 65536) {
                c->to_guest.erase(c->to_guest.begin(), c->to_guest.begin() + (long)c->to_guest_off);
                c->to_guest_off = 0;
            }
            c->snd_una = a;
            if (!c->established) c->established = true;
        }
    }

    const uint8_t *data = th + doff;
    size_t dlen = tlen - doff;

    if (dlen) {
        if (tcp::seq_lt(c->rcv_nxt, tcp::seq(th))) {
            // Out of order. We do not reassemble: ACK what we do have and let
            // the guest retransmit the gap. Costly only on a lossy link, and
            // this link loses nothing it did not itself drop.
            send_tcp(*c, tcp::kACK, nullptr, 0, c->snd_nxt);
        } else {
            uint32_t already = c->rcv_nxt - tcp::seq(th);
            if (already < dlen) {
                c->to_host.insert(c->to_host.end(), data + already, data + dlen);
                c->rcv_nxt += (uint32_t) (dlen - already);
            }
            tcp_drain(*c);
            send_tcp(*c, tcp::kACK, nullptr, 0, c->snd_nxt);
        }
    }

    if ((fl & tcp::kFIN) && !c->guest_fin) {
        c->rcv_nxt++;                            // FIN takes a sequence number
        c->guest_fin = true;
        // Do not shut the host write side down until everything the guest sent
        // has actually reached the socket, or the tail of the request is lost.
        if (c->to_host.empty()) ::shutdown(c->fd, kSendSide);
        else c->guest_fin_pending = true;
        send_tcp(*c, tcp::kACK, nullptr, 0, c->snd_nxt);
    }

    tcp_pump(*c);

    // Both directions closed and the guest has acknowledged our FIN.
    if (c->guest_fin && c->fin_sent && tcp::seq_gt(c->snd_una, c->fin_seq)) tcp_close(*c);
}

void Nat::tcp_open(const uint8_t *ih, const uint8_t *th)
{
    if (tcp_.size() >= kMaxTcp) { tcp_reset(ih, th); return; }
    NativeSocket fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) { tcp_reset(ih, th); return; }
    set_nonblocking(fd);
    suppress_sigpipe(fd);
    int one = 1;
    ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, (const char*)&one, sizeof one);
    int buf = 256 * 1024;
    ::setsockopt(fd, SOL_SOCKET, SO_RCVBUF, (const char*)&buf, sizeof buf);
    ::setsockopt(fd, SOL_SOCKET, SO_SNDBUF, (const char*)&buf, sizeof buf);

    auto *c = new TcpConn();
    c->gip = ip::src(ih);
    c->hip = ip::dst(ih);
    c->gport = tcp::src_port(th);
    c->hport = tcp::dst_port(th);
    c->fd = fd;
    c->rcv_nxt = tcp::seq(th) + 1;               // the SYN's sequence number
    c->guest_win = tcp::window(th);
    // Our initial send sequence. It only has to be consistent, not secret: this
    // segment never leaves the process, so RFC 6528 randomisation would guard
    // against an attacker who by construction cannot be present.
    c->snd_una = c->snd_nxt = 0x0000BEEF;
    c->last_act_ms = c->last_tx_ms = now_ms();
    tcp_.push_back(c);

    sockaddr_in to = sockaddr_for(c->hip, c->hport);
    if (::connect(fd, (sockaddr *) &to, sizeof to) == 0) {
        c->connecting = false;
        send_tcp(*c, tcp::kSYN | tcp::kACK, nullptr, 0, c->snd_nxt, true);
        c->snd_nxt++;
    } else if (!connecting_now()) {
        send_tcp(*c, tcp::kRST | tcp::kACK, nullptr, 0, c->snd_nxt);
        c->dead = true;
        std::lock_guard<std::mutex> g(lock_);
        stats_.tcp_refused++;
        return;
    }
    std::lock_guard<std::mutex> g(lock_);
    stats_.tcp_opened++;
}

void Nat::tcp_drain(TcpConn &c)
{
    while (!c.to_host.empty()) {
        ssize_t n = ::send(c.fd, (const char*)c.to_host.data(), c.to_host.size(), 0);
        if (n > 0) {
            c.to_host.erase(c.to_host.begin(), c.to_host.begin() + n);
            continue;
        }
        if (n < 0 && (would_block())) return;  // retry on writability
        // The host end is gone. Tell the guest rather than let it wait.
        send_tcp(c, tcp::kRST | tcp::kACK, nullptr, 0, c.snd_nxt);
        c.dead = true;
        return;
    }
    if (c.guest_fin_pending) { ::shutdown(c.fd, kSendSide); c.guest_fin_pending = false; }
}

void Nat::tcp_pump(TcpConn &c)
{
    if (c.connecting || c.dead || !c.established) return;

    // Everything from snd_una is buffered; everything before snd_nxt is already
    // in flight. Send the gap, respecting the guest's window and the MSS.
    const uint16_t kMss = 1460;
    for (;;) {
        uint32_t inflight = c.snd_nxt - c.snd_una;
        size_t pending = c.to_guest.size() - c.to_guest_off;
        if (inflight >= pending) break;
        uint32_t window = c.guest_win;
        if (inflight >= window) break;                    // guest window full
        size_t avail = pending - inflight;
        size_t room = window - inflight;
        size_t n = avail < room ? avail : room;
        if (n > kMss) n = kMss;
        send_tcp(c, tcp::kACK | tcp::kPSH, c.to_guest.data() + c.to_guest_off + inflight, n, c.snd_nxt);
        c.snd_nxt += (uint32_t) n;
        c.last_tx_ms = now_ms();
    }

    // FIN only once everything before it has been sent, so it cannot overtake
    // data (it carries the sequence number immediately after the last byte).
    if (c.host_eof && !c.fin_sent && c.snd_nxt-c.snd_una < c.guest_win && (c.snd_nxt - c.snd_una) >= (c.to_guest.size() - c.to_guest_off)) {
        c.fin_seq = c.snd_nxt;
        send_tcp(c, tcp::kFIN | tcp::kACK, nullptr, 0, c.snd_nxt);
        c.snd_nxt++;
        c.fin_sent = true;
        c.last_tx_ms = now_ms();
    }
}

void Nat::send_tcp(TcpConn &c, uint8_t flags, const uint8_t *payload, size_t plen,
                   uint32_t seq, bool with_mss)
{
    uint8_t t[1600];
    // Advertise what we can still buffer from the guest, so a guest that sends
    // faster than the host accepts is throttled by the window rather than by
    // this buffer growing.
    size_t buffered = c.to_host.size();
    uint16_t win = buffered >= 65535 ? 0 : (uint16_t) (65535 - buffered);
    size_t tlen = tcp::write(t, c.hport, c.gport, seq, c.rcv_nxt, flags, win,
                             c.hip, c.gip, payload, plen, with_mss ? 1460 : 0);
    send_ipv4(ip::kProtoTCP, c.hip, c.gip, t, tlen);
}

void Nat::tcp_reset(const uint8_t *ih, const uint8_t *th)
{
    // RFC 793 s3.4: a RST answering a segment without ACK takes seq 0 and acks
    // the incoming sequence space; otherwise it takes the incoming ack.
    uint8_t fl = tcp::flags(th);
    uint32_t seq = (fl & tcp::kACK) ? tcp::ack(th) : 0;
    uint32_t ack = tcp::seq(th) + ((fl & tcp::kSYN) ? 1 : 0);

    uint8_t t[tcp::kMinLen];
    size_t tlen = tcp::write(t, tcp::dst_port(th), tcp::src_port(th), seq, ack,
                             tcp::kRST | tcp::kACK, 0, ip::dst(ih), ip::src(ih), nullptr, 0);
    send_ipv4(ip::kProtoTCP, ip::dst(ih), ip::src(ih), t, tlen);
}

void Nat::tcp_close(TcpConn &c)
{
    if (c.dead) return;
    c.dead = true;
    std::lock_guard<std::mutex> g(lock_);
    stats_.tcp_closed++;
}

void Nat::send_icmp_unreachable(const uint8_t *orig, size_t orig_len, uint8_t code)
{
    // RFC 792: the message carries the offending IP header plus 8 bytes.
    size_t quote = orig_len < ip::kMinLen + 8 ? orig_len : ip::kMinLen + 8;
    std::vector<uint8_t> m(icmp::kLen + quote, 0);
    m[icmp::kOffType] = icmp::kDestUnreach;
    m[icmp::kOffCode] = code;
    std::memcpy(m.data() + icmp::kLen, orig, quote);
    icmp::finish(m.data(), m.size());
    send_ipv4(ip::kProtoICMP, cfg_.gateway, ip::src(orig), m.data(), m.size());
}

// ---------------------------------------------------------------------------
void Nat::expire_flows(uint64_t now)
{
    auto reap = [&](auto &vec, uint64_t idle_ms) {
        for (size_t i = 0; i < vec.size();) {
            auto *e = vec[i];
            bool gone = (now - e->last_act_ms) > idle_ms;
            if constexpr (std::is_same_v<std::decay_t<decltype(*e)>, TcpConn>) gone = e->dead || gone;
            if (gone) {
                if constexpr (std::is_same_v<std::decay_t<decltype(*e)>, UdpFlow>) {
                    if (e->fd >= 0) socket_close(e->fd);
                } else if (e->fd >= 0) {
                    socket_close(e->fd);
                }
                delete e;
                vec.erase(vec.begin() + (long) i);
            } else i++;
        }
    };
    // UDP and ICMP are stateless upstream, so the only sane lifetime is an idle
    // timer. TCP entries are removed when dead; the long idle timer is a
    // backstop for a peer that vanishes without a FIN or RST.
    reap(udp_, 60'000);
    reap(icmp_, 20'000);
    reap(tcp_, 3600'000);
}

} // namespace corev5te::net
