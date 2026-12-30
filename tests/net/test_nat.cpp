// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// Closed source - not for redistribution.
//
// CoreV5TE user-mode NAT, driven exactly as the guest will drive it.
//
// The point of this file is that the whole network path is testable with no
// emulator, no ROM and no guest: the NAT's entire interface is "here is an
// Ethernet frame" / "give me an Ethernet frame", so a test can BE the guest.
// The TCP tests additionally stand up a real listening socket on loopback, so
// the connection under test is a genuine host connection - the same code path
// that will carry the guest's traffic to the internet.
//
// Every frame the NAT emits is checked for correct IP/TCP/UDP checksums, not
// just for the field under test. A stack that produces the right answer with a
// wrong checksum works against a permissive peer and fails against a real one,
// which is the worst possible failure to discover late.

#include <cstdio>
#include <chrono>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <unistd.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <arpa/inet.h>
#include <sys/socket.h>

#include "../../Source/net/nat.h"
#include "../../Source/net/netpkt.h"

using namespace corev5te::net;

static int fails = 0, checks = 0;
static void chk(const char *name, uint64_t got, uint64_t want)
{
    checks++;
    if (got == want) printf("  ok   %-52s %llu\n", name, (unsigned long long) got);
    else { fails++; printf("  FAIL %-52s got %llu want %llu\n", name,
                          (unsigned long long) got, (unsigned long long) want); }
}
static void chk_true(const char *name, bool cond) { chk(name, cond ? 1 : 0, 1); }

// ---------------------------------------------------------------------------
// A guest on the far side of the NAT.

struct Guest {
    Nat nat;
    uint8_t mac[6] = {0x02, 0x11, 0x22, 0x33, 0x44, 0x55};
    std::vector<std::vector<uint8_t>> inbox;

    // Pump the engine and collect anything it sends us.
    void pump(int rounds = 20, int ms = 2)
    {
        for (int i = 0; i < rounds; i++) {
            nat.service(ms);
            std::vector<uint8_t> f;
            while (nat.to_guest(f)) { verify(f); inbox.push_back(f); }
        }
    }

    // Every emitted frame must be internally consistent.
    void verify(const std::vector<uint8_t> &f)
    {
        if (f.size() < eth::kLen) { chk_true("frame too short", false); return; }
        if (eth::type(f.data()) != eth::kTypeIPv4) return;
        const uint8_t *ih = f.data() + eth::kLen;
        size_t iplen = f.size() - eth::kLen;
        if (!ip::valid(ih, iplen)) { chk_true("emitted IP header checksum/shape", false); return; }

        size_t hl = ip::ihl(ih), tot = ip::total_len(ih);
        const uint8_t *tr = ih + hl;
        size_t tlen = tot - hl;
        uint8_t proto = ip::proto(ih);
        if (proto != ip::kProtoTCP && proto != ip::kProtoUDP) return;
        // Recompute the transport checksum over the pseudo-header: a correct
        // packet sums to zero including its own checksum field.
        uint32_t sum = ip::pseudo_sum(ip::src(ih), ip::dst(ih), proto, tlen);
        sum = checksum_add(tr, tlen, sum);
        uint16_t folded = checksum_fold(sum);
        // UDP transmits an all-ones checksum for a computed zero, so both
        // 0x0000 and 0xFFFF verify.
        if (folded != 0 && !(proto == ip::kProtoUDP && folded == 0xFFFF))
            chk_true(proto == ip::kProtoTCP ? "emitted TCP checksum" : "emitted UDP checksum", false);
    }

    // Find the first inbox frame matching a predicate, removing it.
    template <typename F>
    bool take(std::vector<uint8_t> &out, F pred)
    {
        for (size_t i = 0; i < inbox.size(); i++) {
            if (pred(inbox[i])) { out = inbox[i]; inbox.erase(inbox.begin() + (long) i); return true; }
        }
        return false;
    }

    void send_eth(uint16_t type, const uint8_t *dst, const uint8_t *payload, size_t plen)
    {
        std::vector<uint8_t> f(eth::kLen + plen);
        eth::write(f.data(), dst, mac, type);
        memcpy(f.data() + eth::kLen, payload, plen);
        nat.from_guest(f.data(), f.size());
    }

    void send_ip(uint8_t proto, uint32_t src, uint32_t dst, const uint8_t *tr, size_t tlen)
    {
        std::vector<uint8_t> pkt(ip::kMinLen + tlen);
        ip::write(pkt.data(), proto, src, dst, tlen, 1);
        memcpy(pkt.data() + ip::kMinLen, tr, tlen);
        send_eth(eth::kTypeIPv4, nat.config().gw_mac, pkt.data(), pkt.size());
    }

    void send_tcp(uint32_t dst, uint16_t sport, uint16_t dport, uint32_t seq, uint32_t ack,
                  uint8_t flags, const void *data = nullptr, size_t dlen = 0, uint16_t win = 65535)
    {
        uint8_t t[2048];
        uint32_t src = nat.config().guest;
        size_t tlen = tcp::write(t, sport, dport, seq, ack, flags, win, src, dst,
                                 (const uint8_t *) data, dlen);
        send_ip(ip::kProtoTCP, src, dst, t, tlen);
    }
};

// Helpers to read fields out of a received frame.
static const uint8_t *ip_of(const std::vector<uint8_t> &f) { return f.data() + eth::kLen; }
static const uint8_t *tr_of(const std::vector<uint8_t> &f)
{
    return ip_of(f) + ip::ihl(ip_of(f));
}
static size_t tr_len(const std::vector<uint8_t> &f)
{
    return ip::total_len(ip_of(f)) - ip::ihl(ip_of(f));
}
static bool is_tcp(const std::vector<uint8_t> &f)
{
    return f.size() > eth::kLen && eth::type(f.data()) == eth::kTypeIPv4 &&
           ip::proto(ip_of(f)) == ip::kProtoTCP;
}
static bool is_udp_from(const std::vector<uint8_t> &f, uint16_t port)
{
    return f.size() > eth::kLen && eth::type(f.data()) == eth::kTypeIPv4 &&
           ip::proto(ip_of(f)) == ip::kProtoUDP && udp::src_port(tr_of(f)) == port;
}

// ---------------------------------------------------------------------------
static void test_checksum()
{
    printf("\n-- checksum (RFC 1071) --\n");
    // A real IPv4 header with a known-correct checksum (RFC 1071 s3 worked
    // example uses these bytes). Verifying a captured header rather than one we
    // generated is the whole point: it is an INDEPENDENT oracle. If we only
    // ever checked our own output against our own checksum routine, a
    // consistently wrong routine would pass.
    const uint8_t hdr[20] = {
        0x45, 0x00, 0x00, 0x73, 0x00, 0x00, 0x40, 0x00, 0x40, 0x11,
        0xb8, 0x61,                             // the correct checksum
        0xc0, 0xa8, 0x00, 0x01, 0xc0, 0xa8, 0x00, 0xc7
    };
    chk("captured header verifies to zero", checksum(hdr, 20), 0);

    uint8_t mine[20];
    memcpy(mine, hdr, 20);
    mine[10] = mine[11] = 0;
    chk("recomputed matches the captured value", checksum(mine, 20), 0xb861);

    // Serial arithmetic (RFC 1982) must survive the wrap that plain unsigned
    // comparison gets wrong.
    chk_true("seq_lt across wrap", tcp::seq_lt(0xFFFFFFF0u, 0x00000010u));
    chk_true("seq_gt across wrap", tcp::seq_gt(0x00000010u, 0xFFFFFFF0u));
    chk_true("seq_lt normal", tcp::seq_lt(100, 200));
}

static void test_arp()
{
    printf("\n-- ARP (RFC 826) --\n");
    Guest g;
    uint8_t bcast[6] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};
    uint8_t a[arp::kLen] = {0};
    wr16(a + arp::kOffHtype, arp::kHtypeEthernet);
    wr16(a + arp::kOffPtype, eth::kTypeIPv4);
    a[arp::kOffHlen] = 6;
    a[arp::kOffPlen] = 4;
    wr16(a + arp::kOffOp, arp::kOpRequest);
    memcpy(a + arp::kOffSha, g.mac, 6);
    wr32(a + arp::kOffSpa, g.nat.config().guest);
    wr32(a + arp::kOffTpa, g.nat.config().gateway);
    g.send_eth(eth::kTypeARP, bcast, a, sizeof a);
    g.pump();

    std::vector<uint8_t> r;
    bool got = g.take(r, [](const std::vector<uint8_t> &f) {
        return f.size() >= eth::kLen + arp::kLen && eth::type(f.data()) == eth::kTypeARP;
    });
    chk_true("gateway ARP answered", got);
    if (!got) return;
    const uint8_t *ar = r.data() + eth::kLen;
    chk("opcode is reply", arp::op(ar), arp::kOpReply);
    chk("sender protocol address is the gateway", arp::spa(ar), g.nat.config().gateway);
    chk_true("reply is unicast to the guest", eth::same(r.data() + eth::kOffDst, g.mac));
    chk_true("sender hardware address is the gateway MAC",
             memcmp(ar + arp::kOffSha, g.nat.config().gw_mac, 6) == 0);

    // The guest's own address must NOT be answered - replying would tell the
    // guest that its own address lives on our MAC and break its routing.
    wr32(a + arp::kOffTpa, g.nat.config().guest);
    g.inbox.clear();
    g.send_eth(eth::kTypeARP, bcast, a, sizeof a);
    g.pump(5);
    chk("no ARP reply for the guest's own address", g.inbox.size(), 0);
}

static void test_dhcp()
{
    printf("\n-- DHCP (RFC 2131) --\n");
    Guest g;
    auto build = [&](uint8_t msgtype) {
        std::vector<uint8_t> d(240, 0);
        d[0] = 1; d[1] = 1; d[2] = 6;
        wr32(d.data() + 4, 0xCAFEF00D);          // xid
        memcpy(d.data() + 28, g.mac, 6);
        wr32(d.data() + 236, 0x63825363);        // magic cookie
        d.push_back(53); d.push_back(1); d.push_back(msgtype);
        d.push_back(255);
        return d;
    };
    auto offer_of = [&](std::vector<uint8_t> &out) {
        return g.take(out, [](const std::vector<uint8_t> &f) { return is_udp_from(f, 67); });
    };
    auto option = [](const uint8_t *p, size_t len, uint8_t want, std::vector<uint8_t> &val) {
        for (size_t i = 240; i + 1 < len;) {
            uint8_t o = p[i];
            if (o == 255) break;
            if (o == 0) { i++; continue; }
            uint8_t ol = p[i + 1];
            if (i + 2 + ol > len) break;
            if (o == want) { val.assign(p + i + 2, p + i + 2 + ol); return true; }
            i += 2 + ol;
        }
        return false;
    };

    // DISCOVER -> OFFER
    auto disc = build(1);
    uint8_t u[1024];
    udp::write(u, 68, 67, 0, 0xFFFFFFFFu, disc.data(), disc.size());
    g.send_ip(ip::kProtoUDP, 0, 0xFFFFFFFFu, u, udp::kLen + disc.size());
    g.pump();

    std::vector<uint8_t> r;
    chk_true("DISCOVER produced a reply", offer_of(r));
    if (r.empty()) return;
    const uint8_t *d = tr_of(r) + udp::kLen;
    size_t dlen = tr_len(r) - udp::kLen;
    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    auto padded = [](const uint8_t *packet, size_t len) {
        if (len < 300 || rd32(packet+236)!=0x63825363u) return false;
        for (size_t i=240; i<len;) {
            const unsigned opt=packet[i++];
            if (!opt) continue;
            if (opt==255) {
                for (; i<len; ++i) if (packet[i]) return false;
                return true;
            }
            if (i==len) return false;
            const unsigned size=packet[i++];
            if (size>len-i) return false;
            i+=size;
        }
        return false;
    };
    chk_true("full BOOTP vendor field and zero padding in OFFER", padded(d,dlen));
    chk_true("reject short BOOTP reply", dlen>=300 && !padded(d,299));
    chk("BOOTREPLY", d[0], 2);
    chk("xid echoed", rd32(d + 4), 0xCAFEF00D);
    chk("yiaddr is the guest address", rd32(d + 16), g.nat.config().guest);
    std::vector<uint8_t> v;
    chk_true("option 53 present", option(d, dlen, 53, v));
    chk("message type is OFFER", v.empty() ? 0 : v[0], 2);
    chk_true("subnet mask option", option(d, dlen, 1, v));
    chk("mask is 255.255.255.0", v.size() == 4 ? rd32(v.data()) : 0, g.nat.config().netmask);
    chk_true("router option", option(d, dlen, 3, v));
    chk("router is the gateway", v.size() == 4 ? rd32(v.data()) : 0, g.nat.config().gateway);
    chk_true("DNS option", option(d, dlen, 6, v));
    chk("DNS is the synthetic resolver", v.size() == 4 ? rd32(v.data()) : 0, g.nat.config().dns);

    // REQUEST -> ACK
    g.inbox.clear();
    auto req = build(3);
    udp::write(u, 68, 67, 0, 0xFFFFFFFFu, req.data(), req.size());
    g.send_ip(ip::kProtoUDP, 0, 0xFFFFFFFFu, u, udp::kLen + req.size());
    g.pump();
    r.clear();
    chk_true("REQUEST produced a reply", offer_of(r));
    if (r.empty()) return;
    d = tr_of(r) + udp::kLen;
    dlen = tr_len(r) - udp::kLen;
    chk_true("full BOOTP vendor field and zero padding in ACK", padded(d,dlen));
    chk_true("option 53 present on ACK", option(d, dlen, 53, v));
    chk("message type is ACK", v.empty() ? 0 : v[0], 5);

    // A RELEASE must not be answered at all.
    g.inbox.clear();
    auto rel = build(7);
    udp::write(u, 68, 67, 0, 0xFFFFFFFFu, rel.data(), rel.size());
    g.send_ip(ip::kProtoUDP, 0, 0xFFFFFFFFu, u, udp::kLen + rel.size());
    g.pump(5);
    chk("RELEASE is not answered", g.inbox.size(), 0);
}

static void test_icmp_local()
{
    printf("\n-- ICMP echo to the gateway (RFC 792) --\n");
    Guest g;
    uint8_t m[icmp::kLen + 8];
    memset(m, 0, sizeof m);
    m[icmp::kOffType] = icmp::kEchoRequest;
    wr16(m + icmp::kOffId, 0x1234);
    wr16(m + icmp::kOffSeq, 7);
    memcpy(m + icmp::kLen, "abcdefgh", 8);
    icmp::finish(m, sizeof m);
    g.send_ip(ip::kProtoICMP, g.nat.config().guest, g.nat.config().gateway, m, sizeof m);
    g.pump();

    std::vector<uint8_t> r;
    bool got = g.take(r, [](const std::vector<uint8_t> &f) {
        return f.size() > eth::kLen && eth::type(f.data()) == eth::kTypeIPv4 &&
               ip::proto(ip_of(f)) == ip::kProtoICMP;
    });
    chk_true("gateway ping answered", got);
    if (!got) return;
    const uint8_t *p = tr_of(r);
    chk("echo reply type", icmp::type(p), icmp::kEchoReply);
    chk("identifier preserved", icmp::id(p), 0x1234);
    chk("sequence preserved", icmp::seq(p), 7);
    chk("ICMP checksum verifies", checksum(p, tr_len(r)), 0);
    chk("payload echoed", memcmp(p + icmp::kLen, "abcdefgh", 8) == 0, 1);
    chk("source is the gateway", ip::src(ip_of(r)), g.nat.config().gateway);
}

static void test_icmp_external()
{
    printf("\n-- ICMP echo through a real host socket --\n");
    // 127.0.0.1 is outside the guest's segment, so this takes the socket path
    // rather than the local answer above - which is the only way to cover the
    // identifier rewrite. Loopback always replies, so this needs no internet.
    Guest g;
    uint8_t m[icmp::kLen + 4];
    memset(m, 0, sizeof m);
    m[icmp::kOffType] = icmp::kEchoRequest;
    wr16(m + icmp::kOffId, 0xBEEF);
    wr16(m + icmp::kOffSeq, 42);
    memcpy(m + icmp::kLen, "ping", 4);
    icmp::finish(m, sizeof m);
    g.send_ip(ip::kProtoICMP, g.nat.config().guest, ipv4(127, 0, 0, 1), m, sizeof m);

    std::vector<uint8_t> r;
    bool got = false;
    for (int i = 0; i < 300 && !got; i++) {
        g.pump(1);
        got = g.take(r, [](const std::vector<uint8_t> &f) {
            return f.size() > eth::kLen && eth::type(f.data()) == eth::kTypeIPv4 &&
                   ip::proto(ip_of(f)) == ip::kProtoICMP;
        });
    }
    chk_true("loopback ping answered", got);
    if (!got) return;
    const uint8_t *p = tr_of(r);
    chk("echo reply type", icmp::type(p), icmp::kEchoReply);
    // The kernel rewrites the identifier on a SOCK_DGRAM ICMP socket, so this
    // only passes if we put the guest's value back.
    chk("guest identifier restored", icmp::id(p), 0xBEEF);
    chk("ICMP checksum verifies after the rewrite", checksum(p, tr_len(r)), 0);
    chk("source is the pinged address", ip::src(ip_of(r)), ipv4(127, 0, 0, 1));
}

// ---------------------------------------------------------------------------
static int make_listener(uint16_t &port)
{
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    int on = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &on, sizeof on);
    sockaddr_in sa{};
    sa.sin_family = AF_INET;
    sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    sa.sin_port = 0;
    bind(fd, (sockaddr *) &sa, sizeof sa);
    listen(fd, 4);
    socklen_t sl = sizeof sa;
    getsockname(fd, (sockaddr *) &sa, &sl);
    port = ntohs(sa.sin_port);
    fcntl(fd, F_SETFL, O_NONBLOCK);
    return fd;
}

static void test_tcp()
{
    printf("\n-- TCP against a real loopback server (RFC 793) --\n");
    uint16_t port = 0;
    int lfd = make_listener(port);
    const uint32_t SRV = ipv4(127, 0, 0, 1);

    Guest g;
    const uint16_t GP = 40000;
    const uint32_t GSEQ = 1000;

    // --- handshake -------------------------------------------------------
    g.send_tcp(SRV, GP, port, GSEQ, 0, tcp::kSYN);

    int conn = -1;
    std::vector<uint8_t> synack;
    for (int i = 0; i < 200 && conn < 0; i++) {
        g.pump(1);
        if (conn < 0) conn = accept(lfd, nullptr, nullptr);
        g.take(synack, [](const std::vector<uint8_t> &f) {
            return is_tcp(f) && (tcp::flags(tr_of(f)) & tcp::kSYN);
        });
        if (conn >= 0 && !synack.empty()) break;
    }
    chk_true("host connection accepted", conn >= 0);
    chk_true("SYN-ACK returned to the guest", !synack.empty());
    if (synack.empty() || conn < 0) { close(lfd); return; }
    fcntl(conn, F_SETFL, O_NONBLOCK);

    const uint8_t *t = tr_of(synack);
    chk("SYN-ACK flags", tcp::flags(t) & (tcp::kSYN | tcp::kACK), tcp::kSYN | tcp::kACK);
    chk("SYN-ACK acknowledges our SYN", tcp::ack(t), GSEQ + 1);
    chk("SYN-ACK source port is the server's", tcp::src_port(t), port);
    uint32_t iss = tcp::seq(t);

    // MSS option must be present, or the guest will use a default that can
    // exceed our 1500-byte MTU and force fragmentation we refuse to do.
    chk("SYN-ACK carries options (MSS)", tcp::data_off(t) > tcp::kMinLen, 1);

    g.send_tcp(SRV, GP, port, GSEQ + 1, iss + 1, tcp::kACK);
    g.pump(5);

    // --- guest -> host ---------------------------------------------------
    const char *req = "GET / HTTP/1.0\r\n\r\n";
    size_t rlen = strlen(req);
    g.send_tcp(SRV, GP, port, GSEQ + 1, iss + 1, tcp::kACK | tcp::kPSH, req, rlen);

    std::string got;
    for (int i = 0; i < 200 && got.size() < rlen; i++) {
        g.pump(1);
        char buf[512];
        ssize_t n = recv(conn, buf, sizeof buf, 0);
        if (n > 0) got.append(buf, (size_t) n);
    }
    chk_true("host received exactly what the guest sent", got == std::string(req, rlen));

    // The NAT must acknowledge the data.
    std::vector<uint8_t> ackf;
    bool acked = g.take(ackf, [&](const std::vector<uint8_t> &f) {
        return is_tcp(f) && tcp::ack(tr_of(f)) == GSEQ + 1 + rlen;
    });
    chk_true("guest data acknowledged", acked);

    // --- host -> guest ---------------------------------------------------
    const char *resp = "HTTP/1.0 200 OK\r\n\r\nhello from the host";
    size_t resplen = strlen(resp);
    ssize_t sent = send(conn, resp, resplen, 0);
    chk_true("server sent a response", sent == (ssize_t) resplen);

    std::string received;
    uint32_t expect_seq = iss + 1;
    for (int i = 0; i < 200 && received.size() < resplen; i++) {
        g.pump(1);
        std::vector<uint8_t> f;
        while (g.take(f, [&](const std::vector<uint8_t> &x) {
                   return is_tcp(x) && tr_len(x) > tcp::data_off(tr_of(x));
               })) {
            const uint8_t *th = tr_of(f);
            size_t doff = tcp::data_off(th), dl = tr_len(f) - doff;
            if (tcp::seq(th) == expect_seq) {
                received.append((const char *) th + doff, dl);
                expect_seq += dl;
                g.send_tcp(SRV, GP, port, GSEQ + 1 + rlen, expect_seq, tcp::kACK);
            }
        }
    }
    chk_true("guest received exactly what the host sent", received == std::string(resp, resplen));

    // Copyright (c) RISC OS Technologies 2026. All rights reserved.
    // An established guest can close the window while a server is sending.
    auto window = [&](uint16_t room) {
        g.send_tcp(SRV,GP,port,GSEQ+1+rlen,expect_seq,tcp::kACK,nullptr,0,room);
        g.pump(4);
    };
    auto take_data = [&]() {
        std::string bytes;
        std::vector<uint8_t> f;
        while (g.take(f, [](const std::vector<uint8_t> &x) {
            return is_tcp(x) && tr_len(x)>tcp::data_off(tr_of(x));
        })) {
            const auto *th=tr_of(f);
            auto off=tcp::data_off(th);
            if (tcp::seq(th)==expect_seq+bytes.size())
                bytes.append((const char *)th+off,tr_len(f)-off);
        }
        return bytes;
    };
    window(0);
    const std::string burst(8192,'Q');
    chk("queue large response",send(conn,burst.data(),burst.size(),0),burst.size());
    g.pump(15);
    chk("zero window pauses data",take_data().size(),0);
    // A stale or future ACK cannot reopen a closed receive window.
    g.send_tcp(SRV,GP,port,GSEQ+1+rlen,expect_seq-1,tcp::kACK,nullptr,0,8192);
    g.send_tcp(SRV,GP,port,GSEQ+1+rlen,expect_seq+1,tcp::kACK,nullptr,0,8192);
    g.pump(5);
    chk("wrong ACK does not release pending data",take_data().size(),0);
    window(317);
    auto first=take_data();
    chk_true("small window carries exact prefix",first==burst.substr(0,317));
    window(317);
    chk("duplicate ACK does not expand window",take_data().size(),0);
    expect_seq+=317;
    window(4096);
    chk_true("receiver accepts next four KiB",take_data()==burst.substr(317,4096));
    expect_seq+=4096;
    window(8192);
    chk_true("resume sends exact remaining tail",take_data()==burst.substr(4413));
    expect_seq+=burst.size()-4413;
    window(8192);

    // --- host closes -> FIN to the guest ---------------------------------
    window(0);
    close(conn);
    std::vector<uint8_t> finf;
    g.pump(12);
    chk_true("FIN waits for window space",!g.take(finf,[](const std::vector<uint8_t> &f){
        return is_tcp(f) && (tcp::flags(tr_of(f)) & tcp::kFIN);
    }));
    window(1);
    bool got_fin = false;
    for (int i = 0; i < 200 && !got_fin; i++) {
        g.pump(1);
        got_fin = g.take(finf, [](const std::vector<uint8_t> &f) {
            return is_tcp(f) && (tcp::flags(tr_of(f)) & tcp::kFIN);
        });
    }
    chk_true("host close produced a FIN", got_fin);
    if (got_fin) chk("FIN follows the last data byte", tcp::seq(tr_of(finf)), expect_seq);

    close(lfd);
}

static void test_tcp_refused()
{
    printf("\n-- TCP to a closed port must RST, not hang --\n");
    // Bind and immediately close, so the port is almost certainly unused.
    uint16_t port = 0;
    int lfd = make_listener(port);
    close(lfd);

    Guest g;
    g.send_tcp(ipv4(127, 0, 0, 1), 40001, port, 5000, 0, tcp::kSYN);

    std::vector<uint8_t> rst;
    bool got = false;
    for (int i = 0; i < 300 && !got; i++) {
        g.pump(1);
        got = g.take(rst, [](const std::vector<uint8_t> &f) {
            return is_tcp(f) && (tcp::flags(tr_of(f)) & tcp::kRST);
        });
    }
    chk_true("connection refused reported as RST", got);
}

static void test_udp_echo()
{
    printf("\n-- UDP round trip against a real loopback server --\n");
    int sfd = socket(AF_INET, SOCK_DGRAM, 0);
    sockaddr_in sa{};
    sa.sin_family = AF_INET;
    sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    bind(sfd, (sockaddr *) &sa, sizeof sa);
    socklen_t sl = sizeof sa;
    getsockname(sfd, (sockaddr *) &sa, &sl);
    uint16_t port = ntohs(sa.sin_port);
    fcntl(sfd, F_SETFL, O_NONBLOCK);

    Guest g;
    const char *msg = "ping-over-udp";
    uint8_t u[512];
    udp::write(u, 40002, port, g.nat.config().guest, ipv4(127, 0, 0, 1),
               (const uint8_t *) msg, strlen(msg));
    g.send_ip(ip::kProtoUDP, g.nat.config().guest, ipv4(127, 0, 0, 1), u,
              udp::kLen + strlen(msg));

    // Receive it on the server and echo back.
    char buf[256];
    sockaddr_in from{};
    socklen_t fl = sizeof from;
    ssize_t n = -1;
    for (int i = 0; i < 200 && n < 0; i++) {
        g.pump(1);
        n = recvfrom(sfd, buf, sizeof buf, 0, (sockaddr *) &from, &fl);
    }
    chk_true("server received the datagram", n == (ssize_t) strlen(msg));
    if (n > 0) {
        sendto(sfd, "pong", 4, 0, (sockaddr *) &from, fl);
        std::vector<uint8_t> r;
        bool got = false;
        for (int i = 0; i < 200 && !got; i++) {
            g.pump(1);
            got = g.take(r, [&](const std::vector<uint8_t> &f) { return is_udp_from(f, port); });
        }
        chk_true("reply delivered to the guest", got);
        if (got) {
            chk("reply payload length", tr_len(r) - udp::kLen, 4);
            chk("reply port targets the guest", udp::dst_port(tr_of(r)), 40002);
        }
    }
    close(sfd);
}

static void test_aun_broadcast_relay()
{
    printf("\n-- AUN/ShareFS broadcast relay --\n");
    Guest g;
    const char payload[] = "sharefs-discovery";
    uint8_t u[256];
    constexpr uint16_t sport = 40003;
    constexpr uint16_t aun_port = 0x8000;
    udp::write(u, sport, aun_port, g.nat.config().guest, 0xFFFFFFFFu,
               (const uint8_t *) payload, sizeof(payload) - 1);
    g.send_ip(ip::kProtoUDP, g.nat.config().guest, 0xFFFFFFFFu, u,
              udp::kLen + sizeof(payload) - 1);
    g.pump(10);
    auto s = g.nat.stats();
    chk_true("AUN broadcast is relayed to active host interfaces", s.broadcast_relays >= 1);
}

static void test_aun_inbound_before_guest_query()
{
    printf("\n-- inbound ShareFS announcement before guest query --\n");
    // A real ShareFS service may already own 32770 on the developer's Mac.
    // Exercise the same relay on an available, supported AUN port instead of
    // making the network regression depend on stopping that host service.
    uint16_t port = 0;
    for (uint16_t candidate : {uint16_t(32770), uint16_t(0x8000), uint16_t(0x8001)}) {
        int probe = socket(AF_INET, SOCK_DGRAM, 0);
        sockaddr_in local{};
        local.sin_family = AF_INET;
        local.sin_port = htons(candidate);
        local.sin_addr.s_addr = htonl(INADDR_ANY);
        bool available = probe >= 0 && bind(probe, (sockaddr *) &local, sizeof local) == 0;
        if (probe >= 0) close(probe);
        if (available) { port = candidate; break; }
    }
    if (!port) {
        chk_true("a supported AUN test port is available", false);
        return;
    }
    Guest g;
    g.nat.start();

    /* Let the worker see one guest frame so it knows the destination MAC for
       the injected reply.  The host packet below deliberately arrives after
       that but without another guest discovery datagram. */
    const char announce[] = "guest-presence";
    uint8_t gu[256];
    udp::write(gu, port, port, g.nat.config().guest, 0xFFFFFFFFu,
               (const uint8_t *) announce, sizeof(announce) - 1);
    g.send_ip(ip::kProtoUDP, g.nat.config().guest, 0xFFFFFFFFu, gu,
              udp::kLen + sizeof(announce) - 1);
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    std::vector<uint8_t> ignored;
    while (g.nat.to_guest(ignored)) { }

    int sfd = socket(AF_INET, SOCK_DGRAM, 0);
    sockaddr_in to{};
    to.sin_family = AF_INET;
    to.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    to.sin_port = htons(port);
    const char host_announce[] = "host-announcement";
    sendto(sfd, host_announce, sizeof(host_announce) - 1, 0,
           (sockaddr *) &to, sizeof to);
    close(sfd);

    std::vector<uint8_t> r;
    bool got = false;
    for (int i = 0; i < 100 && !got; i++) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        got = g.nat.to_guest(r);
    }
    g.nat.stop();
    chk_true("pre-bound listener delivers host announcement", got);
    if (got) {
        chk("announcement destination port", udp::dst_port(tr_of(r)), port);
        chk("announcement payload length", tr_len(r) - udp::kLen,
            sizeof(host_announce) - 1);
    }
}

static void test_malformed()
{
    printf("\n-- malformed input must be dropped, never acted on --\n");
    Guest g;
    // Truncated IP header, bad version, bad checksum, and a fragment: each must
    // produce no output at all.
    uint8_t junk[40];
    memset(junk, 0, sizeof junk);
    g.send_eth(eth::kTypeIPv4, g.nat.config().gw_mac, junk, 10);
    g.pump(3);
    chk("truncated IP produces nothing", g.inbox.size(), 0);

    uint8_t hdr[ip::kMinLen + 8];
    ip::write(hdr, ip::kProtoUDP, g.nat.config().guest, ipv4(8, 8, 8, 8), 8);
    hdr[ip::kOffVerIhl] = 0x65;                  // version 6 in an IPv4 frame
    g.send_eth(eth::kTypeIPv4, g.nat.config().gw_mac, hdr, sizeof hdr);
    g.pump(3);
    chk("bad version produces nothing", g.inbox.size(), 0);

    ip::write(hdr, ip::kProtoUDP, g.nat.config().guest, ipv4(8, 8, 8, 8), 8);
    hdr[ip::kOffSum] ^= 0xFF;                    // corrupt the checksum
    g.send_eth(eth::kTypeIPv4, g.nat.config().gw_mac, hdr, sizeof hdr);
    g.pump(3);
    chk("bad IP checksum produces nothing", g.inbox.size(), 0);

    ip::write(hdr, ip::kProtoUDP, g.nat.config().guest, ipv4(8, 8, 8, 8), 8);
    wr16(hdr + ip::kOffFlagsFrag, 0x2000);       // More Fragments
    wr16(hdr + ip::kOffSum, 0);
    wr16(hdr + ip::kOffSum, checksum(hdr, ip::kMinLen));
    g.send_eth(eth::kTypeIPv4, g.nat.config().gw_mac, hdr, sizeof hdr);
    g.pump(3);
    chk("fragment produces nothing", g.inbox.size(), 0);
}

int main(int argc, char **argv)
{
    if (argc==2 && !strcmp(argv[1],"--tcp-only")) {
        test_tcp();
        test_tcp_refused();
        printf("TCP checks %d/%d passed\n",checks-fails,checks);
        return fails ? 1 : 0;
    }
    printf("test_nat: user-mode network stack\n");
    test_checksum();
    test_arp();
    test_dhcp();
    test_icmp_local();
    test_icmp_external();
    test_tcp();
    test_tcp_refused();
    test_udp_echo();
    test_aun_broadcast_relay();
    test_aun_inbound_before_guest_query();
    test_malformed();
    printf("\ntest_nat: %d/%d passed%s\n", checks - fails, checks, fails ? "  <<< FAIL" : "");
    return fails ? 1 : 0;
}
