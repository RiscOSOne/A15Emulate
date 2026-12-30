// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// Closed source - not for redistribution.
//
// Live end-to-end check of the user-mode NAT: DHCP, then a real DNS lookup
// through the synthetic resolver, then a real HTTP fetch over TCP to whatever
// that lookup returned.
//
// This is NOT part of the build gate - it needs working internet, so a failure
// here can mean the network is down rather than that the code is wrong. It is
// the test that answers "is the guest actually on the internet", which is the
// only question that ultimately matters, so build.sh runs it only when
// CoreV5TE_NET_LIVE=1 is set.

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "../../Source/net/nat.h"
#include "../../Source/net/netpkt.h"

using namespace corev5te::net;

static int fails = 0, checks = 0;
static void chk(const char *name, bool ok, const std::string &detail = "")
{
    checks++;
    if (ok) printf("  ok   %-46s %s\n", name, detail.c_str());
    else { fails++; printf("  FAIL %-46s %s\n", name, detail.c_str()); }
}

struct Guest {
    Nat nat;
    uint8_t mac[6] = {0x02, 0x11, 0x22, 0x33, 0x44, 0x55};
    std::vector<std::vector<uint8_t>> inbox;

    void pump(int rounds = 1, int ms = 5)
    {
        for (int i = 0; i < rounds; i++) {
            nat.service(ms);
            std::vector<uint8_t> f;
            while (nat.to_guest(f)) inbox.push_back(f);
        }
    }
    template <typename F> bool take(std::vector<uint8_t> &out, F pred)
    {
        for (size_t i = 0; i < inbox.size(); i++)
            if (pred(inbox[i])) { out = inbox[i]; inbox.erase(inbox.begin() + (long) i); return true; }
        return false;
    }
    template <typename F> bool wait_for(std::vector<uint8_t> &out, F pred, int rounds = 600)
    {
        for (int i = 0; i < rounds; i++) { pump(); if (take(out, pred)) return true; }
        return false;
    }
    void send_ip(uint8_t proto, uint32_t src, uint32_t dst, const uint8_t *tr, size_t tlen)
    {
        std::vector<uint8_t> f(eth::kLen + ip::kMinLen + tlen);
        size_t o = eth::write(f.data(), nat.config().gw_mac, mac, eth::kTypeIPv4);
        ip::write(f.data() + o, proto, src, dst, tlen, 1);
        memcpy(f.data() + o + ip::kMinLen, tr, tlen);
        nat.from_guest(f.data(), f.size());
    }
    void send_tcp(uint32_t dst, uint16_t sp, uint16_t dp, uint32_t seq, uint32_t ack,
                  uint8_t flags, const void *d = nullptr, size_t dl = 0)
    {
        uint8_t t[2048];
        size_t tlen = tcp::write(t, sp, dp, seq, ack, flags, 65535, nat.config().guest, dst,
                                 (const uint8_t *) d, dl);
        send_ip(ip::kProtoTCP, nat.config().guest, dst, t, tlen);
    }
};

static const uint8_t *ip_of(const std::vector<uint8_t> &f) { return f.data() + eth::kLen; }
static const uint8_t *tr_of(const std::vector<uint8_t> &f) { return ip_of(f) + ip::ihl(ip_of(f)); }
static size_t tr_len(const std::vector<uint8_t> &f)
{
    return ip::total_len(ip_of(f)) - ip::ihl(ip_of(f));
}

// Build a DNS query for an A record (RFC 1035 s4.1).
static std::vector<uint8_t> dns_query(const char *host, uint16_t id)
{
    std::vector<uint8_t> q(12, 0);
    wr16(q.data(), id);
    wr16(q.data() + 2, 0x0100);          // standard query, recursion desired
    wr16(q.data() + 4, 1);               // one question
    std::string h(host);
    size_t start = 0;
    while (start <= h.size()) {
        size_t dot = h.find('.', start);
        if (dot == std::string::npos) dot = h.size();
        q.push_back((uint8_t) (dot - start));
        for (size_t i = start; i < dot; i++) q.push_back((uint8_t) h[i]);
        if (dot == h.size()) break;
        start = dot + 1;
    }
    q.push_back(0);                      // root label
    q.push_back(0); q.push_back(1);      // QTYPE  = A
    q.push_back(0); q.push_back(1);      // QCLASS = IN
    return q;
}

// Pull the first A record out of a response (RFC 1035 s4.1.3).
static bool dns_first_a(const uint8_t *p, size_t len, uint32_t &addr)
{
    if (len < 12) return false;
    unsigned qd = rd16(p + 4), an = rd16(p + 6);
    size_t i = 12;
    auto skip_name = [&](size_t pos) {
        while (pos < len) {
            uint8_t l = p[pos];
            if (l == 0) return pos + 1;
            if ((l & 0xC0) == 0xC0) return pos + 2;   // compression pointer
            pos += 1 + l;
        }
        return len;
    };
    for (unsigned k = 0; k < qd; k++) { i = skip_name(i); i += 4; }
    for (unsigned k = 0; k < an && i + 10 <= len; k++) {
        i = skip_name(i);
        if (i + 10 > len) break;
        uint16_t type = rd16(p + i);
        uint16_t rdlen = rd16(p + i + 8);
        i += 10;
        if (type == 1 && rdlen == 4 && i + 4 <= len) { addr = rd32(p + i); return true; }
        i += rdlen;
    }
    return false;
}

int main()
{
    printf("test_nat_live: real DNS and HTTP through the NAT\n");
    Guest g;
    const uint32_t GUEST = g.nat.config().guest;

    // ---- DHCP ------------------------------------------------------------
    {
        std::vector<uint8_t> d(240, 0);
        d[0] = 1; d[1] = 1; d[2] = 6;
        wr32(d.data() + 4, 0x12345678);
        memcpy(d.data() + 28, g.mac, 6);
        wr32(d.data() + 236, 0x63825363);
        d.push_back(53); d.push_back(1); d.push_back(3);   // REQUEST
        d.push_back(255);
        std::vector<uint8_t> u(udp::kLen + d.size());
        udp::write(u.data(), 68, 67, 0, 0xFFFFFFFFu, d.data(), d.size());
        g.send_ip(ip::kProtoUDP, 0, 0xFFFFFFFFu, u.data(), u.size());

        std::vector<uint8_t> r;
        bool got = g.wait_for(r, [](const std::vector<uint8_t> &f) {
            return f.size() > eth::kLen && eth::type(f.data()) == eth::kTypeIPv4 &&
                   ip::proto(ip_of(f)) == ip::kProtoUDP && udp::dst_port(tr_of(f)) == 68;
        }, 100);
        uint32_t offered = got ? rd32(tr_of(r) + udp::kLen + 16) : 0;
        chk("DHCP lease obtained", got && offered == GUEST, ip_to_string(offered));
    }

    // ---- DNS through the synthetic resolver -------------------------------
    const char *host = "example.com";
    uint32_t addr = 0;
    {
        auto q = dns_query(host, 0xABCD);
        std::vector<uint8_t> u(udp::kLen + q.size());
        udp::write(u.data(), 51000, 53, GUEST, g.nat.config().dns, q.data(), q.size());
        g.send_ip(ip::kProtoUDP, GUEST, g.nat.config().dns, u.data(), u.size());

        std::vector<uint8_t> r;
        bool got = g.wait_for(r, [&](const std::vector<uint8_t> &f) {
            return f.size() > eth::kLen && eth::type(f.data()) == eth::kTypeIPv4 &&
                   ip::proto(ip_of(f)) == ip::kProtoUDP && udp::dst_port(tr_of(f)) == 51000;
        });
        bool parsed = false;
        if (got) {
            // The reply must appear to come FROM the synthetic resolver, or a
            // real client would discard it as off-path.
            chk("DNS reply source is the synthetic resolver",
                ip::src(ip_of(r)) == g.nat.config().dns, ip_to_string(ip::src(ip_of(r))));
            parsed = dns_first_a(tr_of(r) + udp::kLen, tr_len(r) - udp::kLen, addr);
        }
        chk("DNS resolved a real name", got && parsed, ip_to_string(addr));
    }
    if (!addr) {
        printf("\ntest_nat_live: %d/%d passed  <<< FAIL (no DNS, cannot continue)\n",
               checks - fails, checks);
        return 1;
    }

    // ---- HTTP over TCP to the resolved address ----------------------------
    {
        const uint16_t GP = 51001;
        const uint32_t GSEQ = 7000;
        g.send_tcp(addr, GP, 80, GSEQ, 0, tcp::kSYN);

        std::vector<uint8_t> sa;
        bool got = g.wait_for(sa, [](const std::vector<uint8_t> &f) {
            return ip::proto(ip_of(f)) == ip::kProtoTCP && (tcp::flags(tr_of(f)) & tcp::kSYN);
        });
        chk("TCP connected to a real server", got, ip_to_string(addr) + ":80");
        if (!got) { printf("\ntest_nat_live: FAIL\n"); return 1; }

        uint32_t iss = tcp::seq(tr_of(sa));
        g.send_tcp(addr, GP, 80, GSEQ + 1, iss + 1, tcp::kACK);

        std::string req = "GET / HTTP/1.0\r\nHost: ";
        req += host;
        req += "\r\nConnection: close\r\n\r\n";
        g.send_tcp(addr, GP, 80, GSEQ + 1, iss + 1, tcp::kACK | tcp::kPSH, req.data(), req.size());

        std::string body;
        uint32_t expect = iss + 1;
        bool fin = false;
        for (int i = 0; i < 2000 && !fin; i++) {
            g.pump();
            std::vector<uint8_t> f;
            while (g.take(f, [](const std::vector<uint8_t> &x) {
                       return x.size() > eth::kLen && eth::type(x.data()) == eth::kTypeIPv4 &&
                              ip::proto(ip_of(x)) == ip::kProtoTCP;
                   })) {
                const uint8_t *th = tr_of(f);
                size_t doff = tcp::data_off(th), dl = tr_len(f) - doff;
                if (dl && tcp::seq(th) == expect) {
                    body.append((const char *) th + doff, dl);
                    expect += dl;
                    g.send_tcp(addr, GP, 80, GSEQ + 1 + req.size(), expect, tcp::kACK);
                }
                if (tcp::flags(th) & tcp::kFIN) fin = true;
            }
        }
        chk("HTTP response received", body.rfind("HTTP/1.", 0) == 0,
            body.substr(0, body.find('\r')));
        chk("response has a body", body.size() > 200,
            std::to_string(body.size()) + " bytes");
        chk("server closed cleanly (FIN seen)", fin);
    }

    auto s = g.nat.stats();
    printf("\n  stats: %llu frames from guest, %llu to guest, %llu TCP opened, %llu dropped\n",
           (unsigned long long) s.from_guest_frames, (unsigned long long) s.to_guest_frames,
           (unsigned long long) s.tcp_opened, (unsigned long long) s.dropped);
    printf("\ntest_nat_live: %d/%d passed%s\n", checks - fails, checks, fails ? "  <<< FAIL" : "");
    return fails ? 1 : 0;
}
