// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// Closed source - not for redistribution.
//
// Packet field access and checksums for the CoreV5TE user-mode network.
//
// Everything here is written from the RFCs, which are cited per field so the
// layout can be checked against the primary source rather than against another
// implementation:
//
//   RFC  826  ARP packet format
//   RFC  791  IPv4 header
//   RFC  792  ICMP
//   RFC  768  UDP
//   RFC  793  TCP
//   RFC 1071  the ones-complement checksum
//   RFC 2131  DHCP
//
// Deliberately no packed structs. Frames arrive in a byte buffer at whatever
// alignment the ring gave us, and a struct overlay on an unaligned address is
// undefined behaviour in C++ - it happens to work on ARM64 for byte members but
// not for the 16- and 32-bit fields, which are exactly the ones that matter.
// Explicit big-endian accessors are also self-documenting about wire order,
// which is the single easiest thing to get wrong in this file.

#pragma once
#include <cstdint>
#include <cstddef>
#include <cstring>

namespace corev5te::net {

// ---- wire byte order (network order = big endian, RFC 791 s3.1) ------------
// These take a byte pointer, never a typed pointer, so alignment is a non-issue
// and the caller cannot accidentally get host order.
inline uint16_t rd16(const uint8_t *p) { return (uint16_t) ((p[0] << 8) | p[1]); }
inline uint32_t rd32(const uint8_t *p)
{
    return ((uint32_t) p[0] << 24) | ((uint32_t) p[1] << 16) |
           ((uint32_t) p[2] << 8)  |  (uint32_t) p[3];
}
inline void wr16(uint8_t *p, uint16_t v) { p[0] = (uint8_t) (v >> 8); p[1] = (uint8_t) v; }
inline void wr32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t) (v >> 24); p[1] = (uint8_t) (v >> 16);
    p[2] = (uint8_t) (v >> 8);  p[3] = (uint8_t) v;
}

// ---- Ethernet II (DIX) ----------------------------------------------------
namespace eth {
constexpr size_t kLen      = 14;      // dst[6] src[6] type[2]
constexpr size_t kAddrLen  = 6;
constexpr size_t kMinFrame = 60;      // 64 less the 4-byte FCS we never carry
constexpr size_t kMaxFrame = 1514;    // 1500 MTU + header, no VLAN, no jumbo
constexpr size_t kOffDst   = 0, kOffSrc = 6, kOffType = 12;

constexpr uint16_t kTypeIPv4 = 0x0800;
constexpr uint16_t kTypeARP  = 0x0806;
constexpr uint16_t kTypeIPv6 = 0x86DD;

inline uint16_t type(const uint8_t *f) { return rd16(f + kOffType); }
inline bool is_broadcast(const uint8_t *mac)
{
    return mac[0] == 0xFF && mac[1] == 0xFF && mac[2] == 0xFF &&
           mac[3] == 0xFF && mac[4] == 0xFF && mac[5] == 0xFF;
}
inline bool is_multicast(const uint8_t *mac) { return (mac[0] & 1) != 0; }
inline bool same(const uint8_t *a, const uint8_t *b) { return std::memcmp(a, b, kAddrLen) == 0; }

// Write the 14-byte header and return the payload offset, so callers read as
// "cursor = eth::write(...)" rather than juggling a magic 14.
inline size_t write(uint8_t *f, const uint8_t *dst, const uint8_t *src, uint16_t type)
{
    std::memcpy(f + kOffDst, dst, kAddrLen);
    std::memcpy(f + kOffSrc, src, kAddrLen);
    wr16(f + kOffType, type);
    return kLen;
}
} // namespace eth

// ---- the ones-complement checksum (RFC 1071 s4.1) -------------------------
// Returned already complemented, i.e. ready to store in the header field.
//
// The accumulator is 32-bit and folded at the end rather than after every add:
// folding as you go is where the classic "works until a packet has a particular
// byte pattern" bug lives, because a carry out of the fold is then dropped.
// Fold a 32-bit accumulator to 16 bits, adding carries back in until none
// remain (two folds always suffice for any sum a packet can produce).
inline uint16_t checksum_fold(uint32_t sum)
{
    while (sum >> 16) sum = (sum & 0xFFFF) + (sum >> 16);
    return (uint16_t) ~sum;
}

// Raw accumulation, no folding, so callers can chain a pseudo-header and a
// payload into one sum.
inline uint32_t checksum_add(const uint8_t *p, size_t len, uint32_t sum = 0)
{
    for (; len >= 2; len -= 2, p += 2) sum += rd16(p);
    if (len) sum += (uint32_t) p[0] << 8;
    return sum;
}

inline uint16_t checksum(const uint8_t *p, size_t len) { return checksum_fold(checksum_add(p, len)); }

// ---- ARP (RFC 826) --------------------------------------------------------
namespace arp {
constexpr size_t kLen = 28;           // for IPv4-over-Ethernet
constexpr size_t kOffHtype = 0, kOffPtype = 2, kOffHlen = 4, kOffPlen = 5, kOffOp = 6;
constexpr size_t kOffSha = 8, kOffSpa = 14, kOffTha = 18, kOffTpa = 24;

constexpr uint16_t kHtypeEthernet = 1;
constexpr uint16_t kOpRequest = 1, kOpReply = 2;

// A well-formed IPv4-over-Ethernet ARP packet, and nothing else. Anything with
// different address lengths is not something this stack can answer, and letting
// it through would mean reading Spa/Tpa at the wrong offsets.
inline bool valid_ipv4(const uint8_t *a, size_t len)
{
    return len >= kLen && rd16(a + kOffHtype) == kHtypeEthernet &&
           rd16(a + kOffPtype) == eth::kTypeIPv4 &&
           a[kOffHlen] == eth::kAddrLen && a[kOffPlen] == 4;
}
inline uint16_t op(const uint8_t *a)  { return rd16(a + kOffOp); }
inline uint32_t spa(const uint8_t *a) { return rd32(a + kOffSpa); }
inline uint32_t tpa(const uint8_t *a) { return rd32(a + kOffTpa); }
} // namespace arp

// ---- IPv4 (RFC 791 s3.1) --------------------------------------------------
namespace ip {
constexpr size_t kMinLen = 20;
constexpr size_t kOffVerIhl = 0, kOffTos = 1, kOffTotal = 2, kOffId = 4,
                 kOffFlagsFrag = 6, kOffTtl = 8, kOffProto = 9, kOffSum = 10,
                 kOffSrc = 12, kOffDst = 16;

constexpr uint8_t kProtoICMP = 1, kProtoTCP = 6, kProtoUDP = 17;
constexpr uint16_t kFlagMF = 0x2000, kFragMask = 0x1FFF;

inline unsigned version(const uint8_t *h) { return h[kOffVerIhl] >> 4; }
inline size_t   ihl(const uint8_t *h)     { return (size_t) (h[kOffVerIhl] & 0x0F) * 4; }
inline uint16_t total_len(const uint8_t *h) { return rd16(h + kOffTotal); }
inline uint8_t  proto(const uint8_t *h)   { return h[kOffProto]; }
inline uint32_t src(const uint8_t *h)     { return rd32(h + kOffSrc); }
inline uint32_t dst(const uint8_t *h)     { return rd32(h + kOffDst); }
inline bool     fragmented(const uint8_t *h)
{
    uint16_t ff = rd16(h + kOffFlagsFrag);
    return (ff & kFlagMF) || (ff & kFragMask);
}

// Structurally sound, header checksum correct, and not a fragment.
//
// Fragments are rejected rather than reassembled: this NAT translates transport
// ports, which only exist in the FIRST fragment, so forwarding a later fragment
// is impossible and forwarding only the first would silently corrupt the
// stream. The guest path MTU is ours to choose, so we simply never create a
// situation that needs fragmentation.
inline bool valid(const uint8_t *h, size_t len)
{
    if (len < kMinLen || version(h) != 4) return false;
    size_t hl = ihl(h);
    if (hl < kMinLen || hl > len) return false;
    size_t tot = total_len(h);
    if (tot < hl || tot > len) return false;
    return checksum(h, hl) == 0;
}

// Write a header with the checksum filled in. `payload_len` excludes the header.
inline void write(uint8_t *h, uint8_t protocol, uint32_t s, uint32_t d,
                  size_t payload_len, uint16_t id = 0, uint8_t ttl = 64)
{
    std::memset(h, 0, kMinLen);
    h[kOffVerIhl] = 0x45;                                  // IPv4, 5 words
    wr16(h + kOffTotal, (uint16_t) (kMinLen + payload_len));
    wr16(h + kOffId, id);
    wr16(h + kOffFlagsFrag, 0x4000);                       // Don't Fragment
    h[kOffTtl] = ttl;
    h[kOffProto] = protocol;
    wr32(h + kOffSrc, s);
    wr32(h + kOffDst, d);
    wr16(h + kOffSum, 0);
    wr16(h + kOffSum, checksum(h, kMinLen));
}

// The TCP/UDP pseudo-header sum (RFC 793 s3.1): src, dst, zero, protocol,
// transport length. Returned unfolded so the payload can be chained onto it.
inline uint32_t pseudo_sum(uint32_t s, uint32_t d, uint8_t protocol, size_t transport_len)
{
    uint32_t sum = 0;
    sum += (s >> 16) + (s & 0xFFFF);
    sum += (d >> 16) + (d & 0xFFFF);
    sum += protocol;
    sum += (uint32_t) transport_len;
    return sum;
}
} // namespace ip

// ---- UDP (RFC 768) --------------------------------------------------------
namespace udp {
constexpr size_t kLen = 8;
constexpr size_t kOffSrc = 0, kOffDst = 2, kOffLen = 4, kOffSum = 6;

inline uint16_t src_port(const uint8_t *u) { return rd16(u + kOffSrc); }
inline uint16_t dst_port(const uint8_t *u) { return rd16(u + kOffDst); }

// Header plus checksum over the pseudo-header and the whole datagram.
inline void write(uint8_t *u, uint16_t sp, uint16_t dp, uint32_t saddr, uint32_t daddr,
                  const uint8_t *payload, size_t plen)
{
    wr16(u + kOffSrc, sp);
    wr16(u + kOffDst, dp);
    wr16(u + kOffLen, (uint16_t) (kLen + plen));
    wr16(u + kOffSum, 0);
    if (payload && plen) std::memcpy(u + kLen, payload, plen);

    uint32_t sum = ip::pseudo_sum(saddr, daddr, ip::kProtoUDP, kLen + plen);
    sum = checksum_add(u, kLen + plen, sum);
    uint16_t c = checksum_fold(sum);
    // RFC 768: a computed zero is transmitted as all ones, because zero is the
    // reserved "no checksum" value and would disable verification.
    wr16(u + kOffSum, c ? c : 0xFFFF);
}
} // namespace udp

// ---- TCP (RFC 793 s3.1) ---------------------------------------------------
namespace tcp {
constexpr size_t kMinLen = 20;
constexpr size_t kOffSrc = 0, kOffDst = 2, kOffSeq = 4, kOffAck = 8,
                 kOffOffFlags = 12, kOffWin = 14, kOffSum = 16, kOffUrg = 18;

constexpr uint8_t kFIN = 0x01, kSYN = 0x02, kRST = 0x04,
                  kPSH = 0x08, kACK = 0x10, kURG = 0x20;

inline uint16_t src_port(const uint8_t *t) { return rd16(t + kOffSrc); }
inline uint16_t dst_port(const uint8_t *t) { return rd16(t + kOffDst); }
inline uint32_t seq(const uint8_t *t)      { return rd32(t + kOffSeq); }
inline uint32_t ack(const uint8_t *t)      { return rd32(t + kOffAck); }
inline size_t   data_off(const uint8_t *t) { return (size_t) (t[kOffOffFlags] >> 4) * 4; }
inline uint8_t  flags(const uint8_t *t)    { return t[kOffOffFlags + 1]; }
inline uint16_t window(const uint8_t *t)   { return rd16(t + kOffWin); }

// Serial-number comparison (RFC 1982): sequence space wraps, so ordering must
// be done on the SIGNED difference. Plain `a < b` breaks exactly once per 4 GB
// transferred, which is the kind of bug that only shows up under load.
inline bool seq_lt(uint32_t a, uint32_t b) { return (int32_t) (a - b) < 0; }
inline bool seq_le(uint32_t a, uint32_t b) { return (int32_t) (a - b) <= 0; }
inline bool seq_gt(uint32_t a, uint32_t b) { return (int32_t) (a - b) > 0; }
inline bool seq_ge(uint32_t a, uint32_t b) { return (int32_t) (a - b) >= 0; }

// Header (+ optional MSS option) and payload, with the checksum computed.
// Returns the total transport length.
inline size_t write(uint8_t *t, uint16_t sp, uint16_t dp, uint32_t s, uint32_t a,
                    uint8_t fl, uint16_t win, uint32_t saddr, uint32_t daddr,
                    const uint8_t *payload, size_t plen, uint16_t mss = 0)
{
    size_t hlen = kMinLen;
    std::memset(t, 0, kMinLen);
    wr16(t + kOffSrc, sp);
    wr16(t + kOffDst, dp);
    wr32(t + kOffSeq, s);
    wr32(t + kOffAck, a);
    t[kOffOffFlags + 1] = fl;
    wr16(t + kOffWin, win);
    wr16(t + kOffUrg, 0);

    if (mss) {                                   // RFC 793 s3.1: kind 2, len 4
        t[hlen + 0] = 2; t[hlen + 1] = 4;
        wr16(t + hlen + 2, mss);
        hlen += 4;
    }
    t[kOffOffFlags] = (uint8_t) ((hlen / 4) << 4);

    if (payload && plen) std::memcpy(t + hlen, payload, plen);
    wr16(t + kOffSum, 0);
    uint32_t sum = ip::pseudo_sum(saddr, daddr, ip::kProtoTCP, hlen + plen);
    sum = checksum_add(t, hlen + plen, sum);
    wr16(t + kOffSum, checksum_fold(sum));
    return hlen + plen;
}
} // namespace tcp

// ---- ICMP (RFC 792) -------------------------------------------------------
namespace icmp {
constexpr size_t kLen = 8;
constexpr size_t kOffType = 0, kOffCode = 1, kOffSum = 2, kOffId = 4, kOffSeq = 6;

constexpr uint8_t kEchoReply = 0, kDestUnreach = 3, kEchoRequest = 8, kTimeExceeded = 11;
constexpr uint8_t kUnreachPort = 3;

inline uint8_t  type(const uint8_t *p) { return p[kOffType]; }
inline uint16_t id(const uint8_t *p)   { return rd16(p + kOffId); }
inline uint16_t seq(const uint8_t *p)  { return rd16(p + kOffSeq); }

// ICMP has no pseudo-header (RFC 792): the checksum covers the message only.
inline void finish(uint8_t *p, size_t len)
{
    wr16(p + kOffSum, 0);
    wr16(p + kOffSum, checksum(p, len));
}
} // namespace icmp

} // namespace corev5te::net
