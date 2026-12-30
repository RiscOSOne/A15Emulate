// SPDX-License-Identifier: CDDL-1.0
// Copyright (c) 2026 Martin Eastwood
// Part of IyonixVM. See LICENSE and PROVENANCE.md for provenance rules.
#include "bridge.h"

#include <cerrno>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>

#if defined(__APPLE__)
#include <arpa/inet.h>
#include <fcntl.h>
#include <ifaddrs.h>
#include <net/bpf.h>
#include <net/if.h>
#include <net/if_media.h>
#include <netinet/in.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

namespace corev5te::net {

static void trace_frame(const char *dir, uint64_t n, const uint8_t *f, size_t len)
{
    if (!std::getenv("IYONIXVM_NETTRACE") || n > 16 || len < 14) return;
    unsigned type = ((unsigned) f[12] << 8) | f[13];
    if (type == 0x0800 && len >= 34) {
        size_t ihl = (f[14] & 0x0f) * 4;
        if (ihl >= 20 && len >= 14 + ihl + 4 && f[23] == 17) {
            size_t u = 14 + ihl;
            unsigned sp = ((unsigned) f[u] << 8) | f[u + 1];
            unsigned dp = ((unsigned) f[u + 2] << 8) | f[u + 3];
            if (n <= 16 || sp == 32770 || dp == 32770) {
                auto ipstr = [](const uint8_t *p, char *out) {
                    std::snprintf(out, 16, "%u.%u.%u.%u", p[0], p[1], p[2], p[3]);
                };
                char src[16], dst[16];
                ipstr(f + 26, src); ipstr(f + 30, dst);
                std::fprintf(stderr, "EtherV7: %s frame %llu IPv4 %s:%u -> %s:%u len=%zu\n",
                             dir, (unsigned long long) n, src, sp, dst, dp, len);
            }
            return;
        }
    }
    std::fprintf(stderr, "EtherV7: %s frame %llu type %04x\n",
                 dir, (unsigned long long) n, type);
}

#if defined(__APPLE__)
static constexpr size_t kEthernetHeader = 14;
static constexpr size_t kFrameMax = 1536;

static bool interface_is_wifi(const char *name)
{
    if (!name || !*name) return false;
    int s = ::socket(AF_INET, SOCK_DGRAM, 0);
    if (s < 0) return false;
    ifmediareq ifmr{};
    std::snprintf(ifmr.ifm_name, sizeof ifmr.ifm_name, "%s", name);
    bool wifi = false;
    if (::ioctl(s, SIOCGIFMEDIA, &ifmr) == 0) {
        wifi = IFM_TYPE(ifmr.ifm_current) == IFM_IEEE80211 ||
               IFM_TYPE(ifmr.ifm_active) == IFM_IEEE80211;
    }
    ::close(s);
    return wifi;
}

// The kernel reports the true BPF header length (18 on macOS), while
// sizeof(bpf_hdr) includes tail padding and is 20. Rejecting anything shorter
// than sizeof therefore rejects every valid record.
static constexpr size_t kBpfHeaderMin =
    offsetof(struct bpf_hdr, bh_hdrlen) + sizeof(u_short);

static std::string choose_interface()
{
    const char *forced = std::getenv("IYONIXVM_BRIDGE_IFACE");
    if (forced && *forced) {
        if (if_nametoindex(forced) != 0) return forced;
        std::fprintf(stderr, "EtherV7: bridge interface %s does not exist\n", forced);
        return {};
    }

    ifaddrs *all = nullptr;
    if (getifaddrs(&all) != 0) {
        std::fprintf(stderr, "EtherV7: getifaddrs failed: %s\n", std::strerror(errno));
        return {};
    }

    std::string result;
    for (ifaddrs *p = all; p; p = p->ifa_next) {
        if (!p->ifa_name || !p->ifa_addr || p->ifa_addr->sa_family != AF_INET) continue;
        unsigned f = p->ifa_flags;
        if ((f & (IFF_UP | IFF_RUNNING)) != (IFF_UP | IFF_RUNNING) ||
            (f & (IFF_LOOPBACK | IFF_POINTOPOINT)) || !(f & IFF_BROADCAST)) continue;

        const auto *sin = reinterpret_cast<const sockaddr_in *>(p->ifa_addr);
        uint32_t addr = ntohl(sin->sin_addr.s_addr);
        if ((addr & 0xff000000u) == 0x7f000000u ||
            (addr & 0xffffff00u) == 0x0a0a0a00u) continue;

        // An 802.11 station may only transmit its associated MAC. Auto-bridge
        // must not pick Wi-Fi: the access point silently drops the guest's
        // frames and the guest never gets a lease. NAT is the supported path.
        if (interface_is_wifi(p->ifa_name)) continue;

        result = p->ifa_name;
        break;
    }
    freeifaddrs(all);
    return result;
}

static bool install_filter(int fd, const uint8_t guest_mac[6])
{
    uint32_t hi4 = ((uint32_t) guest_mac[0] << 24) |
                   ((uint32_t) guest_mac[1] << 16) |
                   ((uint32_t) guest_mac[2] << 8)  |
                   (uint32_t) guest_mac[3];
    uint32_t lo2 = ((uint32_t) guest_mac[4] << 8) |
                   (uint32_t) guest_mac[5];

    // Accept broadcast/multicast (the low bit of destination octet zero is
    // set) and unicast to the guest. Everything else is rejected in the
    // kernel, before promiscuous LAN traffic is copied into the emulator.
    bpf_insn insns[] = {
        BPF_STMT(BPF_LD  | BPF_B | BPF_ABS, 0),
        BPF_JUMP(BPF_JMP | BPF_JSET | BPF_K, 1, 4, 0),
        BPF_STMT(BPF_LD  | BPF_W | BPF_ABS, 0),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, hi4, 0, 3),
        BPF_STMT(BPF_LD  | BPF_H | BPF_ABS, 4),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, lo2, 0, 1),
        BPF_STMT(BPF_RET | BPF_K, (u_int) -1),
        BPF_STMT(BPF_RET | BPF_K, 0),
    };
    bpf_program prog{};
    prog.bf_len = (u_int) (sizeof(insns) / sizeof(insns[0]));
    prog.bf_insns = insns;

    if (ioctl(fd, BIOCSETF, &prog) != 0) {
        std::fprintf(stderr, "EtherV7: BIOCSETF failed: %s\n", std::strerror(errno));
        return false;
    }
    return true;
}
#endif

Bridge::Bridge() = default;

Bridge::~Bridge() { stop(); }

bool Bridge::start(const uint8_t guest_mac[6])
{
    if (active()) return true;
#if !defined(__APPLE__)
    (void) guest_mac;
    return false;
#else
    if (!guest_mac) return false;
    iface_ = choose_interface();
    if (iface_.empty()) {
        std::fprintf(stderr, "EtherV7: no interface available for Ethernet bridging\n");
        return false;
    }

    char path[64];
    for (int n = 0; n < 256; ++n) {
        std::snprintf(path, sizeof path, "/dev/bpf%d", n);
        fd_ = ::open(path, O_RDWR);
        if (fd_ >= 0) break;
        if (errno == EACCES) {
            std::fprintf(stderr,
                         "EtherV7: cannot open %s: permission denied; Ethernet bridging "
                         "needs membership of access_bpf (Wireshark ChmodBPF)\n", path);
            iface_.clear();
            return false;
        }
        if (errno != EBUSY && errno != ENOENT) {
            std::fprintf(stderr, "EtherV7: cannot open %s: %s\n", path,
                         std::strerror(errno));
            iface_.clear();
            return false;
        }
    }
    if (fd_ < 0) {
        std::fprintf(stderr, "EtherV7: no BPF device available: %s\n", std::strerror(errno));
        iface_.clear();
        return false;
    }

    // The BPF buffer length has to be selected before attaching an interface.
    u_int blen = 32768;
    if (ioctl(fd_, BIOCSBLEN, &blen) != 0) {
        std::fprintf(stderr, "EtherV7: BIOCSBLEN failed: %s\n", std::strerror(errno));
    }
    if (ioctl(fd_, BIOCGBLEN, &blen) != 0) {
        std::fprintf(stderr, "EtherV7: BIOCGBLEN failed: %s\n", std::strerror(errno));
        stop();
        return false;
    }
    if (blen < 256) {
        std::fprintf(stderr, "EtherV7: invalid BPF buffer length %u\n", blen);
        stop();
        return false;
    }
    buffer_len_ = blen;

    ifreq ifr{};
    std::snprintf(ifr.ifr_name, sizeof ifr.ifr_name, "%s", iface_.c_str());
    if (ioctl(fd_, BIOCSETIF, &ifr) != 0) {
        std::fprintf(stderr, "EtherV7: cannot attach BPF to %s: %s\n",
                     iface_.c_str(), std::strerror(errno));
        stop();
        return false;
    }

    u_int enable = 1;
    u_int disable = 0;
    if (ioctl(fd_, BIOCIMMEDIATE, &enable) != 0) {
        std::fprintf(stderr, "EtherV7: BIOCIMMEDIATE failed: %s\n", std::strerror(errno));
    }
    if (ioctl(fd_, BIOCSHDRCMPLT, &enable) != 0) {
        std::fprintf(stderr, "EtherV7: BIOCSHDRCMPLT failed: %s\n", std::strerror(errno));
        stop();
        return false;
    }
    if (ioctl(fd_, BIOCSSEESENT, &disable) != 0) {
        std::fprintf(stderr, "EtherV7: BIOCSSEESENT failed: %s\n", std::strerror(errno));
    }
    if (ioctl(fd_, BIOCPROMISC, nullptr) != 0) {
        std::fprintf(stderr, "EtherV7: BIOCPROMISC failed: %s\n", std::strerror(errno));
        stop();
        return false;
    }
    if (!install_filter(fd_, guest_mac)) {
        stop();
        return false;
    }

    int flags = fcntl(fd_, F_GETFL);
    if (flags < 0 || fcntl(fd_, F_SETFL, flags | O_NONBLOCK) != 0) {
        std::fprintf(stderr, "EtherV7: cannot make BPF non-blocking: %s\n",
                     std::strerror(errno));
        stop();
        return false;
    }

    try {
        rxbuf_.resize(buffer_len_);
    } catch (const std::bad_alloc &) {
        std::fprintf(stderr, "EtherV7: cannot allocate %u-byte BPF buffer\n", buffer_len_);
        stop();
        return false;
    }
    rx_len_ = rx_off_ = 0;
    rx_frames_ = tx_frames_ = 0;

    std::fprintf(stderr,
                 "EtherV7: raw Ethernet bridge active on %s, guest MAC "
                 "%02x:%02x:%02x:%02x:%02x:%02x\n",
                 iface_.c_str(), guest_mac[0], guest_mac[1], guest_mac[2],
                 guest_mac[3], guest_mac[4], guest_mac[5]);
    if (interface_is_wifi(iface_.c_str())) {
        std::fprintf(stderr,
                     "EtherV7: Wi-Fi cannot transmit the guest's foreign source MAC; "
                     "Ethernet bridging requires a wired interface\n");
    }
    return true;
#endif
}

void Bridge::stop()
{
#if defined(__APPLE__)
    if (fd_ >= 0) ::close(fd_);
#endif
    fd_ = -1;
    buffer_len_ = 0;
    rxbuf_.clear();
    rx_len_ = rx_off_ = 0;
    iface_.clear();
}

bool Bridge::transmit(const uint8_t *frame, size_t len)
{
#if defined(__APPLE__)
    if (fd_ < 0 || !frame || len < kEthernetHeader || len > kFrameMax) return false;
    ssize_t n;
    do {
        n = ::write(fd_, frame, len);
    } while (n < 0 && errno == EINTR);
    if (n == (ssize_t) len) {
        ++tx_frames_;
        trace_frame("TX", tx_frames_, frame, len);
        return true;
    }
    if (n < 0 && errno != EAGAIN) {
        std::fprintf(stderr, "EtherV7: BPF write failed: %s\n", std::strerror(errno));
    }
    return false;
#else
    (void) frame; (void) len; return false;
#endif
}

bool Bridge::receive(std::vector<uint8_t> &frame)
{
#if !defined(__APPLE__)
    (void) frame; return false;
#else
    if (fd_ < 0) return false;
    frame.clear();

    for (;;) {
        if (rx_off_ >= rx_len_) {
            ssize_t n;
            do {
                n = ::read(fd_, rxbuf_.data(), rxbuf_.size());
            } while (n < 0 && errno == EINTR);
            if (n <= 0) return false;
            rx_len_ = (size_t) n;
            rx_off_ = 0;
        }

        size_t left = rx_len_ - rx_off_;
        if (left < kBpfHeaderMin) {
            std::fprintf(stderr, "EtherV7: truncated BPF header (%zu bytes left)\n", left);
            rx_off_ = rx_len_;
            return false;
        }

        const auto *h = reinterpret_cast<const bpf_hdr *>(rxbuf_.data() + rx_off_);
        size_t hdrlen = (size_t) h->bh_hdrlen;
        size_t caplen = (size_t) h->bh_caplen;

        // Validate both kernel-supplied lengths against the bytes actually
        // read before either one is used to form a pointer or stride.
        if (hdrlen < kBpfHeaderMin || hdrlen > left || caplen > left - hdrlen) {
            std::fprintf(stderr,
                         "EtherV7: truncated BPF record (hdrlen %zu caplen %zu, "
                         "%zu bytes left); discarding buffer\n",
                         hdrlen, caplen, left);
            rx_off_ = rx_len_;
            return false;
        }

        const uint8_t *p = rxbuf_.data() + rx_off_ + hdrlen;
        size_t step = BPF_WORDALIGN(hdrlen + caplen);
        size_t next = rx_off_ + step;
        if (next <= rx_off_) {
            std::fprintf(stderr, "EtherV7: non-advancing BPF record; discarding buffer\n");
            rx_off_ = rx_len_;
            return false;
        }

        // Missing alignment padding cannot make the frame itself unsafe; it
        // only means this was the final record in the read.
        rx_off_ = next < rx_len_ ? next : rx_len_;

        if (caplen < kEthernetHeader || caplen > kFrameMax) continue;

        frame.assign(p, p + caplen);
        ++rx_frames_;
        trace_frame("RX", rx_frames_, frame.data(), frame.size());
        return true;
    }
#endif
}

} // namespace corev5te::net
