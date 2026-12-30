// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// Closed source - not for redistribution.
//
// The CoreV5TENet register block, driven exactly as the guest driver will drive
// it: word-only accesses to a 4 KB window, frames staged in the transmit and
// receive windows inside that same page. No CPU, no ROM, no machine.
//
// The cases that matter here are the ones where a wrong answer is silent: a
// transmit length that would read past the window, a frame arriving while the
// NIC is disabled, and the interrupt staying asserted after the queue drains
// (or deasserting while frames remain, which would leave the driver asleep with
// work outstanding).

#include <cstdio>
#include <cstring>
#include <vector>

#include "../../Source/net/nic.h"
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
static void chk_true(const char *name, bool c) { chk(name, c ? 1 : 0, 1); }

struct FakeHost : Nic::Host {
    bool irq = false;
    int  changes = 0;
    void set_irq(bool a) override { if (a != irq) changes++; irq = a; }
};

// The driver's view: word-at-a-time copies in and out of the windows.
static void put_frame(Nic &nic, const uint8_t *f, size_t len)
{
    for (size_t i = 0; i < len; i += 4) {
        uint32_t w = 0;
        for (size_t b = 0; b < 4 && i + b < len; b++) w |= (uint32_t) f[i + b] << (8 * b);
        nic.write(Nic::kTxWindow + (uint32_t) i, w);
    }
}
static void get_frame(Nic &nic, uint8_t *f, size_t len)
{
    for (size_t i = 0; i < len; i += 4) {
        uint32_t w = nic.read(Nic::kRxWindow + (uint32_t) i);
        for (size_t b = 0; b < 4 && i + b < len; b++) f[i + b] = (uint8_t) (w >> (8 * b));
    }
}

int main()
{
    printf("test_nic: CoreV5TENet register block\n");
    FakeHost host;
    Nic nic(&host);

    // ---- stable machine identity -----------------------------------------
    printf("\n-- stable machine identity --\n");
    nic.set_machine_identity("/tmp/corev7-a/");
    const uint8_t expected_a[6] = {0x06, 0x02, 0x6E, 0x15, 0x66, 0xD7};
    chk("data directory derives the expected MAC",
        memcmp(nic.mac(), expected_a, sizeof expected_a) == 0, 1);
    uint8_t first_mac[6];
    memcpy(first_mac, nic.mac(), sizeof first_mac);
    nic.set_machine_identity("/tmp/corev7-a/");
    chk("same data directory keeps its MAC",
        memcmp(nic.mac(), first_mac, sizeof first_mac) == 0, 1);
    nic.set_machine_identity("/tmp/corev7-b/");
    chk("different data directories get different MACs",
        memcmp(nic.mac(), first_mac, sizeof first_mac) != 0, 1);

    // ---- identification --------------------------------------------------
    printf("\n-- identification --\n");
    chk("ID reads 'CNET'", nic.read(Nic::kID), Nic::kMagic);
    chk("version", nic.read(Nic::kVERSION), Nic::kVersion);
    chk("MTU", nic.read(Nic::kMTU), 1500);
    chk("link is up", nic.read(Nic::kSTATUS) & Nic::kStatLink, Nic::kStatLink);
    const uint8_t *mac = nic.mac();
    chk("MAC is locally administered", (mac[0] >> 1) & 1, 1);
    chk("MAC is unicast", mac[0] & 1, 0);
    chk("MAC_HI matches", nic.read(Nic::kMAC_HI), ((uint32_t) mac[0] << 8) | mac[1]);
    chk("auto-bridge falls back after DHCP timeout",
        Nic::should_fallback_from_auto_bridge(true, false, 1000, 1000 + Nic::kAutoDhcpTimeoutMs + 1), 1);
    chk("auto-bridge stays if the LAN leased an address",
        Nic::should_fallback_from_auto_bridge(true, true, 1000, 1000 + Nic::kAutoDhcpTimeoutMs + 1), 0);
    chk("auto-bridge stays before the guest asks for a lease",
        Nic::should_fallback_from_auto_bridge(false, false, 1000, 1000 + Nic::kAutoDhcpTimeoutMs + 1), 0);
    chk("auto-bridge stays inside the watchdog window",
        Nic::should_fallback_from_auto_bridge(true, false, 1000, 1000 + Nic::kAutoDhcpTimeoutMs), 0);

    uint8_t ours[6] = {0x06, 0x02, 0x01, 0x02, 0x03, 0x04};
    uint8_t them[6] = {0x06, 0x02, 0xAA, 0xBB, 0xCC, 0xDD};
    auto make_dhcp = [](const uint8_t *chaddr, uint8_t op, uint32_t yiaddr) {
        std::vector<uint8_t> f(14 + 20 + 8 + 44, 0);
        f[12] = 0x08; f[13] = 0x00;
        f[14] = 0x45; f[23] = 17;
        f[34] = 0; f[35] = 67;
        f[36] = 0; f[37] = 68;
        f[42] = op;
        f[42 + 16] = (uint8_t) (yiaddr >> 24);
        f[42 + 17] = (uint8_t) (yiaddr >> 16);
        f[42 + 18] = (uint8_t) (yiaddr >> 8);
        f[42 + 19] = (uint8_t) yiaddr;
        memcpy(f.data() + 42 + 28, chaddr, 6);
        return f;
    };
    uint32_t yi = 0;
    auto ours_ack = make_dhcp(ours, 2, 0x0A0A002A);
    chk_true("DHCP ACK for this MAC is a lease",
             Nic::dhcp_reply_for_mac(ours_ack.data(), ours_ack.size(), ours, &yi));
    chk("yiaddr taken from the ACK", yi, 0x0A0A002A);
    auto them_ack = make_dhcp(them, 2, 0x0A0A0001);
    chk("neighbour DHCP ACK is not our lease",
        Nic::dhcp_reply_for_mac(them_ack.data(), them_ack.size(), ours, &yi), 0);
    auto discover = make_dhcp(ours, 1, 0);
    chk("BOOTREQUEST is not a lease",
        Nic::dhcp_reply_for_mac(discover.data(), discover.size(), ours, &yi), 0);

    chk("MAC_LO matches", nic.read(Nic::kMAC_LO),
        ((uint32_t) mac[2] << 24) | ((uint32_t) mac[3] << 16) |
        ((uint32_t) mac[4] << 8) | mac[5]);
    // The windows must exactly fill the page, with no gap and no overlap: a gap
    // would be dead space the driver could address, an overlap would corrupt.
    chk("windows exactly fill the register page",
        Nic::kRxWindow + Nic::kWindowMax, Nic::kRegsSize);
    chk("transmit window ends where receive begins",
        Nic::kTxWindow + Nic::kWindowMax, Nic::kRxWindow);

    // ---- transmit ---------------------------------------------------------
    printf("\n-- transmit --\n");
    uint8_t gmac[6] = {0x02, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE};
    uint8_t bcast[6] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};
    std::vector<uint8_t> frame(eth::kLen + arp::kLen, 0);
    size_t o = eth::write(frame.data(), bcast, gmac, eth::kTypeARP);
    uint8_t *a = frame.data() + o;
    wr16(a + arp::kOffHtype, arp::kHtypeEthernet);
    wr16(a + arp::kOffPtype, eth::kTypeIPv4);
    a[arp::kOffHlen] = 6;
    a[arp::kOffPlen] = 4;
    wr16(a + arp::kOffOp, arp::kOpRequest);
    memcpy(a + arp::kOffSha, gmac, 6);
    wr32(a + arp::kOffSpa, nic.nat().config().guest);
    wr32(a + arp::kOffTpa, nic.nat().config().gateway);
    put_frame(nic, frame.data(), frame.size());

    // Disabled: a transmit must be refused, not silently performed.
    nic.write(Nic::kTX_LEN, (uint32_t) frame.size());
    chk("transmit while disabled is refused", nic.tx_frames(), 0);
    chk("...and counted as an error", nic.read(Nic::kTX_ERRORS), 1);

    nic.write(Nic::kCTRL, Nic::kCtrlEnable | Nic::kCtrlIrqEnable);

    nic.write(Nic::kTX_LEN, 4);
    chk("undersized transmit refused", nic.tx_frames(), 0);
    // The upper bound is the one that matters: without it the length would read
    // past the end of the transmit window.
    nic.write(Nic::kTX_LEN, Nic::kWindowMax + 4);
    chk("transmit past the window refused", nic.tx_frames(), 0);
    nic.write(Nic::kTX_LEN, 65536);
    chk("absurd transmit length refused", nic.tx_frames(), 0);

    nic.write(Nic::kTX_LEN, (uint32_t) frame.size());
    chk("valid transmit accepted", nic.tx_frames(), 1);

    // ---- receive ----------------------------------------------------------
    printf("\n-- receive --\n");
    for (int i = 0; i < 50 && nic.read(Nic::kRX_QUEUED) == 0; i++) {
        nic.nat().service(2);
        nic.poll();
    }
    chk_true("the ARP reply came back", nic.read(Nic::kRX_QUEUED) >= 1);
    chk("STATUS reports a frame waiting", nic.read(Nic::kSTATUS) & Nic::kStatRxReady,
        Nic::kStatRxReady);
    chk_true("interrupt asserted while a frame waits", host.irq);

    nic.write(Nic::kRX_FETCH, 1);
    uint32_t len = nic.read(Nic::kRX_LEN);
    chk_true("fetch delivered a frame", len >= eth::kLen + arp::kLen);
    std::vector<uint8_t> rx(len);
    get_frame(nic, rx.data(), len);
    chk("delivered frame is ARP", eth::type(rx.data()), eth::kTypeARP);
    chk("addressed to the guest MAC", memcmp(rx.data() + eth::kOffDst, gmac, 6) == 0, 1);
    chk("ARP opcode is reply", arp::op(rx.data() + eth::kLen), arp::kOpReply);
    chk("answers for the gateway", arp::spa(rx.data() + eth::kLen),
        nic.nat().config().gateway);
    chk("sender hardware address is the gateway MAC",
        memcmp(rx.data() + eth::kLen + arp::kOffSha, nic.nat().config().gw_mac, 6) == 0, 1);

    // ---- interrupt behaviour ----------------------------------------------
    printf("\n-- interrupt --\n");
    chk("queue drained", nic.read(Nic::kRX_QUEUED), 0);
    chk_true("interrupt deasserted once the queue is empty", !host.irq);

    nic.write(Nic::kRX_FETCH, 1);
    chk("fetch on an empty queue reports 0", nic.read(Nic::kRX_LEN), 0);

    // Acknowledging while frames remain must NOT deassert: the interrupt is
    // level-driven off the queue. If it cleared here the driver would return
    // from its handler and sleep with a frame still waiting.
    put_frame(nic, frame.data(), frame.size());
    nic.write(Nic::kTX_LEN, (uint32_t) frame.size());
    for (int i = 0; i < 50 && nic.read(Nic::kRX_QUEUED) == 0; i++) {
        nic.nat().service(2);
        nic.poll();
    }
    chk_true("interrupt asserted again", host.irq);
    nic.write(Nic::kIRQ_ACK, 1);
    chk_true("ack does not deassert while a frame remains", host.irq);

    // Disabling discards the queue and drops the interrupt.
    nic.write(Nic::kCTRL, 0);
    chk("disable clears the queue", nic.read(Nic::kRX_QUEUED), 0);
    chk_true("disable deasserts the interrupt", !host.irq);

    // A frame arriving while disabled is dropped, not queued for later.
    uint64_t drops = nic.read(Nic::kRX_DROPS);
    nic.write(Nic::kCTRL, Nic::kCtrlEnable);
    put_frame(nic, frame.data(), frame.size());
    nic.write(Nic::kTX_LEN, (uint32_t) frame.size());
    for (int i = 0; i < 30; i++) nic.nat().service(2);
    nic.write(Nic::kCTRL, 0);
    nic.poll();
    chk_true("frames arriving while disabled are dropped", nic.read(Nic::kRX_DROPS) > drops);
    chk("nothing queued while disabled", nic.read(Nic::kRX_QUEUED), 0);

    printf("\ntest_nic: %d/%d passed%s\n", checks - fails, checks, fails ? "  <<< FAIL" : "");
    return fails ? 1 : 0;
}
