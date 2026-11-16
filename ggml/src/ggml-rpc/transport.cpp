#include "transport.h"
#include "log.h"

#ifdef _WIN32
#  define WIN32_LEAN_AND_MEAN
#  ifndef NOMINMAX
#     define NOMINMAX
#  endif
#  include <windows.h>
#  include <winsock2.h>
#else
#  include <arpa/inet.h>
#  include <sys/socket.h>
#  include <sys/types.h>
#  include <netinet/in.h>
#  include <netinet/tcp.h>
#  include <netdb.h>
#  include <unistd.h>
#endif
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <optional>

#ifdef GGML_RPC_RDMA
#  include <infiniband/verbs.h>
#  include <array>
#  include <cerrno>
#  include <chrono>
#  include <time.h>
#  ifndef _WIN32
#    include <poll.h>
#  endif
#  ifdef GGML_RPC_RDMA_APPLE
#    include "transport-apple.h"
#  endif
#endif // GGML_RPC_RDMA

#ifdef GGML_RPC_ND
#  include <ws2tcpip.h>
#  include <ndsupport.h>
#  include <chrono>
#  include <deque>
#  include <future>
#  include <vector>
#endif // GGML_RPC_ND

#ifdef _WIN32
typedef SOCKET sockfd_t;
using ssize_t = __int64;
#else
typedef int sockfd_t;
#endif

#ifdef GGML_RPC_RDMA
static constexpr size_t RDMA_GID_SIZE = 16;            // RoCE GID / IB GID is always 16 bytes
using rdma_gid_t = std::array<uint8_t, RDMA_GID_SIZE>;
#endif // GGML_RPC_RDMA

#if defined(GGML_RPC_RDMA) && !defined(GGML_RPC_RDMA_APPLE)
static constexpr size_t RDMA_CHUNK    = 256 * 1024;   // 256 KiB per send/recv (fits default 8 MiB memlock)
static constexpr int    RDMA_RX_DEPTH = 24;            // pre-posted recv ring: 24 × 256 KiB = 6 MiB
// keep polling the CQ for this long after the last activity, then sleep until the next completion
static constexpr auto   RDMA_SPIN_TIME = std::chrono::milliseconds(100);

struct rdma_conn {
    struct ibv_context * ctx = nullptr;
    struct ibv_pd * pd  = nullptr;
    struct ibv_cq * scq = nullptr;   // send completions
    struct ibv_cq * rcq = nullptr;   // recv completions
    struct ibv_qp * qp  = nullptr;
    struct ibv_comp_channel * ch = nullptr; // CQ events, so an idle connection can sleep instead of spinning

    std::chrono::steady_clock::time_point last_active; // last completion or posted send

    void          * tx_buf = nullptr;
    struct ibv_mr * tx_mr  = nullptr;

    void          * rx_buf = nullptr; // RDMA_RX_DEPTH × RDMA_CHUNK contiguous
    struct ibv_mr * rx_mr  = nullptr;
    int             rx_head = 0;

    // received slot that is only partly consumed, so recv sizes need not match send sizes
    int             rx_cur  = -1;
    size_t          rx_off  = 0;
    size_t          rx_len  = 0;

    uint32_t        max_inline = 0;

    uint8_t * rx_slot(int i) const {
        return static_cast<uint8_t *>(rx_buf) + static_cast<size_t>(i) * RDMA_CHUNK;
    }

    bool post_rx(int i) {
        struct ibv_sge sge = {};
        sge.addr   = (uintptr_t)rx_slot(i);
        sge.length = RDMA_CHUNK;
        sge.lkey   = rx_mr->lkey;
        struct ibv_recv_wr wr = {}, * bad = nullptr;
        wr.wr_id   = (uint64_t)i;
        wr.sg_list = &sge;
        wr.num_sge = 1;
        return ibv_post_recv(qp, &wr, &bad) == 0;
    }

    ~rdma_conn() {
        if (tx_mr) ibv_dereg_mr(tx_mr);
        if (rx_mr) ibv_dereg_mr(rx_mr);
        free(tx_buf);
        free(rx_buf);
        if (qp)  ibv_destroy_qp(qp);
        if (scq) ibv_destroy_cq(scq);
        if (rcq) ibv_destroy_cq(rcq);
        if (ch)  ibv_destroy_comp_channel(ch);
        if (pd)  ibv_dealloc_pd(pd);
        if (ctx) ibv_close_device(ctx);
    }
};

// Local RDMA parameters captured during the probe phase and later consumed
// by rdma_activate() after the remote side's caps arrive via HELLO.
struct rdma_local_info {
    uint32_t qpn     = 0;
    uint32_t psn     = 0;
    uint8_t  gid[RDMA_GID_SIZE] = {};
    uint8_t  ib_port = 0;
    int      gid_idx = 0;
    enum ibv_mtu path_mtu = IBV_MTU_1024;
};

struct rdma_caps {
    uint32_t qpn;
    uint32_t psn;
    uint8_t  gid[RDMA_GID_SIZE];
};

static_assert(sizeof(rdma_caps) == RPC_CONN_CAPS_SIZE, "rdma_caps must match conn_caps size");

#endif // GGML_RPC_RDMA && !GGML_RPC_RDMA_APPLE

#ifdef GGML_RPC_ND

// NetworkDirect (Windows RDMA) transport.
//
// Same shape as the libibverbs path: the TCP connection is established first and carries
// HELLO, the ND connection is negotiated out of band through conn_caps, and any failure
// silently leaves the socket on TCP.
//
// The provider implements only a subset of ND SPI v2 - no RDMA Read, no shared receive
// queues, no usable memory windows, no inline sends, and only the first SGE of a request
// is honoured - so everything below stays inside that subset.
//
// Flow control: ND does not retry when the peer has no receive posted, so the sender may
// never have more than ND_WINDOW chunks outstanding. After ND_WINDOW chunks it blocks for
// an ack, which the receiver emits once it has consumed and reposted the same number of
// chunks. Both counters are cumulative over the connection, so they stay in lockstep and
// at most one ack is ever in flight - that is why ND_WINDOW leaves one slot spare.

static constexpr uint32_t ND_CAPS_MAGIC = 0x4E445233; // 'NDR3'
static constexpr uint32_t ND_MSG_MAGIC  = 0x4E444D32; // 'NDM2'

static constexpr int      ND_RX_DEPTH   = 24;
static constexpr int      ND_WINDOW     = ND_RX_DEPTH - 1; // chunks in flight before an ack is required
// transmit slots: a send only waits when the slot it is about to fill is still in flight. Send
// completions on this provider can arrive 100+ us late, so a single reused tx buffer made every
// send wait for the previous one (GGML_ND_TX_SLOTS=1 restores that)
static const int ND_TX_SLOTS = [] {
    const char * value = std::getenv("GGML_ND_TX_SLOTS");
    const int n = value ? std::atoi(value) : 4;
    return std::max(1, std::min(n, 16));
}();
static constexpr int      ND_CONNECT_TIMEOUT_S = 20;
// user-mode CQ polls before falling back to a kernel wait; GGML_ND_POLL_SPIN overrides it
// for latency-bound mesh exchanges where the peer's partial is usually microseconds away
static const uint64_t ND_POLL_SPIN = [] {
    const char * value = std::getenv("GGML_ND_POLL_SPIN");
    return value ? strtoull(value, nullptr, 10) : 4096ull;
}();
// how long to sleep on the CQ between rechecks; a completion whose notification is lost or late is
// only seen at the next tick, so latency-bound mesh runs want this short (GGML_ND_POLL_TICK_MS)
static const uint32_t ND_POLL_TICK_MS = [] {
    const char * value = std::getenv("GGML_ND_POLL_TICK_MS");
    return value ? (uint32_t) std::max(1, std::atoi(value)) : 200u;
}();
static constexpr uint32_t ND_REAP_MS      = 200;   // bounded reap of a pending CQ notify during teardown
static constexpr uint32_t ND_PEER_CLOSE_GRACE_MS = 200;
static constexpr uint32_t ND_MAX_EMPTY_NOTIFY = 64;      // CQ claims ready but yields nothing this many times
static constexpr uint32_t ND_MAX_IDLE_STEPS   = 100000;  // completions consumed while no payload arrives
static constexpr uint16_t ND_CM_PORT    = 23517;   // service port; the provider may map its CM listener separately

enum nd_msg_type : uint32_t {
    ND_MSG_DATA = 1,
    ND_MSG_ACK  = 2,
    ND_MSG_BYE  = 3,
};

struct nd_msg_hdr {
    uint32_t magic;
    uint32_t type;
    uint32_t len;
    uint32_t seq;
};

// Some providers require Send and Receive to span the same pages, including control messages.
// Keep the wire size fixed; hdr.len describes only the initialized logical payload.
static_assert(sizeof(nd_msg_hdr) == RPC_ND_FRAME_HEADER_SIZE, "ND frame header size");
static constexpr size_t ND_PAYLOAD = RPC_ND_FRAME_SIZE - sizeof(nd_msg_hdr);
static constexpr size_t ND_SLOT = rpc_nd_page_aligned_size(ND_PAYLOAD + sizeof(nd_msg_hdr));
static_assert(ND_SLOT == RPC_ND_FRAME_SIZE, "ND frame must be page aligned");

struct nd_caps {
    uint32_t reserved0; // must stay zero: an ibverbs peer reads this as qpn and declines the offer
    uint32_t magic;
    uint32_t ipv4;      // network byte order
    uint32_t flags;
    uint8_t  reserved[8];
};

static_assert(sizeof(nd_caps) == RPC_CONN_CAPS_SIZE, "nd_caps must match conn_caps size");

// receive contexts are 1-based so that a null context never looks like slot 0
static inline void * nd_ctx_recv(int slot) { return (void *)(uintptr_t)(slot + 1); }
static inline int    nd_ctx_slot(void * ctx) { return (int)(uintptr_t)ctx - 1; }
static void * const  ND_CTX_SEND = (void *)(uintptr_t)(ND_RX_DEPTH + 2);

struct nd_ov {
    OVERLAPPED ov = {};

    bool init() {
        ov.hEvent = CreateEvent(nullptr, FALSE, FALSE, nullptr);
        return ov.hEvent != nullptr;
    }

    ~nd_ov() {
        if (ov.hEvent) {
            CloseHandle(ov.hEvent);
        }
    }
};

static bool nd_done(HRESULT hr, IND2Overlapped * obj, OVERLAPPED * ov) {
    if (hr == ND_PENDING) {
        hr = obj->GetOverlappedResult(ov, TRUE);
    }
    return SUCCEEDED(hr);
}

struct nd_rx_item {
    int      slot;
    uint32_t len;
    uint32_t off;
};

struct nd_conn {
    IND2Adapter         * adapter   = nullptr;
    IND2CompletionQueue * cq        = nullptr;
    IND2QueuePair       * qp        = nullptr;
    IND2Connector       * connector = nullptr;
    IND2Listener        * listener  = nullptr;
    IND2MemoryRegion    * tx_mr     = nullptr;
    IND2MemoryRegion    * rx_mr     = nullptr;
    HANDLE                file      = nullptr;

    nd_ov ov;
    nd_ov ov_listen;
    nd_ov ov_cq;      // kept separate: a notify can still be pending while teardown reuses ov

    uint8_t * tx_buf   = nullptr;  // the slot being filled: tx_base + tx_cur * ND_SLOT
    uint8_t * tx_base  = nullptr;
    int       tx_slots = 1;
    int       tx_cur   = 0;
    uint32_t  tx_busy  = 0;        // bit k: slot k posted and not completed
    uint8_t * rx_buf   = nullptr;
    UINT32    tx_token = 0;
    UINT32    rx_token = 0;

    struct sockaddr_in local = {};
    struct sockaddr_in peer  = {};

    std::deque<nd_rx_item> rx_ready;
    bool     connected    = false;
    bool     peer_gone    = false;
    bool     notify_armed = false;
    int      ack_pending  = 0;
    int      tx_since_ack = 0;
    int      rx_since_ack = 0;
    uint32_t tx_seq       = 0;
    size_t   tx_fill      = 0;   // payload bytes staged in tx_buf behind the header
    bool     async_send   = false; // data sends return once posted; completion is reaped later

    uint8_t * rx_slot(int i) const {
        return rx_buf + (size_t)i * ND_SLOT;
    }

    bool post_rx(int i) {
        ND2_SGE sge = {};
        sge.Buffer            = rx_slot(i);
        sge.BufferLength      = (ULONG)ND_SLOT;
        sge.MemoryRegionToken = rx_token;
        return SUCCEEDED(qp->Receive(nd_ctx_recv(i), &sge, 1));
    }

    ~nd_conn() {
        if (connected) {
            LOG_DBG("ND tearing down connection (%u chunks sent)\n", tx_seq);
        }
        if (notify_armed && cq) {
            if (WaitForSingleObject(ov_cq.ov.hEvent, ND_REAP_MS) == WAIT_OBJECT_0) {
                cq->GetOverlappedResult(&ov_cq.ov, FALSE);
            }
            notify_armed = false;
        }
        if (connector) {
            HRESULT hr = connector->Disconnect(&ov.ov);
            if (hr == ND_PENDING) {
                connector->GetOverlappedResult(&ov.ov, TRUE);
            }
        }
        if (qp) {
            qp->Release();
        }
        if (tx_mr) {
            HRESULT hr = tx_mr->Deregister(&ov.ov);
            if (hr == ND_PENDING) {
                tx_mr->GetOverlappedResult(&ov.ov, TRUE);
            }
            tx_mr->Release();
        }
        if (rx_mr) {
            HRESULT hr = rx_mr->Deregister(&ov.ov);
            if (hr == ND_PENDING) {
                rx_mr->GetOverlappedResult(&ov.ov, TRUE);
            }
            rx_mr->Release();
        }
        if (cq) {
            cq->Release();
        }
        if (listener) {
            listener->Release();
        }
        if (connector) {
            connector->Release();
        }
        if (adapter) {
            adapter->Release();
        }
        if (file && file != INVALID_HANDLE_VALUE) {
            CloseHandle(file);
        }
        _aligned_free(tx_base);
        _aligned_free(rx_buf);
    }
};

#endif // GGML_RPC_ND

struct socket_t::impl {
    impl(sockfd_t fd, bool is_server = false) : use_rdma(false), is_server(is_server), fd(fd) {}
    ~impl();
    bool send_data(const void * data, size_t size);
    bool recv_data(void * data, size_t size);
    bool flush();
    void cork();
    bool uncork();
    void get_caps(uint8_t * local_caps);
    void update_caps(const uint8_t * remote_caps);

#if defined(GGML_RPC_RDMA) || defined(GGML_RPC_ND)
    bool tcp_peer_closed(int timeout_ms = 0);
#endif

#ifdef GGML_RPC_RDMA
    std::optional<rdma_gid_t> rdma_build_target_gid();

#  ifdef GGML_RPC_RDMA_APPLE
    std::unique_ptr<apple_rdma> rdma;
#  else
    bool rdma_probe();
    bool rdma_send(const void * data, size_t size);
    bool rdma_recv(void * data, size_t size);
    bool rdma_activate(uint32_t remote_qpn, uint32_t remote_psn, const uint8_t * remote_gid);
    bool rdma_poll(struct ibv_cq * cq, struct ibv_wc * wc);
    bool rdma_wait_event();

    std::unique_ptr<rdma_conn> rdma;
    rdma_local_info            rdma_local = {};
#  endif
#endif // GGML_RPC_RDMA

#ifdef GGML_RPC_ND
    bool nd_local_addr(struct sockaddr_in * out);
    bool nd_setup(const struct sockaddr_in & local_addr);
    bool nd_setup_any(struct sockaddr_in * chosen);
    bool nd_listen();
    bool nd_accept();
    bool nd_connect(const struct sockaddr_in & peer_addr);
    bool nd_poll(ND2_RESULT * res);
    bool nd_step();
    bool nd_post_send(size_t len, bool wait = true, bool sending_bye = false);
    bool nd_wait_tx();
    bool nd_flush();
    bool nd_send_ack();
    bool nd_send_bye();
    bool nd_send(const void * data, size_t size);
    bool nd_recv(void * data, size_t size);

    std::unique_ptr<nd_conn> nd;
    bool use_nd = false;
#endif // GGML_RPC_ND
    bool     nd_socket_addr = false;
    bool     nd_async_send  = false;
    unsigned cork_depth     = 0;
    bool     use_rdma;
    bool     is_server;
    sockfd_t fd;
};

socket_t::impl::~impl() {
#ifdef GGML_RPC_RDMA
    rdma.reset();
#endif // GGML_RPC_RDMA
#ifdef GGML_RPC_ND
    if (use_nd && nd && nd->connected && !nd->peer_gone && !tcp_peer_closed()) {
        (void) nd_send_bye();
    }
    nd.reset();
#endif // GGML_RPC_ND
    LOG_DBG("[%s] closing socket %d\n", __func__, this->fd);
#ifdef _WIN32
    if (fd != INVALID_SOCKET) closesocket(this->fd);
#else
    if (fd >= 0) close(this->fd);
#endif
}

#if defined(GGML_RPC_RDMA) || defined(GGML_RPC_ND)

// Once an RDMA transport is active no payload travels over the TCP socket, so any
// readability on it means end-of-stream rather than pending data. This is the only
// way to notice a peer that vanished without an orderly shutdown.
bool socket_t::impl::tcp_peer_closed(int timeout_ms) {
#ifdef _WIN32
    if (fd == INVALID_SOCKET) return false;
    fd_set rd;
    FD_ZERO(&rd);
    FD_SET(fd, &rd);
    timeval tv = { timeout_ms / 1000, (timeout_ms % 1000) * 1000 };
    if (select(0, &rd, nullptr, nullptr, &tv) <= 0) {
        return false;
    }
    char b;
    int r = recv(fd, &b, 1, MSG_PEEK);
    if (r == 0) return true;
    return r < 0 && WSAGetLastError() != WSAEWOULDBLOCK;
#else
    if (fd < 0) return false;
    struct pollfd pfd = { fd, POLLIN, 0 };
    int r = poll(&pfd, 1, timeout_ms);
    if (r <= 0) return false;
    if (pfd.revents & (POLLHUP | POLLERR | POLLNVAL)) return true;
    char b;
    return (pfd.revents & POLLIN) && recv(fd, &b, 1, MSG_PEEK | MSG_DONTWAIT) == 0;
#endif
}

#endif // GGML_RPC_RDMA || GGML_RPC_ND

#ifdef GGML_RPC_RDMA

// Build a RoCE GID-shaped 16-byte target from a TCP socket's local address.
// Used to match the socket's local IP against the kernel's GID table so that
// a single memcmp handles IPv4, IPv4-mapped IPv6, and native IPv6 uniformly:
//   AF_INET                -> ::ffff:a.b.c.d  (bytes 10-11 = 0xff, last 4 = IPv4)
//   AF_INET6 (IPv4-mapped) -> ::ffff:a.b.c.d  (already in GID shape)
//   AF_INET6 (native v6)   -> the 16-byte IPv6 address as-is
// Returns std::nullopt on unsupported family or getsockname failure.
std::optional<rdma_gid_t> socket_t::impl::rdma_build_target_gid() {
    sockaddr_storage addr = {};
    socklen_t addr_len = sizeof(addr);
    if (getsockname(fd, reinterpret_cast<sockaddr *>(&addr), &addr_len) != 0) {
        return std::nullopt;
    }
    rdma_gid_t target = {};
    if (addr.ss_family == AF_INET) {
        const auto * a = reinterpret_cast<const sockaddr_in *>(&addr);
        target[10] = 0xff;
        target[11] = 0xff;
        memcpy(&target[12], &a->sin_addr, 4);
        return target;
    }
    if (addr.ss_family == AF_INET6) {
        const auto * a = reinterpret_cast<const sockaddr_in6 *>(&addr);
        memcpy(target.data(), &a->sin6_addr, RDMA_GID_SIZE);
        return target;
    }
    return std::nullopt;
}

#ifndef GGML_RPC_RDMA_APPLE

bool socket_t::impl::rdma_probe() {
    const char * dev_env = std::getenv("GGML_RDMA_DEV");
    const char * gid_env = std::getenv("GGML_RDMA_GID");

    auto target_gid = rdma_build_target_gid();
    if (!target_gid) {
        return false;
    }

    const uint8_t ib_port = 1;
    int num_devs = 0;
    ibv_device ** devs = ibv_get_device_list(&num_devs);
    if (!devs || num_devs == 0) return false;

    ibv_context * ibctx = nullptr;
    const char * matched_dev = nullptr;
    int gid_idx = gid_env ? atoi(gid_env) : -1;
    int gid_version = IBV_GID_TYPE_IB;  // 0 = unknown/IB

    for (int d = 0; d < num_devs; d++) {
        const char * dn = ibv_get_device_name(devs[d]);
        if (dev_env && strcmp(dev_env, dn) != 0) continue;

        ibv_context * ctx = ibv_open_device(devs[d]);
        if (!ctx) continue;

        ibv_port_attr pa;
        if (ibv_query_port(ctx, ib_port, &pa) != 0) { ibv_close_device(ctx); continue; }

        int found_gid = gid_idx;
        int found_version = IBV_GID_TYPE_IB;
        if (found_gid < 0) {
            // Find a GID on this port whose bytes equal the local TCP address
            // (IPv4 or IPv6). Prefer RoCE v2 (UDP/IP, L3-routable) over v1
            // (raw Ethernet, same-L2 only) so silent hangs on L3-routed paths
            // are avoided. ibv_query_gid_ex returns gid+type in one call.
            int v2_idx = -1;
            int v1_idx = -1;
            for (int i = 0; i < pa.gid_tbl_len; i++) {
                ibv_gid_entry entry = {};
                if (ibv_query_gid_ex(ctx, ib_port, i, &entry, 0) != 0) continue;
                if (memcmp(entry.gid.raw, target_gid->data(), RDMA_GID_SIZE) != 0) continue;
                if (entry.gid_type == IBV_GID_TYPE_ROCE_V2 && v2_idx < 0) {
                    v2_idx = i;
                } else if (entry.gid_type == IBV_GID_TYPE_ROCE_V1 && v1_idx < 0) {
                    v1_idx = i;
                }
            }
            if (v2_idx >= 0) {
                found_gid = v2_idx;
                found_version = IBV_GID_TYPE_ROCE_V2;
            } else if (v1_idx >= 0) {
                found_gid = v1_idx;
                found_version = IBV_GID_TYPE_ROCE_V1;
            }
        } else {
            // Explicit GID index from GGML_RDMA_GID — fetch its type for logging.
            ibv_gid_entry entry = {};
            if (ibv_query_gid_ex(ctx, ib_port, found_gid, &entry, 0) == 0) {
                found_version = entry.gid_type;
            }
        }
        if (found_gid >= 0) {
            ibctx = ctx;
            gid_idx = found_gid;
            gid_version = found_version;
            matched_dev = dn;
            rdma_local.path_mtu = pa.active_mtu;
            break;
        }
        ibv_close_device(ctx);
    }
    ibv_free_device_list(devs);
    if (!ibctx) return false;

    rdma_local.ib_port = ib_port;
    rdma_local.gid_idx = gid_idx;

    rdma = std::make_unique<rdma_conn>();
    rdma->ctx = ibctx;

    rdma->pd = ibv_alloc_pd(ibctx);
    if (!rdma->pd) return false;

    // without a completion channel rdma_poll() spins all the time, as before
    rdma->ch  = ibv_create_comp_channel(ibctx);
    rdma->scq = ibv_create_cq(ibctx, 16, nullptr, rdma->ch, 0);
    rdma->rcq = ibv_create_cq(ibctx, RDMA_RX_DEPTH + 4, nullptr, rdma->ch, 0);
    if (!rdma->scq || !rdma->rcq) return false;

    ibv_qp_init_attr qia = {};
    qia.send_cq = rdma->scq;
    qia.recv_cq = rdma->rcq;
    qia.qp_type = IBV_QPT_RC;
    qia.cap.max_send_wr     = 4;
    qia.cap.max_recv_wr     = RDMA_RX_DEPTH + 4;
    qia.cap.max_send_sge    = 1;
    qia.cap.max_recv_sge    = 1;
    qia.cap.max_inline_data = 256;

    rdma->qp = ibv_create_qp(rdma->pd, &qia);
    if (!rdma->qp) return false;
    rdma->max_inline = qia.cap.max_inline_data;

    rdma->tx_buf = aligned_alloc(4096, RDMA_CHUNK);
    rdma->rx_buf = aligned_alloc(4096, static_cast<size_t>(RDMA_RX_DEPTH) * RDMA_CHUNK);
    if (!rdma->tx_buf || !rdma->rx_buf) return false;

    rdma->tx_mr = ibv_reg_mr(rdma->pd, rdma->tx_buf, RDMA_CHUNK, IBV_ACCESS_LOCAL_WRITE);
    rdma->rx_mr = ibv_reg_mr(rdma->pd, rdma->rx_buf, static_cast<size_t>(RDMA_RX_DEPTH) * RDMA_CHUNK,
                           IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
    if (!rdma->tx_mr || !rdma->rx_mr) return false;

    ibv_gid local_gid;
    if (ibv_query_gid(ibctx, ib_port, gid_idx, &local_gid) != 0) return false;

    rdma_local.qpn = rdma->qp->qp_num;
    rdma_local.psn = rdma->qp->qp_num & 0xffffff;
    memcpy(&rdma_local.gid, &local_gid, RDMA_GID_SIZE);

    const char * ver_str = "";
    if (gid_version == IBV_GID_TYPE_ROCE_V2) {
        ver_str = " RoCEv2";
    } else if (gid_version == IBV_GID_TYPE_ROCE_V1) {
        ver_str = " RoCEv1";
    }
    LOG_INFO("RDMA probed: dev=%s gid=%d%s qpn=%u inline=%u\n",
                  matched_dev, gid_idx, ver_str, rdma_local.qpn, rdma->max_inline);
    return true;
}

// Phase 2: Given remote QPN/PSN/GID, transition QP: RESET->INIT->pre-post->RTR->RTS.
// On success, the connection is live and ready for rdma_send/rdma_recv.
bool socket_t::impl::rdma_activate(uint32_t remote_qpn, uint32_t remote_psn, const uint8_t * remote_gid) {
    // RESET -> INIT
    {
        struct ibv_qp_attr a = {};
        a.qp_state        = IBV_QPS_INIT;
        a.port_num        = rdma_local.ib_port;
        a.pkey_index      = 0;
        a.qp_access_flags = IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_LOCAL_WRITE;
        if (ibv_modify_qp(rdma->qp, &a,
                IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
            return false;
        }
    }

    for (int i = 0; i < RDMA_RX_DEPTH; i++) {
        if (!rdma->post_rx(i)) return false;
    }

    // INIT -> RTR
    {
        struct ibv_qp_attr a = {};
        a.qp_state           = IBV_QPS_RTR;
        a.path_mtu           = rdma_local.path_mtu;
        a.dest_qp_num        = remote_qpn;
        a.rq_psn             = remote_psn;
        a.max_dest_rd_atomic = 1;
        a.min_rnr_timer      = 1;
        a.ah_attr.is_global  = 1;
        memcpy(&a.ah_attr.grh.dgid, remote_gid, RDMA_GID_SIZE);
        a.ah_attr.grh.hop_limit  = 1;
        a.ah_attr.grh.sgid_index = rdma_local.gid_idx;
        a.ah_attr.dlid       = 0;
        a.ah_attr.port_num   = rdma_local.ib_port;
        if (ibv_modify_qp(rdma->qp, &a,
                IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) != 0) {
            return false;
        }
    }

    // RTR -> RTS
    {
        struct ibv_qp_attr a = {};
        a.qp_state     = IBV_QPS_RTS;
        a.timeout      = 14;
        a.retry_cnt    = 7;
        a.rnr_retry    = 7;
        a.sq_psn       = rdma_local.psn;
        a.max_rd_atomic = 1;
        if (ibv_modify_qp(rdma->qp, &a,
                IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
                IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) != 0) {
            return false;
        }
    }

    rdma->last_active = std::chrono::steady_clock::now();

    LOG_INFO("RDMA activated: qpn=%u->%u mtu=%d rx_depth=%d\n",
                  rdma_local.qpn, remote_qpn, 128 << rdma_local.path_mtu, RDMA_RX_DEPTH);
    return true;
}

// Sleep until the completion channel has an event or the TCP peer closes.
bool socket_t::impl::rdma_wait_event() {
    rdma_conn * c = rdma.get();
    // POLLHUP and POLLERR are always reported, the TCP socket carries no data after the RDMA upgrade
    struct pollfd pfds[2] = {
        { c->ch->fd, POLLIN,    0 },
        { fd,        POLLRDHUP, 0 },
    };
    if (poll(pfds, 2, -1) < 0) {
        return errno == EINTR;
    }
    if (pfds[1].revents & (POLLHUP | POLLERR | POLLRDHUP)) {
        return false;
    }
    if (pfds[0].revents & POLLIN) {
        struct ibv_cq * ev_cq  = nullptr;
        void          * ev_ctx = nullptr;
        if (ibv_get_cq_event(c->ch, &ev_cq, &ev_ctx) != 0) {
            return false;
        }
        ibv_ack_cq_events(ev_cq, 1);
    }
    return true;
}

bool socket_t::impl::rdma_poll(struct ibv_cq * cq, struct ibv_wc * wc) {
    rdma_conn * c = rdma.get();
    bool armed = false;
    for (uint64_t s = 1; ; s++) {
        int n = ibv_poll_cq(cq, 1, wc);
        if (n > 0) {
            c->last_active = std::chrono::steady_clock::now();
            if (wc->status != IBV_WC_SUCCESS) {
                LOG_ERROR("RDMA CQ wc error: status=%d (%s) vendor_err=0x%x\n",
                    wc->status, ibv_wc_status_str(wc->status), wc->vendor_err);
            }
            return wc->status == IBV_WC_SUCCESS;
        }
        if (n < 0) return false;
        if (armed) {
            // armed and still empty: sleep until the next completion
            if (!rdma_wait_event()) {
                return false;
            }
            armed = false;
            continue;
        }
        // spin while the connection is busy, arm the CQ once it has been idle for RDMA_SPIN_TIME
        // a completion that arrives before arming raises no event, so poll once more after arming
        if (c->ch && (s & 0x3FF) == 0 && std::chrono::steady_clock::now() - c->last_active > RDMA_SPIN_TIME) {
            if (ibv_req_notify_cq(cq, 0) != 0) {
                return false;
            }
            armed = true;
            continue;
        }
        if ((s & 0xFFFFF) == 0) {
            if (tcp_peer_closed()) {
                return false;
            }
        }
    }
}

bool socket_t::impl::rdma_send(const void * data, size_t size) {
    rdma_conn * c = rdma.get();
    const uint8_t * src = (const uint8_t *)data;
    size_t rem = size;
    while (rem > 0) {
        size_t chunk = std::min(rem, RDMA_CHUNK);

        struct ibv_sge sge = {};
        struct ibv_send_wr wr = {}, * bad = nullptr;
        wr.opcode  = IBV_WR_SEND;
        wr.sg_list = &sge;
        wr.num_sge = 1;

        if (chunk <= c->max_inline) {
            sge.addr   = (uintptr_t)src;
            sge.length = chunk;
            wr.send_flags = IBV_SEND_SIGNALED | IBV_SEND_INLINE;
        } else {
            memcpy(c->tx_buf, src, chunk);
            sge.addr   = (uintptr_t)c->tx_buf;
            sge.length = chunk;
            sge.lkey   = c->tx_mr->lkey;
            wr.send_flags = IBV_SEND_SIGNALED;
        }

        if (ibv_post_send(c->qp, &wr, &bad) != 0) return false;
        c->last_active = std::chrono::steady_clock::now();
        struct ibv_wc wc;
        if (!rdma_poll(c->scq, &wc)) return false;

        src += chunk;
        rem -= chunk;
    }
    return true;
}

bool socket_t::impl::rdma_recv(void * data, size_t size) {
    rdma_conn * c = rdma.get();
    uint8_t * dst = (uint8_t *)data;
    size_t rem = size;
    while (rem > 0) {
        if (c->rx_cur < 0) {
            struct ibv_wc wc;
            if (!rdma_poll(c->rcq, &wc)) return false;

            c->rx_cur = (int)wc.wr_id;
            c->rx_off = 0;
            c->rx_len = wc.byte_len;
        }

        size_t got = std::min(rem, c->rx_len - c->rx_off);
        memcpy(dst, c->rx_slot(c->rx_cur) + c->rx_off, got);
        c->rx_off += got;

        // repost the slot only once it is fully consumed
        if (c->rx_off == c->rx_len) {
            if (!c->post_rx(c->rx_cur)) return false;
            c->rx_cur = -1;
        }

        dst += got;
        rem -= got;
    }
    return true;
}

#endif // !GGML_RPC_RDMA_APPLE (Linux RC transport)

#endif // GGML_RPC_RDMA

#ifdef GGML_RPC_ND

struct nd_addr_buf { char s[32]; };

static nd_addr_buf nd_addr_str(const struct sockaddr_in & sa) {
    nd_addr_buf b;
    char ip[INET_ADDRSTRLEN] = "?";
    InetNtopA(AF_INET, (void *)&sa.sin_addr, ip, sizeof(ip));
    snprintf(b.s, sizeof(b.s), "%s:%u", ip, (unsigned)ntohs(sa.sin_port));
    return b;
}

bool socket_t::impl::nd_local_addr(struct sockaddr_in * out) {
    // an explicit override lets the RDMA NIC differ from the one carrying the TCP control channel
    const char * env = nd_socket_addr ? nullptr : std::getenv("GGML_ND_ADDR");
    if (env) {
        memset(out, 0, sizeof(*out));
        out->sin_family = AF_INET;
        if (InetPtonA(AF_INET, env, &out->sin_addr) != 1) {
            GGML_LOG_ERROR("GGML_ND_ADDR is not a valid IPv4 address: %s\n", env);
            return false;
        }
        LOG_DBG("ND local address %s (from GGML_ND_ADDR)\n", nd_addr_str(*out).s);
        return true;
    }
    int len = sizeof(*out);
    if (getsockname(fd, (struct sockaddr *)out, &len) != 0 || out->sin_family != AF_INET) {
        LOG_DBG("ND getsockname on the TCP channel failed, no local address\n");
        return false;
    }
    out->sin_port = 0;
    LOG_DBG("ND local address %s (from the TCP channel)\n", nd_addr_str(*out).s);
    return true;
}

bool socket_t::impl::nd_setup(const struct sockaddr_in & local_addr) {
    auto c = std::make_unique<nd_conn>();
    if (!c->ov.init() || !c->ov_listen.init() || !c->ov_cq.init()) {
        return false;
    }
    c->local = local_addr;

    HRESULT hr = NdOpenAdapter(IID_IND2Adapter, (const struct sockaddr *)&c->local, sizeof(c->local),
                               (void **)&c->adapter);
    if (FAILED(hr)) {
        LOG_DBG("NdOpenAdapter(%s) failed: 0x%08lx\n", nd_addr_str(c->local).s, (unsigned long)hr);
        return false;
    }
    LOG_DBG("ND adapter opened on %s\n", nd_addr_str(c->local).s);
    hr = c->adapter->CreateOverlappedFile(&c->file);
    if (FAILED(hr)) {
        LOG_DBG("ND CreateOverlappedFile failed: 0x%08lx\n", (unsigned long)hr);
        return false;
    }

    ND2_ADAPTER_INFO info = {};
    info.InfoVersion = ND_VERSION_2;
    ULONG cb_info = sizeof(info);
    hr = c->adapter->Query(&info, &cb_info);
    if (FAILED(hr)) {
        LOG_DBG("ND adapter Query failed: 0x%08lx\n", (unsigned long)hr);
        return false;
    }
    LOG_DBG("ND adapter vendor=0x%04x device=0x%04x id=0x%016llx flags=0x%08lx\n",
            (unsigned)info.VendorId, (unsigned)info.DeviceId,
            (unsigned long long)info.AdapterId, (unsigned long)info.AdapterFlags);
    LOG_DBG("ND adapter limits: transfer=%lu inline=%lu reg=%zu sge(init/recv)=%lu/%lu\n",
            (unsigned long)info.MaxTransferLength, (unsigned long)info.MaxInlineDataSize,
            (size_t)info.MaxRegistrationSize,
            (unsigned long)info.MaxInitiatorSge, (unsigned long)info.MaxReceiveSge);
    LOG_DBG("ND adapter depths: rq=%lu iq=%lu cq=%lu\n",
            (unsigned long)info.MaxReceiveQueueDepth, (unsigned long)info.MaxInitiatorQueueDepth,
            (unsigned long)info.MaxCompletionQueueDepth);
    if (info.MaxTransferLength < ND_SLOT || info.MaxReceiveQueueDepth < ND_RX_DEPTH) {
        GGML_LOG_ERROR("ND adapter limits too small (transfer=%lu, rq=%lu)\n",
                       (unsigned long)info.MaxTransferLength, (unsigned long)info.MaxReceiveQueueDepth);
        return false;
    }

    c->tx_slots = std::max(1, std::min<int>(ND_TX_SLOTS, (int) std::min<ULONG>(info.MaxInitiatorQueueDepth, ND_RX_DEPTH) - 1));
    c->tx_base = (uint8_t *)_aligned_malloc(ND_SLOT * (size_t) c->tx_slots, RPC_ND_PAGE_SIZE);
    c->tx_buf = c->tx_base;
    c->rx_buf = (uint8_t *)_aligned_malloc(ND_SLOT * ND_RX_DEPTH, RPC_ND_PAGE_SIZE);
    if (!c->tx_base || !c->rx_buf) {
        return false;
    }

    hr = c->adapter->CreateMemoryRegion(IID_IND2MemoryRegion, c->file, (void **)&c->tx_mr);
    if (FAILED(hr)) {
        return false;
    }
    hr = c->adapter->CreateMemoryRegion(IID_IND2MemoryRegion, c->file, (void **)&c->rx_mr);
    if (FAILED(hr)) {
        return false;
    }
    hr = c->tx_mr->Register(c->tx_base, ND_SLOT * (size_t) c->tx_slots, ND_MR_FLAG_ALLOW_LOCAL_WRITE, &c->ov.ov);
    if (!nd_done(hr, c->tx_mr, &c->ov.ov)) {
        LOG_DBG("ND tx Register failed: 0x%08lx\n", (unsigned long)hr);
        return false;
    }
    hr = c->rx_mr->Register(c->rx_buf, ND_SLOT * ND_RX_DEPTH, ND_MR_FLAG_ALLOW_LOCAL_WRITE, &c->ov.ov);
    if (!nd_done(hr, c->rx_mr, &c->ov.ov)) {
        LOG_DBG("ND rx Register failed: 0x%08lx\n", (unsigned long)hr);
        return false;
    }
    c->tx_token = c->tx_mr->GetLocalToken();
    c->rx_token = c->rx_mr->GetLocalToken();
    LOG_DBG("ND registered tx=%zu B (token 0x%08lx) rx=%zu B (token 0x%08lx)\n",
            ND_SLOT * (size_t)c->tx_slots, (unsigned long)c->tx_token,
            ND_SLOT * (size_t)ND_RX_DEPTH, (unsigned long)c->rx_token);

    const ULONG cq_depth = std::min<ULONG>(info.MaxCompletionQueueDepth, 2 * ND_RX_DEPTH + 8);
    hr = c->adapter->CreateCompletionQueue(IID_IND2CompletionQueue, c->file, cq_depth, 0, 0, (void **)&c->cq);
    if (FAILED(hr)) {
        LOG_DBG("ND CreateCompletionQueue(depth=%lu) failed: 0x%08lx\n", (unsigned long)cq_depth, (unsigned long)hr);
        return false;
    }
    LOG_DBG("ND completion queue created (depth=%lu)\n", (unsigned long)cq_depth);
    const ULONG iq_depth = std::min<ULONG>(info.MaxInitiatorQueueDepth, ND_RX_DEPTH);
    hr = c->adapter->CreateQueuePair(IID_IND2QueuePair, c->cq, c->cq, nullptr,
                                     ND_RX_DEPTH, iq_depth,
                                     1, 1, 0, (void **)&c->qp);
    if (FAILED(hr)) {
        LOG_DBG("ND CreateQueuePair(rq=%d iq=%lu) failed: 0x%08lx\n",
                ND_RX_DEPTH, (unsigned long)iq_depth, (unsigned long)hr);
        return false;
    }
    LOG_DBG("ND queue pair created (rq=%d iq=%lu sge=1)\n", ND_RX_DEPTH, (unsigned long)iq_depth);
    hr = c->adapter->CreateConnector(IID_IND2Connector, c->file, (void **)&c->connector);
    if (FAILED(hr)) {
        LOG_DBG("ND CreateConnector failed: 0x%08lx\n", (unsigned long)hr);
        return false;
    }

    // receives must be posted before the connection is accepted or completed
    for (int i = 0; i < ND_RX_DEPTH; i++) {
        if (!c->post_rx(i)) {
            LOG_DBG("ND initial Receive post failed at slot %d\n", i);
            return false;
        }
    }
    LOG_DBG("ND posted %d receives of %zu B each\n", ND_RX_DEPTH, ND_SLOT);

    nd = std::move(c);
    return true;
}

// tries the adapter behind the TCP channel first, then any other ND capable local address
bool socket_t::impl::nd_setup_any(struct sockaddr_in * chosen) {
    struct sockaddr_in addr = {};
    if (nd_local_addr(&addr) && nd_setup(addr)) {
        *chosen = addr;
        return true;
    }
    nd.reset();
    if (!nd_socket_addr && std::getenv("GGML_ND_ADDR")) {
        // an explicit choice must not be silently overridden
        return false;
    }
    LOG_DBG("ND setup on the TCP-local address failed, scanning ND capable addresses\n");

    SIZE_T cb_list = 0;
    NdQueryAddressList(0, nullptr, &cb_list);
    if (cb_list == 0) {
        LOG_DBG("ND NdQueryAddressList reports no ND capable local addresses\n");
        return false;
    }
    std::vector<uint8_t> raw(cb_list);
    SOCKET_ADDRESS_LIST * list = (SOCKET_ADDRESS_LIST *)raw.data();
    if (FAILED(NdQueryAddressList(0, list, &cb_list))) {
        LOG_DBG("ND NdQueryAddressList failed\n");
        return false;
    }
    LOG_DBG("ND found %d local address(es)\n", list->iAddressCount);
    for (int i = 0; i < list->iAddressCount; i++) {
        const struct sockaddr * sa = list->Address[i].lpSockaddr;
        if (!sa || sa->sa_family != AF_INET) {
            continue;
        }
        memset(&addr, 0, sizeof(addr));
        memcpy(&addr, sa, sizeof(addr));
        addr.sin_port = 0;
        LOG_DBG("ND trying local address %s\n", nd_addr_str(addr).s);
        if (nd_setup(addr)) {
            *chosen = addr;
            return true;
        }
        nd.reset();
    }
    return false;
}

bool socket_t::impl::nd_listen() {
    nd_conn * c = nd.get();

    // the provider binds the CM port with SO_REUSEADDR, so a second server on this host would
    // bind it again and inbound connections would be split between the two listeners at random.
    // a plain bind without SO_REUSEADDR is rejected while another listener holds the port.
    {
        sockfd_t probe = socket(AF_INET, SOCK_STREAM, 0);
        if (probe == INVALID_SOCKET) {
            return false;
        }
        struct sockaddr_in probe_addr = c->local;
        probe_addr.sin_port = htons(ND_CM_PORT);
        const bool taken = bind(probe, (const struct sockaddr *)&probe_addr, sizeof(probe_addr)) != 0;
        closesocket(probe);
        if (taken) {
            LOG_DBG("ND CM port %u already in use on this host, staying on TCP\n", ND_CM_PORT);
            return false;
        }
    }

    HRESULT hr = c->adapter->CreateListener(IID_IND2Listener, c->file, (void **)&c->listener);
    if (FAILED(hr)) {
        LOG_DBG("ND CreateListener failed: 0x%08lx\n", (unsigned long)hr);
        return false;
    }
    // The listener needs the same explicit CM port used by connecting peers.
    struct sockaddr_in listen_addr = c->local;
    listen_addr.sin_port = htons(ND_CM_PORT);
    hr = c->listener->Bind((const struct sockaddr *)&listen_addr, sizeof(listen_addr));
    if (FAILED(hr)) {
        LOG_DBG("ND listener Bind failed: 0x%08lx\n", (unsigned long)hr);
        return false;
    }
    hr = c->listener->Listen(1);
    if (FAILED(hr)) {
        LOG_DBG("ND Listen failed: 0x%08lx\n", (unsigned long)hr);
        return false;
    }
    LOG_DBG("ND listening on %s (CM port %u)\n", nd_addr_str(listen_addr).s, ND_CM_PORT);
    return true;
}

bool socket_t::impl::nd_accept() {
    nd_conn * c = nd.get();

    LOG_DBG("ND waiting for a connection request (timeout %ds)\n", ND_CONNECT_TIMEOUT_S);
    // GetConnectionRequest blocks, so bound the wait in case the peer never dials in
    auto pending = std::async(std::launch::async, [c]() {
        return c->listener->GetConnectionRequest(c->connector, &c->ov_listen.ov);
    });
    if (pending.wait_for(std::chrono::seconds(ND_CONNECT_TIMEOUT_S)) != std::future_status::ready) {
        c->listener->CancelOverlappedRequests();
        pending.wait();
        GGML_LOG_ERROR("ND connection request timed out\n");
        return false;
    }
    HRESULT hr = pending.get();
    if (!nd_done(hr, c->listener, &c->ov_listen.ov)) {
        LOG_DBG("ND GetConnectionRequest failed: 0x%08lx\n", (unsigned long)hr);
        return false;
    }
    struct sockaddr_in peer = {};
    ULONG cb_peer = sizeof(peer);
    if (SUCCEEDED(c->connector->GetPeerAddress((struct sockaddr *)&peer, &cb_peer))) {
        LOG_DBG("ND connection request from %s\n", nd_addr_str(peer).s);
    }
    hr = c->connector->Accept(c->qp, 0, 0, nullptr, 0, &c->ov.ov);
    if (!nd_done(hr, c->connector, &c->ov.ov)) {
        LOG_DBG("ND Accept failed: 0x%08lx\n", (unsigned long)hr);
        return false;
    }
    LOG_DBG("ND connection accepted\n");
    c->connected = true;
    return true;
}

bool socket_t::impl::nd_connect(const struct sockaddr_in & peer_addr) {
    // the NIC that reaches the peer's RDMA address may not be the one carrying the TCP channel
    struct sockaddr_in resolved = {};
    SIZE_T cb_resolved = sizeof(resolved);
    HRESULT hr = NdResolveAddress((const struct sockaddr *)&peer_addr, sizeof(peer_addr),
                                  (struct sockaddr *)&resolved, &cb_resolved);
    if (SUCCEEDED(hr) && resolved.sin_family == AF_INET &&
        resolved.sin_addr.s_addr != nd->local.sin_addr.s_addr) {
        resolved.sin_port = 0;
        LOG_DBG("ND peer %s is reached via %s, reopening the adapter\n",
                nd_addr_str(peer_addr).s, nd_addr_str(resolved).s);
        nd.reset();
        if (!nd_setup(resolved)) {
            return false;
        }
    }

    nd_conn * c = nd.get();
    c->peer = peer_addr;

    hr = c->connector->Bind((const struct sockaddr *)&c->local, sizeof(c->local));
    if (FAILED(hr)) {
        LOG_DBG("ND connector Bind failed: 0x%08lx\n", (unsigned long)hr);
        return false;
    }
    LOG_DBG("ND connecting %s -> %s (CM port %u, timeout %ds)\n",
            nd_addr_str(c->local).s, nd_addr_str(c->peer).s, ND_CM_PORT, ND_CONNECT_TIMEOUT_S);
    // Connect blocks in the provider's TCP-based CM, so bound it the same way nd_accept is bounded
    auto pending = std::async(std::launch::async, [c]() {
        return c->connector->Connect(c->qp, (const struct sockaddr *)&c->peer, sizeof(c->peer),
                                     0, 0, nullptr, 0, &c->ov.ov);
    });
    if (pending.wait_for(std::chrono::seconds(ND_CONNECT_TIMEOUT_S)) != std::future_status::ready) {
        c->connector->CancelOverlappedRequests();
        pending.wait();
        GGML_LOG_ERROR("ND connect timed out\n");
        return false;
    }
    hr = pending.get();
    if (!nd_done(hr, c->connector, &c->ov.ov)) {
        LOG_DBG("ND Connect failed: 0x%08lx\n", (unsigned long)hr);
        return false;
    }
    hr = c->connector->CompleteConnect(&c->ov.ov);
    if (!nd_done(hr, c->connector, &c->ov.ov)) {
        LOG_DBG("ND CompleteConnect failed: 0x%08lx\n", (unsigned long)hr);
        return false;
    }
    LOG_DBG("ND connection established with %s\n", nd_addr_str(c->peer).s);
    c->connected = true;
    return true;
}

bool socket_t::impl::nd_poll(ND2_RESULT * res) {
    nd_conn * c = nd.get();
    uint32_t ready_no_result = 0;
    for (uint64_t s = 0; ; s++) {
        if (c->cq->GetResults(res, 1) == 1) {
            if (FAILED(res->Status)) {
                // the provider reports every error event as a failed send, so the request
                // context is the only reliable way to tell what actually failed
                const int slot = nd_ctx_slot(res->RequestContext);
                const bool receiving = slot >= 0 && slot < ND_RX_DEPTH && res->RequestType == Nd2RequestTypeReceive;
                // ND cancellation can precede TCP EOF during peer teardown. Wait only for this
                // candidate; without independent closure confirmation it remains a hard failure.
                const bool peer_closed = receiving && uint32_t(res->Status) == RPC_ND_REQUEST_CANCELED &&
                    res->BytesTransferred == 0 && tcp_peer_closed(ND_PEER_CLOSE_GRACE_MS);
                if (rpc_nd_receive_peer_closed(receiving, uint32_t(res->Status), res->BytesTransferred, peer_closed)) {
                    c->peer_gone = true;
                    GGML_LOG_INFO("ND peer closed: pending receive canceled\n");
                    return false;
                }
                GGML_LOG_ERROR("ND completion failed: status=0x%08lx type=%d on %s (bytes=%lu)\n",
                               (unsigned long)res->Status, (int)res->RequestType,
                               res->RequestContext == ND_CTX_SEND ? "send" :
                               (slot >= 0 && slot < ND_RX_DEPTH) ? "recv" : "unknown request",
                               (unsigned long)res->BytesTransferred);
                if (slot >= 0 && slot < ND_RX_DEPTH) {
                    GGML_LOG_ERROR("ND   failing recv slot %d of %d\n", slot, ND_RX_DEPTH);
                }
                return false;
            }
            return true;
        }
        if (s < ND_POLL_SPIN) {
            YieldProcessor();
            continue;
        }
        if (!c->notify_armed) {
            HRESULT hr = c->cq->Notify(ND_CQ_NOTIFY_ANY, &c->ov_cq.ov);
            // ND_PENDING has success severity, so it must be tested before SUCCEEDED/FAILED
            if (hr == ND_PENDING) {
                c->notify_armed = true;
            } else if (FAILED(hr)) {
                GGML_LOG_ERROR("ND CQ Notify failed: 0x%08lx\n", (unsigned long)hr);
                return false;
            } else {
                // the queue claims to be non-empty yet yields nothing, so spinning here would
                // never end; bail out rather than burn a core forever
                if (++ready_no_result > ND_MAX_EMPTY_NOTIFY) {
                    GGML_LOG_ERROR("ND CQ reports ready but returns no completion, giving up\n");
                    return false;
                }
                s = 0;
                continue;
            }
        }
        // the provider cannot cancel a pending notify, so keep waiting on the same request
        // and only bound how long we sleep before checking whether the peer is still there
        const DWORD w = WaitForSingleObject(c->ov_cq.ov.hEvent, ND_POLL_TICK_MS);
        if (w == WAIT_TIMEOUT) {
            if (tcp_peer_closed()) {
                LOG_DBG("ND peer dropped the control channel\n");
                return false;
            }
            continue;
        }
        if (w != WAIT_OBJECT_0) {
            GGML_LOG_ERROR("ND CQ wait failed: %lu\n", (unsigned long)GetLastError());
            return false;
        }
        c->notify_armed = false;
        HRESULT hr = c->cq->GetOverlappedResult(&c->ov_cq.ov, FALSE);
        if (FAILED(hr)) {
            GGML_LOG_ERROR("ND CQ notify result failed: 0x%08lx\n", (unsigned long)hr);
            return false;
        }
        s = 0;
    }
}

// consumes exactly one completion and routes it to the send, ack or data path
bool socket_t::impl::nd_step() {
    nd_conn * c = nd.get();
    ND2_RESULT res = {};
    if (!nd_poll(&res)) {
        return false;
    }
    const uintptr_t context = (uintptr_t)res.RequestContext;
    if (context >= (uintptr_t)ND_CTX_SEND && context < (uintptr_t)ND_CTX_SEND + (uintptr_t)c->tx_slots) {
        const int slot = (int)(context - (uintptr_t)ND_CTX_SEND);
        c->tx_busy &= ~(1u << slot);
        return true;
    }
    const int slot = nd_ctx_slot(res.RequestContext);
    if (slot < 0 || slot >= ND_RX_DEPTH) {
        GGML_LOG_ERROR("ND completion with unknown context\n");
        return false;
    }
    if (res.BytesTransferred != ND_SLOT) {
        GGML_LOG_ERROR("ND invalid frame length: %lu, expected %zu\n", (unsigned long)res.BytesTransferred, ND_SLOT);
        return false;
    }
    nd_msg_hdr hdr = {};
    memcpy(&hdr, c->rx_slot(slot), sizeof(hdr));
    if (hdr.magic != ND_MSG_MAGIC) {
        GGML_LOG_ERROR("ND framing lost (magic 0x%08x)\n", hdr.magic);
        return false;
    }
    if ((hdr.type == ND_MSG_ACK || hdr.type == ND_MSG_BYE) && hdr.len != 0) {
        GGML_LOG_ERROR("ND invalid control payload length: %u\n", hdr.len);
        return false;
    }
    if (hdr.type == ND_MSG_BYE) {
        LOG_DBG("ND peer closed the connection\n");
        c->peer_gone = true;
        return false;
    }
    if (hdr.type == ND_MSG_ACK) {
        c->ack_pending++;
        return c->post_rx(slot);
    }
    if (hdr.type != ND_MSG_DATA || hdr.len == 0 || hdr.len > ND_PAYLOAD) {
        GGML_LOG_ERROR("ND bad message (type=%u len=%u)\n", hdr.type, hdr.len);
        return false;
    }
    c->rx_ready.push_back({ slot, hdr.len, 0 });
    return true;
}

// Reusing a registered slot before its local Send completion would overwrite data in flight.
bool socket_t::impl::nd_wait_tx() {
    nd_conn * c = nd.get();
    const uint32_t bit = 1u << c->tx_cur;
    while (c->tx_busy & bit) {
        if (!nd_step()) {
            return false;
        }
    }
    return true;
}

bool socket_t::impl::nd_post_send(size_t len, bool wait, bool sending_bye) {
    nd_conn * c = nd.get();
    if (!nd_wait_tx()) {
        return false;
    }
    if (!rpc_nd_prepare_frame(c->tx_buf, len)) {
        GGML_LOG_ERROR("ND invalid outgoing frame length: %zu\n", len);
        return false;
    }
    ND2_SGE sge = {};
    sge.Buffer            = c->tx_buf;
    sge.BufferLength      = (ULONG)ND_SLOT;
    sge.MemoryRegionToken = c->tx_token;

    const int slot = c->tx_cur;
    void * const context = (void *)((uintptr_t)ND_CTX_SEND + (uintptr_t)slot);
    c->tx_busy |= 1u << slot;
    const HRESULT send_hr = c->qp->Send(context, &sge, 1, 0);
    if (FAILED(send_hr)) {
        c->tx_busy &= ~(1u << slot);
        if (rpc_nd_bye_already_closed(sending_bye, uint32_t(send_hr))) {
            c->peer_gone = true;
            GGML_LOG_INFO("ND peer already closed during BYE\n");
            return false;
        }
        GGML_LOG_ERROR("ND Send post failed hr=0x%08lx\n", (unsigned long)send_hr);
        return false;
    }
    c->tx_cur = (c->tx_cur + 1) % c->tx_slots;
    c->tx_buf = c->tx_base + (size_t)c->tx_cur * ND_SLOT;
    if (!wait) {
        return true;
    }
    while (c->tx_busy & (1u << slot)) {
        if (!nd_step()) {
            return false;
        }
    }
    return true;
}

bool socket_t::impl::nd_send_ack() {
    nd_conn * c = nd.get();
    if (!nd_wait_tx()) {
        return false;
    }
    const nd_msg_hdr hdr = { ND_MSG_MAGIC, ND_MSG_ACK, 0, c->tx_seq++ };
    memcpy(c->tx_buf, &hdr, sizeof(hdr));
    return nd_post_send(sizeof(hdr), c->tx_slots == 1);
}

// The provider raises no completion and no notification when a peer disconnects, so an
// explicit bye is what lets the other side leave its completion queue wait promptly.
// It rides in the slot ND_WINDOW keeps spare, so it needs no flow control of its own.
bool socket_t::impl::nd_send_bye() {
    nd_conn * c = nd.get();
    if (!nd_wait_tx()) {
        return false;
    }
    const nd_msg_hdr hdr = { ND_MSG_MAGIC, ND_MSG_BYE, 0, c->tx_seq++ };
    memcpy(c->tx_buf, &hdr, sizeof(hdr));
    return nd_post_send(sizeof(hdr), true, true);
}

bool socket_t::impl::nd_flush() {
    nd_conn * c = nd.get();
    if (c->tx_fill == 0) {
        return true;
    }
    if (c->tx_since_ack >= ND_WINDOW) {
        while (c->ack_pending == 0) {
            if (!nd_step()) {
                return false;
            }
        }
        c->ack_pending--;
        c->tx_since_ack = 0;
    }
    const nd_msg_hdr hdr = { ND_MSG_MAGIC, ND_MSG_DATA, (uint32_t)c->tx_fill, c->tx_seq++ };
    memcpy(c->tx_buf, &hdr, sizeof(hdr));
    const size_t len = sizeof(hdr) + c->tx_fill;
    c->tx_fill = 0;
    if (!nd_post_send(len, !c->async_send)) {
        return false;
    }
    c->tx_since_ack++;
    return true;
}

bool socket_t::impl::nd_send(const void * data, size_t size) {
    nd_conn * c = nd.get();
    const uint8_t * src = (const uint8_t *)data;
    size_t rem = size;
    while (rem > 0) {
        if (c->tx_fill == ND_PAYLOAD && !nd_flush()) {
            return false;
        }
        if (c->tx_fill == 0 && !nd_wait_tx()) { // about to stage into tx_buf
            return false;
        }
        const size_t take = std::min(rem, ND_PAYLOAD - c->tx_fill);
        memcpy(c->tx_buf + sizeof(nd_msg_hdr) + c->tx_fill, src, take);
        c->tx_fill += take;
        src += take;
        rem -= take;
    }
    if (cork_depth == 0) {
        return nd_flush();
    }
    return true;
}

bool socket_t::impl::nd_recv(void * data, size_t size) {
    nd_conn * c = nd.get();
    // a staged request has to reach the peer before we block waiting for its reply
    if (!nd_flush()) {
        return false;
    }
    uint8_t * dst = (uint8_t *)data;
    size_t rem = size;
    while (rem > 0) {
        uint32_t idle_steps = 0;
        while (c->rx_ready.empty()) {
            if (!nd_step()) {
                return false;
            }
            // completions that never turn into payload mean the queue is replaying
            // something stale; without this the loop would spin until the peer gives up
            if (++idle_steps > ND_MAX_IDLE_STEPS) {
                GGML_LOG_ERROR("ND consumed %u completions without receiving data\n", idle_steps);
                return false;
            }
        }
        nd_rx_item & it = c->rx_ready.front();
        const size_t take = std::min((size_t)(it.len - it.off), rem);
        memcpy(dst, c->rx_slot(it.slot) + sizeof(nd_msg_hdr) + it.off, take);
        dst += take;
        rem -= take;
        it.off += (uint32_t)take;
        if (it.off == it.len) {
            const int slot = it.slot;
            c->rx_ready.pop_front();
            // Return a slot only after consuming its payload, and before returning credit.
            if (!c->post_rx(slot)) {
                return false;
            }
            if (++c->rx_since_ack >= ND_WINDOW) {
                c->rx_since_ack = 0;
                if (!nd_send_ack()) {
                    return false;
                }
            }
        }
    }
    return true;
}

#endif // GGML_RPC_ND

bool socket_t::impl::send_data(const void * data, size_t size) {
    LOG_DBG3("[%s] transport: %s, size: %s\n", __func__, use_rdma ? "RDMA" : "TCP", rpc_log_format_size(size).c_str());
#ifdef GGML_RPC_RDMA_APPLE
    if (use_rdma) {
        return rdma->send(data, size) && (cork_depth != 0 || rdma->flush());
    }
#elif defined(GGML_RPC_RDMA)
    if (use_rdma) {
        return rdma_send(data, size);
    }
#endif
#ifdef GGML_RPC_ND
    if (use_nd) {
        return nd_send(data, size);
    }
#endif
    size_t bytes_sent = 0;
    while (bytes_sent < size) {
        size_t size_to_send = std::min(size - bytes_sent, MAX_CHUNK_SIZE);
        ssize_t n = send(fd, (const char *)data + bytes_sent, size_to_send, 0);
        if (n <= 0) {
            LOG_ERROR("send failed (bytes_sent=%zu, size_to_send=%zu)\n",
                           bytes_sent, size_to_send);
            return false;
        }
        bytes_sent += (size_t)n;
    }
    return true;
}

bool socket_t::impl::recv_data(void * data, size_t size) {
    LOG_DBG3("[%s] transport: %s, size: %s\n", __func__, use_rdma ? "RDMA" : "TCP", rpc_log_format_size(size).c_str());
#ifdef GGML_RPC_RDMA_APPLE
    if (use_rdma) {
        return rdma->recv(data, size);
    }
#elif defined(GGML_RPC_RDMA)
    if (use_rdma) {
        return rdma_recv(data, size);
    }
#endif
#ifdef GGML_RPC_ND
    if (use_nd) {
        return nd_recv(data, size);
    }
#endif
    size_t bytes_recv = 0;
    while (bytes_recv < size) {
        size_t size_to_recv = std::min(size - bytes_recv, MAX_CHUNK_SIZE);
        ssize_t n = recv(fd, (char *)data + bytes_recv, size_to_recv, 0);
        if (n < 0) {
            LOG_ERROR("recv failed (bytes_recv=%zu, size_to_recv=%zu)\n",
                           bytes_recv, size_to_recv);
            return false;
        }
        if (n == 0) {
            LOG_WARN("recv returned 0 (peer closed?)\n");
            return false;
        }
        bytes_recv += (size_t)n;
    }
    return true;
}

void socket_t::impl::cork() {
    ++cork_depth;
}

bool socket_t::impl::uncork() {
    if (cork_depth > 0 && --cork_depth > 0) {
        return true;
    }
    return flush();
}

void socket_t::impl::get_caps(uint8_t * local_caps) {
    memset(local_caps, 0, RPC_CONN_CAPS_SIZE);
#ifdef GGML_RPC_RDMA
    if (std::getenv("GGML_RPC_NO_RDMA")) {
        return;
    }
#  ifdef GGML_RPC_RDMA_APPLE
    auto target_gid = rdma_build_target_gid();
    if (target_gid) {
        rdma = apple_rdma::probe(fd, target_gid->data(), local_caps);
    }
    if (!rdma) {
        LOG_DBG2("[%s] RDMA probe failed, continuing with TCP\n", __func__);
    }
#  else
    rdma_local = {};
    if (rdma_probe()) {
        rdma_caps rc = {};
        rc.qpn = rdma_local.qpn;
        rc.psn = rdma_local.psn;
        memcpy(rc.gid, rdma_local.gid, RDMA_GID_SIZE);
        memcpy(local_caps, &rc, sizeof(rc));
    } else {
        rdma.reset();
        LOG_DBG2("[%s] RDMA probe failed, continuing with TCP\n", __func__);
    }
#  endif
#endif // GGML_RPC_RDMA
#ifdef GGML_RPC_ND
    struct sockaddr_in addr = {};
    LOG_DBG("ND negotiating as %s\n", is_server ? "server" : "client");
    if (!nd_setup_any(&addr)) {
        LOG_DBG("ND no usable adapter, offering TCP only\n");
        nd.reset();
        return;
    }
    // only the server advertises an address; the client just signals that it can dial in
    if (is_server && !nd_listen()) {
        nd.reset();
        return;
    }
    nd_caps nc = {};
    nc.magic = ND_CAPS_MAGIC;
    nc.ipv4  = is_server ? (uint32_t)addr.sin_addr.s_addr : 0;
    memcpy(local_caps, &nc, sizeof(nc));
    LOG_DBG("ND offering NetworkDirect (advertised address %s)\n",
            is_server ? nd_addr_str(addr).s : "none, client dials out");
#endif // GGML_RPC_ND
}

void socket_t::impl::update_caps(const uint8_t * remote_caps) {
#ifdef GGML_RPC_RDMA
    // a peer that has no RDMA advertises all-zero caps and takes no further part
    // in the negotiation, so drop to TCP without reporting a failure
    bool remote_rdma = false;
    for (size_t i = 0; i < RPC_CONN_CAPS_SIZE; i++) {
        remote_rdma |= remote_caps[i] != 0;
    }
    if (!rdma || !remote_rdma) {
        if (rdma && !remote_rdma) {
            LOG_WARN("[%s] peer does not support RDMA, continuing with TCP\n", __func__);
        }
        rdma.reset();
        return;
    }
#  ifdef GGML_RPC_RDMA_APPLE
    bool activated = rdma->activate(remote_caps);
#  else
    rdma_caps rc = {};
    memcpy(&rc, remote_caps, sizeof(rc));
    bool activated = rdma_activate(rc.qpn, rc.psn, rc.gid);
#  endif
    if (activated) {
        use_rdma = true;
    } else {
        LOG_WARN("RDMA activate failed, staying on TCP\n");
        rdma.reset();
    }
#elif defined(GGML_RPC_ND)
    if (!nd) {
        return;
    }
    nd_caps nc = {};
    memcpy(&nc, remote_caps, sizeof(nc));
    if (nc.reserved0 != 0 || nc.magic != ND_CAPS_MAGIC) {
        LOG_DBG("ND peer did not offer NetworkDirect, staying on TCP\n");
        nd.reset();
        return;
    }
    bool ok;
    if (is_server) {
        ok = nd_accept();
    } else {
        struct sockaddr_in peer_addr = {};
        peer_addr.sin_family      = AF_INET;
        peer_addr.sin_addr.s_addr = nc.ipv4;
        peer_addr.sin_port        = htons(ND_CM_PORT);
        ok = nc.ipv4 != 0 && nd_connect(peer_addr);
    }
    if (ok) {
        use_nd = true;
        nd->async_send = nd_async_send;
        GGML_LOG_INFO("NetworkDirect activated: window=%d rx_depth=%d chunk=%zu KiB\n",
                      ND_WINDOW, ND_RX_DEPTH, ND_PAYLOAD / 1024);
    } else {
        GGML_LOG_ERROR("NetworkDirect setup failed, staying on TCP\n");
        nd.reset();
    }
#else
    (void)remote_caps;
#endif // GGML_RPC_RDMA
}

bool socket_t::impl::flush() {
#ifdef GGML_RPC_ND
    if (use_nd) {
        return nd_flush();
    }
#endif
#ifdef GGML_RPC_RDMA_APPLE
    if (use_rdma) {
        return rdma->flush();
    }
#endif
    return true;
}

/////////////////////////////////////////////////////////////////////////////

socket_t::socket_t(std::unique_ptr<impl> p) : pimpl(std::move(p)) {}

socket_t::~socket_t() = default;

bool socket_t::send_data(const void * data, size_t size) {
    return pimpl->send_data(data, size);
}

bool socket_t::recv_data(void * data, size_t size) {
    return pimpl->recv_data(data, size);
}

bool socket_t::flush() {
    return pimpl->flush();
}

void socket_t::cork() {
    pimpl->cork();
}

bool socket_t::uncork() {
    return pimpl->uncork();
}

void socket_t::get_caps(uint8_t * local_caps) {
    return pimpl->get_caps(local_caps);
}

void socket_t::update_caps(const uint8_t * remote_caps) {
    return pimpl->update_caps(remote_caps);
}

const char * socket_t::transport_name() const {
#ifdef GGML_RPC_ND
    if (pimpl->use_nd) {
        return "NetworkDirect";
    }
#endif
    return pimpl->use_rdma ? "RDMA" : "TCP";
}

void socket_t::use_socket_nd_addr() {
    pimpl->nd_socket_addr = true;
}

void socket_t::set_async_send(bool enable) {
#ifdef GGML_RPC_ND
    pimpl->nd_async_send = enable;
    if (pimpl->nd) {
        if (!enable && !pimpl->nd_wait_tx()) {
            GGML_LOG_ERROR("ND send completion failed while leaving async mode\n");
        }
        pimpl->nd->async_send = enable;
    }
#else
    GGML_UNUSED(enable);
#endif
}

bool socket_t::nd_active() const {
#ifdef GGML_RPC_ND
    return pimpl->use_nd;
#else
    return false;
#endif
}

static bool is_valid_fd(sockfd_t sockfd) {
#ifdef _WIN32
    return sockfd != INVALID_SOCKET;
#else
    return sockfd >= 0;
#endif
}

static bool set_no_delay(sockfd_t sockfd) {
    int flag = 1;
    // set TCP_NODELAY to disable Nagle's algorithm
    int ret = setsockopt(sockfd, IPPROTO_TCP, TCP_NODELAY, (char *)&flag, sizeof(int));
    return ret == 0;
}

static bool set_reuse_addr(sockfd_t sockfd) {
    int flag = 1;
    int ret = setsockopt(sockfd, SOL_SOCKET, SO_REUSEADDR, (char *)&flag, sizeof(int));
    return ret == 0;
}

socket_ptr socket_t::accept() {
    auto client_socket_fd = ::accept(pimpl->fd, NULL, NULL);
    if (!is_valid_fd(client_socket_fd)) {
        return nullptr;
    }
    if (!set_no_delay(client_socket_fd)) {
        LOG_ERROR("Failed to set TCP_NODELAY\n");
        return nullptr;
    }
    LOG_DBG("[%s] accepted client connection\n", __func__);
    return socket_ptr(new socket_t(std::make_unique<impl>(client_socket_fd, /*is_server =*/ true)));
}

socket_ptr socket_t::create_server(const char * host, int port) {
    auto sockfd = socket(AF_INET, SOCK_STREAM, 0);
    if (!is_valid_fd(sockfd)) {
        return nullptr;
    }
    if (!set_reuse_addr(sockfd)) {
        LOG_ERROR("Failed to set SO_REUSEADDR\n");
        return nullptr;
    }
    if (inet_addr(host) == INADDR_NONE) {
        LOG_ERROR("Invalid host address: %s\n", host);
        return nullptr;
    }
    struct sockaddr_in serv_addr;
    serv_addr.sin_family = AF_INET;
    serv_addr.sin_addr.s_addr = inet_addr(host);
    serv_addr.sin_port = htons(port);

    if (bind(sockfd, (struct sockaddr *) &serv_addr, sizeof(serv_addr)) < 0) {
        return nullptr;
    }
    if (listen(sockfd, 1) < 0) {
        return nullptr;
    }
    LOG_DBG("[%s] listening on %s:%d\n", __func__, host, port);
    return socket_ptr(new socket_t(std::make_unique<impl>(sockfd)));
}

socket_ptr socket_t::accept_one(const char * host, int port, int timeout_ms) {
    auto server = create_server(host, port);
    if (server == nullptr) {
        GGML_LOG_ERROR("Failed to listen on %s:%d\n", host, port);
        return nullptr;
    }
    fd_set fds;
    FD_ZERO(&fds);
    FD_SET(server->pimpl->fd, &fds);
    struct timeval tv;
    tv.tv_sec  = timeout_ms / 1000;
    tv.tv_usec = (timeout_ms % 1000) * 1000;
    if (select((int) server->pimpl->fd + 1, &fds, nullptr, nullptr, &tv) <= 0) {
        GGML_LOG_ERROR("No connection on %s:%d within %d ms\n", host, port, timeout_ms);
        return nullptr;
    }
    return server->accept();
}

socket_ptr socket_t::connect(const char * host, int port) {
    auto sockfd = socket(AF_INET, SOCK_STREAM, 0);
    if (!is_valid_fd(sockfd)) {
        return nullptr;
    }
    // owned from here on, so failed attempts (mesh peers retry) do not leak descriptors
    socket_ptr sock(new socket_t(std::make_unique<impl>(sockfd)));
    if (!set_no_delay(sockfd)) {
        LOG_ERROR("Failed to set TCP_NODELAY\n");
        return nullptr;
    }
    struct sockaddr_in addr;
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    struct hostent * server = gethostbyname(host);
    if (server == NULL) {
        LOG_ERROR("Cannot resolve host '%s'\n", host);
        return nullptr;
    }
    memcpy(&addr.sin_addr.s_addr, server->h_addr, server->h_length);
    if (::connect(sockfd, (struct sockaddr *)&addr, sizeof(addr)) < 0) {
        return nullptr;
    }
    LOG_DBG("[%s] connected to %s:%d\n", __func__, host, port);
    return sock;
}

#ifdef _WIN32
static std::mutex g_rpc_transport_mu;
static bool g_rpc_transport_wsa_started = false;
#endif

bool rpc_transport_init() {
#ifdef _WIN32
    std::lock_guard<std::mutex> lock(g_rpc_transport_mu);
    if (g_rpc_transport_wsa_started) {
        return true;
    }
    WSADATA wsaData;
    int res = WSAStartup(MAKEWORD(2, 2), &wsaData);
    if (res != 0) {
        return false;
    }
#ifdef GGML_RPC_ND
    HRESULT hr = NdStartup();
    if (FAILED(hr)) {
        GGML_LOG_ERROR("NdStartup failed: 0x%08lx, NetworkDirect unavailable\n", (unsigned long)hr);
    } else {
        LOG_DBG("NdStartup ok\n");
    }
#endif
    g_rpc_transport_wsa_started = true;
    return true;
#else
    return true;
#endif
}

void rpc_raise_thread_priority() {
#ifdef _WIN32
    if (!SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS) ||
        !SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST)) {
        GGML_LOG_WARN("could not raise scheduling priority: %lu\n", (unsigned long)GetLastError());
    }
#endif
}

void rpc_transport_shutdown() {
#ifdef _WIN32
    std::lock_guard<std::mutex> lock(g_rpc_transport_mu);
    if (!g_rpc_transport_wsa_started) {
        return;
    }
#ifdef GGML_RPC_ND
    NdCleanup();
#endif
    WSACleanup();
    g_rpc_transport_wsa_started = false;
#endif
}
