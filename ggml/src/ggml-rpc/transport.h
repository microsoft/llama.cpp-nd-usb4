#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>

struct socket_t;
typedef std::shared_ptr<socket_t> socket_ptr;

static constexpr size_t MAX_CHUNK_SIZE = 1024ull * 1024ull * 1024ull; // 1 GiB
static constexpr size_t RPC_CONN_CAPS_SIZE = 24;
static constexpr size_t RPC_ND_PAGE_SIZE = 4096;
static constexpr size_t RPC_ND_FRAME_SIZE = 32 * 1024;
static constexpr size_t RPC_ND_FRAME_HEADER_SIZE = 4 * sizeof(uint32_t);
static constexpr uint32_t RPC_ND_CONNECTION_INVALID = 0xc000023aU;
static constexpr uint32_t RPC_ND_REQUEST_CANCELED = 0xc0000120U;

static constexpr size_t rpc_nd_page_aligned_size(size_t bytes) {
    return (bytes + RPC_ND_PAGE_SIZE - 1) & ~(RPC_ND_PAGE_SIZE - 1);
}

static inline bool rpc_nd_prepare_frame(void * buffer, size_t bytes) {
    if (bytes < RPC_ND_FRAME_HEADER_SIZE || bytes > RPC_ND_FRAME_SIZE) {
        return false;
    }
    std::memset(static_cast<uint8_t *>(buffer) + bytes, 0, RPC_ND_FRAME_SIZE - bytes);
    return true;
}

static inline bool rpc_nd_bye_already_closed(bool sending_bye, uint32_t status) {
    return sending_bye && status == RPC_ND_CONNECTION_INVALID;
}

static inline bool rpc_nd_receive_peer_closed(bool receiving, uint32_t status, size_t bytes, bool peer_closed) {
    return receiving && status == RPC_ND_REQUEST_CANCELED && bytes == 0 && peer_closed;
}

struct socket_t {
    ~socket_t();

    bool send_data(const void * data, size_t size);
    bool recv_data(void * data, size_t size);
    // Must be called at every message boundary: the RDMA transport coalesces
    // writes into fixed-size frames and posts the trailing partial frame only
    // here. No-op on TCP.
    bool flush();

    void cork();
    bool uncork();

    socket_ptr accept();

    void get_caps(uint8_t * local_caps);
    void update_caps(const uint8_t * remote_caps);
    const char * transport_name() const;

    // Mesh peer links: pick the NetworkDirect adapter from this socket's own local address,
    // ignoring GGML_ND_ADDR (which names the adapter of the coordinator link).
    void use_socket_nd_addr();
    // NetworkDirect data sends return once posted instead of waiting for their completion,
    // so sends on several links overlap; the next use of the send buffer reaps it.
    void set_async_send(bool enable);
    bool nd_active() const;

    static socket_ptr create_server(const char * host, int port);
    static socket_ptr connect(const char * host, int port);
    // Listens on host:port for a single connection, waiting at most timeout_ms.
    static socket_ptr accept_one(const char * host, int port, int timeout_ms);

private:
    struct impl;
    explicit socket_t(std::unique_ptr<impl> p);
    std::unique_ptr<impl> pimpl;
};

bool rpc_transport_init();
void rpc_transport_shutdown();

// Raises the process and calling thread scheduling priority (Windows only; no-op elsewhere).
void rpc_raise_thread_priority();
