#include "ggml-rpc.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"
#include "ggml-cpp.h"
#include "transport.h"
#include "log.h"
#include "rpc-graph-cache.h"

#include <array>
#include <chrono>
#include <cinttypes>
#include <optional>
#include <string>
#include <thread>
#include <vector>
#include <queue>
#include <condition_variable>
#include <future>
#include <memory>
#include <functional>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <algorithm>
#include <atomic>
#if defined(__clang__) && (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#ifdef _WIN32
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif


namespace fs = std::filesystem;

// macro for nicer error messages on server crash
#define RPC_STATUS_ASSERT(x) if (!(x)) GGML_ABORT("Remote RPC server crashed or returned malformed response")

// all RPC structures must be packed
#pragma pack(push, 1)
// ggml_tensor is serialized into rpc_tensor
struct rpc_tensor {
    uint64_t id;
    uint32_t type;
    uint64_t buffer;
    uint32_t ne[GGML_MAX_DIMS];
    uint32_t nb[GGML_MAX_DIMS];
    uint32_t op;
    int32_t  op_params[GGML_MAX_OP_PARAMS / sizeof(int32_t)];
    int32_t  flags;
    uint64_t src[GGML_MAX_SRC];
    uint64_t view_src;
    uint64_t view_offs;
    uint64_t data;
    char name[GGML_MAX_NAME];

    int32_t use_count;
};

static_assert(sizeof(rpc_tensor) % 8 == 0, "rpc_tensor size must be multiple of 8");

// RPC commands
enum rpc_cmd {
    RPC_CMD_ALLOC_BUFFER = 0,
    RPC_CMD_GET_ALIGNMENT,
    RPC_CMD_GET_MAX_SIZE,
    RPC_CMD_BUFFER_GET_BASE,
    RPC_CMD_FREE_BUFFER,
    RPC_CMD_BUFFER_CLEAR,
    RPC_CMD_SET_TENSOR,
    RPC_CMD_SET_TENSOR_HASH,
    RPC_CMD_GET_TENSOR,
    RPC_CMD_COPY_TENSOR,
    RPC_CMD_GRAPH_COMPUTE,
    RPC_CMD_GET_DEVICE_MEMORY,
    RPC_CMD_INIT_TENSOR,
    RPC_CMD_GET_ALLOC_SIZE,
    RPC_CMD_HELLO,
    RPC_CMD_DEVICE_COUNT,
    RPC_CMD_GRAPH_RECOMPUTE,
    RPC_CMD_MEMSET_TENSOR,
    RPC_CMD_SET_TENSOR_2D,
    RPC_CMD_GET_TENSOR_2D,
    RPC_CMD_COMM_INIT,
    RPC_CMD_COMM_ALLREDUCE,
    RPC_CMD_COMM_FREE,
    RPC_CMD_MESH_INIT,
    RPC_CMD_GRAPH_COMPUTE_SEQ,
    RPC_CMD_NONE,
    RPC_CMD_COUNT,
};

static_assert(RPC_CMD_HELLO == 14, "RPC_CMD_HELLO must be always 14");
static_assert(RPC_CMD_MESH_INIT == 23 && RPC_CMD_GRAPH_COMPUTE_SEQ == 24, "private v128.4 mesh command IDs");

static const char * rpc_cmd_name(enum rpc_cmd cmd) {
    switch (cmd) {
        case RPC_CMD_ALLOC_BUFFER:      return "ALLOC_BUFFER";
        case RPC_CMD_GET_ALIGNMENT:     return "GET_ALIGNMENT";
        case RPC_CMD_GET_MAX_SIZE:      return "GET_MAX_SIZE";
        case RPC_CMD_BUFFER_GET_BASE:   return "BUFFER_GET_BASE";
        case RPC_CMD_FREE_BUFFER:       return "FREE_BUFFER";
        case RPC_CMD_BUFFER_CLEAR:      return "BUFFER_CLEAR";
        case RPC_CMD_SET_TENSOR:        return "SET_TENSOR";
        case RPC_CMD_SET_TENSOR_HASH:   return "SET_TENSOR_HASH";
        case RPC_CMD_GET_TENSOR:        return "GET_TENSOR";
        case RPC_CMD_COPY_TENSOR:       return "COPY_TENSOR";
        case RPC_CMD_GRAPH_COMPUTE:     return "GRAPH_COMPUTE";
        case RPC_CMD_GET_DEVICE_MEMORY: return "GET_DEVICE_MEMORY";
        case RPC_CMD_INIT_TENSOR:       return "INIT_TENSOR";
        case RPC_CMD_GET_ALLOC_SIZE:    return "GET_ALLOC_SIZE";
        case RPC_CMD_HELLO:             return "HELLO";
        case RPC_CMD_DEVICE_COUNT:      return "DEVICE_COUNT";
        case RPC_CMD_GRAPH_RECOMPUTE:   return "GRAPH_RECOMPUTE";
        case RPC_CMD_MEMSET_TENSOR:     return "MEMSET_TENSOR";
        case RPC_CMD_SET_TENSOR_2D:     return "SET_TENSOR_2D";
        case RPC_CMD_GET_TENSOR_2D:     return "GET_TENSOR_2D";
        case RPC_CMD_COMM_INIT:         return "COMM_INIT";
        case RPC_CMD_COMM_ALLREDUCE:    return "COMM_ALLREDUCE";
        case RPC_CMD_COMM_FREE:         return "COMM_FREE";
        case RPC_CMD_MESH_INIT:         return "MESH_INIT";
        case RPC_CMD_GRAPH_COMPUTE_SEQ: return "GRAPH_COMPUTE_SEQ";
        case RPC_CMD_NONE:              return "NONE";
        default:                        return "UNKNOWN";
    }
}

// Try RPC_CMD_SET_TENSOR_HASH first when data size is larger than this threshold
const size_t HASH_THRESHOLD = 10 * 1024 * 1024;

struct rpc_msg_hello_req {
    uint8_t conn_caps[RPC_CONN_CAPS_SIZE];
    uint64_t graph_cache_tag;
    uint64_t tensor_overhead;
    uint64_t graph_overhead;
};

// server feature flags in rpc_msg_hello_rsp::flags
enum rpc_dispatcher_flags : uint8_t {
    RPC_DISPATCHER_FLAGS_SEND_TENSOR_HASH = 1 << 0, // client should try SET_TENSOR_HASH before sending tensor data
};

struct rpc_msg_hello_rsp {
    uint8_t major;
    uint8_t minor;
    uint8_t patch;
    uint8_t flags;
    uint8_t conn_caps[RPC_CONN_CAPS_SIZE];
    uint64_t graph_cache_tag;
};

struct rpc_msg_device_count_rsp {
    uint32_t device_count;
};

struct rpc_msg_get_alloc_size_req {
    uint32_t   device;
    rpc_tensor tensor;
    rpc_tensor srcs[GGML_MAX_SRC];
};

struct rpc_msg_get_alloc_size_rsp {
    uint64_t alloc_size;
};

struct rpc_msg_init_tensor_req {
    rpc_tensor tensor;
};

struct rpc_msg_alloc_buffer_req {
    uint32_t device;
    uint64_t size;
};

struct rpc_msg_alloc_buffer_rsp {
    uint64_t remote_ptr;
    uint64_t remote_size;
};

struct rpc_msg_get_alignment_req {
    uint32_t device;
};

struct rpc_msg_get_alignment_rsp {
    uint64_t alignment;
};

struct rpc_msg_get_max_size_req {
    uint32_t device;
};

struct rpc_msg_get_max_size_rsp {
    uint64_t max_size;
};

struct rpc_msg_buffer_get_base_req {
    uint64_t remote_ptr;
};

struct rpc_msg_buffer_get_base_rsp {
    uint64_t base_ptr;
};

struct rpc_msg_free_buffer_req {
    uint64_t remote_ptr;
};

struct rpc_msg_buffer_clear_req {
    uint64_t remote_ptr;
    uint8_t value;
};

struct rpc_msg_memset_tensor_req {
    rpc_tensor tensor;
    uint64_t offset;
    uint64_t size;
    uint8_t value;
};

struct rpc_msg_set_tensor_hash_req {
    rpc_tensor tensor;
    uint64_t offset;
    uint64_t hash;
};

struct rpc_msg_set_tensor_hash_rsp {
    uint8_t result;
};

struct rpc_msg_get_tensor_req {
    rpc_tensor tensor;
    uint64_t offset;
    uint64_t size;
};

struct rpc_msg_copy_tensor_req {
    rpc_tensor src;
    rpc_tensor dst;
};

struct rpc_msg_copy_tensor_rsp {
    uint8_t result;
};

struct rpc_msg_get_device_memory_req {
    uint32_t device;
};

struct rpc_msg_get_device_memory_rsp {
    uint64_t free_mem;
    uint64_t total_mem;
};

struct rpc_msg_graph_recompute_req {
    uint32_t device;
    uint64_t uid;
};

struct rpc_msg_get_tensor_2d_req {
    rpc_tensor tensor;
    uint64_t offset;
    uint64_t size;
    uint64_t n_copies;
    uint64_t stride;
};

struct rpc_msg_comm_init_req {
    uint32_t device;
    uint32_t rank;
    uint32_t world;
    uint32_t port;      // rank 0: port to listen on; rank > 0: rank 0's comm port
    char     host[64];  // rank > 0: rank 0's host
};

struct rpc_msg_comm_init_rsp {
    uint8_t ok;
};

struct rpc_msg_comm_allreduce_req {
    uint32_t   device;
    rpc_tensor tensor;
};

struct rpc_msg_comm_free_req {
    uint32_t device;
};

// Joins a server to the direct all-to-all mesh: its rank, whether the coordinator takes part
// (over this RPC connection), and the endpoint of the dedicated link to the other worker.
struct rpc_msg_mesh_init_req {
    uint32_t device;
    uint32_t rank;
    uint32_t nranks;
    uint32_t coord_rank;  // RPC_MESH_NO_RANK when the coordinator holds no shard
    uint32_t peer_rank;   // RPC_MESH_NO_RANK when there is no other worker
    uint32_t peer_listen; // 1: listen on peer_endpoint, 0: connect to it
    char     peer_endpoint[64];
};

struct rpc_msg_mesh_init_rsp {
    uint8_t ok;
    uint8_t coord_nd;
    uint8_t peer_nd;
};

struct rpc_msg_graph_compute_seq_rsp {
    uint8_t ok;
};

#pragma pack(pop)

// RPC data structures

static constexpr uint64_t RPC_GRAPH_CACHE_TAG = 0x32444e554f42444eULL; // NDBOUND2

struct rpc_connection {
    std::shared_ptr<socket_t> sock;
    std::mutex io_mutex;
    std::mutex graph_mutex;
    std::unordered_map<uint32_t, rpc_graph_cache<uint8_t>> graphs;
    uint64_t full = 0;
    uint64_t replay = 0;
    uint64_t transient = 0;

    ~rpc_connection() {
        if (std::getenv("GGML_RPC_GRAPH_CACHE_STATS")) {
            GGML_LOG_INFO("RPC_GRAPH_CACHE full=%" PRIu64 " replay=%" PRIu64 " transient=%" PRIu64 "\n", full, replay, transient);
        }
    }
};

static ggml_guid_t ggml_backend_rpc_guid() {
    static ggml_guid guid = {0x99, 0x68, 0x5b, 0x6c, 0xd2, 0x83, 0x3d, 0x24, 0x25, 0x36, 0x72, 0xe1, 0x5b, 0x0e, 0x14, 0x03};
    return &guid;
}

struct ggml_backend_rpc_device_context {
    std::string endpoint;
    uint32_t    device;
    std::string name;
    std::string description;
};

struct ggml_backend_rpc_buffer_type_context {
    std::string endpoint;
    uint32_t    device;
    std::string name;
    size_t      alignment;
    size_t      max_size;

};

class rpc_dispatcher;
struct ggml_backend_rpc_context {
    std::shared_ptr<rpc_dispatcher> dispatcher;
    std::string                     endpoint;
    uint32_t                        device;
    std::string                     name;
};

struct ggml_backend_rpc_buffer_context {
    std::shared_ptr<rpc_dispatcher>   dispatcher;
    void                            * base_ptr;
    uint64_t                          remote_ptr;
    std::string endpoint;
    uint32_t device;
};

// RPC helper functions

// Computes FNV-1a hash of the data
static uint64_t fnv_hash(const uint8_t * data, size_t len, uint64_t hash = 0xcbf29ce484222325ULL) {
    const uint64_t fnv_prime = 0x100000001b3ULL;

    for (size_t i = 0; i < len; ++i) {
        hash ^= data[i];
        hash *= fnv_prime;
    }
    return hash;
}

static bool send_msg(socket_ptr sock, const void * msg, size_t msg_size) {
    sock->cork();
    const bool ok = sock->send_data(&msg_size, sizeof(msg_size))
                 && sock->send_data(msg, msg_size);
    const bool flushed = sock->uncork();
    return ok && flushed;
}

static bool recv_msg(socket_ptr sock, void * msg, size_t msg_size) {
    uint64_t size;
    if (!sock->recv_data(&size, sizeof(size))) {
        return false;
    }
    if (size != msg_size) {
        return false;
    }
    return sock->recv_data(msg, msg_size);
}

static bool recv_msg(socket_ptr sock, std::vector<uint8_t> & input) {
    uint64_t size;
    if (!sock->recv_data(&size, sizeof(size))) {
        return false;
    }
    try {
        input.resize(size);
    } catch (const std::length_error &) {
        LOG_ERROR("Failed to allocate input buffer of size %" PRIu64 "\n", size);
        return false;
    } catch (const std::bad_alloc &) {
        LOG_ERROR("Failed to allocate input buffer of size %" PRIu64 "\n", size);
        return false;
    }
    return sock->recv_data(input.data(), size);
}

static bool parse_endpoint(const std::string & endpoint, std::string & host, int & port) {    size_t pos = endpoint.find(':');
    if (pos == std::string::npos) {
        return false;
    }
    host = endpoint.substr(0, pos);
    try {
        port = std::stoi(endpoint.substr(pos + 1));
    } catch (...) {
        return false;
    }
    return true;
}

// RPC request : | rpc_cmd (1 byte) | request_size (8 bytes) | request_data (request_size bytes) |
// request_data is input followed by an optional payload, so large data does not need to be copied into input
// No response
static bool send_rpc_cmd_payload(socket_ptr sock, enum rpc_cmd cmd, const void * input, size_t input_size, const void * payload, size_t payload_size) {
    uint8_t cmd_byte = cmd;
    sock->cork();
    const size_t request_size = input_size + payload_size;
    const bool ok = sock->send_data(&cmd_byte, sizeof(cmd_byte))
                 && sock->send_data(&request_size, sizeof(request_size))
                 && sock->send_data(input, input_size)
                 && (payload_size == 0 || sock->send_data(payload, payload_size));
    const bool flushed = sock->uncork();
    return ok && flushed;
}

static bool send_rpc_cmd(socket_ptr sock, enum rpc_cmd cmd, const void * input, size_t input_size) {
    return send_rpc_cmd_payload(sock, cmd, input, input_size, nullptr, 0);
}

// RPC request : | rpc_cmd (1 byte) | request_size (8 bytes) | request_data (request_size bytes) |
// RPC response: | response_size (8 bytes) | response_data (response_size bytes) |
static bool send_rpc_cmd(socket_ptr sock, enum rpc_cmd cmd, const void * input, size_t input_size, void * output, size_t output_size) {
    if (!send_rpc_cmd(sock, cmd, input, input_size)) {
        return false;
    }
    uint64_t out_size;
    if (!sock->recv_data(&out_size, sizeof(out_size))) {
        return false;
    }
    if (out_size != output_size) {
        return false;
    }
    if (!sock->recv_data(output, output_size)) {
        return false;
    }
    return true;
}

// RPC client-side implementation

// with busy spinning on, the dispatcher still blocks on its queue after this long without commands
static constexpr auto RPC_BUSY_SPIN_IDLE_TIME = std::chrono::milliseconds(100);

static inline void rpc_cpu_relax() {
#if defined(__aarch64__) && (defined(__clang__) || defined(__GNUC__))
    __asm__ volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

// Performs HELLO handshake with transport auto-negotiation.
// Advertises local capabilities via conn_caps; if the server responds with
// matching capabilities, the socket is upgraded transparently.
static bool negotiate_hello(const std::shared_ptr<socket_t> & sock, rpc_dispatcher_flags & flags) {
    rpc_msg_hello_req request = {};
    rpc_msg_hello_rsp response = {};

    sock->get_caps(request.conn_caps);
    request.graph_cache_tag = RPC_GRAPH_CACHE_TAG;
    request.tensor_overhead = ggml_tensor_overhead();
    request.graph_overhead = ggml_graph_overhead_custom(1, false);

    bool status = send_rpc_cmd(sock, RPC_CMD_HELLO, &request, sizeof(request), &response, sizeof(response));
    if (!status) {
        LOG_ERROR("RPC hello exchange with the server failed\n");
        return false;
    }

    if (response.major != RPC_PROTO_MAJOR_VERSION || response.minor != RPC_PROTO_MINOR_VERSION ||
        response.patch != RPC_PROTO_PATCH_VERSION || response.graph_cache_tag != RPC_GRAPH_CACHE_TAG) {
        GGML_LOG_ERROR("RPC server version mismatch: %d.%d.%d\n",
                       response.major, response.minor, response.patch);
        return false;
    }

    sock->update_caps(response.conn_caps);
    flags = (rpc_dispatcher_flags) response.flags;
    LOG_DBG("[%s] handshake ok: server version %d.%d.%d, transport: %s\n",
            __func__, response.major, response.minor, response.patch, sock->transport_name());
    return true;
}

template <typename T>
class message_queue {
public:
    message_queue() {}

    bool push(const T &value) {
        std::unique_lock<std::mutex> lock(mutex);
        if (interrupted) {
            return false;
        }
        queue.push(value);
        cvar.notify_all();
        return true;
    }

    bool pop(T* out) {
        std::unique_lock<std::mutex> lock(mutex);
        cvar.wait(lock, [this] { return !queue.empty() || interrupted; });
        if (interrupted) {
            return false;
        }
        *out = queue.front();
        queue.pop();
        return true;
    }

    bool try_pop(T* out) {
        std::unique_lock<std::mutex> lock(mutex);
        if (interrupted || queue.empty()) {
            return false;
        }
        *out = queue.front();
        queue.pop();
        return true;
    }

    void interrupt() {
        std::unique_lock<std::mutex> lock(mutex);
        interrupted = true;
        lock.unlock();
        cvar.notify_all();
    }

private:
    bool interrupted = false;
    std::queue<T> queue;
    std::mutex mutex;
    std::condition_variable cvar;
};

class rpc_dispatcher {
public:
    rpc_dispatcher() {
    }

    void send(enum rpc_cmd cmd, std::shared_ptr<const void> input, size_t input_size, const void * payload, size_t payload_size, void * output, size_t output_size);
    void send_async(enum rpc_cmd cmd, std::shared_ptr<const void> input, size_t input_size, void * output = nullptr, size_t output_size = 0);

    ggml_backend_event_t event_new(ggml_backend_dev_t dev);
    void event_free(ggml_backend_event_t event);
    void event_synchronize(ggml_backend_event_t event);
    void event_record(ggml_backend_event_t event);
    void synchronize();
    void busy_spin_acquire();
    void busy_spin_release();
    void graph_compute(uint32_t device, const ggml_cgraph * cgraph);

    bool start(const std::string & endpoint);
    void work();

    bool get_send_tensor_hash() const { return flags & RPC_DISPATCHER_FLAGS_SEND_TENSOR_HASH; }
    std::shared_ptr<rpc_connection> get_connection() const { return connection; }
    void free_buffer(std::shared_ptr<rpc_msg_free_buffer_req> request);

    ~rpc_dispatcher();

private:
    struct rpc_msg {
        rpc_cmd                       cmd;
        std::shared_ptr<const void>   input;
        size_t                        input_size;
        void                        * output;
        size_t                        output_size;
        const void                  * payload      = nullptr;
        size_t                        payload_size = 0;
        std::promise<void>            completion;
    };
    using rpc_msg_ptr   = std::shared_ptr<rpc_msg>;
    using rpc_msg_queue = message_queue<rpc_msg_ptr>;

    struct rpc_event {
        rpc_msg_ptr              msg;
        std::shared_future<void> sf;
    };

    std::shared_ptr<rpc_connection> connection = std::make_shared<rpc_connection>();

    rpc_msg_queue queue;
    socket_ptr    sock;

    rpc_dispatcher_flags flags = {};

    std::atomic_uint busy_spin_users = 0;
    std::atomic_bool running{false};
    std::thread      thread;
};

static void rpc_dispatcher_trampoline(rpc_dispatcher * dispatcher)
{
    dispatcher->work();
}

void rpc_dispatcher::send(enum rpc_cmd cmd, std::shared_ptr<const void> input, size_t input_size, const void * payload, size_t payload_size, void * output, size_t output_size) {
    auto msg = std::make_shared<rpc_msg>();
    msg->cmd = cmd;
    msg->input = std::move(input);
    msg->input_size = input_size;
    msg->output = output;
    msg->output_size = output_size;
    msg->payload = payload;
    msg->payload_size = payload_size;
    GGML_ASSERT(queue.push(msg));
    auto future = msg->completion.get_future();
    future.wait();
}

void rpc_dispatcher::send_async(enum rpc_cmd cmd, std::shared_ptr<const void> input, size_t input_size, void * output, size_t output_size) {
    auto msg = std::make_shared<rpc_msg>();
    msg->cmd = cmd;
    msg->input = std::move(input);
    msg->input_size = input_size;
    msg->output = output;
    msg->output_size = output_size;
    GGML_ASSERT(queue.push(msg));
}

ggml_backend_event_t rpc_dispatcher::event_new(ggml_backend_dev_t dev) {
    rpc_event * ev = new rpc_event;
    ev->msg = std::make_shared<rpc_msg>();
    ev->msg->cmd = RPC_CMD_NONE;
    ev->sf = ev->msg->completion.get_future().share();
    GGML_ASSERT(queue.push(ev->msg));
    return new ggml_backend_event {
        /* .device  = */ dev,
        /* .context = */ ev,
    };
}

void rpc_dispatcher::event_free(ggml_backend_event_t event) {
    rpc_event * ev = (rpc_event *)event->context;
    delete ev;
}

void rpc_dispatcher::event_synchronize(ggml_backend_event_t event) {
    rpc_event * ev = (rpc_event *)event->context;
    ev->sf.wait();
}

void rpc_dispatcher::event_record(ggml_backend_event_t event) {
    rpc_event * ev = (rpc_event *)event->context;
    ev->msg = std::make_shared<rpc_msg>();
    ev->msg->cmd = RPC_CMD_NONE;
    ev->sf = ev->msg->completion.get_future().share();
    GGML_ASSERT(queue.push(ev->msg));
}

void rpc_dispatcher::synchronize() {
    // to ensure all messages are processed, submit dummy message and wait for it to complete
    auto msg = std::make_shared<rpc_msg>();
    msg->cmd = RPC_CMD_NONE;
    GGML_ASSERT(queue.push(msg));
    msg->completion.get_future().wait();
}

void rpc_dispatcher::busy_spin_acquire() {
    busy_spin_users.fetch_add(1, std::memory_order_relaxed);
}

void rpc_dispatcher::busy_spin_release() {
    const unsigned previous = busy_spin_users.fetch_sub(1, std::memory_order_relaxed);
    GGML_ASSERT(previous > 0);
}

bool rpc_dispatcher::start(const std::string & endpoint) {
    std::string host;
    int port;
    if (!parse_endpoint(endpoint, host, port)) {
        LOG_ERROR("Failed to parse endpoint: %s\n", endpoint.c_str());
        return false;
    }
    if (!rpc_transport_init()) {
        LOG_ERROR("RPC transport initialization failed\n");
        return false;
    }

    sock = socket_t::connect(host.c_str(), port);
    if (sock == nullptr) {
        LOG_ERROR("Failed to connect to %s\n", endpoint.c_str());
        return false;
    }
    if (!negotiate_hello(sock, flags)) {
        LOG_ERROR("RPC handshake failed for %s\n", endpoint.c_str());
        return false;
    }
    LOG_DBG("[%s] connected to %s\n", __func__, endpoint.c_str());
    connection->sock = sock;
    running = true;
    thread = std::thread(rpc_dispatcher_trampoline, this);
    return true;
}

void rpc_dispatcher::work() {
    auto last_cmd = std::chrono::steady_clock::now();
    while (running) {
        rpc_msg_ptr msg_ptr;
        // spin only while commands keep coming, so an idle dispatcher does not keep a core busy
        const bool spin = busy_spin_users.load(std::memory_order_relaxed) != 0 &&
                          std::chrono::steady_clock::now() - last_cmd < RPC_BUSY_SPIN_IDLE_TIME;
        if (spin) {
            if (!queue.try_pop(&msg_ptr)) {
                rpc_cpu_relax();
                continue;
            }
        } else if (!queue.pop(&msg_ptr)) {
            break;
        }
        if (msg_ptr->cmd != RPC_CMD_NONE) {
            std::lock_guard<std::mutex> io_lock(connection->io_mutex);
            LOG_DBG2("[%s] %s (in: %s, out: %s)\n", __func__, rpc_cmd_name(msg_ptr->cmd),
                     rpc_log_format_size(msg_ptr->input_size).c_str(), rpc_log_format_size(msg_ptr->output_size).c_str());
            const bool trace = rpc_log_debug_level() >= 3;
            const auto t0 = std::chrono::steady_clock::now();
            if (msg_ptr->output) {
                bool status = send_rpc_cmd(sock, msg_ptr->cmd, msg_ptr->input.get(), msg_ptr->input_size, msg_ptr->output, msg_ptr->output_size);
                RPC_STATUS_ASSERT(status);
            } else {
                bool status = send_rpc_cmd_payload(sock, msg_ptr->cmd, msg_ptr->input.get(), msg_ptr->input_size, msg_ptr->payload, msg_ptr->payload_size);
                RPC_STATUS_ASSERT(status);
            }
            if (trace) {
                const std::chrono::duration<double, std::milli> elapsed = std::chrono::steady_clock::now() - t0;
                LOG_DBG3("[%s] %s done in %.3f ms\n", __func__, rpc_cmd_name(msg_ptr->cmd), elapsed.count());
            }
        } else {
            LOG_DBG3("[%s] sync barrier\n", __func__);
        }
        msg_ptr->completion.set_value();
        last_cmd = std::chrono::steady_clock::now();
    }
}

rpc_dispatcher::~rpc_dispatcher() {
    if (running) {
        synchronize();
    }
    running = false;
    queue.interrupt();
    if (thread.joinable()) {
        thread.join();
    }
    sock = nullptr;
}

struct rpc_dispatcher_cache {
    std::mutex mutex;
    std::unordered_map<std::string, std::shared_ptr<rpc_dispatcher>> dispatchers;
};

static rpc_dispatcher_cache & dispatcher_cache() {
    static rpc_dispatcher_cache cache;
    return cache;
}

static void release_unused_socket(const std::string & endpoint) {
    static const bool enabled = [] {
        const char * value = std::getenv("GGML_RPC_EARLY_CLOSE");
        return value && std::strcmp(value, "1") == 0;
    }();
    if (!enabled) {
        return;
    }
    std::shared_ptr<rpc_dispatcher> released;
    auto & cache = dispatcher_cache();
    {
        std::lock_guard<std::mutex> lock(cache.mutex);
        auto it = cache.dispatchers.find(endpoint);
        if (it != cache.dispatchers.end() && it->second.use_count() == 1) {
            released = std::move(it->second);
            cache.dispatchers.erase(it);
        }
    }
    if (released) {
        LOG_INFO("RPC_EARLY_CLOSE endpoint=%s unused-cache-socket\n", endpoint.c_str());
    }
}

static std::shared_ptr<rpc_dispatcher> get_dispatcher(const std::string & endpoint) {
    auto & cache = dispatcher_cache();
    std::lock_guard<std::mutex> lock(cache.mutex);
    auto & dispatchers = cache.dispatchers;

    auto it = dispatchers.find(endpoint);
    if (it != dispatchers.end()) {
        return it->second;
    }

    auto dispatcher = std::make_shared<rpc_dispatcher>();
    if (!dispatcher->start(endpoint)) {
        return nullptr;
    }
    dispatchers[endpoint] = dispatcher;
    return dispatcher;
}

static void ggml_backend_rpc_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
    auto request = std::make_shared<rpc_msg_free_buffer_req>();
    request->remote_ptr = ctx->remote_ptr;
    LOG_DBG2("[%s] remote_ptr: 0x%" PRIx64 "\n", __func__, request->remote_ptr);
    ctx->dispatcher->free_buffer(request);
    const std::string endpoint = ctx->endpoint;
    delete ctx;
    release_unused_socket(endpoint);
}

static void * ggml_backend_rpc_buffer_get_base(ggml_backend_buffer_t buffer) {
    ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
    if (ctx->base_ptr != nullptr) {
        return ctx->base_ptr;
    }
    auto request = std::make_shared<rpc_msg_buffer_get_base_req>();
    request->remote_ptr = ctx->remote_ptr;
    LOG_DBG2("[%s] remote_ptr: 0x%" PRIx64 "\n", __func__, ctx->remote_ptr);
    rpc_msg_buffer_get_base_rsp response;
    ctx->dispatcher->send(RPC_CMD_BUFFER_GET_BASE, request, sizeof(*request), nullptr, 0, &response, sizeof(response));
    ctx->base_ptr = reinterpret_cast<void *>(response.base_ptr);
    return ctx->base_ptr;
}

static bool ggml_backend_buffer_is_rpc(ggml_backend_buffer_t buffer) {
    return buffer->iface.free_buffer == ggml_backend_rpc_buffer_free_buffer;
}

static rpc_tensor serialize_tensor(const ggml_tensor * tensor, const rpc_dispatcher * dispatcher = nullptr) {
    rpc_tensor result;
    if (!tensor) {
        memset(&result, 0, sizeof(result));
        return result;
    }

    result.id = reinterpret_cast<uint64_t>(tensor);
    result.type = tensor->type;
    if (tensor->buffer && ggml_backend_buffer_is_rpc(tensor->buffer)) {
        ggml_backend_buffer_t buffer = tensor->buffer;
        ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
        // ref: https://github.com/ggml-org/llama.cpp/pull/26500
        if (ctx != nullptr && (dispatcher == nullptr || ctx->dispatcher.get() == dispatcher)) {
            result.buffer = ctx->remote_ptr;
            result.data = reinterpret_cast<uint64_t>(tensor->data);
        } else {
            result.buffer = 0;
            result.data = 0;
        }
    } else {
        result.buffer = 0;
        result.data   = 0;
    }
    for (uint32_t i = 0; i < GGML_MAX_DIMS; i++) {
        result.ne[i] = tensor->ne[i];
        result.nb[i] = tensor->nb[i];
    }
    result.op = tensor->op;
    for (uint32_t i = 0; i < GGML_MAX_OP_PARAMS / sizeof(int32_t); i++) {
        result.op_params[i] = tensor->op_params[i];
    }
    result.flags = tensor->flags;
    for (uint32_t i = 0; i < GGML_MAX_SRC; i++) {
        result.src[i] = reinterpret_cast<uint64_t>(tensor->src[i]);
    }
    result.view_src = reinterpret_cast<uint64_t>(tensor->view_src);
    result.view_offs = tensor->view_offs;

    // Avoid sending uninitialized data over the wire
    memset(result.name, 0, sizeof(result.name));
    result.use_count = 0;

    snprintf(result.name, GGML_MAX_NAME, "%s", tensor->name);
    return result;
}

static enum ggml_status ggml_backend_rpc_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;

    // CUDA backend on the server pads everything to 512 due to CUDA limitations.
    // Due to bandwidth constraints, we only call the server init tensor functions if necessary.
    // In particular, only quantized tensors need padding
    if (ggml_is_quantized(tensor->type) && (tensor->ne[0] % 512 != 0) && (tensor->view_src == nullptr)) {
        LOG_DBG2("[%s] tensor: %s\n", __func__, rpc_log_format_tensor(tensor).c_str());
        auto request = std::make_shared<rpc_msg_init_tensor_req>();
        request->tensor = serialize_tensor(tensor);
        ctx->dispatcher->send(RPC_CMD_INIT_TENSOR, request, sizeof(*request), nullptr, 0, nullptr, 0);
    }
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_rpc_buffer_memset_tensor(
        ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
    auto request = std::make_shared<rpc_msg_memset_tensor_req>();
    request->tensor = serialize_tensor(tensor);
    request->offset = offset;
    request->size   = size;
    request->value  = value;
    LOG_DBG2("[%s] tensor: %s, offset: %zu, size: %s, value: %u\n", __func__, rpc_log_format_tensor(tensor).c_str(), offset,
             rpc_log_format_size(size).c_str(), value);
    ctx->dispatcher->send(RPC_CMD_MEMSET_TENSOR, request, sizeof(*request), nullptr, 0, nullptr, 0);
}

// input serialization format: | rpc_tensor | cache_flag (1 byte) | offset (8 bytes) | data (size bytes)
// with size == 0 only the header is serialized and data is sent separately as payload
static std::shared_ptr<uint8_t> serialize_set_tensor(const rpc_tensor & rpc_tensor, uint8_t cache_flag, uint64_t offset, const void * data, size_t size, size_t & input_size) {
    input_size = sizeof(rpc_tensor) + sizeof(cache_flag) + sizeof(offset) + size;
    uint8_t * input = new uint8_t[input_size];
    uint8_t * p = input;
    memcpy(p, &rpc_tensor, sizeof(rpc_tensor)); p += sizeof(rpc_tensor);
    memcpy(p, &cache_flag, sizeof(cache_flag)); p += sizeof(cache_flag);
    memcpy(p, &offset,     sizeof(offset));     p += sizeof(offset);
    if (size > 0) {
        memcpy(p, data, size);
    }
    return std::shared_ptr<uint8_t>(input, std::default_delete<uint8_t[]>());
}

// the hash cache is meant for weights, so that a model reload can skip re-sending them.
// compute-buffer inputs (the activations ggml_backend_sched copies between backends) must not
// take this path, otherwise with `rpc-server -c` every ubatch above the threshold is written
// to the cache directory and later served from there.
// hashing is slow (~1 GB/s), so only do it when the server asks for tensor hashes.
static bool rpc_use_hash_cache(const rpc_dispatcher & dispatcher, const ggml_tensor * tensor, size_t size) {
    return dispatcher.get_send_tensor_hash() && size > HASH_THRESHOLD && tensor->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
}

static void ggml_backend_rpc_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
    rpc_tensor rpc_tensor = serialize_tensor(tensor);
    uint8_t cache_flag = 0;
    LOG_DBG2("[%s] tensor: %s, offset: %zu, size: %s\n", __func__, rpc_log_format_tensor(tensor).c_str(), offset,
             rpc_log_format_size(size).c_str());
    if (rpc_use_hash_cache(*ctx->dispatcher, tensor, size)) {
        auto request = std::make_shared<rpc_msg_set_tensor_hash_req>();
        request->tensor = rpc_tensor;
        request->offset = offset;
        request->hash = fnv_hash((const uint8_t*)data, size);
        rpc_msg_set_tensor_hash_rsp response;
        ctx->dispatcher->send(RPC_CMD_SET_TENSOR_HASH, request, sizeof(*request), nullptr, 0, &response, sizeof(response));
        LOG_DBG2("[%s] tensor: %s, hash: 0x%" PRIx64 ", cache: %s\n", __func__, rpc_log_format_tensor(tensor).c_str(),
                 request->hash, response.result ? "hit" : "miss");
        if (response.result) {
            // the server has the same data, no need to send it
            return;
        }
        // the server has no cache entry for this tensor - ask it to save one
        cache_flag = 1;
    }
    size_t header_size;
    auto header = serialize_set_tensor(rpc_tensor, cache_flag, offset, nullptr, 0, header_size);
    ctx->dispatcher->send(RPC_CMD_SET_TENSOR, header, header_size, data, size, nullptr, 0);
}

static void ggml_backend_rpc_buffer_set_tensor_2d(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
    rpc_tensor rpc_tensor = serialize_tensor(tensor);
    LOG_DBG2("[%s] tensor: %s, offset: %zu, size: %s, n_copies: %zu, stride: %zu\n", __func__,
             rpc_log_format_tensor(tensor).c_str(), offset, rpc_log_format_size(size).c_str(), n_copies, stride_tensor);
    // input serialization format: | rpc_tensor | offset (8 bytes) | size (8 bytes) | n_copies (8 bytes) | stride (8 bytes) | data (size * n_copies bytes) |
    size_t input_size = sizeof(rpc_tensor) + 4*sizeof(uint64_t) + size*n_copies;
    uint8_t * input = new uint8_t[input_size]();
    uint8_t * dest = input;
    memcpy(dest, &rpc_tensor, sizeof(rpc_tensor));
    dest += sizeof(rpc_tensor);
    uint64_t header[4] = { offset, size, n_copies, stride_tensor };
    memcpy(dest, header, sizeof(header));
    dest += sizeof(header);
    for (size_t i = 0; i < n_copies; i++) {
        memcpy(dest + i*size, (const char *)data + i*stride_data, size);
    }
    std::shared_ptr<uint8_t> input_ptr(input, std::default_delete<uint8_t[]>());
    ctx->dispatcher->send(RPC_CMD_SET_TENSOR_2D, input_ptr, input_size, nullptr, 0, nullptr, 0);
}

static void ggml_backend_rpc_buffer_get_tensor_2d(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
    LOG_DBG2("[%s] tensor: %s, offset: %zu, size: %s, n_copies: %zu, stride: %zu\n", __func__,
             rpc_log_format_tensor(tensor).c_str(), offset, rpc_log_format_size(size).c_str(), n_copies, stride_tensor);
    auto request = std::make_shared<rpc_msg_get_tensor_2d_req>();
    request->tensor   = serialize_tensor(tensor);
    request->offset   = offset;
    request->size     = size;
    request->n_copies = n_copies;
    request->stride   = stride_tensor;
    if (stride_data == size) {
        ctx->dispatcher->send(RPC_CMD_GET_TENSOR_2D, request, sizeof(*request), nullptr, 0, data, size*n_copies);
    } else {
        std::vector<uint8_t> packed(size*n_copies);
        ctx->dispatcher->send(RPC_CMD_GET_TENSOR_2D, request, sizeof(*request), nullptr, 0, packed.data(), packed.size());
        for (size_t i = 0; i < n_copies; i++) {
            memcpy((char *)data + i*stride_data, packed.data() + i*size, size);
        }
    }
}

static void ggml_backend_rpc_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
    LOG_DBG2("[%s] tensor: %s, offset: %zu, size: %s\n", __func__, rpc_log_format_tensor(tensor).c_str(), offset,
             rpc_log_format_size(size).c_str());
    auto request = std::make_shared<rpc_msg_get_tensor_req>();
    request->tensor = serialize_tensor(tensor);
    request->offset = offset;
    request->size = size;
    ctx->dispatcher->send(RPC_CMD_GET_TENSOR, request, sizeof(*request), nullptr, 0, data, size);
}

static bool ggml_backend_rpc_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    if (ggml_backend_buffer_is_rpc(src->buffer)) {
        // check if src and dst are on the same server
        ggml_backend_buffer_t src_buffer = src->buffer;
        ggml_backend_rpc_buffer_context * src_ctx = (ggml_backend_rpc_buffer_context *)src_buffer->context;
        ggml_backend_buffer_t dst_buffer = dst->buffer;
        ggml_backend_rpc_buffer_context * dst_ctx = (ggml_backend_rpc_buffer_context *)dst_buffer->context;
        if (src_ctx->dispatcher != dst_ctx->dispatcher) {
            LOG_DBG2("[%s] src and dst are on different servers, falling back to a host copy\n", __func__);
            return false;
        }
        ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
        LOG_DBG2("[%s] src: %s -> dst: %s\n", __func__, rpc_log_format_tensor(src).c_str(), rpc_log_format_tensor(dst).c_str());
        auto request = std::make_shared<rpc_msg_copy_tensor_req>();
        request->src = serialize_tensor(src);
        request->dst = serialize_tensor(dst);
        rpc_msg_copy_tensor_rsp response;
        ctx->dispatcher->send(RPC_CMD_COPY_TENSOR, request, sizeof(*request), nullptr, 0, &response, sizeof(response));
        return response.result;
    }
    return false;
}

static void ggml_backend_rpc_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    ggml_backend_rpc_buffer_context * ctx = (ggml_backend_rpc_buffer_context *)buffer->context;
    auto request = std::make_shared<rpc_msg_buffer_clear_req>();
    request->remote_ptr = ctx->remote_ptr;
    request->value = value;
    LOG_DBG2("[%s] remote_ptr: 0x%" PRIx64 ", value: %u\n", __func__, request->remote_ptr, request->value);
    ctx->dispatcher->send(RPC_CMD_BUFFER_CLEAR, request, sizeof(*request), nullptr, 0, nullptr, 0);
}

static ggml_backend_buffer_i ggml_backend_rpc_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_rpc_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_rpc_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_rpc_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_rpc_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_rpc_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_rpc_buffer_get_tensor,
    /* .set_tensor_2d   = */ ggml_backend_rpc_buffer_set_tensor_2d,
    /* .get_tensor_2d   = */ ggml_backend_rpc_buffer_get_tensor_2d,
    /* .cpy_tensor      = */ ggml_backend_rpc_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_rpc_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

static const char * ggml_backend_rpc_buffer_type_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_rpc_buffer_type_context * buft_ctx = (ggml_backend_rpc_buffer_type_context *)buft->context;
    return buft_ctx->name.c_str();
}

static ggml_backend_buffer_t ggml_backend_rpc_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_rpc_buffer_type_context * buft_ctx = (ggml_backend_rpc_buffer_type_context *)buft->context;
    auto request = std::make_shared<rpc_msg_alloc_buffer_req>();
    request->device = buft_ctx->device;
    request->size = size;
    rpc_msg_alloc_buffer_rsp response;

    auto dispatcher = get_dispatcher(buft_ctx->endpoint);
    if (dispatcher == nullptr) {
        return nullptr;
    }
    dispatcher->send(RPC_CMD_ALLOC_BUFFER, request, sizeof(*request), nullptr, 0, &response, sizeof(response));
    if (response.remote_ptr != 0) {
        LOG_DBG("[%s] endpoint: %s, device: %u, size: %s -> remote_ptr: 0x%" PRIx64 ", remote_size: %s\n",
                __func__, buft_ctx->endpoint.c_str(), buft_ctx->device, rpc_log_format_size(request->size).c_str(),
                response.remote_ptr, rpc_log_format_size(response.remote_size).c_str());
        ggml_backend_buffer_t buffer = ggml_backend_buffer_init(buft,
            ggml_backend_rpc_buffer_interface,
            new ggml_backend_rpc_buffer_context{dispatcher, nullptr, response.remote_ptr, buft_ctx->endpoint, buft_ctx->device},
            response.remote_size);
        return buffer;
    } else {
        LOG_WARN("[%s] endpoint: %s, device: %u, size: %s -> failed\n",
                __func__, buft_ctx->endpoint.c_str(), buft_ctx->device, rpc_log_format_size(request->size).c_str());
        return nullptr;
    }
}

static size_t get_alignment(const std::shared_ptr<rpc_dispatcher> & dispatcher, uint32_t device) {
    auto request = std::make_shared<rpc_msg_get_alignment_req>();
    request->device = device;
    rpc_msg_get_alignment_rsp response;
    dispatcher->send(RPC_CMD_GET_ALIGNMENT, request, sizeof(*request), nullptr, 0, &response, sizeof(response));
    LOG_DBG2("[%s] device: %u, alignment: %s\n", __func__, device, rpc_log_format_size(response.alignment).c_str());
    return response.alignment;
}

static size_t ggml_backend_rpc_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    ggml_backend_rpc_buffer_type_context * buft_ctx = (ggml_backend_rpc_buffer_type_context *)buft->context;
    return buft_ctx->alignment;
}

static size_t get_max_size(const std::shared_ptr<rpc_dispatcher> & dispatcher, uint32_t device) {
    auto request = std::make_shared<rpc_msg_get_max_size_req>();
    request->device = device;
    rpc_msg_get_max_size_rsp response;
    dispatcher->send(RPC_CMD_GET_MAX_SIZE, request, sizeof(*request), nullptr, 0, &response, sizeof(response));
    LOG_DBG2("[%s] device: %u, max_size: %s\n", __func__, device, rpc_log_format_size(response.max_size).c_str());
    return response.max_size;
}

static size_t ggml_backend_rpc_get_max_size(ggml_backend_buffer_type_t buft) {
    ggml_backend_rpc_buffer_type_context * buft_ctx = (ggml_backend_rpc_buffer_type_context *)buft->context;
    return buft_ctx->max_size;
}

static size_t ggml_backend_rpc_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    // should we query the remote server for the actual size
    bool rpc_get = false;

    // See comments in init_tensor.
    rpc_get |= ggml_is_quantized(tensor->type) && (tensor->ne[0] % 512 != 0) && (tensor->view_src == nullptr);

    // [TAG_ALLOC_SIZE_EXPAND]
    // ops that may require additional memory for fleeting data on certain backends
    // ref: https://github.com/ggml-org/llama.cpp/pull/15966
    rpc_get |= ggml_op_alloc_size_may_expand(tensor->op);

    if (rpc_get) {
        ggml_backend_rpc_buffer_type_context * buft_ctx = (ggml_backend_rpc_buffer_type_context *)buft->context;

        // the reported size must never be below ggml_nbytes: rpc_tensor stores nb[] as uint32_t,
        // so a stride over 4 GiB is truncated on the wire and the remote size comes back too small
        // TODO: change rpc_tensor nb to 64-bit int
        const size_t min_size = ggml_nbytes(tensor);

        // Cache key for calls to read the alloc_size.
        // We deliberately exclude src tensor dimensions from the key because:
        // 1. For CPU backends, alloc_size = ggml_nbytes(output) regardless of src shapes
        // 2. For GPU backends, the reservation graph uses max dimensions, so the
        //    cached value from reservation is always >= any subsequent request
        // 3. Including src dims causes cache misses per-ubatch (e.g. growing KV cache)
        //    which blocks the main thread behind in-flight GRAPH_COMPUTE commands
        struct alloc_size_cache_key {
            uint32_t device;
            uint32_t type;
            uint32_t op;
            int32_t  op_params[GGML_MAX_OP_PARAMS / sizeof(int32_t)];
            uint32_t ne[GGML_MAX_DIMS];
            uint64_t nb[GGML_MAX_DIMS];
        };

        alloc_size_cache_key key = {};
        key.device = buft_ctx->device;
        key.type = tensor->type;
        key.op = tensor->op;
        memcpy(key.op_params, tensor->op_params, sizeof(key.op_params));
        for (int i = 0; i < GGML_MAX_DIMS; i++) {
            key.ne[i] = (uint32_t)tensor->ne[i];
            key.nb[i] = (uint64_t)tensor->nb[i];
        }

        uint64_t cache_hash = fnv_hash((const uint8_t *)&key, sizeof(key));
        cache_hash = fnv_hash((const uint8_t *)buft_ctx->endpoint.data(), buft_ctx->endpoint.size(), cache_hash);

        // alloc sizes are immutable for a given tensor configuration
        static std::mutex cache_mutex;
        static std::unordered_map<uint64_t, size_t> cache;

        {
            std::lock_guard<std::mutex> lock(cache_mutex);
            auto it = cache.find(cache_hash);
            if (it != cache.end()) {
                LOG_DBG3("[%s] cache hit: %s -> %s\n", __func__, rpc_log_format_tensor(tensor).c_str(),
                         rpc_log_format_size(it->second).c_str());
                return std::max<size_t>(it->second, min_size);
            }
        }

        auto request = std::make_shared<rpc_msg_get_alloc_size_req>();
        request->device = buft_ctx->device;
        request->tensor = serialize_tensor(tensor);

        // .get_alloc_size could be a function of the tensor's srcs, so we must serialize them as well
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            request->srcs[i] = serialize_tensor(tensor->src[i]);
        }

        LOG_DBG2("[%s] cache miss: %s, querying server\n", __func__, rpc_log_format_tensor(tensor).c_str());
        rpc_msg_get_alloc_size_rsp response;
        auto dispatcher = get_dispatcher(buft_ctx->endpoint);
        if (dispatcher == nullptr) {
            return min_size;
        }
        dispatcher->send(RPC_CMD_GET_ALLOC_SIZE, request, sizeof(*request), nullptr, 0, &response, sizeof(response));

        {
            std::lock_guard<std::mutex> lock(cache_mutex);
            cache[cache_hash] = response.alloc_size;
        }

        LOG_DBG2("[%s] %s -> alloc_size: %s\n", __func__, rpc_log_format_tensor(tensor).c_str(),
                 rpc_log_format_size(response.alloc_size).c_str());

        return std::max<size_t>(response.alloc_size, min_size);
    }

    return ggml_nbytes(tensor);
}

static ggml_backend_buffer_type_i ggml_backend_rpc_buffer_type_interface = {
    /* .get_name            = */ ggml_backend_rpc_buffer_type_name,
    /* .alloc_buffer        = */ ggml_backend_rpc_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ NULL,
    /* .get_alignment       = */ ggml_backend_rpc_buffer_type_get_alignment,
    /* .get_max_size        = */ ggml_backend_rpc_get_max_size,
    /* .get_alloc_size      = */ ggml_backend_rpc_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ NULL,
    /* .is_host             = */ NULL,
};

static const char * ggml_backend_rpc_name(ggml_backend_t backend) {
    ggml_backend_rpc_context * rpc_ctx = (ggml_backend_rpc_context *)backend->context;

    return rpc_ctx->name.c_str();
}

static void ggml_backend_rpc_free(ggml_backend_t backend) {
    ggml_backend_rpc_context * rpc_ctx = (ggml_backend_rpc_context *)backend->context;
    const std::string endpoint = rpc_ctx->endpoint;
    delete rpc_ctx;
    delete backend;
    release_unused_socket(endpoint);
}

static void ggml_backend_rpc_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_rpc_context * ctx = (ggml_backend_rpc_context *)backend->context;
    rpc_tensor rpc_tensor = serialize_tensor(tensor);
    uint8_t cache_flag = 0;
    LOG_DBG2("[%s] tensor: %s, offset: %zu, size: %s\n", __func__, rpc_log_format_tensor(tensor).c_str(), offset,
             rpc_log_format_size(size).c_str());
    if (rpc_use_hash_cache(*ctx->dispatcher, tensor, size)) {
        auto request = std::make_shared<rpc_msg_set_tensor_hash_req>();
        request->tensor = rpc_tensor;
        request->offset = offset;
        request->hash = fnv_hash((const uint8_t*)data, size);
        rpc_msg_set_tensor_hash_rsp response;
        // TODO: make this async
        ctx->dispatcher->send(RPC_CMD_SET_TENSOR_HASH, request, sizeof(*request), nullptr, 0, &response, sizeof(response));
        LOG_DBG2("[%s] tensor: %s, hash: 0x%" PRIx64 ", cache: %s\n", __func__, rpc_log_format_tensor(tensor).c_str(),
                 request->hash, response.result ? "hit" : "miss");
        if (response.result) {
            // the server has the same data, no need to send it
            return;
        }
        // the server has no cache entry for this tensor - ask it to save one
        cache_flag = 1;
    }
    size_t input_size;
    auto input = serialize_set_tensor(rpc_tensor, cache_flag, offset, data, size, input_size);
    ctx->dispatcher->send_async(RPC_CMD_SET_TENSOR, input, input_size);
}

static void ggml_backend_rpc_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_rpc_context * ctx = (ggml_backend_rpc_context *)backend->context;
    LOG_DBG2("[%s] tensor: %s, offset: %zu, size: %s\n", __func__, rpc_log_format_tensor(tensor).c_str(), offset,
             rpc_log_format_size(size).c_str());
    auto request = std::make_shared<rpc_msg_get_tensor_req>();
    request->tensor = serialize_tensor(tensor);
    request->offset = offset;
    request->size = size;
    ctx->dispatcher->send_async(RPC_CMD_GET_TENSOR, request, sizeof(*request), data, size);
}

static void ggml_backend_rpc_synchronize(ggml_backend_t backend) {
    ggml_backend_rpc_context * rpc_ctx = (ggml_backend_rpc_context *)backend->context;
    rpc_ctx->dispatcher->synchronize();
}

static void add_tensor(ggml_tensor * tensor, const ggml_cgraph * cgraph, const rpc_dispatcher * dispatcher,
                       std::vector<rpc_tensor> & tensors, std::unordered_set<ggml_tensor*> & visited,
                       const std::unordered_set<const ggml_tensor*> & nodes) {
    if (tensor == nullptr) {
        return;
    }
    if (visited.find(tensor) != visited.end()) {
        return;
    }
    visited.insert(tensor);
    // the server only executes the nodes of the graph, so anything else is a leaf here: it needs
    // the metadata but not the ops that produced it. stopping the recursion keeps a subgraph from
    // dragging in the whole upstream tensor chain of the token.
    const bool is_node = nodes.find(tensor) != nodes.end();
    if (is_node) {
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            add_tensor(tensor->src[i], cgraph, dispatcher, tensors, visited, nodes);
        }
    }
    add_tensor(tensor->view_src, cgraph, dispatcher, tensors, visited, nodes);
    rpc_tensor serialized = serialize_tensor(tensor, dispatcher);
    // Upstream af5172627 (#27142): retain parent-graph counts, including consumers
    // outside this Meta segment. A local edge recount would allow unsafe fusion.
    const size_t pos = ggml_hash_find(&cgraph->visited_hash_set, tensor);
    if (pos != GGML_HASHSET_FULL && ggml_bitset_get(cgraph->visited_hash_set.used, pos)) {
        serialized.use_count = cgraph->use_counts[pos];
        GGML_ASSERT(serialized.use_count >= 0);
    }
    if (!is_node) {
        memset(serialized.src, 0, sizeof(serialized.src));
    }
    tensors.push_back(serialized);
}

// registers node i of a graph rebuilt from the wire with the use count the client sent, so backend
// fusion checks (ggml_node_get_use_count) see the same counts as on the client
static void rpc_graph_set_use_count(ggml_cgraph * graph, uint32_t i,
                                    const std::unordered_map<uint64_t, const rpc_tensor*> & tensor_ptrs, int64_t id) {
    if (graph->nodes[i] == nullptr) {
        return;
    }
    auto it = tensor_ptrs.find((uint64_t) id);
    if (it == tensor_ptrs.end()) {
        return;
    }
    const size_t hash_pos = ggml_hash_insert(&graph->visited_hash_set, graph->nodes[i]);
    if (hash_pos != GGML_HASHSET_ALREADY_EXISTS) {
        graph->use_counts[hash_pos] = it->second->use_count;
    }
}

static bool graph_cache_size(uint32_t n_nodes, uint32_t n_tensors, size_t & bytes) {
    if (n_nodes == 0 || n_nodes > INT32_MAX) {
        return false;
    }
    const size_t graph_bytes = ggml_graph_overhead_custom(n_nodes, false);
    const uint64_t tensors = uint64_t(n_nodes) + n_tensors;
    if (tensors > (SIZE_MAX - graph_bytes)/ggml_tensor_overhead()) {
        return false;
    }
    bytes = graph_bytes + size_t(tensors)*ggml_tensor_overhead();
    return true;
}

static size_t serialize_graph(uint32_t device, const ggml_cgraph * cgraph, const rpc_dispatcher * dispatcher,
                              uint64_t uid, std::vector<uint8_t> & output) {
    uint32_t n_nodes = cgraph->n_nodes;
    std::vector<rpc_tensor> tensors;
    std::unordered_set<ggml_tensor*> visited;
    std::unordered_set<const ggml_tensor*> nodes;
    nodes.reserve(n_nodes);
    for (uint32_t i = 0; i < n_nodes; i++) {
        nodes.insert(cgraph->nodes[i]);
    }
    for (uint32_t i = 0; i < n_nodes; i++) {
        add_tensor(cgraph->nodes[i], cgraph, dispatcher, tensors, visited, nodes);
    }
    // serialization format:
    // | device (4 bytes) | uid (8 bytes) | n_nodes (4 bytes) | nodes (n_nodes * sizeof(uint64_t) | n_tensors (4 bytes) | tensors (n_tensors * sizeof(rpc_tensor)) |
    uint32_t n_tensors = tensors.size();
    size_t output_size = 2*sizeof(uint32_t) + sizeof(uint64_t) + n_nodes * sizeof(uint64_t) + sizeof(uint32_t) + n_tensors * sizeof(rpc_tensor);
    output.resize(output_size, 0);
    uint8_t * dest = output.data();
    memcpy(dest, &device, sizeof(device));
    dest += sizeof(device);
    memcpy(dest, &uid, sizeof(uid));
    dest += sizeof(uid);
    memcpy(dest, &n_nodes, sizeof(n_nodes));
    dest += sizeof(n_nodes);
    for (uint32_t i = 0; i < n_nodes; i++) {
        memcpy(dest + i * sizeof(uint64_t), &cgraph->nodes[i], sizeof(uint64_t));
    }
    dest += n_nodes * sizeof(uint64_t);
    memcpy(dest, &n_tensors, sizeof(n_tensors));
    dest += sizeof(n_tensors);
    rpc_tensor * out_tensors = (rpc_tensor *)dest;
    memcpy(out_tensors, tensors.data(), n_tensors * sizeof(rpc_tensor));
    size_t arena_bytes = 0;
    GGML_ASSERT(graph_cache_size(n_nodes, n_tensors, arena_bytes));
    return arena_bytes;
}

void rpc_dispatcher::free_buffer(std::shared_ptr<rpc_msg_free_buffer_req> request) {
    std::lock_guard<std::mutex> lock(connection->graph_mutex);
    connection->graphs.clear();
    send(RPC_CMD_FREE_BUFFER, request, sizeof(*request), nullptr, 0, nullptr, 0);
}

void rpc_dispatcher::graph_compute(uint32_t device, const ggml_cgraph * cgraph) {
    std::lock_guard<std::mutex> lock(connection->graph_mutex);
    auto & cache = connection->graphs[device];
    static const bool enabled = [] {
        const char * value = std::getenv("GGML_RPC_GRAPH_CACHE");
        return !value || std::strcmp(value, "0") != 0;
    }();
    const uint64_t uid = enabled ? cgraph->uid : 0;

    GGML_ASSERT(cgraph->n_nodes > 0);
    bool reuse = uid != 0 && cache.find(uid) != nullptr;
    if (reuse) {
        auto request = std::make_shared<rpc_msg_graph_recompute_req>();
        request->device = device;
        request->uid = uid;
        send_async(RPC_CMD_GRAPH_RECOMPUTE, request, sizeof(*request));
        ++connection->replay;
    } else {
        auto input = std::make_shared<std::vector<uint8_t>>();
        const size_t arena_bytes = serialize_graph(device, cgraph, this, uid, *input);
        std::shared_ptr<const void> data(input, input->data());
        send_async(RPC_CMD_GRAPH_COMPUTE, data, input->size());
        ++connection->full;
        if (cache.cacheable(uid, arena_bytes)) {
            cache.insert(uid, arena_bytes);
        } else {
            ++connection->transient;
        }
    }
}

static enum ggml_status ggml_backend_rpc_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    ggml_backend_rpc_context * rpc_ctx = (ggml_backend_rpc_context *)backend->context;
    rpc_ctx->dispatcher->graph_compute(rpc_ctx->device, cgraph);
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_rpc_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_rpc_context * rpc_ctx = (ggml_backend_rpc_context *)backend->context;
    rpc_ctx->dispatcher->event_record(event);
}

static void ggml_backend_rpc_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    // this is noop for RPC as we have a single stream
    GGML_UNUSED(backend);
    GGML_UNUSED(event);
}

static void ggml_backend_rpc_set_tensor_2d_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_tensor_set_2d(tensor, data, offset, size, n_copies, stride_tensor, stride_data);
    GGML_UNUSED(backend);
}

static void ggml_backend_rpc_get_tensor_2d_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_tensor_get_2d(tensor, data, offset, size, n_copies, stride_tensor, stride_data);
    GGML_UNUSED(backend);
}

static ggml_backend_i ggml_backend_rpc_interface = {
    /* .get_name                = */ ggml_backend_rpc_name,
    /* .free                    = */ ggml_backend_rpc_free,
    /* .set_tensor_async        = */ ggml_backend_rpc_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_rpc_get_tensor_async,
    /* .set_tensor_2d_async     = */ ggml_backend_rpc_set_tensor_2d_async,
    /* .get_tensor_2d_async     = */ ggml_backend_rpc_get_tensor_2d_async,
    /* .cpy_tensor_async        = */ NULL,
    /* .synchronize             = */ ggml_backend_rpc_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_rpc_graph_compute,
    /* .event_record            = */ ggml_backend_rpc_event_record,
    /* .event_wait              = */ ggml_backend_rpc_event_wait,
    /* .graph_optimize          = */ NULL,
};

ggml_backend_buffer_type_t ggml_backend_rpc_buffer_type(const char * endpoint, uint32_t device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);
    std::string buft_name = "RPC" + std::to_string(device) + "[" + std::string(endpoint) + "]";
    // NOTE: buffer types are allocated and never freed; this is by design
    static std::unordered_map<std::string, ggml_backend_buffer_type_t> buft_map;
    auto it = buft_map.find(buft_name);
    if (it != buft_map.end()) {
        return it->second;
    }
    auto dispatcher = get_dispatcher(endpoint);
    if (dispatcher == nullptr) {
        return nullptr;
    }
    size_t alignment = get_alignment(dispatcher, device);
    size_t max_size = get_max_size(dispatcher, device);
    ggml_backend_rpc_buffer_type_context * buft_ctx = new ggml_backend_rpc_buffer_type_context {
        /* .endpoint  = */ endpoint,
        /* .device    = */ device,
        /* .name      = */ buft_name,
        /* .alignment = */ alignment,
        /* .max_size  = */ max_size,
    };
    auto reg = ggml_backend_rpc_add_server(endpoint);
    ggml_backend_buffer_type_t buft = new ggml_backend_buffer_type {
        /* .iface   = */ ggml_backend_rpc_buffer_type_interface,
        /* .device  = */ ggml_backend_reg_dev_get(reg, device),
        /* .context = */ buft_ctx
    };
    buft_map[buft_name] = buft;
    LOG_DBG("[%s] created %s (alignment: %s, max_size: %s)\n", __func__, buft_name.c_str(),
            rpc_log_format_size(alignment).c_str(), rpc_log_format_size(max_size).c_str());
    return buft;
}

ggml_backend_t ggml_backend_rpc_init(const char * endpoint, uint32_t device) {
    std::string dev_name = "RPC" + std::to_string(device) + "[" + std::string(endpoint) + "]";
    auto dispatcher = get_dispatcher(endpoint);
    if (dispatcher == nullptr) {
        return nullptr;
    }
    ggml_backend_rpc_context * ctx = new ggml_backend_rpc_context {
        /* .dispatcher = */ dispatcher,
        /* .endpoint   = */ endpoint,
        /* .device     = */ device,
        /* .name       = */ dev_name,
    };
    auto reg = ggml_backend_rpc_add_server(endpoint);
    LOG_DBG("[%s] %s\n", __func__, dev_name.c_str());
    ggml_backend_t backend = new ggml_backend {
        /* .guid    = */ ggml_backend_rpc_guid(),
        /* .iface   = */ ggml_backend_rpc_interface,
        /* .device  = */ ggml_backend_reg_dev_get(reg, device),
        /* .context = */ ctx
    };
    return backend;
}

bool ggml_backend_is_rpc(ggml_backend_t backend) {
    return backend != NULL && ggml_guid_matches(backend->guid, ggml_backend_rpc_guid());
}

// Direct all-to-all mesh (tensor parallel allreduce without a reduction root)
//
// Every participant - each RPC server and, when it holds a shard, the coordinator itself -
// runs the same ordered sequence of subgraphs. After each subgraph it reads its f32 partial
// back, sends it straight to every other participant over its own link (the coordinator link
// or the dedicated worker-to-worker link), receives theirs, and sums all of them in one fixed
// rank order. Every copy is therefore bit-identical, and the sum order matches the coordinator
// host reduction ((rank0 + rank2) + rank1), so outputs match that path exactly.
//
// Partials travel in pieces of at most one ND chunk, each piece sent to every link before the
// matching piece is received from every link. Each link then carries at most one unacknowledged
// chunk per direction between receives, which keeps the ND credit window from deadlocking when
// both ends send at once.

static constexpr uint32_t RPC_MESH_NO_RANK = UINT32_MAX;
static constexpr size_t   RPC_MESH_PIECE   = RPC_ND_FRAME_SIZE - RPC_ND_FRAME_HEADER_SIZE;
static constexpr int      RPC_MESH_CONNECT_TIMEOUT_MS = 30000;

static_assert(RPC_MESH_PIECE % sizeof(float) == 0, "mesh pieces must contain complete float elements");

static int64_t rpc_mesh_now_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

// sends on the mesh links only post (GGML_RPC_MESH_ASYNC_SEND=0 waits for each completion)
static const bool RPC_MESH_ASYNC_SEND = [] {
    const char * value = std::getenv("GGML_RPC_MESH_ASYNC_SEND");
    return !value || std::strcmp(value, "0") != 0;
}();

// GGML_RPC_MESH_PRIORITY=1 raises the scheduling priority of the threads that run sequences:
// every reduction waits for the slowest rank, so scheduling jitter on any node stalls all of them
static const bool RPC_MESH_PRIORITY = [] {
    const char * value = std::getenv("GGML_RPC_MESH_PRIORITY");
    return value && std::strcmp(value, "1") == 0;
}();

// GGML_RPC_MESH_PIPELINE=0 waits for each readback with a full synchronize instead of a device mark;
// GGML_RPC_MESH_GATE=0 keeps marks but stops recording the next subgraph behind a host gate
static const bool RPC_MESH_PIPELINE = [] {
    const char * value = std::getenv("GGML_RPC_MESH_PIPELINE");
    return !value || std::strcmp(value, "0") != 0;
}();
static const int RPC_MESH_DEBUG_SYNC = [] { // debug: 1 = synchronize after each mark wait
    const char * value = std::getenv("GGML_RPC_MESH_DEBUG_SYNC");
    return value ? std::atoi(value) : 0;
}();
static const bool RPC_MESH_GATE = [] {
    const char * value = std::getenv("GGML_RPC_MESH_GATE");
    return !value || std::strcmp(value, "0") != 0;
}();

// GGML_RPC_MESH_PREARM=0 records each step's readback + mark at the start of the next iteration (as
// before) instead of right behind its graph, which splits a step across two device submissions
static const bool RPC_MESH_PREARM = [] {
    const char * value = std::getenv("GGML_RPC_MESH_PREARM");
    return !value || std::strcmp(value, "0") != 0;
}();

// Half duplex (default; GGML_RPC_MESH_HALF_DUPLEX=0 disables): on each link the lower rank sends
// first and the higher rank replies only after receiving. The USB4 NetworkDirect provider stalls
// ~200 ms (in >0.1% of exchanges) when both directions of a connection carry traffic at the same
// time; this never lets them overlap, at the cost of a second one-way hop per exchange.
static const bool RPC_MESH_HALF_DUPLEX = [] {
    const char * value = std::getenv("GGML_RPC_MESH_HALF_DUPLEX");
    return !value || std::strcmp(value, "0") != 0;
}();

// Ring reduction of large partials (default; GGML_RPC_MESH_RING=0 falls back to the per-piece
// exchange). Partials of more than one piece (prompt processing) on three ranks are reduced with a
// reduce-scatter + all-gather: each rank owns a third of the vector and sums it in the fixed rank
// order, so every rank still gets bit-identical sums. The four phases alternate the ring direction
// (r -> r+1, then r -> r-1, twice) and a rank only sends on the link it has just finished receiving
// on, so like half duplex no link ever carries both directions at once; but each link moves 4/3 of
// the partial in streamed pieces instead of two serialized copies with a round trip per piece.
// f32 wire only (GGML_RPC_MESH_WIRE keeps the per-piece exchange).
static const bool RPC_MESH_RING = [] {
    const char * value = std::getenv("GGML_RPC_MESH_RING");
    return !value || std::strcmp(value, "0") != 0;
}();

// Star exchange (default; GGML_RPC_MESH_STAR=0 restores the all-to-all exchange): single-piece
// (decode) partials are reduced through a root, the coordinator (the last rank). Every other rank
// sends its partial to the root, which sums all of them in the fixed rank order and sends the sum
// back. Each rank sends and receives one message per step, each link carries one direction at a
// time and the worker-to-worker link is not used, so the critical path is one hop to the root and
// one back (on the USB4 cluster the root is also the node that sends fastest). Sums stay bit-identical
// on every rank.
static const bool RPC_MESH_STAR = [] {
    const char * value = std::getenv("GGML_RPC_MESH_STAR");
    return !value || std::strcmp(value, "0") != 0;
}();

// GGML_RPC_MESH_WIRE=f16|bf16 sends partials at half size (opt-in; not bit-identical to f32). Ranks
// still hold identical sums: the star root adds the rounded partials to its own exact one and returns
// the f32 sum, the ring owner of a third keeps the rounded sum it sends, and the all-to-all exchange
// sums the rounded values (its own included) on every rank in the same order.
static const int RPC_MESH_WIRE = [] { // 0 = f32, 1 = f16, 2 = bf16
    const char * value = std::getenv("GGML_RPC_MESH_WIRE");
    if (value && std::strcmp(value, "f16") == 0)  return 1;
    if (value && std::strcmp(value, "bf16") == 0) return 2;
    return 0;
}();

static const uint64_t RPC_MESH_STATS = [] {
    const char * value = std::getenv("GGML_RPC_MESH_STATS");
    return value ? strtoull(value, nullptr, 10) : 0ull;
}();

struct rpc_mesh_link {
    uint32_t   rank;
    socket_ptr sock;
};

// f32 <-> f16 for the mesh wire format with the F16C instructions when the CPU has them (the generic
// ggml row conversions are scalar, ~1.3 ms for a prompt-processing partial). Both round to nearest even.
#if defined(__clang__) && (defined(__x86_64__) || defined(_M_X64))
#define RPC_MESH_F16C 1
static const bool rpc_mesh_has_f16c = [] {
    int info[4] = {};
#ifdef _WIN32
    __cpuid(info, 1);
#else
    __cpuid(1, info[0], info[1], info[2], info[3]);
#endif
    return ((info[2] >> 28) & 1) && ((info[2] >> 29) & 1); // AVX and F16C
}();

__attribute__((target("avx,f16c"))) static void rpc_mesh_f32_to_f16_f16c(const float * x, uint16_t * y, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm_storeu_si128((__m128i *) (y + i), _mm256_cvtps_ph(_mm256_loadu_ps(x + i), _MM_FROUND_TO_NEAREST_INT));
    }
    if (i < n) {
        ggml_fp32_to_fp16_row(x + i, (ggml_fp16_t *) (y + i), (int64_t) (n - i));
    }
}

__attribute__((target("avx,f16c"))) static void rpc_mesh_f16_to_f32_f16c(const uint16_t * y, float * x, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(x + i, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (y + i))));
    }
    if (i < n) {
        ggml_fp16_to_fp32_row((const ggml_fp16_t *) (y + i), x + i, (int64_t) (n - i));
    }
}
#endif

struct rpc_mesh_rank {
    ggml_backend_t             backend = nullptr;
    uint32_t                   rank    = 0;
    std::vector<rpc_mesh_link> links;
    std::vector<uint32_t>      order;  // summation order over ranks

    // host staging [local | sum0 | sum1]; pinned when the device offers a host buffer type, so
    // the readback and the upload record plain copies instead of synchronous staging round-trips
    ggml_backend_buffer_ptr           pinned;
    std::vector<uint8_t>              plain;
    uint8_t *                         base = nullptr;
    size_t                            cap  = 0;
    std::vector<std::vector<uint8_t>> rx;  // indexed by rank
    std::vector<uint16_t>             tx16; // own partial in the wire format (RPC_MESH_WIRE != 0)
    std::vector<float>                dec;  // decode scratch for the sum

    // optional device-side host gate (Vulkan): lets the next subgraph be recorded and submitted
    // while the exchange of the previous partial is still in flight
    void * (*gate_close)(ggml_backend_t) = nullptr;
    void   (*gate_open)(ggml_backend_t, void *) = nullptr;
    // optional device-side completion marks (Vulkan): wait for a readback without a full synchronize
    void * (*mark)(ggml_backend_t) = nullptr;
    void   (*mark_wait)(ggml_backend_t, void *) = nullptr;

    // a single-piece partial that has been sent but not yet received from the peers
    ggml_tensor * pending      = nullptr;
    size_t        pending_step = 0;

    uint64_t n_ar = 0, n_seq = 0, n_gated = 0;
    // per-step samples for GGML_RPC_MESH_STATS percentiles (pipelined path only):
    //   gpu = previous gate open -> this step's partial visible on the host (gate latency + compute + mark latency)
    //   xch = partial visible -> all peers' partials received
    std::vector<float> s_gpu[2], s_xch[2]; // [step parity]: one attention and one FFN/MoE allreduce per layer
    std::vector<float> s_cmp[2];           // GPU execution of the step's graph, from device wall-clock stamps
    std::vector<double>   step_exec_sum;   // per step index: summed graph exec (us) and count, for the slowest-steps list
    std::vector<uint32_t> step_exec_n;
    float  max_xch = 0, max_gpu = 0;       // slowest exchange / GPU phase in the window and their step
    size_t max_xch_step = 0, max_gpu_step = 0, max_xch_S = 0;
    int64_t t_last_open = 0;
    // queue each step's readback + mark right behind its graph (one device submission per step);
    // only for backends whose marks don't flush on their own (ROCm/CUDA)
    bool prearm = false;
    // optional device wall-clock stamps (HIP): slot 2*i = before graph i, 2*i+1 = after it
    static constexpr size_t STAMP_STEPS = 4096;
    void     (*stamp)(ggml_backend_t, uint64_t *) = nullptr;
    uint64_t * stamps    = nullptr;
    double     stamp_mhz = 0.0;
    int64_t  t_get = 0, t_send = 0, t_xchg = 0, t_sum = 0, t_seq = 0;
    int64_t  t_launch = 0, t_gap = 0, t_last_end = 0;
    uint64_t n_launch = 0;
    std::vector<int64_t> t_wait; // per link: time blocked receiving from that rank

    rpc_mesh_rank(ggml_backend_t backend, uint32_t rank, uint32_t nranks) : backend(backend), rank(rank), rx(nranks) {
        order.push_back(0);
        if (nranks > 1) {
            order.push_back(nranks - 1);
        }
        for (uint32_t r = 1; r + 1 < nranks; r++) {
            order.push_back(r);
        }
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
        if (RPC_MESH_PIPELINE) {
            mark      = (void * (*)(ggml_backend_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_host_mark");
            mark_wait = (void (*)(ggml_backend_t, void *)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_host_mark_wait");
            if (!mark || !mark_wait) {
                mark      = nullptr;
                mark_wait = nullptr;
            }
        }
        {
            const char * bname = ggml_backend_name(backend);
            prearm = RPC_MESH_PREARM && (std::strncmp(bname, "ROCm", 4) == 0 || std::strncmp(bname, "CUDA", 4) == 0);
        }
        if (RPC_MESH_STATS) {
            auto stamp_alloc = (void * (*)(ggml_backend_t, size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_gpu_stamp_alloc");
            auto stamp_mhz_fn = (double (*)(ggml_backend_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_gpu_stamp_mhz");
            stamp = (void (*)(ggml_backend_t, uint64_t *)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_gpu_stamp");
            if (stamp && stamp_alloc && stamp_mhz_fn) {
                stamps    = (uint64_t *) stamp_alloc(backend, 2*STAMP_STEPS);
                stamp_mhz = stamp_mhz_fn(backend);
            }
            if (!stamps || stamp_mhz <= 0.0) {
                stamp = nullptr;
            }
        }
        if (mark && RPC_MESH_GATE) {
            gate_close = (void * (*)(ggml_backend_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_host_gate_close");
            gate_open  = (void (*)(ggml_backend_t, void *)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_host_gate_open");
            if (!gate_close || !gate_open) {
                gate_close = nullptr;
                gate_open  = nullptr;
            }
        }
    }

    ~rpc_mesh_rank() {
        if (backend) {
            ggml_backend_synchronize(backend); // the last upload may still read the sum buffer
        }
    }

    bool reserve(size_t bytes) {
        if (bytes <= cap) {
            return true;
        }
        ggml_backend_synchronize(backend);
        pinned.reset();
        plain.clear();
        base = nullptr;
        ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend));
        if (buft) {
            pinned.reset(ggml_backend_buft_alloc_buffer(buft, 3*bytes));
            if (pinned) {
                base = (uint8_t *) ggml_backend_buffer_get_base(pinned.get());
            }
        }
        if (!base) {
            plain.resize(3*bytes);
            base = plain.data();
        }
        for (const auto & l : links) {
            rx[l.rank].resize(bytes);
        }
        if (RPC_MESH_WIRE) {
            tx16.resize(bytes/sizeof(float));
            dec.resize(bytes/sizeof(float));
        }
        cap = bytes;
        return true;
    }

    float * sum_buf(size_t step) {
        return (float *) (base + (1 + (step & 1))*cap);
    }

    // Reads the partial back once the subgraph that produced it has finished.
    bool readback(ggml_tensor * node) {
        const size_t bytes = ggml_nbytes(node);
        if (!reserve(bytes)) {
            return false;
        }
        const int64_t t0 = rpc_mesh_now_us();
        if (node->flags & GGML_TENSOR_FLAG_COMPUTE) {
            ggml_backend_tensor_get_async(backend, node, base, 0, bytes);
            ggml_backend_synchronize(backend);
        } else {
            memset(base, 0, bytes); // zero-sized slice: contributes nothing but still receives the sum
        }
        t_get += rpc_mesh_now_us() - t0;
        if (t_wait.size() != links.size()) {
            t_wait.assign(links.size(), 0);
        }
        return true;
    }

    // the bytes that go on the wire for the f32 piece [off, off + n) of `base`; converts it first
    // when a half-size wire format is used
    const uint8_t * wire_piece(size_t off, size_t n, size_t & woff, size_t & wn) {
        if (!RPC_MESH_WIRE) {
            woff = off;
            wn   = n;
            return base + off;
        }
        const size_t i0 = off/sizeof(float), cnt = n/sizeof(float);
        wire_encode((const float *) base + i0, tx16.data() + i0, cnt);
        woff = i0*sizeof(uint16_t);
        wn   = cnt*sizeof(uint16_t);
        return (const uint8_t *) tx16.data() + woff;
    }

    static size_t wire_bytes(size_t n) {
        return RPC_MESH_WIRE ? n/sizeof(float)*sizeof(uint16_t) : n;
    }

    static void wire_encode(const float * x, uint16_t * y, size_t n) {
#ifdef RPC_MESH_F16C
        if (RPC_MESH_WIRE == 1 && rpc_mesh_has_f16c) {
            rpc_mesh_f32_to_f16_f16c(x, y, n);
            return;
        }
#endif
        if (RPC_MESH_WIRE == 1) {
            ggml_fp32_to_fp16_row(x, (ggml_fp16_t *) y, (int64_t) n);
        } else {
            ggml_fp32_to_bf16_row(x, (ggml_bf16_t *) y, (int64_t) n);
        }
    }

    static void wire_decode(const uint16_t * y, float * x, size_t n) {
#ifdef RPC_MESH_F16C
        if (RPC_MESH_WIRE == 1 && rpc_mesh_has_f16c) {
            rpc_mesh_f16_to_f32_f16c(y, x, n);
            return;
        }
#endif
        if (RPC_MESH_WIRE == 1) {
            ggml_fp16_to_fp32_row((const ggml_fp16_t *) y, x, (int64_t) n);
        } else {
            ggml_bf16_to_fp32_row((const ggml_bf16_t *) y, x, (int64_t) n);
        }
    }

    bool send_piece(size_t off, size_t n) {
        const int64_t t0 = rpc_mesh_now_us();
        size_t woff, wn;
        const uint8_t * src = wire_piece(off, n, woff, wn);
        for (auto & l : links) {
            if (!l.sock->send_data(src, wn)) {
                GGML_LOG_ERROR("[RPC mesh] rank %u: send to rank %u failed\n", rank, l.rank);
                return false;
            }
        }
        const int64_t dt = rpc_mesh_now_us() - t0;
        t_send += dt;
        t_xchg += dt;
        return true;
    }

    // send + receive one piece with every peer
    bool exchange_piece(size_t off, size_t n) {
        if (!RPC_MESH_HALF_DUPLEX) {
            return send_piece(off, n) && recv_piece(off, n);
        }
        int64_t t0 = rpc_mesh_now_us();
        size_t woff, wn;
        const uint8_t * src = wire_piece(off, n, woff, wn);
        for (auto & l : links) {
            if (rank < l.rank && !l.sock->send_data(src, wn)) {
                GGML_LOG_ERROR("[RPC mesh] rank %u: send to rank %u failed\n", rank, l.rank);
                return false;
            }
        }
        int64_t t1 = rpc_mesh_now_us();
        t_send += t1 - t0;
        t_xchg += t1 - t0;
        t0 = t1;
        for (size_t k = 0; k < links.size(); k++) {
            auto & l = links[k];
            if (!l.sock->recv_data(rx[l.rank].data() + woff, wn)) {
                GGML_LOG_ERROR("[RPC mesh] rank %u: receive from rank %u failed\n", rank, l.rank);
                return false;
            }
            t1 = rpc_mesh_now_us();
            t_wait[k] += t1 - t0;
            t_xchg    += t1 - t0;
            t0 = t1;
            if (rank > l.rank) {
                if (!l.sock->send_data(src, wn)) {
                    GGML_LOG_ERROR("[RPC mesh] rank %u: send to rank %u failed\n", rank, l.rank);
                    return false;
                }
                t1 = rpc_mesh_now_us();
                t_send += t1 - t0;
                t_xchg += t1 - t0;
                t0 = t1;
            }
        }
        return true;
    }

    bool recv_piece(size_t off, size_t n) {
        int64_t t0 = rpc_mesh_now_us();
        const size_t woff = RPC_MESH_WIRE ? off/sizeof(float)*sizeof(uint16_t) : off;
        const size_t wn   = wire_bytes(n);
        for (size_t k = 0; k < links.size(); k++) {
            auto & l = links[k];
            if (!l.sock->recv_data(rx[l.rank].data() + woff, wn)) {
                GGML_LOG_ERROR("[RPC mesh] rank %u: receive from rank %u failed\n", rank, l.rank);
                return false;
            }
            const int64_t t1 = rpc_mesh_now_us();
            t_wait[k] += t1 - t0;
            t_xchg    += t1 - t0;
            t0 = t1;
        }
        return true;
    }

    // Sums all partials in the fixed rank order into the step's sum buffer.
    void sum(size_t bytes, size_t step) {
        const int64_t t0 = rpc_mesh_now_us();
        const size_t count = bytes/sizeof(float);
        auto src = [&](uint32_t r) -> const float * {
            return (const float *) (r == rank ? base : rx[r].data());
        };
        float * out = sum_buf(step);
        if (RPC_MESH_WIRE) {
            // every rank sums the same rounded values (its own included) in the same order
            auto decode = [&](uint32_t r, float * dst) {
                const uint16_t * w = r == rank ? tx16.data() : (const uint16_t *) rx[r].data();
                wire_decode(w, dst, count);
            };
            decode(order[0], out);
            for (size_t k = 1; k < order.size(); k++) {
                decode(order[k], dec.data());
                for (size_t i = 0; i < count; i++) {
                    out[i] = out[i] + dec[i];
                }
            }
        } else {
            memcpy(out, src(order[0]), bytes);
            for (size_t k = 1; k < order.size(); k++) {
                const float * p = src(order[k]);
                for (size_t i = 0; i < count; i++) {
                    out[i] = out[i] + p[i];
                }
            }
        }
        t_sum += rpc_mesh_now_us() - t0;
        n_ar++;
    }

    // One ring phase: streams [so, so + sn) of `src` to links[ks] while receiving [ro, ro + rn) of
    // `dst` from links[kr], alternating one piece each way so no link backs up more than a piece.
    bool ring_phase(const uint8_t * src, size_t so, size_t sn, size_t ks, uint8_t * dst, size_t ro, size_t rn, size_t kr) {
        int64_t t0 = rpc_mesh_now_us();
        for (size_t s = 0, r = 0; s < sn || r < rn; ) {
            if (s < sn) {
                const size_t n = std::min(RPC_MESH_PIECE, sn - s);
                if (!links[ks].sock->send_data(src + so + s, n)) {
                    GGML_LOG_ERROR("[RPC mesh] rank %u: send to rank %u failed\n", rank, links[ks].rank);
                    return false;
                }
                s += n;
                const int64_t t1 = rpc_mesh_now_us();
                t_send += t1 - t0;
                t_xchg += t1 - t0;
                t0 = t1;
            }
            if (r < rn) {
                const size_t n = std::min(RPC_MESH_PIECE, rn - r);
                if (!links[kr].sock->recv_data(dst + ro + r, n)) {
                    GGML_LOG_ERROR("[RPC mesh] rank %u: receive from rank %u failed\n", rank, links[kr].rank);
                    return false;
                }
                r += n;
                const int64_t t1 = rpc_mesh_now_us();
                t_wait[kr] += t1 - t0;
                t_xchg     += t1 - t0;
                t0 = t1;
            }
        }
        return true;
    }

    bool star_ok(size_t bytes) const {
        return RPC_MESH_STAR && bytes <= RPC_MESH_PIECE && links.size() + 1 == rx.size();
    }

    // Single-piece allreduce through the root (see GGML_RPC_MESH_STAR) into the step's sum buffer.
    // With GGML_RPC_MESH_WIRE the partials travel to the root at half size; the root adds them to its
    // own exact partial and returns the f32 sum, so every rank still holds the same values.
    bool star_exchange(size_t bytes, size_t step) {
        const uint32_t root = (uint32_t) rx.size() - 1;
        float * out = sum_buf(step);
        const size_t wn = wire_bytes(bytes);
        int64_t t0 = rpc_mesh_now_us();
        if (rank != root) {
            size_t k = 0;
            while (k < links.size() && links[k].rank != root) {
                k++;
            }
            if (k == links.size()) {
                GGML_LOG_ERROR("[RPC mesh] rank %u: no link to root rank %u\n", rank, root);
                return false;
            }
            size_t woff, wlen;
            const uint8_t * src = wire_piece(0, bytes, woff, wlen);
            if (!links[k].sock->send_data(src, wlen)) {
                GGML_LOG_ERROR("[RPC mesh] rank %u: send to rank %u failed\n", rank, root);
                return false;
            }
            int64_t t1 = rpc_mesh_now_us();
            t_send += t1 - t0;
            t_xchg += t1 - t0;
            t0 = t1;
            if (!links[k].sock->recv_data(out, bytes)) {
                GGML_LOG_ERROR("[RPC mesh] rank %u: receive from rank %u failed\n", rank, root);
                return false;
            }
            t1 = rpc_mesh_now_us();
            t_wait[k] += t1 - t0;
            t_xchg    += t1 - t0;
            n_ar++;
            return true;
        }
        for (size_t k = 0; k < links.size(); k++) {
            if (!links[k].sock->recv_data(rx[links[k].rank].data(), wn)) {
                GGML_LOG_ERROR("[RPC mesh] rank %u: receive from rank %u failed\n", rank, links[k].rank);
                return false;
            }
            const int64_t t1 = rpc_mesh_now_us();
            t_wait[k] += t1 - t0;
            t_xchg    += t1 - t0;
            t0 = t1;
        }
        if (RPC_MESH_WIRE) {
            const size_t count = bytes/sizeof(float);
            for (size_t k = 0; k < order.size(); k++) {
                const float * p = (const float *) base;
                if (order[k] != rank) {
                    wire_decode((const uint16_t *) rx[order[k]].data(), dec.data(), count);
                    p = dec.data();
                }
                if (k == 0) {
                    memcpy(out, p, bytes);
                } else {
                    for (size_t i = 0; i < count; i++) {
                        out[i] = out[i] + p[i];
                    }
                }
            }
            t_sum += rpc_mesh_now_us() - t0;
            n_ar++;
        } else {
            sum(bytes, step);
        }
        t0 = rpc_mesh_now_us();
        for (auto & l : links) {
            if (!l.sock->send_data(out, bytes)) {
                GGML_LOG_ERROR("[RPC mesh] rank %u: send to rank %u failed\n", rank, l.rank);
                return false;
            }
        }
        const int64_t dt = rpc_mesh_now_us() - t0;
        t_send += dt;
        t_xchg += dt;
        return true;
    }

    bool ring_ok(size_t bytes) const {
        return RPC_MESH_RING && bytes > RPC_MESH_PIECE && rx.size() == 3 && links.size() == 2;
    }

    // Reduce-scatter + all-gather of the partial in `base` over the three-rank ring (see
    // GGML_RPC_MESH_RING) into the step's sum buffer.
    bool ring_allreduce(size_t bytes, size_t step) {
        if (RPC_MESH_WIRE) {
            return ring_allreduce_wire(bytes, step);
        }
        const uint32_t nx = (rank + 1) % 3, pv = (rank + 2) % 3;
        const size_t kn = links[0].rank == nx ? 0 : 1, kp = 1 - kn;
        const size_t count = bytes/sizeof(float);
        auto lo  = [&](uint32_t r) { return count*r/3*sizeof(float); }; // rank r owns [lo(r), lo(r + 1))
        auto len = [&](uint32_t r) { return lo(r + 1) - lo(r); };
        uint8_t * out = (uint8_t *) sum_buf(step);
        // reduce-scatter: the next rank's third goes to it, then the previous rank's third to it
        if (!ring_phase(base, lo(nx), len(nx), kn, rx[pv].data(), lo(rank), len(rank), kp) ||
            !ring_phase(base, lo(pv), len(pv), kp, rx[nx].data(), lo(rank), len(rank), kn)) {
            return false;
        }
        const int64_t t0 = rpc_mesh_now_us();
        {
            auto src = [&](uint32_t r) -> const float * {
                return (const float *) (r == rank ? base : rx[r].data());
            };
            const size_t i0 = lo(rank)/sizeof(float), i1 = lo(rank + 1)/sizeof(float);
            float * o = (float *) out;
            memcpy(o + i0, src(order[0]) + i0, len(rank));
            for (size_t k = 1; k < order.size(); k++) {
                const float * p = src(order[k]);
                for (size_t i = i0; i < i1; i++) {
                    o[i] = o[i] + p[i];
                }
            }
        }
        t_sum += rpc_mesh_now_us() - t0;
        n_ar++;
        // all-gather: the own summed third goes to the next rank, then to the previous one
        return ring_phase(out, lo(rank), len(rank), kn, out, lo(pv), len(pv), kp) &&
               ring_phase(out, lo(rank), len(rank), kp, out, lo(nx), len(nx), kn);
    }

    // ring_allreduce with GGML_RPC_MESH_WIRE: the thirds travel at half size in both halves of the ring.
    // The owner sums its own exact partial with the others' rounded ones and keeps the rounded sum it
    // sends, so every rank holds the same values.
    bool ring_allreduce_wire(size_t bytes, size_t step) {
        const uint32_t nx = (rank + 1) % 3, pv = (rank + 2) % 3;
        const size_t kn = links[0].rank == nx ? 0 : 1, kp = 1 - kn;
        const size_t count = bytes/sizeof(float);
        const size_t es = sizeof(uint16_t);
        auto lo  = [&](uint32_t r) { return count*r/3; }; // in elements; rank r owns [lo(r), lo(r + 1))
        auto len = [&](uint32_t r) { return lo(r + 1) - lo(r); };
        const float * own = (const float *) base;
        float *       out = sum_buf(step);
        uint16_t *    w   = tx16.data();
        int64_t t0 = rpc_mesh_now_us();
        wire_encode(own + lo(nx), w + lo(nx), len(nx));
        wire_encode(own + lo(pv), w + lo(pv), len(pv));
        t_sum += rpc_mesh_now_us() - t0;
        // reduce-scatter: the next rank's third goes to it, then the previous rank's third to it
        if (!ring_phase((const uint8_t *) w, lo(nx)*es, len(nx)*es, kn, rx[pv].data(), lo(rank)*es, len(rank)*es, kp) ||
            !ring_phase((const uint8_t *) w, lo(pv)*es, len(pv)*es, kp, rx[nx].data(), lo(rank)*es, len(rank)*es, kn)) {
            return false;
        }
        t0 = rpc_mesh_now_us();
        const size_t i0 = lo(rank), n = len(rank);
        for (size_t k = 0; k < order.size(); k++) {
            const float * p = own + i0;
            if (order[k] != rank) {
                wire_decode((const uint16_t *) rx[order[k]].data() + i0, dec.data() + i0, n);
                p = dec.data() + i0;
            }
            if (k == 0) {
                memcpy(out + i0, p, n*sizeof(float));
            } else {
                for (size_t i = 0; i < n; i++) {
                    out[i0 + i] = out[i0 + i] + p[i];
                }
            }
        }
        wire_encode(out + i0, w + i0, n);
        wire_decode(w + i0, out + i0, n);
        t_sum += rpc_mesh_now_us() - t0;
        n_ar++;
        // all-gather: the own rounded third goes to the next rank, then to the previous one
        if (!ring_phase((const uint8_t *) w, i0*es, n*es, kn, rx[pv].data(), lo(pv)*es, len(pv)*es, kp) ||
            !ring_phase((const uint8_t *) w, i0*es, n*es, kp, rx[nx].data(), lo(nx)*es, len(nx)*es, kn)) {
            return false;
        }
        t0 = rpc_mesh_now_us();
        wire_decode((const uint16_t *) rx[pv].data() + lo(pv), out + lo(pv), len(pv));
        wire_decode((const uint16_t *) rx[nx].data() + lo(nx), out + lo(nx), len(nx));
        t_sum += rpc_mesh_now_us() - t0;
        return true;
    }

    // Reduces the f32 tensor `node` (the last node of the subgraph just enqueued on `backend`)
    // across all ranks and enqueues the upload of the sum back into it.
    bool allreduce(ggml_tensor * node, size_t step) {
        const size_t bytes = ggml_nbytes(node);
        if (!readback(node)) {
            return false;
        }
        if (ring_ok(bytes)) {
            if (!ring_allreduce(bytes, step)) {
                return false;
            }
            ggml_backend_tensor_set_async(backend, node, sum_buf(step), 0, bytes);
            return true;
        }
        for (size_t off = 0; off < bytes; off += RPC_MESH_PIECE) {
            const size_t n = std::min(RPC_MESH_PIECE, bytes - off);
            if (!exchange_piece(off, n)) {
                return false;
            }
        }
        sum(bytes, step);
        ggml_backend_tensor_set_async(backend, node, sum_buf(step), 0, bytes);
        return true;
    }

    // enqueues one subgraph of the sequence; the CPU recording time is on the critical path
    // unless a host gate lets it overlap the exchange
    bool launch(ggml_cgraph * graph, size_t idx = SIZE_MAX) {
        const int64_t t0 = rpc_mesh_now_us();
        const bool stamped = stamp && idx != SIZE_MAX;
        if (stamped) {
            stamp(backend, &stamps[2*(idx % STAMP_STEPS)]);
        }
        const bool ok = ggml_backend_graph_compute_async(backend, graph) == GGML_STATUS_SUCCESS;
        if (stamped) {
            stamp(backend, &stamps[2*(idx % STAMP_STEPS) + 1]);
        }
        t_launch += rpc_mesh_now_us() - t0;
        n_launch++;
        return ok;
    }

    // Runs subgraph `s` of a sequence, then starts the allreduce of its last node if `has_ar`.
    // A single-piece partial is only sent here; it is received and summed while the next
    // subgraph is being recorded behind a closed host gate. `may_gate` must only be set for a
    // graph this backend has run before, so recording it cannot need to wait for the device
    // (buffer growth), which would deadlock behind the gate.
    bool step(ggml_cgraph * graph, size_t s, bool has_ar, bool may_gate) {
        if (pending) {
            ggml_tensor * node = pending;
            const size_t bytes = ggml_nbytes(node);
            pending = nullptr;
            if (gate_close && may_gate) {
                void * gate = gate_close(backend);
                ggml_backend_tensor_set_async(backend, node, sum_buf(pending_step), 0, bytes);
                bool ok = launch(graph) && recv_piece(0, bytes);
                if (ok) {
                    sum(bytes, pending_step);
                }
                gate_open(backend, gate); // always: the device must never be left waiting
                n_gated++;
                if (!ok) {
                    return false;
                }
            } else {
                if (!recv_piece(0, bytes)) {
                    return false;
                }
                sum(bytes, pending_step);
                ggml_backend_tensor_set_async(backend, node, sum_buf(pending_step), 0, bytes);
                if (!launch(graph)) {
                    return false;
                }
            }
        } else if (!launch(graph)) {
            return false;
        }
        if (!has_ar) {
            return true;
        }
        ggml_tensor * node = graph->nodes[graph->n_nodes - 1];
        if (ggml_nbytes(node) > RPC_MESH_PIECE) {
            return allreduce(node, s);
        }
        if (!readback(node) || !send_piece(0, ggml_nbytes(node))) {
            return false;
        }
        pending      = node;
        pending_step = s;
        return true;
    }

    // Runs a whole sequence. With host marks and gates the device never idles on the host's
    // recording: while subgraph s computes, its readback is queued behind it, the upload of its
    // (not yet computed) sum and subgraph s+1 are recorded behind a closed gate, and only then
    // does the host wait for the partial, exchange it, sum it and open the gate.
    // seen[s] must only be set for graphs this backend has run before (see step()).
    bool run(const std::vector<ggml_cgraph *> & graphs, const std::vector<uint8_t> & has_ar, const std::vector<uint8_t> & seen) {
        const size_t S = graphs.size();
        t_last_open = 0; // the first step of a sequence follows the coordinator's per-token gap
        if (!mark) {
            for (size_t s = 0; s < S; s++) {
                if (!step(graphs[s], s, has_ar[s] != 0, seen[s] != 0)) {
                    return false;
                }
            }
            return finish();
        }
        if (S == 0 || !launch(graphs[0], 0)) {
            return S == 0;
        }
        void * pre_mark = nullptr;     // readback + mark already queued behind graph pre_step
        size_t pre_step = SIZE_MAX;
        for (size_t s = 0; s < S; s++) {
            const bool has_next = s + 1 < S;
            if (!has_ar[s]) {
                if (has_next && !launch(graphs[s + 1])) {
                    return false;
                }
                continue;
            }
            ggml_tensor * node = graphs[s]->nodes[graphs[s]->n_nodes - 1];
            const size_t bytes = ggml_nbytes(node);
            if (bytes > RPC_MESH_PIECE) {
                if (!allreduce(node, s) || (has_next && !launch(graphs[s + 1]))) {
                    return false;
                }
                continue;
            }
            if (!reserve(bytes)) {
                return false;
            }
            if (t_wait.size() != links.size()) {
                t_wait.assign(links.size(), 0);
            }
            const bool computed = (node->flags & GGML_TENSOR_FLAG_COMPUTE) != 0;
            void * m = nullptr;
            if (pre_step == s) {
                m = pre_mark;          // queued behind graph s in the previous iteration
                pre_step = SIZE_MAX;
            } else if (computed) {
                ggml_backend_tensor_get_async(backend, node, base, 0, bytes);
                m = mark(backend);
            } else {
                memset(base, 0, bytes);
            }
            void * gate = nullptr;
            if (gate_close && has_next && seen[s + 1]) {
                gate = gate_close(backend);
                ggml_backend_tensor_set_async(backend, node, sum_buf(s), 0, bytes);
                if (!launch(graphs[s + 1], s + 1)) {
                    gate_open(backend, gate);
                    return false;
                }
                n_gated++;
                // queue step s+1's readback + mark behind its graph so the step is one submission. The
                // staging buffer is still being read for step s, but the device only writes it once
                // gate s+1 opens, after this step's partial has been sent and summed.
                if (prearm && has_ar[s + 1]) {
                    ggml_tensor * next = graphs[s + 1]->nodes[graphs[s + 1]->n_nodes - 1];
                    const size_t next_bytes = ggml_nbytes(next);
                    if ((next->flags & GGML_TENSOR_FLAG_COMPUTE) && next_bytes <= RPC_MESH_PIECE && next_bytes <= cap) {
                        ggml_backend_tensor_get_async(backend, next, base, 0, next_bytes);
                        pre_mark = mark(backend);
                        pre_step = s + 1;
                    }
                }
            }
            const int64_t t0 = rpc_mesh_now_us();
            if (m) {
                mark_wait(backend, m);
                if (RPC_MESH_DEBUG_SYNC == 1 && !gate) {
                    ggml_backend_synchronize(backend);
                }
            }
            const int64_t t_seen = rpc_mesh_now_us();
            t_get += t_seen - t0;
            const bool star = star_ok(bytes);
            const bool ok   = star ? star_exchange(bytes, s) : exchange_piece(0, bytes);
            if (RPC_MESH_STATS) {
                if (t_last_open) {
                    const float g = float(t_seen - t_last_open);
                    s_gpu[s & 1].push_back(g);
                    if (g > max_gpu) { max_gpu = g; max_gpu_step = s; }
                }
                if (stamp) {
                    const uint64_t a = ((volatile uint64_t *) stamps)[2*(s % STAMP_STEPS)];
                    const uint64_t b = ((volatile uint64_t *) stamps)[2*(s % STAMP_STEPS) + 1];
                    if (a && b > a) {
                        const double us = double(b - a) / stamp_mhz;
                        s_cmp[s & 1].push_back(float(us));
                        if (step_exec_sum.size() < S) {
                            step_exec_sum.resize(S, 0.0);
                            step_exec_n.resize(S, 0);
                        }
                        step_exec_sum[s] += us;
                        step_exec_n[s]++;
                    }
                }
                const float x = float(rpc_mesh_now_us() - t_seen);
                s_xch[s & 1].push_back(x);
                if (x > max_xch) { max_xch = x; max_xch_step = s; max_xch_S = S; }
            }
            if (ok && !star) {
                sum(bytes, s);
            }
            if (gate) {
                gate_open(backend, gate); // always: the device must never be left waiting
                t_last_open = rpc_mesh_now_us();
            } else {
                t_last_open = 0;
            }
            if (!ok) {
                return false;
            }
            if (!gate) {
                ggml_backend_tensor_set_async(backend, node, sum_buf(s), 0, bytes);
                if (has_next && !launch(graphs[s + 1])) {
                    return false;
                }
            }
        }
        return true;
    }

    // completes an allreduce left pending by the last step (normally none: the last subgraph has no allreduce)
    bool finish() {
        if (!pending) {
            return true;
        }
        ggml_tensor * node = pending;
        const size_t bytes = ggml_nbytes(node);
        pending = nullptr;
        if (!recv_piece(0, bytes)) {
            return false;
        }
        sum(bytes, pending_step);
        ggml_backend_tensor_set_async(backend, node, sum_buf(pending_step), 0, bytes);
        return true;
    }

    void end_sequence(int64_t t_start, const char * who) {
        const int64_t t_end = rpc_mesh_now_us();
        t_seq += t_end - t_start;
        if (t_last_end) {
            t_gap += t_start - t_last_end; // idle between sequences: the coordinator's per-token work
        }
        t_last_end = t_end;
        if (RPC_MESH_STATS && ++n_seq % RPC_MESH_STATS == 0 && n_ar) {
            std::string waits;
            for (size_t k = 0; k < links.size() && k < t_wait.size(); k++) {
                waits += " rank" + std::to_string(links[k].rank) + "=" + std::to_string(t_wait[k]/(int64_t) n_ar);
            }
            // straight to stderr: tools like llama-bench silence the ggml log
            fprintf(stderr, "[RPC mesh] %s rank %u: %" PRIu64 " seq, %.1f ar/seq, %.0f%% gated | per ar: get+sync %.1f us, "
                          "exchange %.1f us (send %.1f, recv wait us:%s), sum+upload %.1f us | launch %.1f us/graph | "
                          "per seq %.2f ms, gap %.2f ms\n",
                          who, rank, RPC_MESH_STATS, double(n_ar)/RPC_MESH_STATS, 100.0*double(n_gated)/n_ar,
                          double(t_get)/n_ar, double(t_xchg)/n_ar, double(t_send)/n_ar,
                          waits.c_str(), double(t_sum)/n_ar, n_launch ? double(t_launch)/n_launch : 0.0,
                          double(t_seq)/RPC_MESH_STATS/1000.0, double(t_gap)/RPC_MESH_STATS/1000.0);
            auto pct = [](std::vector<float> & v, double q) -> double {
                if (v.empty()) return 0.0;
                const size_t k = std::min(v.size() - 1, size_t(q * (v.size() - 1) + 0.5));
                std::nth_element(v.begin(), v.begin() + k, v.end());
                return v[k];
            };
            fprintf(stderr, "[RPC mesh] %s rank %u: slowest exchange %.0f us at step %zu/%zu, slowest gpu phase %.0f us at step %zu\n",
                    who, rank, max_xch, max_xch_step, max_xch_S, max_gpu, max_gpu_step);
            if (!step_exec_sum.empty()) {
                std::vector<std::pair<double, size_t>> v;
                for (size_t i = 0; i < step_exec_sum.size(); i++) {
                    if (step_exec_n[i]) {
                        v.push_back({ step_exec_sum[i]/step_exec_n[i], i });
                    }
                }
                std::sort(v.begin(), v.end(), [](auto & x, auto & y) { return x.first > y.first; });
                std::string top;
                for (size_t i = 0; i < v.size() && i < 12; i++) {
                    top += " " + std::to_string(v[i].second) + ":" + std::to_string((int) v[i].first);
                }
                fprintf(stderr, "[RPC mesh] %s rank %u: slowest steps (index:mean graph exec us):%s\n", who, rank, top.c_str());
                std::fill(step_exec_sum.begin(), step_exec_sum.end(), 0.0);
                std::fill(step_exec_n.begin(), step_exec_n.end(), 0);
            }
            max_xch = max_gpu = 0;
            for (int par = 0; par < 2; par++) {
                if (!s_gpu[par].empty() || !s_xch[par].empty()) {
                    fprintf(stderr, "[RPC mesh] %s rank %u: %s steps us p50/p90/p99 | gpu phase %.0f/%.0f/%.0f | graph exec %.0f/%.0f/%.0f | exchange %.0f/%.0f/%.0f\n",
                            who, rank, par ? "odd " : "even", pct(s_gpu[par], 0.5), pct(s_gpu[par], 0.9), pct(s_gpu[par], 0.99),
                            pct(s_cmp[par], 0.5), pct(s_cmp[par], 0.9), pct(s_cmp[par], 0.99),
                            pct(s_xch[par], 0.5), pct(s_xch[par], 0.9), pct(s_xch[par], 0.99));
                }
                s_gpu[par].clear(); s_xch[par].clear(); s_cmp[par].clear();
            }
            fflush(stderr);
            n_ar = n_gated = n_launch = 0;
            t_get = t_send = t_xchg = t_sum = t_seq = t_launch = t_gap = 0;
            std::fill(t_wait.begin(), t_wait.end(), 0);
        }
    }
};

void ggml_backend_rpc_get_device_memory(const char * endpoint, uint32_t device, size_t * free, size_t * total) {
    auto dispatcher = get_dispatcher(endpoint);
    if (dispatcher == nullptr) {
        *free  = 0;
        *total = 0;
        return;
    }
    auto request = std::make_shared<rpc_msg_get_device_memory_req>();
    request->device = device;
    rpc_msg_get_device_memory_rsp response;
    dispatcher->send(RPC_CMD_GET_DEVICE_MEMORY, request, sizeof(*request), nullptr, 0, &response, sizeof(response));
    LOG_DBG2("[%s] device: %u, free: %s, total: %s\n", __func__, device,
             rpc_log_format_size(response.free_mem).c_str(), rpc_log_format_size(response.total_mem).c_str());
    *free = response.free_mem;
    *total = response.total_mem;
}

// Peer link handshake, mirroring HELLO: the dialing side offers its caps first, the listening
// side answers with its own and then waits for the NetworkDirect connect.
static constexpr uint64_t RPC_MESH_MAGIC = 0x324853454d435052ULL; // RPCMESH2 (private 128.4)

static socket_ptr mesh_open_peer(const char * endpoint, bool listen, uint32_t rank, uint32_t peer_rank) {
    std::string host;
    int port;
    if (!parse_endpoint(endpoint, host, port)) {
        GGML_LOG_ERROR("[RPC mesh] bad peer endpoint '%s'\n", endpoint);
        return nullptr;
    }
    socket_ptr sock;
    if (listen) {
        sock = socket_t::accept_one(host.c_str(), port, RPC_MESH_CONNECT_TIMEOUT_MS);
    } else {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(RPC_MESH_CONNECT_TIMEOUT_MS);
        while (!(sock = socket_t::connect(host.c_str(), port)) && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    }
    if (!sock) {
        GGML_LOG_ERROR("[RPC mesh] rank %u: no link to rank %u via %s\n", rank, peer_rank, endpoint);
        return nullptr;
    }
    sock->use_socket_nd_addr();
    uint64_t hdr[2] = { RPC_MESH_MAGIC, rank };
    uint64_t peer_hdr[2] = {};
    uint8_t local_caps[RPC_CONN_CAPS_SIZE];
    uint8_t remote_caps[RPC_CONN_CAPS_SIZE];
    if (listen) {
        if (!sock->recv_data(peer_hdr, sizeof(peer_hdr)) || !sock->recv_data(remote_caps, sizeof(remote_caps))) {
            return nullptr;
        }
        sock->get_caps(local_caps);
        if (!sock->send_data(hdr, sizeof(hdr)) || !sock->send_data(local_caps, sizeof(local_caps))) {
            return nullptr;
        }
    } else {
        sock->get_caps(local_caps);
        if (!sock->send_data(hdr, sizeof(hdr)) || !sock->send_data(local_caps, sizeof(local_caps)) ||
            !sock->recv_data(peer_hdr, sizeof(peer_hdr)) || !sock->recv_data(remote_caps, sizeof(remote_caps))) {
            return nullptr;
        }
    }
    if (peer_hdr[0] != RPC_MESH_MAGIC || peer_hdr[1] != peer_rank) {
        GGML_LOG_ERROR("[RPC mesh] rank %u: unexpected peer on %s (rank %" PRIu64 ")\n", rank, endpoint, peer_hdr[1]);
        return nullptr;
    }
    sock->update_caps(remote_caps);
    return sock;
}

// RPC server-side implementation

class rpc_server {
public:
    rpc_server(std::vector<ggml_backend_t> all_backends, const char * cache_dir)
        : backends(std::move(all_backends)), cache_dir(cache_dir) {
        stored_graphs.resize(backends.size());
        comm_states.resize(backends.size());
        transient_graphs.resize(backends.size());
        const char * value = std::getenv("GGML_RPC_USE_COUNTS");
        use_counts = !value || std::strcmp(value, "0") != 0;
        GGML_LOG_INFO("RPC_USE_COUNTS enabled=%d protocol=%d.%d.%d\n", int(use_counts),
            RPC_PROTO_MAJOR_VERSION, RPC_PROTO_MINOR_VERSION, RPC_PROTO_PATCH_VERSION);
    }
    ~rpc_server();

    void before_command(uint8_t cmd);
    void hello(rpc_msg_hello_rsp & response);
    bool alloc_buffer(const rpc_msg_alloc_buffer_req & request, rpc_msg_alloc_buffer_rsp & response);
    bool get_alignment(const rpc_msg_get_alignment_req & request, rpc_msg_get_alignment_rsp & response);
    bool get_max_size(const rpc_msg_get_max_size_req & request, rpc_msg_get_max_size_rsp & response);
    bool buffer_get_base(const rpc_msg_buffer_get_base_req & request, rpc_msg_buffer_get_base_rsp & response);
    bool free_buffer(const rpc_msg_free_buffer_req & request);
    bool buffer_clear(const rpc_msg_buffer_clear_req & request);
    bool memset_tensor(const rpc_msg_memset_tensor_req & request);
    bool set_tensor(socket_ptr sock, uint64_t input_size);
    bool set_tensor_2d(const std::vector<uint8_t> & input);
    bool set_tensor_hash(const rpc_msg_set_tensor_hash_req & request, rpc_msg_set_tensor_hash_rsp & response);
    bool get_tensor_2d(const rpc_msg_get_tensor_2d_req & request, std::vector<uint8_t> & response);
    bool get_tensor(const rpc_msg_get_tensor_req & request, std::vector<uint8_t> & response, void * & data);
    bool copy_tensor(const rpc_msg_copy_tensor_req & request, rpc_msg_copy_tensor_rsp & response);
    bool graph_compute(const std::vector<uint8_t> & input);
    bool graph_recompute(const rpc_msg_graph_recompute_req & request);
    bool comm_init(const rpc_msg_comm_init_req & request, rpc_msg_comm_init_rsp & response);
    bool comm_allreduce(const rpc_msg_comm_allreduce_req & request);
    bool comm_free(const rpc_msg_comm_free_req & request);
    bool init_tensor(const rpc_msg_init_tensor_req & request);
    bool get_alloc_size(const rpc_msg_get_alloc_size_req & request, rpc_msg_get_alloc_size_rsp & response);
    bool get_device_memory(const rpc_msg_get_device_memory_req & request, rpc_msg_get_device_memory_rsp & response);
    bool mesh_init(const rpc_msg_mesh_init_req & request, rpc_msg_mesh_init_rsp & response);
    bool graph_compute_seq(const std::vector<uint8_t> & input, rpc_msg_graph_compute_seq_rsp & response);
    void set_client(socket_ptr sock) { client = std::move(sock); }

    struct stored_graph {
        std::vector<uint8_t>   buffer;
        ggml_cgraph          * graph = nullptr;
        ggml_context_ptr       ctx;
    };

private:
    void sync_all_backends();
    void comm_free_device(uint32_t dev_id);
    static bool comm_allreduce_pairwise(void * comm_ctx_v, ggml_tensor ** tensors);
    static bool comm_bootstrap_exchange(void * user_data, const void * send_buf, void * recv_buf, size_t size);
    void finish_pending();
    ggml_status compute_graph(uint32_t device, ggml_cgraph * graph);
    bool get_cached_file(uint64_t hash, std::vector<uint8_t> & data);
    ggml_tensor * deserialize_tensor(struct ggml_context * ctx, const rpc_tensor * tensor);
    ggml_tensor * create_node(uint64_t id,
                              struct ggml_context * ctx,
                              const std::unordered_map<uint64_t, const rpc_tensor*> & tensor_ptrs,
                              std::unordered_map<uint64_t, struct ggml_tensor*> & tensor_map);
    ggml_cgraph * seq_store_graph(uint32_t device, uint64_t uid, const uint8_t * data, size_t size);

    socket_ptr client;
    std::unique_ptr<rpc_mesh_rank> mesh;
    std::vector<std::unique_ptr<std::unordered_map<uint64_t, stored_graph>>> seq_retired; // evicted mid-sequence

    // Per-device state for one communicator.
    struct comm_state {
        // Sockets to the other servers. Rank 0 holds one per peer in rank order, so peers[i] is
        // rank i + 1. Every other rank holds one to rank 0. The pairwise path reduces over peers[0].
        std::vector<socket_ptr> peers;
        uint32_t                rank = 0;
        uint32_t                world = 0;
        ggml_backend_t          pairwise_backend = nullptr;
        ggml_backend_buffer_ptr scratch;
        size_t                  scratch_size = 0;
        std::vector<uint8_t>    send_buf;
        std::vector<uint8_t>    recv_buf;

        // The backend's communicator. Null on the pairwise path, which has none.
        void *                              backend_comm_ctx = nullptr;

        // The chosen reduction, set once a path is agreed. Receives backend_comm_ctx, or
        // comm_state on the pairwise path. A communicator covers one device, so the caller
        // passes a one-element tensor array.
        ggml_backend_comm_allreduce_tensor_t allreduce_fn    = nullptr;
    };

    std::vector<ggml_backend_t> backends;
    const char * cache_dir;
    std::unordered_set<ggml_backend_buffer_t> buffers;
    std::vector<comm_state> comm_states;
    // SET_TENSOR data is received in chunks through this buffer
    std::vector<uint8_t> set_tensor_buf;
    std::vector<rpc_graph_cache<stored_graph>> stored_graphs;
    std::vector<stored_graph> transient_graphs;
    // One pending graph per connection. Drain before cache eviction, mutation or teardown.
    ggml_backend_t pending_backend = nullptr;
    ggml_tensor * pending_result = nullptr;
    uint64_t deferred_graphs = 0;
    uint64_t fused_reads = 0;
    uint64_t fallback_drains = 0;
    bool use_counts = true;
};

void rpc_server::finish_pending() {
    if (pending_backend) {
        ggml_backend_synchronize(pending_backend);
        pending_backend = nullptr;
        pending_result = nullptr;
    }
}

void rpc_server::before_command(uint8_t cmd) {
    if (pending_backend && cmd != RPC_CMD_GET_TENSOR) {
        ++fallback_drains;
        finish_pending();
    }
}

ggml_status rpc_server::compute_graph(uint32_t device, ggml_cgraph * graph) {
    GGML_ASSERT(!pending_backend);
    static const bool enabled = [] {
        const char * value = std::getenv("GGML_RPC_GRAPH_GET_FUSE");
        return value && std::strcmp(value, "1") == 0;
    }();
    ggml_tensor * last = graph->n_nodes > 0 ? graph->nodes[graph->n_nodes - 1] : nullptr;
    const bool eligible = enabled && last && last->buffer && last->type == GGML_TYPE_F32 &&
        (last->flags & GGML_TENSOR_FLAG_COMPUTE) && ggml_is_contiguous(last) &&
        ggml_nbytes(last) > 0 && ggml_nbytes(last) <= 4*1024*1024 &&
        std::strncmp(ggml_backend_name(backends[device]), "Vulkan", 6) == 0;
    if (!eligible) {
        return ggml_backend_graph_compute_async(backends[device], graph);
    }
    const ggml_status status = ggml_backend_graph_compute_async(backends[device], graph);
    if (status == GGML_STATUS_SUCCESS) {
        pending_backend = backends[device];
        pending_result = last;
        ++deferred_graphs;
    }
    return status;
}

void rpc_server::hello(rpc_msg_hello_rsp & response) {
    response.major = RPC_PROTO_MAJOR_VERSION;
    response.minor = RPC_PROTO_MINOR_VERSION;
    response.patch = RPC_PROTO_PATCH_VERSION;
    response.flags = cache_dir ? RPC_DISPATCHER_FLAGS_SEND_TENSOR_HASH : 0;
    response.graph_cache_tag = RPC_GRAPH_CACHE_TAG;
    LOG_DBG("[%s] version: %d.%d.%d\n", __func__, response.major, response.minor, response.patch);
}

bool rpc_server::get_alloc_size(const rpc_msg_get_alloc_size_req & request, rpc_msg_get_alloc_size_rsp & response) {
    uint32_t dev_id = request.device;
    if (dev_id >= backends.size()) {
        return false;
    }
    ggml_backend_buffer_type_t buft;
    struct ggml_init_params params {
        /*.mem_size   =*/ ggml_tensor_overhead()*(1 + GGML_MAX_SRC),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };

    ggml_context_ptr ctx_ptr { ggml_init(params) };
    GGML_ASSERT(ctx_ptr != nullptr);
    ggml_context * ctx = ctx_ptr.get();

    ggml_tensor * tensor = deserialize_tensor(ctx, &request.tensor);
    if (tensor == nullptr) {
        LOG_ERROR("Null tensor pointer passed to server get_alloc_size function.\n");
        return false;
    }
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (request.srcs[i].id != 0) {
            tensor->src[i] = deserialize_tensor(ctx, &request.srcs[i]);
        }
    }

    LOG_DBG2("[%s] device: %u, tensor: %s, buffer: %p, data: %p\n", __func__, dev_id, rpc_log_format_tensor(tensor).c_str(),
             (void*)tensor->buffer, tensor->data);
    if (tensor->buffer == nullptr) {
        //No buffer allocated.
        buft = ggml_backend_get_default_buffer_type(backends[dev_id]);
    } else {
        buft = tensor->buffer->buft;
    }

    response.alloc_size = ggml_backend_buft_get_alloc_size(buft, tensor);

    return true;
}

bool rpc_server::alloc_buffer(const rpc_msg_alloc_buffer_req & request, rpc_msg_alloc_buffer_rsp & response) {
    uint32_t dev_id = request.device;
    if (dev_id >= backends.size()) {
        return false;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backends[dev_id]);
    ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer(buft, request.size);
    response.remote_ptr = 0;
    response.remote_size = 0;
    if (buffer != nullptr) {
        response.remote_ptr = reinterpret_cast<uint64_t>(buffer);
        response.remote_size = buffer->size;
        LOG_DBG("[%s] device: %u, size: %s -> remote_ptr: 0x%" PRIx64 ", remote_size: %s\n",
                __func__, dev_id, rpc_log_format_size(request.size).c_str(), response.remote_ptr,
                rpc_log_format_size(response.remote_size).c_str());
        buffers.insert(buffer);
    } else {
        LOG_WARN("[%s] device: %u, size: %s -> failed\n", __func__, dev_id, rpc_log_format_size(request.size).c_str());
    }
    return true;
}

bool rpc_server::get_alignment(const rpc_msg_get_alignment_req & request, rpc_msg_get_alignment_rsp & response) {
    uint32_t dev_id = request.device;
    if (dev_id >= backends.size()) {
        return false;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backends[dev_id]);
    size_t alignment = ggml_backend_buft_get_alignment(buft);
    LOG_DBG2("[%s] device: %u, alignment: %s\n", __func__, dev_id, rpc_log_format_size(alignment).c_str());
    response.alignment = alignment;
    return true;
}

bool rpc_server::get_max_size(const rpc_msg_get_max_size_req & request, rpc_msg_get_max_size_rsp & response) {
    uint32_t dev_id = request.device;
    if (dev_id >= backends.size()) {
        return false;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backends[dev_id]);
    size_t max_size = ggml_backend_buft_get_max_size(buft);
    LOG_DBG2("[%s] device: %u, max_size: %s\n", __func__, dev_id, rpc_log_format_size(max_size).c_str());
    response.max_size = max_size;
    return true;
}

bool rpc_server::buffer_get_base(const rpc_msg_buffer_get_base_req & request, rpc_msg_buffer_get_base_rsp & response) {
    LOG_DBG2("[%s] remote_ptr: 0x%" PRIx64 "\n", __func__, request.remote_ptr);
    ggml_backend_buffer_t buffer = reinterpret_cast<ggml_backend_buffer_t>(request.remote_ptr);
    if (buffers.find(buffer) == buffers.end()) {
        LOG_ERROR("[%s] buffer not found\n", __func__);
        return false;
    }
    void * base = ggml_backend_buffer_get_base(buffer);
    response.base_ptr = reinterpret_cast<uint64_t>(base);
    return true;
}

bool rpc_server::free_buffer(const rpc_msg_free_buffer_req & request) {
    sync_all_backends();
    LOG_DBG2("[%s] remote_ptr: 0x%" PRIx64 "\n", __func__, request.remote_ptr);
    GGML_ASSERT(!pending_backend);
    ggml_backend_buffer_t buffer = reinterpret_cast<ggml_backend_buffer_t>(request.remote_ptr);
    if (buffers.find(buffer) == buffers.end()) {
        LOG_ERROR("[%s] buffer not found\n", __func__);
        return false;
    }
    // Cached tensor metadata can refer to any buffer on this connection.
    for (auto & graph : stored_graphs) {
        graph.clear();
    }
    ggml_backend_buffer_free(buffer);
    buffers.erase(buffer);
    return true;
}

bool rpc_server::buffer_clear(const rpc_msg_buffer_clear_req & request) {
    sync_all_backends();
    LOG_DBG2("[%s] remote_ptr: 0x%" PRIx64 ", value: %u\n", __func__, request.remote_ptr, request.value);
    ggml_backend_buffer_t buffer = reinterpret_cast<ggml_backend_buffer_t>(request.remote_ptr);
    if (buffers.find(buffer) == buffers.end()) {
        LOG_ERROR("[%s] buffer not found\n", __func__);
        return false;
    }
    ggml_backend_buffer_clear(buffer, request.value);
    return true;
}

bool rpc_server::memset_tensor(const rpc_msg_memset_tensor_req & request) {
    sync_all_backends();
    struct ggml_init_params params {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_ptr { ggml_init(params) };
    GGML_ASSERT(ctx_ptr != nullptr);
    ggml_context * ctx = ctx_ptr.get();
    ggml_tensor * tensor = deserialize_tensor(ctx, &request.tensor);
    if (tensor == nullptr || tensor->buffer == nullptr) {
        LOG_ERROR("[%s] error deserializing tensor\n", __func__);
        return false;
    }

    const uint64_t tensor_size = ggml_nbytes(tensor);
    if (request.offset > tensor_size || request.size > tensor_size - request.offset) {
        LOG_ERROR("[%s] tensor region (offset=%" PRIu64 ", size=%" PRIu64 ") out of tensor bounds [0, %" PRIu64 ")\n",
                       __func__, request.offset, request.size, tensor_size);
        return false;
    }

    const uint64_t buffer_start = (uint64_t) ggml_backend_buffer_get_base(tensor->buffer);
    const uint64_t buffer_size = ggml_backend_buffer_get_size(tensor->buffer);
    if (request.tensor.data < buffer_start) {
        LOG_ERROR("[%s] tensor data before buffer start\n", __func__);
        return false;
    }
    const uint64_t data_offset = request.tensor.data - buffer_start;
    if (data_offset > buffer_size ||
        request.offset > buffer_size - data_offset ||
        request.size > buffer_size - data_offset - request.offset) {
        LOG_ERROR("[%s] tensor region out of buffer bounds\n", __func__);
        return false;
    }
    if (tensor->buffer->iface.memset_tensor == nullptr) {
        LOG_ERROR("[%s] memset not implemented by backend buffer\n", __func__);
        return false;
    }

    LOG_DBG2("[%s] tensor: %s, buffer: %p, data: %p, offset: %" PRIu64 ", size: %s, value: %u\n",
            __func__, rpc_log_format_tensor(tensor).c_str(), (void *) tensor->buffer, tensor->data, request.offset,
            rpc_log_format_size(request.size).c_str(), request.value);
    ggml_backend_tensor_memset(tensor, request.value, request.offset, request.size);
    return true;
}

ggml_tensor * rpc_server::deserialize_tensor(struct ggml_context * ctx, const rpc_tensor * tensor) {
    // Validate tensor type before using it
    if (tensor->type >= GGML_TYPE_COUNT) {
        LOG_ERROR("[%s] invalid tensor type received: %u\n", __func__, tensor->type);
        return nullptr;
    }

    // Fix: Prevent division by zero if blck_size is 0 (e.g., deprecated types)
    if (ggml_blck_size((enum ggml_type)tensor->type) == 0) {
        LOG_ERROR("[%s] invalid tensor type received (blck_size is 0): %u\n", __func__, tensor->type);
        return nullptr;
    }

    ggml_tensor * result = ggml_new_tensor_4d(ctx, (ggml_type) tensor->type,
        tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3]);

    // ggml_new_tensor_4d might fail if dimensions are invalid, although less likely to crash than invalid type
    if (result == nullptr) {
        LOG_ERROR("[%s] ggml_new_tensor_4d failed for type %u\n", __func__, tensor->type);
        return nullptr;
    }

    for (uint32_t i = 0; i < GGML_MAX_DIMS; i++) {
        result->nb[i] = tensor->nb[i];
    }
    result->buffer = reinterpret_cast<ggml_backend_buffer_t>(tensor->buffer);
    if (result->buffer && buffers.find(result->buffer) == buffers.end()) {
        result->buffer = nullptr;
    }

    if (result->buffer && ggml_nelements(result) > 0) {
        // require that the tensor data does not go beyond the buffer end
        uint64_t tensor_size = (uint64_t) ggml_nbytes(result);
        uint64_t buffer_start = (uint64_t) ggml_backend_buffer_get_base(result->buffer);
        uint64_t buffer_size = (uint64_t) ggml_backend_buffer_get_size(result->buffer);
        if (tensor->data + tensor_size < tensor->data ||
            tensor->data < buffer_start || tensor->data + tensor_size > buffer_start + buffer_size) {
            LOG_ERROR("[%s] tensor '%s' (op %s, type %s, ne [%" PRId64 ", %" PRId64 ", %" PRId64 ", %" PRId64 "]) "
                      "data [0x%" PRIx64 ", 0x%" PRIx64 ") out of buffer bounds [0x%" PRIx64 ", 0x%" PRIx64 ")\n",
                      __func__, tensor->name, ggml_op_name((ggml_op) tensor->op), ggml_type_name(result->type),
                      result->ne[0], result->ne[1], result->ne[2], result->ne[3],
                      tensor->data, tensor->data + tensor_size, buffer_start, buffer_start + buffer_size);
            return nullptr;
        }
    }

    result->op = (ggml_op) tensor->op;
    for (uint32_t i = 0; i < GGML_MAX_OP_PARAMS / sizeof(int32_t); i++) {
        result->op_params[i] = tensor->op_params[i];
    }
    result->flags = tensor->flags;
    result->data = reinterpret_cast<void *>(tensor->data);
    ggml_set_name(result, tensor->name);
    return result;
}


bool rpc_server::set_tensor(socket_ptr sock, uint64_t input_size) {
    sync_all_backends();
    // serialization format: | rpc_tensor | cache_flag (1 byte) | offset (8 bytes) | data (size bytes) |
    // only the header is read here, the data is streamed from the socket below
    uint8_t  cache_flag;
    uint64_t offset;
    uint8_t  header[sizeof(rpc_tensor) + sizeof(cache_flag) + sizeof(offset)];
    const size_t header_size = sizeof(header);
    if (input_size < header_size || !sock->recv_data(header, header_size)) {
        return false;
    }
    const rpc_tensor * in_tensor = (const rpc_tensor *)header;
    memcpy(&cache_flag, header + sizeof(rpc_tensor), sizeof(cache_flag));
    memcpy(&offset,     header + sizeof(rpc_tensor) + sizeof(cache_flag), sizeof(offset));
    const size_t size = input_size - header_size;

    struct ggml_init_params params {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_ptr { ggml_init(params) };
    GGML_ASSERT(ctx_ptr != nullptr);
    ggml_context * ctx = ctx_ptr.get();
    ggml_tensor * tensor = deserialize_tensor(ctx, in_tensor);
    if (tensor == nullptr || tensor->buffer == nullptr) {
        LOG_ERROR("[%s] error deserializing tensor\n", __func__);
        return false;
    }
    LOG_DBG2("[%s] tensor: %s, buffer: %p, data: %p, offset: %" PRIu64 ", size: %s\n",
            __func__, rpc_log_format_tensor(tensor).c_str(), (void*)tensor->buffer, tensor->data, offset,
            rpc_log_format_size(size).c_str());

    // sanitize tensor->data
    {
        const size_t p0 = (size_t) ggml_backend_buffer_get_base(tensor->buffer);
        const size_t p1 = p0 + ggml_backend_buffer_get_size(tensor->buffer);

        if (in_tensor->data + offset < p0 || in_tensor->data + offset >= p1 || size > (p1 - in_tensor->data - offset)) {
            LOG_ERROR("[%s] tensor data region (data=0x%" PRIx64 ", offset=%" PRIu64 ", size=%zu) out of buffer bounds [0x%zx, 0x%zx)\n",
                           __func__, in_tensor->data, offset, size, p0, p1);
            return false;
        }
    }

    if (cache_dir && cache_flag) {
        // the whole data is needed to compute the hash
        std::vector<uint8_t> data(size);
        if (!sock->recv_data(data.data(), size)) {
            return false;
        }
        uint64_t hash = fnv_hash(data.data(), size);
        char hash_str[17];
        snprintf(hash_str, sizeof(hash_str), "%016" PRIx64, hash);
        // save to cache_dir/hash_str
        fs::path cache_file = fs::path(cache_dir) / hash_str;
        std::ofstream ofs(cache_file, std::ios::binary);
        ofs.write((const char *)data.data(), size);
        LOG_INFO("[%s] saved to '%s'\n", __func__, cache_file.string().c_str());
        ggml_backend_tensor_set(tensor, data.data(), offset, size);
        return true;
    }

    // a buffer of the tensor size would be allocated and page faulted for every tensor, which is slow
    const size_t chunk_size = 16*1024*1024;
    if (set_tensor_buf.size() < std::min(size, chunk_size)) {
        set_tensor_buf.resize(std::min(size, chunk_size));
    }
    for (size_t done = 0; done < size; ) {
        const size_t n = std::min(size - done, chunk_size);
        if (!sock->recv_data(set_tensor_buf.data(), n)) {
            return false;
        }
        ggml_backend_tensor_set(tensor, set_tensor_buf.data(), offset + done, n);
        done += n;
    }
    return true;
}

bool rpc_server::set_tensor_2d(const std::vector<uint8_t> & input) {
    sync_all_backends();
    // serialization format: | rpc_tensor | offset (8 bytes) | size (8 bytes) | n_copies (8 bytes) | stride (8 bytes) | data (size * n_copies bytes) |
    if (input.size() < sizeof(rpc_tensor) + 4*sizeof(uint64_t)) {
        return false;
    }
    const rpc_tensor * in_tensor = (const rpc_tensor *)input.data();
    uint64_t header[4];
    memcpy(header, input.data() + sizeof(rpc_tensor), sizeof(header));
    const uint64_t offset   = header[0];
    const uint64_t size     = header[1];
    const uint64_t n_copies = header[2];
    const uint64_t stride   = header[3];

    const uint64_t data_size = input.size() - sizeof(rpc_tensor) - 4*sizeof(uint64_t);
    if (n_copies == 0 || size == 0 || size > data_size / n_copies || size * n_copies != data_size) {
        return false;
    }

    struct ggml_init_params params {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_ptr { ggml_init(params) };
    GGML_ASSERT(ctx_ptr != nullptr);
    ggml_context * ctx = ctx_ptr.get();
    ggml_tensor * tensor = deserialize_tensor(ctx, in_tensor);
    if (tensor == nullptr || tensor->buffer == nullptr) {
        LOG_ERROR("[%s] error deserializing tensor\n", __func__);
        return false;
    }
    LOG_DBG2("[%s] tensor: %s, buffer: %p, data: %p, offset: %" PRIu64 ", size: %s, n_copies: %" PRIu64 ", stride: %" PRIu64 "\n",
            __func__, rpc_log_format_tensor(tensor).c_str(), (void*)tensor->buffer, tensor->data, offset,
            rpc_log_format_size(size).c_str(), n_copies, stride);

    // sanitize tensor->data
    {
        if (stride != 0 && n_copies - 1 > (UINT64_MAX - size) / stride) {
            return false;
        }
        const uint64_t span = (n_copies - 1)*stride + size;
        const uint64_t p0 = (uint64_t) ggml_backend_buffer_get_base(tensor->buffer);
        const uint64_t p1 = p0 + ggml_backend_buffer_get_size(tensor->buffer);

        if (in_tensor->data < p0 || in_tensor->data > p1 || offset > p1 - in_tensor->data || span > p1 - in_tensor->data - offset) {
            LOG_ERROR("[%s] tensor data region (data=0x%" PRIx64 ", offset=%" PRIu64 ", span=%" PRIu64 ") out of buffer bounds [0x%" PRIx64 ", 0x%" PRIx64 ")\n",
                      __func__, in_tensor->data, offset, span, p0, p1);
            return false;
        }
        if (offset > ggml_nbytes(tensor) || span > ggml_nbytes(tensor) - offset) {
            LOG_ERROR("[%s] tensor write region (offset=%" PRIu64 ", span=%" PRIu64 ") out of tensor bounds (%zu)\n",
                      __func__, offset, span, ggml_nbytes(tensor));
            return false;
        }
    }

    const void * data = input.data() + sizeof(rpc_tensor) + 4*sizeof(uint64_t);
    ggml_backend_tensor_set_2d(tensor, data, offset, size, n_copies, stride, size);
    return true;
}

bool rpc_server::get_cached_file(uint64_t hash, std::vector<uint8_t> & data) {
    data.clear();
    if (!cache_dir) {
        return false;
    }
    char hash_str[17];
    snprintf(hash_str, sizeof(hash_str), "%016" PRIx64, hash);
    fs::path cache_file = fs::path(cache_dir) / hash_str;
    std::error_code ec;
    if (!fs::exists(cache_file, ec)) {
        return false;
    }
    std::ifstream ifs(cache_file, std::ios::binary);
    ifs.seekg(0, std::ios::end);
    const auto end = ifs.tellg();
    if (!ifs || end <= 0) {
        return false;
    }
    const size_t size = static_cast<size_t>(end);
    ifs.seekg(0, std::ios::beg);
    data.resize(size);
    if (!ifs.read((char *)data.data(), size)) {
        data.clear();
        return false;
    }
    return true;
}

bool rpc_server::set_tensor_hash(const rpc_msg_set_tensor_hash_req & request, rpc_msg_set_tensor_hash_rsp & response)
{
    sync_all_backends();
    struct ggml_init_params params {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_ptr { ggml_init(params) };
    GGML_ASSERT(ctx_ptr != nullptr);
    ggml_context * ctx = ctx_ptr.get();
    ggml_tensor * tensor = deserialize_tensor(ctx, &request.tensor);
    if (tensor == nullptr || tensor->buffer == nullptr) {
        LOG_ERROR("[%s] error deserializing tensor\n", __func__);
        return false;
    }

    std::vector<uint8_t> cached_file;
    if (!get_cached_file(request.hash, cached_file)) {
        LOG_DBG2("[%s] tensor: %s, offset: %" PRIu64 ", hash: 0x%" PRIx64 ", cache miss\n",
                __func__, rpc_log_format_tensor(tensor).c_str(), request.offset, request.hash);
        response.result = 0;
        return true;
    }
    size_t size = cached_file.size();
    LOG_DBG2("[%s] tensor: %s, buffer: %p, data: %p, offset: %" PRIu64 ", size: %s, hash: 0x%" PRIx64 ", cache hit\n",
            __func__, rpc_log_format_tensor(tensor).c_str(), (void*)tensor->buffer, tensor->data, request.offset,
            rpc_log_format_size(size).c_str(), request.hash);

    // sanitize tensor->data
    {
        const size_t p0 = (size_t) ggml_backend_buffer_get_base(tensor->buffer);
        const size_t p1 = p0 + ggml_backend_buffer_get_size(tensor->buffer);

        if (request.tensor.data + request.offset < p0
         || request.tensor.data + request.offset >= p1
         || size > (p1 - request.tensor.data - request.offset)) {
            LOG_ERROR("[%s] tensor data region (data=0x%" PRIx64 ", offset=%" PRIu64 ", size=%zu, hash=0x%" PRIx64 ") out of buffer bounds [0x%zx, 0x%zx)\n",
                           __func__, request.tensor.data, request.offset, size, request.hash, p0, p1);
            return false;
        }
    }
    ggml_backend_tensor_set(tensor, cached_file.data(), request.offset, size);
    response.result = 1;
    return true;
}

bool rpc_server::init_tensor(const rpc_msg_init_tensor_req & request) {
    sync_all_backends();
    struct ggml_init_params params {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_ptr { ggml_init(params) };
    GGML_ASSERT(ctx_ptr != nullptr);
    ggml_context * ctx = ctx_ptr.get();
    ggml_tensor * tensor = deserialize_tensor(ctx, &request.tensor);
    if (tensor == nullptr) {
        LOG_ERROR("Null tensor pointer passed to server init_tensor function.\n");
        return false;
    }
    LOG_DBG2("[%s] tensor: %s, buffer: %p, data: %p\n", __func__, rpc_log_format_tensor(tensor).c_str(),
            (void*)tensor->buffer, tensor->data);
    // Call the backend's buffer_init_tensor function
    ggml_backend_buffer_t buffer = tensor->buffer;
    if (buffer && buffer->iface.init_tensor) {
        buffer->iface.init_tensor(buffer, tensor);
    } else {
        if (!buffer) {
            LOG_ERROR("Tensor with null buffer passed to init_tensor function\n");
        }
    }

    if (tensor->extra != nullptr) {
        // This pointer can either be passed around client/server, or probably better stored server-side and kept track of.
        // Currently unimplemented.
        LOG_ERROR("tensor->extra populated by the backend, this is currently unsupported.\n");
        return false;
    }

    return true;
}

bool rpc_server::get_tensor(const rpc_msg_get_tensor_req & request, std::vector<uint8_t> & response, void * & data) {
    struct ggml_init_params params {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_ptr { ggml_init(params) };
    GGML_ASSERT(ctx_ptr != nullptr);
    ggml_context * ctx = ctx_ptr.get();
    ggml_tensor * tensor = deserialize_tensor(ctx, &request.tensor);
    if (tensor == nullptr || tensor->buffer == nullptr) {
        LOG_ERROR("[%s] error deserializing tensor\n", __func__);
        return false;
    }
    LOG_DBG2("[%s] tensor: %s, buffer: %p, data: %p, offset: %" PRIu64 ", size: %s\n", __func__,
             rpc_log_format_tensor(tensor).c_str(), (void*)tensor->buffer, tensor->data, request.offset,
             rpc_log_format_size(request.size).c_str());

    // sanitize tensor->data
    {
        const size_t p0 = (size_t) ggml_backend_buffer_get_base(tensor->buffer);
        const size_t p1 = p0 + ggml_backend_buffer_get_size(tensor->buffer);

        if (request.tensor.data + request.offset < p0 ||
            request.tensor.data + request.offset >= p1 ||
            request.size > (p1 - request.tensor.data - request.offset)) {
                LOG_ERROR("[%s] requested tensor region (data=0x%" PRIx64 ", offset=%" PRIu64 ", size=%" PRIu64 ") out of buffer bounds [0x%zx, 0x%zx)\n",
                               __func__, request.tensor.data, request.offset, request.size, p0, p1);
                return false;
        }
    }

    const bool fuse = pending_backend && request.offset == 0 &&
        tensor->buffer == pending_result->buffer && tensor->data == pending_result->data &&
        tensor->type == pending_result->type && ggml_are_same_layout(tensor, pending_result) &&
        request.size == ggml_nbytes(pending_result);
    response.resize(request.size, 0);
    data = response.data();
    if (fuse) {
        ggml_backend_tensor_get_async(pending_backend, pending_result, data, 0, request.size);
        finish_pending();
        ++fused_reads;
        if (fused_reads == 1 || fused_reads % 4096 == 0) {
            GGML_LOG_INFO("RPC_GRAPH_GET_FUSE reads=%" PRIu64 " deferred=%" PRIu64 " drains=%" PRIu64 " bytes=%" PRIu64 "\n",
                fused_reads, deferred_graphs, fallback_drains, request.size);
        }
    } else {
        if (pending_backend) {
            ++fallback_drains;
            finish_pending();
        }
        sync_all_backends();
        ggml_backend_tensor_get(tensor, data, request.offset, request.size);
    }
    return true;
}

bool rpc_server::get_tensor_2d(const rpc_msg_get_tensor_2d_req & request, std::vector<uint8_t> & response) {
    sync_all_backends();
    struct ggml_init_params params {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_ptr { ggml_init(params) };
    GGML_ASSERT(ctx_ptr != nullptr);
    ggml_context * ctx = ctx_ptr.get();
    ggml_tensor * tensor = deserialize_tensor(ctx, &request.tensor);
    if (tensor == nullptr || tensor->buffer == nullptr) {
        LOG_ERROR("[%s] error deserializing tensor\n", __func__);
        return false;
    }
    LOG_DBG2("[%s] tensor: %s, buffer: %p, data: %p, offset: %" PRIu64 ", size: %s, n_copies: %" PRIu64 ", stride: %" PRIu64 "\n",
            __func__, rpc_log_format_tensor(tensor).c_str(), (void*)tensor->buffer, tensor->data, request.offset,
            rpc_log_format_size(request.size).c_str(), request.n_copies, request.stride);

    // sanitize tensor->data
    {
        if (request.n_copies == 0 || request.size == 0 || request.size > UINT64_MAX / request.n_copies) {
            return false;
        }
        if (request.stride != 0 && request.n_copies - 1 > (UINT64_MAX - request.size) / request.stride) {
            return false;
        }
        const uint64_t span = (request.n_copies - 1)*request.stride + request.size;
        const uint64_t p0 = (uint64_t) ggml_backend_buffer_get_base(tensor->buffer);
        const uint64_t p1 = p0 + ggml_backend_buffer_get_size(tensor->buffer);

        if (request.tensor.data < p0 || request.tensor.data > p1 || request.offset > p1 - request.tensor.data ||
                span > p1 - request.tensor.data - request.offset) {
            LOG_ERROR("[%s] tensor data region (data=0x%" PRIx64 ", offset=%" PRIu64 ", span=%" PRIu64 ") out of buffer bounds [0x%" PRIx64 ", 0x%" PRIx64 ")\n",
                      __func__, request.tensor.data, request.offset, span, p0, p1);
            return false;
        }
        if (request.offset > ggml_nbytes(tensor) || span > ggml_nbytes(tensor) - request.offset) {
            LOG_ERROR("[%s] tensor read region (offset=%" PRIu64 ", span=%" PRIu64 ") out of tensor bounds (%zu)\n",
                      __func__, request.offset, span, ggml_nbytes(tensor));
            return false;
        }
    }

    response.resize(request.size * request.n_copies, 0);
    ggml_backend_tensor_get_2d(tensor, response.data(), request.offset, request.size, request.n_copies, request.stride, request.size);
    return true;
}

bool rpc_server::copy_tensor(const rpc_msg_copy_tensor_req & request, rpc_msg_copy_tensor_rsp & response) {
    sync_all_backends();
    struct ggml_init_params params {
        /*.mem_size   =*/ 2*ggml_tensor_overhead(),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_ptr { ggml_init(params) };
    GGML_ASSERT(ctx_ptr != nullptr);
    ggml_context * ctx = ctx_ptr.get();

    ggml_tensor * src = deserialize_tensor(ctx, &request.src);
    ggml_tensor * dst = deserialize_tensor(ctx, &request.dst);
    if (src == nullptr || dst == nullptr || src->buffer == nullptr || dst->buffer == nullptr) {
        LOG_ERROR("[%s] error deserializing tensors\n", __func__);
        return false;
    }

    uint64_t src_size   = (uint64_t) ggml_nbytes(src);
    uint64_t dst_data   = (uint64_t) dst->data;
    uint64_t dst_base   = (uint64_t) ggml_backend_buffer_get_base(dst->buffer);
    uint64_t dst_buf_sz = (uint64_t) ggml_backend_buffer_get_size(dst->buffer);

    if (dst_data + src_size > dst_base + dst_buf_sz) {
        LOG_ERROR("[%s] out-of-bounds write in rpc_server::copy_tensor:\n"
                         "    write range : [0x%" PRIx64 ", 0x%" PRIx64 "]\n"
                         "    buffer base: [0x%" PRIx64 ", 0x%" PRIx64 "]\n",
                         __func__,
                         dst_data,
                         dst_data + src_size,
                         dst_base,
                         dst_base + dst_buf_sz);
        return false;
    }

    LOG_DBG2("[%s] src: %s -> dst: %s\n", __func__, rpc_log_format_tensor(src).c_str(), rpc_log_format_tensor(dst).c_str());

    response.result = ggml_backend_buffer_copy_tensor(src, dst);
    return true;
}

ggml_tensor * rpc_server::create_node(uint64_t id,
                                      struct ggml_context * ctx,
                                      const std::unordered_map<uint64_t, const rpc_tensor*> & tensor_ptrs,
                                      std::unordered_map<uint64_t, struct ggml_tensor*> & tensor_map) {
    if (tensor_map.find(id) != tensor_map.end()) {
        return tensor_map[id];
    }
    // Safely find the tensor pointer
    auto it_ptr = tensor_ptrs.find(id);
    if (it_ptr == tensor_ptrs.end()) {
        return nullptr;
    }
    const rpc_tensor * tensor = it_ptr->second;

    struct ggml_tensor * result = deserialize_tensor(ctx, tensor);
    if (result == nullptr) {
        return nullptr;
    }
    if (result->buffer == nullptr && result->data != nullptr) {
        LOG_ERROR("[%s] invalid data ptr\n", __func__);
        return nullptr;
    }
    tensor_map[id] = result;
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        // Check if the source ID is 0 before calling create_node recursively
        if (tensor->src[i] == 0) {
            result->src[i] = nullptr;
        } else {
            result->src[i] = create_node(tensor->src[i], ctx, tensor_ptrs, tensor_map);
            // If the recursive call failed for a non-zero ID, propagate the error
            if (result->src[i] == nullptr) {
                LOG_ERROR("[%s] failed to create source node %d (src_id=%" PRIu64 ") for node id %" PRIu64 "\n",
                               __func__, i, tensor->src[i], id);
                // Must return nullptr to signal failure up the call stack
                return nullptr;
            }
        }
    }

    // Handle view_src similarly
    if (tensor->view_src == 0) {
        result->view_src = nullptr;
    } else {
        result->view_src = create_node(tensor->view_src, ctx, tensor_ptrs, tensor_map);
        // If the recursive call failed for a non-zero ID, propagate the error
        if (result->view_src == nullptr) {
            LOG_ERROR("[%s] failed to create view_src node (view_src_id=%" PRIu64 ") for node id %" PRIu64 "\n",
                           __func__, tensor->view_src, id);
            // Must return nullptr to signal failure up the call stack
            return nullptr;
        }
    }
    result->view_offs = tensor->view_offs;
    return result;
}

bool rpc_server::graph_compute(const std::vector<uint8_t> & input) {
    GGML_ASSERT(!pending_backend); // Includes eviction and transient arena reuse below.
    // serialization format:
    // | device (4) | uid (8) | n_nodes (4) | nodes (8 each) | n_tensors (4) | tensors |
    constexpr size_t header_bytes = 3*sizeof(uint32_t) + sizeof(uint64_t);
    if (input.size() < header_bytes) {
        return false;
    }
    const uint8_t * src = input.data();
    uint32_t device;
    memcpy(&device, src, sizeof(device));
    src += sizeof(device);
    if (device >= backends.size()) {
        return false;
    }
    uint64_t uid;
    memcpy(&uid, src, sizeof(uid));
    src += sizeof(uid);
    uint32_t n_nodes;
    memcpy(&n_nodes, src, sizeof(n_nodes));
    src += sizeof(n_nodes);
    if (n_nodes == 0 || n_nodes > INT32_MAX || n_nodes > (input.size() - header_bytes)/sizeof(uint64_t)) {
        return false;
    }
    const uint64_t * nodes = (const uint64_t *)src;
    src += n_nodes*sizeof(uint64_t);
    uint32_t n_tensors;
    memcpy(&n_tensors, src, sizeof(n_tensors));
    src += sizeof(n_tensors);
    if (n_tensors != (input.size() - size_t(src - input.data()))/sizeof(rpc_tensor) ||
        (input.size() - size_t(src - input.data())) % sizeof(rpc_tensor) != 0) {
        return false;
    }
    const rpc_tensor * tensors = (const rpc_tensor *)src;
    LOG_DBG("[%s] device: %u, uid: %" PRIu64 ", n_nodes: %u, n_tensors: %u\n", __func__, device, uid, n_nodes, n_tensors);

    size_t buf_size = 0;
    if (!graph_cache_size(n_nodes, n_tensors, buf_size)) {
        return false;
    }
    auto & cache = stored_graphs[device];
    if (uid != 0 && cache.find(uid) != nullptr) {
        GGML_LOG_ERROR("RPC duplicate cached graph UID: %" PRIu64 "\n", uid);
        return false;
    }
    const bool replayable = cache.cacheable(uid, buf_size);
    if (!replayable || cache.admission_clears(buf_size)) {
        sync_all_backends();
    }
    stored_graph & stored = replayable ? cache.insert(uid, buf_size) : transient_graphs[device];
    stored.ctx.reset();
    std::vector<uint8_t> & mem = stored.buffer;
    if (mem.size() < buf_size) {
        mem.resize(buf_size);
    }
    struct ggml_init_params params = {
        /*.mem_size   =*/ buf_size,
        /*.mem_buffer =*/ mem.data(),
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_ptr { ggml_init(params) };
    GGML_ASSERT(ctx_ptr != nullptr);
    ggml_context * ctx = ctx_ptr.get();
    struct ggml_cgraph * graph = ggml_new_graph_custom(ctx, n_nodes, false);
    graph->n_nodes = n_nodes;
    std::unordered_map<uint64_t, const rpc_tensor*> tensor_ptrs;
    tensor_ptrs.reserve(n_tensors);
    for (uint32_t i = 0; i < n_tensors; i++) {
        if (tensors[i].id == 0 || tensors[i].use_count < 0 ||
            !tensor_ptrs.emplace(tensors[i].id, &tensors[i]).second) {
            GGML_LOG_ERROR("RPC invalid tensor identity/use count\n");
            return false;
        }
    }
    std::unordered_map<uint64_t, ggml_tensor*> tensor_map;
    tensor_map.reserve(n_nodes);
    // the compute itself is asynchronous, so building the graph is the only server-side cost
    // observable here - the round trip is timed on the client
    const auto t_deserialize = std::chrono::steady_clock::now();
    std::unordered_set<uint64_t> node_ids;
    for (uint32_t i = 0; i < n_nodes; i++) {
        uint64_t id;
        memcpy(&id, &nodes[i], sizeof(id));
        if (id == 0 || !node_ids.insert(id).second || tensor_ptrs.find(id) == tensor_ptrs.end()) {
            GGML_LOG_ERROR("RPC invalid graph node identity\n");
            return false;
        }
        graph->nodes[i] = create_node(id, ctx, tensor_ptrs, tensor_map);
        // Check if create_node failed for a *non-zero* ID.
        // If id was 0, create_node returning nullptr is expected.
        // If id was non-zero and create_node returned nullptr, it indicates a deserialization error.
        if (graph->nodes[i] == nullptr) {
            GGML_LOG_ERROR("[%s] failed to create graph node %d (id=%" PRId64 ")\n", __func__, i, id);
            return false;
        }
        if (use_counts) {
            const size_t pos = ggml_hash_insert(&graph->visited_hash_set, graph->nodes[i]);
            graph->use_counts[pos] = tensor_ptrs.at(id)->use_count;
        }
    }
    ggml_status status = compute_graph(device, graph);
    GGML_ASSERT(status == GGML_STATUS_SUCCESS && "Unsuccessful graph computations are not supported with RPC");
    stored.graph = graph;
    stored.ctx = std::move(ctx_ptr);
    const std::chrono::duration<double, std::milli> deserialize_ms = std::chrono::steady_clock::now() - t_deserialize;
    LOG_DBG3("[%s] device: %u, graph build and compute: %.3f ms\n", __func__, device, deserialize_ms.count());
    return true;
}

bool rpc_server::graph_recompute(const rpc_msg_graph_recompute_req & request) {
    GGML_ASSERT(!pending_backend);
    uint32_t device = request.device;
    if (device >= backends.size()) {
        return false;
    }
    stored_graph * stored = stored_graphs[device].find(request.uid);
    if (request.uid == 0 || stored == nullptr || stored->graph == nullptr) {
        GGML_LOG_ERROR("RPC unknown graph UID: %" PRIu64 "\n", request.uid);
        return false;
    }
    ggml_cgraph * graph = stored->graph;
    LOG_DBG("[%s] device: %u\n", __func__, device);
    ggml_status status = compute_graph(device, graph);
    GGML_ASSERT(status == GGML_STATUS_SUCCESS && "Unsuccessful graph computations are not supported with RPC");
    return true;
}

// graph compute is asynchronous; commands that read or write buffer data synchronize first
void rpc_server::sync_all_backends() {
    finish_pending();
    for (ggml_backend_t backend : backends) {
        ggml_backend_synchronize(backend);
    }
}

void rpc_server::comm_free_device(uint32_t dev_id) {
    comm_state & state = comm_states[dev_id];
    if (state.backend_comm_ctx != nullptr) {
        auto comm_free = (ggml_backend_comm_free_t) ggml_backend_reg_get_proc_address(
            ggml_backend_dev_backend_reg(ggml_backend_get_device(backends[dev_id])), "ggml_backend_comm_free");
        if (comm_free != nullptr) {
            comm_free(state.backend_comm_ctx);
        }
    }
    state = comm_state();
}

// Exchange RPC transport capabilities over a peer connection. recv_first selects which side
// receives first. Both sides receiving first would deadlock.
static bool comm_caps_handshake(const socket_ptr & peer, bool recv_first) {
    uint8_t local_caps[RPC_CONN_CAPS_SIZE]  = {};
    uint8_t remote_caps[RPC_CONN_CAPS_SIZE] = {};
    peer->get_caps(local_caps);
    if (recv_first) {
        if (!peer->recv_data(remote_caps, sizeof(remote_caps)) ||
            !peer->send_data(local_caps, sizeof(local_caps))) {
            return false;
        }
    } else {
        if (!peer->send_data(local_caps, sizeof(local_caps)) ||
            !peer->recv_data(remote_caps, sizeof(remote_caps))) {
            return false;
        }
    }
    peer->update_caps(remote_caps);
    return true;
}

// The comm link between servers uses the same caps negotiation as the client HELLO,
// so it gets the same transport upgrades (e.g. RDMA).
bool rpc_server::comm_init(const rpc_msg_comm_init_req & request, rpc_msg_comm_init_rsp & response) {
    response.ok = 0;
    if (request.device >= backends.size() || request.world < 2 || request.rank >= request.world) {
        return true;
    }
    const uint32_t dev_id = request.device;
    comm_state & state = comm_states[dev_id];
    if (state.allreduce_fn != nullptr) {
        response.ok = 1;
        return true;
    }

    // Joining a communicator blocks until every rank arrives, so drain outstanding work first.
    sync_all_backends();

    // Rank 0 listens and accepts world-1 peers; every other rank connects back to it.
    if (request.rank == 0) {
        socket_ptr srv = socket_t::create_server("0.0.0.0", request.port);
        if (srv == nullptr) {
            LOG_ERROR("[%s] failed to listen on comm port %u\n", __func__, request.port);
            return true;
        }
        // Store peers[i] as rank i + 1, as comm_bootstrap_exchange needs.
        // Each peer sends its rank because peers may connect in any order.
        state.peers.resize(request.world - 1);
        for (uint32_t i = 1; i < request.world; i++) {
            socket_ptr peer = srv->accept();
            uint32_t peer_rank = 0;
            if (peer == nullptr || !comm_caps_handshake(peer, /*recv_first =*/ true) ||
                !peer->recv_data(&peer_rank, sizeof(peer_rank)) ||
                peer_rank == 0 || peer_rank >= request.world || state.peers[peer_rank - 1] != nullptr) {
                LOG_ERROR("[%s] bad peer connection (rank %u)\n", __func__, peer_rank);
                state.peers.clear();
                return true;
            }
            state.peers[peer_rank - 1] = std::move(peer);
        }
    } else {
        const std::string host(request.host, strnlen(request.host, sizeof(request.host)));
        socket_ptr peer;
        // rank 0 may not be listening yet, retry for a few seconds
        for (int i = 0; i < 100 && peer == nullptr; i++) {
            peer = socket_t::connect(host.c_str(), request.port);
            if (peer == nullptr) {
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
        }
        if (peer == nullptr) {
            LOG_ERROR("[%s] failed to connect to peer %s:%u\n", __func__, host.c_str(), request.port);
            return true;
        }
        if (!comm_caps_handshake(peer, /*recv_first =*/ false) ||
            !peer->send_data(&request.rank, sizeof(request.rank)) || !peer->flush()) {
            return true;
        }
        state.peers.push_back(std::move(peer));
    }

    state.rank  = request.rank;
    state.world = request.world;

    // Forces the pairwise path, for comparing the two on one build. Setting it on any one rank
    // is enough, because the negotiation spreads the decision.
    const bool no_backend_communicator = std::getenv("GGML_RPC_NO_BACKEND_COMMUNICATOR") != nullptr;

    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backends[dev_id]));
    auto init_rank    = (ggml_backend_comm_init_rank_t)
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_init_rank");
    auto allreduce_fn = (ggml_backend_comm_allreduce_tensor_t)
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_allreduce_tensor");

    // The ranks must agree on backend communicator or pairwise. Every rank shares whether its
    // backend provides a communicator, and all ranks use it only if every rank can.
    const uint8_t self_can_use_backend_comm = !no_backend_communicator && init_rank != nullptr && allreduce_fn != nullptr;
    std::vector<uint8_t> all_can_use_backend_comm(request.world);
    if (!comm_bootstrap_exchange(&state, &self_can_use_backend_comm, all_can_use_backend_comm.data(),
                                 sizeof(self_can_use_backend_comm))) {
        state.peers.clear();
        return true;
    }
    const bool use_backend_communicator = std::all_of(all_can_use_backend_comm.begin(), all_can_use_backend_comm.end(),
                                                      [](uint8_t c) { return c != 0; });

    if (use_backend_communicator) {
        void * backend_ctx = init_rank(backends[dev_id], (int) request.rank, (int) request.world, comm_bootstrap_exchange, &state);
        if (backend_ctx == nullptr) {
            LOG_ERROR("[%s] failed to join communicator as rank %u/%u\n", __func__, request.rank, request.world);
            state.peers.clear();
            return true;
        }
        state.backend_comm_ctx = backend_ctx;
        state.allreduce_fn     = allreduce_fn;
        // The sockets have done their job; the collective runs between the backends from here on.
        state.peers.clear();
        LOG_INFO("[%s] device %u using backend communicator, rank %u/%u\n", __func__, dev_id, request.rank, request.world);
        response.ok = 1;
        return true;
    }

    // No backend communicator, so fall back to the pairwise exchange, which only covers two ranks.
    if (request.world != 2) {
        LOG_ERROR("[%s] world size %u requires a backend communicator\n", __func__, request.world);
        state.peers.clear();
        return true;
    }
    state.pairwise_backend = backends[dev_id];
    state.allreduce_fn     = comm_allreduce_pairwise;
    LOG_INFO("[%s] device %u using pairwise communicator, rank %u\n", __func__, dev_id, request.rank);
    response.ok = 1;
    return true;
}

// Bootstrap callback for ggml_backend_comm_init_rank_t, over the peer sockets. Rank 0 collects
// size bytes from every rank in rank order, then sends the whole array back to every rank.
// user_data is the comm_state.
bool rpc_server::comm_bootstrap_exchange(void * user_data, const void * send_buf, void * recv_buf, size_t size) {
    comm_state & state = *(comm_state *) user_data;
    uint8_t * recv = (uint8_t *) recv_buf;
    const size_t total = (size_t) state.world * size;

    if (state.rank == 0) {
        memcpy(recv, send_buf, size);
        for (size_t i = 0; i < state.peers.size(); i++) {
            if (!state.peers[i]->recv_data(recv + (i + 1) * size, size)) {
                return false;
            }
        }
        for (const socket_ptr & peer : state.peers) {
            if (!peer->send_data(recv, total) || !peer->flush()) {
                return false;
            }
        }
        return true;
    }
    return state.peers[0]->send_data(send_buf, size) && state.peers[0]->flush() &&
           state.peers[0]->recv_data(recv, total);
}

// Reduces this rank's contribution in place, exchanging partials with the peer over peers[0].
// Used when the backend provides no communicator. comm_ctx_v is the comm_state.
bool rpc_server::comm_allreduce_pairwise(void * comm_ctx_v, ggml_tensor ** tensors) {
    comm_state & state = *(comm_state *) comm_ctx_v;
    ggml_tensor * t_dst = tensors[0];
    ggml_backend_t backend = state.pairwise_backend;

    const size_t  nbytes = ggml_nbytes(t_dst);
    const int64_t ne     = ggml_nelements(t_dst);

    size_t ctx_size = 16*ggml_tensor_overhead() + 2*ggml_graph_overhead_custom(8, false);
    struct ggml_init_params params = {
        /*.mem_size   =*/ ctx_size,
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_ptr { ggml_init(params) };
    GGML_ASSERT(ctx_ptr != nullptr);
    ggml_context * ctx = ctx_ptr.get();

    // reduce large partials in bf16 to halve the wire bytes; small (decode-sized) ones
    // stay f32 since the extra casts and sync cost more than the bytes saved
    const bool   wire_bf16  = t_dst->type == GGML_TYPE_F32 && ne >= 32768;
    const size_t wire_bytes = wire_bf16 ? (size_t) ne*2 : nbytes;
    const size_t need       = wire_bf16 ? 2*nbytes : nbytes;
    if (state.scratch_size < need) {
        state.scratch.reset(ggml_backend_alloc_buffer(backend, need));
        state.scratch_size = need;
    }
    char * scratch_base = (char *) ggml_backend_buffer_get_base(state.scratch.get());
    state.send_buf.resize(wire_bytes);
    state.recv_buf.resize(wire_bytes);

    auto new_scratch_tensor = [&](ggml_type type, size_t offset) {
        ggml_tensor * t = ggml_new_tensor_4d(ctx, type, t_dst->ne[0], t_dst->ne[1], t_dst->ne[2], t_dst->ne[3]);
        t->buffer = state.scratch.get();
        t->data   = scratch_base + offset;
        return t;
    };
    auto new_cpy_node = [&](ggml_tensor * src, ggml_tensor * dst) {
        ggml_tensor * t = ggml_new_tensor_4d(ctx, dst->type, dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3]);
        t->op     = GGML_OP_CPY;
        t->src[0] = src;
        t->src[1] = dst;
        t->buffer = dst->buffer;
        t->data   = dst->data;
        t->flags |= GGML_TENSOR_FLAG_COMPUTE;
        return t;
    };
    auto compute_nodes = [&](ggml_tensor * n0, ggml_tensor * n1) {
        ggml_cgraph * graph = ggml_new_graph_custom(ctx, 2, false);
        graph->nodes[0] = n0;
        graph->nodes[1] = n1;
        graph->n_nodes  = n1 != nullptr ? 2 : 1;
        ggml_status status = ggml_backend_graph_compute_async(backend, graph);
        GGML_ASSERT(status == GGML_STATUS_SUCCESS && "Unsuccessful graph computations are not supported with RPC");
    };

    // wait for the pending subgraph that produced this partial
    ggml_backend_synchronize(backend);

    ggml_tensor * t_wire_send = nullptr;
    ggml_tensor * t_wire_recv = nullptr;
    if (wire_bf16) {
        t_wire_send = new_scratch_tensor(GGML_TYPE_BF16, 0);
        t_wire_recv = new_scratch_tensor(GGML_TYPE_BF16, ne*2);
        compute_nodes(new_cpy_node(t_dst, t_wire_send), nullptr);
        ggml_backend_synchronize(backend);
        ggml_backend_tensor_get(t_wire_send, state.send_buf.data(), 0, wire_bytes);
    } else {
        ggml_backend_tensor_get(t_dst, state.send_buf.data(), 0, wire_bytes);
    }

    // rank 0 sends first, rank 1 receives first, so large payloads cannot deadlock
    if (state.rank == 0) {
        if (!state.peers[0]->send_data(state.send_buf.data(), wire_bytes) || !state.peers[0]->flush() ||
            !state.peers[0]->recv_data(state.recv_buf.data(), wire_bytes)) {
            return false;
        }
    } else {
        if (!state.peers[0]->recv_data(state.recv_buf.data(), wire_bytes) ||
            !state.peers[0]->send_data(state.send_buf.data(), wire_bytes) || !state.peers[0]->flush()) {
            return false;
        }
    }

    ggml_tensor * t_peer = new_scratch_tensor(t_dst->type, wire_bf16 ? (size_t) ne*4 : 0);
    ggml_tensor * t_cast = nullptr;
    if (wire_bf16) {
        ggml_backend_tensor_set(t_wire_recv, state.recv_buf.data(), 0, wire_bytes);
        t_cast = new_cpy_node(t_wire_recv, t_peer);
    } else {
        ggml_backend_tensor_set(t_peer, state.recv_buf.data(), 0, wire_bytes);
    }

    ggml_tensor * t_red = ggml_new_tensor_4d(ctx, t_dst->type, t_dst->ne[0], t_dst->ne[1], t_dst->ne[2], t_dst->ne[3]);
    t_red->op     = GGML_OP_ADD;
    t_red->src[0] = t_dst;
    t_red->src[1] = t_peer;
    t_red->buffer = t_dst->buffer;
    t_red->data   = t_dst->data;
    t_red->flags |= GGML_TENSOR_FLAG_COMPUTE;

    if (t_cast != nullptr) {
        compute_nodes(t_cast, t_red);
    } else {
        compute_nodes(t_red, nullptr);
    }
    return true;
}

bool rpc_server::comm_allreduce(const rpc_msg_comm_allreduce_req & request) {
    if (request.device >= backends.size()) {
        return false;
    }
    comm_state & state = comm_states[request.device];
    if (state.allreduce_fn == nullptr) {
        LOG_ERROR("[%s] no communicator for device %u\n", __func__, request.device);
        return false;
    }

    struct ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_ptr { ggml_init(params) };
    GGML_ASSERT(ctx_ptr != nullptr);
    ggml_tensor * t_dst = deserialize_tensor(ctx_ptr.get(), &request.tensor);
    if (t_dst == nullptr || t_dst->buffer == nullptr) {
        LOG_ERROR("[%s] error deserializing tensor\n", __func__);
        return false;
    }
    if (ggml_nbytes(t_dst) == 0) {
        return true;
    }

    // Neither path needs a wait here. The pairwise path waits internally, and the backend orders
    // its reduction after the work that produced the partial sum.
    void * comm_ctx = state.backend_comm_ctx != nullptr ? state.backend_comm_ctx : &state;
    if (!state.allreduce_fn(comm_ctx, &t_dst)) {
        LOG_ERROR("[%s] allreduce failed for tensor %s\n", __func__, t_dst->name);
        return false;
    }
    return true;
}

bool rpc_server::comm_free(const rpc_msg_comm_free_req & request) {
    if (request.device >= backends.size()) {
        return false;
    }
    // Wait for outstanding work. Destroying a communicator while its kernels are still running
    // is unsafe.
    sync_all_backends();
    comm_free_device(request.device);
    return true;
}

bool rpc_server::get_device_memory(const rpc_msg_get_device_memory_req & request, rpc_msg_get_device_memory_rsp & response) {
    uint32_t dev_id = request.device;
    if (dev_id >= backends.size()) {
        return false;
    }
    size_t free, total;
    ggml_backend_dev_t dev = ggml_backend_get_device(backends[dev_id]);
    ggml_backend_dev_memory(dev, &free, &total);
    response.free_mem = free;
    response.total_mem = total;
    LOG_DBG2("[%s] device: %u, free: %s, total: %s\n", __func__, dev_id,
             rpc_log_format_size(response.free_mem).c_str(), rpc_log_format_size(response.total_mem).c_str());
    return true;
}

bool rpc_server::mesh_init(const rpc_msg_mesh_init_req & request, rpc_msg_mesh_init_rsp & response) {
    response = {};
    if (request.device >= backends.size() || request.nranks < 2 || request.nranks > 3 ||
        request.rank >= request.nranks || request.peer_listen > 1 ||
        (request.coord_rank != RPC_MESH_NO_RANK &&
         (request.coord_rank >= request.nranks || request.coord_rank == request.rank)) ||
        (request.peer_rank != RPC_MESH_NO_RANK &&
         (request.peer_rank >= request.nranks || request.peer_rank == request.rank ||
          request.peer_rank == request.coord_rank)) ||
        (request.coord_rank == RPC_MESH_NO_RANK && request.peer_rank == RPC_MESH_NO_RANK)) {
        return false;
    }
    mesh.reset(); // a new communicator replaces the previous one, including its peer link
    auto m = std::make_unique<rpc_mesh_rank>(backends[request.device], request.rank, request.nranks);
    if (request.coord_rank != RPC_MESH_NO_RANK) {
        client->set_async_send(RPC_MESH_ASYNC_SEND);
        m->links.push_back({ request.coord_rank, client });
        response.coord_nd = client->nd_active();
    }
    if (request.peer_rank != RPC_MESH_NO_RANK) {
        char endpoint[sizeof(request.peer_endpoint) + 1] = {};
        memcpy(endpoint, request.peer_endpoint, sizeof(request.peer_endpoint));
        socket_ptr peer = mesh_open_peer(endpoint, request.peer_listen != 0, request.rank, request.peer_rank);
        if (!peer) {
            return true; // ok = 0: the coordinator falls back to its own reduction
        }
        peer->set_async_send(RPC_MESH_ASYNC_SEND);
        m->links.push_back({ request.peer_rank, peer });
        response.peer_nd = peer->nd_active();
    }
    GGML_LOG_INFO("[RPC mesh] rank %u/%u on %s: coordinator link %s, peer link %s\n", request.rank, request.nranks,
                  ggml_backend_name(backends[request.device]),
                  request.coord_rank == RPC_MESH_NO_RANK ? "none" : (response.coord_nd ? "ND" : "TCP"),
                  request.peer_rank  == RPC_MESH_NO_RANK ? "none" : (response.peer_nd  ? "ND" : "TCP"));
    if (RPC_MESH_PRIORITY) {
        rpc_raise_thread_priority();
    }
    mesh = std::move(m);
    response.ok = 1;
    return true;
}

// Builds a graph shipped inside GRAPH_COMPUTE_SEQ into the replay cache. The coordinator only
// ships cacheable graphs here and mirrors the same admission sequence, so a later reference by
// uid always finds it.
ggml_cgraph * rpc_server::seq_store_graph(uint32_t device, uint64_t uid, const uint8_t * data, size_t size) {
    constexpr size_t header_bytes = 3*sizeof(uint32_t) + sizeof(uint64_t);
    if (size < header_bytes) {
        return nullptr;
    }
    const uint8_t * src = data;
    uint32_t graph_device;
    memcpy(&graph_device, src, sizeof(graph_device));
    src += sizeof(graph_device);
    uint64_t graph_uid;
    memcpy(&graph_uid, src, sizeof(graph_uid));
    src += sizeof(graph_uid);
    uint32_t n_nodes;
    memcpy(&n_nodes, src, sizeof(n_nodes));
    src += sizeof(n_nodes);
    if (graph_device != device || graph_uid != uid || n_nodes == 0 || n_nodes > INT32_MAX ||
        n_nodes > (size - header_bytes)/sizeof(uint64_t)) {
        return nullptr;
    }
    const uint64_t * nodes = (const uint64_t *)src;
    src += n_nodes*sizeof(uint64_t);
    uint32_t n_tensors;
    memcpy(&n_tensors, src, sizeof(n_tensors));
    src += sizeof(n_tensors);
    const size_t rest = size - size_t(src - data);
    if (rest % sizeof(rpc_tensor) != 0 || n_tensors != rest/sizeof(rpc_tensor)) {
        return nullptr;
    }
    const rpc_tensor * tensors = (const rpc_tensor *)src;
    size_t buf_size = 0;
    auto & cache = stored_graphs[device];
    if (!graph_cache_size(n_nodes, n_tensors, buf_size) || !cache.cacheable(uid, buf_size) || cache.find(uid) != nullptr) {
        GGML_LOG_ERROR("[%s] graph uid %" PRIu64 " is not admissible\n", __func__, uid);
        return nullptr;
    }
    if (cache.admission_clears(buf_size)) {
        // admission clears the cache, but earlier graphs of this sequence are still to run (or
        // running): keep them alive until the sequence ends
        seq_retired.push_back(std::make_unique<std::unordered_map<uint64_t, stored_graph>>(cache.take_all()));
    }
    stored_graph & stored = cache.insert(uid, buf_size);
    stored.buffer.resize(buf_size);
    struct ggml_init_params params = {
        /*.mem_size   =*/ buf_size,
        /*.mem_buffer =*/ stored.buffer.data(),
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_ptr { ggml_init(params) };
    GGML_ASSERT(ctx_ptr != nullptr);
    ggml_context * ctx = ctx_ptr.get();
    struct ggml_cgraph * graph = ggml_new_graph_custom(ctx, n_nodes, false);
    graph->n_nodes = n_nodes;
    std::unordered_map<uint64_t, const rpc_tensor*> tensor_ptrs;
    tensor_ptrs.reserve(n_tensors);
    for (uint32_t i = 0; i < n_tensors; i++) {
        if (tensors[i].id == 0 || tensors[i].use_count < 0 ||
            !tensor_ptrs.emplace(tensors[i].id, &tensors[i]).second) {
            LOG_ERROR("RPC invalid sequence tensor identity/use count\n");
            return nullptr;
        }
    }
    std::unordered_map<uint64_t, ggml_tensor*> tensor_map;
    tensor_map.reserve(n_nodes);
    std::unordered_set<uint64_t> node_ids;
    for (uint32_t i = 0; i < n_nodes; i++) {
        uint64_t id;
        memcpy(&id, &nodes[i], sizeof(id));
        if (id == 0 || !node_ids.insert(id).second || tensor_ptrs.find(id) == tensor_ptrs.end()) {
            LOG_ERROR("RPC invalid sequence graph node identity\n");
            return nullptr;
        }
        graph->nodes[i] = create_node(id, ctx, tensor_ptrs, tensor_map);
        if (graph->nodes[i] == nullptr) {
            GGML_LOG_ERROR("[%s] failed to create graph node %u (id=%" PRIu64 ")\n", __func__, i, id);
            return nullptr;
        }
        if (use_counts) {
            rpc_graph_set_use_count(graph, i, tensor_ptrs, id);
        }
    }
    stored.graph = graph;
    stored.ctx = std::move(ctx_ptr);
    return graph;
}

// | device (4) | n_steps (4) | steps |, each step | uid (8) | has_graph (1) | [size (8) | graph] | has_ar (1) |
// Runs the whole sequence locally, reducing with the other ranks after every step that has an
// allreduce, then synchronizes once and acknowledges.
bool rpc_server::graph_compute_seq(const std::vector<uint8_t> & input, rpc_msg_graph_compute_seq_rsp & response) {
    GGML_ASSERT(!pending_backend);
    response.ok = 0;
    const int64_t t_start = rpc_mesh_now_us();
    const uint8_t * p   = input.data();
    const uint8_t * end = p + input.size();
    if (size_t(end - p) < 2*sizeof(uint32_t)) {
        return false;
    }
    uint32_t device;
    memcpy(&device, p, sizeof(device));
    p += sizeof(device);
    uint32_t n_steps;
    memcpy(&n_steps, p, sizeof(n_steps));
    p += sizeof(n_steps);
    if (device >= backends.size() || !mesh || mesh->backend != backends[device] ||
        n_steps == 0 || n_steps > size_t(end - p)/(sizeof(uint64_t) + 2)) {
        GGML_LOG_ERROR("[%s] no mesh communicator for device %u\n", __func__, device);
        return false;
    }
    ggml_backend_t backend = backends[device];
    // resolve every step first, so the next subgraph can be recorded while one is in flight
    std::vector<ggml_cgraph *> graphs;
    std::vector<uint8_t> has_ars, seen;
    graphs.reserve(n_steps);
    has_ars.reserve(n_steps);
    seen.reserve(n_steps);
    for (uint32_t step = 0; step < n_steps; step++) {
        if (size_t(end - p) < sizeof(uint64_t) + 1) {
            return false;
        }
        uint64_t uid;
        memcpy(&uid, p, sizeof(uid));
        p += sizeof(uid);
        const uint8_t has_graph = *p++;
        if (has_graph > 1 || uid == 0) {
            return false;
        }
        ggml_cgraph * graph = nullptr;
        if (has_graph) {
            uint64_t size;
            if (size_t(end - p) < sizeof(size)) {
                return false;
            }
            memcpy(&size, p, sizeof(size));
            p += sizeof(size);
            if (size > size_t(end - p)) {
                return false;
            }
            graph = seq_store_graph(device, uid, p, size);
            p += size;
        } else {
            stored_graph * stored = stored_graphs[device].find(uid);
            graph = stored ? stored->graph : nullptr;
        }
        if (graph == nullptr) {
            GGML_LOG_ERROR("[%s] step %u: graph uid %" PRIu64 " unavailable\n", __func__, step, uid);
            return false;
        }
        if (p == end) {
            return false;
        }
        const uint8_t has_ar = *p++;
        if (has_ar != uint8_t(step + 1 < n_steps)) {
            return false;
        }
        graphs.push_back(graph);
        has_ars.push_back(has_ar);
        // a cached graph has run on this backend before, so recording it again cannot grow buffers
        seen.push_back(!has_graph);
    }
    if (p != end) {
        return false;
    }
    const bool ok = mesh->run(graphs, has_ars, seen);
    ggml_backend_synchronize(backend);
    seq_retired.clear();
    if (!ok) {
        return false;
    }
    mesh->end_sequence(t_start, "worker");
    response.ok = 1;
    return true;
}

rpc_server::~rpc_server() {
    // Wait for outstanding work. Destroying a communicator while its kernels are still running
    // is unsafe.
    sync_all_backends();

    // Free any communicator still open. A client can disconnect without sending COMM_FREE.
    for (uint32_t dev_id = 0; dev_id < comm_states.size(); dev_id++) {
        comm_free_device(dev_id);
    }
    finish_pending(); // Cached and transient metadata must outlive GPU completion.
    if (deferred_graphs) {
        GGML_LOG_INFO("RPC_GRAPH_GET_FUSE_FINAL reads=%" PRIu64 " deferred=%" PRIu64 " drains=%" PRIu64 "\n",
            fused_reads, deferred_graphs, fallback_drains);
    }
    stored_graphs.clear();
    transient_graphs.clear();
    for (auto buffer : buffers) {
        ggml_backend_buffer_free(buffer);
    }
}

static void rpc_serve_client(const std::vector<ggml_backend_t> & backends, const char * cache_dir,
                             socket_ptr sock) {
    rpc_server server(backends, cache_dir);
    server.set_client(sock);
    uint8_t cmd;
    if (!sock->recv_data(&cmd, 1)) {
        return;
    }
    if (cmd != RPC_CMD_HELLO) {
        LOG_ERROR("Expected HELLO command, update client\n");
        return;
    }

    // Read input_size and validate protocol version
    uint64_t hello_input_size;
    if (!sock->recv_data(&hello_input_size, sizeof(hello_input_size))) {
        return;
    }

    if (hello_input_size != sizeof(rpc_msg_hello_req)) {
        LOG_ERROR("HELLO request size mismatch (%zu vs %zu) — client needs upgrade to protocol v%d.x\n",
                       (size_t)hello_input_size, sizeof(rpc_msg_hello_req), RPC_PROTO_MAJOR_VERSION);
        return;
    }

    rpc_msg_hello_req req = {};
    if (!sock->recv_data(&req, sizeof(req))) {
        return;
    }
    if (req.graph_cache_tag != RPC_GRAPH_CACHE_TAG || req.tensor_overhead != ggml_tensor_overhead() ||
        req.graph_overhead != ggml_graph_overhead_custom(1, false)) {
        GGML_LOG_ERROR("RPC ND graph-cache protocol/layout mismatch\n");
        return;
    }

    rpc_msg_hello_rsp rsp = {};
    server.hello(rsp);
    // Advertise server transport capabilities based on client's caps
    sock->get_caps(rsp.conn_caps);
    if (!send_msg(sock, &rsp, sizeof(rsp))) {
        return;
    }

    // Activate transport upgrade using client's caps
    sock->update_caps(req.conn_caps);
    LOG_DBG("[%s] client connected, transport: %s\n", __func__, sock->transport_name());
    while (true) {
        if (!sock->recv_data(&cmd, 1)) {
            break;
        }
        if (cmd >= RPC_CMD_COUNT) {
            // fail fast if the command is invalid
            LOG_ERROR("Unknown command: %d\n", cmd);
            break;
        }
        LOG_DBG2("[%s] %s\n", __func__, rpc_cmd_name((enum rpc_cmd)cmd));
        server.before_command(cmd);
        switch (cmd) {
            case RPC_CMD_HELLO: {
                // HELLO command is handled above
                return;
            }
            case RPC_CMD_DEVICE_COUNT: {
                if (!recv_msg(sock, nullptr, 0)) {
                    return;
                }
                rpc_msg_device_count_rsp response;
                response.device_count = backends.size();
                if (!send_msg(sock, &response, sizeof(response))) {
                    return;
                }
                break;
            }
            case RPC_CMD_ALLOC_BUFFER: {
                rpc_msg_alloc_buffer_req request;
                if (!recv_msg(sock, &request, sizeof(request))) {
                    return;
                }
                rpc_msg_alloc_buffer_rsp response;
                if (!server.alloc_buffer(request, response)) {
                    return;
                }
                if (!send_msg(sock, &response, sizeof(response))) {
                    return;
                }
                break;
            }
            case RPC_CMD_GET_ALLOC_SIZE: {
                rpc_msg_get_alloc_size_req request;
                if (!recv_msg(sock, &request, sizeof(request))) {
                    return;
                }
                rpc_msg_get_alloc_size_rsp response;
                if (!server.get_alloc_size(request, response)) {
                    return;
                }
                if (!send_msg(sock, &response, sizeof(response))) {
                    return;
                }
                break;
            }
            case RPC_CMD_GET_ALIGNMENT: {
                rpc_msg_get_alignment_req request;
                if (!recv_msg(sock, &request, sizeof(request))) {
                    return;
                }
                rpc_msg_get_alignment_rsp response;
                if (!server.get_alignment(request, response)) {
                    return;
                }
                if (!send_msg(sock, &response, sizeof(response))) {
                    return;
                }
                break;
            }
            case RPC_CMD_GET_MAX_SIZE: {
                rpc_msg_get_max_size_req request;
                if (!recv_msg(sock, &request, sizeof(request))) {
                    return;
                }
                rpc_msg_get_max_size_rsp response;
                if (!server.get_max_size(request, response)) {
                    return;
                }
                if (!send_msg(sock, &response, sizeof(response))) {
                    return;
                }
                break;
            }
            case RPC_CMD_BUFFER_GET_BASE: {
                rpc_msg_buffer_get_base_req request;
                if (!recv_msg(sock, &request, sizeof(request))) {
                    return;
                }
                rpc_msg_buffer_get_base_rsp response;
                if (!server.buffer_get_base(request, response)) {
                    return;
                }
                if (!send_msg(sock, &response, sizeof(response))) {
                    return;
                }
                break;
            }
            case RPC_CMD_FREE_BUFFER: {
                rpc_msg_free_buffer_req request;
                if (!recv_msg(sock, &request, sizeof(request))) {
                    return;
                }
                if (!server.free_buffer(request)) {
                    return;
                }
                break;
            }
            case RPC_CMD_BUFFER_CLEAR: {
                rpc_msg_buffer_clear_req request;
                if (!recv_msg(sock, &request, sizeof(request))) {
                    return;
                }
                if (!server.buffer_clear(request)) {
                    return;
                }
                break;
            }
            case RPC_CMD_MEMSET_TENSOR: {
                rpc_msg_memset_tensor_req request;
                if (!recv_msg(sock, &request, sizeof(request))) {
                    return;
                }
                if (!server.memset_tensor(request)) {
                    return;
                }
                break;
            }
            case RPC_CMD_SET_TENSOR: {
                uint64_t input_size;
                if (!sock->recv_data(&input_size, sizeof(input_size))) {
                    return;
                }
                if (!server.set_tensor(sock, input_size)) {
                    return;
                }
                break;
            }
            case RPC_CMD_SET_TENSOR_2D: {
                std::vector<uint8_t> input;
                if (!recv_msg(sock, input)) {
                    return;
                }
                if (!server.set_tensor_2d(input)) {
                    return;
                }
                break;
            }
            case RPC_CMD_GET_TENSOR_2D: {
                rpc_msg_get_tensor_2d_req request;
                if (!recv_msg(sock, &request, sizeof(request))) {
                    return;
                }
                std::vector<uint8_t> response;
                if (!server.get_tensor_2d(request, response)) {
                    return;
                }
                if (!send_msg(sock, response.data(), response.size())) {
                    return;
                }
                break;
            }
            case RPC_CMD_SET_TENSOR_HASH: {
                rpc_msg_set_tensor_hash_req request;
                if (!recv_msg(sock, &request, sizeof(request))) {
                    return;
                }
                rpc_msg_set_tensor_hash_rsp response;
                if (!server.set_tensor_hash(request, response)) {
                    return;
                }
                if (!send_msg(sock, &response, sizeof(response))) {
                    return;
                }
                break;
            }
            case RPC_CMD_INIT_TENSOR: {
                rpc_msg_init_tensor_req request;
                if (!recv_msg(sock, &request,sizeof(request))) {
                    return;
                }
                if (!server.init_tensor(request)) {
                    return;
                }
                break;
            }
            case RPC_CMD_GET_TENSOR: {
                rpc_msg_get_tensor_req request;
                if (!recv_msg(sock, &request, sizeof(request))) {
                    return;
                }
                std::vector<uint8_t> response;
                void * data = nullptr;
                if (!server.get_tensor(request, response, data)) {
                    return;
                }
                if (!send_msg(sock, data, request.size)) {
                    return;
                }
                break;
            }
            case RPC_CMD_COPY_TENSOR: {
                rpc_msg_copy_tensor_req request;
                if (!recv_msg(sock, &request, sizeof(request))) {
                    return;
                }
                rpc_msg_copy_tensor_rsp response;
                if (!server.copy_tensor(request, response)) {
                    return;
                }
                if (!send_msg(sock, &response, sizeof(response))) {
                    return;
                }
                break;
            }
            case RPC_CMD_GRAPH_COMPUTE: {
                std::vector<uint8_t> input;
                if (!recv_msg(sock, input)) {
                    return;
                }
                if (!server.graph_compute(input)) {
                    return;
                }
                break;
            }
            case RPC_CMD_GRAPH_RECOMPUTE: {
                rpc_msg_graph_recompute_req request;
                if (!recv_msg(sock, &request, sizeof(request))) {
                    return;
                }
                if (!server.graph_recompute(request)) {
                    return;
                }
                break;
            }
            case RPC_CMD_COMM_INIT: {
                rpc_msg_comm_init_req request;
                if (!recv_msg(sock, &request, sizeof(request))) {
                    return;
                }
                rpc_msg_comm_init_rsp response;
                if (!server.comm_init(request, response)) {
                    return;
                }
                if (!send_msg(sock, &response, sizeof(response))) {
                    return;
                }
                break;
            }
            case RPC_CMD_MESH_INIT: {
                rpc_msg_mesh_init_req request;
                if (!recv_msg(sock, &request, sizeof(request))) {
                    return;
                }
                rpc_msg_mesh_init_rsp response;
                if (!server.mesh_init(request, response)) {
                    return;
                }
                if (!send_msg(sock, &response, sizeof(response))) {
                    return;
                }
                break;
            }
            case RPC_CMD_COMM_ALLREDUCE: {
                rpc_msg_comm_allreduce_req request;
                if (!recv_msg(sock, &request, sizeof(request))) {
                    return;
                }
                if (!server.comm_allreduce(request)) {
                    return;
                }
                break;
            }
            case RPC_CMD_COMM_FREE: {
                rpc_msg_comm_free_req request;
                if (!recv_msg(sock, &request, sizeof(request))) {
                    return;
                }
                if (!server.comm_free(request)) {
                    return;
                }
                break;
            }
            case RPC_CMD_GRAPH_COMPUTE_SEQ: {
                std::vector<uint8_t> input;
                if (!recv_msg(sock, input)) {
                    return;
                }
                rpc_msg_graph_compute_seq_rsp response;
                if (!server.graph_compute_seq(input, response)) {
                    return;
                }
                if (!send_msg(sock, &response, sizeof(response))) {
                    return;
                }
                break;
            }
            case RPC_CMD_GET_DEVICE_MEMORY: {
                rpc_msg_get_device_memory_req request;
                if (!recv_msg(sock, &request, sizeof(request))) {
                    return;
                }
                rpc_msg_get_device_memory_rsp response;
                if (!server.get_device_memory(request, response)) {
                    return;
                }
                if (!send_msg(sock, &response, sizeof(response))) {
                    return;
                }
                break;
            }
            default: {
                LOG_ERROR("Unhandled command: %s\n", rpc_cmd_name((enum rpc_cmd)cmd));
                return;
            }
        }
    }
}

void ggml_backend_rpc_start_server(const char * endpoint, const char * cache_dir,
                                   size_t n_threads, size_t n_devices, ggml_backend_dev_t * devices) {
    if (n_devices == 0 || devices == nullptr) {
        LOG_ERROR("Invalid arguments to ggml_backend_rpc_start_server\n");
        return;
    }
    std::vector<ggml_backend_t> backends;
    LOG_INFO("Starting RPC server v%d.%d.%d\n",
        RPC_PROTO_MAJOR_VERSION,
        RPC_PROTO_MINOR_VERSION,
        RPC_PROTO_PATCH_VERSION);
    LOG_INFO("  endpoint       : %s\n", endpoint);
    LOG_INFO("  local cache    : %s\n", cache_dir ? cache_dir : "n/a");
    LOG_INFO("Devices:\n");
    for (size_t i = 0; i < n_devices; i++) {
        auto dev = devices[i];
        size_t free, total;
        ggml_backend_dev_memory(dev, &free, &total);
        LOG_INFO("  %s: %s (%zu MiB, %zu MiB free)\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev),
                 total / 1024 / 1024, free / 1024 / 1024);
        auto backend = ggml_backend_dev_init(dev, nullptr);
        if (!backend) {
            LOG_ERROR("Failed to create backend for device %s\n", dev->iface.get_name(dev));
            return;
        }
        backends.push_back(backend);
        ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        if (reg) {
            auto ggml_backend_set_n_threads_fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
            if (ggml_backend_set_n_threads_fn) {
                ggml_backend_set_n_threads_fn(backend, n_threads);
            }
        }
    }

    std::string host;
    int port;
    if (!parse_endpoint(endpoint, host, port)) {
        return;
    }

#ifdef GGML_RPC_RDMA
    LOG_INFO("  transport      : TCP (RDMA auto-negotiate enabled)\n");
#elif defined(GGML_RPC_ND)
    LOG_INFO("  transport      : TCP (NetworkDirect auto-negotiate enabled)\n");
#else
    LOG_INFO("  transport      : TCP\n");
#endif // GGML_RPC_RDMA
    if (!rpc_transport_init()) {
        LOG_ERROR("Failed to initialize RPC transport\n");
        return;
    }
    auto server_socket = socket_t::create_server(host.c_str(), port);
    if (server_socket == nullptr) {
        LOG_ERROR("Failed to create server socket\n");
        return;
    }
    printf("RPC server listening\n");
    fflush(stdout);
    while (true) {
        auto client_socket = server_socket->accept();
        if (client_socket == nullptr) {
            LOG_ERROR("Failed to accept client connection\n");
            return;
        }
        LOG_INFO("Accepted client connection\n");
        rpc_serve_client(backends, cache_dir, client_socket);
        LOG_INFO("Client connection closed\n");
    }
    rpc_transport_shutdown();
    for (auto backend : backends) {
        ggml_backend_free(backend);
    }
}

static const char * ggml_backend_rpc_device_get_name(ggml_backend_dev_t dev) {
    ggml_backend_rpc_device_context * ctx = (ggml_backend_rpc_device_context *)dev->context;

    return ctx->name.c_str();
}

static const char * ggml_backend_rpc_device_get_description(ggml_backend_dev_t dev) {
    ggml_backend_rpc_device_context * ctx = (ggml_backend_rpc_device_context *)dev->context;

    return ctx->description.c_str();
}

static void ggml_backend_rpc_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    ggml_backend_rpc_device_context * ctx = (ggml_backend_rpc_device_context *)dev->context;

    ggml_backend_rpc_get_device_memory(ctx->endpoint.c_str(), ctx->device, free, total);
}

static enum ggml_backend_dev_type ggml_backend_rpc_device_get_type(ggml_backend_dev_t dev) {
    // TODO: obtain value from the server
    return GGML_BACKEND_DEVICE_TYPE_GPU;

    GGML_UNUSED(dev);
}

static void ggml_backend_rpc_device_get_props(ggml_backend_dev_t dev, struct ggml_backend_dev_props * props) {
    props->name        = ggml_backend_rpc_device_get_name(dev);
    props->description = ggml_backend_rpc_device_get_description(dev);
    props->type        = ggml_backend_rpc_device_get_type(dev);
    ggml_backend_rpc_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ false,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ true,
        /* .mmap_support          = */ true,
    };
}

static ggml_backend_t ggml_backend_rpc_device_init(ggml_backend_dev_t dev, const char * params) {
    ggml_backend_rpc_device_context * ctx = (ggml_backend_rpc_device_context *)dev->context;

    return ggml_backend_rpc_init(ctx->endpoint.c_str(), ctx->device);

    GGML_UNUSED(params);
}

static ggml_backend_buffer_type_t ggml_backend_rpc_device_get_buffer_type(ggml_backend_dev_t dev) {
    ggml_backend_rpc_device_context * ctx = (ggml_backend_rpc_device_context *)dev->context;

    return ggml_backend_rpc_buffer_type(ctx->endpoint.c_str(), ctx->device);

    GGML_UNUSED(dev);
}

static bool ggml_backend_rpc_device_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    GGML_UNUSED(dev);
    GGML_UNUSED(op);
    //TODO: call the remote backend and cache the results
    return true;
}

static bool ggml_backend_rpc_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    if (!buft || buft->iface.get_name != ggml_backend_rpc_buffer_type_name) {
        return false;
    }
    ggml_backend_rpc_buffer_type_context * buft_ctx = (ggml_backend_rpc_buffer_type_context *)buft->context;
    ggml_backend_rpc_device_context * dev_ctx = (ggml_backend_rpc_device_context *)dev->context;
    return buft_ctx->endpoint == dev_ctx->endpoint && buft_ctx->device == dev_ctx->device;
}

static ggml_backend_event_t ggml_backend_rpc_device_event_new(ggml_backend_dev_t dev) {
    ggml_backend_rpc_device_context * ctx = (ggml_backend_rpc_device_context *)dev->context;
    auto dispatcher = get_dispatcher(ctx->endpoint);
    if (dispatcher == nullptr) {
        return nullptr;
    }
    return dispatcher->event_new(dev);
}

static void ggml_backend_rpc_device_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    ggml_backend_rpc_device_context * ctx = (ggml_backend_rpc_device_context *)dev->context;
    auto dispatcher = get_dispatcher(ctx->endpoint);
    if (dispatcher == nullptr) {
        return;
    }
    dispatcher->event_free(event);
}

static void ggml_backend_rpc_device_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    ggml_backend_rpc_device_context * ctx = (ggml_backend_rpc_device_context *)dev->context;
    auto dispatcher = get_dispatcher(ctx->endpoint);
    if (dispatcher == nullptr) {
        return;
    }
    dispatcher->event_synchronize(event);
}

static const struct ggml_backend_device_i ggml_backend_rpc_device_i = {
    /* .get_name             = */ ggml_backend_rpc_device_get_name,
    /* .get_description      = */ ggml_backend_rpc_device_get_description,
    /* .get_memory           = */ ggml_backend_rpc_device_get_memory,
    /* .get_type             = */ ggml_backend_rpc_device_get_type,
    /* .get_props            = */ ggml_backend_rpc_device_get_props,
    /* .init_backend         = */ ggml_backend_rpc_device_init,
    /* .get_buffer_type      = */ ggml_backend_rpc_device_get_buffer_type,
    /* .get_host_buffer_type = */ NULL,
    /* .buffer_from_host_ptr = */ NULL,
    /* .supports_op          = */ ggml_backend_rpc_device_supports_op,
    /* .supports_buft        = */ ggml_backend_rpc_device_supports_buft,
    /* .offload_op           = */ NULL,
    /* .event_new            = */ ggml_backend_rpc_device_event_new,
    /* .event_free           = */ ggml_backend_rpc_device_event_free,
    /* .event_synchronize    = */ ggml_backend_rpc_device_event_synchronize,
};

// backend reg interface

struct ggml_backend_rpc_reg_context {
    std::string                     name;
    std::vector<ggml_backend_dev_t> devices;
};

static const char * ggml_backend_rpc_reg_get_name(ggml_backend_reg_t reg) {
    ggml_backend_rpc_reg_context * ctx = (ggml_backend_rpc_reg_context *)reg->context;
    return ctx ? ctx->name.c_str() : "RPC";
}

static size_t ggml_backend_rpc_reg_get_device_count(ggml_backend_reg_t reg) {
    ggml_backend_rpc_reg_context * ctx = (ggml_backend_rpc_reg_context *)reg->context;
    return ctx ? ctx->devices.size() : 0;
}

static ggml_backend_dev_t ggml_backend_rpc_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    ggml_backend_rpc_reg_context * ctx = (ggml_backend_rpc_reg_context *)reg->context;
    if (ctx == nullptr) {
        GGML_ABORT("The RPC backend does not have enumerated devices - use ggml_backend_rpc_add_server instead");
    } else {
        GGML_ASSERT(index < ctx->devices.size());
        return ctx->devices[index];
    }
}

// Pairwise allreduce between two RPC servers over a direct server-to-server connection.
// The client only sends fire-and-forget COMM_ALLREDUCE commands; the tensor data is
// exchanged between the servers and never passes through the client.
struct ggml_backend_rpc_comm_context {
    struct rank_info {
        std::string                     endpoint;
        uint32_t                        device;
        std::shared_ptr<rpc_dispatcher> dispatcher;
    };
    std::vector<rank_info> ranks;
};

static void ggml_backend_rpc_comm_free(void * comm_ctx_v) {
    ggml_backend_rpc_comm_context * comm_ctx = (ggml_backend_rpc_comm_context *) comm_ctx_v;
    if (comm_ctx == nullptr) {
        return;
    }
    for (const auto & rank : comm_ctx->ranks) {
        auto request = std::make_shared<rpc_msg_comm_free_req>();
        request->device = rank.device;
        rank.dispatcher->send(RPC_CMD_COMM_FREE, request, sizeof(*request), nullptr, 0, nullptr, 0);
        rank.dispatcher->busy_spin_release();
    }
    delete comm_ctx;
}

static void * ggml_backend_rpc_comm_init(ggml_backend_t * backends, size_t n_backends) {
    if (n_backends < 2 || std::getenv("GGML_RPC_NO_COMM") != nullptr) {
        return nullptr;
    }
    std::vector<ggml_backend_rpc_comm_context::rank_info> ranks;
    ranks.reserve(n_backends);
    for (size_t i = 0; i < n_backends; i++) {
        if (!ggml_backend_is_rpc(backends[i])) {
            return nullptr;
        }
        ggml_backend_rpc_context * rpc_ctx = (ggml_backend_rpc_context *) backends[i]->context;
        // one rank per endpoint: a server processes its socket sequentially, so a second
        // COMM_INIT on the same connection would deadlock behind the first
        for (const auto & rank : ranks) {
            if (rank.endpoint == rpc_ctx->endpoint) {
                LOG_WARN("%s: multiple ranks on endpoint %s are not supported\n", __func__, rpc_ctx->endpoint.c_str());
                return nullptr;
            }
        }
        ranks.push_back({rpc_ctx->endpoint, rpc_ctx->device, rpc_ctx->dispatcher});
    }

    // TODO: simplify this logic
    // rank 1 connects to rank 0 on its serving host; endpoints must be mutually reachable
    // (e.g. do not bind the servers to 127.0.0.1 when they run on different machines)
    std::string host0;
    int port0;
    if (!parse_endpoint(ranks[0].endpoint, host0, port0)) {
        return nullptr;
    }
    const uint32_t comm_port = (uint32_t) port0 + 1000;
    if (host0.size() >= 64) {
        return nullptr;
    }

    for (const auto & rank : ranks) {
        rank.dispatcher->busy_spin_acquire();
    }

    // Send all init requests before reading any response: rank 0 blocks in accept
    // until rank 1 has connected.
    std::vector<rpc_msg_comm_init_rsp> responses(n_backends);
    for (size_t i = 0; i < n_backends; i++) {
        auto request = std::make_shared<rpc_msg_comm_init_req>();
        request->device = ranks[i].device;
        request->rank   = (uint32_t) i;
        request->world  = (uint32_t) n_backends;
        request->port   = comm_port;
        if (i > 0) {
            memcpy(request->host, host0.c_str(), host0.size());
        }
        ranks[i].dispatcher->send_async(RPC_CMD_COMM_INIT, request, sizeof(*request), &responses[i], sizeof(responses[i]));
    }
    for (size_t i = 0; i < n_backends; i++) {
        ranks[i].dispatcher->synchronize();
    }
    bool ok = true;
    for (size_t i = 0; i < n_backends; i++) {
        if (!responses[i].ok) {
            LOG_WARN("%s: rank %zu (%s) failed to initialize\n", __func__, i, ranks[i].endpoint.c_str());
            ok = false;
        }
    }
    if (!ok) {
        for (const auto & rank : ranks) {
            rank.dispatcher->busy_spin_release();
        }
        return nullptr;
    }
    LOG_INFO("%s: pairwise communicator initialized (%s <-> %s)\n", __func__,
             ranks[0].endpoint.c_str(), ranks[1].endpoint.c_str());
    return new ggml_backend_rpc_comm_context{std::move(ranks)};
}

static bool ggml_backend_rpc_comm_allreduce_tensor(void * comm_ctx_v, ggml_tensor ** tensors) {
    ggml_backend_rpc_comm_context * comm_ctx = (ggml_backend_rpc_comm_context *) comm_ctx_v;
    if (comm_ctx == nullptr) {
        return false;
    }
    const size_t n_ranks = comm_ctx->ranks.size();
    const int64_t ne = ggml_nelements(tensors[0]);
    if (ne == 0) {
        return true;
    }
    for (size_t i = 0; i < n_ranks; i++) {
        if (tensors[i] == nullptr || tensors[i]->type != GGML_TYPE_F32 || ggml_nelements(tensors[i]) != ne ||
                !ggml_is_contiguously_allocated(tensors[i]) ||
                tensors[i]->buffer == nullptr || !ggml_backend_buffer_is_rpc(tensors[i]->buffer)) {
            return false;
        }
        // a rank with a disabled node has garbage in its partial and must contribute zeros,
        // which only the fallback path handles
        if ((tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            return false;
        }
    }
    for (size_t i = 0; i < n_ranks; i++) {
        auto request = std::make_shared<rpc_msg_comm_allreduce_req>();
        request->device = comm_ctx->ranks[i].device;
        request->tensor = serialize_tensor(tensors[i]);
        comm_ctx->ranks[i].dispatcher->send_async(RPC_CMD_COMM_ALLREDUCE, request, sizeof(*request));
    }
    return true;
}

// Coordinator side of the mesh. Ranks are the meta backend's simple backends: RPC ranks run on
// their servers, and at most one local (non-RPC) rank runs in this process on the calling
// thread, exchanging with the servers over their RPC connections. Two RPC ranks additionally
// need a dedicated worker link, whose listening endpoint (on the first worker's address facing
// the second) is given by GGML_RPC_MESH_PEER=ip:port.
struct rpc_mesh_comm {
    size_t n = 0;
    std::vector<std::shared_ptr<rpc_dispatcher>> dispatchers;
    std::vector<std::shared_ptr<rpc_connection>> conns;   // per rank; null for the local rank
    std::vector<uint32_t>                        devices; // remote device per rank
    std::unique_ptr<rpc_mesh_rank>               local;
    std::unordered_set<uint64_t>                 local_seen; // graph uids the local rank has run
    size_t   max_bytes  = 0;
    uint64_t n_fallback = 0;
    bool     sequence_logged = false;
    int64_t  ph_send = 0, ph_local = 0, ph_acks = 0; // per-token phase sums (GGML_RPC_MESH_STATS)
    uint64_t ph_n = 0;
};

static void * ggml_backend_rpc_mesh_init(ggml_backend_t * backends, size_t n_backends) {
    std::vector<size_t> rpc_ranks;
    std::vector<size_t> local_ranks;
    for (size_t i = 0; i < n_backends; i++) {
        (ggml_backend_is_rpc(backends[i]) ? rpc_ranks : local_ranks).push_back(i);
    }
    if (n_backends < 2 || rpc_ranks.empty() || rpc_ranks.size() > 2 || local_ranks.size() > 1) {
        GGML_LOG_WARN("[RPC mesh] unsupported layout (%zu RPC + %zu local ranks), using the default reduction\n",
                      rpc_ranks.size(), local_ranks.size());
        return nullptr;
    }
    const char * peer_endpoint = std::getenv("GGML_RPC_MESH_PEER");
    if (rpc_ranks.size() == 2 && (!peer_endpoint || std::strlen(peer_endpoint) >= sizeof(rpc_msg_mesh_init_req::peer_endpoint))) {
        GGML_LOG_WARN("[RPC mesh] two RPC ranks need GGML_RPC_MESH_PEER=ip:port for their direct link\n");
        return nullptr;
    }
    auto cc = std::make_unique<rpc_mesh_comm>();
    cc->n = n_backends;
    cc->dispatchers.resize(n_backends);
    cc->conns.resize(n_backends);
    cc->devices.resize(n_backends, 0);
    const char * max_env = std::getenv("GGML_RPC_MESH_MAX_BYTES");
    cc->max_bytes = max_env ? (size_t) strtoull(max_env, nullptr, 10) : 16u*1024*1024;
    for (size_t r : rpc_ranks) {
        ggml_backend_rpc_context * rpc_ctx = (ggml_backend_rpc_context *) backends[r]->context;
        for (size_t previous : rpc_ranks) {
            if (previous == r) {
                break;
            }
            if (cc->dispatchers[previous] == rpc_ctx->dispatcher) {
                LOG_WARN("[RPC mesh] one rank per endpoint is required\n");
                return nullptr;
            }
        }
        cc->dispatchers[r] = rpc_ctx->dispatcher;
        cc->dispatchers[r]->synchronize();
        cc->conns[r] = rpc_ctx->dispatcher->get_connection();
        cc->devices[r] = rpc_ctx->device;
        if (!cc->conns[r]) {
            return nullptr;
        }
    }
    const uint32_t coord_rank = local_ranks.empty() ? RPC_MESH_NO_RANK : (uint32_t) local_ranks[0];

    // both servers block in MESH_INIT until their peer link is up, so initialize them concurrently
    std::vector<rpc_msg_mesh_init_rsp> rsp(n_backends);
    std::vector<uint8_t> sent(n_backends, 0);
    std::vector<std::thread> threads;
    for (size_t k = 0; k < rpc_ranks.size(); k++) {
        threads.emplace_back([&, k]() {
            const size_t r = rpc_ranks[k];
            std::lock_guard<std::mutex> graph_lock(cc->conns[r]->graph_mutex);
            cc->dispatchers[r]->synchronize();
            std::lock_guard<std::mutex> io_lock(cc->conns[r]->io_mutex);
            rpc_msg_mesh_init_req req = {};
            req.device      = cc->devices[r];
            req.rank        = (uint32_t) r;
            req.nranks      = (uint32_t) n_backends;
            req.coord_rank  = coord_rank;
            req.peer_rank   = rpc_ranks.size() == 2 ? (uint32_t) rpc_ranks[1 - k] : RPC_MESH_NO_RANK;
            req.peer_listen = k == 0;
            if (rpc_ranks.size() == 2) {
                std::strncpy(req.peer_endpoint, peer_endpoint, sizeof(req.peer_endpoint) - 1);
            }
            rsp[r] = {};
            sent[r] = send_rpc_cmd(cc->conns[r]->sock, RPC_CMD_MESH_INIT, &req, sizeof(req), &rsp[r], sizeof(rsp[r]));
        });
    }
    for (auto & t : threads) {
        t.join();
    }
    std::string links;
    for (size_t r : rpc_ranks) {
        RPC_STATUS_ASSERT(sent[r]);
        if (!rsp[r].ok) {
            GGML_LOG_WARN("[RPC mesh] rank %zu could not join the mesh, using the default reduction\n", r);
            return nullptr;
        }
        links += " rank" + std::to_string(r) + "(coord=" + (coord_rank == RPC_MESH_NO_RANK ? "-" : rsp[r].coord_nd ? "ND" : "TCP") +
                 ",peer=" + (rpc_ranks.size() < 2 ? "-" : rsp[r].peer_nd ? "ND" : "TCP") + ")";
    }
    if (coord_rank != RPC_MESH_NO_RANK) {
        cc->local = std::make_unique<rpc_mesh_rank>(backends[coord_rank], coord_rank, (uint32_t) n_backends);
        for (size_t r : rpc_ranks) {
            cc->conns[r]->sock->set_async_send(RPC_MESH_ASYNC_SEND);
            cc->local->links.push_back({ (uint32_t) r, cc->conns[r]->sock });
        }
    }
    if (RPC_MESH_PRIORITY) {
        rpc_raise_thread_priority();
    }
    GGML_LOG_INFO("[RPC mesh] direct all-to-all across %zu ranks (local rank %s):%s\n", n_backends,
                  coord_rank == RPC_MESH_NO_RANK ? "none" : std::to_string(coord_rank).c_str(), links.c_str());
    return cc.release();
}

static void ggml_backend_rpc_mesh_free(void * comm_ctx) {
    delete static_cast<rpc_mesh_comm *>(comm_ctx);
}

static bool ggml_backend_rpc_mesh_allreduce_tensor(void * comm_ctx, struct ggml_tensor ** tensors) {
    // single reductions keep using the coordinator path; the mesh only runs whole sequences
    GGML_UNUSED(comm_ctx);
    GGML_UNUSED(tensors);
    return false;
}

static bool ggml_backend_rpc_comm_exec_sequence(void * comm_ctx, size_t n_backends, size_t n_subgraphs,
                                                struct ggml_cgraph ** cgraphs, struct ggml_tensor ** ar_nodes) {
    auto * cc = static_cast<rpc_mesh_comm *>(comm_ctx);
    if (cc == nullptr || cc->n != n_backends || n_subgraphs == 0 || n_subgraphs > UINT32_MAX ||
        cgraphs == nullptr || ar_nodes == nullptr) {
        return false;
    }
    const int64_t t_start = rpc_mesh_now_us();
    const size_t S = n_subgraphs;

    // eligibility first, before anything is sent: matching contiguous f32 partials everywhere
    auto fallback = [&](const char * why) {
        if (cc->n_fallback++ == 0) {
            GGML_LOG_WARN("[RPC mesh] sequence not eligible (%s), using the default reduction\n", why);
        }
        return false;
    };
    for (size_t i = 0; i + 1 < S; i++) {
        const ggml_tensor * t0 = ar_nodes[i];
        for (size_t j = 0; j < n_backends; j++) {
            const ggml_tensor * t = ar_nodes[j*S + i];
            if (t == nullptr || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || ggml_nbytes(t) != ggml_nbytes(t0) ||
                ggml_nbytes(t) == 0 || ggml_nbytes(t) > cc->max_bytes) {
                return fallback("partial shape");
            }
        }
    }

    // one message per server; graphs the server has not cached yet travel inline, in the same
    // admission order the server applies, so both caches stay mirrored
    std::vector<std::vector<uint8_t>> msgs(n_backends);
    std::vector<std::unique_lock<std::mutex>> locks;
    std::vector<std::unique_lock<std::mutex>> io_locks;
    std::vector<size_t> ranks; // ranks with a server
    bool any_graph = false;
    for (size_t j = 0; j < n_backends; j++) {
        if (!cc->conns[j]) {
            continue;
        }
        auto & conn = *cc->conns[j];
        locks.emplace_back(conn.graph_mutex);
        cc->dispatchers[j]->synchronize();
        io_locks.emplace_back(conn.io_mutex);
        ranks.push_back(j);
        auto & cache = conn.graphs[cc->devices[j]];
        for (size_t i = 0; i < S; i++) {
            const ggml_cgraph * cg = cgraphs[j*S + i];
            if (cg == nullptr || cg->uid == 0 || cg->n_nodes <= 0) {
                return fallback("graph without uid");
            }
            any_graph = any_graph || cache.find(cg->uid) == nullptr;
        }
    }
    // When the graphs change (each time the KV cache view grows) every subgraph of every server is
    // re-serialized, so the servers are serialized in parallel. Every server is checked before any
    // graph is admitted, so an ineligible sequence leaves no trace in any cache.
    auto for_ranks = [&](const std::function<void(size_t)> & fn) {
        if (!any_graph || ranks.size() < 2) {
            for (size_t j : ranks) {
                fn(j);
            }
            return;
        }
        std::vector<std::thread> workers;
        workers.reserve(ranks.size() - 1);
        for (size_t k = 1; k < ranks.size(); k++) {
            workers.emplace_back(fn, ranks[k]);
        }
        fn(ranks[0]);
        for (auto & t : workers) {
            t.join();
        }
    };
    std::vector<std::vector<std::vector<uint8_t>>> blobs(n_backends);
    std::vector<std::vector<size_t>> arena(n_backends);
    std::vector<uint8_t> too_large(n_backends, 0);
    // dry run without admitting anything
    for_ranks([&](size_t j) {
        auto & cache = cc->conns[j]->graphs[cc->devices[j]];
        blobs[j].resize(S);
        arena[j].assign(S, 0);
        for (size_t i = 0; i < S && !too_large[j]; i++) {
            const ggml_cgraph * cg = cgraphs[j*S + i];
            if (cache.find(cg->uid) == nullptr) {
                arena[j][i] = serialize_graph(cc->devices[j], cg, cc->dispatchers[j].get(), cg->uid, blobs[j][i]);
                too_large[j] = !cache.cacheable(cg->uid, arena[j][i]);
            }
        }
    });
    for (size_t j : ranks) {
        if (too_large[j]) {
            return fallback("graph too large for the replay cache");
        }
    }
    for_ranks([&](size_t j) {
        auto & conn  = *cc->conns[j];
        auto & cache = conn.graphs[cc->devices[j]];
        std::vector<uint8_t> & buf = msgs[j];
        auto put = [&](const void * data, size_t size) {
            buf.insert(buf.end(), (const uint8_t *) data, (const uint8_t *) data + size);
        };
        const uint32_t device = cc->devices[j];
        const uint32_t n_steps = (uint32_t) S;
        put(&device, sizeof(device));
        put(&n_steps, sizeof(n_steps));
        for (size_t i = 0; i < S; i++) {
            const ggml_cgraph * cg = cgraphs[j*S + i];
            const uint64_t uid = cg->uid;
            const uint8_t has_graph = cache.find(uid) == nullptr;
            put(&uid, sizeof(uid));
            put(&has_graph, 1);
            if (has_graph) {
                if (blobs[j][i].empty()) { // evicted by an admission earlier in this sequence
                    arena[j][i] = serialize_graph(device, cg, cc->dispatchers[j].get(), uid, blobs[j][i]);
                }
                const uint64_t size = blobs[j][i].size();
                put(&size, sizeof(size));
                put(blobs[j][i].data(), blobs[j][i].size());
                cache.insert(uid, arena[j][i]);
                ++conn.full;
            } else {
                ++conn.replay;
            }
            const uint8_t has_ar = i + 1 < S;
            put(&has_ar, 1);
        }
    });
    for (size_t j = 0; j < n_backends; j++) {
        if (cc->conns[j]) {
            RPC_STATUS_ASSERT(send_rpc_cmd(cc->conns[j]->sock, RPC_CMD_GRAPH_COMPUTE_SEQ, msgs[j].data(), msgs[j].size()));
        }
    }
    const int64_t t_sent = rpc_mesh_now_us();

    // this process's own shard runs the same sequence on the calling thread
    if (cc->local) {
        const size_t j = cc->local->rank;
        std::vector<ggml_cgraph *> graphs(cgraphs + j*S, cgraphs + (j + 1)*S);
        std::vector<uint8_t> has_ars(S, 1), seen(S, 0);
        has_ars[S - 1] = 0;
        for (size_t i = 0; i < S; i++) {
            seen[i] = cc->local_seen.count(graphs[i]->uid) != 0;
        }
        if (!cc->local->run(graphs, has_ars, seen)) {
            GGML_ABORT("[RPC mesh] local sequence failed");
        }
        if (cc->local_seen.size() > 16384) {
            cc->local_seen.clear();
        }
        for (size_t i = 0; i < S; i++) {
            cc->local_seen.insert(cgraphs[j*S + i]->uid);
        }
    }
    const int64_t t_local = rpc_mesh_now_us();

    for (size_t j = 0; j < n_backends; j++) {
        if (!cc->conns[j]) {
            continue;
        }
        rpc_msg_graph_compute_seq_rsp rsp = {};
        RPC_STATUS_ASSERT(recv_msg(cc->conns[j]->sock, &rsp, sizeof(rsp)) && rsp.ok == 1);
    }
    if (RPC_MESH_STATS) {
        const int64_t t_acks = rpc_mesh_now_us();
        cc->ph_send  += t_sent - t_start;
        cc->ph_local += t_local - t_sent;
        cc->ph_acks  += t_acks - t_local;
        if (++cc->ph_n % RPC_MESH_STATS == 0) {
            fprintf(stderr, "[RPC mesh] coordinator per token: build+send seq msgs %.0f us | local sequence %.2f ms | wait worker acks %.0f us\n",
                    double(cc->ph_send)/cc->ph_n, double(cc->ph_local)/cc->ph_n/1000.0, double(cc->ph_acks)/cc->ph_n);
            cc->ph_send = cc->ph_local = cc->ph_acks = 0;
            cc->ph_n = 0;
        }
    }
    if (cc->local) {
        cc->local->end_sequence(t_start, "coordinator");
    }
    if (!cc->sequence_logged) {
        GGML_LOG_INFO("[RPC mesh] coordinator rank %s: completed batched sequence (%zu graphs per rank)\n",
                      cc->local ? std::to_string(cc->local->rank).c_str() : "none", n_subgraphs);
        cc->sequence_logged = true;
    }
    return true;
}

static void * ggml_backend_rpc_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    if (std::strcmp(name, "ggml_backend_rpc_add_server") == 0) {
        return (void *)ggml_backend_rpc_add_server;
    }
    if (std::strcmp(name, "ggml_backend_rpc_start_server") == 0) {
        return (void *)ggml_backend_rpc_start_server;
    }
    // direct all-to-all mesh for tensor parallelism, opt-in
    static const bool mesh = [] {
        const char * value = std::getenv("GGML_RPC_MESH");
        return value && std::strcmp(value, "1") == 0;
    }();
    if (mesh) {
        if (std::strcmp(name, "ggml_backend_comm_init") == 0) {
            return (void *)ggml_backend_rpc_mesh_init;
        }
        if (std::strcmp(name, "ggml_backend_comm_free") == 0) {
            return (void *)ggml_backend_rpc_mesh_free;
        }
        if (std::strcmp(name, "ggml_backend_comm_allreduce_tensor") == 0) {
            return (void *)ggml_backend_rpc_mesh_allreduce_tensor;
        }
        if (std::strcmp(name, "ggml_backend_comm_exec_sequence") == 0) {
            return (void *)ggml_backend_rpc_comm_exec_sequence;
        }
    } else {
        if (std::strcmp(name, "ggml_backend_comm_init") == 0) {
            return (void *)ggml_backend_rpc_comm_init;
        }
        if (std::strcmp(name, "ggml_backend_comm_free") == 0) {
            return (void *)ggml_backend_rpc_comm_free;
        }
        if (std::strcmp(name, "ggml_backend_comm_allreduce_tensor") == 0) {
            return (void *)ggml_backend_rpc_comm_allreduce_tensor;
        }
    }
    return NULL;

    GGML_UNUSED(reg);
}

static const struct ggml_backend_reg_i ggml_backend_rpc_reg_i = {
    /* .get_name         = */ ggml_backend_rpc_reg_get_name,
    /* .get_device_count = */ ggml_backend_rpc_reg_get_device_count,
    /* .get_device       = */ ggml_backend_rpc_reg_get_device,
    /* .get_proc_address = */ ggml_backend_rpc_get_proc_address,
};

ggml_backend_reg_t ggml_backend_rpc_reg(void) {
    static struct ggml_backend_reg ggml_backend_rpc_reg = {
        /* .api_version = */ GGML_BACKEND_API_VERSION,
        /* .iface       = */ ggml_backend_rpc_reg_i,
        /* .context     = */ NULL,
    };

    return &ggml_backend_rpc_reg;
}

static uint32_t ggml_backend_rpc_get_device_count(const char * endpoint) {
    auto dispatcher = get_dispatcher(endpoint);
    if (dispatcher == nullptr) {
        return 0;
    }
    rpc_msg_device_count_rsp response;
    dispatcher->send(RPC_CMD_DEVICE_COUNT, nullptr, 0, nullptr, 0, &response, sizeof(response));
    return response.device_count;
}

static const ggml_backend_reg_i ggml_backend_rpc_reg_interface = {
    /* .get_name          = */ ggml_backend_rpc_reg_get_name,
    /* .get_device_count  = */ ggml_backend_rpc_reg_get_device_count,
    /* .get_device        = */ ggml_backend_rpc_reg_get_device,
    /* .get_proc_address  = */ ggml_backend_rpc_get_proc_address,
};

ggml_backend_reg_t ggml_backend_rpc_add_server(const char * endpoint) {
    static std::unordered_map<std::string, ggml_backend_reg_t> reg_map;
    static std::mutex mutex;
    static uint32_t dev_id = 0;
    std::lock_guard<std::mutex> lock(mutex);
    if (reg_map.find(endpoint) != reg_map.end()) {
        LOG_DBG3("[%s] endpoint %s already registered\n", __func__, endpoint);
        return reg_map[endpoint];
    }
    uint32_t dev_count = ggml_backend_rpc_get_device_count(endpoint);
    LOG_DBG2("[%s] endpoint: %s, device count: %u\n", __func__, endpoint, dev_count);
    if (dev_count == 0) {
        return nullptr;
    }
    ggml_backend_rpc_reg_context * ctx = new ggml_backend_rpc_reg_context;
    ctx->name = "RPC[" + std::string(endpoint) + "]";
    for (uint32_t ind = 0; ind < dev_count; ind++) {
        std::string dev_name = "RPC" + std::to_string(dev_id);
        std::string dev_desc = std::string(endpoint);
        ggml_backend_rpc_device_context * dev_ctx = new ggml_backend_rpc_device_context {
            /* .endpoint    = */    endpoint,
            /* .device      = */    ind,
            /* .name        = */    dev_name,
            /* .description = */    dev_desc,
        };

        ggml_backend_dev_t dev = new ggml_backend_device {
            /* .iface   = */ ggml_backend_rpc_device_i,
            /* .reg     = */ ggml_backend_rpc_reg(),
            /* .context = */ dev_ctx,
        };
        ctx->devices.push_back(dev);
        dev_id++;
    }
    ggml_backend_reg_t reg = new ggml_backend_reg {
        /* .api_version = */ GGML_BACKEND_API_VERSION,
        /* .iface       = */ ggml_backend_rpc_reg_interface,
        /* .context     = */ ctx
    };
    reg_map[endpoint] = reg;
    return reg;
}


GGML_BACKEND_DL_IMPL(ggml_backend_rpc_reg)
