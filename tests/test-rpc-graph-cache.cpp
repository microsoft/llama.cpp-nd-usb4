#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-rpc.h"
#include "ggml-impl.h"
#include "ggml-rpc/rpc-graph-cache.h"
#include "ggml-rpc/transport.h"

#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

static void check(bool ok, const char * message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

static void test_policy() {
    rpc_graph_cache<std::unique_ptr<int>> cache;
    check(!cache.cacheable(0, 1), "UID zero must be transient");
    check(!cache.cacheable(1, RPC_GRAPH_CACHE_BYTES + 1), "oversized graph must be transient");
    for (uint64_t uid = 1; uid <= RPC_GRAPH_CACHE_MAX; ++uid) {
        cache.insert(uid, 16).reset(new int(int(uid)));
    }
    check(cache.size() == RPC_GRAPH_CACHE_MAX && cache.find(1), "entry limit boundary");
    cache.insert(RPC_GRAPH_CACHE_MAX + 1, 16).reset(new int(7));
    check(cache.size() == 1 && !cache.find(1) && cache.bytes() == 16, "entry eviction");
    cache.clear();
    cache.insert(1, RPC_GRAPH_CACHE_BYTES).reset(new int(8));
    check(cache.bytes() == RPC_GRAPH_CACHE_BYTES, "byte limit boundary");
    cache.insert(2, 1).reset(new int(9));
    check(!cache.find(1) && cache.find(2) && cache.bytes() == 1, "byte eviction");
    cache.clear();
    check(cache.size() == 0 && cache.bytes() == 0, "invalidation");
    check(rpc_nd_bye_already_closed(true, RPC_ND_CONNECTION_INVALID), "closed peer during best-effort BYE");
    check(!rpc_nd_bye_already_closed(false, RPC_ND_CONNECTION_INVALID), "active transfer failure must remain an error");
    check(!rpc_nd_bye_already_closed(true, 0x80070006U), "invalid handle during BYE must remain an error");
    check(!rpc_nd_bye_already_closed(true, 0xc0000241U), "other BYE failures must remain errors");
    check(!rpc_nd_bye_already_closed(true, 0), "successful BYE is not peer closure");
    check(rpc_nd_receive_peer_closed(true, RPC_ND_REQUEST_CANCELED, 0, true), "canceled empty receive after TCP peer close");
    check(!rpc_nd_receive_peer_closed(false, RPC_ND_REQUEST_CANCELED, 0, true), "canceled send remains an error");
    check(!rpc_nd_receive_peer_closed(true, RPC_ND_REQUEST_CANCELED, 0, false), "canceled receive with open peer remains an error");
    check(!rpc_nd_receive_peer_closed(true, RPC_ND_REQUEST_CANCELED, 1, true), "partial receive remains an error");
    check(!rpc_nd_receive_peer_closed(true, RPC_ND_CONNECTION_INVALID, 0, true), "other receive failures remain errors");
    check(!rpc_nd_receive_peer_closed(true, 0, 0, true), "successful receive is not cancellation");
    check(rpc_nd_page_aligned_size(0) == 0, "zero-sized alignment");
    check(rpc_nd_page_aligned_size(1) == RPC_ND_PAGE_SIZE, "short frame alignment");
    check(rpc_nd_page_aligned_size(RPC_ND_PAGE_SIZE) == RPC_ND_PAGE_SIZE, "exact page alignment");
    check(rpc_nd_page_aligned_size(RPC_ND_PAGE_SIZE + 1) == 2 * RPC_ND_PAGE_SIZE, "page boundary alignment");
    const size_t slot_bytes = rpc_nd_page_aligned_size(RPC_ND_FRAME_SIZE);
    check(slot_bytes == RPC_ND_FRAME_SIZE, "ND frame size is page aligned");
    for (size_t slot = 0; slot < 24; ++slot) {
        check((slot * slot_bytes) % RPC_ND_PAGE_SIZE == 0, "every receive slot is page aligned");
    }
    for (size_t count = 1; count <= 16; ++count) {
        check((count * slot_bytes) % RPC_ND_PAGE_SIZE == 0, "every transmit pool is page aligned");
    }
    check((24 * slot_bytes) % RPC_ND_PAGE_SIZE == 0, "receive pool registration is page aligned");
    std::vector<uint8_t> frame(RPC_ND_FRAME_SIZE + 16, 0x5a);
    check(!rpc_nd_prepare_frame(frame.data(), RPC_ND_FRAME_HEADER_SIZE - 1), "truncated outgoing header rejected");
    check(!rpc_nd_prepare_frame(frame.data(), RPC_ND_FRAME_SIZE + 1), "oversized outgoing frame rejected");
    for (size_t bytes : {RPC_ND_FRAME_HEADER_SIZE, RPC_ND_FRAME_HEADER_SIZE + 1, RPC_ND_PAGE_SIZE, RPC_ND_FRAME_SIZE}) {
        std::fill(frame.begin(), frame.end(), uint8_t(0x5a));
        check(rpc_nd_prepare_frame(frame.data(), bytes), "valid outgoing frame accepted");
        for (size_t offset = 0; offset < frame.size(); ++offset) {
            const uint8_t expected = offset < bytes || offset >= RPC_ND_FRAME_SIZE ? 0x5a : 0;
            check(frame[offset] == expected, "frame content, zero padding and guard bytes");
        }
    }
    std::puts("GRAPH_CACHE_POLICY_PASS");
}

struct fixture {
    ggml_backend_t backend;
    ggml_context * ctx;
    ggml_backend_buffer_t buffer;
    ggml_tensor * input;
    ggml_tensor * output[3];
    ggml_cgraph * graphs[3];
    std::vector<float> data = std::vector<float>(128);

    explicit fixture(ggml_backend_t backend) : backend(backend) {
        ctx = ggml_init({1024*1024, nullptr, true});
        check(ctx != nullptr, "context allocation");
        input = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, data.size());
        for (int i = 0; i < 3; ++i) {
            output[i] = ggml_scale(ctx, input, float(i + 2));
            graphs[i] = ggml_new_graph_custom(ctx, 16, false);
            ggml_build_forward_expand(graphs[i], output[i]);
            graphs[i]->uid = uint64_t(i + 1);
        }
        buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        check(buffer != nullptr, "buffer allocation");
    }

    ~fixture() {
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
    }

    void run(int index, int pass, uint64_t uid) {
        for (size_t i = 0; i < data.size(); ++i) {
            data[i] = float(int(i) - 64 + pass);
        }
        ggml_backend_tensor_set(input, data.data(), 0, data.size()*sizeof(float));
        graphs[index]->uid = uid;
        check(ggml_backend_graph_compute(backend, graphs[index]) == GGML_STATUS_SUCCESS, "graph execution");
        std::vector<float> actual(data.size());
        ggml_backend_tensor_get(output[index], actual.data(), 0, actual.size()*sizeof(float));
        for (size_t i = 0; i < data.size(); ++i) {
            check(actual[i] == data[i]*float(index + 2), "wrong graph replay result");
        }
    }
};

static void test_rpc(const char * endpoint) {
    ggml_backend_t backends[2] = {ggml_backend_rpc_init(endpoint, 0), ggml_backend_rpc_init(endpoint, 1)};
    check(backends[0] && backends[1], "RPC initialization");
    {
        fixture a(backends[0]), b(backends[1]);
        for (int pass = 0; pass < 4; ++pass) {
            for (int i = 0; i < 3; ++i) {
                a.run(i, pass, uint64_t(i + 1));
                b.run(i, pass + 10, uint64_t(i + 1));
            }
            a.run(2, pass, 0);
            a.run(0, pass, 1);
        }
        auto spare = ggml_backend_alloc_buffer(backends[0], 4096);
        check(spare != nullptr, "spare allocation");
        ggml_backend_buffer_free(spare);
        b.run(1, 21, 2); // A free on device 0 invalidates the connection's device 1 cache too.
        for (uint64_t uid = 1000; uid <= 1000 + RPC_GRAPH_CACHE_MAX; ++uid) {
            a.run(0, 1, uid);
        }
        a.run(0, 2, 1000 + RPC_GRAPH_CACHE_MAX);
        a.run(0, 3, 1000);
        a.run(0, 4, 1000 + RPC_GRAPH_CACHE_MAX);
        b.run(1, 22, 2);
    }
    // With early-close enabled, both fixtures are gone and this opens a new connection.
    {
        fixture a(backends[0]);
        a.run(0, 55, 1);
        a.run(0, 56, 1);
    }
    for (auto backend : backends) {
        ggml_backend_free(backend);
    }
    std::puts("GRAPH_CACHE_RPC_PASS alternating=1 uid0=1 devices=2 eviction=1 free=1 reconnect=1 exact_f32=1");
}

int main(int argc, char ** argv) {
    try {
        if (argc == 1) {
            test_policy();
        } else if (argc == 2 && std::strcmp(argv[1], "--wire-info") == 0) {
            std::printf("{\"caps\":%zu,\"tensor_overhead\":%zu,\"graph_overhead\":%zu,\"max_src\":%d,\"max_name\":%d,\"max_op_params\":%d}\n",
                        RPC_CONN_CAPS_SIZE, ggml_tensor_overhead(), ggml_graph_overhead_custom(1, false), GGML_MAX_SRC, GGML_MAX_NAME, GGML_MAX_OP_PARAMS);
        } else if (argc == 3 && std::strcmp(argv[1], "--serve") == 0) {
            const std::string endpoint = "127.0.0.1:" + std::string(argv[2]);
            ggml_backend_dev_t cpu = ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0);
            ggml_backend_dev_t devices[] = {cpu, cpu};
            ggml_backend_rpc_start_server(endpoint.c_str(), nullptr, 2, 2, devices);
            return 1;
        } else if (argc == 3 && std::strcmp(argv[1], "--endpoint") == 0) {
            check(std::strncmp(argv[2], "127.0.0.1:", 10) == 0, "tests require loopback");
            test_rpc(argv[2]);
        } else {
            throw std::runtime_error("expected --endpoint 127.0.0.1:PORT, --serve PORT or --wire-info");
        }
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "GRAPH_CACHE_FAIL %s\n", error.what());
        return 1;
    }
}