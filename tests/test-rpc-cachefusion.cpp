#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-rpc.h"
#include "ggml-impl.h"
#include "ggml-rpc/rpc-graph-cache.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

static void check(bool ok, const char * message) { if (!ok) { throw std::runtime_error(message); } }

static size_t cycle(const char * endpoint, size_t bytes, bool replay, bool abandon) {
    auto backend = ggml_backend_rpc_init(endpoint, 0);
    check(backend != nullptr, "RPC init");
    auto ctx = ggml_init({4*1024*1024, nullptr, true});
    check(ctx != nullptr, "context");
    const size_t n = bytes/sizeof(float);
    auto a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    auto b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    auto sum = ggml_add(ctx, a, b);
    for (int i = 1; i < 8; ++i) { sum = ggml_add(ctx, sum, b); }
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    check(buffer != nullptr, "buffer");
    auto graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, sum);
    static uint64_t test_uid = 1;
    if (replay) { graph->uid = test_uid++; } // Test-only IDs; no reuse across lifetimes.
    std::vector<float> x(n), y(n), actual(n);
    size_t checked = 0;
    auto run = [&] {
        check(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "graph");
    };
    auto full = [&](int pass) {
        ggml_backend_tensor_get(sum, actual.data(), 0, bytes);
        for (size_t k = 0; k < n; ++k) {
            check(actual[k] == float(int(k%127)-63+pass)+8*float(pass+1), "exact output");
        }
        checked += n;
    };
    for (int pass = 0; pass < 3; ++pass) {
        for (size_t k = 0; k < n; ++k) { x[k] = float(int(k%127)-63+pass); y[k] = float(pass+1); }
        ggml_backend_tensor_set(a, x.data(), 0, bytes);
        ggml_backend_tensor_set(b, y.data(), 0, bytes);
        run();
        if (abandon) {
            std::puts("WORKER_READ_PLANNED_DISCONNECT_PENDING_GRAPH"); std::fflush(stdout);
            std::_Exit(0); // Separate bounded process; worker must drain on EOF.
        }
        full(pass); // Eligible full output read; also exercises replay next pass.
        full(pass); // No pending graph: normal read must not return stale state.
        run();
        ggml_backend_tensor_get(a, actual.data(), 0, bytes); // Wrong result drains.
        check(actual == x, "non-result read"); checked += n;
        full(pass);
        run();
        ggml_backend_tensor_get(sum, actual.data(), sizeof(float), bytes-sizeof(float));
        for (size_t k = 0; k < n-1; ++k) { check(actual[k] == x[k+1]+8*y[k+1], "partial read"); }
        checked += n-1;
        run();
        run(); // New/replayed graph must drain preceding work first.
        full(pass);
        run();
        ggml_backend_tensor_set(b, y.data(), 0, bytes); // Mutation must drain first.
        full(pass);
    }
    if (replay && bytes == 16384) {
        // The next command must drain before each cache insertion, including eviction.
        for (size_t i = 0; i <= RPC_GRAPH_CACHE_MAX; ++i) {
            graph->uid = test_uid++;
            run();
        }
        full(2);
        run(); // Cached replay pending during FREE_BUFFER of an unrelated allocation.
        auto spare = ggml_backend_alloc_buffer(backend, 4096);
        check(spare != nullptr, "spare allocation");
        run();
        ggml_backend_buffer_free(spare);
        run(); // Same UID must be fully submitted after invalidation.
        full(2);
    }
    run(); // FREE_BUFFER must drain, even though no result is requested.
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
    std::printf("WORKER_READ_CASE bytes=%zu uid=%d exact_floats=%zu\n", bytes, replay, checked);
    return checked;
}

int main(int argc, char ** argv) {
    try {
        check(argc == 3, "endpoint and --test/--abandon/--abandon-cached required");
        const bool cached_abandon = std::strcmp(argv[2], "--abandon-cached") == 0;
        const bool abandon = cached_abandon || std::strcmp(argv[2], "--abandon") == 0;
        check(abandon || std::strcmp(argv[2], "--test") == 0, "invalid mode");
        if (abandon) { cycle(argv[1], 65536, cached_abandon, true); return 1; }
        size_t checked = 0;
        for (size_t bytes : {size_t(16384), size_t(65536), size_t(4*1024*1024), size_t(4*1024*1024+4)}) {
            for (bool replay : {false, true}) { checked += cycle(argv[1], bytes, replay, false); }
        }
        std::printf("WORKER_READ_ALL_PASS sessions=8 exact_floats=%zu full_partial_unrelated_mutation_graphchain_replay_free\n", checked);
        return 0;
    } catch (const std::exception & e) { std::fprintf(stderr, "WORKER_READ_FAIL %s\n", e.what()); return 1; }
}