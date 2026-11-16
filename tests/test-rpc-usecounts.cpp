#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-rpc.h"
#include "ggml-impl.h"
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

static void check(bool ok, const char * message) { if (!ok) { throw std::runtime_error(message); } }
static uint64_t next_uid = 100;
static size_t checked = 0;

static ggml_cgraph slice(ggml_cgraph * full, int start, int end) {
    ggml_cgraph view = *full;
    view.nodes += start;
    view.n_nodes = end - start;
    view.n_leafs = 0;
    view.leafs = nullptr;
    view.uid = next_uid++;
    return view;
}

static void norm_case(const char * endpoint, int tokens, int mode, bool cached) {
    auto backend = ggml_backend_rpc_init(endpoint, 0);
    check(backend != nullptr, "backend");
    auto ctx = ggml_init({4*1024*1024, nullptr, true});
    const int width = 4096;
    const size_t count = size_t(width)*tokens;
    auto x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, tokens);
    auto scale = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, tokens);
    auto norm = ggml_rms_norm(ctx, x, 1e-6f);
    auto y = ggml_mul(ctx, norm, scale);
    ggml_set_name(norm, "test_norm"); ggml_set_name(y, "test_scaled");
    auto graph = ggml_new_graph_custom(ctx, 32, false);
    ggml_build_forward_expand(graph, y);
    ggml_tensor * result = y;
    if (mode == 1) { result = ggml_add(ctx, y, norm); }
    if (mode == 2) { result = ggml_add(ctx, y, ggml_view_2d(ctx, norm, width, tokens, norm->nb[1], 0)); }
    if (mode == 3) { ggml_set_output(norm); }
    if (result != y) { ggml_build_forward_expand(graph, result); }
    auto first = slice(graph, 0, 2);
    auto rest = slice(graph, 2, graph->n_nodes);
    if (!cached) { first.uid = rest.uid = 0; }
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    check(buffer != nullptr, "buffer");
    std::vector<float> input(count), weights(count), actual(count), expected(count), norm_ref(count);
    for (size_t i = 0; i < count; ++i) { weights[i] = float(int(i%7)+1)/8; }
    ggml_backend_tensor_set(scale, weights.data(), 0, count*sizeof(float));
    for (int pass = 0; pass < 3; ++pass) {
        for (size_t i = 0; i < count; ++i) { input[i] = float(int((i+pass)%29)-14)/16; }
        for (int token = 0; token < tokens; ++token) {
            double sum = 0;
            for (int k = 0; k < width; ++k) { double v = input[size_t(token)*width+k]; sum += v*v; }
            float inv = 1.0f/std::sqrt(float(sum/width)+1e-6f);
            for (int k = 0; k < width; ++k) {
                const size_t i = size_t(token)*width+k;
                norm_ref[i] = input[i]*inv;
                expected[i] = norm_ref[i]*weights[i] + ((mode == 1 || mode == 2) ? norm_ref[i] : 0);
            }
        }
        ggml_backend_tensor_set(x, input.data(), 0, count*sizeof(float));
        check(ggml_backend_graph_compute(backend, &first) == GGML_STATUS_SUCCESS, "first segment");
        if (rest.n_nodes) { check(ggml_backend_graph_compute(backend, &rest) == GGML_STATUS_SUCCESS, "later segment"); }
        ggml_backend_tensor_get(result, actual.data(), 0, count*sizeof(float));
        for (size_t i = 0; i < count; ++i) { check(std::isfinite(actual[i]) && std::fabs(actual[i]-expected[i]) < 2e-5f, "norm/result mismatch"); }
        checked += count;
        if (mode != 0) {
            ggml_backend_tensor_get(norm, actual.data(), 0, count*sizeof(float));
            for (size_t i = 0; i < count; ++i) { check(std::fabs(actual[i]-norm_ref[i]) < 2e-5f, "live intermediate lost"); }
            checked += count;
        }
    }
    ggml_backend_buffer_free(buffer); ggml_free(ctx); ggml_backend_free(backend);
    std::printf("USECOUNT_CASE tokens=%d mode=%d cached=%d passed=1\n", tokens, mode, cached); std::fflush(stdout);
}

int main(int argc, char ** argv) {
    try {
        check(argc == 2, "endpoint required");
        for (int tokens : {1, 8, 256}) {
            for (int mode = 0; mode < 4; ++mode) {
                for (bool cached : {false, true}) { norm_case(argv[1], tokens, mode, cached); }
            }
        }
        std::printf("USECOUNTS_ALL_PASS cases=24 checked=%zu tolerance=2e-5\n", checked);
        return 0;
    } catch (const std::exception & e) { std::fprintf(stderr, "USECOUNTS_FAIL %s\n", e.what()); return 1; }
}