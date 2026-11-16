#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"
#include "ggml-impl.h"

#include <cstdio>
#include <cstring>
#include <stdexcept>

static void check(bool ok, const char * message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

static ggml_backend_meta_split_state split(const ggml_tensor * tensor, void * userdata) {
    const bool inactive = *static_cast<const bool *>(userdata);
    if (std::strcmp(tensor->name, "weight") == 0 || std::strcmp(tensor->name, "input") == 0) {
        return {GGML_BACKEND_SPLIT_AXIS_0, {inactive ? 0 : 2, inactive ? 4 : 2, 4}, {1}, 1};
    }
    return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
}

static void test_meta(bool inactive, bool full_view, bool host_view) {
    std::printf("META_CASE inactive=%d full_view=%d host_view=%d\n", inactive, full_view, host_view);
    std::fflush(stdout);
    ggml_backend_dev_t cpu = ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0);
    ggml_backend_dev_t devices[] = {cpu, cpu, cpu};
    auto device = ggml_backend_meta_device(devices, 3, split, &inactive);
    auto backend = ggml_backend_dev_init(device, nullptr);
    check(backend != nullptr, "Meta backend allocation");
    for (size_t i = 0; i < 3; ++i) {
        ggml_backend_cpu_set_n_threads(ggml_backend_meta_simple_backend(backend, i), 2);
    }

    auto weights = ggml_init({1024*1024, nullptr, true});
    auto weight = ggml_new_tensor_2d(weights, GGML_TYPE_F32, 8, 2);
    auto input = ggml_new_tensor_2d(weights, GGML_TYPE_F32, 8, 1);
    auto bias = ggml_new_tensor_1d(weights, GGML_TYPE_F32, 2);
    ggml_set_name(weight, "weight");
    ggml_set_name(input, "input");
    ggml_set_name(bias, "bias");
    auto weight_buffer = ggml_backend_alloc_ctx_tensors_from_buft(weights, ggml_backend_get_default_buffer_type(backend));
    check(weight_buffer != nullptr, "Meta weight buffer");
    ggml_backend_buffer_set_usage(weight_buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    const float w[] = {1,2,3,4,5,6,7,8, 2,2,2,2,2,2,2,2};
    const float x[] = {1,1,1,1,1,1,1,1};
    const float b[] = {3,5};
    ggml_backend_tensor_set(weight, w, 0, sizeof(w));
    ggml_backend_tensor_set(input, x, 0, sizeof(x));
    ggml_backend_tensor_set(bias, b, 0, sizeof(b));

    auto ctx = ggml_init({1024*1024, nullptr, true});
    auto product = ggml_mul_mat(ctx, full_view ? ggml_view_tensor(ctx, weight) : weight, input);
    auto result = ggml_add(ctx, product, bias);
    ggml_set_output(result);
    auto graph = ggml_new_graph_custom(ctx, 32, false);
    ggml_build_forward_expand(graph, result);
    auto allocator = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    check(ggml_gallocr_alloc_graph(allocator, graph), "Meta graph allocation");
    // Poison compute storage so inactive partials cannot rely on zeroed allocation.
    ggml_backend_buffer_clear(product->buffer, 0xff);

    auto host_ctx = ggml_init({1024*1024, nullptr, false});
    ggml_backend_buffer_t host_buffer = nullptr;
    if (host_view) {
        auto host = ggml_new_tensor_1d(host_ctx, GGML_TYPE_F32, 8);
        auto source = ggml_scale(host_ctx, host, 2.0f);
        auto view = ggml_view_1d(ctx, source, 4, 0);
        host_buffer = ggml_backend_cpu_buffer_from_ptr(ggml_get_mem_buffer(host_ctx), ggml_get_mem_size(host_ctx));
        source->buffer = host_buffer;
        view->buffer = host_buffer;
        // Reproduce a scheduler-provided host view no-op without its producer in this split.
        for (int i = graph->n_nodes; i > 0; --i) {
            graph->nodes[i] = graph->nodes[i - 1];
        }
        graph->nodes[0] = view;
        ++graph->n_nodes;
        ggml_hash_insert(&graph->visited_hash_set, view);
        for (int pass = 0; pass < 2; ++pass) {
            graph->uid = 42;
            check(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "host-view execution");
        }
    } else {
        for (int pass = 0; pass < 2; ++pass) {
            graph->uid = 42;
            check(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "Meta execution");
        }
    }
    float actual[2];
    ggml_backend_tensor_get(result, actual, 0, sizeof(actual));
    check(actual[0] == 39 && actual[1] == 21, "Meta exact matmul/reduction mismatch");
    ggml_backend_free(backend);
    ggml_gallocr_free(allocator);
    ggml_backend_buffer_free(weight_buffer);
    ggml_backend_buffer_free(host_buffer);
    ggml_free(ctx);
    ggml_free(weights);
    ggml_free(host_ctx);
}

int main() {
    try {
        test_meta(false, false, false);
        test_meta(true, false, false);
        test_meta(false, true, false);
        test_meta(false, false, true);
        std::puts("META_BACKPORT_PASS cases=4 devices=3 exact_f32=1");
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "META_BACKPORT_FAIL %s\n", error.what());
        return 1;
    }
}