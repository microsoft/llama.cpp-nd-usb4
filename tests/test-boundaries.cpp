#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cpp.h"
#include "ggml-impl.h"
#include "ggml-rpc.h"

#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

static void check(bool ok, const char * message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

static ggml_backend_meta_split_state split(const ggml_tensor * tensor, void *) {
    if (std::strcmp(tensor->name, "weight1") == 0 || std::strcmp(tensor->name, "input1") == 0 ||
        std::strcmp(tensor->name, "weight2") == 0 || std::strcmp(tensor->name, "input2") == 0) {
        return {GGML_BACKEND_SPLIT_AXIS_0, {2, 2, 4}, {1}, 1};
    }
    return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
}

// Observe actual simple-backend graph submissions, not just matmuls in the input graph.
// The hook forwards unchanged and adds no synchronization between the two boundaries.
struct graph_stats {
    using compute_fn = ggml_status (*)(ggml_backend_t, ggml_cgraph *);
    static graph_stats * active;
    ggml_backend_t backend;
    compute_fn compute;
    size_t dispatches = 0;
    size_t subgraphs = 0;
    size_t boundaries = 0;
    size_t reduction_bytes = 0;
    size_t expected_bytes = 0;
    bool ordered = true;

    explicit graph_stats(ggml_backend_t local) : backend(local), compute(local->iface.graph_compute) {
        check(active == nullptr && compute != nullptr, "graph observer initialization");
        active = this;
        backend->iface.graph_compute = observe;
    }

    ~graph_stats() {
        backend->iface.graph_compute = compute;
        active = nullptr;
    }

    graph_stats(const graph_stats &) = delete;
    graph_stats & operator=(const graph_stats &) = delete;

    void reset(size_t bytes) {
        dispatches = subgraphs = boundaries = reduction_bytes = 0;
        expected_bytes = bytes;
        ordered = true;
    }

    static ggml_status observe(ggml_backend_t backend, ggml_cgraph * graph) {
        auto & stats = *active;
        const ggml_tensor * last = graph->n_nodes ? graph->nodes[graph->n_nodes - 1] : nullptr;
        if (last && last->op == GGML_OP_MUL_MAT &&
                (std::strcmp(last->name, "product1") == 0 || std::strcmp(last->name, "product2") == 0)) {
            const bool first = std::strcmp(last->name, "product1") == 0;
            stats.ordered = stats.ordered && stats.subgraphs == (first ? 0u : 1u) &&
                ggml_nbytes(last) == stats.expected_bytes && (last->flags & GGML_TENSOR_FLAG_COMPUTE);
            if (!first) {
                bool consumes_first = false;
                for (int i = 0; i < graph->n_nodes; ++i) {
                    const auto * node = graph->nodes[i];
                    consumes_first = consumes_first || (node->op == GGML_OP_ADD &&
                        std::strcmp(node->name, "biased_first") == 0 && node->src[0] &&
                        std::strcmp(node->src[0]->name, "product1") == 0);
                }
                stats.ordered = stats.ordered && consumes_first;
            }
            ++stats.boundaries;
            ++stats.subgraphs;
            stats.reduction_bytes += ggml_nbytes(last);
        } else if (last && last->op == GGML_OP_ADD && std::strcmp(last->name, "result") == 0) {
            stats.ordered = stats.ordered && stats.subgraphs == 2;
            ++stats.subgraphs;
        }
        ++stats.dispatches;
        return stats.compute(backend, graph);
    }
};

graph_stats * graph_stats::active = nullptr;

struct case_storage {
    ggml_backend_t backend;
    ggml_context_ptr weights;
    ggml_context_ptr compute;
    ggml_backend_buffer_ptr weight_buffer;
    ggml_gallocr_ptr allocator;

    explicit case_storage(ggml_backend_t backend) : backend(backend) {}

    ~case_storage() {
        // Also drain on a numerical/status exception before releasing compute storage.
        ggml_backend_synchronize(backend);
    }
};

static void exact_output(const ggml_tensor * tensor, std::vector<float> & actual, float expected,
                         size_t case_id, int pass, size_t & checked) {
    ggml_backend_tensor_get(tensor, actual.data(), 0, actual.size()*sizeof(float));
    for (size_t i = 0; i < actual.size(); ++i) {
        if (actual[i] != expected) {
            std::fprintf(stderr, "BOUNDARIES_MISMATCH case=%zu pass=%d tensor=%s index=%zu actual=%.9g expected=%.9g\n",
                case_id, pass, tensor->name, i, double(actual[i]), double(expected));
            throw std::runtime_error("exact f32 output mismatch");
        }
    }
    checked += actual.size();
}

static void run_case(ggml_backend_t backend, graph_stats & stats, size_t rows, bool cached, bool rounding,
                     size_t case_id, uint64_t & next_uid, size_t & checked) {
    const size_t bytes = rows*sizeof(float);
    const size_t checked_before = checked;
    std::printf("BOUNDARIES_BEGIN case=%zu rows=%zu bytes=%zu cached=%d rounding=%d\n",
        case_id, rows, bytes, int(cached), int(rounding));
    std::fflush(stdout);

    case_storage storage(backend);
    storage.weights.reset(ggml_init({1024*1024, nullptr, true}));
    storage.compute.reset(ggml_init({1024*1024, nullptr, true}));
    check(storage.weights && storage.compute, "tensor contexts");
    auto * w1 = ggml_new_tensor_2d(storage.weights.get(), GGML_TYPE_F32, 8, int64_t(rows));
    auto * x1 = ggml_new_tensor_2d(storage.weights.get(), GGML_TYPE_F32, 8, 1);
    auto * w2 = ggml_new_tensor_2d(storage.weights.get(), GGML_TYPE_F32, 8, int64_t(rows));
    auto * x2 = ggml_new_tensor_2d(storage.weights.get(), GGML_TYPE_F32, 8, 1);
    auto * bias = ggml_new_tensor_1d(storage.weights.get(), GGML_TYPE_F32, int64_t(rows));
    ggml_set_name(w1, "weight1");
    ggml_set_name(x1, "input1");
    ggml_set_name(w2, "weight2");
    ggml_set_name(x2, "input2");
    ggml_set_name(bias, "bias");
    const auto buft = ggml_backend_get_default_buffer_type(backend);
    storage.weight_buffer.reset(ggml_backend_alloc_ctx_tensors_from_buft(storage.weights.get(), buft));
    check(bool(storage.weight_buffer), "weight allocation");
    ggml_backend_buffer_set_usage(storage.weight_buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    std::vector<float> weights(8*rows), actual(rows), biases(rows, 3.0f);
    // Device order is RPC0, RPC1, Vulkan0; the baseline grouping is (0 + 2) + 1.
    // These rows distinguish that grouping from 0 + (2 + 1), and f32 from f64 addition.
    const float round1[8] = {1e8f, 0, 1, 0, -1e8f, 0, 0, 0};
    const float round2[8] = {1e8f, 0, -1e8f, 0, 1, 0, 0, 0};
    for (size_t i = 0; i < weights.size(); ++i) {
        weights[i] = rounding ? round1[i%8] : float(i%8 + 1);
    }
    ggml_backend_tensor_set(w1, weights.data(), 0, weights.size()*sizeof(float));
    for (size_t i = 0; i < weights.size(); ++i) {
        weights[i] = rounding ? round2[i%8] : float(8 - i%8);
    }
    ggml_backend_tensor_set(w2, weights.data(), 0, weights.size()*sizeof(float));
    ggml_backend_tensor_set(bias, biases.data(), 0, bytes);

    auto * ctx = storage.compute.get();
    auto * product1 = ggml_mul_mat(ctx, w1, x1);
    auto * first = ggml_add(ctx, product1, bias);
    auto * product2 = ggml_mul_mat(ctx, w2, x2);
    auto * result = ggml_add(ctx, first, product2);
    check(ggml_prec_set_acc(product1, GGML_PREC_F32), "first matmul precision");
    check(ggml_prec_set_acc(product2, GGML_PREC_F32), "second matmul precision");
    ggml_set_name(product1, "product1");
    ggml_set_name(first, "biased_first");
    ggml_set_name(product2, "product2");
    ggml_set_name(result, "result");
    ggml_set_output(first);
    ggml_set_output(result);
    auto * graph = ggml_new_graph_custom(ctx, 32, false);
    ggml_build_forward_expand(graph, first);
    ggml_build_forward_expand(graph, result);
    storage.allocator.reset(ggml_gallocr_new(buft));
    check(bool(storage.allocator), "graph allocator");
    check(ggml_gallocr_alloc_graph(storage.allocator.get(), graph), "compute allocation");
    check(ggml_backend_buffer_get_usage(product1->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
          ggml_backend_buffer_get_usage(product2->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE,
          "computed tensors must use gallocr storage");

    // UID 0 rebuilds Meta every pass; the RPC worker cache policy is independent.
    graph->uid = cached ? ++next_uid : 0;
    size_t observed_boundaries = 0;
    for (int pass = 1; pass <= 6; ++pass) {
        if (cached && pass == 4) {
            graph->uid = ++next_uid;
        }
        float input1[8], input2[8];
        for (size_t i = 0; i < 8; ++i) {
            input1[i] = float(pass);
            input2[i] = float(rounding ? pass : pass + 1);
        }
        ggml_backend_tensor_set(x1, input1, 0, sizeof(input1));
        ggml_backend_tensor_set(x2, input2, 0, sizeof(input2));
        stats.reset(bytes);
        check(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "Meta graph compute");
        check(stats.ordered && stats.subgraphs == 3 && stats.boundaries == 2 &&
              stats.reduction_bytes == 2*bytes, "two distinct reduction boundaries were not dispatched");
        observed_boundaries += stats.boundaries;
        std::printf("BOUNDARIES_GRAPH_STATS case=%zu pass=%d uid=%" PRIu64 " subgraphs=%zu boundaries=%zu reduction_bytes=%zu dispatches=%zu\n",
            case_id, pass, graph->uid, stats.subgraphs, stats.boundaries, stats.reduction_bytes, stats.dispatches);
        // No readback or synchronization is inserted between the two reductions.
        exact_output(first, actual, rounding ? float(pass) + 3.0f : 36.0f*pass + 3.0f, case_id, pass, checked);
        exact_output(result, actual, rounding ? float(pass) + 3.0f : 72.0f*pass + 39.0f, case_id, pass, checked);
    }
    std::printf("BOUNDARIES_CASE case=%zu rows=%zu bytes=%zu cached=%d rounding=%d passes=6 boundaries=%zu exact_floats=%zu passed=1\n",
        case_id, rows, bytes, int(cached), int(rounding), observed_boundaries, checked - checked_before);
    std::fflush(stdout);
}

int main(int argc, char ** argv) {
    try {
        check(argc == 3, "usage: test-boundaries <rpc-endpoint-0> <rpc-endpoint-1> (workers expose Vulkan0 as device 0)");
        check(std::strcmp(argv[1], argv[2]) != 0, "two distinct RPC endpoints required");
        check(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559, "IEEE f32 required");
        ggml_backend_load_all();
        const auto rpc0 = ggml_backend_rpc_add_server(argv[1]);
        const auto rpc1 = ggml_backend_rpc_add_server(argv[2]);
        const auto local = ggml_backend_dev_by_name("Vulkan0");
        check(rpc0 && rpc1 && local, "two RPC workers and local Vulkan0 required");
        check(ggml_backend_reg_dev_count(rpc0) > 0 && ggml_backend_reg_dev_count(rpc1) > 0, "RPC device 0 required");
        ggml_backend_dev_t devices[] = {ggml_backend_reg_dev_get(rpc0, 0), ggml_backend_reg_dev_get(rpc1, 0), local};
        const auto device = ggml_backend_meta_device(devices, 3, split, nullptr);
        check(device != nullptr, "Meta device");
        size_t checked = 0;
        size_t cases = 0;
        uint64_t next_uid = 1000;
        {
            ggml_backend_ptr backend(ggml_backend_dev_init(device, nullptr));
            check(bool(backend), "Meta backend");
            check(ggml_backend_meta_n_backends(backend.get()) == 3, "exactly three backends required");
            // Allocate once for ALL cases. Reverse destruction releases anchors before
            // Meta/backends and process-static ND teardown, including exception paths.
            ggml_backend_buffer_ptr anchors[2];
            for (size_t i = 0; i < 2; ++i) {
                const auto simple = ggml_backend_meta_simple_backend(backend.get(), i);
                check(simple != nullptr, "RPC simple backend");
                anchors[i].reset(ggml_backend_alloc_buffer(simple, 4096));
                check(bool(anchors[i]), "4096-byte RPC connection anchor");
            }
            const auto simple_local = ggml_backend_meta_simple_backend(backend.get(), 2);
            check(simple_local != nullptr, "local simple backend");
            graph_stats stats(simple_local);
            std::puts("BOUNDARIES_SETUP backends=3 rpc_anchors=2 anchor_bytes=4096");
            const size_t shapes[] = {4096, 16384, 262144, 524288, 1048576, 1048577, 4096};
            for (size_t rows : shapes) {
                for (bool cached : {false, true}) {
                    run_case(backend.get(), stats, rows, cached, false, ++cases, next_uid, checked);
                }
            }
            for (bool cached : {false, true}) {
                run_case(backend.get(), stats, 4, cached, true, ++cases, next_uid, checked);
            }
            ggml_backend_synchronize(backend.get());
        }
        std::printf("BOUNDARIES_ALL_PASS exact_floats=%zu cases=%zu\n", checked, cases);
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "BOUNDARIES_FAIL %s\n", error.what());
        return 1;
    }
}