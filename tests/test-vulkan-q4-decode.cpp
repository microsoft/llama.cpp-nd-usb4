#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cpp.h"
#include "ggml-impl.h"
#include "ggml-rpc.h"
#include "gguf.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

struct plan_fixture {
    ggml_backend_t backend;
    ggml_context_ptr context;
    ggml_backend_buffer_ptr buffer;
    ggml_cgraph * graph;
    ggml_tensor * input;
    ggml_tensor * ids;
    ggml_tensor * route;
    ggml_tensor * up;
    ggml_tensor * output;

    plan_fixture(ggml_backend_t backend, int width, int hidden, int selected, ggml_type down_type = GGML_TYPE_Q6_K) : backend(backend) {
        context.reset(ggml_init({64 * ggml_tensor_overhead() + ggml_graph_overhead_custom(128, false), nullptr, true}));
        if (!context) {
            throw std::runtime_error("context allocation failed");
        }
        input = ggml_new_tensor_3d(context.get(), GGML_TYPE_F32, width, 1, 1);
        ids = ggml_new_tensor_2d(context.get(), GGML_TYPE_I32, selected, 1);
        route = ggml_new_tensor_3d(context.get(), GGML_TYPE_F32, 1, selected, 1);
        auto * norm_weight = ggml_new_tensor_1d(context.get(), GGML_TYPE_F32, width);
        const char * pair_option = std::getenv("GGML_VK_Q4_PAIR_FIXTURE");
        const bool paired = pair_option && strcmp(pair_option, "1") == 0;
        auto * gate_weight = paired ? nullptr : ggml_new_tensor_3d(context.get(), GGML_TYPE_Q4_K, width, hidden, 8);
        auto * up_weight = paired ? nullptr : ggml_new_tensor_3d(context.get(), GGML_TYPE_Q4_K, width, hidden, 8);
        auto * pair_weight = paired ? ggml_new_tensor_3d(context.get(), GGML_TYPE_Q4_K, width, 2 * hidden, 8) : nullptr;
        auto * down_weight = ggml_new_tensor_3d(context.get(), down_type, hidden, width, 8);
        auto * normalized = ggml_mul(context.get(), ggml_rms_norm(context.get(), input, 1e-5f), norm_weight);
        ggml_tensor * gate;
        if (paired) {
            auto * pair = ggml_mul_mat_id(context.get(), pair_weight, normalized, ids);
            gate = ggml_view_3d(context.get(), pair, hidden, selected, 1, pair->nb[1], pair->nb[2], 0);
            up = ggml_view_3d(context.get(), pair, hidden, selected, 1, pair->nb[1], pair->nb[2], hidden * sizeof(float));
        } else {
            up = ggml_mul_mat_id(context.get(), up_weight, normalized, ids);
            gate = ggml_mul_mat_id(context.get(), gate_weight, normalized, ids);
        }
        auto * active = ggml_swiglu_split(context.get(), gate, up);
        auto * down = ggml_mul_mat_id(context.get(), down_weight, active, ids);
        auto * weighted = ggml_mul(context.get(), down, route);
        graph = ggml_new_graph_custom(context.get(), 128, false);
        ggml_build_forward_expand(graph, weighted);
        std::vector<ggml_tensor *> slots;
        for (int slot = 0; slot < selected; slot++) {
            slots.push_back(ggml_view_2d(context.get(), weighted, width, 1, weighted->nb[2], slot * weighted->nb[1]));
            ggml_build_forward_expand(graph, slots.back());
        }
        output = slots[0];
        for (int slot = 1; slot < selected; slot++) {
            output = ggml_add(context.get(), output, slots[slot]);
            ggml_build_forward_expand(graph, output);
        }
        output = ggml_scale(context.get(), output, 0.75f);
        ggml_set_output(output);
        ggml_build_forward_expand(graph, output);
        buffer.reset(ggml_backend_alloc_ctx_tensors(context.get(), backend));
        if (!buffer) {
            throw std::runtime_error("buffer allocation failed");
        }
        std::vector<float> norm(width, 0.5f);
        ggml_backend_tensor_set(norm_weight, norm.data(), 0, ggml_nbytes(norm_weight));
        auto quantize = [](ggml_type type, int columns, int rows, int seed) {
            std::vector<float> values(int64_t(columns) * rows * 8);
            for (size_t element = 0; element < values.size(); element++) {
                values[element] = float(int((element * 17 + seed * 11) % 127) - 63) / 1024.0f;
            }
            std::vector<uint8_t> quantized(ggml_row_size(type, columns) * rows * 8);
            if (ggml_quantize_chunk(type, values.data(), quantized.data(), 0, int64_t(rows) * 8, columns, nullptr) != quantized.size()) {
                throw std::runtime_error("quantization size mismatch");
            }
            return quantized;
        };
        const auto gate_bytes = quantize(GGML_TYPE_Q4_K, width, hidden, 0);
        const auto up_bytes = quantize(GGML_TYPE_Q4_K, width, hidden, 1);
        const auto down_bytes = quantize(down_type, hidden, width, 2);
        if (paired) {
            const size_t expert_bytes = gate_bytes.size() / 8;
            std::vector<uint8_t> packed(2 * gate_bytes.size());
            for (size_t expert = 0; expert < 8; expert++) {
                memcpy(packed.data() + expert * 2 * expert_bytes, gate_bytes.data() + expert * expert_bytes, expert_bytes);
                memcpy(packed.data() + (expert * 2 + 1) * expert_bytes, up_bytes.data() + expert * expert_bytes, expert_bytes);
            }
            ggml_backend_tensor_set(pair_weight, packed.data(), 0, packed.size());
        } else {
            ggml_backend_tensor_set(gate_weight, gate_bytes.data(), 0, gate_bytes.size());
            ggml_backend_tensor_set(up_weight, up_bytes.data(), 0, up_bytes.size());
        }
        ggml_backend_tensor_set(down_weight, down_bytes.data(), 0, down_bytes.size());
        set(0);
    }

    void set(int request) {
        std::vector<float> activation(ggml_nelements(input));
        for (size_t element = 0; element < activation.size(); element++) {
            activation[element] = float(int((element * 11 + request * 7) % 29) - 14) / 32.0f;
        }
        std::vector<int32_t> selection(ggml_nelements(ids));
        std::vector<float> routing(ggml_nelements(route));
        for (size_t slot = 0; slot < selection.size(); slot++) {
            selection[slot] = int32_t((slot + request) % 8);
            routing[slot] = float(slot + 1) / 36.0f;
        }
        ggml_backend_tensor_set(input, activation.data(), 0, ggml_nbytes(input));
        ggml_backend_tensor_set(ids, selection.data(), 0, ggml_nbytes(ids));
        ggml_backend_tensor_set(route, routing.data(), 0, ggml_nbytes(route));
    }

    void submit() {
        if (ggml_backend_graph_compute_async(backend, graph) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("graph submission failed");
        }
    }

    std::vector<float> read() {
        ggml_backend_synchronize(backend);
        std::vector<float> values(ggml_nelements(output));
        ggml_backend_tensor_get(output, values.data(), 0, ggml_nbytes(output));
        for (float value : values) {
            if (!std::isfinite(value)) {
                throw std::runtime_error("nonfinite output");
            }
        }
        return values;
    }
};

static void capture(plan_fixture & fixture, std::vector<float> & output) {
    fixture.submit();
    const auto values = fixture.read();
    output.insert(output.end(), values.begin(), values.end());
}

static void measure(ggml_backend_t backend, int hidden, ggml_type down_type, std::vector<float> & output) {
    plan_fixture fixture(backend, 4096, hidden, 8, down_type);
    for (int warmup = 0; warmup < 8; warmup++) {
        fixture.submit();
        ggml_backend_synchronize(backend);
    }
    const auto expected = fixture.read();
    std::vector<double> submit_times, total_times;
    for (int repeat = 0; repeat < 101; repeat++) {
        const auto start = std::chrono::steady_clock::now();
        fixture.submit();
        const auto submitted = std::chrono::steady_clock::now();
        ggml_backend_synchronize(backend);
        const auto end = std::chrono::steady_clock::now();
        submit_times.push_back(std::chrono::duration<double, std::micro>(submitted - start).count());
        total_times.push_back(std::chrono::duration<double, std::micro>(end - start).count());
    }
    if (fixture.read() != expected) {
        throw std::runtime_error("timing graph output changed during replay");
    }
    output.insert(output.end(), expected.begin(), expected.end());
    std::sort(submit_times.begin(), submit_times.end());
    std::sort(total_times.begin(), total_times.end());
        printf("PLAN_BENCH down=%s hidden=%d samples=101 submit_median_us=%.3f total_median_us=%.3f total_p10_us=%.3f total_p90_us=%.3f\n",
            ggml_type_name(down_type), hidden, submit_times[50], total_times[50], total_times[10], total_times[90]);
}

static ggml_backend_meta_split_state pair_split(const ggml_tensor * tensor, void *) {
    if (!strcmp(tensor->name, "pair_weight") || !strcmp(tensor->name, "gate_weight") || !strcmp(tensor->name, "up_weight")) {
        const int halves = !strcmp(tensor->name, "pair_weight") ? 2 : 1;
        const int64_t slice = tensor->ne[1] / halves / 3;
        return {GGML_BACKEND_SPLIT_AXIS_1, {slice, slice, slice}, {uint32_t(halves)}, 1};
    }
    if (!strcmp(tensor->name, "down_weight")) {
        const int64_t slice = tensor->ne[0] / 3;
        return {GGML_BACKEND_SPLIT_AXIS_0, {slice, slice, slice}, {1}, 1};
    }
    return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
}

static std::vector<float> pair_meta_case(ggml_backend_t backend, int width, int hidden, int experts,
                                       int tokens, ggml_type down_type, bool paired) {
    ggml_context_ptr weights(ggml_init({16 * ggml_tensor_overhead(), nullptr, true}));
    ggml_context_ptr context(ggml_init({64 * ggml_tensor_overhead() + ggml_graph_overhead_custom(128, false), nullptr, true}));
    if (!weights || !context) {
        throw std::runtime_error("Meta context allocation failed");
    }
    auto * input = ggml_new_tensor_3d(weights.get(), GGML_TYPE_F32, width, 1, tokens);
    auto * ids = ggml_new_tensor_2d(weights.get(), GGML_TYPE_I32, 8, tokens);
    auto * route = ggml_new_tensor_3d(weights.get(), GGML_TYPE_F32, 1, 8, tokens);
    auto * norm = ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, width);
    auto * gate_weight = ggml_new_tensor_3d(weights.get(), GGML_TYPE_Q4_K, width, paired ? 2 * hidden : hidden, experts);
    auto * up_weight = paired ? nullptr : ggml_new_tensor_3d(weights.get(), GGML_TYPE_Q4_K, width, hidden, experts);
    auto * down_weight = ggml_new_tensor_3d(weights.get(), down_type, hidden, width, experts);
    ggml_set_name(gate_weight, paired ? "pair_weight" : "gate_weight");
    if (up_weight) {
        ggml_set_name(up_weight, "up_weight");
    }
    ggml_set_name(down_weight, "down_weight");
    const auto buft = ggml_backend_get_default_buffer_type(backend);
    ggml_backend_buffer_ptr weight_buffer(ggml_backend_alloc_ctx_tensors_from_buft(weights.get(), buft));
    if (!weight_buffer) {
        throw std::runtime_error("Meta weight allocation failed");
    }
    ggml_backend_buffer_set_usage(weight_buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    auto quantize = [experts](ggml_type type, int columns, int rows, int seed) {
        std::vector<float> values(int64_t(columns) * rows * experts);
        for (size_t element = 0; element < values.size(); ++element) {
            values[element] = float(int((element * 17 + seed * 11) % 127) - 63) / 1024.0f;
        }
        std::vector<uint8_t> bytes(ggml_row_size(type, columns) * rows * experts);
        if (ggml_quantize_chunk(type, values.data(), bytes.data(), 0, int64_t(rows) * experts, columns, nullptr) != bytes.size()) {
            throw std::runtime_error("Meta quantization size mismatch");
        }
        return bytes;
    };
    const auto gate_bytes = quantize(GGML_TYPE_Q4_K, width, hidden, 0);
    const auto up_bytes = quantize(GGML_TYPE_Q4_K, width, hidden, 1);
    const auto down_bytes = quantize(down_type, hidden, width, 2);
    if (paired) {
        const size_t expert_bytes = gate_bytes.size() / experts;
        std::vector<uint8_t> packed(2 * expert_bytes), readback(packed.size());
        for (int expert = 0; expert < experts; ++expert) {
            memcpy(packed.data(), gate_bytes.data() + expert * expert_bytes, expert_bytes);
            memcpy(packed.data() + expert_bytes, up_bytes.data() + expert * expert_bytes, expert_bytes);
            ggml_backend_tensor_set(gate_weight, packed.data(), expert * packed.size(), packed.size());
            ggml_backend_tensor_get(gate_weight, readback.data(), expert * readback.size(), readback.size());
            if (packed != readback) {
                throw std::runtime_error("Meta packed expert byte readback differs");
            }
        }
    } else {
        ggml_backend_tensor_set(gate_weight, gate_bytes.data(), 0, gate_bytes.size());
        ggml_backend_tensor_set(up_weight, up_bytes.data(), 0, up_bytes.size());
    }
    ggml_backend_tensor_set(down_weight, down_bytes.data(), 0, down_bytes.size());
    const std::vector<float> norm_values(width, 0.5f);
    ggml_backend_tensor_set(norm, norm_values.data(), 0, ggml_nbytes(norm));
    auto * normalized = ggml_mul(context.get(), ggml_rms_norm(context.get(), input, 1e-5f), norm);
    auto * gate = ggml_mul_mat_id(context.get(), gate_weight, normalized, ids);
    ggml_tensor * up;
    if (paired) {
        up = ggml_view_3d(context.get(), gate, hidden, 8, tokens, gate->nb[1], gate->nb[2], hidden * sizeof(float));
        gate = ggml_view_3d(context.get(), gate, hidden, 8, tokens, gate->nb[1], gate->nb[2], 0);
    } else {
        up = ggml_mul_mat_id(context.get(), up_weight, normalized, ids);
    }
    auto * active = ggml_swiglu_split(context.get(), gate, up);
    auto * down = ggml_mul_mat_id(context.get(), down_weight, active, ids);
    auto * weighted = ggml_mul(context.get(), down, route);
    auto * graph = ggml_new_graph_custom(context.get(), 128, false);
    ggml_build_forward_expand(graph, weighted);
    ggml_tensor * output = nullptr;
    for (int slot = 0; slot < 8; ++slot) {
        auto * view = ggml_view_2d(context.get(), weighted, width, tokens, weighted->nb[2], slot * weighted->nb[1]);
        ggml_build_forward_expand(graph, view);
        output = output ? ggml_add(context.get(), output, view) : view;
        ggml_build_forward_expand(graph, output);
    }
    output = ggml_scale(context.get(), output, 0.75f);
    ggml_set_output(output);
    ggml_build_forward_expand(graph, output);
    ggml_gallocr_ptr allocator(ggml_gallocr_new(buft));
    if (!ggml_gallocr_alloc_graph(allocator.get(), graph)) {
        throw std::runtime_error("Meta graph allocation failed");
    }
    std::vector<float> result, activation(ggml_nelements(input)), routing(ggml_nelements(route)), actual(ggml_nelements(output));
    std::vector<int32_t> selected(ggml_nelements(ids));
    for (const int request : {0, 1, 127, 255}) {
        for (size_t element = 0; element < activation.size(); ++element) {
            activation[element] = float(int((element * 11 + request * 7) % 29) - 14) / 32.0f;
        }
        for (size_t slot = 0; slot < selected.size(); ++slot) {
            selected[slot] = int32_t((slot + request) % experts);
            routing[slot] = float(slot % 8 + 1) / 36.0f;
        }
        ggml_backend_tensor_set(input, activation.data(), 0, ggml_nbytes(input));
        ggml_backend_tensor_set(ids, selected.data(), 0, ggml_nbytes(ids));
        ggml_backend_tensor_set(route, routing.data(), 0, ggml_nbytes(route));
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("Meta paired graph execution failed");
        }
        ggml_backend_tensor_get(output, actual.data(), 0, ggml_nbytes(output));
        for (const float value : actual) {
            if (!std::isfinite(value)) {
                throw std::runtime_error("Meta nonfinite output");
            }
        }
        result.insert(result.end(), actual.begin(), actual.end());
    }
    return result;
}

static void test_pair_meta(ggml_backend_t backend, std::vector<float> & output) {
    double max_abs = 0;
    for (const int width : {256, 4096}) {
        const int hidden = width == 256 ? 768 : 1536;
        const int experts = width == 256 ? 128 : 8;
        for (const int tokens : {1, 4, 256}) {
            for (const ggml_type down_type : {GGML_TYPE_Q4_K, GGML_TYPE_Q6_K}) {
                std::printf("PAIR_META_BEGIN width=%d hidden=%d experts=%d tokens=%d down=%s\n", width, hidden, experts, tokens, ggml_type_name(down_type));
                std::fflush(stdout);
                const auto reference = pair_meta_case(backend, width, hidden, experts, tokens, down_type, false);
                const auto actual = pair_meta_case(backend, width, hidden, experts, tokens, down_type, true);
                if (actual.size() != reference.size()) {
                    throw std::runtime_error("Meta output size differs");
                }
                for (size_t element = 0; element < actual.size(); ++element) {
                    const double error = std::abs(double(actual[element]) - reference[element]);
                    max_abs = std::max(max_abs, error);
                    if (error > 2e-5 + 2e-5 * std::abs(double(reference[element]))) {
                        std::fprintf(stderr, "PAIR_META_MISMATCH element=%zu actual=%.9g reference=%.9g\n", element, double(actual[element]), double(reference[element]));
                        throw std::runtime_error("paired Meta output exceeds predeclared 2e-5 absolute plus relative tolerance");
                    }
                }
                output.insert(output.end(), actual.begin(), actual.end());
            }
        }
    }
    std::printf("PAIR_META_PASS cases=12 devices=3 values=%zu max_abs=%.9g byte_readback=exact\n", output.size(), max_abs);
}

static void test_address_cases(ggml_backend_t backend, std::vector<float> & output) {
    struct shape { int columns; int rows; ggml_type type; };
    const shape shapes[] = {{4096, 512, GGML_TYPE_Q4_K}, {512, 4096, GGML_TYPE_Q4_K}, {512, 4096, GGML_TYPE_Q6_K}};
    size_t cases = 0;
    for (const auto & dimensions : shapes) {
        ggml_context_ptr weights(ggml_init({ggml_tensor_overhead(), nullptr, true}));
        auto * weight = ggml_new_tensor_3d(weights.get(), dimensions.type, dimensions.columns, dimensions.rows, 128);
        ggml_backend_buffer_ptr weight_buffer(ggml_backend_alloc_ctx_tensors(weights.get(), backend));
        if (!weight_buffer) throw std::runtime_error("address weight allocation failed");
        {
            std::vector<float> values(ggml_nelements(weight));
            for (size_t element = 0; element < values.size(); ++element) {
                values[element] = float(int((element * 17 + 11) % 127) - 63) / 1024.0f;
            }
            std::vector<uint8_t> bytes(ggml_nbytes(weight));
            if (ggml_quantize_chunk(dimensions.type, values.data(), bytes.data(), 0, int64_t(dimensions.rows) * 128, dimensions.columns, nullptr) != bytes.size()) {
                throw std::runtime_error("address quantization mismatch");
            }
            ggml_backend_tensor_set(weight, bytes.data(), 0, bytes.size());
        }
        for (const int input_rows : {1, 2, 4, 8, 3, 6}) {
            const int selected = input_rows == 3 || input_rows == 6 ? 6 : 8;
            for (const int tokens : {1, 2, 9}) {
                ggml_context_ptr context(ggml_init({16 * ggml_tensor_overhead() + ggml_graph_overhead_custom(32, false), nullptr, true}));
                auto * input = ggml_new_tensor_3d(context.get(), GGML_TYPE_F32, dimensions.columns, input_rows, tokens);
                const int id_rows = input_rows == 2 ? selected + 3 : selected;
                auto * id_storage = ggml_new_tensor_2d(context.get(), GGML_TYPE_I32, id_rows, tokens);
                auto * ids = ggml_view_2d(context.get(), id_storage, selected, tokens, id_storage->nb[1], 0);
                auto * result = ggml_mul_mat_id(context.get(), weight, input, ids);
                ggml_set_output(result);
                auto * graph = ggml_new_graph_custom(context.get(), 32, false);
                ggml_build_forward_expand(graph, result);
                ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(context.get(), backend));
                if (!buffer) throw std::runtime_error("address graph allocation failed");
                std::vector<float> activation(ggml_nelements(input)), actual(ggml_nelements(result));
                std::vector<int32_t> selection(ggml_nelements(id_storage));
                for (const int request : {0, 1, 127}) {
                    for (size_t element = 0; element < activation.size(); ++element) {
                        activation[element] = float(int((element * 11 + request * 7) % 29) - 14) / 32.0f;
                    }
                    for (size_t slot = 0; slot < selection.size(); ++slot) {
                        selection[slot] = int32_t((slot * 13 + request * 47) % 128);
                    }
                    ggml_backend_tensor_set(input, activation.data(), 0, ggml_nbytes(input));
                    ggml_backend_tensor_set(id_storage, selection.data(), 0, ggml_nbytes(id_storage));
                    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
                        throw std::runtime_error("address graph execution failed");
                    }
                    ggml_backend_tensor_get(result, actual.data(), 0, ggml_nbytes(result));
                    for (const float value : actual) {
                        if (!std::isfinite(value)) throw std::runtime_error("address nonfinite output");
                    }
                    output.insert(output.end(), actual.begin(), actual.end());
                }
                ++cases;
                std::printf("ADDRESS_CASE type=%s K=%d M=%d input_rows=%d selected=%d tokens=%d strided_ids=%d\n",
                        ggml_type_name(dimensions.type), dimensions.columns, dimensions.rows, input_rows, selected, tokens, int(id_rows != selected));
                std::fflush(stdout);
            }
        }
    }
    std::printf("ADDRESS_CASES_PASS cases=%zu values=%zu experts=128 requests_per_case=3\n", cases, output.size());
}

static std::vector<float> attention_case(ggml_backend_t backend, bool meta, int tokens, int history) {
    ggml_context_ptr inputs(ggml_init({8 * ggml_tensor_overhead(), nullptr, true}));
    ggml_context_ptr context(ggml_init({16 * ggml_tensor_overhead() + ggml_graph_overhead_custom(32, false), nullptr, true}));
    auto * query = ggml_new_tensor_4d(inputs.get(), GGML_TYPE_F32, 128, tokens, 64, 1);
    auto * key = ggml_new_tensor_4d(inputs.get(), GGML_TYPE_F16, 128, history, 4, 1);
    auto * value = ggml_new_tensor_4d(inputs.get(), GGML_TYPE_F16, 128, history, 4, 1);
    auto * mask = ggml_new_tensor_2d(inputs.get(), GGML_TYPE_F16, history, 256);
    const auto buft = ggml_backend_get_default_buffer_type(backend);
    ggml_backend_buffer_ptr input_buffer(meta ? ggml_backend_alloc_ctx_tensors_from_buft(inputs.get(), buft) :
                                               ggml_backend_alloc_ctx_tensors(inputs.get(), backend));
    if (!input_buffer) throw std::runtime_error("attention input allocation failed");
    ggml_backend_buffer_set_usage(input_buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    auto * result = ggml_flash_attn_ext(context.get(), query, key, value, mask, 1.0f / std::sqrt(128.0f), 0.0f, 0.0f);
    if (!ggml_prec_set_acc(result, GGML_PREC_F32)) throw std::runtime_error("attention precision setup failed");
    ggml_set_output(result);
    auto * graph = ggml_new_graph_custom(context.get(), 32, false);
    ggml_build_forward_expand(graph, result);
    ggml_gallocr_ptr allocator(ggml_gallocr_new(buft));
    if (!ggml_gallocr_alloc_graph(allocator.get(), graph)) throw std::runtime_error("attention graph allocation failed");
    std::vector<float> output;
    for (int request = 0; request < 3; ++request) {
        for (auto * input : {query, key, value, mask}) {
            std::vector<float> values(ggml_nelements(input));
            for (size_t element = 0; element < values.size(); ++element) {
                values[element] = float(int((element * 17 + request * 13 + (input == value ? 29 : 0)) % 127) - 63) / 128.0f;
                if (input == mask) {
                    values[element] = int(element % history) <= history - tokens + int(element / history) ? 0.0f : -INFINITY;
                }
            }
            if (input->type == GGML_TYPE_F16) {
                std::vector<ggml_fp16_t> half(values.size());
                ggml_fp32_to_fp16_row(values.data(), half.data(), values.size());
                ggml_backend_tensor_set(input, half.data(), 0, ggml_nbytes(input));
            } else {
                ggml_backend_tensor_set(input, values.data(), 0, ggml_nbytes(input));
            }
        }
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) throw std::runtime_error("attention execution failed");
        std::vector<float> actual(ggml_nelements(result));
        ggml_backend_tensor_get(result, actual.data(), 0, ggml_nbytes(result));
        output.insert(output.end(), actual.begin(), actual.end());
    }
    return output;
}

static ggml_backend_meta_split_state attention_split(const ggml_tensor * tensor, void * userdata) {
    if (!*static_cast<const bool *>(userdata)) {
        if (!strcmp(tensor->name, "query_weight")) return {GGML_BACKEND_SPLIT_AXIS_1, {2048, 2048, 4096}, {1}, 1};
        if (!strcmp(tensor->name, "key_weight") || !strcmp(tensor->name, "value_weight")) {
            return {GGML_BACKEND_SPLIT_AXIS_1, {128, 128, 256}, {1}, 1};
        }
        if (!strcmp(tensor->name, "output_weight")) return {GGML_BACKEND_SPLIT_AXIS_0, {2048, 2048, 4096}, {1}, 1};
        if (!strcmp(tensor->name, "key_cache") || !strcmp(tensor->name, "value_cache")) {
            return {GGML_BACKEND_SPLIT_AXIS_0, {128, 128, 256}, {1}, 1};
        }
    }
    return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
}

struct attention_projection_fixture {
    ggml_backend_t backend;
    ggml_context_ptr weights;
    ggml_context_ptr context;
    ggml_backend_buffer_ptr buffer;
    ggml_gallocr_ptr allocator;
    ggml_cgraph * graph;
    ggml_tensor * output;

    attention_projection_fixture(ggml_backend_t backend, int heads, ggml_type value_type, int seed, bool meta = false, int slice = -1) : backend(backend) {
        const int width = 4096;
        const int head_width = 128;
        const int kv_heads = heads / 16;
        const int history = 1792;
        weights.reset(ggml_init({24 * ggml_tensor_overhead(), nullptr, true}));
        context.reset(ggml_init({128 * ggml_tensor_overhead() + ggml_graph_overhead_custom(128, false), nullptr, true}));
        auto * input = ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, width, 1);
        auto * norm = ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, width);
        auto * head_norm = ggml_new_tensor_1d(weights.get(), GGML_TYPE_F32, head_width);
        auto * query_weight = ggml_new_tensor_2d(weights.get(), GGML_TYPE_Q4_K, width, head_width * heads);
        auto * key_weight = ggml_new_tensor_2d(weights.get(), GGML_TYPE_Q4_K, width, head_width * kv_heads);
        auto * value_weight = ggml_new_tensor_2d(weights.get(), value_type, width, head_width * kv_heads);
        auto * output_weight = ggml_new_tensor_2d(weights.get(), GGML_TYPE_Q4_K, head_width * heads, width);
        auto * key_cache = ggml_new_tensor_2d(weights.get(), GGML_TYPE_F16, head_width * kv_heads, history);
        auto * value_cache = ggml_new_tensor_2d(weights.get(), GGML_TYPE_F16, head_width * kv_heads, history);
        auto * position = ggml_new_tensor_1d(weights.get(), GGML_TYPE_I32, 1);
        auto * row = ggml_new_tensor_1d(weights.get(), GGML_TYPE_I64, 1);
        ggml_set_name(query_weight, "query_weight");
        ggml_set_name(key_weight, "key_weight");
        ggml_set_name(value_weight, "value_weight");
        ggml_set_name(output_weight, "output_weight");
        ggml_set_name(key_cache, "key_cache");
        ggml_set_name(value_cache, "value_cache");
        buffer.reset(meta ? ggml_backend_alloc_ctx_tensors_from_buft(weights.get(), ggml_backend_get_default_buffer_type(backend)) :
                    ggml_backend_alloc_ctx_tensors(weights.get(), backend));
        if (!buffer) throw std::runtime_error("attention projection weight allocation failed");
        ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (auto * tensor : {input, norm, head_norm, query_weight, key_weight, value_weight, output_weight, key_cache, value_cache}) {
            std::vector<float> values(ggml_nelements(tensor));
            for (size_t element = 0; element < values.size(); ++element) {
                size_t source_element = element;
                if (slice >= 0) {
                    const size_t query_offset = size_t(slice) * 2048;
                    const size_t kv_offset = size_t(slice) * 128;
                    if (tensor == query_weight) source_element += query_offset * width;
                    if (tensor == key_weight || tensor == value_weight) source_element += kv_offset * width;
                    if (tensor == output_weight) source_element = element / tensor->ne[0] * 8192 + element % tensor->ne[0] + query_offset;
                    if (tensor == key_cache || tensor == value_cache) source_element = element / tensor->ne[0] * 512 + element % tensor->ne[0] + kv_offset;
                }
                values[element] = tensor == norm || tensor == head_norm ? 1.0f :
                    float(int((source_element * 17 + seed * 31) % 127) - 63) / 1024.0f;
            }
            if (ggml_is_quantized(tensor->type)) {
                std::vector<uint8_t> bytes(ggml_nbytes(tensor));
                if (ggml_quantize_chunk(tensor->type, values.data(), bytes.data(), 0, ggml_nrows(tensor), tensor->ne[0], nullptr) != bytes.size()) {
                    throw std::runtime_error("attention projection quantization mismatch");
                }
                ggml_backend_tensor_set(tensor, bytes.data(), 0, bytes.size());
            } else if (tensor->type == GGML_TYPE_F16) {
                std::vector<ggml_fp16_t> half(values.size());
                ggml_fp32_to_fp16_row(values.data(), half.data(), values.size());
                ggml_backend_tensor_set(tensor, half.data(), 0, ggml_nbytes(tensor));
            } else {
                ggml_backend_tensor_set(tensor, values.data(), 0, ggml_nbytes(tensor));
            }
        }
        const int32_t position_value = history - 1;
        const int64_t row_value = history - 1;
        ggml_backend_tensor_set(position, &position_value, 0, sizeof(position_value));
        ggml_backend_tensor_set(row, &row_value, 0, sizeof(row_value));
        auto * normalized = ggml_mul(context.get(), ggml_rms_norm(context.get(), input, 1e-6f), norm);
        auto project = [&](ggml_tensor * weight, int count) {
            auto * projected = ggml_reshape_3d(context.get(), ggml_mul_mat(context.get(), weight, normalized), head_width, count, 1);
            projected = ggml_mul(context.get(), ggml_rms_norm(context.get(), projected, 1e-6f), head_norm);
            return ggml_rope_ext(context.get(), projected, position, nullptr, head_width, GGML_ROPE_TYPE_NEOX,
                                 262144, 1000000.0f, 1.0f, 0.0f, 1.0f, 32.0f, 1.0f);
        };
        auto * query = project(query_weight, heads);
        auto * key = project(key_weight, kv_heads);
        auto * value = ggml_mul_mat(context.get(), value_weight, normalized);
        auto * key_updated = ggml_set_rows(context.get(), key_cache, ggml_reshape_2d(context.get(), key, head_width * kv_heads, 1), row);
        auto * value_updated = ggml_set_rows(context.get(), value_cache, value, row);
        auto * key_view = ggml_permute(context.get(), ggml_reshape_3d(context.get(), key_updated, head_width, kv_heads, history), 0, 2, 1, 3);
        auto * value_view = ggml_permute(context.get(), ggml_reshape_3d(context.get(), value_updated, head_width, kv_heads, history), 0, 2, 1, 3);
        auto * attended = ggml_flash_attn_ext(context.get(), ggml_permute(context.get(), query, 0, 2, 1, 3),
                                             key_view, value_view, nullptr, 1.0f / std::sqrt(float(head_width)), 0.0f, 0.0f);
        if (!ggml_prec_set_acc(attended, GGML_PREC_F32)) throw std::runtime_error("attention precision setup failed");
        output = ggml_mul_mat(context.get(), output_weight, ggml_reshape_2d(context.get(), attended, head_width * heads, 1));
        if (slice < 0) output = ggml_add(context.get(), output, input);
        ggml_set_output(output);
        graph = ggml_new_graph_custom(context.get(), 128, false);
        ggml_build_forward_expand(graph, output);
        allocator.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)));
        if (!ggml_gallocr_alloc_graph(allocator.get(), graph)) throw std::runtime_error("attention projection graph allocation failed");
    }

    void compute() {
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) throw std::runtime_error("attention projection execution failed");
    }

    std::vector<float> read() {
        std::vector<float> values(ggml_nelements(output));
        ggml_backend_tensor_get(output, values.data(), 0, ggml_nbytes(output));
        for (const float value : values) if (!std::isfinite(value)) throw std::runtime_error("nonfinite attention projection");
        return values;
    }
};

static void measure_attention(ggml_backend_t backend, std::vector<float> & output) {
    for (const ggml_type value_type : {GGML_TYPE_Q4_K, GGML_TYPE_Q6_K}) {
        for (const int heads : {32, 64, 64, 32}) {
            std::vector<std::unique_ptr<attention_projection_fixture>> layers;
            std::vector<std::vector<float>> expected;
            for (int layer = 0; layer < 3; ++layer) {
                layers.emplace_back(new attention_projection_fixture(backend, heads, value_type, layer + 1));
                layers.back()->compute();
                expected.push_back(layers.back()->read());
            }
            std::vector<double> times;
            for (int repeat = 0; repeat < 117; ++repeat) {
                const auto start = std::chrono::steady_clock::now();
                for (auto & layer : layers) layer->compute();
                const auto end = std::chrono::steady_clock::now();
                if (repeat >= 16) times.push_back(std::chrono::duration<double, std::micro>(end - start).count() / layers.size());
            }
            for (size_t layer = 0; layer < layers.size(); ++layer) {
                if (layers[layer]->read() != expected[layer]) throw std::runtime_error("rotating attention output changed");
                output.insert(output.end(), expected[layer].begin(), expected[layer].end());
            }
            std::sort(times.begin(), times.end());
            std::printf("ATTENTION_COST heads=%d kv_heads=%d history=1792 value=%s layers=3 samples=101 median_us=%.3f p10_us=%.3f p90_us=%.3f finite_replay=exact\n",
                        heads, heads / 16, ggml_type_name(value_type), times[50], times[10], times[90]);
            std::fflush(stdout);
        }
    }
}

static void measure_attention_boundary(ggml_backend_t backend, bool mirrored, std::vector<float> & output) {
    ggml_backend_ptr reference(ggml_backend_dev_init(ggml_backend_dev_by_name("Vulkan0"), nullptr));
    if (!reference) throw std::runtime_error("attention boundary reference unavailable");
    for (const ggml_type value_type : {GGML_TYPE_Q4_K, GGML_TYPE_Q6_K}) {
        std::vector<std::unique_ptr<attention_projection_fixture>> layers;
        std::vector<std::vector<float>> expected;
        ggml_context_ptr combined(ggml_init({ggml_graph_overhead_custom(512, false), nullptr, true}));
        auto * graph = ggml_new_graph_custom(combined.get(), 512, false);
        graph->uid = value_type == GGML_TYPE_Q4_K ? 10001 : 10002;
        for (int layer = 0; layer < 3; ++layer) {
            if (mirrored) {
                attention_projection_fixture native(reference.get(), 64, value_type, layer + 1);
                native.compute();
                expected.push_back(native.read());
            } else {
                std::vector<std::vector<float>> partials;
                for (int slice = 0; slice < 3; ++slice) {
                    attention_projection_fixture native(reference.get(), slice == 2 ? 32 : 16, value_type, layer + 1, false, slice);
                    native.compute();
                    partials.push_back(native.read());
                }
                std::vector<float> total(4096);
                for (size_t element = 0; element < total.size(); ++element) {
                    total[element] = (partials[2][element] + partials[0][element]) + partials[1][element];
                    total[element] += float(int((element * 17 + (layer + 1) * 31) % 127) - 63) / 1024.0f;
                }
                expected.push_back(std::move(total));
            }
            layers.emplace_back(new attention_projection_fixture(backend, 64, value_type, layer + 1, true));
            ggml_build_forward_expand(graph, layers.back()->output);
        }
        std::vector<double> times;
        for (int repeat = 0; repeat < 117; ++repeat) {
            const auto start = std::chrono::steady_clock::now();
            if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) throw std::runtime_error("attention boundary execution failed");
            const auto end = std::chrono::steady_clock::now();
            if (repeat >= 16) times.push_back(std::chrono::duration<double, std::micro>(end - start).count() / layers.size());
        }
        double max_abs = 0;
        for (size_t layer = 0; layer < layers.size(); ++layer) {
            const auto actual = layers[layer]->read();
            for (size_t element = 0; element < actual.size(); ++element) {
                const double error = std::abs(double(actual[element]) - expected[layer][element]);
                max_abs = std::max(max_abs, error);
                if (error > 2e-5 + 2e-5 * std::abs(double(expected[layer][element]))) {
                    std::fprintf(stderr, "ATTENTION_BOUNDARY_MISMATCH layer=%zu element=%zu actual=%.9g reference=%.9g\n", layer, element, double(actual[element]), double(expected[layer][element]));
                    throw std::runtime_error("attention boundary exceeds 2e-5 absolute plus relative tolerance");
                }
            }
            output.insert(output.end(), actual.begin(), actual.end());
        }
        std::sort(times.begin(), times.end());
        std::printf("ATTENTION_BOUNDARY_PASS mirrored=%d history=1792 value=%s layers=3 samples=101 median_us=%.3f p10_us=%.3f p90_us=%.3f max_abs=%.9g\n",
                    int(mirrored), ggml_type_name(value_type), times[50], times[10], times[90], max_abs);
        std::fflush(stdout);
    }
}

static void test_attention(ggml_backend_t backend, std::vector<float> & output) {
    ggml_backend_ptr reference(ggml_backend_dev_init(ggml_backend_dev_by_name("Vulkan0"), nullptr));
    if (!reference) throw std::runtime_error("attention reference backend unavailable");
    for (const int tokens : {1, 4, 256}) {
        const auto expected = attention_case(reference.get(), false, tokens, 2048);
        const auto actual = attention_case(backend, true, tokens, 2048);
        double max_abs = 0;
        for (size_t element = 0; element < actual.size(); ++element) {
            const double error = std::abs(double(actual[element]) - expected[element]);
            max_abs = std::max(max_abs, error);
            if (!std::isfinite(actual[element]) || error > 2e-5 + 2e-5 * std::abs(double(expected[element]))) {
                throw std::runtime_error("mirrored attention exceeds 2e-5 absolute plus relative tolerance");
            }
        }
        output.insert(output.end(), actual.begin(), actual.end());
        std::printf("MIRRORED_ATTENTION_PASS tokens=%d history=2048 heads=64 kv_heads=4 requests=3 values=%zu max_abs=%.9g\n", tokens, actual.size(), max_abs);
        std::fflush(stdout);
    }
}

int main(int argc, char ** argv) {
    if (argc == 5 && !strcmp(argv[1], "--attention-metadata")) {
        size_t bytes = 0;
        size_t tensors = 0;
        size_t q4 = 0;
        size_t q6 = 0;
        for (int shard = 2; shard < argc; ++shard) {
            ggml_context * raw_context = nullptr;
            auto * metadata = gguf_init_from_file(argv[shard], {true, &raw_context});
            ggml_context_ptr context(raw_context);
            if (!metadata || !context) {
                if (metadata) gguf_free(metadata);
                std::fprintf(stderr, "GGUF metadata read failed\n");
                return 1;
            }
            for (int64_t index = 0; index < gguf_get_n_tensors(metadata); ++index) {
                const char * name = gguf_get_tensor_name(metadata, index);
                if (strncmp(name, "blk.", 4) || !(strstr(name, ".attn_q.weight") || strstr(name, ".attn_k.weight") ||
                        strstr(name, ".attn_v.weight") || strstr(name, ".attn_output.weight"))) continue;
                const auto * tensor = ggml_get_tensor(context.get(), name);
                bytes += ggml_nbytes(tensor);
                ++tensors;
                q4 += tensor->type == GGML_TYPE_Q4_K;
                q6 += tensor->type == GGML_TYPE_Q6_K;
            }
            gguf_free(metadata);
        }
        if (tensors != 376 || q4 + q6 != tensors) {
            std::fprintf(stderr, "Unexpected attention tensor count or quantization\n");
            return 1;
        }
        std::printf("{\"AttentionTensors\":%zu,\"AttentionBytes\":%zu,\"Q4K\":%zu,\"Q6K\":%zu,\"FullKVBytesPerDeviceAt4096\":%llu,\"ModelDataLoaded\":false}\n",
                    tensors, bytes, q4, q6, 2ull * 128 * 4 * 4096 * 94 * sizeof(ggml_fp16_t));
        return 0;
    }
    if (argc < 2 || (argc > 3 && argc != 5)) {
        fprintf(stderr, "usage: %s output.bin [rpc-endpoint|--meta-local|--meta-remote endpoint1 endpoint2]\n", argv[0]);
        return 1;
    }
    ggml_backend_load_all();
    try {
        ggml_backend_ptr anchors[2];
        ggml_backend_ptr backend;
        const bool address_cases = argc == 3 && !strcmp(argv[2], "--address-cases");
        const bool attention_bench = argc == 3 && !strcmp(argv[2], "--attention-bench");
        const bool attention_boundary = argc >= 3 && (!strcmp(argv[2], "--attention-boundary-local") || !strcmp(argv[2], "--attention-boundary-remote"));
        const char * mirror_option = std::getenv("GGML_TEST_ATTENTION_MIRROR");
        bool mirrored = mirror_option && !strcmp(mirror_option, "1");
        const bool attention = argc >= 3 && (!strcmp(argv[2], "--attention-local") || !strcmp(argv[2], "--attention-remote"));
        const bool meta = attention_boundary || attention || (argc >= 3 && (!strcmp(argv[2], "--meta-local") || !strcmp(argv[2], "--meta-remote")));
        if (meta) {
            if ((argc == 3 && strcmp(argv[2], attention_boundary ? "--attention-boundary-local" : attention ? "--attention-local" : "--meta-local")) ||
                (argc == 5 && strcmp(argv[2], attention_boundary ? "--attention-boundary-remote" : attention ? "--attention-remote" : "--meta-remote"))) {
                throw std::runtime_error("invalid Meta mode arguments");
            }
            auto local = ggml_backend_dev_by_name("Vulkan0");
            if (!local) {
                throw std::runtime_error("Vulkan0 unavailable");
            }
            ggml_backend_dev_t devices[] = {local, local, local};
            if (argc == 5) {
                for (size_t worker = 0; worker < 2; ++worker) {
                    anchors[worker].reset(ggml_backend_rpc_init(argv[3 + worker], 0));
                    if (!anchors[worker]) {
                        throw std::runtime_error("RPC retained anchor unavailable");
                    }
                    auto reg = ggml_backend_rpc_add_server(argv[3 + worker]);
                    if (!reg || ggml_backend_reg_dev_count(reg) != 1) {
                        throw std::runtime_error("RPC worker must expose one GPU");
                    }
                    devices[worker] = ggml_backend_reg_dev_get(reg, 0);
                }
            }
            const char * read_rank = std::getenv("GGML_TEST_ATTENTION_READ_RANK");
            if (read_rank) {
                if ((!attention && !(attention_boundary && mirrored)) || strlen(read_rank) != 1 || read_rank[0] < '0' || read_rank[0] > '2') {
                    throw std::runtime_error("replica read rank requires mirrored attention and rank 0, 1 or 2");
                }
                std::swap(devices[0], devices[read_rank[0] - '0']);
            }
            backend.reset(ggml_backend_dev_init(ggml_backend_meta_device(devices, 3, attention_boundary ? attention_split : pair_split,
                                                                       attention_boundary ? &mirrored : nullptr), nullptr));
        } else if (argc == 3 && !address_cases && !attention_bench) {
            backend.reset(ggml_backend_rpc_init(argv[2], 0));
        } else {
            if (argc != 2 && !address_cases && !attention_bench) {
                throw std::runtime_error("invalid fixture arguments");
            }
            for (size_t index = 0; index < ggml_backend_dev_count(); index++) {
                auto device = ggml_backend_dev_get(index);
                if (strcmp(ggml_backend_dev_name(device), "Vulkan0") == 0) {
                    backend.reset(ggml_backend_dev_init(device, nullptr));
                }
            }
        }
        if (!backend) {
            throw std::runtime_error("requested backend unavailable");
        }
        std::vector<float> output;
        if (attention_boundary) {
            measure_attention_boundary(backend.get(), mirrored, output);
        } else if (attention_bench) {
            measure_attention(backend.get(), output);
        } else if (attention) {
            test_attention(backend.get(), output);
        } else if (address_cases) {
            test_address_cases(backend.get(), output);
        } else if (meta) {
            test_pair_meta(backend.get(), output);
        } else {
        plan_fixture fixture(backend.get(), 256, 256, 3);
        for (int request = 0; request < 260; request++) {
            fixture.set(request);
            if (request == 64) {
                const float scale = 0.625f;
                memcpy(fixture.output->op_params, &scale, sizeof(scale));
            }
            if (request == 128) {
                const size_t slot = ggml_hash_find(&fixture.graph->visited_hash_set, fixture.up);
                fixture.graph->use_counts[slot]++;
            }
            if (request == 192) {
                ggml_set_output(fixture.up);
            }
            capture(fixture, output);
        }
        std::vector<std::unique_ptr<plan_fixture>> retained;
        for (int index = 0; index < 129; index++) {
            retained.emplace_back(new plan_fixture(backend.get(), 256, 256, 2));
            retained.back()->set(index);
            capture(*retained.back(), output);
        }
        for (int request = 0; request < 260; request++) {
            fixture.set(request);
            capture(fixture, output);
        }
        retained.clear();
        measure(backend.get(), 512, GGML_TYPE_Q4_K, output);
        measure(backend.get(), 512, GGML_TYPE_Q6_K, output);
        measure(backend.get(), 1536, GGML_TYPE_Q6_K, output);
        }
        FILE * file = fopen(argv[1], "wb");
        if (!file) {
            throw std::runtime_error("cannot open output");
        }
        const size_t written = fwrite(output.data(), sizeof(float), output.size(), file);
        const int closed = fclose(file);
        if (written != output.size() || closed != 0) {
            throw std::runtime_error("output write failed");
        }
        if (!meta && !address_cases && !attention_bench) {
            printf("PLAN_FIXTURE cases=652 finite_values=%zu parameter_changes=1 count_changes=1 output_flag_changes=1 retained_graphs=129 PASS\n", output.size());
        }
        return 0;
    } catch (const std::exception & error) {
        fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}