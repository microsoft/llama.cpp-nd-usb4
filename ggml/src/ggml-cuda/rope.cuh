#include "common.cuh"

#define CUDA_ROPE_BLOCK_SIZE 256

void ggml_cuda_op_rope(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rope_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rope_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * set_rows);

void ggml_cuda_op_rms_norm_mul_rope_fused(ggml_backend_cuda_context & ctx, ggml_tensor * rms_norm, ggml_tensor * mul, ggml_tensor * rope, ggml_tensor * set_rows);

// Qwen3 Q: RMS_NORM + MUL + ROPE (NEOX, head size 128) in one kernel, into rope.
void ggml_cuda_op_q_norm_rope(ggml_backend_cuda_context & ctx, ggml_tensor * rms_norm, ggml_tensor * mul,
                              ggml_tensor * rope);

// Qwen3 K and V: RMS_NORM + MUL + ROPE of K into the K cache rows (SET_ROWS) and the V rows into the V cache, in
// one kernel.
void ggml_cuda_op_kv_norm_rope_set_rows(ggml_backend_cuda_context & ctx, ggml_tensor * rms_norm, ggml_tensor * mul,
                                        ggml_tensor * rope, ggml_tensor * k_set_rows, ggml_tensor * v_set_rows);
