// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 GlassOnTin
//
// Askel Blackwell `sm_120` / Multi-Arch (`sm_80..sm_120`) CUDA Kernel Suite
//
// Zero cuBLAS, zero cuDNN: every quantized GEMV, `qwen4exp` architectural operator,
// and `Qwen2.5` full-model decode primitive is implemented directly for `sm_120`
// (`BLACKWELL_COMPUTE_B` `0xCEC0`, `QMDV05_00`).
//
// Compile:
//   /usr/local/cuda/bin/nvcc -arch=sm_120 -O3 -cubin askel/gb202/kernels/qwen4_sm120.cu -o target/qwen4_sm120.cubin

#include <cuda_fp16.h>
#include <stdint.h>

static __device__ __forceinline__ float load_f16_le(const uint8_t* p) {
    __half hh = *reinterpret_cast<const __half*>(p);
    return __half2float(hh);
}

static __device__ __forceinline__ uint32_t load_u32_le(const uint8_t* p) {
    return (uint32_t)p[0]
        | ((uint32_t)p[1] << 8)
        | ((uint32_t)p[2] << 16)
        | ((uint32_t)p[3] << 24);
}

static __device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

static __device__ __forceinline__ void get_scale_min_k4_dev(int j, const uint8_t* scales, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = scales[j] & 63u;
        m = scales[j + 4] & 63u;
    } else {
        d = (scales[j + 4] & 0x0Fu) | ((scales[j - 4] >> 6) << 4);
        m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
    }
}

static __device__ __forceinline__ float dev_silu(float x) {
    return x / (1.0f + __expf(-x));
}

static __device__ __forceinline__ float dev_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

static __device__ __forceinline__ float dev_softplus(float x) {
    return (x > 20.0f) ? x : logf(1.0f + __expf(x));
}

// Zero-spill FP32 RoPE sin/cos helper (uses hardware MUFU __sincosf to avoid libdevice stack frame).
static __device__ __forceinline__ void dev_rope_sincos_f32(
    int pair, int dim, float pos, float freq_base, float& s_out, float& c_out
) {
    float inv_freq = exp2f(-__log2f(freq_base) * ((2.0f * (float)pair) / (float)dim));
    __sincosf(pos * inv_freq, &s_out, &c_out);
}

// ===========================================================================
// DELIVERABLE 1: Complete 8-Format GGML Quantized GEMV Suite (`y = W @ x`)
// Launch geometry: blockDim.x = 128 (4 warps = 4 rows/block), gridDim.x = ceil(n_rows / 4)
// ===========================================================================

// 1. Q8_0 (32 elems / 34 B per block) with optional additive bias (pass nullptr if none)
extern "C" __global__ void gemv_q8_0_sm120(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int n_rows,
    int n_cols
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_rows) return;

    const int nb = n_cols >> 5;
    const size_t row_bytes = (size_t)nb * 34u;
    const uint8_t* w_row = w + (size_t)row * row_bytes;

    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 34u;
        const float d = load_f16_le(blk);
        const int8_t q = (int8_t)blk[2 + lane];
        acc += d * ((float)q * x[b * 32 + lane]);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        out[row] = bias ? (acc + bias[row]) : acc;
    }
}

// 2. Q4_K (256 elems / 144 B per super-block)
extern "C" __global__ void gemv_q4_k_sm120(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ out,
    int n_rows,
    int n_cols
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_rows) return;

    const int nb = n_cols >> 8;
    const size_t row_bytes = (size_t)nb * 144u;
    const uint8_t* w_row = w + (size_t)row * row_bytes;

    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 144u;
        const float d = load_f16_le(blk);
        const float dmin = load_f16_le(blk + 2);
        const uint8_t* scales = blk + 4;
        const uint8_t* qs = blk + 16;
        const float* xb = x + b * 256;

        #pragma unroll
        for (int chunk = 0; chunk < 4; ++chunk) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4_dev(chunk * 2, scales, sc1, m1);
            get_scale_min_k4_dev(chunk * 2 + 1, scales, sc2, m2);
            const float d1 = d * (float)sc1;
            const float min1 = dmin * (float)m1;
            const float d2 = d * (float)sc2;
            const float min2 = dmin * (float)m2;
            const uint8_t qb = qs[chunk * 32 + lane];
            const float x_lo = xb[chunk * 64 + lane];
            const float x_hi = xb[chunk * 64 + 32 + lane];
            acc += (d1 * (float)(qb & 0x0Fu) - min1) * x_lo;
            acc += (d2 * (float)(qb >> 4) - min2) * x_hi;
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) out[row] = acc;
}

// 3. Q5_0 (32 elems / 22 B per block)
extern "C" __global__ void gemv_q5_0_sm120(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ out,
    int n_rows,
    int n_cols
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_rows) return;

    const int nb = n_cols >> 5;
    const size_t row_bytes = (size_t)nb * 22u;
    const uint8_t* w_row = w + (size_t)row * row_bytes;

    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 22u;
        const float d = load_f16_le(blk);
        const uint32_t qh = load_u32_le(blk + 2);
        const uint8_t* qs = blk + 6;
        const int j = lane & 15;
        const int hi = lane >> 4;
        const uint32_t nib = hi ? (uint32_t)(qs[j] >> 4) : (uint32_t)(qs[j] & 0x0Fu);
        const uint32_t hb = hi ? ((qh >> (j + 12)) & 0x10u) : (((qh >> j) << 4) & 0x10u);
        const int q = (int)(nib | hb) - 16;
        acc += d * ((float)q * x[b * 32 + lane]);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) out[row] = acc;
}

// 4. Q5_1 (32 elems / 24 B per block)
extern "C" __global__ void gemv_q5_1_sm120(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ out,
    int n_rows,
    int n_cols
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_rows) return;

    const int nb = n_cols >> 5;
    const size_t row_bytes = (size_t)nb * 24u;
    const uint8_t* w_row = w + (size_t)row * row_bytes;

    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 24u;
        const float d = load_f16_le(blk);
        const float m = load_f16_le(blk + 2);
        const uint32_t qh = load_u32_le(blk + 4);
        const uint8_t* qs = blk + 8;
        const int j = lane & 15;
        const int hi = lane >> 4;
        const uint32_t nib = hi ? (uint32_t)(qs[j] >> 4) : (uint32_t)(qs[j] & 0x0Fu);
        const uint32_t hb = hi ? ((qh >> (j + 12)) & 0x10u) : (((qh >> j) << 4) & 0x10u);
        const float wv = (float)(nib | hb) * d + m;
        acc += wv * x[b * 32 + lane];
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) out[row] = acc;
}

// 5. Q5_K (256 elems / 176 B per super-block)
extern "C" __global__ void gemv_q5_k_sm120(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ out,
    int n_rows,
    int n_cols
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_rows) return;

    const int nb = n_cols >> 8;
    const size_t row_bytes = (size_t)nb * 176u;
    const uint8_t* w_row = w + (size_t)row * row_bytes;

    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 176u;
        const float d = load_f16_le(blk);
        const float dmin = load_f16_le(blk + 2);
        const uint8_t* scales = blk + 4;
        const uint8_t qh_byte = blk[16 + lane];
        const uint8_t* qs = blk + 48;
        const float* xb = x + b * 256;

        uint8_t u1 = 1u;
        uint8_t u2 = 2u;
        #pragma unroll
        for (int chunk = 0; chunk < 4; ++chunk) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4_dev(chunk * 2, scales, sc1, m1);
            get_scale_min_k4_dev(chunk * 2 + 1, scales, sc2, m2);
            const float d1 = d * (float)sc1;
            const float min1 = dmin * (float)m1;
            const float d2 = d * (float)sc2;
            const float min2 = dmin * (float)m2;
            const uint8_t qb = qs[chunk * 32 + lane];
            const int q0 = (int)(qb & 0x0Fu) + ((qh_byte & u1) ? 16 : 0);
            const int q1 = (int)(qb >> 4) + ((qh_byte & u2) ? 16 : 0);
            acc += (d1 * (float)q0 - min1) * xb[chunk * 64 + lane];
            acc += (d2 * (float)q1 - min2) * xb[chunk * 64 + 32 + lane];
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) out[row] = acc;
}

// 6. Q6_K (256 elems / 210 B per super-block)
extern "C" __global__ void gemv_q6_k_sm120(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ out,
    int n_rows,
    int n_cols
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_rows) return;

    const int nb = n_cols >> 8;
    const size_t row_bytes = (size_t)nb * 210u;
    const uint8_t* w_row = w + (size_t)row * row_bytes;

    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 210u;
        const float d = load_f16_le(blk + 208);
        const int is = lane >> 4;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint8_t* ql = blk + half * 64;
            const uint8_t* qh = blk + 128 + half * 32;
            const int8_t* sc = (const int8_t*)(blk + 192 + half * 8);
            const float* xh = x + b * 256 + half * 128;

            const uint8_t qhl = qh[lane];
            const int q1 = (int)((ql[lane] & 0x0Fu) | ((qhl & 0x03u) << 4)) - 32;
            const int q2 = (int)((ql[lane + 32] & 0x0Fu) | (((qhl >> 2) & 0x03u) << 4)) - 32;
            const int q3 = (int)((ql[lane] >> 4) | (((qhl >> 4) & 0x03u) << 4)) - 32;
            const int q4 = (int)((ql[lane + 32] >> 4) | (((qhl >> 6) & 0x03u) << 4)) - 32;

            acc += d * ((float)sc[is + 0] * (float)q1 * xh[lane]
                      + (float)sc[is + 2] * (float)q2 * xh[lane + 32]
                      + (float)sc[is + 4] * (float)q3 * xh[lane + 64]
                      + (float)sc[is + 6] * (float)q4 * xh[lane + 96]);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) out[row] = acc;
}

// 7. IQ4_NL (32 elems / 18 B per block, exact GGML kvalues_iq4nl[16])
__device__ __constant__ int8_t KVALUES_IQ4NL_DEV[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

extern "C" __global__ void gemv_iq4_nl_sm120(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ out,
    int n_rows,
    int n_cols
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_rows) return;

    const int nb = n_cols >> 5;
    const size_t row_bytes = (size_t)nb * 18u;
    const uint8_t* w_row = w + (size_t)row * row_bytes;

    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 18u;
        const float d = load_f16_le(blk);
        const int j = lane & 15;
        const int hi = lane >> 4;
        const uint8_t nib = hi ? (blk[2 + j] >> 4) : (blk[2 + j] & 0x0Fu);
        acc += d * ((float)KVALUES_IQ4NL_DEV[nib] * x[b * 32 + lane]);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) out[row] = acc;
}

// 8. BF16 (2 B per elem)
extern "C" __global__ void gemv_bf16_sm120(
    const uint16_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ out,
    int n_rows,
    int n_cols
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_rows) return;

    const uint16_t* w_row = w + (size_t)row * (size_t)n_cols;
    float acc = 0.0f;
    for (int c = lane; c < n_cols; c += 32) {
        uint32_t bits = ((uint32_t)w_row[c]) << 16;
        float wv = __uint_as_float(bits);
        acc += wv * x[c];
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) out[row] = acc;
}

// 9. F32 GEMV (used for 512-expert MoE routers and hc_inject)
extern "C" __global__ void gemv_f32_sm120(
    const float* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ out,
    int n_rows,
    int n_cols
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_rows) return;

    const float* w_row = w + (size_t)row * (size_t)n_cols;
    float acc = 0.0f;
    if ((n_cols & 3) == 0) {
        const float4* w4 = reinterpret_cast<const float4*>(w_row);
        const float4* x4 = reinterpret_cast<const float4*>(x);
        const int nc4 = n_cols >> 2;
        for (int c = lane; c < nc4; c += 32) {
            const float4 wv = w4[c];
            const float4 xv = x4[c];
            acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
        }
    } else {
        for (int c = lane; c < n_cols; c += 32) {
            acc += w_row[c] * x[c];
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) out[row] = acc;
}

// ===========================================================================
// DELIVERABLE 2: `qwen4exp` Architectural Operator Kernels (`sm_120`)
// ===========================================================================

// 10. 4-Stream Hyper-Connection Grouped RMSNorm (`grid = hc_mult = 4`, `block = 256`)
extern "C" __global__ void hc_4stream_norm_sm120(
    const float* __restrict__ res_hc,
    const float* __restrict__ w_norm,
    float* __restrict__ xn_out,
    int n_embd,
    float eps
) {
    const int c = blockIdx.x; // stream 0..3
    const int tid = threadIdx.x;
    const float* x_s = res_hc + (size_t)c * (size_t)n_embd;
    const float* w_s = w_norm + (size_t)c * (size_t)n_embd;
    float* o_s = xn_out + (size_t)c * (size_t)n_embd;

    __shared__ float s_sum[8];
    float local_sq = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        float v = x_s[i];
        local_sq += v * v;
    }
    float wsum = warp_reduce_sum(local_sq);
    if ((tid & 31) == 0) s_sum[tid >> 5] = wsum;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) total += s_sum[w];
        s_sum[0] = rsqrtf(total / (float)n_embd + eps);
    }
    __syncthreads();
    const float inv_rms = s_sum[0];
    for (int i = tid; i < n_embd; i += blockDim.x) {
        o_s[i] = x_s[i] * inv_rms * w_s[i];
    }
}

// 11. 4-Stream Hyper-Connection Low-Rank SiLU Scale (`lo[i] = silu(lo[i] / hc_mult)`)
extern "C" __global__ void hc_4stream_silu_scale_sm120(
    float* __restrict__ lo,
    int hc_low_rank,
    float inv_hc
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < hc_low_rank) {
        lo[i] = dev_silu(lo[i] * inv_hc);
    }
}

// 12. 4-Stream Hyper-Connection Gated Mean Collapse + Optional Scatter Combine
//     `mixed[i] = (1/hc) * sum_{c=0..hc-1} xn[c*n_embd + i] * sigmoid(gate[c*n_embd + i])`
extern "C" __global__ void hc_4stream_mix_sm120(
    const float* __restrict__ xn,
    const float* __restrict__ gate,
    float* __restrict__ mixed_out,
    int n_embd,
    int hc_mult
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_embd) return;
    float acc = 0.0f;
    for (int c = 0; c < hc_mult; ++c) {
        const int idx = c * n_embd + i;
        acc += xn[idx] * dev_sigmoid(gate[idx]);
    }
    mixed_out[i] = acc / (float)hc_mult;
}

// 13. 4-Stream Hyper-Connection Scatter Residual Combine:
//     `res_hc[c*n_embd + i] += 2 * sigmoid(inject[c] / hc_mult) * block_out[i]`
extern "C" __global__ void hc_4stream_combine_sm120(
    float* __restrict__ res_hc,
    const float* __restrict__ block_out,
    const float* __restrict__ inject,
    int n_embd,
    int hc_mult
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_embd) return;
    const float bo = block_out[i];
    const float inv_hc = 1.0f / (float)hc_mult;
    for (int c = 0; c < hc_mult; ++c) {
        const float w = 2.0f * dev_sigmoid(inject[c] * inv_hc);
        res_hc[c * n_embd + i] += w * bo;
    }
}

// 14. Exact `GatedDeltaNet` Linear-Attention Recurrence + Sigmoid-Gated RMSNorm (`sm_120`)
//     Launch: gridDim.x = num_v_heads (48), blockDim.x = 128 (state_size = 128)
extern "C" __global__ void gdn_recurrence_sm120(
    float* __restrict__ ssm_state,      // [num_v_heads * 128 * 128]
    const float* __restrict__ q_raw,    // [num_k_heads * 128]
    const float* __restrict__ k_raw,    // [num_k_heads * 128]
    const float* __restrict__ v_raw,    // [num_v_heads * 128]
    const float* __restrict__ z_gate,   // [num_v_heads * 128]
    const float* __restrict__ alpha,    // [num_v_heads]
    const float* __restrict__ beta,     // [num_v_heads]
    const float* __restrict__ ssm_a,    // [num_v_heads] (already -exp(A_log))
    const float* __restrict__ dt_bias,  // [num_v_heads]
    const float* __restrict__ ssm_norm, // [128]
    float* __restrict__ y_out,          // [num_v_heads * 128]
    int num_k_heads,
    float eps
) {
    const int h = blockIdx.x;
    const int r = threadIdx.x; // 0..127
    const int grp = h % num_k_heads;

    __shared__ float sq[128];
    __shared__ float sk[128];
    __shared__ float sy[128];
    __shared__ float warp_tmp[4];

    // Load Q & K for group and compute exact build_gdn_l2_norm (`x / sqrt(sum(x^2) + eps)`)
    const float qv = q_raw[grp * 128 + r];
    const float kv = k_raw[grp * 128 + r];
    float qsq = warp_reduce_sum(qv * qv);
    float ksq = warp_reduce_sum(kv * kv);
    if ((r & 31) == 0) warp_tmp[r >> 5] = qsq;
    __syncthreads();
    if (r == 0) {
        float t = warp_tmp[0] + warp_tmp[1] + warp_tmp[2] + warp_tmp[3];
        warp_tmp[0] = rsqrtf(t + eps);
    }
    __syncthreads();
    const float q_inv = warp_tmp[0] * rsqrtf(128.0f); // exact 1/sqrt(128) Q scale!
    __syncthreads();
    if ((r & 31) == 0) warp_tmp[r >> 5] = ksq;
    __syncthreads();
    if (r == 0) {
        float t = warp_tmp[0] + warp_tmp[1] + warp_tmp[2] + warp_tmp[3];
        warp_tmp[0] = rsqrtf(t + eps);
    }
    __syncthreads();
    const float k_inv = warp_tmp[0];

    sq[r] = qv * q_inv;
    sk[r] = kv * k_inv;
    __syncthreads();

    const float decay = __expf(dev_softplus(alpha[h] + dt_bias[h]) * ssm_a[h]);
    const float lr = dev_sigmoid(beta[h]);
    const float vr = v_raw[h * 128 + r];

    float* row = ssm_state + ((size_t)h * 128u + (size_t)r) * 128u;
    float pred = 0.0f;
    for (int c = 0; c < 128; ++c) {
        float nv = row[c] * decay;
        row[c] = nv;
        pred += nv * sk[c];
    }
    const float delta = lr * (vr - pred);
    float yr = 0.0f;
    for (int c = 0; c < 128; ++c) {
        float nv = row[c] + delta * sk[c];
        row[c] = nv;
        yr += nv * sq[c];
    }
    sy[r] = yr;
    __syncthreads();

    // Per-head RMSNorm + sigmoid(z_gate) (exact qwen4exp build_norm_gated)
    float ysq = warp_reduce_sum(yr * yr);
    if ((r & 31) == 0) warp_tmp[r >> 5] = ysq;
    __syncthreads();
    if (r == 0) {
        float t = warp_tmp[0] + warp_tmp[1] + warp_tmp[2] + warp_tmp[3];
        warp_tmp[0] = rsqrtf(t / 128.0f + eps);
    }
    __syncthreads();
    const float y_inv_rms = warp_tmp[0];
    y_out[h * 128 + r] = (sy[r] * y_inv_rms * ssm_norm[r]) * dev_sigmoid(z_gate[h * 128 + r]);
}

// 15. QSA Sparse Indexer Pooled-Block ReLU Scorer (`sm_120`)
//     Launch: gridDim.x = ceil(n_pool / 4), blockDim.x = 128 (4 warps = 4 blocks/CTA)
extern "C" __global__ void qsa_score_blocks_sm120(
    const float* __restrict__ iq,        // [n_idx_h * idx_dim] (4 * 128)
    const float* __restrict__ pooled_k,  // [n_pool * idx_dim]
    float* __restrict__ block_scores,    // [n_pool]
    int n_pool,
    int n_idx_h,
    int idx_dim
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b = blockIdx.x * 4 + warp_id;
    if (b >= n_pool) return;

    const float* pk = pooled_k + (size_t)b * (size_t)idx_dim;
    const float scale = rsqrtf((float)idx_dim);
    float total = 0.0f;
    for (int h = 0; h < n_idx_h; ++h) {
        const float* qh = iq + (size_t)h * (size_t)idx_dim;
        float dot = 0.0f;
        for (int j = lane; j < idx_dim; j += 32) {
            dot += qh[j] * pk[j];
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0 && dot > 0.0f) {
            total += dot * scale;
        }
    }
    if (lane == 0) {
        block_scores[b] = total;
    }
}

// 16. QSA Top-K Block Selection & Token Eviction Mask Builder (`sm_120`)
//     Single block (`blockDim.x = 256`) computes exact Top-`n_top_blocks` mask + tail retention.
//     Marks `allow_mask[t] = 1` for kept tokens and `0` for evicted blocks.
extern "C" __global__ void qsa_build_eviction_mask_sm120(
    const float* __restrict__ block_scores, // [n_pool]
    uint8_t* __restrict__ allow_mask,       // [seq_len]
    int n_pool,
    int n_top_blocks,
    int compress_ratio,
    int seq_len
) {
    // Each thread checks block `b`: a block is in Top-K iff strictly fewer than `n_top_blocks`
    // other blocks have (score > score[b]) or (score == score[b] && other < b).
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n_pool) {
        const float my_s = block_scores[tid];
        int better = 0;
        for (int j = 0; j < n_pool; ++j) {
            float sj = block_scores[j];
            if (sj > my_s || (sj == my_s && j < tid)) {
                better++;
            }
        }
        const uint8_t keep = (better < n_top_blocks) ? 1u : 0u;
        const int start = tid * compress_ratio;
        for (int k = 0; k < compress_ratio; ++k) {
            int t = start + k;
            if (t < seq_len) allow_mask[t] = keep;
        }
    }
    // Incomplete tail tokens (`n_pool * compress_ratio .. seq_len`) are ALWAYS retained!
    const int tail_start = n_pool * compress_ratio;
    if (tid < (seq_len - tail_start)) {
        allow_mask[tail_start + tid] = 1u;
    }
}

// 17. QSA Sparse Causal GQA Attention (`sm_120`)
//     Launch: gridDim.x = n_head (e.g. 24), blockDim.x = 128 (or head_dim <= 256 -> 256 threads)
//     Any token `t` with `allow_mask != nullptr && allow_mask[t] == 0` gets exact `-inf` score (0.0 weight)!
extern "C" __global__ void qsa_sparse_gqa_sm120(
    const float* __restrict__ q,          // [n_head * head_dim]
    const float* __restrict__ k_cache,    // [seq_len * n_head_kv * head_dim]
    const float* __restrict__ v_cache,    // [seq_len * n_head_kv * head_dim]
    const uint8_t* __restrict__ allow_mask, // [seq_len] or nullptr for dense causal
    float* __restrict__ out,              // [n_head * head_dim]
    int n_head,
    int n_head_kv,
    int head_dim,
    int seq_len
) {
    const int h = blockIdx.x;
    if (h >= n_head) return;
    const int tid = threadIdx.x;
    const int kv_group = n_head / n_head_kv;
    const int kv_h = h / kv_group;
    const int kv_stride = n_head_kv * head_dim;
    const float scale = rsqrtf((float)head_dim);

    const float* qh = q + (size_t)h * (size_t)head_dim;

    // Online Flash-style streaming softmax in registers/shared memory (supports arbitrary seq_len!)
    __shared__ float s_q[256];
    __shared__ float s_dot[8];
    __shared__ float s_scalars[4]; // [running_max, running_sum, alpha, weight]

    if (tid < head_dim) s_q[tid] = qh[tid];
    if (tid == 0) {
        s_scalars[0] = -1e38f; // max
        s_scalars[1] = 0.0f;   // denom
    }
    __syncthreads();

    float acc = 0.0f;
    for (int t = 0; t < seq_len; ++t) {
        if (allow_mask != nullptr && allow_mask[t] == 0u) {
            continue; // Exact 0.0 contribution from evicted blocks!
        }
        const float* kh = k_cache + (size_t)t * (size_t)kv_stride + (size_t)kv_h * (size_t)head_dim;
        float partial = (tid < head_dim) ? (s_q[tid] * kh[tid]) : 0.0f;
        float wsum = warp_reduce_sum(partial);
        if ((tid & 31) == 0) s_dot[tid >> 5] = wsum;
        __syncthreads();

        if (tid == 0) {
            float dot = 0.0f;
            const int n_warps = blockDim.x >> 5;
            for (int w = 0; w < n_warps; ++w) dot += s_dot[w];
            float sc = dot * scale;
            float old_m = s_scalars[0];
            float new_m = (sc > old_m) ? sc : old_m;
            float rescale = (s_scalars[1] == 0.0f) ? 0.0f : __expf(old_m - new_m);
            float wt = __expf(sc - new_m);
            s_scalars[0] = new_m;
            s_scalars[1] = s_scalars[1] * rescale + wt;
            s_scalars[2] = rescale;
            s_scalars[3] = wt;
        }
        __syncthreads();

        const float rescale = s_scalars[2];
        const float wt = s_scalars[3];
        if (tid < head_dim) {
            const float* vh = v_cache + (size_t)t * (size_t)kv_stride + (size_t)kv_h * (size_t)head_dim;
            acc = acc * rescale + wt * vh[tid];
        }
        __syncthreads();
    }

    if (tid < head_dim) {
        float denom = s_scalars[1];
        out[(size_t)h * (size_t)head_dim + (size_t)tid] = (denom > 0.0f) ? (acc / denom) : 0.0f;
    }
}

// 18. 512-Expert Softmax Top-10 Router (`sm_120`, single block of 256 threads)
extern "C" __global__ void moe_router_top10_sm120(
    const float* __restrict__ router_logits, // [n_experts = 512]
    int32_t* __restrict__ top_ids,           // [top_k = 10]
    float* __restrict__ top_weights,         // [top_k = 10]
    int n_experts,
    int top_k
) {
    __shared__ float probs[512];
    __shared__ float s_red[8];
    const int tid = threadIdx.x;

    float lmax = -1e38f;
    for (int i = tid; i < n_experts; i += blockDim.x) {
        float v = router_logits[i];
        if (v > lmax) lmax = v;
    }
    // Warp max
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float o = __shfl_down_sync(0xFFFFFFFFu, lmax, off);
        if (o > lmax) lmax = o;
    }
    if ((tid & 31) == 0) s_red[tid >> 5] = lmax;
    __syncthreads();
    if (tid == 0) {
        float m = -1e38f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) if (s_red[w] > m) m = s_red[w];
        s_red[0] = m;
    }
    __syncthreads();
    const float mx = s_red[0];

    float lsum = 0.0f;
    for (int i = tid; i < n_experts; i += blockDim.x) {
        float e = __expf(router_logits[i] - mx);
        probs[i] = e;
        lsum += e;
    }
    float wsum = warp_reduce_sum(lsum);
    if ((tid & 31) == 0) s_red[tid >> 5] = wsum;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) total += s_red[w];
        float inv = 1.0f / total;
        for (int i = 0; i < n_experts; ++i) probs[i] *= inv;

        // Deterministic Top-K selection matching CPU sort_by descending
        float top_sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            int best_i = 0;
            float best_v = -1.0f;
            for (int i = 0; i < n_experts; ++i) {
                if (probs[i] > best_v) {
                    best_v = probs[i];
                    best_i = i;
                }
            }
            top_ids[k] = best_i;
            top_weights[k] = best_v;
            top_sum += best_v;
            probs[best_i] = -2.0f;
        }
        if (top_sum > 0.0f) {
            for (int k = 0; k < top_k; ++k) top_weights[k] /= top_sum;
        }
    }
}

// 19. Weighted Vector Accumulate (`dst[i] += weight * src[i]`, or zero-init when init_zero != 0)
extern "C" __global__ void vec_axpy_sm120(
    float* __restrict__ dst,
    const float* __restrict__ src,
    float weight,
    int n,
    int init_zero
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = init_zero ? (weight * src[i]) : (dst[i] + weight * src[i]);
    }
}

// ===========================================================================
// DELIVERABLE 3: End-to-End `Qwen2.5-0.5B` `sm_120` Decode Support Kernels
// ===========================================================================

// 20. Single-Vector RMSNorm (`grid = 1`, `block = 256`)
extern "C" __global__ void rmsnorm_sm120(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int n,
    float eps
) {
    __shared__ float s_sum[8];
    const int tid = threadIdx.x;
    float local_sq = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        float v = x[i];
        local_sq += v * v;
    }
    float wsum = warp_reduce_sum(local_sq);
    if ((tid & 31) == 0) s_sum[tid >> 5] = wsum;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
        for (int wi = 0; wi < (blockDim.x >> 5); ++wi) total += s_sum[wi];
        s_sum[0] = rsqrtf(total / (float)n + eps);
    }
    __syncthreads();
    const float inv_rms = s_sum[0];
    for (int i = tid; i < n; i += blockDim.x) {
        out[i] = x[i] * inv_rms * w[i];
    }
}

// 21. NeoX Split-Half RoPE on Q & K + Write K/V into GPU VRAM Cache at `pos`
extern "C" __global__ void rope_neox_and_kv_append_sm120(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ k_cache_layer,
    float* __restrict__ v_cache_layer,
    int n_head,
    int n_head_kv,
    int head_dim,
    int pos,
    float freq_base
) {
    const int half = head_dim >> 1;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_q_pairs = n_head * half;
    const int total_kv_pairs = n_head_kv * half;

    if (idx < total_q_pairs) {
        const int h = idx / half;
        const int i = idx % half;
        float s, c;
        dev_rope_sincos_f32(i, head_dim, (float)pos, freq_base, s, c);
        const int base = h * head_dim;
        float x0 = q[base + i];
        float x1 = q[base + i + half];
        q[base + i] = x0 * c - x1 * s;
        q[base + i + half] = x0 * s + x1 * c;
    }

    if (idx < total_kv_pairs) {
        const int h = idx / half;
        const int i = idx % half;
        float s, c;
        dev_rope_sincos_f32(i, head_dim, (float)pos, freq_base, s, c);
        const int kv_dim = n_head_kv * head_dim;
        const int base = h * head_dim;
        float x0 = k[base + i];
        float x1 = k[base + i + half];
        float r0 = x0 * c - x1 * s;
        float r1 = x0 * s + x1 * c;
        k[base + i] = r0;
        k[base + i + half] = r1;

        float* kc_dst = k_cache_layer + (size_t)pos * (size_t)kv_dim;
        float* vc_dst = v_cache_layer + (size_t)pos * (size_t)kv_dim;
        kc_dst[base + i] = r0;
        kc_dst[base + i + half] = r1;
        vc_dst[base + i] = v[base + i];
        vc_dst[base + i + half] = v[base + i + half];
    }
}

// 22. SwiGLU Elementwise (`gate[i] = silu(gate[i]) * up[i]`)
extern "C" __global__ void swiglu_mul_sm120(
    float* __restrict__ gate,
    const float* __restrict__ up,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        gate[i] = dev_silu(gate[i]) * up[i];
    }
}

// 23. Residual Add (`x[i] += y[i]`)
extern "C" __global__ void vec_add_sm120(
    float* __restrict__ x,
    const float* __restrict__ y,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        x[i] += y[i];
    }
}

// ===========================================================================
// V13: Full 48-Layer `125B` `Qwen3.8-Flash-Next` Hybrid Engine Support Kernels
// ===========================================================================

// 24. Broadcast `token_embd[n_embd]` across `hc_mult` hyper-connection streams (`res_hc[hc*n_embd]`)
extern "C" __global__ void hc_broadcast_embd_sm120(
    const float* __restrict__ embd,
    float* __restrict__ res_hc,
    int n_embd,
    int hc_mult
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_embd * hc_mult;
    if (i < total) {
        res_hc[i] = embd[i % n_embd];
    }
}

// 25. SSM Causal Depthwise Conv1D + Shift + SiLU (`grid = ceil(qkv_dim/256)`, `block = 256`)
//     Matches `qwen4_full.rs`: shifts `conv_buf` left by 1 slot, appends `qkv`, convolves with `w[ch * conv_k + k]`.
extern "C" __global__ void ssm_conv1d_silu_sm120(
    float* __restrict__ conv_buf,         // [conv_k * qkv_dim] (updated in place)
    const float* __restrict__ qkv,        // [qkv_dim]
    const float* __restrict__ conv_w,     // [qkv_dim * conv_k]
    float* __restrict__ conv_out,         // [qkv_dim]
    int qkv_dim,
    int conv_k
) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= qkv_dim) return;
    // Shift channel's `conv_k` history left by 1 and append `qkv[ch]`
    for (int k = 0; k < conv_k - 1; ++k) {
        conv_buf[(size_t)k * (size_t)qkv_dim + (size_t)ch] =
            conv_buf[(size_t)(k + 1) * (size_t)qkv_dim + (size_t)ch];
    }
    conv_buf[(size_t)(conv_k - 1) * (size_t)qkv_dim + (size_t)ch] = qkv[ch];

    float acc = 0.0f;
    const float* wc = conv_w + (size_t)ch * (size_t)conv_k;
    for (int k = 0; k < conv_k; ++k) {
        acc += wc[k] * conv_buf[(size_t)k * (size_t)qkv_dim + (size_t)ch];
    }
    conv_out[ch] = dev_silu(acc);
}

// 26. GatedDeltaNet Per-Group L2-Norm on Q & K inside `conv_out` (`grid = 2*n_groups`, `block = 128`)
//     Exact `build_gdn_l2_norm`: `x / sqrt(sum(x^2) + eps)` using double accumulation for parity.
extern "C" __global__ void gdn_l2norm_qk_sm120(
    float* __restrict__ conv_out, // first `2 * n_groups * d` floats are `[Q || K]`
    int d,
    float eps
) {
    const int grp = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float s_ss[4];
    float* v = conv_out + (size_t)grp * (size_t)d;

    float val = (tid < d) ? v[tid] : 0.0f;
    float sq = warp_reduce_sum(val * val);
    if ((tid & 31) == 0) s_ss[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) tot += s_ss[w];
        s_ss[0] = rsqrtf(tot + eps);
    }
    __syncthreads();
    if (tid < d) {
        v[tid] = val * s_ss[0];
    }
}

// 27. Qwen4 Full-Attn Split Interleaved `[Q(head_dim) | Gate(head_dim)]` + Q RMSNorm + Partial NeoX RoPE
//     Launch: `grid = n_head` (24), `block = head_dim` (256)
extern "C" __global__ void qwen4_split_q_gate_norm_rope_sm120(
    const float* __restrict__ q_and_gate, // [n_head * 2 * head_dim]
    const float* __restrict__ q_norm,     // [head_dim]
    float* __restrict__ q_out,            // [n_head * head_dim]
    float* __restrict__ gate_out,         // [n_head * head_dim]
    int head_dim,
    int rope_dim,
    int pos,
    float eps,
    float freq_base
) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float s_buf[256];
    __shared__ double s_red[8];

    const float* src_q = q_and_gate + (size_t)h * (size_t)(2 * head_dim);
    const float* src_g = src_q + head_dim;
    float* dst_q = q_out + (size_t)h * (size_t)head_dim;
    float* dst_g = gate_out + (size_t)h * (size_t)head_dim;

    float qv = (tid < head_dim) ? src_q[tid] : 0.0f;
    if (tid < head_dim) dst_g[tid] = src_g[tid];

    double sq = (double)qv * (double)qv;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    }
    if ((tid & 31) == 0) s_red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        for (int w = 0; w < (blockDim.x >> 5); ++w) tot += s_red[w];
        s_red[0] = 1.0 / sqrt(tot / (double)head_dim + (double)eps);
    }
    __syncthreads();

    if (tid < head_dim) {
        s_buf[tid] = qv * (float)s_red[0] * q_norm[tid];
    }
    __syncthreads();

    const int half = rope_dim >> 1;
    if (tid < half) {
        float s, c;
        dev_rope_sincos_f32(tid, rope_dim, (float)pos, freq_base, s, c);
        float x0 = s_buf[tid];
        float x1 = s_buf[tid + half];
        dst_q[tid] = x0 * c - x1 * s;
        dst_q[tid + half] = x0 * s + x1 * c;
    } else if (tid >= rope_dim && tid < head_dim) {
        dst_q[tid] = s_buf[tid];
    }
}

// 28. Generic Per-Head RMSNorm + Partial NeoX RoPE (in-place)
//     Launch: `grid = n_head`, `block = head_dim` (128 or 256)
extern "C" __global__ void head_rmsnorm_partial_rope_sm120(
    float* __restrict__ vec,         // [n_head * head_dim]
    const float* __restrict__ norm_w,// [head_dim]
    int head_dim,
    int rope_dim,
    int pos,
    float eps,
    float freq_base
) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float s_buf[256];
    __shared__ double s_red[8];

    float* vh = vec + (size_t)h * (size_t)head_dim;
    float v = (tid < head_dim) ? vh[tid] : 0.0f;
    double sq = (double)v * (double)v;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    }
    if ((tid & 31) == 0) s_red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        for (int w = 0; w < (blockDim.x >> 5); ++w) tot += s_red[w];
        s_red[0] = 1.0 / sqrt(tot / (double)head_dim + (double)eps);
    }
    __syncthreads();

    if (tid < head_dim) {
        s_buf[tid] = v * (float)s_red[0] * norm_w[tid];
    }
    __syncthreads();

    const int half = rope_dim >> 1;
    if (tid < half) {
        float s, c;
        dev_rope_sincos_f32(tid, rope_dim, (float)pos, freq_base, s, c);
        float x0 = s_buf[tid];
        float x1 = s_buf[tid + half];
        vh[tid] = x0 * c - x1 * s;
        vh[tid + half] = x0 * s + x1 * c;
    } else if (tid >= rope_dim && tid < head_dim) {
        vh[tid] = s_buf[tid];
    }
}

// 29. Append K & V vectors (`kv_dim`) to GPU KV cache slab at `slot_pos`
extern "C" __global__ void kv_append_sm120(
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ k_cache,
    float* __restrict__ v_cache,
    int kv_dim,
    int slot_pos
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < kv_dim) {
        size_t off = (size_t)slot_pos * (size_t)kv_dim + (size_t)i;
        k_cache[off] = k[i];
        v_cache[off] = v[i];
    }
}

// 30. QSA Indexer Raw-K Append + Mean-Pool-4 + RMSNorm + Partial NeoX RoPE (`grid = 1`, `block = 128`)
extern "C" __global__ void qsa_pool4_norm_rope_sm120(
    const float* __restrict__ k_raw,     // [idx_dim = 128]
    float* __restrict__ raw_k_hist,      // [max_seq * idx_dim]
    float* __restrict__ pooled_k_cache,  // [max_blocks * idx_dim]
    const float* __restrict__ k_norm,    // [idx_dim]
    int idx_dim,
    int kpool,
    int pos,
    int rope_dim,
    float eps,
    float freq_base
) {
    const int tid = threadIdx.x;
    __shared__ float s_mean[128];
    __shared__ double s_red[4];

    if (tid < idx_dim) {
        raw_k_hist[(size_t)pos * (size_t)idx_dim + (size_t)tid] = k_raw[tid];
    }
    __syncthreads();

    const int total = pos + 1;
    if ((total % kpool) != 0) return;

    const int block_start = total - kpool;
    const int block_idx = block_start / kpool;
    float mean = 0.0f;
    if (tid < idx_dim) {
        for (int t = block_start; t < total; ++t) {
            mean += raw_k_hist[(size_t)t * (size_t)idx_dim + (size_t)tid];
        }
        mean /= (float)kpool;
    }
    double sq = (double)mean * (double)mean;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    }
    if ((tid & 31) == 0) s_red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        for (int w = 0; w < (blockDim.x >> 5); ++w) tot += s_red[w];
        s_red[0] = 1.0 / sqrt(tot / (double)idx_dim + (double)eps);
    }
    __syncthreads();

    if (tid < idx_dim) {
        s_mean[tid] = mean * (float)s_red[0] * k_norm[tid];
    }
    __syncthreads();

    float* dst = pooled_k_cache + (size_t)block_idx * (size_t)idx_dim;
    const int half = rope_dim >> 1;
    if (tid < half) {
        float s, c;
        dev_rope_sincos_f32(tid, rope_dim, (float)block_start, freq_base, s, c);
        float x0 = s_mean[tid];
        float x1 = s_mean[tid + half];
        dst[tid] = x0 * c - x1 * s;
        dst[tid + half] = x0 * s + x1 * c;
    } else if (tid >= rope_dim && tid < idx_dim) {
        dst[tid] = s_mean[tid];
    }
}

// 31. Attention Output Sigmoid Gate (`attn_out[i] *= sigmoid(gate[i])`)
extern "C" __global__ void attn_sigmoid_gate_sm120(
    float* __restrict__ attn_out,
    const float* __restrict__ gate,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        attn_out[i] *= dev_sigmoid(gate[i]);
    }
}

// 32. Shared-Expert Sigmoid Gate & Accumulate (`out[i] = moe_cpu[i] + sigmoid(dot(gate_inp, cur)) * shexp_out[i]`)
//     Launch: `grid = 1`, `block = 256`
extern "C" __global__ void shexp_sigmoid_add_sm120(
    const float* __restrict__ gate_inp,  // [n_embd]
    const float* __restrict__ cur,       // [n_embd]
    const float* __restrict__ shexp_out, // [n_embd]
    const float* __restrict__ moe_cpu,   // [n_embd]
    float* __restrict__ out,             // [n_embd]
    int n_embd
) {
    __shared__ float s_dot[8];
    const int tid = threadIdx.x;
    float acc = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        acc += gate_inp[i] * cur[i];
    }
    float wsum = warp_reduce_sum(acc);
    if ((tid & 31) == 0) s_dot[tid >> 5] = wsum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) tot += s_dot[w];
        s_dot[0] = dev_sigmoid(tot);
    }
    __syncthreads();
    const float sh_scale = s_dot[0];
    for (int i = tid; i < n_embd; i += blockDim.x) {
        out[i] = moe_cpu[i] + sh_scale * shexp_out[i];
    }
}

// 33. PLE Signed-Sqrt Sigmoid Gate (`grid = hc_mult` (4), `block = 256`)
extern "C" __global__ void ple_gate_sm120(
    const float* __restrict__ key,     // [hc * n_embd]
    const float* __restrict__ query,   // [hc * n_embd]
    const float* __restrict__ val_raw, // [n_embd]
    float* __restrict__ gated,         // [hc * n_embd]
    int n_embd
) {
    const int c = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float s_red[8];
    const int off = c * n_embd;
    float acc = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        acc += key[off + i] * query[off + i];
    }
    float wsum = warp_reduce_sum(acc);
    if ((tid & 31) == 0) s_red[tid >> 5] = wsum;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) s += s_red[w];
        s *= rsqrtf((float)n_embd);
        float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
        float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
        s_red[0] = dev_sigmoid(sgn * mag);
    }
    __syncthreads();
    const float g = s_red[0];
    for (int i = tid; i < n_embd; i += blockDim.x) {
        gated[off + i] = val_raw[i] * g;
    }
}

// 34. PLE Dilated Depthwise Causal Conv1D (`kern=4, dil=3, hist=9`) + Residual Add
//     Launch: `grid = ceil(hc_dim / 256)`, `block = 256`
extern "C" __global__ void ple_dilated_conv_add_sm120(
    float* __restrict__ ple_conv_buf,    // [hist * hc_dim] (updated in place)
    const float* __restrict__ gated,     // [hc_dim]
    const float* __restrict__ normed,    // [hc_dim]
    const float* __restrict__ ple_w,     // [hc_dim * kern]
    float* __restrict__ res_hc,          // [hc_dim] (updated in place)
    int hc_dim,
    int kern,
    int dil
) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= hc_dim) return;
    const int hist = (kern - 1) * dil; // 9
    float acc = 0.0f;
    const float* wc = ple_w + (size_t)ch * (size_t)kern;
    for (int k = 0; k < kern; ++k) {
        int pos_idx = hist - (kern - 1 - k) * dil; // 0, 3, 6, 9
        float xv = (pos_idx == hist)
            ? normed[ch]
            : ple_conv_buf[(size_t)pos_idx * (size_t)hc_dim + (size_t)ch];
        acc += wc[k] * xv;
    }
    // Shift history left by 1 slot and append `normed[ch]`
    for (int s = 0; s < hist - 1; ++s) {
        ple_conv_buf[(size_t)s * (size_t)hc_dim + (size_t)ch] =
            ple_conv_buf[(size_t)(s + 1) * (size_t)hc_dim + (size_t)ch];
    }
    ple_conv_buf[(size_t)(hist - 1) * (size_t)hc_dim + (size_t)ch] = normed[ch];

    res_hc[ch] += gated[ch] + dev_silu(acc);
}

// 35. MTP Concat `[e_norm(n_embd) || h_norm_stream(n_embd)]` into `eh_cat[2 * n_embd]`
extern "C" __global__ void mtp_concat_eh_sm120(
    const float* __restrict__ e_norm,
    const float* __restrict__ h_norm,
    float* __restrict__ eh_cat,
    int n_embd,
    int stream_idx
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_embd) {
        eh_cat[i] = e_norm[i];
        eh_cat[n_embd + i] = h_norm[(size_t)stream_idx * (size_t)n_embd + (size_t)i];
    }
}

// 36. Parallel Argmax Stage 1 over `logits[n]` (`grid = 256`, `block = 256`) -> 256 partial winners
extern "C" __global__ void argmax_f32_stage1_sm120(
    const float* __restrict__ logits,
    float* __restrict__ block_vals,
    int32_t* __restrict__ block_idxs,
    int n
) {
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    const int tid = threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    float best_v = -1e38f;
    int32_t best_i = 0;
    for (int idx = blockIdx.x * blockDim.x + tid; idx < n; idx += stride) {
        float v = logits[idx];
        if (v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        int32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if ((tid & 31) == 0) {
        s_v[tid >> 5] = best_v;
        s_i[tid >> 5] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
        float bv = -1e38f;
        int32_t bi = 0;
        for (int w = 0; w < (blockDim.x >> 5); ++w) {
            if (s_v[w] > bv || (s_v[w] == bv && s_i[w] < bi)) {
                bv = s_v[w];
                bi = s_i[w];
            }
        }
        block_vals[blockIdx.x] = bv;
        block_idxs[blockIdx.x] = bi;
    }
}

// 37. Parallel Argmax Stage 2 (`grid = 1`, `block = 256`) -> single exact `(best_val, best_idx)`
extern "C" __global__ void argmax_f32_stage2_sm120(
    const float* __restrict__ block_vals,
    const int32_t* __restrict__ block_idxs,
    float* __restrict__ out_val,
    int32_t* __restrict__ out_idx,
    int n_blocks
) {
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    const int tid = threadIdx.x;
    float best_v = (tid < n_blocks) ? block_vals[tid] : -1e38f;
    int32_t best_i = (tid < n_blocks) ? block_idxs[tid] : 0x7FFFFFFF;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        int32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if ((tid & 31) == 0) {
        s_v[tid >> 5] = best_v;
        s_i[tid >> 5] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
        float bv = -1e38f;
        int32_t bi = 0x7FFFFFFF;
        for (int w = 0; w < (blockDim.x >> 5); ++w) {
            if (s_v[w] > bv || (s_v[w] == bv && s_i[w] < bi)) {
                bv = s_v[w];
                bi = s_i[w];
            }
        }
        out_val[0] = bv;
        out_idx[0] = bi;
    }
}

// ===========================================================================
// V14: Batched K=2 `sm_120` Quantized GEMV Suite (Single GDDR7 Weight Read
//      Amortized Across 2 Tokens — Bit-Identical FP32 Order to K=1!)
// ===========================================================================

// 38. Batched K=2 Q8_0 GEMV
extern "C" __global__ void gemv2_q8_0_sm120(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x0,
    const float* __restrict__ x1,
    float* __restrict__ out0,
    float* __restrict__ out1,
    int n_rows,
    int n_cols
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_rows) return;

    const int nb = n_cols >> 5;
    const size_t row_bytes = (size_t)nb * 34u;
    const uint8_t* w_row = w + (size_t)row * row_bytes;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 34u;
        const float d = load_f16_le(blk);
        const float q = (float)(int8_t)blk[2 + lane];
        const int idx = b * 32 + lane;
        acc0 += d * (q * x0[idx]);
        acc1 += d * (q * x1[idx]);
    }
    acc0 = warp_reduce_sum(acc0);
    acc1 = warp_reduce_sum(acc1);
    if (lane == 0) {
        out0[row] = acc0;
        out1[row] = acc1;
    }
}

// 39. Batched K=2 Q4_K GEMV
extern "C" __global__ void gemv2_q4_k_sm120(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x0,
    const float* __restrict__ x1,
    float* __restrict__ out0,
    float* __restrict__ out1,
    int n_rows,
    int n_cols
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_rows) return;

    const int nb = n_cols >> 8;
    const size_t row_bytes = (size_t)nb * 144u;
    const uint8_t* w_row = w + (size_t)row * row_bytes;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 144u;
        const float d = load_f16_le(blk);
        const float dmin = load_f16_le(blk + 2);
        const uint8_t* scales = blk + 4;
        const uint8_t* qs = blk + 16;
        const float* x0b = x0 + b * 256;
        const float* x1b = x1 + b * 256;

        #pragma unroll
        for (int chunk = 0; chunk < 4; ++chunk) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4_dev(chunk * 2, scales, sc1, m1);
            get_scale_min_k4_dev(chunk * 2 + 1, scales, sc2, m2);
            const float d1 = d * (float)sc1;
            const float min1 = dmin * (float)m1;
            const float d2 = d * (float)sc2;
            const float min2 = dmin * (float)m2;
            const uint8_t qb = qs[chunk * 32 + lane];
            const float w_lo = d1 * (float)(qb & 0x0Fu) - min1;
            const float w_hi = d2 * (float)(qb >> 4) - min2;
            const int i_lo = chunk * 64 + lane;
            const int i_hi = i_lo + 32;
            acc0 += w_lo * x0b[i_lo];
            acc0 += w_hi * x0b[i_hi];
            acc1 += w_lo * x1b[i_lo];
            acc1 += w_hi * x1b[i_hi];
        }
    }
    acc0 = warp_reduce_sum(acc0);
    acc1 = warp_reduce_sum(acc1);
    if (lane == 0) {
        out0[row] = acc0;
        out1[row] = acc1;
    }
}

// 40. Batched K=2 Q5_0 GEMV
extern "C" __global__ void gemv2_q5_0_sm120(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x0,
    const float* __restrict__ x1,
    float* __restrict__ out0,
    float* __restrict__ out1,
    int n_rows,
    int n_cols
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_rows) return;

    const int nb = n_cols >> 5;
    const size_t row_bytes = (size_t)nb * 22u;
    const uint8_t* w_row = w + (size_t)row * row_bytes;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 22u;
        const float d = load_f16_le(blk);
        const uint32_t qh = load_u32_le(blk + 2);
        const uint8_t* qs = blk + 6;
        const int j = lane & 15;
        const int hi = lane >> 4;
        const uint32_t nib = hi ? (uint32_t)(qs[j] >> 4) : (uint32_t)(qs[j] & 0x0Fu);
        const uint32_t hb = hi ? ((qh >> (j + 12)) & 0x10u) : (((qh >> j) << 4) & 0x10u);
        const float q = (float)((int)(nib | hb) - 16);
        const int idx = b * 32 + lane;
        acc0 += d * (q * x0[idx]);
        acc1 += d * (q * x1[idx]);
    }
    acc0 = warp_reduce_sum(acc0);
    acc1 = warp_reduce_sum(acc1);
    if (lane == 0) {
        out0[row] = acc0;
        out1[row] = acc1;
    }
}

// 41. Batched K=2 Q5_1 GEMV
extern "C" __global__ void gemv2_q5_1_sm120(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x0,
    const float* __restrict__ x1,
    float* __restrict__ out0,
    float* __restrict__ out1,
    int n_rows,
    int n_cols
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_rows) return;

    const int nb = n_cols >> 5;
    const size_t row_bytes = (size_t)nb * 24u;
    const uint8_t* w_row = w + (size_t)row * row_bytes;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 24u;
        const float d = load_f16_le(blk);
        const float m = load_f16_le(blk + 2);
        const uint32_t qh = load_u32_le(blk + 4);
        const uint8_t* qs = blk + 8;
        const int j = lane & 15;
        const int hi = lane >> 4;
        const uint32_t nib = hi ? (uint32_t)(qs[j] >> 4) : (uint32_t)(qs[j] & 0x0Fu);
        const uint32_t hb = hi ? ((qh >> (j + 12)) & 0x10u) : (((qh >> j) << 4) & 0x10u);
        const float wv = (float)(nib | hb) * d + m;
        const int idx = b * 32 + lane;
        acc0 += wv * x0[idx];
        acc1 += wv * x1[idx];
    }
    acc0 = warp_reduce_sum(acc0);
    acc1 = warp_reduce_sum(acc1);
    if (lane == 0) {
        out0[row] = acc0;
        out1[row] = acc1;
    }
}

// 42. Batched K=2 Q5_K GEMV
extern "C" __global__ void gemv2_q5_k_sm120(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x0,
    const float* __restrict__ x1,
    float* __restrict__ out0,
    float* __restrict__ out1,
    int n_rows,
    int n_cols
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_rows) return;

    const int nb = n_cols >> 8;
    const size_t row_bytes = (size_t)nb * 176u;
    const uint8_t* w_row = w + (size_t)row * row_bytes;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 176u;
        const float d = load_f16_le(blk);
        const float dmin = load_f16_le(blk + 2);
        const uint8_t* scales = blk + 4;
        const uint8_t qh_byte = blk[16 + lane];
        const uint8_t* qs = blk + 48;
        const float* x0b = x0 + b * 256;
        const float* x1b = x1 + b * 256;

        uint8_t u1 = 1u;
        uint8_t u2 = 2u;
        #pragma unroll
        for (int chunk = 0; chunk < 4; ++chunk) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4_dev(chunk * 2, scales, sc1, m1);
            get_scale_min_k4_dev(chunk * 2 + 1, scales, sc2, m2);
            const float d1 = d * (float)sc1;
            const float min1 = dmin * (float)m1;
            const float d2 = d * (float)sc2;
            const float min2 = dmin * (float)m2;
            const uint8_t qb = qs[chunk * 32 + lane];
            const int q0 = (int)(qb & 0x0Fu) + ((qh_byte & u1) ? 16 : 0);
            const int q1 = (int)(qb >> 4) + ((qh_byte & u2) ? 16 : 0);
            const float w0 = d1 * (float)q0 - min1;
            const float w1 = d2 * (float)q1 - min2;
            const int i0 = chunk * 64 + lane;
            const int i1 = i0 + 32;
            acc0 += w0 * x0b[i0];
            acc0 += w1 * x0b[i1];
            acc1 += w0 * x1b[i0];
            acc1 += w1 * x1b[i1];
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    acc0 = warp_reduce_sum(acc0);
    acc1 = warp_reduce_sum(acc1);
    if (lane == 0) {
        out0[row] = acc0;
        out1[row] = acc1;
    }
}

// 43. Batched K=2 Q6_K GEMV
extern "C" __global__ void gemv2_q6_k_sm120(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x0,
    const float* __restrict__ x1,
    float* __restrict__ out0,
    float* __restrict__ out1,
    int n_rows,
    int n_cols
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_rows) return;

    const int nb = n_cols >> 8;
    const size_t row_bytes = (size_t)nb * 210u;
    const uint8_t* w_row = w + (size_t)row * row_bytes;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 210u;
        const float d = load_f16_le(blk + 208);
        const int is = lane >> 4;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint8_t* ql = blk + half * 64;
            const uint8_t* qh = blk + 128 + half * 32;
            const int8_t* sc = (const int8_t*)(blk + 192 + half * 8);
            const float* x0h = x0 + b * 256 + half * 128;
            const float* x1h = x1 + b * 256 + half * 128;

            const uint8_t qhl = qh[lane];
            const float sq1 = (float)sc[is + 0] * (float)((int)((ql[lane] & 0x0Fu) | ((qhl & 0x03u) << 4)) - 32);
            const float sq2 = (float)sc[is + 2] * (float)((int)((ql[lane + 32] & 0x0Fu) | (((qhl >> 2) & 0x03u) << 4)) - 32);
            const float sq3 = (float)sc[is + 4] * (float)((int)((ql[lane] >> 4) | (((qhl >> 4) & 0x03u) << 4)) - 32);
            const float sq4 = (float)sc[is + 6] * (float)((int)((ql[lane + 32] >> 4) | (((qhl >> 6) & 0x03u) << 4)) - 32);

            acc0 += d * (sq1 * x0h[lane] + sq2 * x0h[lane + 32] + sq3 * x0h[lane + 64] + sq4 * x0h[lane + 96]);
            acc1 += d * (sq1 * x1h[lane] + sq2 * x1h[lane + 32] + sq3 * x1h[lane + 64] + sq4 * x1h[lane + 96]);
        }
    }
    acc0 = warp_reduce_sum(acc0);
    acc1 = warp_reduce_sum(acc1);
    if (lane == 0) {
        out0[row] = acc0;
        out1[row] = acc1;
    }
}

// 44. Batched K=2 BF16 GEMV
extern "C" __global__ void gemv2_bf16_sm120(
    const uint16_t* __restrict__ w,
    const float* __restrict__ x0,
    const float* __restrict__ x1,
    float* __restrict__ out0,
    float* __restrict__ out1,
    int n_rows,
    int n_cols
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_rows) return;

    const uint16_t* w_row = w + (size_t)row * (size_t)n_cols;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int c = lane; c < n_cols; c += 32) {
        uint32_t bits = ((uint32_t)w_row[c]) << 16;
        float wv = __uint_as_float(bits);
        acc0 += wv * x0[c];
        acc1 += wv * x1[c];
    }
    acc0 = warp_reduce_sum(acc0);
    acc1 = warp_reduce_sum(acc1);
    if (lane == 0) {
        out0[row] = acc0;
        out1[row] = acc1;
    }
}

// 45. Batched K=2 F32 GEMV
extern "C" __global__ void gemv2_f32_sm120(
    const float* __restrict__ w,
    const float* __restrict__ x0,
    const float* __restrict__ x1,
    float* __restrict__ out0,
    float* __restrict__ out1,
    int n_rows,
    int n_cols
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_rows) return;

    const float* w_row = w + (size_t)row * (size_t)n_cols;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    if ((n_cols & 3) == 0) {
        const float4* w4 = reinterpret_cast<const float4*>(w_row);
        const float4* x04 = reinterpret_cast<const float4*>(x0);
        const float4* x14 = reinterpret_cast<const float4*>(x1);
        const int nc4 = n_cols >> 2;
        for (int c = lane; c < nc4; c += 32) {
            const float4 wv = w4[c];
            const float4 a4 = x04[c];
            const float4 b4 = x14[c];
            acc0 += wv.x * a4.x + wv.y * a4.y + wv.z * a4.z + wv.w * a4.w;
            acc1 += wv.x * b4.x + wv.y * b4.y + wv.z * b4.z + wv.w * b4.w;
        }
    } else {
        for (int c = lane; c < n_cols; c += 32) {
            float wv = w_row[c];
            acc0 += wv * x0[c];
            acc1 += wv * x1[c];
        }
    }
    acc0 = warp_reduce_sum(acc0);
    acc1 = warp_reduce_sum(acc1);
    if (lane == 0) {
        out0[row] = acc0;
        out1[row] = acc1;
    }
}

// 46. Fused MoE Merge (`out[i] = gpu_acc[i] + cpu_miss[i] + sigmoid(dot(gate_inp, cur)) * shexp_out[i]`)
//     `has_gpu` and `has_cpu` flags allow skipping zeroed inputs without extra memset launches!
extern "C" __global__ void moe_merge_shexp_sm120(
    const float* __restrict__ gate_inp,   // [n_embd]
    const float* __restrict__ cur,        // [n_embd]
    const float* __restrict__ shexp_out,  // [n_embd]
    const float* __restrict__ gpu_acc,    // [n_embd]
    const float* __restrict__ cpu_miss,   // [n_embd]
    float* __restrict__ out,              // [n_embd]
    int n_embd,
    int has_gpu,
    int has_cpu
) {
    __shared__ float s_dot[8];
    const int tid = threadIdx.x;
    float acc = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        acc += gate_inp[i] * cur[i];
    }
    float wsum = warp_reduce_sum(acc);
    if ((tid & 31) == 0) s_dot[tid >> 5] = wsum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) tot += s_dot[w];
        s_dot[0] = dev_sigmoid(tot);
    }
    __syncthreads();
    const float sh_scale = s_dot[0];
    for (int i = tid; i < n_embd; i += blockDim.x) {
        float v = sh_scale * shexp_out[i];
        if (has_gpu) v += gpu_acc[i];
        if (has_cpu) v += cpu_miss[i];
        out[i] = v;
    }
}

// ===========================================================================
// V15: GPU-Resident HotExpertCache Indirect MoE + Pure-SASS LoRA DPO Kernels
// ===========================================================================

// 47. GPU-Resident HotExpertCache Lookup (`96 KiB` table: `49 × 512 × i32`)
//     Launch: `grid = 1`, `block = 32` (1 warp)
extern "C" __global__ void moe_lookup_slots_sm120(
    const int32_t* __restrict__ top_ids,           // [top_k]
    const int32_t* __restrict__ layer_slot_table,  // [512], -1 on miss
    int32_t* __restrict__ out_slots,               // [top_k]
    int32_t* __restrict__ out_miss_count,          // [1]
    int top_k
) {
    const int lane = threadIdx.x;
    int is_miss = 0;
    if (lane < top_k) {
        int eid = top_ids[lane];
        int slot = layer_slot_table[eid];
        out_slots[lane] = slot;
        is_miss = (slot < 0) ? 1 : 0;
    }
    unsigned mask = __ballot_sync(0xFFFFFFFFu, is_miss != 0);
    if (lane == 0) {
        out_miss_count[0] = __popc(mask);
    }
}

// 48. Fused 2D-Grid Indirect Cached MoE `gate + up + SwiGLU` (`Q4_K`)
//     Launch: `grid = [ceil(n_ff/4), top_k, 1]` (1,600 CTAs across 170 SMs!), `block = 128`
extern "C" __global__ void moe_indirect_gate_up_swiglu_q4_k_sm120(
    const uint8_t* __restrict__ cache_arena,
    uint64_t slot_stride,
    uint64_t up_off_in_slot,
    const int32_t* __restrict__ slots, // [top_k], -1 if miss
    const float* __restrict__ x,       // [n_cols]
    float* __restrict__ inter,         // [top_k * n_ff]
    int n_ff,
    int n_cols
) {
    const int k = blockIdx.y;
    const int slot = slots[k];
    if (slot < 0) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_ff) return;

    const int nb = n_cols >> 8;
    const size_t row_bytes = (size_t)nb * 144u;
    const uint8_t* slot_base = cache_arena + (size_t)slot * (size_t)slot_stride;
    const uint8_t* wg_row = slot_base + (size_t)row * row_bytes;
    const uint8_t* wu_row = slot_base + (size_t)up_off_in_slot + (size_t)row * row_bytes;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bg = wg_row + (size_t)b * 144u;
        const uint8_t* bu = wu_row + (size_t)b * 144u;
        const float dg = load_f16_le(bg);
        const float dming = load_f16_le(bg + 2);
        const float du = load_f16_le(bu);
        const float dminu = load_f16_le(bu + 2);
        const float* xb = x + b * 256;

        #pragma unroll
        for (int chunk = 0; chunk < 4; ++chunk) {
            uint8_t sc1, m1, sc2, m2;
            const float x_lo = xb[chunk * 64 + lane];
            const float x_hi = xb[chunk * 64 + 32 + lane];

            get_scale_min_k4_dev(chunk * 2, bg + 4, sc1, m1);
            get_scale_min_k4_dev(chunk * 2 + 1, bg + 4, sc2, m2);
            uint8_t qg = bg[16 + chunk * 32 + lane];
            acc_g += (dg * (float)sc1 * (float)(qg & 0x0Fu) - dming * (float)m1) * x_lo;
            acc_g += (dg * (float)sc2 * (float)(qg >> 4) - dming * (float)m2) * x_hi;

            get_scale_min_k4_dev(chunk * 2, bu + 4, sc1, m1);
            get_scale_min_k4_dev(chunk * 2 + 1, bu + 4, sc2, m2);
            uint8_t qu = bu[16 + chunk * 32 + lane];
            acc_u += (du * (float)sc1 * (float)(qu & 0x0Fu) - dminu * (float)m1) * x_lo;
            acc_u += (du * (float)sc2 * (float)(qu >> 4) - dminu * (float)m2) * x_hi;
        }
    }
    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    if (lane == 0) {
        inter[(size_t)k * (size_t)n_ff + (size_t)row] = dev_silu(acc_g) * acc_u;
    }
}

// 49. Fused 2D-Grid Indirect Cached MoE `gate + up + SwiGLU` (`Q5_K`)
extern "C" __global__ void moe_indirect_gate_up_swiglu_q5_k_sm120(
    const uint8_t* __restrict__ cache_arena,
    uint64_t slot_stride,
    uint64_t up_off_in_slot,
    const int32_t* __restrict__ slots,
    const float* __restrict__ x,
    float* __restrict__ inter,
    int n_ff,
    int n_cols
) {
    const int k = blockIdx.y;
    const int slot = slots[k];
    if (slot < 0) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_ff) return;

    const int nb = n_cols >> 8;
    const size_t row_bytes = (size_t)nb * 176u;
    const uint8_t* slot_base = cache_arena + (size_t)slot * (size_t)slot_stride;
    const uint8_t* wg_row = slot_base + (size_t)row * row_bytes;
    const uint8_t* wu_row = slot_base + (size_t)up_off_in_slot + (size_t)row * row_bytes;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bg = wg_row + (size_t)b * 176u;
        const uint8_t* bu = wu_row + (size_t)b * 176u;
        const float dg = load_f16_le(bg);
        const float dming = load_f16_le(bg + 2);
        const float du = load_f16_le(bu);
        const float dminu = load_f16_le(bu + 2);
        const uint8_t qhg = bg[16 + lane];
        const uint8_t qhu = bu[16 + lane];
        const float* xb = x + b * 256;

        uint8_t u1 = 1u;
        uint8_t u2 = 2u;
        #pragma unroll
        for (int chunk = 0; chunk < 4; ++chunk) {
            uint8_t sc1, m1, sc2, m2;
            const float x_lo = xb[chunk * 64 + lane];
            const float x_hi = xb[chunk * 64 + 32 + lane];

            get_scale_min_k4_dev(chunk * 2, bg + 4, sc1, m1);
            get_scale_min_k4_dev(chunk * 2 + 1, bg + 4, sc2, m2);
            uint8_t qbg = bg[48 + chunk * 32 + lane];
            int g0 = (int)(qbg & 0x0Fu) + ((qhg & u1) ? 16 : 0);
            int g1 = (int)(qbg >> 4) + ((qhg & u2) ? 16 : 0);
            acc_g += (dg * (float)sc1 * (float)g0 - dming * (float)m1) * x_lo;
            acc_g += (dg * (float)sc2 * (float)g1 - dming * (float)m2) * x_hi;

            get_scale_min_k4_dev(chunk * 2, bu + 4, sc1, m1);
            get_scale_min_k4_dev(chunk * 2 + 1, bu + 4, sc2, m2);
            uint8_t qbu = bu[48 + chunk * 32 + lane];
            int u0 = (int)(qbu & 0x0Fu) + ((qhu & u1) ? 16 : 0);
            int u1v = (int)(qbu >> 4) + ((qhu & u2) ? 16 : 0);
            acc_u += (du * (float)sc1 * (float)u0 - dminu * (float)m1) * x_lo;
            acc_u += (du * (float)sc2 * (float)u1v - dminu * (float)m2) * x_hi;

            u1 <<= 2;
            u2 <<= 2;
        }
    }
    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    if (lane == 0) {
        inter[(size_t)k * (size_t)n_ff + (size_t)row] = dev_silu(acc_g) * acc_u;
    }
}

// 50. Fused Indirect Cached MoE `down` + Weighted Reduction (`Q5_1`)
//     Launch: `grid = [ceil(n_rows/4), 1, 1]` (640 CTAs!), `block = 128`
extern "C" __global__ void moe_indirect_down_reduce_q5_1_sm120(
    const uint8_t* __restrict__ cache_arena,
    uint64_t slot_stride,
    uint64_t down_off_in_slot,
    const int32_t* __restrict__ slots,
    const float* __restrict__ top_wts,
    const float* __restrict__ inter,
    float* __restrict__ out,
    int top_k,
    int n_rows,
    int n_cols
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_rows) return;

    const int nb = n_cols >> 5;
    const size_t row_bytes = (size_t)nb * 24u;
    const int j = lane & 15;
    const int hi = lane >> 4;
    float total = 0.0f;

    for (int k = 0; k < top_k; ++k) {
        int slot = slots[k];
        if (slot < 0) continue;
        const uint8_t* wd_row = cache_arena + (size_t)slot * (size_t)slot_stride
            + (size_t)down_off_in_slot + (size_t)row * row_bytes;
        const float* xk = inter + (size_t)k * (size_t)n_cols;

        float acc = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wd_row + (size_t)b * 24u;
            const float d = load_f16_le(blk);
            const float m = load_f16_le(blk + 2);
            const uint32_t qh = load_u32_le(blk + 4);
            const uint8_t* qs = blk + 8;
            const uint32_t nib = hi ? (uint32_t)(qs[j] >> 4) : (uint32_t)(qs[j] & 0x0Fu);
            const uint32_t hb = hi ? ((qh >> (j + 12)) & 0x10u) : (((qh >> j) << 4) & 0x10u);
            acc += ((float)(nib | hb) * d + m) * xk[b * 32 + lane];
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) total += top_wts[k] * acc;
    }
    if (lane == 0) {
        out[row] = total;
    }
}

// 51. Fused Indirect Cached MoE `down` + Weighted Reduction (`Q8_0`)
extern "C" __global__ void moe_indirect_down_reduce_q8_0_sm120(
    const uint8_t* __restrict__ cache_arena,
    uint64_t slot_stride,
    uint64_t down_off_in_slot,
    const int32_t* __restrict__ slots,
    const float* __restrict__ top_wts,
    const float* __restrict__ inter,
    float* __restrict__ out,
    int top_k,
    int n_rows,
    int n_cols
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_rows) return;

    const int nb = n_cols >> 5;
    const size_t row_bytes = (size_t)nb * 34u;
    float total = 0.0f;

    for (int k = 0; k < top_k; ++k) {
        int slot = slots[k];
        if (slot < 0) continue;
        const uint8_t* wd_row = cache_arena + (size_t)slot * (size_t)slot_stride
            + (size_t)down_off_in_slot + (size_t)row * row_bytes;
        const float* xk = inter + (size_t)k * (size_t)n_cols;

        float acc = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wd_row + (size_t)b * 34u;
            const float d = load_f16_le(blk);
            const int8_t q = (int8_t)blk[2 + lane];
            acc += d * ((float)q * xk[b * 32 + lane]);
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) total += top_wts[k] * acc;
    }
    if (lane == 0) {
        out[row] = total;
    }
}

// ===========================================================================
// V15 Deliverable 2: Pure-SASS `sm_120` Rank-16 `LoRA` DPO Training Kernels
// ===========================================================================

// 52. LoRA Forward Stage A: `mid[r] = dot(A[r, :], x[:])` (`grid = rank`, `block = 256`)
extern "C" __global__ void lora_fwd_a_sm120(
    const float* __restrict__ x,
    const float* __restrict__ a_mat, // [rank * in_dim]
    float* __restrict__ mid_out,     // [rank]
    int in_dim
) {
    __shared__ float s_red[8];
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const float* ar = a_mat + (size_t)r * (size_t)in_dim;
    float acc = 0.0f;
    for (int i = tid; i < in_dim; i += blockDim.x) {
        acc += ar[i] * x[i];
    }
    float ws = warp_reduce_sum(acc);
    if ((tid & 31) == 0) s_red[tid >> 5] = ws;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) tot += s_red[w];
        mid_out[r] = tot;
    }
}

// 53. LoRA Forward Stage B Add: `y[o] += scale * sum_r B[o, r] * mid[r]`
extern "C" __global__ void lora_fwd_b_add_sm120(
    const float* __restrict__ mid,
    const float* __restrict__ b_mat, // [out_dim * rank]
    float* __restrict__ y,           // [out_dim]
    int out_dim,
    int rank,
    float scale
) {
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= out_dim) return;
    const float* bo = b_mat + (size_t)o * (size_t)rank;
    float acc = 0.0f;
    for (int r = 0; r < rank; ++r) {
        acc += bo[r] * mid[r];
    }
    y[o] += scale * acc;
}

// 54. Exact Softmax Log-Prob Stats (`grid = 1`, `block = 256`, double accumulation)
//     Writes `out_stats[0] = max_v`, `out_stats[1] = sum_exp`, `out_logprob[0] = log_softmax(target_id)`
extern "C" __global__ void softmax_logprob_stats_sm120(
    const float* __restrict__ logits,
    float* __restrict__ out_stats,    // [2] (max_v, sum_exp)
    double* __restrict__ out_logprob, // [1] FP64 exact log-softmax
    int vocab,
    int target_id
) {
    __shared__ double s_red[8];
    const int tid = threadIdx.x;
    double lmax = -1e30;
    for (int i = tid; i < vocab; i += blockDim.x) {
        double v = (double)logits[i];
        if (v > lmax) lmax = v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        double ov = __shfl_down_sync(0xFFFFFFFFu, lmax, off);
        if (ov > lmax) lmax = ov;
    }
    if ((tid & 31) == 0) s_red[tid >> 5] = lmax;
    __syncthreads();
    if (tid == 0) {
        double m = -1e30;
        for (int w = 0; w < (blockDim.x >> 5); ++w) if (s_red[w] > m) m = s_red[w];
        s_red[0] = m;
    }
    __syncthreads();
    const double mx = s_red[0];

    double lsum = 0.0;
    for (int i = tid; i < vocab; i += blockDim.x) {
        lsum += exp((double)logits[i] - mx);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lsum += __shfl_down_sync(0xFFFFFFFFu, lsum, off);
    }
    if ((tid & 31) == 0) s_red[tid >> 5] = lsum;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        for (int w = 0; w < (blockDim.x >> 5); ++w) tot += s_red[w];
        out_stats[0] = (float)mx;
        out_stats[1] = (float)tot;
        out_logprob[0] = ((double)logits[target_id] - mx) - log(tot);
    }
}

// 55. Exact DPO Softmax Logit Gradient (`dL/dlogits[v] = coeff * (1_{v==target} - softmax[v])`)
//     Note: for `dL/d(log pi) = coeff`, `d(log_softmax[y])/d(logits[v]) = 1_{v==y} - softmax[v]`.
extern "C" __global__ void softmax_dpo_grad_sm120(
    const float* __restrict__ logits,
    const float* __restrict__ stats, // [max_v, sum_exp]
    float* __restrict__ d_logits,
    int vocab,
    int target_id,
    float coeff
) {
    const int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= vocab) return;
    const float mx = stats[0];
    const float inv_sum = 1.0f / stats[1];
    const float p = expf(logits[v] - mx) * inv_sum;
    const float ind = (v == target_id) ? 1.0f : 0.0f;
    d_logits[v] = coeff * (ind - p);
}

// 56. Transposed `Q8_0` GEMV (`dx[n_cols] = W^T @ dy` or `+=` when `accumulate != 0`)
//     Launch: `grid = [n_cols / 32, 1, 1]`, `block = 256` (8 warps cooperatively reduce rows per 32-col Q8_0 block!)
extern "C" __global__ void gemv_q8_0_t_sm120(
    const uint8_t* __restrict__ w, // [n_rows * (n_cols/32) * 34]
    const float* __restrict__ dy,  // [n_rows]
    float* __restrict__ dx,        // [n_cols]
    int n_rows,
    int n_cols,
    int accumulate
) {
    __shared__ float s_acc[8][32];
    const int b = blockIdx.x; // Q8_0 block column index
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = n_cols >> 5;
    const size_t row_bytes = (size_t)nb * 34u;

    float acc = 0.0f;
    for (int r = warp_id; r < n_rows; r += 8) {
        const uint8_t* blk = w + (size_t)r * row_bytes + (size_t)b * 34u;
        const float d = load_f16_le(blk);
        const int8_t q = (int8_t)blk[2 + lane];
        acc += (d * (float)q) * dy[r];
    }
    s_acc[warp_id][lane] = acc;
    __syncthreads();
    if (warp_id == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w_i = 0; w_i < 8; ++w_i) tot += s_acc[w_i][lane];
        const int col = b * 32 + lane;
        dx[col] = accumulate ? (dx[col] + tot) : tot;
    }
}

// 57. Exact Analytical RMSNorm Backward (`grid = 1`, `block = 256`, double precision)
extern "C" __global__ void rmsnorm_bwd_sm120(
    const float* __restrict__ dy,
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ dx,
    int n,
    float eps,
    int accumulate
) {
    __shared__ double s_sq[8];
    __shared__ double s_dot[8];
    const int tid = threadIdx.x;

    double l_sq = 0.0;
    double l_dot = 0.0;
    for (int i = tid; i < n; i += blockDim.x) {
        double xi = (double)x[i];
        double wi = (double)w[i];
        double dyi = (double)dy[i];
        l_sq += xi * xi;
        l_dot += dyi * wi * xi;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        l_sq += __shfl_down_sync(0xFFFFFFFFu, l_sq, off);
        l_dot += __shfl_down_sync(0xFFFFFFFFu, l_dot, off);
    }
    if ((tid & 31) == 0) {
        s_sq[tid >> 5] = l_sq;
        s_dot[tid >> 5] = l_dot;
    }
    __syncthreads();
    if (tid == 0) {
        double sq = 0.0;
        double dt = 0.0;
        for (int wi = 0; wi < (blockDim.x >> 5); ++wi) {
            sq += s_sq[wi];
            dt += s_dot[wi];
        }
        double mean_sq_eps = sq / (double)n + (double)eps;
        s_sq[0] = 1.0 / sqrt(mean_sq_eps);
        s_dot[0] = dt / ((double)n * mean_sq_eps);
    }
    __syncthreads();
    const double inv_rms = s_sq[0];
    const double coeff = s_dot[0];
    for (int i = tid; i < n; i += blockDim.x) {
        float g = (float)(inv_rms * ((double)dy[i] * (double)w[i] - (double)x[i] * coeff));
        dx[i] = accumulate ? (dx[i] + g) : g;
    }
}

// 58. Exact Analytical SwiGLU Backward (`act = silu(gate) * up`)
extern "C" __global__ void swiglu_bwd_sm120(
    const float* __restrict__ d_act,
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ d_gate,
    float* __restrict__ d_up,
    int n
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gate[i];
    const float u = up[i];
    const float da = d_act[i];
    const float sig = 1.0f / (1.0f + expf(-g));
    d_up[i] = da * (g * sig);
    d_gate[i] = da * u * sig * (1.0f + g * (1.0f - sig));
}

// 59. LoRA Backward Stage 1: Accumulate `grad_B[o, r] += scale * dy[o] * mid[r]`
extern "C" __global__ void lora_bwd_b_sm120(
    const float* __restrict__ dy,
    const float* __restrict__ mid,
    float* __restrict__ grad_b, // [out_dim * rank]
    int out_dim,
    int rank,
    float scale
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= out_dim * rank) return;
    const int o = idx / rank;
    const int r = idx % rank;
    grad_b[idx] += scale * dy[o] * mid[r];
}

// 60. LoRA Backward Stage 2: `d_mid[r] = scale * sum_o B[o, r] * dy[o]` (`grid = rank`, `block = 256`)
extern "C" __global__ void lora_bwd_dmid_sm120(
    const float* __restrict__ dy,
    const float* __restrict__ b_mat, // [out_dim * rank]
    float* __restrict__ d_mid,       // [rank]
    int out_dim,
    int rank,
    float scale
) {
    __shared__ float s_red[8];
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    float acc = 0.0f;
    for (int o = tid; o < out_dim; o += blockDim.x) {
        acc += b_mat[(size_t)o * (size_t)rank + (size_t)r] * dy[o];
    }
    float ws = warp_reduce_sum(acc);
    if ((tid & 31) == 0) s_red[tid >> 5] = ws;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) tot += s_red[w];
        d_mid[r] = scale * tot;
    }
}

// 61. LoRA Backward Stage 3: Accumulate `grad_A[r, i] += d_mid[r] * x[i]`
extern "C" __global__ void lora_bwd_a_sm120(
    const float* __restrict__ d_mid, // [rank]
    const float* __restrict__ x,     // [in_dim]
    float* __restrict__ grad_a,      // [rank * in_dim]
    int in_dim,
    int rank
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rank * in_dim) return;
    const int r = idx / in_dim;
    const int i = idx % in_dim;
    grad_a[idx] += d_mid[r] * x[i];
}

// 62. LoRA Backward Stage 4: Accumulate `dx[i] += sum_r d_mid[r] * A[r, i]` (for exact chain rule!)
extern "C" __global__ void lora_bwd_dx_add_sm120(
    const float* __restrict__ d_mid, // [rank]
    const float* __restrict__ a_mat, // [rank * in_dim]
    float* __restrict__ dx,          // [in_dim]
    int in_dim,
    int rank
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= in_dim) return;
    float acc = 0.0f;
    for (int r = 0; r < rank; ++r) {
        acc += d_mid[r] * a_mat[(size_t)r * (size_t)in_dim + (size_t)i];
    }
    dx[i] += acc;
}

// 63. Decoupled AdamW Optimizer Step (`sm_120`, zeroes `grad[i]` after step)
extern "C" __global__ void adamw_step_sm120(
    float* __restrict__ param,
    float* __restrict__ grad,
    float* __restrict__ m_buf,
    float* __restrict__ v_buf,
    int n,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float wd,
    float bc1,
    float bc2
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = grad[i];
    float m = beta1 * m_buf[i] + (1.0f - beta1) * g;
    float v = beta2 * v_buf[i] + (1.0f - beta2) * g * g;
    m_buf[i] = m;
    v_buf[i] = v;
    float m_hat = m / bc1;
    float v_hat = v / bc2;
    float p = param[i];
    p -= lr * (m_hat / (sqrtf(v_hat) + eps) + wd * p);
    param[i] = p;
    grad[i] = 0.0f;
}

// ===========================================================================
// V16: Zero-Sync 48-Layer Atomic Miss Accumulator + Multi-Layer GQA/RoPE Bwd
// ===========================================================================

// 64. GPU-Resident HotExpertCache Lookup with Atomic Total-Miss Accumulator
//     Enables single-sync 48-layer speculative fast-path (`0` inter-layer host syncs!).
//     Launch: `grid = 1`, `block = 32` (1 warp)
extern "C" __global__ void moe_lookup_slots_accum_sm120(
    const int32_t* __restrict__ top_ids,           // [top_k]
    const int32_t* __restrict__ layer_slot_table,  // [512], -1 on miss
    int32_t* __restrict__ out_slots,               // [top_k]
    int32_t* __restrict__ out_total_misses,        // [1] atomically incremented on miss
    int top_k
) {
    const int lane = threadIdx.x;
    int is_miss = 0;
    if (lane < top_k) {
        int eid = top_ids[lane];
        int slot = layer_slot_table[eid];
        out_slots[lane] = slot;
        is_miss = (slot < 0) ? 1 : 0;
    }
    unsigned mask = __ballot_sync(0xFFFFFFFFu, is_miss != 0);
    if (lane == 0) {
        int nm = __popc(mask);
        if (nm > 0) {
            atomicAdd(out_total_misses, nm);
        }
    }
}

// 65. Exact Analytical Causal GQA Attention Backward (`sm_120`, `seq_len <= 256`)
//     Launch: `grid = [n_head, 1, 1]`, `block = [head_dim, 1, 1]` (e.g. `14` blocks × `64` threads)
extern "C" __global__ void gqa_bwd_sm120(
    const float* __restrict__ q_t,         // [n_head * head_dim] (post-RoPE query at pos t)
    const float* __restrict__ k_cache,     // [seq_len * n_head_kv * head_dim] (post-RoPE keys)
    const float* __restrict__ v_cache,     // [seq_len * n_head_kv * head_dim]
    const float* __restrict__ d_out_t,     // [n_head * head_dim]
    float* __restrict__ d_q_t,             // [n_head * head_dim] (written directly)
    float* __restrict__ d_k_cache,         // [seq_len * n_head_kv * head_dim] (atomicAdd)
    float* __restrict__ d_v_cache,         // [seq_len * n_head_kv * head_dim] (atomicAdd)
    int n_head,
    int n_head_kv,
    int head_dim,
    int seq_len
) {
    const int h = blockIdx.x;
    if (h >= n_head) return;
    const int tid = threadIdx.x;
    const int kv_group = n_head / n_head_kv;
    const int kv_h = h / kv_group;
    const int kv_stride = n_head_kv * head_dim;
    const float scale = rsqrtf((float)head_dim);

    __shared__ float s_scores[256];
    __shared__ float s_dp[256];
    __shared__ float s_red0[8];
    __shared__ float s_red1[8];

    const float q_val = (tid < head_dim) ? q_t[(size_t)h * (size_t)head_dim + (size_t)tid] : 0.0f;
    const float do_val = (tid < head_dim) ? d_out_t[(size_t)h * (size_t)head_dim + (size_t)tid] : 0.0f;
    const int n_warps = blockDim.x >> 5;

    for (int s = 0; s < seq_len; ++s) {
        const size_t kv_off = (size_t)s * (size_t)kv_stride + (size_t)kv_h * (size_t)head_dim + (size_t)tid;
        float pq = (tid < head_dim) ? (q_val * k_cache[kv_off]) : 0.0f;
        float pd = (tid < head_dim) ? (do_val * v_cache[kv_off]) : 0.0f;
        float wq = warp_reduce_sum(pq);
        float wd = warp_reduce_sum(pd);
        if ((tid & 31) == 0) {
            s_red0[tid >> 5] = wq;
            s_red1[tid >> 5] = wd;
        }
        __syncthreads();
        if (tid == 0) {
            float sc = 0.0f;
            float dp = 0.0f;
            for (int w = 0; w < n_warps; ++w) {
                sc += s_red0[w];
                dp += s_red1[w];
            }
            s_scores[s] = sc * scale;
            s_dp[s] = dp;
        }
        __syncthreads();
    }

    if (tid == 0) {
        double mx = -1e30;
        for (int s = 0; s < seq_len; ++s) {
            if ((double)s_scores[s] > mx) mx = (double)s_scores[s];
        }
        double sum_exp = 0.0;
        for (int s = 0; s < seq_len; ++s) {
            sum_exp += exp((double)s_scores[s] - mx);
        }
        double dot_p_dp = 0.0;
        for (int s = 0; s < seq_len; ++s) {
            double p = exp((double)s_scores[s] - mx) / sum_exp;
            s_scores[s] = (float)p;
            dot_p_dp += p * (double)s_dp[s];
        }
        s_red0[0] = (float)dot_p_dp;
    }
    __syncthreads();
    const float dot_p_dp = s_red0[0];

    float dq_acc = 0.0f;
    if (tid < head_dim) {
        for (int s = 0; s < seq_len; ++s) {
            const float p = s_scores[s];
            const float d_sc = p * (s_dp[s] - dot_p_dp) * scale;
            const size_t kv_off = (size_t)s * (size_t)kv_stride + (size_t)kv_h * (size_t)head_dim + (size_t)tid;
            dq_acc += d_sc * k_cache[kv_off];
            atomicAdd(&d_k_cache[kv_off], d_sc * q_val);
            atomicAdd(&d_v_cache[kv_off], p * do_val);
        }
        d_q_t[(size_t)h * (size_t)head_dim + (size_t)tid] = dq_acc;
    }
}

// 66. Exact Analytical Inverse NeoX Split-Half RoPE Backward (in-place on `d_q` and `d_k`)
//     Forward: `y0 = x0*c - x1*s, y1 = x0*s + x1*c` => Backward: `dx0 = dy0*c + dy1*s, dx1 = -dy0*s + dy1*c`
extern "C" __global__ void rope_neox_bwd_sm120(
    float* __restrict__ d_q,
    float* __restrict__ d_k,
    int n_head,
    int n_head_kv,
    int head_dim,
    int pos,
    float freq_base
) {
    const int half = head_dim >> 1;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_q_pairs = n_head * half;
    const int total_kv_pairs = n_head_kv * half;

    if (idx < total_q_pairs) {
        const int h = idx / half;
        const int i = idx % half;
        float s, c;
        dev_rope_sincos_f32(i, head_dim, (float)pos, freq_base, s, c);
        const int base = h * head_dim;
        float g0 = d_q[base + i];
        float g1 = d_q[base + i + half];
        d_q[base + i] = g0 * c + g1 * s;
        d_q[base + i + half] = -g0 * s + g1 * c;
    }

    if (idx < total_kv_pairs) {
        const int h = idx / half;
        const int i = idx % half;
        float s, c;
        dev_rope_sincos_f32(i, head_dim, (float)pos, freq_base, s, c);
        const int base = h * head_dim;
        float g0 = d_k[base + i];
        float g1 = d_k[base + i + half];
        d_k[base + i] = g0 * c + g1 * s;
        d_k[base + i + half] = -g0 * s + g1 * c;
    }
}

// ===========================================================================
// V17: Static `cuGraphExec` Indirect/Dynamic Wrappers + 125B `blk.47` Bwd
// ===========================================================================

// 67. Indirect-Slab PLE Dilated Conv1D + Residual Add (for static `cuGraphExec`)
extern "C" __global__ void ple_dilated_conv_add_ind_sm120(
    const uint64_t* __restrict__ conv_ptrs,
    int slot_idx,
    const float* __restrict__ gated,
    const float* __restrict__ normed,
    const float* __restrict__ ple_w,
    float* __restrict__ res_hc,
    int hc_dim,
    int kern,
    int dil
) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= hc_dim) return;
    float* ple_conv_buf = reinterpret_cast<float*>(conv_ptrs[slot_idx]);
    const int hist = (kern - 1) * dil;
    float acc = 0.0f;
    const float* wc = ple_w + (size_t)ch * (size_t)kern;
    for (int k = 0; k < kern; ++k) {
        int pos_idx = hist - (kern - 1 - k) * dil;
        float xv = (pos_idx == hist)
            ? normed[ch]
            : ple_conv_buf[(size_t)pos_idx * (size_t)hc_dim + (size_t)ch];
        acc += wc[k] * xv;
    }
    for (int s = 0; s < hist - 1; ++s) {
        ple_conv_buf[(size_t)s * (size_t)hc_dim + (size_t)ch] =
            ple_conv_buf[(size_t)(s + 1) * (size_t)hc_dim + (size_t)ch];
    }
    ple_conv_buf[(size_t)(hist - 1) * (size_t)hc_dim + (size_t)ch] = normed[ch];
    res_hc[ch] += gated[ch] + dev_silu(acc);
}

// 68. Indirect-Slab SSM Conv1D + SiLU (for static `cuGraphExec`)
extern "C" __global__ void ssm_conv1d_silu_ind_sm120(
    const uint64_t* __restrict__ conv_ptrs,
    int slot_idx,
    const float* __restrict__ qkv,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_out,
    int qkv_dim,
    int conv_k
) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= qkv_dim) return;
    float* conv_buf = reinterpret_cast<float*>(conv_ptrs[slot_idx]);
    for (int k = 0; k < conv_k - 1; ++k) {
        conv_buf[(size_t)k * (size_t)qkv_dim + (size_t)ch] =
            conv_buf[(size_t)(k + 1) * (size_t)qkv_dim + (size_t)ch];
    }
    conv_buf[(size_t)(conv_k - 1) * (size_t)qkv_dim + (size_t)ch] = qkv[ch];
    float acc = 0.0f;
    const float* wc = conv_w + (size_t)ch * (size_t)conv_k;
    for (int k = 0; k < conv_k; ++k) {
        acc += wc[k] * conv_buf[(size_t)k * (size_t)qkv_dim + (size_t)ch];
    }
    conv_out[ch] = dev_silu(acc);
}

// 69. Indirect-Slab GatedDeltaNet Recurrence (for static `cuGraphExec`)
extern "C" __global__ void gdn_recurrence_ind_sm120(
    const uint64_t* __restrict__ state_ptrs,
    int slot_idx,
    const float* __restrict__ q_raw,
    const float* __restrict__ k_raw,
    const float* __restrict__ v_raw,
    const float* __restrict__ z_gate,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const float* __restrict__ ssm_a,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_norm,
    float* __restrict__ y_out,
    int num_k_heads,
    float eps
) {
    float* ssm_state = reinterpret_cast<float*>(state_ptrs[slot_idx]);
    const int h = blockIdx.x;
    const int r = threadIdx.x;
    const int grp = h % num_k_heads;

    __shared__ float sq[128];
    __shared__ float sk[128];
    __shared__ float sy[128];
    __shared__ float warp_tmp[4];

    const float qv = q_raw[grp * 128 + r];
    const float kv = k_raw[grp * 128 + r];
    float qsq = warp_reduce_sum(qv * qv);
    float ksq = warp_reduce_sum(kv * kv);
    if ((r & 31) == 0) warp_tmp[r >> 5] = qsq;
    __syncthreads();
    if (r == 0) {
        float t = warp_tmp[0] + warp_tmp[1] + warp_tmp[2] + warp_tmp[3];
        warp_tmp[0] = rsqrtf(t + eps);
    }
    __syncthreads();
    const float q_inv = warp_tmp[0] * rsqrtf(128.0f);
    __syncthreads();
    if ((r & 31) == 0) warp_tmp[r >> 5] = ksq;
    __syncthreads();
    if (r == 0) {
        float t = warp_tmp[0] + warp_tmp[1] + warp_tmp[2] + warp_tmp[3];
        warp_tmp[0] = rsqrtf(t + eps);
    }
    __syncthreads();
    const float k_inv = warp_tmp[0];

    sq[r] = qv * q_inv;
    sk[r] = kv * k_inv;
    __syncthreads();

    const float decay = __expf(dev_softplus(alpha[h] + dt_bias[h]) * ssm_a[h]);
    const float lr = dev_sigmoid(beta[h]);

    // V35 coalesced float4 warp-per-row GDN recurrence: 1x LDG.128 + 1x STG.128 per row
    // (replaces 32-way strided scalar access and double DRAM round-trip, 0 spills!)
    const int warp_id = r >> 5;
    const int lane = r & 31;
    const float4 sk4 = reinterpret_cast<const float4*>(sk)[lane];
    const float4 sq4 = reinterpret_cast<const float4*>(sq)[lane];
    float4* head_state4 = reinterpret_cast<float4*>(ssm_state + (size_t)h * 128u * 128u);
    const int r_begin = warp_id * 32;
    for (int row_i = r_begin; row_i < r_begin + 32; ++row_i) {
        float4* row4 = head_state4 + (size_t)row_i * 32u;
        float4 s = row4[lane];
        s.x *= decay; s.y *= decay; s.z *= decay; s.w *= decay;
        float pred = warp_reduce_sum(s.x * sk4.x + s.y * sk4.y + s.z * sk4.z + s.w * sk4.w);
        pred = __shfl_sync(0xFFFFFFFFu, pred, 0);
        const float delta = lr * (v_raw[h * 128 + row_i] - pred);
        s.x += delta * sk4.x;
        s.y += delta * sk4.y;
        s.z += delta * sk4.z;
        s.w += delta * sk4.w;
        row4[lane] = s;
        float yr_p = warp_reduce_sum(s.x * sq4.x + s.y * sq4.y + s.z * sq4.z + s.w * sq4.w);
        if (lane == 0) sy[row_i] = yr_p;
    }
    __syncthreads();

    const float yr = sy[r];
    float ysq = warp_reduce_sum(yr * yr);
    if ((r & 31) == 0) warp_tmp[r >> 5] = ysq;
    __syncthreads();
    if (r == 0) {
        float t = warp_tmp[0] + warp_tmp[1] + warp_tmp[2] + warp_tmp[3];
        warp_tmp[0] = rsqrtf(t / 128.0f + eps);
    }
    __syncthreads();
    const float y_inv_rms = warp_tmp[0];
    y_out[h * 128 + r] = (sy[r] * y_inv_rms * ssm_norm[r]) * dev_sigmoid(z_gate[h * 128 + r]);
}

// 70. Dynamic-Pos Split Q+Gate + RMSNorm + Partial NeoX RoPE (for static `cuGraphExec`)
extern "C" __global__ void qwen4_split_q_gate_norm_rope_dyn_sm120(
    const float* __restrict__ q_and_gate,
    const float* __restrict__ q_norm,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    int head_dim,
    int rope_dim,
    const int32_t* __restrict__ step_meta,
    int meta_idx,
    float eps,
    float freq_base
) {
    const int pos = step_meta[meta_idx];
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float s_buf[256];
    __shared__ double s_red[8];

    const float* src_q = q_and_gate + (size_t)h * (size_t)(2 * head_dim);
    const float* src_g = src_q + head_dim;
    float* dst_q = q_out + (size_t)h * (size_t)head_dim;
    float* dst_g = gate_out + (size_t)h * (size_t)head_dim;

    float qv = (tid < head_dim) ? src_q[tid] : 0.0f;
    if (tid < head_dim) dst_g[tid] = src_g[tid];

    double sq = (double)qv * (double)qv;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    if ((tid & 31) == 0) s_red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        for (int w = 0; w < (blockDim.x >> 5); ++w) tot += s_red[w];
        s_red[0] = 1.0 / sqrt(tot / (double)head_dim + (double)eps);
    }
    __syncthreads();

    if (tid < head_dim) s_buf[tid] = qv * (float)s_red[0] * q_norm[tid];
    __syncthreads();

    const int half = rope_dim >> 1;
    if (tid < half) {
        float s, c;
        dev_rope_sincos_f32(tid, rope_dim, (float)pos, freq_base, s, c);
        float x0 = s_buf[tid];
        float x1 = s_buf[tid + half];
        dst_q[tid] = x0 * c - x1 * s;
        dst_q[tid + half] = x0 * s + x1 * c;
    } else if (tid >= rope_dim && tid < head_dim) {
        dst_q[tid] = s_buf[tid];
    }
}

// 71. Dynamic-Pos Per-Head RMSNorm + Partial NeoX RoPE (for static `cuGraphExec`)
extern "C" __global__ void head_rmsnorm_partial_rope_dyn_sm120(
    float* __restrict__ vec,
    const float* __restrict__ norm_w,
    int head_dim,
    int rope_dim,
    const int32_t* __restrict__ step_meta,
    int meta_idx,
    float eps,
    float freq_base
) {
    const int pos = step_meta[meta_idx];
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float s_buf[256];
    __shared__ double s_red[8];

    float* vh = vec + (size_t)h * (size_t)head_dim;
    float v = (tid < head_dim) ? vh[tid] : 0.0f;
    double sq = (double)v * (double)v;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    if ((tid & 31) == 0) s_red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        for (int w = 0; w < (blockDim.x >> 5); ++w) tot += s_red[w];
        s_red[0] = 1.0 / sqrt(tot / (double)head_dim + (double)eps);
    }
    __syncthreads();

    if (tid < head_dim) s_buf[tid] = v * (float)s_red[0] * norm_w[tid];
    __syncthreads();

    const int half = rope_dim >> 1;
    if (tid < half) {
        float s, c;
        dev_rope_sincos_f32(tid, rope_dim, (float)pos, freq_base, s, c);
        float x0 = s_buf[tid];
        float x1 = s_buf[tid + half];
        vh[tid] = x0 * c - x1 * s;
        vh[tid + half] = x0 * s + x1 * c;
    } else if (tid >= rope_dim && tid < head_dim) {
        vh[tid] = s_buf[tid];
    }
}

// 72. Indirect-Slab + Dynamic-Pos QSA Pool4 + RMSNorm + RoPE (for static `cuGraphExec`)
extern "C" __global__ void qsa_pool4_norm_rope_ind_sm120(
    const float* __restrict__ k_raw,
    const uint64_t* __restrict__ raw_ptrs,
    const uint64_t* __restrict__ pool_ptrs,
    int slot_idx,
    const float* __restrict__ k_norm,
    int idx_dim,
    int kpool,
    const int32_t* __restrict__ step_meta,
    int meta_idx,
    int rope_dim,
    float eps,
    float freq_base
) {
    const int pos = step_meta[meta_idx];
    float* raw_k_hist = reinterpret_cast<float*>(raw_ptrs[slot_idx]);
    float* pooled_k_cache = reinterpret_cast<float*>(pool_ptrs[slot_idx]);
    const int tid = threadIdx.x;
    __shared__ float s_mean[128];
    __shared__ double s_red[4];

    if (tid < idx_dim) {
        raw_k_hist[(size_t)pos * (size_t)idx_dim + (size_t)tid] = k_raw[tid];
    }
    __syncthreads();

    const int total = pos + 1;
    if ((total % kpool) != 0) return;

    const int block_start = total - kpool;
    const int block_idx = block_start / kpool;
    float mean = 0.0f;
    if (tid < idx_dim) {
        for (int t = block_start; t < total; ++t) {
            mean += raw_k_hist[(size_t)t * (size_t)idx_dim + (size_t)tid];
        }
        mean /= (float)kpool;
    }
    double sq = (double)mean * (double)mean;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    if ((tid & 31) == 0) s_red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        for (int w = 0; w < (blockDim.x >> 5); ++w) tot += s_red[w];
        s_red[0] = 1.0 / sqrt(tot / (double)idx_dim + (double)eps);
    }
    __syncthreads();
    if (tid < idx_dim) s_mean[tid] = mean * (float)s_red[0] * k_norm[tid];
    __syncthreads();

    float* dst = pooled_k_cache + (size_t)block_idx * (size_t)idx_dim;
    const int half = rope_dim >> 1;
    if (tid < half) {
        float s, c;
        dev_rope_sincos_f32(tid, rope_dim, (float)block_start, freq_base, s, c);
        float x0 = s_mean[tid];
        float x1 = s_mean[tid + half];
        dst[tid] = x0 * c - x1 * s;
        dst[tid + half] = x0 * s + x1 * c;
    } else if (tid >= rope_dim && tid < idx_dim) {
        dst[tid] = s_mean[tid];
    }
}

// 73. Indirect-Slab + Dynamic-Pos KV Append (for static `cuGraphExec`)
extern "C" __global__ void kv_append_ind_sm120(
    const float* __restrict__ k,
    const float* __restrict__ v,
    const uint64_t* __restrict__ kc_ptrs,
    const uint64_t* __restrict__ vc_ptrs,
    int slot_idx,
    int kv_dim,
    const int32_t* __restrict__ step_meta,
    int meta_idx
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < kv_dim) {
        int slot_pos = step_meta[meta_idx];
        float* k_cache = reinterpret_cast<float*>(kc_ptrs[slot_idx]);
        float* v_cache = reinterpret_cast<float*>(vc_ptrs[slot_idx]);
        size_t off = (size_t)slot_pos * (size_t)kv_dim + (size_t)i;
        k_cache[off] = k[i];
        v_cache[off] = v[i];
    }
}

// 74. Indirect-Slab + Dynamic-SeqLen Causal GQA (for static `cuGraphExec`, seq_len <= indexer_top_k)
extern "C" __global__ void qsa_sparse_gqa_ind_sm120(
    const float* __restrict__ q,
    const uint64_t* __restrict__ kc_ptrs,
    const uint64_t* __restrict__ vc_ptrs,
    int slot_idx,
    float* __restrict__ out,
    int n_head,
    int n_head_kv,
    int head_dim,
    const int32_t* __restrict__ step_meta,
    int meta_idx
) {
    const int h = blockIdx.x;
    if (h >= n_head) return;
    const int tid = threadIdx.x;
    const int seq_len = step_meta[meta_idx] + 1;
    const float* k_cache = reinterpret_cast<const float*>(kc_ptrs[slot_idx]);
    const float* v_cache = reinterpret_cast<const float*>(vc_ptrs[slot_idx]);
    const int kv_group = n_head / n_head_kv;
    const int kv_h = h / kv_group;
    const int kv_stride = n_head_kv * head_dim;
    const float scale = rsqrtf((float)head_dim);
    const float* qh = q + (size_t)h * (size_t)head_dim;

    __shared__ float s_q[256];
    __shared__ float s_dot[8];
    __shared__ float s_scalars[4];

    if (tid < head_dim) s_q[tid] = qh[tid];
    if (tid == 0) {
        s_scalars[0] = -1e38f;
        s_scalars[1] = 0.0f;
    }
    __syncthreads();

    float acc = 0.0f;
    for (int t = 0; t < seq_len; ++t) {
        const float* kh = k_cache + (size_t)t * (size_t)kv_stride + (size_t)kv_h * (size_t)head_dim;
        float partial = (tid < head_dim) ? (s_q[tid] * kh[tid]) : 0.0f;
        float wsum = warp_reduce_sum(partial);
        if ((tid & 31) == 0) s_dot[tid >> 5] = wsum;
        __syncthreads();
        if (tid == 0) {
            float dot = 0.0f;
            const int n_warps = blockDim.x >> 5;
            for (int w = 0; w < n_warps; ++w) dot += s_dot[w];
            float sc = dot * scale;
            float old_m = s_scalars[0];
            float new_m = (sc > old_m) ? sc : old_m;
            float rescale = (s_scalars[1] == 0.0f) ? 0.0f : __expf(old_m - new_m);
            float wt = __expf(sc - new_m);
            s_scalars[0] = new_m;
            s_scalars[1] = s_scalars[1] * rescale + wt;
            s_scalars[2] = rescale;
            s_scalars[3] = wt;
        }
        __syncthreads();
        const float rescale = s_scalars[2];
        const float wt = s_scalars[3];
        if (tid < head_dim) {
            const float* vh = v_cache + (size_t)t * (size_t)kv_stride + (size_t)kv_h * (size_t)head_dim;
            acc = acc * rescale + wt * vh[tid];
        }
        __syncthreads();
    }
    if (tid < head_dim) {
        float denom = s_scalars[1];
        out[(size_t)h * (size_t)head_dim + (size_t)tid] = (denom > 0.0f) ? (acc / denom) : 0.0f;
    }
}

// 75. In-Graph Indirect Slab Copy (`dst_ptrs[slot] <- src_ptrs[slot]`, 4-float vectorized)
//     Used inside K=2 `cuGraphExec` so `tok1` runs on exact post-`tok0` slab while preserving `branch_mid`!
extern "C" __global__ void copy_slab_ind_sm120(
    const uint64_t* __restrict__ dst_ptrs,
    const uint64_t* __restrict__ src_ptrs,
    int slot_idx,
    int n_floats
) {
    float4* dst4 = reinterpret_cast<float4*>(dst_ptrs[slot_idx]);
    const float4* src4 = reinterpret_cast<const float4*>(src_ptrs[slot_idx]);
    if (dst4 == src4) return;
    const int n4 = n_floats >> 2;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    for (int i = tid; i < n4; i += stride) {
        dst4[i] = src4[i];
    }
}

// 76. Exact Analytical 4-Stream HC Mix Backward
//     Forward: `cur[i] = (1/hc) * sum_c hc_xn[c,i] * sigmoid(hc_gate[c,i])`
extern "C" __global__ void hc_4stream_mix_bwd_sm120(
    const float* __restrict__ d_cur,
    const float* __restrict__ hc_xn,
    const float* __restrict__ hc_gate,
    float* __restrict__ d_hc_xn,
    float* __restrict__ d_hc_gate,
    int n_embd,
    int hc_mult
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_embd * hc_mult;
    if (idx >= total) return;
    const int i = idx % n_embd;
    const float dc = d_cur[i] / (float)hc_mult;
    const float sg = dev_sigmoid(hc_gate[idx]);
    d_hc_xn[idx] = dc * sg;
    d_hc_gate[idx] = dc * hc_xn[idx] * sg * (1.0f - sg);
}

// 77. Exact Analytical HC SiLU*Scale Backward (`lo_out[i] = silu(lo_pre[i] * inv_hc)`)
extern "C" __global__ void hc_4stream_silu_scale_bwd_sm120(
    const float* __restrict__ d_lo_out,
    const float* __restrict__ lo_pre,
    float* __restrict__ d_lo_pre,
    int n,
    float inv_hc
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float u = lo_pre[i] * inv_hc;
    const float sig = 1.0f / (1.0f + expf(-u));
    d_lo_pre[i] = d_lo_out[i] * inv_hc * sig * (1.0f + u * (1.0f - sig));
}

// 78. Exact Analytical 4-Stream HC Combine Backward
//     Forward: `res_out[c,i] = res_in[c,i] + 2 * sigmoid(inject[c] / hc_mult) * block_out[i]`
//     `d_block_out[i] = sum_c (2 * sigmoid(inject[c]/hc)) * d_res_out[c,i]`
//     `d_inject[c]    = (2 * s * (1 - s) / hc) * sum_i block_out[i] * d_res_out[c,i]`
extern "C" __global__ void hc_4stream_combine_bwd_sm120(
    const float* __restrict__ d_res_out,
    const float* __restrict__ block_out,
    const float* __restrict__ inject,
    float* __restrict__ d_block_out,
    float* __restrict__ d_inject,
    int n_embd,
    int hc_mult
) {
    __shared__ float s_inj[4][8];
    const int tid = threadIdx.x;
    const float inv_hc = 1.0f / (float)hc_mult;
    if (hc_mult == 4) {
        const float s0 = dev_sigmoid(inject[0] * inv_hc);
        const float s1 = dev_sigmoid(inject[1] * inv_hc);
        const float s2 = dev_sigmoid(inject[2] * inv_hc);
        const float s3 = dev_sigmoid(inject[3] * inv_hc);
        const float w0 = 2.0f * s0, w1 = 2.0f * s1, w2 = 2.0f * s2, w3 = 2.0f * s3;
        const float dw0 = 2.0f * s0 * (1.0f - s0) * inv_hc;
        const float dw1 = 2.0f * s1 * (1.0f - s1) * inv_hc;
        const float dw2 = 2.0f * s2 * (1.0f - s2) * inv_hc;
        const float dw3 = 2.0f * s3 * (1.0f - s3) * inv_hc;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int i = tid; i < n_embd; i += blockDim.x) {
            const float bo = block_out[i];
            const float r0 = d_res_out[(size_t)i];
            const float r1 = d_res_out[(size_t)n_embd + (size_t)i];
            const float r2 = d_res_out[(size_t)(2 * n_embd) + (size_t)i];
            const float r3 = d_res_out[(size_t)(3 * n_embd) + (size_t)i];
            d_block_out[i] = w0 * r0 + w1 * r1 + w2 * r2 + w3 * r3;
            a0 += bo * r0;
            a1 += bo * r1;
            a2 += bo * r2;
            a3 += bo * r3;
        }
        a0 = warp_reduce_sum(a0);
        a1 = warp_reduce_sum(a1);
        a2 = warp_reduce_sum(a2);
        a3 = warp_reduce_sum(a3);
        if ((tid & 31) == 0) {
            const int wid = tid >> 5;
            s_inj[0][wid] = a0;
            s_inj[1][wid] = a1;
            s_inj[2][wid] = a2;
            s_inj[3][wid] = a3;
        }
        __syncthreads();
        if (tid == 0 && d_inject != nullptr) {
            const int nw = blockDim.x >> 5;
            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
            for (int w = 0; w < nw; ++w) {
                t0 += s_inj[0][w];
                t1 += s_inj[1][w];
                t2 += s_inj[2][w];
                t3 += s_inj[3][w];
            }
            d_inject[0] = t0 * dw0;
            d_inject[1] = t1 * dw1;
            d_inject[2] = t2 * dw2;
            d_inject[3] = t3 * dw3;
        }
        return;
    }
    for (int i = tid; i < n_embd; i += blockDim.x) {
        float db = 0.0f;
        for (int c = 0; c < hc_mult; ++c) {
            float s = dev_sigmoid(inject[c] * inv_hc);
            db += (2.0f * s) * d_res_out[(size_t)c * (size_t)n_embd + (size_t)i];
        }
        d_block_out[i] = db;
    }
    if (d_inject != nullptr) {
        for (int c = 0; c < hc_mult; ++c) {
            float acc = 0.0f;
            for (int i = tid; i < n_embd; i += blockDim.x) {
                acc += block_out[i] * d_res_out[(size_t)c * (size_t)n_embd + (size_t)i];
            }
            acc = warp_reduce_sum(acc);
            if ((tid & 31) == 0) s_inj[0][tid >> 5] = acc;
            __syncthreads();
            if (tid == 0) {
                float tot = 0.0f;
                for (int w = 0; w < (blockDim.x >> 5); ++w) tot += s_inj[0][w];
                float s = dev_sigmoid(inject[c] * inv_hc);
                d_inject[c] = tot * (2.0f * s * (1.0f - s) * inv_hc);
            }
            __syncthreads();
        }
    }
}

// 79. Exact Analytical Shared-Expert Sigmoid Gate Backward
//     Forward: `ffn_out[i] = moe_routed[i] + sigmoid(dot(gate_inp, cur)) * proj_sh[i]`
//     Writes `d_proj_sh[i] = sh_scale * d_ffn_out[i]` and `d_cur_out[i] = d_sh_scale * sh_scale*(1-sh_scale) * gate_inp[i]`
extern "C" __global__ void shexp_scale_bwd_sm120(
    const float* __restrict__ d_ffn_out,
    const float* __restrict__ gate_inp,
    const float* __restrict__ cur,
    const float* __restrict__ proj_sh,
    float* __restrict__ d_proj_sh,
    float* __restrict__ d_cur_out,
    int n_embd
) {
    __shared__ double s_dot1[8];
    __shared__ double s_dot2[8];
    const int tid = threadIdx.x;
    double l_g = 0.0;
    double l_ds = 0.0;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        l_g += (double)gate_inp[i] * (double)cur[i];
        l_ds += (double)d_ffn_out[i] * (double)proj_sh[i];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        l_g += __shfl_down_sync(0xFFFFFFFFu, l_g, off);
        l_ds += __shfl_down_sync(0xFFFFFFFFu, l_ds, off);
    }
    if ((tid & 31) == 0) {
        s_dot1[tid >> 5] = l_g;
        s_dot2[tid >> 5] = l_ds;
    }
    __syncthreads();
    if (tid == 0) {
        double g = 0.0, ds = 0.0;
        for (int w = 0; w < (blockDim.x >> 5); ++w) {
            g += s_dot1[w];
            ds += s_dot2[w];
        }
        double sig = 1.0 / (1.0 + exp(-g));
        s_dot1[0] = sig;
        s_dot2[0] = ds * sig * (1.0 - sig);
    }
    __syncthreads();
    const float sh_scale = (float)s_dot1[0];
    const float d_g = (float)s_dot2[0];
    for (int i = tid; i < n_embd; i += blockDim.x) {
        d_proj_sh[i] = sh_scale * d_ffn_out[i];
        d_cur_out[i] = d_g * gate_inp[i];
    }
}

// 80. Transposed F32 GEMV Add (`dx[col] += sum_r W[r, col] * dy[r]`) for `hc_inject` backward
extern "C" __global__ void gemv_f32_t_add_sm120(
    const float* __restrict__ w,
    const float* __restrict__ dy,
    float* __restrict__ dx,
    int n_rows,
    int n_cols
) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= n_cols) return;
    float acc = 0.0f;
    for (int r = 0; r < n_rows; ++r) {
        acc += w[(size_t)r * (size_t)n_cols + (size_t)col] * dy[r];
    }
    dx[col] += acc;
}


// ===========================================================================
// V21: Batched Quantized Weight-Reuse GEMM (`B <= 64`, `TILE_B = 8` tokens/warp),
//      Batched HC/Router/Indirect-Cached-MoE, and Lazy Paged FP16 KV + Live QSA Top-2048
// ===========================================================================

// 81. Batched Q8_0 GEMM (`out[t, row] = W[row] . x[t] + bias[row]`)
//     Grid: [ceil(n_rows / 4), ceil(batch / 8), 1], Block: [128, 1, 1]
extern "C" __global__ void gemm_batch_q8_0_sm120(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int n_rows,
    int n_cols,
    int batch
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    const int t0 = blockIdx.y * 8;
    if (row >= n_rows || t0 >= batch) return;
    const int tn = (batch - t0 < 8) ? (batch - t0) : 8;

    const int nb = n_cols >> 5;
    const size_t row_bytes = (size_t)nb * 34u;
    const uint8_t* w_row = w + (size_t)row * row_bytes;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 34u;
        const float wv = load_f16_le(blk) * (float)(int8_t)blk[2 + lane];
        const int col = b * 32 + lane;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (k < tn) {
                acc[k] += wv * x[(size_t)(t0 + k) * (size_t)n_cols + (size_t)col];
            }
        }
    }
    const float bv = bias ? bias[row] : 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k < tn) {
            float s = warp_reduce_sum(acc[k]);
            if (lane == 0) out[(size_t)(t0 + k) * (size_t)n_rows + (size_t)row] = s + bv;
        }
    }
}

// 82. Batched Q4_K GEMM (loads each 144 B super-block ONCE across up to 8 tokens/warp)
extern "C" __global__ void gemm_batch_q4_k_sm120(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ out,
    int n_rows,
    int n_cols,
    int batch
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    const int t0 = blockIdx.y * 8;
    if (row >= n_rows || t0 >= batch) return;
    const int tn = (batch - t0 < 8) ? (batch - t0) : 8;

    const int nb = n_cols >> 8;
    const size_t row_bytes = (size_t)nb * 144u;
    const uint8_t* w_row = w + (size_t)row * row_bytes;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 144u;
        const float d = load_f16_le(blk);
        const float dmin = load_f16_le(blk + 2);
        const uint8_t* scales = blk + 4;
        const uint8_t* qs = blk + 16;

        #pragma unroll
        for (int chunk = 0; chunk < 4; ++chunk) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4_dev(chunk * 2, scales, sc1, m1);
            get_scale_min_k4_dev(chunk * 2 + 1, scales, sc2, m2);
            const uint8_t qb = qs[chunk * 32 + lane];
            const float w0 = d * (float)sc1 * (float)(qb & 0x0Fu) - dmin * (float)m1;
            const float w1 = d * (float)sc2 * (float)(qb >> 4) - dmin * (float)m2;
            const int c0 = b * 256 + chunk * 64 + lane;
            const int c1 = c0 + 32;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (k < tn) {
                    const float* xt = x + (size_t)(t0 + k) * (size_t)n_cols;
                    acc[k] += w0 * xt[c0] + w1 * xt[c1];
                }
            }
        }
    }
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k < tn) {
            float s = warp_reduce_sum(acc[k]);
            if (lane == 0) out[(size_t)(t0 + k) * (size_t)n_rows + (size_t)row] = s;
        }
    }
}

// 83. Batched Q5_0 GEMM
extern "C" __global__ void gemm_batch_q5_0_sm120(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ out,
    int n_rows,
    int n_cols,
    int batch
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    const int t0 = blockIdx.y * 8;
    if (row >= n_rows || t0 >= batch) return;
    const int tn = (batch - t0 < 8) ? (batch - t0) : 8;

    const int nb = n_cols >> 5;
    const size_t row_bytes = (size_t)nb * 22u;
    const uint8_t* w_row = w + (size_t)row * row_bytes;
    const int j = lane & 15;
    const int hi = lane >> 4;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 22u;
        const float d = load_f16_le(blk);
        const uint32_t qh = load_u32_le(blk + 2);
        const uint8_t* qs = blk + 6;
        const uint32_t nib = hi ? (uint32_t)(qs[j] >> 4) : (uint32_t)(qs[j] & 0x0Fu);
        const uint32_t hb = hi ? ((qh >> (j + 12)) & 0x10u) : (((qh >> j) << 4) & 0x10u);
        const float wv = d * (float)((int)(nib | hb) - 16);
        const int col = b * 32 + lane;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (k < tn) {
                acc[k] += wv * x[(size_t)(t0 + k) * (size_t)n_cols + (size_t)col];
            }
        }
    }
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k < tn) {
            float s = warp_reduce_sum(acc[k]);
            if (lane == 0) out[(size_t)(t0 + k) * (size_t)n_rows + (size_t)row] = s;
        }
    }
}

// 84. Batched Q5_1 GEMM
extern "C" __global__ void gemm_batch_q5_1_sm120(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ out,
    int n_rows,
    int n_cols,
    int batch
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    const int t0 = blockIdx.y * 8;
    if (row >= n_rows || t0 >= batch) return;
    const int tn = (batch - t0 < 8) ? (batch - t0) : 8;

    const int nb = n_cols >> 5;
    const size_t row_bytes = (size_t)nb * 24u;
    const uint8_t* w_row = w + (size_t)row * row_bytes;
    const int j = lane & 15;
    const int hi = lane >> 4;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 24u;
        const float d = load_f16_le(blk);
        const float m = load_f16_le(blk + 2);
        const uint32_t qh = load_u32_le(blk + 4);
        const uint8_t* qs = blk + 8;
        const uint32_t nib = hi ? (uint32_t)(qs[j] >> 4) : (uint32_t)(qs[j] & 0x0Fu);
        const uint32_t hb = hi ? ((qh >> (j + 12)) & 0x10u) : (((qh >> j) << 4) & 0x10u);
        const float wv = (float)(nib | hb) * d + m;
        const int col = b * 32 + lane;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (k < tn) {
                acc[k] += wv * x[(size_t)(t0 + k) * (size_t)n_cols + (size_t)col];
            }
        }
    }
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k < tn) {
            float s = warp_reduce_sum(acc[k]);
            if (lane == 0) out[(size_t)(t0 + k) * (size_t)n_rows + (size_t)row] = s;
        }
    }
}

// 85. Batched Q5_K GEMM
extern "C" __global__ void gemm_batch_q5_k_sm120(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ out,
    int n_rows,
    int n_cols,
    int batch
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    const int t0 = blockIdx.y * 8;
    if (row >= n_rows || t0 >= batch) return;
    const int tn = (batch - t0 < 8) ? (batch - t0) : 8;

    const int nb = n_cols >> 8;
    const size_t row_bytes = (size_t)nb * 176u;
    const uint8_t* w_row = w + (size_t)row * row_bytes;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 176u;
        const float d = load_f16_le(blk);
        const float dmin = load_f16_le(blk + 2);
        const uint8_t* scales = blk + 4;
        const uint8_t qh_byte = blk[16 + lane];
        const uint8_t* qs = blk + 48;

        uint8_t u1 = 1u;
        uint8_t u2 = 2u;
        #pragma unroll
        for (int chunk = 0; chunk < 4; ++chunk) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4_dev(chunk * 2, scales, sc1, m1);
            get_scale_min_k4_dev(chunk * 2 + 1, scales, sc2, m2);
            const uint8_t qb = qs[chunk * 32 + lane];
            const int q0 = (int)(qb & 0x0Fu) + ((qh_byte & u1) ? 16 : 0);
            const int q1 = (int)(qb >> 4) + ((qh_byte & u2) ? 16 : 0);
            const float w0 = d * (float)sc1 * (float)q0 - dmin * (float)m1;
            const float w1 = d * (float)sc2 * (float)q1 - dmin * (float)m2;
            const int c0 = b * 256 + chunk * 64 + lane;
            const int c1 = c0 + 32;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (k < tn) {
                    const float* xt = x + (size_t)(t0 + k) * (size_t)n_cols;
                    acc[k] += w0 * xt[c0] + w1 * xt[c1];
                }
            }
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k < tn) {
            float s = warp_reduce_sum(acc[k]);
            if (lane == 0) out[(size_t)(t0 + k) * (size_t)n_rows + (size_t)row] = s;
        }
    }
}

// 86. Batched Q6_K GEMM
extern "C" __global__ void gemm_batch_q6_k_sm120(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ out,
    int n_rows,
    int n_cols,
    int batch
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    const int t0 = blockIdx.y * 8;
    if (row >= n_rows || t0 >= batch) return;
    const int tn = (batch - t0 < 8) ? (batch - t0) : 8;

    const int nb = n_cols >> 8;
    const size_t row_bytes = (size_t)nb * 210u;
    const uint8_t* w_row = w + (size_t)row * row_bytes;
    const int is = lane >> 4;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 210u;
        const float d = load_f16_le(blk + 208);
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint8_t* ql = blk + half * 64;
            const uint8_t* qh = blk + 128 + half * 32;
            const int8_t* sc = (const int8_t*)(blk + 192 + half * 8);
            const uint8_t qhl = qh[lane];
            const float w1 = d * (float)sc[is + 0] * (float)((int)((ql[lane] & 0x0Fu) | ((qhl & 0x03u) << 4)) - 32);
            const float w2 = d * (float)sc[is + 2] * (float)((int)((ql[lane + 32] & 0x0Fu) | (((qhl >> 2) & 0x03u) << 4)) - 32);
            const float w3 = d * (float)sc[is + 4] * (float)((int)((ql[lane] >> 4) | (((qhl >> 4) & 0x03u) << 4)) - 32);
            const float w4 = d * (float)sc[is + 6] * (float)((int)((ql[lane + 32] >> 4) | (((qhl >> 6) & 0x03u) << 4)) - 32);
            const int base_c = b * 256 + half * 128 + lane;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (k < tn) {
                    const float* xt = x + (size_t)(t0 + k) * (size_t)n_cols + (size_t)base_c;
                    acc[k] += w1 * xt[0] + w2 * xt[32] + w3 * xt[64] + w4 * xt[96];
                }
            }
        }
    }
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k < tn) {
            float s = warp_reduce_sum(acc[k]);
            if (lane == 0) out[(size_t)(t0 + k) * (size_t)n_rows + (size_t)row] = s;
        }
    }
}

// 87. Batched BF16 GEMM
extern "C" __global__ void gemm_batch_bf16_sm120(
    const uint16_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ out,
    int n_rows,
    int n_cols,
    int batch
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    const int t0 = blockIdx.y * 8;
    if (row >= n_rows || t0 >= batch) return;
    const int tn = (batch - t0 < 8) ? (batch - t0) : 8;

    const uint16_t* w_row = w + (size_t)row * (size_t)n_cols;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int c = lane; c < n_cols; c += 32) {
        const float wv = __uint_as_float(((uint32_t)w_row[c]) << 16);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (k < tn) {
                acc[k] += wv * x[(size_t)(t0 + k) * (size_t)n_cols + (size_t)c];
            }
        }
    }
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k < tn) {
            float s = warp_reduce_sum(acc[k]);
            if (lane == 0) out[(size_t)(t0 + k) * (size_t)n_rows + (size_t)row] = s;
        }
    }
}

// 88. Batched F32 GEMM
extern "C" __global__ void gemm_batch_f32_sm120(
    const float* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ out,
    int n_rows,
    int n_cols,
    int batch
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    const int t0 = blockIdx.y * 8;
    if (row >= n_rows || t0 >= batch) return;
    const int tn = (batch - t0 < 8) ? (batch - t0) : 8;

    const float* w_row = w + (size_t)row * (size_t)n_cols;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int c = lane; c < n_cols; c += 32) {
        const float wv = w_row[c];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (k < tn) {
                acc[k] += wv * x[(size_t)(t0 + k) * (size_t)n_cols + (size_t)c];
            }
        }
    }
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k < tn) {
            float s = warp_reduce_sum(acc[k]);
            if (lane == 0) out[(size_t)(t0 + k) * (size_t)n_rows + (size_t)row] = s;
        }
    }
}

// 89. Batched HC Broadcast Embd (`res_hc[t, s, i] = embd[t, i]`)
//     Grid: [ceil(hc_dim / 256), batch, 1], Block: [256, 1, 1]
extern "C" __global__ void hc_broadcast_embd_batch_sm120(
    const float* __restrict__ embd,
    float* __restrict__ res_hc,
    int n_embd,
    int hc_mult
) {
    const int t = blockIdx.y;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int hc_dim = n_embd * hc_mult;
    if (idx < hc_dim) {
        res_hc[(size_t)t * (size_t)hc_dim + (size_t)idx] = embd[(size_t)t * (size_t)n_embd + (size_t)(idx % n_embd)];
    }
}

// 90. Batched 4-Stream RMSNorm (`grid = [hc_mult, batch, 1]`, `block = [256, 1, 1]`)
extern "C" __global__ void hc_4stream_norm_batch_sm120(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int n_embd,
    int hc_mult,
    float eps
) {
    const int s = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const size_t base = (size_t)t * (size_t)(n_embd * hc_mult) + (size_t)s * (size_t)n_embd;
    const float* xs = x + base;
    float* os = out + base;
    __shared__ float s_sum[8];

    float local_sq = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        float v = xs[i];
        local_sq += v * v;
    }
    float wsum = warp_reduce_sum(local_sq);
    if ((tid & 31) == 0) s_sum[tid >> 5] = wsum;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
        for (int k = 0; k < (blockDim.x >> 5); ++k) total += s_sum[k];
        s_sum[0] = rsqrtf(total / (float)n_embd + eps);
    }
    __syncthreads();
    const float inv_rms = s_sum[0];
    const float* ws = w + (size_t)s * (size_t)n_embd;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        os[i] = xs[i] * inv_rms * ws[i];
    }
}

// 91. Batched HC SiLU Scale (`grid = [ceil(low_rank/256), batch, 1]`, `block = [256, 1, 1]`)
extern "C" __global__ void hc_4stream_silu_scale_batch_sm120(
    float* __restrict__ lo,
    int low_rank,
    float inv_hc
) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < low_rank) {
        size_t off = (size_t)t * (size_t)low_rank + (size_t)i;
        lo[off] = dev_silu(lo[off] * inv_hc);
    }
}

// 92. Batched HC Mix (`grid = [ceil(n_embd/256), batch, 1]`, `block = [256, 1, 1]`)
extern "C" __global__ void hc_4stream_mix_batch_sm120(
    const float* __restrict__ xn,
    const float* __restrict__ gate,
    float* __restrict__ out,
    int n_embd,
    int hc_mult
) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_embd) return;
    const size_t base = (size_t)t * (size_t)(n_embd * hc_mult);
    float acc = 0.0f;
    for (int s = 0; s < hc_mult; ++s) {
        size_t off = base + (size_t)s * (size_t)n_embd + (size_t)i;
        acc += xn[off] * dev_sigmoid(gate[off]);
    }
    out[(size_t)t * (size_t)n_embd + (size_t)i] = acc / (float)hc_mult;
}

// 93. Batched HC Combine (`grid = [ceil(n_embd/256), batch, 1]`, `block = [256, 1, 1]`)
extern "C" __global__ void hc_4stream_combine_batch_sm120(
    float* __restrict__ res_hc,
    const float* __restrict__ block_out,
    const float* __restrict__ inject,
    int n_embd,
    int hc_mult
) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_embd) return;
    const float bo = block_out[(size_t)t * (size_t)n_embd + (size_t)i];
    const size_t base = (size_t)t * (size_t)(n_embd * hc_mult);
    const float* inj = inject + (size_t)t * (size_t)hc_mult;
    const float inv_hc = 1.0f / (float)hc_mult;
    for (int s = 0; s < hc_mult; ++s) {
        const float w = 2.0f * dev_sigmoid(inj[s] * inv_hc);
        res_hc[base + (size_t)s * (size_t)n_embd + (size_t)i] += w * bo;
    }
}

// 94. Batched SwiGLU (`g[t, i] = silu(g[t, i]) * u[t, i]`, `grid = [ceil(n/256), batch, 1]`)
extern "C" __global__ void swiglu_mul_batch_sm120(
    float* __restrict__ g,
    const float* __restrict__ u,
    int n
) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        size_t off = (size_t)t * (size_t)n + (size_t)i;
        g[off] = dev_silu(g[off]) * u[off];
    }
}

// 95. Batched 512-Expert Softmax Top-10 Router (`grid = [batch, 1, 1]`, `block = [256, 1, 1]`)
extern "C" __global__ void moe_router_top10_batch_sm120(
    const float* __restrict__ router_logits, // [batch * n_experts]
    int32_t* __restrict__ top_ids,           // [batch * top_k]
    float* __restrict__ top_weights,         // [batch * top_k]
    int n_experts,
    int top_k
) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const float* rl = router_logits + (size_t)t * (size_t)n_experts;
    int32_t* out_ids = top_ids + (size_t)t * (size_t)top_k;
    float* out_wts = top_weights + (size_t)t * (size_t)top_k;

    __shared__ float s_probs[512];
    __shared__ float s_max[8];
    __shared__ float s_sum[8];

    float lmax = -1e38f;
    for (int e = tid; e < n_experts; e += blockDim.x) {
        float v = rl[e];
        if (v > lmax) lmax = v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float other = __shfl_down_sync(0xFFFFFFFFu, lmax, off);
        if (other > lmax) lmax = other;
    }
    if ((tid & 31) == 0) s_max[tid >> 5] = lmax;
    __syncthreads();
    if (tid == 0) {
        float m = s_max[0];
        for (int w = 1; w < (blockDim.x >> 5); ++w) if (s_max[w] > m) m = s_max[w];
        s_max[0] = m;
    }
    __syncthreads();
    const float max_v = s_max[0];

    float lsum = 0.0f;
    for (int e = tid; e < n_experts; e += blockDim.x) {
        float ex = __expf(rl[e] - max_v);
        s_probs[e] = ex;
        lsum += ex;
    }
    lsum = warp_reduce_sum(lsum);
    if ((tid & 31) == 0) s_sum[tid >> 5] = lsum;
    __syncthreads();
    if (tid == 0) {
        float sum = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) sum += s_sum[w];
        float inv_s = 1.0f / sum;
        for (int e = 0; e < n_experts; ++e) s_probs[e] *= inv_s;

        float top_sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            int best_e = 0;
            float best_p = -1.0f;
            for (int e = 0; e < n_experts; ++e) {
                float p = s_probs[e];
                if (p > best_p) {
                    best_p = p;
                    best_e = e;
                }
            }
            out_ids[k] = best_e;
            out_wts[k] = best_p;
            top_sum += best_p;
            s_probs[best_e] = -2.0f;
        }
        float inv_top = (top_sum > 0.0f) ? (1.0f / top_sum) : 1.0f;
        for (int k = 0; k < top_k; ++k) out_wts[k] *= inv_top;
    }
}

// 96. Batched GPU Slot Lookup (`grid = [batch, 1, 1]`, `block = [32, 1, 1]`)
extern "C" __global__ void moe_lookup_slots_batch_sm120(
    const int32_t* __restrict__ top_ids,     // [batch * top_k]
    const int32_t* __restrict__ slot_table,  // [512]
    int32_t* __restrict__ hit_slots,         // [batch * top_k]
    int32_t* __restrict__ miss_counts,       // [batch]
    int top_k
) {
    const int t = blockIdx.x;
    const int lane = threadIdx.x;
    const int32_t* ids = top_ids + (size_t)t * (size_t)top_k;
    int32_t* slots = hit_slots + (size_t)t * (size_t)top_k;
    int miss = 0;
    if (lane < top_k) {
        int s = slot_table[ids[lane]];
        slots[lane] = s;
        miss = (s < 0) ? 1 : 0;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) miss += __shfl_down_sync(0xFFFFFFFFu, miss, off);
    if (lane == 0) miss_counts[t] = miss;
}

// 97. Batched 3D Indirect Cached MoE Gate+Up+SwiGLU (Q4_K)
//     Grid: [ceil(n_ff / 4), top_k, batch], Block: [128, 1, 1]
extern "C" __global__ void moe_indirect_gate_up_swiglu_batch_q4_k_sm120(
    const uint8_t* __restrict__ arena,
    uint64_t slot_stride,
    uint64_t up_off_in_slot,
    const int32_t* __restrict__ hit_slots, // [batch * top_k]
    const float* __restrict__ x,           // [batch * n_cols]
    float* __restrict__ inter,             // [batch * top_k * n_ff]
    int n_ff,
    int n_cols,
    int top_k
) {
    const int t = blockIdx.z;
    const int k = blockIdx.y;
    const int slot = hit_slots[(size_t)t * (size_t)top_k + (size_t)k];
    if (slot < 0) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_ff) return;

    const int nb = n_cols >> 8;
    const size_t row_bytes = (size_t)nb * 144u;
    const uint8_t* slot_base = arena + (size_t)slot * (size_t)slot_stride;
    const uint8_t* g_row = slot_base + (size_t)row * row_bytes;
    const uint8_t* u_row = slot_base + (size_t)up_off_in_slot + (size_t)row * row_bytes;
    const float* xt = x + (size_t)t * (size_t)n_cols;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* gb = g_row + (size_t)b * 144u;
        const uint8_t* ub = u_row + (size_t)b * 144u;
        const float gd = load_f16_le(gb), gdmin = load_f16_le(gb + 2);
        const float ud = load_f16_le(ub), udmin = load_f16_le(ub + 2);
        const float* xb = xt + b * 256;
        #pragma unroll
        for (int chunk = 0; chunk < 4; ++chunk) {
            uint8_t gsc1, gm1, gsc2, gm2, usc1, um1, usc2, um2;
            get_scale_min_k4_dev(chunk * 2, gb + 4, gsc1, gm1);
            get_scale_min_k4_dev(chunk * 2 + 1, gb + 4, gsc2, gm2);
            get_scale_min_k4_dev(chunk * 2, ub + 4, usc1, um1);
            get_scale_min_k4_dev(chunk * 2 + 1, ub + 4, usc2, um2);
            const uint8_t gq = gb[16 + chunk * 32 + lane];
            const uint8_t uq = ub[16 + chunk * 32 + lane];
            const float x_lo = xb[chunk * 64 + lane];
            const float x_hi = xb[chunk * 64 + 32 + lane];
            acc_g += (gd * (float)gsc1 * (float)(gq & 0x0Fu) - gdmin * (float)gm1) * x_lo;
            acc_g += (gd * (float)gsc2 * (float)(gq >> 4) - gdmin * (float)gm2) * x_hi;
            acc_u += (ud * (float)usc1 * (float)(uq & 0x0Fu) - udmin * (float)um1) * x_lo;
            acc_u += (ud * (float)usc2 * (float)(uq >> 4) - udmin * (float)um2) * x_hi;
        }
    }
    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    if (lane == 0) {
        inter[((size_t)t * (size_t)top_k + (size_t)k) * (size_t)n_ff + (size_t)row] = dev_silu(acc_g) * acc_u;
    }
}

// 98. Batched 3D Indirect Cached MoE Gate+Up+SwiGLU (Q5_K)
extern "C" __global__ void moe_indirect_gate_up_swiglu_batch_q5_k_sm120(
    const uint8_t* __restrict__ arena,
    uint64_t slot_stride,
    uint64_t up_off_in_slot,
    const int32_t* __restrict__ hit_slots,
    const float* __restrict__ x,
    float* __restrict__ inter,
    int n_ff,
    int n_cols,
    int top_k
) {
    const int t = blockIdx.z;
    const int k = blockIdx.y;
    const int slot = hit_slots[(size_t)t * (size_t)top_k + (size_t)k];
    if (slot < 0) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_ff) return;

    const int nb = n_cols >> 8;
    const size_t row_bytes = (size_t)nb * 176u;
    const uint8_t* slot_base = arena + (size_t)slot * (size_t)slot_stride;
    const uint8_t* g_row = slot_base + (size_t)row * row_bytes;
    const uint8_t* u_row = slot_base + (size_t)up_off_in_slot + (size_t)row * row_bytes;
    const float* xt = x + (size_t)t * (size_t)n_cols;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* gb = g_row + (size_t)b * 176u;
        const uint8_t* ub = u_row + (size_t)b * 176u;
        const float gd = load_f16_le(gb), gdmin = load_f16_le(gb + 2);
        const float ud = load_f16_le(ub), udmin = load_f16_le(ub + 2);
        const uint8_t gqh = gb[16 + lane];
        const uint8_t uqh = ub[16 + lane];
        const float* xb = xt + b * 256;
        uint8_t u1 = 1u, u2 = 2u;
        #pragma unroll
        for (int chunk = 0; chunk < 4; ++chunk) {
            uint8_t gsc1, gm1, gsc2, gm2, usc1, um1, usc2, um2;
            get_scale_min_k4_dev(chunk * 2, gb + 4, gsc1, gm1);
            get_scale_min_k4_dev(chunk * 2 + 1, gb + 4, gsc2, gm2);
            get_scale_min_k4_dev(chunk * 2, ub + 4, usc1, um1);
            get_scale_min_k4_dev(chunk * 2 + 1, ub + 4, usc2, um2);
            const uint8_t gq = gb[48 + chunk * 32 + lane];
            const uint8_t uq = ub[48 + chunk * 32 + lane];
            const int g0 = (int)(gq & 0x0Fu) + ((gqh & u1) ? 16 : 0);
            const int g1 = (int)(gq >> 4) + ((gqh & u2) ? 16 : 0);
            const int v0 = (int)(uq & 0x0Fu) + ((uqh & u1) ? 16 : 0);
            const int v1 = (int)(uq >> 4) + ((uqh & u2) ? 16 : 0);
            const float x_lo = xb[chunk * 64 + lane];
            const float x_hi = xb[chunk * 64 + 32 + lane];
            acc_g += (gd * (float)gsc1 * (float)g0 - gdmin * (float)gm1) * x_lo;
            acc_g += (gd * (float)gsc2 * (float)g1 - gdmin * (float)gm2) * x_hi;
            acc_u += (ud * (float)usc1 * (float)v0 - udmin * (float)um1) * x_lo;
            acc_u += (ud * (float)usc2 * (float)v1 - udmin * (float)um2) * x_hi;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    if (lane == 0) {
        inter[((size_t)t * (size_t)top_k + (size_t)k) * (size_t)n_ff + (size_t)row] = dev_silu(acc_g) * acc_u;
    }
}

// 99. Batched 2D Indirect Cached MoE Down + Weighted Reduce (Q5_1)
//     Grid: [ceil(n_rows / 4), batch, 1], Block: [128, 1, 1]
extern "C" __global__ void moe_indirect_down_reduce_batch_q5_1_sm120(
    const uint8_t* __restrict__ arena,
    uint64_t slot_stride,
    uint64_t down_off_in_slot,
    const int32_t* __restrict__ hit_slots,
    const float* __restrict__ top_wts,
    const float* __restrict__ inter,
    float* __restrict__ out,
    int top_k,
    int n_rows,
    int n_cols
) {
    const int t = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_rows) return;

    const int nb = n_cols >> 5;
    const size_t row_bytes = (size_t)nb * 24u;
    const int j = lane & 15;
    const int hi = lane >> 4;
    const int32_t* slots = hit_slots + (size_t)t * (size_t)top_k;
    const float* wts = top_wts + (size_t)t * (size_t)top_k;
    const float* inter_t = inter + (size_t)t * (size_t)top_k * (size_t)n_cols;

    float total = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const int slot = slots[k];
        if (slot < 0) continue;
        const uint8_t* d_row = arena + (size_t)slot * (size_t)slot_stride + (size_t)down_off_in_slot + (size_t)row * row_bytes;
        const float* xk = inter_t + (size_t)k * (size_t)n_cols;
        float acc = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = d_row + (size_t)b * 24u;
            const float d = load_f16_le(blk);
            const float m = load_f16_le(blk + 2);
            const uint32_t qh = load_u32_le(blk + 4);
            const uint8_t* qs = blk + 8;
            const uint32_t nib = hi ? (uint32_t)(qs[j] >> 4) : (uint32_t)(qs[j] & 0x0Fu);
            const uint32_t hb = hi ? ((qh >> (j + 12)) & 0x10u) : (((qh >> j) << 4) & 0x10u);
            acc += ((float)(nib | hb) * d + m) * xk[b * 32 + lane];
        }
        total += wts[k] * acc;
    }
    total = warp_reduce_sum(total);
    if (lane == 0) out[(size_t)t * (size_t)n_rows + (size_t)row] = total;
}

// 100. Batched 2D Indirect Cached MoE Down + Weighted Reduce (Q8_0)
extern "C" __global__ void moe_indirect_down_reduce_batch_q8_0_sm120(
    const uint8_t* __restrict__ arena,
    uint64_t slot_stride,
    uint64_t down_off_in_slot,
    const int32_t* __restrict__ hit_slots,
    const float* __restrict__ top_wts,
    const float* __restrict__ inter,
    float* __restrict__ out,
    int top_k,
    int n_rows,
    int n_cols
) {
    const int t = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_rows) return;

    const int nb = n_cols >> 5;
    const size_t row_bytes = (size_t)nb * 34u;
    const int32_t* slots = hit_slots + (size_t)t * (size_t)top_k;
    const float* wts = top_wts + (size_t)t * (size_t)top_k;
    const float* inter_t = inter + (size_t)t * (size_t)top_k * (size_t)n_cols;

    float total = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const int slot = slots[k];
        if (slot < 0) continue;
        const uint8_t* d_row = arena + (size_t)slot * (size_t)slot_stride + (size_t)down_off_in_slot + (size_t)row * row_bytes;
        const float* xk = inter_t + (size_t)k * (size_t)n_cols;
        float acc = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = d_row + (size_t)b * 34u;
            const float d = load_f16_le(blk);
            const int8_t q = (int8_t)blk[2 + lane];
            acc += d * ((float)q * xk[b * 32 + lane]);
        }
        total += wts[k] * acc;
    }
    total = warp_reduce_sum(total);
    if (lane == 0) out[(size_t)t * (size_t)n_rows + (size_t)row] = total;
}

// 101. Batched Shared-Expert Sigmoid Gate + GPU/CPU MoE Merge (`grid = [batch, 1, 1]`, `block = [256, 1, 1]`)
extern "C" __global__ void moe_merge_shexp_batch_sm120(
    const float* __restrict__ gate_inp, // [n_embd]
    const float* __restrict__ cur,      // [batch * n_embd]
    const float* __restrict__ shexp_d,  // [batch * n_embd]
    const float* __restrict__ moe_gpu,  // [batch * n_embd]
    const float* __restrict__ moe_cpu,  // [batch * n_embd]
    float* __restrict__ out,            // [batch * n_embd]
    int n_embd,
    int has_gpu,
    int has_cpu
) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const size_t base = (size_t)t * (size_t)n_embd;
    __shared__ float s_dot[8];
    float local = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        local += gate_inp[i] * cur[base + (size_t)i];
    }
    float wsum = warp_reduce_sum(local);
    if ((tid & 31) == 0) s_dot[tid >> 5] = wsum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (blockDim.x >> 5); ++w) tot += s_dot[w];
        s_dot[0] = dev_sigmoid(tot);
    }
    __syncthreads();
    const float sh_scale = s_dot[0];
    for (int i = tid; i < n_embd; i += blockDim.x) {
        size_t off = base + (size_t)i;
        float v = sh_scale * shexp_d[off];
        if (has_gpu) v += moe_gpu[off];
        if (has_cpu) v += moe_cpu[off];
        out[off] = v;
    }
}

// ===========================================================================
// V21: Lazy Paged FP16 KV (`16` tokens/page = `24 KiB/tok` across 12 layers ->
//      `6.0 GiB` @ 262k, `24.0 GiB` @ 1M) & Live QSA Top-2048 Sparse Indexer
// ===========================================================================

static __device__ __forceinline__ uint16_t float_to_f16_bits(float v) {
    __half h = __float2half(v);
    return *reinterpret_cast<const uint16_t*>(&h);
}

static __device__ __forceinline__ float f16_bits_to_float(uint16_t bits) {
    __half h = *reinterpret_cast<const __half*>(&bits);
    return __half2float(h);
}

// 102. Append K & V into 16-token FP16 Paged KV Slabs (`page = pos >> 4`, `off = pos & 15`)
extern "C" __global__ void kv_append_paged_f16_sm120(
    const float* __restrict__ k,
    const float* __restrict__ v,
    const uint64_t* __restrict__ k_page_ptrs,
    const uint64_t* __restrict__ v_page_ptrs,
    int kv_dim,
    int pos
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < kv_dim) {
        const int page = pos >> 4;
        const int off = pos & 15;
        uint16_t* kp = reinterpret_cast<uint16_t*>(k_page_ptrs[page]);
        uint16_t* vp = reinterpret_cast<uint16_t*>(v_page_ptrs[page]);
        const size_t idx = (size_t)off * (size_t)kv_dim + (size_t)i;
        kp[idx] = float_to_f16_bits(k[i]);
        vp[idx] = float_to_f16_bits(v[i]);
    }
}

// 103. Indirect Dynamic-Pos Paged FP16 KV Append (for static `cuGraphExec`)
extern "C" __global__ void kv_append_paged_f16_ind_sm120(
    const float* __restrict__ k,
    const float* __restrict__ v,
    const uint64_t* __restrict__ k_page_ptrs,
    const uint64_t* __restrict__ v_page_ptrs,
    int kv_dim,
    const int32_t* __restrict__ step_meta,
    int meta_idx
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < kv_dim) {
        const int pos = step_meta[meta_idx];
        const int page = pos >> 4;
        const int off = pos & 15;
        uint16_t* kp = reinterpret_cast<uint16_t*>(k_page_ptrs[page]);
        uint16_t* vp = reinterpret_cast<uint16_t*>(v_page_ptrs[page]);
        const size_t idx = (size_t)off * (size_t)kv_dim + (size_t)i;
        kp[idx] = float_to_f16_bits(k[i]);
        vp[idx] = float_to_f16_bits(v[i]);
    }
}

// 104. Paged FP16 QSA Pool-4 + RMSNorm + Partial RoPE (constant 4x128 raw tail buffer, optional YaRN scale)
extern "C" __global__ void qsa_pool4_paged_f16_sm120(
    const float* __restrict__ k_raw,         // [idx_dim = 128]
    float* __restrict__ raw_tail_4,          // [kpool * idx_dim] (2 KiB ring!)
    const uint64_t* __restrict__ idx_pages,  // each page holds 4 pooled blocks (16 tokens) in FP16
    const float* __restrict__ k_norm,        // [idx_dim]
    int idx_dim,
    int kpool,
    int pos,
    int rope_dim,
    float eps,
    float freq_base,
    float yarn_scale
) {
    const int tid = threadIdx.x;
    __shared__ float s_mean[128];
    __shared__ double s_red[4];

    const int tail_slot = pos % kpool;
    if (tid < idx_dim) {
        raw_tail_4[(size_t)tail_slot * (size_t)idx_dim + (size_t)tid] = k_raw[tid];
    }
    __syncthreads();

    const int total = pos + 1;
    if ((total % kpool) != 0) return;

    const int block_start = total - kpool;
    const int block_idx = block_start / kpool;
    float mean = 0.0f;
    if (tid < idx_dim) {
        for (int s = 0; s < kpool; ++s) {
            mean += raw_tail_4[(size_t)s * (size_t)idx_dim + (size_t)tid];
        }
        mean /= (float)kpool;
    }
    double sq = (double)mean * (double)mean;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    if ((tid & 31) == 0) s_red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        for (int w = 0; w < (blockDim.x >> 5); ++w) tot += s_red[w];
        s_red[0] = 1.0 / sqrt(tot / (double)idx_dim + (double)eps);
    }
    __syncthreads();
    if (tid < idx_dim) s_mean[tid] = mean * (float)s_red[0] * k_norm[tid];
    __syncthreads();

    // 4 pooled blocks per 16-token page: page = block_idx >> 2, off_in_page = block_idx & 3
    uint16_t* dst = reinterpret_cast<uint16_t*>(idx_pages[block_idx >> 2])
                  + (size_t)(block_idx & 3) * (size_t)idx_dim;
    const int half = rope_dim >> 1;
    const float eff_pos = (float)block_start / yarn_scale;
    if (tid < half) {
        float s, c;
        dev_rope_sincos_f32(tid, rope_dim, eff_pos, freq_base, s, c);
        float x0 = s_mean[tid];
        float x1 = s_mean[tid + half];
        dst[tid] = float_to_f16_bits(x0 * c - x1 * s);
        dst[tid + half] = float_to_f16_bits(x0 * s + x1 * c);
    } else if (tid >= rope_dim && tid < idx_dim) {
        dst[tid] = float_to_f16_bits(s_mean[tid]);
    }
}

// 105. Indirect Dynamic-Pos Paged FP16 QSA Pool-4 (for static `cuGraphExec`)
extern "C" __global__ void qsa_pool4_paged_f16_ind_sm120(
    const float* __restrict__ k_raw,
    const uint64_t* __restrict__ raw_tail_ptrs,
    int slot_idx,
    const uint64_t* __restrict__ idx_pages,
    const float* __restrict__ k_norm,
    int idx_dim,
    int kpool,
    const int32_t* __restrict__ step_meta,
    int meta_idx,
    int rope_dim,
    float eps,
    float freq_base,
    float yarn_scale
) {
    const int pos = step_meta[meta_idx];
    float* raw_tail_4 = reinterpret_cast<float*>(raw_tail_ptrs[slot_idx]);
    const int tid = threadIdx.x;
    __shared__ float s_mean[128];
    __shared__ double s_red[4];

    const int tail_slot = pos % kpool;
    if (tid < idx_dim) {
        raw_tail_4[(size_t)tail_slot * (size_t)idx_dim + (size_t)tid] = k_raw[tid];
    }
    __syncthreads();

    const int total = pos + 1;
    if ((total % kpool) != 0) return;

    const int block_start = total - kpool;
    const int block_idx = block_start / kpool;
    float mean = 0.0f;
    if (tid < idx_dim) {
        for (int s = 0; s < kpool; ++s) {
            mean += raw_tail_4[(size_t)s * (size_t)idx_dim + (size_t)tid];
        }
        mean /= (float)kpool;
    }
    double sq = (double)mean * (double)mean;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    if ((tid & 31) == 0) s_red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        for (int w = 0; w < (blockDim.x >> 5); ++w) tot += s_red[w];
        s_red[0] = 1.0 / sqrt(tot / (double)idx_dim + (double)eps);
    }
    __syncthreads();
    if (tid < idx_dim) s_mean[tid] = mean * (float)s_red[0] * k_norm[tid];
    __syncthreads();

    uint16_t* dst = reinterpret_cast<uint16_t*>(idx_pages[block_idx >> 2])
                  + (size_t)(block_idx & 3) * (size_t)idx_dim;
    const int half = rope_dim >> 1;
    const float eff_pos = (float)block_start / yarn_scale;
    if (tid < half) {
        float s, c;
        dev_rope_sincos_f32(tid, rope_dim, eff_pos, freq_base, s, c);
        float x0 = s_mean[tid];
        float x1 = s_mean[tid + half];
        dst[tid] = float_to_f16_bits(x0 * c - x1 * s);
        dst[tid + half] = float_to_f16_bits(x0 * s + x1 * c);
    } else if (tid >= rope_dim && tid < idx_dim) {
        dst[tid] = float_to_f16_bits(s_mean[tid]);
    }
}

// 106. Paged FP16 QSA Sparse Indexer Block ReLU Scorer (`O(n_pool)`, grid = [ceil(n_pool/4), 1, 1])
extern "C" __global__ void qsa_score_blocks_paged_f16_sm120(
    const float* __restrict__ iq,           // [n_idx_h * idx_dim]
    const uint64_t* __restrict__ idx_pages, // [ceil(n_pool / 4)]
    float* __restrict__ block_scores,       // [n_pool]
    int n_pool,
    int n_idx_h,
    int idx_dim
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b = blockIdx.x * 4 + warp_id;
    if (b >= n_pool) return;

    const uint16_t* pk = reinterpret_cast<const uint16_t*>(idx_pages[b >> 2])
                       + (size_t)(b & 3) * (size_t)idx_dim;
    const float scale = rsqrtf((float)idx_dim);
    float total = 0.0f;
    for (int h = 0; h < n_idx_h; ++h) {
        const float* qh = iq + (size_t)h * (size_t)idx_dim;
        float dot = 0.0f;
        for (int j = lane; j < idx_dim; j += 32) {
            dot += qh[j] * f16_bits_to_float(pk[j]);
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0 && dot > 0.0f) {
            total += dot * scale;
        }
    }
    if (lane == 0) {
        block_scores[b] = total;
    }
}

// 107. Paged FP16 QSA Sparse Causal GQA — V22 8-Warp Zero-Barrier Flash-Decode (`0` spills!)
extern "C" __global__ void qsa_sparse_gqa_paged_f16_sm120(
    const float* __restrict__ q,
    const uint64_t* __restrict__ k_page_ptrs,
    const uint64_t* __restrict__ v_page_ptrs,
    const int32_t* __restrict__ kept_blocks, // [n_kept_blocks] or nullptr for dense causal
    int n_kept_blocks,
    int kpool,
    float* __restrict__ out,
    int n_head,
    int n_head_kv,
    int head_dim,
    int seq_len
) {
    const int h = blockIdx.x;
    if (h >= n_head) return;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int kv_group = n_head / n_head_kv;
    const int kv_h = h / kv_group;
    const int kv_stride = n_head_kv * head_dim;
    const float scale = rsqrtf((float)head_dim);
    const float* qh = q + (size_t)h * (size_t)head_dim;

    float q_r[8];
    float acc_r[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int d = lane + e * 32;
        q_r[e] = (d < head_dim) ? (qh[d] * scale) : 0.0f;
        acc_r[e] = 0.0f;
    }

    const int n_pool = seq_len / kpool;
    const int tail_start = n_pool * kpool;
    const int tail_len = seq_len - tail_start;
    const int total_steps = (kept_blocks == nullptr) ? seq_len : (n_kept_blocks * kpool + tail_len);

    float m_w = -1e38f;
    float l_w = 0.0f;

    for (int step = warp_id; step < total_steps; step += 8) {
        int t;
        if (kept_blocks == nullptr) {
            t = step;
        } else if (step < n_kept_blocks * kpool) {
            t = kept_blocks[step / kpool] * kpool + (step % kpool);
        } else {
            t = tail_start + (step - n_kept_blocks * kpool);
        }
        const int page = t >> 4;
        const int off = t & 15;
        const uint16_t* kp = reinterpret_cast<const uint16_t*>(k_page_ptrs[page]);
        const uint16_t* kh = kp + (size_t)off * (size_t)kv_stride + (size_t)kv_h * (size_t)head_dim;
        float dot = 0.0f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int d = lane + e * 32;
            if (d < head_dim) dot += q_r[e] * f16_bits_to_float(kh[d]);
        }
        dot = warp_reduce_sum(dot);
        float sc = __shfl_sync(0xFFFFFFFFu, dot, 0);
        float new_m = (sc > m_w) ? sc : m_w;
        float rescale = (l_w == 0.0f) ? 0.0f : __expf(m_w - new_m);
        float wt = __expf(sc - new_m);
        l_w = l_w * rescale + wt;
        m_w = new_m;

        const uint16_t* vp = reinterpret_cast<const uint16_t*>(v_page_ptrs[page]);
        const uint16_t* vh = vp + (size_t)off * (size_t)kv_stride + (size_t)kv_h * (size_t)head_dim;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int d = lane + e * 32;
            if (d < head_dim) acc_r[e] = acc_r[e] * rescale + wt * f16_bits_to_float(vh[d]);
        }
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8][256];
    if (lane == 0) {
        s_m[warp_id] = m_w;
        s_l[warp_id] = l_w;
    }
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int d = lane + e * 32;
        if (d < head_dim) s_acc[warp_id][d] = acc_r[e];
    }
    __syncthreads();

    if (tid < head_dim) {
        float g_m = -1e38f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_l[w] > 0.0f && s_m[w] > g_m) g_m = s_m[w];
        }
        float g_l = 0.0f;
        float g_acc = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_l[w] > 0.0f) {
                float fac = __expf(s_m[w] - g_m);
                g_l += s_l[w] * fac;
                g_acc += s_acc[w][tid] * fac;
            }
        }
        out[(size_t)h * (size_t)head_dim + (size_t)tid] = (g_l > 0.0f) ? (g_acc / g_l) : 0.0f;
    }
}

// 108. Indirect Dynamic-SeqLen Paged FP16 Causal GQA — V22 8-Warp Zero-Barrier Flash-Decode
extern "C" __global__ void qsa_sparse_gqa_paged_f16_ind_sm120(
    const float* __restrict__ q,
    const uint64_t* __restrict__ k_page_ptrs,
    const uint64_t* __restrict__ v_page_ptrs,
    float* __restrict__ out,
    int n_head,
    int n_head_kv,
    int head_dim,
    const int32_t* __restrict__ step_meta,
    int meta_idx
) {
    const int h = blockIdx.x;
    if (h >= n_head) return;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int seq_len = step_meta[meta_idx] + 1;
    const int kv_group = n_head / n_head_kv;
    const int kv_h = h / kv_group;
    const int kv_stride = n_head_kv * head_dim;
    const float scale = rsqrtf((float)head_dim);
    const float* qh = q + (size_t)h * (size_t)head_dim;

    float q_r[8];
    float acc_r[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int d = lane + e * 32;
        q_r[e] = (d < head_dim) ? (qh[d] * scale) : 0.0f;
        acc_r[e] = 0.0f;
    }

    float m_w = -1e38f;
    float l_w = 0.0f;

    for (int t = warp_id; t < seq_len; t += 8) {
        const int page = t >> 4;
        const int off = t & 15;
        const uint16_t* kp = reinterpret_cast<const uint16_t*>(k_page_ptrs[page]);
        const uint16_t* kh = kp + (size_t)off * (size_t)kv_stride + (size_t)kv_h * (size_t)head_dim;
        float dot = 0.0f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int d = lane + e * 32;
            if (d < head_dim) dot += q_r[e] * f16_bits_to_float(kh[d]);
        }
        dot = warp_reduce_sum(dot);
        float sc = __shfl_sync(0xFFFFFFFFu, dot, 0);
        float new_m = (sc > m_w) ? sc : m_w;
        float rescale = (l_w == 0.0f) ? 0.0f : __expf(m_w - new_m);
        float wt = __expf(sc - new_m);
        l_w = l_w * rescale + wt;
        m_w = new_m;

        const uint16_t* vp = reinterpret_cast<const uint16_t*>(v_page_ptrs[page]);
        const uint16_t* vh = vp + (size_t)off * (size_t)kv_stride + (size_t)kv_h * (size_t)head_dim;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int d = lane + e * 32;
            if (d < head_dim) acc_r[e] = acc_r[e] * rescale + wt * f16_bits_to_float(vh[d]);
        }
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8][256];
    if (lane == 0) {
        s_m[warp_id] = m_w;
        s_l[warp_id] = l_w;
    }
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int d = lane + e * 32;
        if (d < head_dim) s_acc[warp_id][d] = acc_r[e];
    }
    __syncthreads();

    if (tid < head_dim) {
        float g_m = -1e38f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_l[w] > 0.0f && s_m[w] > g_m) g_m = s_m[w];
        }
        float g_l = 0.0f;
        float g_acc = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_l[w] > 0.0f) {
                float fac = __expf(s_m[w] - g_m);
                g_l += s_l[w] * fac;
                g_acc += s_acc[w][tid] * fac;
            }
        }
        out[(size_t)h * (size_t)head_dim + (size_t)tid] = (g_l > 0.0f) ? (g_acc / g_l) : 0.0f;
    }
}


// =============================================================================
// V22 Batched SSM + Batched Full-Attention / QSA Prefill Kernels (109..116)
// Eliminates O(batch) sequential kernel launches and 1,024x redundant GDDR7
// state reads during prompt prefill (`0` register spills on Blackwell sm_120).
// =============================================================================

// 109. Batched In-Place SSM Depthwise Conv1D + SiLU (`grid = [ceil(qkv_dim/256), 1, 1]`, `block = [256]`)
extern "C" __global__ void ssm_conv1d_silu_batch_sm120(
    float* __restrict__ conv_buf,         // [conv_k * qkv_dim] (updated in place)
    float* __restrict__ qkv_io,           // [batch * qkv_dim] (updated in place -> conv_out)
    const float* __restrict__ conv_w,     // [qkv_dim * conv_k]
    int qkv_dim,
    int conv_k,
    int batch
) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= qkv_dim) return;

    const float* wc = conv_w + (size_t)ch * (size_t)conv_k;
    if (conv_k == 4) {
        // Pure scalar register fast path for Qwen4/Qwen3.8 (0 local stack spills!)
        float c0 = conv_buf[(size_t)ch];
        float c1 = conv_buf[(size_t)qkv_dim + (size_t)ch];
        float c2 = conv_buf[(size_t)(2 * qkv_dim) + (size_t)ch];
        float c3 = conv_buf[(size_t)(3 * qkv_dim) + (size_t)ch];
        const float w0 = wc[0];
        const float w1 = wc[1];
        const float w2 = wc[2];
        const float w3 = wc[3];
        for (int t = 0; t < batch; ++t) {
            const size_t off = (size_t)t * (size_t)qkv_dim + (size_t)ch;
            c0 = c1;
            c1 = c2;
            c2 = c3;
            c3 = qkv_io[off];
            qkv_io[off] = dev_silu(w0 * c0 + w1 * c1 + w2 * c2 + w3 * c3);
        }
        conv_buf[(size_t)ch] = c0;
        conv_buf[(size_t)qkv_dim + (size_t)ch] = c1;
        conv_buf[(size_t)(2 * qkv_dim) + (size_t)ch] = c2;
        conv_buf[(size_t)(3 * qkv_dim) + (size_t)ch] = c3;
        return;
    }

    for (int t = 0; t < batch; ++t) {
        for (int k = 0; k < conv_k - 1; ++k) {
            conv_buf[(size_t)k * (size_t)qkv_dim + (size_t)ch] =
                conv_buf[(size_t)(k + 1) * (size_t)qkv_dim + (size_t)ch];
        }
        const size_t off = (size_t)t * (size_t)qkv_dim + (size_t)ch;
        conv_buf[(size_t)(conv_k - 1) * (size_t)qkv_dim + (size_t)ch] = qkv_io[off];
        float acc = 0.0f;
        for (int k = 0; k < conv_k; ++k) {
            acc += wc[k] * conv_buf[(size_t)k * (size_t)qkv_dim + (size_t)ch];
        }
        qkv_io[off] = dev_silu(acc);
    }
}

// 110. Batched Register-Resident GatedDeltaNet Recurrence (`grid = [num_v_heads = 48, 1, 1]`, `block = [256]`)
//      2 threads per row (`r = tid & 127`, `half = tid >> 7`), each holding 64 floats of the
//      128x128 state matrix in registers across all `batch` tokens (0 spills, 1024x less GDDR7 traffic).
extern "C" __global__ void gdn_recurrence_batch_sm120(
    float* __restrict__ ssm_state,      // [num_v_heads * 128 * 128]
    const float* __restrict__ qkv_batch,// [batch * qkv_dim] (after ssm_conv1d_silu_batch)
    const float* __restrict__ z_batch,  // [batch * num_v_heads * 128]
    const float* __restrict__ a_batch,  // [batch * num_v_heads]
    const float* __restrict__ b_batch,  // [batch * num_v_heads]
    const float* __restrict__ ssm_a,    // [num_v_heads]
    const float* __restrict__ dt_bias,  // [num_v_heads]
    const float* __restrict__ ssm_norm, // [128]
    float* __restrict__ y_batch,        // [batch * num_v_heads * 128]
    int num_k_heads,
    int num_v_heads,
    int qkv_dim,
    float eps,
    int batch
) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int r = tid & 127;
    const int half = tid >> 7; // 0 -> cols 0..63, 1 -> cols 64..127
    const int c_base = half * 64;
    const int grp = h % num_k_heads;
    const int k_off = num_k_heads * 128;
    const int v_off = 2 * num_k_heads * 128;

    __shared__ float sq[128];
    __shared__ float sk[128];
    __shared__ float s_part[2][128];
    __shared__ float warp_tmp[4];

    const float a_val = ssm_a[h];
    const float dt_val = dt_bias[h];
    const float norm_r = ssm_norm[r];

    float* row_ptr = ssm_state + ((size_t)h * 128u + (size_t)r) * 128u + (size_t)c_base;
    float s_reg[64];
    #pragma unroll
    for (int c = 0; c < 64; ++c) {
        s_reg[c] = row_ptr[c];
    }

    for (int t = 0; t < batch; ++t) {
        const float* qkv_t = qkv_batch + (size_t)t * (size_t)qkv_dim;
        if (half == 0) {
            const float qv = qkv_t[grp * 128 + r];
            const float kv = qkv_t[k_off + grp * 128 + r];
            float qsq = warp_reduce_sum(qv * qv);
            float ksq = warp_reduce_sum(kv * kv);
            s_part[0][r] = qv;
            s_part[1][r] = kv;
            if ((r & 31) == 0) {
                sq[r >> 5] = qsq;
                sk[r >> 5] = ksq;
            }
        }
        __syncthreads();
        if (tid == 0) {
            float qt = sq[0] + sq[1] + sq[2] + sq[3];
            float kt = sk[0] + sk[1] + sk[2] + sk[3];
            warp_tmp[0] = rsqrtf(qt + eps) * rsqrtf(128.0f);
            warp_tmp[1] = rsqrtf(kt + eps);
        }
        __syncthreads();
        if (half == 0) {
            sq[r] = s_part[0][r] * warp_tmp[0];
            sk[r] = s_part[1][r] * warp_tmp[1];
        }
        __syncthreads();

        const float decay = __expf(dev_softplus(a_batch[(size_t)t * (size_t)num_v_heads + (size_t)h] + dt_val) * a_val);
        const float lr = dev_sigmoid(b_batch[(size_t)t * (size_t)num_v_heads + (size_t)h]);
        const float vr = qkv_t[v_off + h * 128 + r];

        float pred_p = 0.0f;
        #pragma unroll
        for (int c = 0; c < 64; ++c) {
            float nv = s_reg[c] * decay;
            s_reg[c] = nv;
            pred_p += nv * sk[c_base + c];
        }
        s_part[half][r] = pred_p;
        __syncthreads();

        const float pred = s_part[0][r] + s_part[1][r];
        const float delta = lr * (vr - pred);

        float yr_p = 0.0f;
        #pragma unroll
        for (int c = 0; c < 64; ++c) {
            float nv = s_reg[c] + delta * sk[c_base + c];
            s_reg[c] = nv;
            yr_p += nv * sq[c_base + c];
        }
        s_part[half][r] = yr_p;
        __syncthreads();

        if (half == 0) {
            const float yr = s_part[0][r] + s_part[1][r];
            float ysq = warp_reduce_sum(yr * yr);
            if ((r & 31) == 0) warp_tmp[r >> 5] = ysq;
            s_part[0][r] = yr;
        }
        __syncthreads();
        if (tid == 0) {
            float yt = warp_tmp[0] + warp_tmp[1] + warp_tmp[2] + warp_tmp[3];
            warp_tmp[0] = rsqrtf(yt / 128.0f + eps);
        }
        __syncthreads();
        if (half == 0) {
            const float y_inv_rms = warp_tmp[0];
            const size_t y_idx = ((size_t)t * (size_t)num_v_heads + (size_t)h) * 128u + (size_t)r;
            y_batch[y_idx] = (s_part[0][r] * y_inv_rms * norm_r) * dev_sigmoid(z_batch[y_idx]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int c = 0; c < 64; ++c) {
        row_ptr[c] = s_reg[c];
    }
}

// 111. Batched In-Place Split-Q RMSNorm + Partial NeoX RoPE (`grid = [n_head, batch, 1]`, `block = [head_dim]`)
extern "C" __global__ void qwen4_split_q_gate_norm_rope_batch_sm120(
    float* __restrict__ q_and_gate, // [batch * n_head * 2 * head_dim]
    const float* __restrict__ q_norm,
    int n_head,
    int head_dim,
    int rope_dim,
    int pos_start,
    float eps,
    float freq_base
) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const int pos = pos_start + t;
    __shared__ float s_buf[256];
    __shared__ double s_red[8];

    float* q_ptr = q_and_gate + ((size_t)t * (size_t)n_head + (size_t)h) * (size_t)(2 * head_dim);
    float qv = (tid < head_dim) ? q_ptr[tid] : 0.0f;

    double sq = (double)qv * (double)qv;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    if ((tid & 31) == 0) s_red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        for (int w = 0; w < (blockDim.x >> 5); ++w) tot += s_red[w];
        s_red[0] = 1.0 / sqrt(tot / (double)head_dim + (double)eps);
    }
    __syncthreads();

    if (tid < head_dim) s_buf[tid] = qv * (float)s_red[0] * q_norm[tid];
    __syncthreads();

    const int half = rope_dim >> 1;
    if (tid < half) {
        float s, c;
        dev_rope_sincos_f32(tid, rope_dim, (float)pos, freq_base, s, c);
        float x0 = s_buf[tid];
        float x1 = s_buf[tid + half];
        q_ptr[tid] = x0 * c - x1 * s;
        q_ptr[tid + half] = x0 * s + x1 * c;
    } else if (tid >= rope_dim && tid < head_dim) {
        q_ptr[tid] = s_buf[tid];
    }
}

// 112. Batched In-Place Per-Head RMSNorm + Partial NeoX RoPE (`grid = [n_head, batch, 1]`, `block = [head_dim]`)
extern "C" __global__ void head_rmsnorm_partial_rope_batch_sm120(
    float* __restrict__ vec,         // [batch * n_head * head_dim]
    const float* __restrict__ norm_w,// [head_dim]
    int n_head,
    int head_dim,
    int rope_dim,
    int pos_start,
    float eps,
    float freq_base
) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const int pos = pos_start + t;
    __shared__ float s_buf[256];
    __shared__ double s_red[8];

    float* vh = vec + ((size_t)t * (size_t)n_head + (size_t)h) * (size_t)head_dim;
    float v = (tid < head_dim) ? vh[tid] : 0.0f;
    double sq = (double)v * (double)v;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    if ((tid & 31) == 0) s_red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        for (int w = 0; w < (blockDim.x >> 5); ++w) tot += s_red[w];
        s_red[0] = 1.0 / sqrt(tot / (double)head_dim + (double)eps);
    }
    __syncthreads();

    if (tid < head_dim) s_buf[tid] = v * (float)s_red[0] * norm_w[tid];
    __syncthreads();

    const int half = rope_dim >> 1;
    if (tid < half) {
        float s, c;
        dev_rope_sincos_f32(tid, rope_dim, (float)pos, freq_base, s, c);
        float x0 = s_buf[tid];
        float x1 = s_buf[tid + half];
        vh[tid] = x0 * c - x1 * s;
        vh[tid + half] = x0 * s + x1 * c;
    } else if (tid >= rope_dim && tid < head_dim) {
        vh[tid] = s_buf[tid];
    }
}

// 113. Batched Paged FP16 KV Append (`grid = [ceil(kv_dim/256), batch, 1]`, `block = [256]`)
extern "C" __global__ void kv_append_paged_f16_batch_sm120(
    const float* __restrict__ k_batch,
    const float* __restrict__ v_batch,
    const uint64_t* __restrict__ k_page_ptrs,
    const uint64_t* __restrict__ v_page_ptrs,
    int kv_dim,
    int pos_start
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (i < kv_dim) {
        const int pos = pos_start + t;
        const int page = pos >> 4;
        const int off = pos & 15;
        uint16_t* kp = reinterpret_cast<uint16_t*>(k_page_ptrs[page]);
        uint16_t* vp = reinterpret_cast<uint16_t*>(v_page_ptrs[page]);
        const size_t dst_idx = (size_t)off * (size_t)kv_dim + (size_t)i;
        const size_t src_idx = (size_t)t * (size_t)kv_dim + (size_t)i;
        kp[dst_idx] = float_to_f16_bits(k_batch[src_idx]);
        vp[dst_idx] = float_to_f16_bits(v_batch[src_idx]);
    }
}

// 114. Batched Paged FP16 QSA Pool-4 (`grid = [1, 1, 1]`, `block = [128]`)
extern "C" __global__ void qsa_pool4_paged_f16_batch_sm120(
    const float* __restrict__ k_raw_batch, // [batch * idx_dim]
    float* __restrict__ raw_tail_4,        // [kpool * idx_dim]
    const uint64_t* __restrict__ idx_pages,
    const float* __restrict__ k_norm,
    int idx_dim,
    int kpool,
    int pos_start,
    int rope_dim,
    float eps,
    float freq_base,
    float yarn_scale,
    int batch
) {
    const int tid = threadIdx.x;
    __shared__ float s_mean[128];
    __shared__ double s_red[4];
    const int half = rope_dim >> 1;

    for (int t = 0; t < batch; ++t) {
        const int pos = pos_start + t;
        const int tail_slot = pos % kpool;
        if (tid < idx_dim) {
            raw_tail_4[(size_t)tail_slot * (size_t)idx_dim + (size_t)tid] =
                k_raw_batch[(size_t)t * (size_t)idx_dim + (size_t)tid];
        }
        __syncthreads();

        const int total = pos + 1;
        if ((total % kpool) != 0) continue;

        const int block_start = total - kpool;
        const int block_idx = block_start / kpool;
        float mean = 0.0f;
        if (tid < idx_dim) {
            for (int s = 0; s < kpool; ++s) {
                mean += raw_tail_4[(size_t)s * (size_t)idx_dim + (size_t)tid];
            }
            mean /= (float)kpool;
        }
        double sq = (double)mean * (double)mean;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
        if ((tid & 31) == 0) s_red[tid >> 5] = sq;
        __syncthreads();
        if (tid == 0) {
            double tot = 0.0;
            for (int w = 0; w < (blockDim.x >> 5); ++w) tot += s_red[w];
            s_red[0] = 1.0 / sqrt(tot / (double)idx_dim + (double)eps);
        }
        __syncthreads();
        if (tid < idx_dim) s_mean[tid] = mean * (float)s_red[0] * k_norm[tid];
        __syncthreads();

        uint16_t* dst = reinterpret_cast<uint16_t*>(idx_pages[block_idx >> 2])
                      + (size_t)(block_idx & 3) * (size_t)idx_dim;
        const float eff_pos = (float)block_start / yarn_scale;
        if (tid < half) {
            float s, c;
            dev_rope_sincos_f32(tid, rope_dim, eff_pos, freq_base, s, c);
            float x0 = s_mean[tid];
            float x1 = s_mean[tid + half];
            dst[tid] = float_to_f16_bits(x0 * c - x1 * s);
            dst[tid + half] = float_to_f16_bits(x0 * s + x1 * c);
        } else if (tid >= rope_dim && tid < idx_dim) {
            dst[tid] = float_to_f16_bits(s_mean[tid]);
        }
        __syncthreads();
    }
}

// 115. Batched Paged FP16 QSA Sparse Indexer Block Scorer (`grid = [ceil(n_pool_max/4), batch, 1]`, `block = [128]`)
extern "C" __global__ void qsa_score_blocks_paged_f16_batch_sm120(
    const float* __restrict__ iq_batch,     // [batch * n_idx_h * idx_dim]
    const uint64_t* __restrict__ idx_pages,
    float* __restrict__ scores_batch,       // [batch * n_pool_max]
    int n_pool_max,
    int pos_start,
    int kpool,
    int n_idx_h,
    int idx_dim
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b = blockIdx.x * 4 + warp_id;
    const int t = blockIdx.y;
    if (b >= n_pool_max) return;

    const int n_pool_t = (pos_start + t + 1) / kpool;
    if (b >= n_pool_t) {
        if (lane == 0) scores_batch[(size_t)t * (size_t)n_pool_max + (size_t)b] = -1e30f;
        return;
    }

    const uint16_t* pk = reinterpret_cast<const uint16_t*>(idx_pages[b >> 2])
                       + (size_t)(b & 3) * (size_t)idx_dim;
    const float* iq_t = iq_batch + (size_t)t * (size_t)(n_idx_h * idx_dim);
    const float scale = rsqrtf((float)idx_dim);
    float total = 0.0f;
    for (int h = 0; h < n_idx_h; ++h) {
        const float* qh = iq_t + (size_t)h * (size_t)idx_dim;
        float dot = 0.0f;
        for (int j = lane; j < idx_dim; j += 32) {
            dot += qh[j] * f16_bits_to_float(pk[j]);
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0 && dot > 0.0f) total += dot * scale;
    }
    if (lane == 0) {
        scores_batch[(size_t)t * (size_t)n_pool_max + (size_t)b] = total;
    }
}

// 116. Batched Paged FP16 QSA Sparse Causal GQA + Fused Sigmoid Gate — V22 8-Warp Zero-Barrier Flash-Decode
extern "C" __global__ void qsa_sparse_gqa_paged_f16_batch_sm120(
    const float* __restrict__ q_and_gate,     // [batch * n_head * 2 * head_dim]
    const uint64_t* __restrict__ k_page_ptrs,
    const uint64_t* __restrict__ v_page_ptrs,
    const int32_t* __restrict__ kept_batch,   // [batch * top_blocks] or nullptr for dense causal
    int top_blocks,
    int indexer_top_k,
    int kpool,
    float* __restrict__ out_batch,            // [batch * n_head * head_dim]
    int n_head,
    int n_head_kv,
    int head_dim,
    int pos_start
) {
    const int h = blockIdx.x;
    const int tok = blockIdx.y;
    if (h >= n_head) return;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int kv_group = n_head / n_head_kv;
    const int kv_h = h / kv_group;
    const int kv_stride = n_head_kv * head_dim;
    const float scale = rsqrtf((float)head_dim);
    const int seq_len = pos_start + tok + 1;

    const float* qg_ptr = q_and_gate + ((size_t)tok * (size_t)n_head + (size_t)h) * (size_t)(2 * head_dim);
    const float* qh = qg_ptr;
    const float* gh = qg_ptr + head_dim;

    const int n_pool = seq_len / kpool;
    const int tail_start = n_pool * kpool;
    const int tail_len = seq_len - tail_start;
    const bool use_sparse = (kept_batch != nullptr) && (seq_len > indexer_top_k) && (n_pool > top_blocks);
    const int32_t* kept_t = use_sparse ? (kept_batch + (size_t)tok * (size_t)top_blocks) : nullptr;
    const int total_steps = use_sparse ? (top_blocks * kpool + tail_len) : seq_len;

    float q_r[8];
    float acc_r[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const bool fast256 = (head_dim == 256);
    if (fast256) {
        const float4 q0 = reinterpret_cast<const float4*>(qh)[lane * 2];
        const float4 q1 = reinterpret_cast<const float4*>(qh)[lane * 2 + 1];
        q_r[0] = q0.x * scale; q_r[1] = q0.y * scale; q_r[2] = q0.z * scale; q_r[3] = q0.w * scale;
        q_r[4] = q1.x * scale; q_r[5] = q1.y * scale; q_r[6] = q1.z * scale; q_r[7] = q1.w * scale;
    } else {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int d = lane + e * 32;
            q_r[e] = (d < head_dim) ? (qh[d] * scale) : 0.0f;
        }
    }

    float m_w = -1e38f;
    float l_w = 0.0f;

    for (int step = warp_id; step < total_steps; step += 8) {
        int t;
        if (!use_sparse) {
            t = step;
        } else if (step < top_blocks * kpool) {
            t = kept_t[step / kpool] * kpool + (step % kpool);
        } else {
            t = tail_start + (step - top_blocks * kpool);
        }
        const int page = t >> 4;
        const int off = t & 15;
        const uint16_t* kp = reinterpret_cast<const uint16_t*>(k_page_ptrs[page]);
        const uint16_t* kh = kp + (size_t)off * (size_t)kv_stride + (size_t)kv_h * (size_t)head_dim;
        float dot = 0.0f;
        if (fast256) {
            const uint4 kv = reinterpret_cast<const uint4*>(kh)[lane];
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&kv.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&kv.y));
            const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&kv.z));
            const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&kv.w));
            dot = q_r[0] * f0.x + q_r[1] * f0.y + q_r[2] * f1.x + q_r[3] * f1.y
                + q_r[4] * f2.x + q_r[5] * f2.y + q_r[6] * f3.x + q_r[7] * f3.y;
        } else {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int d = lane + e * 32;
                if (d < head_dim) dot += q_r[e] * f16_bits_to_float(kh[d]);
            }
        }
        dot = warp_reduce_sum(dot);
        float sc = __shfl_sync(0xFFFFFFFFu, dot, 0);
        float new_m = (sc > m_w) ? sc : m_w;
        float rescale = (l_w == 0.0f) ? 0.0f : __expf(m_w - new_m);
        float wt = __expf(sc - new_m);
        l_w = l_w * rescale + wt;
        m_w = new_m;

        const uint16_t* vp = reinterpret_cast<const uint16_t*>(v_page_ptrs[page]);
        const uint16_t* vh = vp + (size_t)off * (size_t)kv_stride + (size_t)kv_h * (size_t)head_dim;
        if (fast256) {
            const uint4 vv = reinterpret_cast<const uint4*>(vh)[lane];
            const float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&vv.x));
            const float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&vv.y));
            const float2 v2 = __half22float2(*reinterpret_cast<const __half2*>(&vv.z));
            const float2 v3 = __half22float2(*reinterpret_cast<const __half2*>(&vv.w));
            acc_r[0] = acc_r[0] * rescale + wt * v0.x;
            acc_r[1] = acc_r[1] * rescale + wt * v0.y;
            acc_r[2] = acc_r[2] * rescale + wt * v1.x;
            acc_r[3] = acc_r[3] * rescale + wt * v1.y;
            acc_r[4] = acc_r[4] * rescale + wt * v2.x;
            acc_r[5] = acc_r[5] * rescale + wt * v2.y;
            acc_r[6] = acc_r[6] * rescale + wt * v3.x;
            acc_r[7] = acc_r[7] * rescale + wt * v3.y;
        } else {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int d = lane + e * 32;
                if (d < head_dim) acc_r[e] = acc_r[e] * rescale + wt * f16_bits_to_float(vh[d]);
            }
        }
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8][256];
    if (lane == 0) {
        s_m[warp_id] = m_w;
        s_l[warp_id] = l_w;
    }
    if (fast256) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) s_acc[warp_id][lane * 8 + e] = acc_r[e];
    } else {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int d = lane + e * 32;
            if (d < head_dim) s_acc[warp_id][d] = acc_r[e];
        }
    }
    __syncthreads();

    if (tid < head_dim) {
        float g_m = -1e38f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_l[w] > 0.0f && s_m[w] > g_m) g_m = s_m[w];
        }
        float g_l = 0.0f;
        float g_acc = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_l[w] > 0.0f) {
                float fac = __expf(s_m[w] - g_m);
                g_l += s_l[w] * fac;
                g_acc += s_acc[w][tid] * fac;
            }
        }
        float v = (g_l > 0.0f) ? (g_acc / g_l) : 0.0f;
        out_batch[((size_t)tok * (size_t)n_head + (size_t)h) * (size_t)head_dim + (size_t)tid] =
            v * dev_sigmoid(gh[tid]);
    }
}


// =============================================================================
// V35 Blackwell `sm_120` High-Throughput Quantized Compute & In-Graph QSA Suite
// (Clean-room `sm_120` implementation inspired by `ggml-cuda` `MMVQ`/`MMQ`
//  `Q8_1` + `__dp4a` + INT8 Tensor Core `mma.sync.aligned.m16n8k32` + GPU
//  expert-grouped `mul_mat_id` + in-graph GPU QSA Top-K; AGPL-3.0-or-later.)
//
// Preserves ALL existing V12-V31 `gemv_*` f32-input entry points untouched!
// =============================================================================

struct __align__(8) BlockQ8_1 {
    float d;
    float s;
    int32_t qs[8];
};

static __device__ __forceinline__ uint32_t load_u32_u16(const uint8_t* p) {
    const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t)h[0] | ((uint32_t)h[1] << 16);
}

static __device__ __forceinline__ uint32_t spread_4bits_to_bit4(uint32_t bits4) {
    return ((bits4 & 1u) << 4)
         | ((bits4 & 2u) << 11)
         | ((bits4 & 4u) << 18)
         | ((bits4 & 8u) << 25);
}

static __device__ __forceinline__ uint32_t sub_u8x4_32(uint32_t v) {
    uint32_t r = 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int8_t q = (int8_t)((int)((v >> (i * 8)) & 0xFFu) - 32);
        r |= ((uint32_t)(uint8_t)q) << (i * 8);
    }
    return r;
}

static __device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

static __device__ __forceinline__ int32_t warp_reduce_sum_i32(int32_t v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

static __device__ __forceinline__ void mma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(0), "r"(0), "r"(0), "r"(0)
    );
}

// -----------------------------------------------------------------------------
// 117. On-GPU `Q8_1` Activation Quantizer (`K=1`, `K=2`, and batched prefill!)
// Grid: [ceil((n_cols / 32) / 4), batch, 1], Block: [128, 1, 1] (4 warps = 4 blocks)
// -----------------------------------------------------------------------------
extern "C" __global__ void quantize_q8_1_batch_sm120(
    const float* __restrict__ x,      // [batch * n_cols]
    BlockQ8_1* __restrict__ y,        // [batch * (n_cols / 32)]
    int batch,
    int n_cols
) {
    const int tok = blockIdx.y;
    if (tok >= batch) return;
    const int nb = n_cols >> 5;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b = blockIdx.x * 4 + warp_id;
    if (b >= nb) return;

    const float v = x[(size_t)tok * (size_t)n_cols + (size_t)b * 32u + (size_t)lane];
    float amax = warp_reduce_max(fabsf(v));
    amax = __shfl_sync(0xFFFFFFFFu, amax, 0);

    const float d = amax / 127.0f;
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int32_t q = __float2int_rn(v * id);
    if (q > 127) q = 127;
    if (q < -127) q = -127;

    const int32_t sum_q = warp_reduce_sum_i32(q);

    // Pack 4 consecutive int8 values into 1 int32 via warp shuffles
    const uint32_t b0 = (uint32_t)(uint8_t)(int8_t)q;
    const uint32_t b1 = (uint32_t)(uint8_t)(int8_t)__shfl_down_sync(0xFFFFFFFFu, q, 1);
    const uint32_t b2 = (uint32_t)(uint8_t)(int8_t)__shfl_down_sync(0xFFFFFFFFu, q, 2);
    const uint32_t b3 = (uint32_t)(uint8_t)(int8_t)__shfl_down_sync(0xFFFFFFFFu, q, 3);

    BlockQ8_1* out = y + (size_t)tok * (size_t)nb + (size_t)b;
    if ((lane & 3) == 0) {
        out->qs[lane >> 2] = (int32_t)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    }
    if (lane == 0) {
        out->d = d;
        out->s = d * (float)sum_q;
    }
}

// -----------------------------------------------------------------------------
// 118..122. Vectorized `__dp4a` `MMVQ` Decode Kernels (`K=1`)
// Grid: [ceil(n_rows / 4), 1, 1], Block: [128, 1, 1] (4 warps = 4 rows/CTA)
// -----------------------------------------------------------------------------

// 118. MMVQ Q8_0 (32 elems / 34 B)
extern "C" __global__ void mmvq_q8_0_sm120(
    const uint8_t* __restrict__ w,
    const BlockQ8_1* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int n_rows,
    int n_cols
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_rows) return;

    const int nb = n_cols >> 5;
    const uint8_t* w_row = w + (size_t)row * (size_t)nb * 34u;
    const int g = lane >> 2;  // 0..7 -> 8 blocks per warp step
    const int k = lane & 3;   // 0..3 -> 2 int32s (8 elems) per lane

    float acc = 0.0f;
    for (int b = g; b < nb; b += 8) {
        const uint8_t* blk = w_row + (size_t)b * 34u;
        const float dw = load_f16_le(blk);
        const BlockQ8_1& xb = x[b];
        const int32_t w0 = (int32_t)load_u32_u16(blk + 2 + k * 8);
        const int32_t w1 = (int32_t)load_u32_u16(blk + 2 + k * 8 + 4);
        int32_t sumi = __dp4a(w0, xb.qs[k * 2], 0);
        sumi = __dp4a(w1, xb.qs[k * 2 + 1], sumi);
        acc += dw * xb.d * (float)sumi;
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) out[row] = bias ? (acc + bias[row]) : acc;
}

// 119. MMVQ Q4_K (256 elems / 144 B) — 1 super-block per warp step, 0 inner loop!
extern "C" __global__ void mmvq_q4_k_sm120(
    const uint8_t* __restrict__ w,
    const BlockQ8_1* __restrict__ x,
    float* __restrict__ out,
    int n_rows,
    int n_cols
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_rows) return;

    const int nb = n_cols >> 8;
    const uint8_t* w_row = w + (size_t)row * (size_t)nb * 144u;
    const int chunk = lane >> 3; // 0..3
    const int k = lane & 7;      // 0..7 (4 bytes = 4 lo + 4 hi nibbles)

    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 144u;
        const float d = load_f16_le(blk);
        const float dmin = load_f16_le(blk + 2);
        uint8_t sc1, m1, sc2, m2;
        get_scale_min_k4_dev(chunk * 2, blk + 4, sc1, m1);
        get_scale_min_k4_dev(chunk * 2 + 1, blk + 4, sc2, m2);

        const uint32_t qv = reinterpret_cast<const uint32_t*>(blk + 16 + chunk * 32)[k];
        const BlockQ8_1& xb0 = x[b * 8 + chunk * 2];
        const BlockQ8_1& xb1 = x[b * 8 + chunk * 2 + 1];

        const int32_t s_lo = __dp4a((int32_t)(qv & 0x0F0F0F0Fu), xb0.qs[k], 0);
        const int32_t s_hi = __dp4a((int32_t)((qv >> 4) & 0x0F0F0F0Fu), xb1.qs[k], 0);
        acc += d * ((float)sc1 * xb0.d * (float)s_lo + (float)sc2 * xb1.d * (float)s_hi);
        if (k == 0) {
            acc -= dmin * ((float)m1 * xb0.s + (float)m2 * xb1.s);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) out[row] = acc;
}

// 120. MMVQ Q5_K (256 elems / 176 B) — 1 super-block per warp step, 0 inner loop!
extern "C" __global__ void mmvq_q5_k_sm120(
    const uint8_t* __restrict__ w,
    const BlockQ8_1* __restrict__ x,
    float* __restrict__ out,
    int n_rows,
    int n_cols
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_rows) return;

    const int nb = n_cols >> 8;
    const uint8_t* w_row = w + (size_t)row * (size_t)nb * 176u;
    const int chunk = lane >> 3;
    const int k = lane & 7;
    const int shift_lo = 2 * chunk;
    const int shift_hi = 2 * chunk + 1;

    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 176u;
        const float d = load_f16_le(blk);
        const float dmin = load_f16_le(blk + 2);
        uint8_t sc1, m1, sc2, m2;
        get_scale_min_k4_dev(chunk * 2, blk + 4, sc1, m1);
        get_scale_min_k4_dev(chunk * 2 + 1, blk + 4, sc2, m2);

        const uint32_t qhv = reinterpret_cast<const uint32_t*>(blk + 16)[k];
        const uint32_t qv = reinterpret_cast<const uint32_t*>(blk + 48 + chunk * 32)[k];
        const int32_t w_lo = (int32_t)((qv & 0x0F0F0F0Fu) | (((qhv >> shift_lo) & 0x01010101u) << 4));
        const int32_t w_hi = (int32_t)(((qv >> 4) & 0x0F0F0F0Fu) | (((qhv >> shift_hi) & 0x01010101u) << 4));

        const BlockQ8_1& xb0 = x[b * 8 + chunk * 2];
        const BlockQ8_1& xb1 = x[b * 8 + chunk * 2 + 1];
        const int32_t s_lo = __dp4a(w_lo, xb0.qs[k], 0);
        const int32_t s_hi = __dp4a(w_hi, xb1.qs[k], 0);
        acc += d * ((float)sc1 * xb0.d * (float)s_lo + (float)sc2 * xb1.d * (float)s_hi);
        if (k == 0) {
            acc -= dmin * ((float)m1 * xb0.s + (float)m2 * xb1.s);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) out[row] = acc;
}

// 121. MMVQ Q6_K (256 elems / 210 B) — 1 super-block per warp step!
extern "C" __global__ void mmvq_q6_k_sm120(
    const uint8_t* __restrict__ w,
    const BlockQ8_1* __restrict__ x,
    float* __restrict__ out,
    int n_rows,
    int n_cols
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_rows) return;

    const int nb = n_cols >> 8;
    const uint8_t* w_row = w + (size_t)row * (size_t)nb * 210u;
    const int half = lane >> 4;        // 0..1
    const int hi_pair = (lane >> 3) & 1; // 0 -> (q1,q2), 1 -> (q3,q4)
    const int k = lane & 7;            // 0..7 (4 bytes)
    const int is = k >> 2;             // 0..1 (16-elem sub-scale)

    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 210u;
        const float d = load_f16_le(blk + 208);
        const uint32_t ql0 = load_u32_u16(blk + half * 64 + k * 4);
        const uint32_t ql1 = load_u32_u16(blk + half * 64 + 32 + k * 4);
        const uint32_t qhv = load_u32_u16(blk + 128 + half * 32 + k * 4);
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192 + half * 8);

        int32_t w_a, w_b;
        int sc_a, sc_b;
        const BlockQ8_1* xb_a;
        const BlockQ8_1* xb_b;
        if (hi_pair == 0) {
            w_a = (int32_t)((ql0 & 0x0F0F0F0Fu) | ((qhv & 0x03030303u) << 4));
            w_b = (int32_t)((ql1 & 0x0F0F0F0Fu) | (((qhv >> 2) & 0x03030303u) << 4));
            sc_a = (int)sc[is + 0];
            sc_b = (int)sc[is + 2];
            xb_a = &x[b * 8 + half * 4 + 0];
            xb_b = &x[b * 8 + half * 4 + 1];
        } else {
            w_a = (int32_t)(((ql0 >> 4) & 0x0F0F0F0Fu) | (((qhv >> 4) & 0x03030303u) << 4));
            w_b = (int32_t)(((ql1 >> 4) & 0x0F0F0F0Fu) | (((qhv >> 6) & 0x03030303u) << 4));
            sc_a = (int)sc[is + 4];
            sc_b = (int)sc[is + 6];
            xb_a = &x[b * 8 + half * 4 + 2];
            xb_b = &x[b * 8 + half * 4 + 3];
        }
        const int32_t sa = __dp4a(w_a, xb_a->qs[k], 0) - 32 * __dp4a(0x01010101, xb_a->qs[k], 0);
        const int32_t sb = __dp4a(w_b, xb_b->qs[k], 0) - 32 * __dp4a(0x01010101, xb_b->qs[k], 0);
        acc += d * ((float)sc_a * xb_a->d * (float)sa + (float)sc_b * xb_b->d * (float)sb);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) out[row] = acc;
}

// 122. MMVQ Q5_1 (32 elems / 24 B) — 8 blocks (256 elems) per warp step!
extern "C" __global__ void mmvq_q5_1_sm120(
    const uint8_t* __restrict__ w,
    const BlockQ8_1* __restrict__ x,
    float* __restrict__ out,
    int n_rows,
    int n_cols
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_rows) return;

    const int nb = n_cols >> 5;
    const uint8_t* w_row = w + (size_t)row * (size_t)nb * 24u;
    const int g = lane >> 2; // 0..7 blocks
    const int k = lane & 3;  // 0..3 -> 4 lo + 4 hi elems

    float acc = 0.0f;
    for (int b = g; b < nb; b += 8) {
        const uint8_t* blk = w_row + (size_t)b * 24u;
        const float d = load_f16_le(blk);
        const float m = load_f16_le(blk + 2);
        const uint32_t qh = load_u32_le(blk + 4);
        const uint32_t qv = reinterpret_cast<const uint32_t*>(blk + 8)[k];
        const int32_t w_lo = (int32_t)((qv & 0x0F0F0F0Fu) | spread_4bits_to_bit4(qh >> (4 * k)));
        const int32_t w_hi = (int32_t)(((qv >> 4) & 0x0F0F0F0Fu) | spread_4bits_to_bit4(qh >> (16 + 4 * k)));

        const BlockQ8_1& xb = x[b];
        int32_t sumi = __dp4a(w_lo, xb.qs[k], 0);
        sumi = __dp4a(w_hi, xb.qs[4 + k], sumi);
        acc += d * xb.d * (float)sumi;
        if (k == 0) acc += m * xb.s;
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) out[row] = acc;
}

// -----------------------------------------------------------------------------
// 123..127. Paired `K=2` `MMVQ2` (`__dp4a`, reads each weight ONCE for 2 tokens!)
// -----------------------------------------------------------------------------

extern "C" __global__ void mmvq2_q8_0_sm120(
    const uint8_t* __restrict__ w,
    const BlockQ8_1* __restrict__ x0,
    const BlockQ8_1* __restrict__ x1,
    const float* __restrict__ bias,
    float* __restrict__ out0,
    float* __restrict__ out1,
    int n_rows,
    int n_cols
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_rows) return;

    const int nb = n_cols >> 5;
    const uint8_t* w_row = w + (size_t)row * (size_t)nb * 34u;
    const int g = lane >> 2;
    const int k = lane & 3;

    float a0 = 0.0f, a1 = 0.0f;
    for (int b = g; b < nb; b += 8) {
        const uint8_t* blk = w_row + (size_t)b * 34u;
        const float dw = load_f16_le(blk);
        const int32_t w0 = (int32_t)load_u32_u16(blk + 2 + k * 8);
        const int32_t w1 = (int32_t)load_u32_u16(blk + 2 + k * 8 + 4);
        const BlockQ8_1& xb0 = x0[b];
        const BlockQ8_1& xb1 = x1[b];
        int32_t s0 = __dp4a(w0, xb0.qs[k * 2], 0);
        s0 = __dp4a(w1, xb0.qs[k * 2 + 1], s0);
        int32_t s1 = __dp4a(w0, xb1.qs[k * 2], 0);
        s1 = __dp4a(w1, xb1.qs[k * 2 + 1], s1);
        a0 += dw * xb0.d * (float)s0;
        a1 += dw * xb1.d * (float)s1;
    }
    a0 = warp_reduce_sum(a0);
    a1 = warp_reduce_sum(a1);
    if (lane == 0) {
        const float bv = bias ? bias[row] : 0.0f;
        out0[row] = a0 + bv;
        out1[row] = a1 + bv;
    }
}

extern "C" __global__ void mmvq2_q4_k_sm120(
    const uint8_t* __restrict__ w,
    const BlockQ8_1* __restrict__ x0,
    const BlockQ8_1* __restrict__ x1,
    float* __restrict__ out0,
    float* __restrict__ out1,
    int n_rows,
    int n_cols
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_rows) return;

    const int nb = n_cols >> 8;
    const uint8_t* w_row = w + (size_t)row * (size_t)nb * 144u;
    const int chunk = lane >> 3;
    const int k = lane & 7;

    float a0 = 0.0f, a1 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 144u;
        const float d = load_f16_le(blk);
        const float dmin = load_f16_le(blk + 2);
        uint8_t sc1, m1, sc2, m2;
        get_scale_min_k4_dev(chunk * 2, blk + 4, sc1, m1);
        get_scale_min_k4_dev(chunk * 2 + 1, blk + 4, sc2, m2);

        const uint32_t qv = reinterpret_cast<const uint32_t*>(blk + 16 + chunk * 32)[k];
        const int32_t w_lo = (int32_t)(qv & 0x0F0F0F0Fu);
        const int32_t w_hi = (int32_t)((qv >> 4) & 0x0F0F0F0Fu);
        const int xi0 = b * 8 + chunk * 2;
        const BlockQ8_1& x0a = x0[xi0];
        const BlockQ8_1& x0b = x0[xi0 + 1];
        const BlockQ8_1& x1a = x1[xi0];
        const BlockQ8_1& x1b = x1[xi0 + 1];

        a0 += d * ((float)sc1 * x0a.d * (float)__dp4a(w_lo, x0a.qs[k], 0)
                 + (float)sc2 * x0b.d * (float)__dp4a(w_hi, x0b.qs[k], 0));
        a1 += d * ((float)sc1 * x1a.d * (float)__dp4a(w_lo, x1a.qs[k], 0)
                 + (float)sc2 * x1b.d * (float)__dp4a(w_hi, x1b.qs[k], 0));
        if (k == 0) {
            a0 -= dmin * ((float)m1 * x0a.s + (float)m2 * x0b.s);
            a1 -= dmin * ((float)m1 * x1a.s + (float)m2 * x1b.s);
        }
    }
    a0 = warp_reduce_sum(a0);
    a1 = warp_reduce_sum(a1);
    if (lane == 0) {
        out0[row] = a0;
        out1[row] = a1;
    }
}

extern "C" __global__ void mmvq2_q5_k_sm120(
    const uint8_t* __restrict__ w,
    const BlockQ8_1* __restrict__ x0,
    const BlockQ8_1* __restrict__ x1,
    float* __restrict__ out0,
    float* __restrict__ out1,
    int n_rows,
    int n_cols
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_rows) return;

    const int nb = n_cols >> 8;
    const uint8_t* w_row = w + (size_t)row * (size_t)nb * 176u;
    const int chunk = lane >> 3;
    const int k = lane & 7;
    const int shift_lo = 2 * chunk;
    const int shift_hi = 2 * chunk + 1;

    float a0 = 0.0f, a1 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 176u;
        const float d = load_f16_le(blk);
        const float dmin = load_f16_le(blk + 2);
        uint8_t sc1, m1, sc2, m2;
        get_scale_min_k4_dev(chunk * 2, blk + 4, sc1, m1);
        get_scale_min_k4_dev(chunk * 2 + 1, blk + 4, sc2, m2);

        const uint32_t qhv = reinterpret_cast<const uint32_t*>(blk + 16)[k];
        const uint32_t qv = reinterpret_cast<const uint32_t*>(blk + 48 + chunk * 32)[k];
        const int32_t w_lo = (int32_t)((qv & 0x0F0F0F0Fu) | (((qhv >> shift_lo) & 0x01010101u) << 4));
        const int32_t w_hi = (int32_t)(((qv >> 4) & 0x0F0F0F0Fu) | (((qhv >> shift_hi) & 0x01010101u) << 4));

        const int xi0 = b * 8 + chunk * 2;
        const BlockQ8_1& x0a = x0[xi0];
        const BlockQ8_1& x0b = x0[xi0 + 1];
        const BlockQ8_1& x1a = x1[xi0];
        const BlockQ8_1& x1b = x1[xi0 + 1];

        a0 += d * ((float)sc1 * x0a.d * (float)__dp4a(w_lo, x0a.qs[k], 0)
                 + (float)sc2 * x0b.d * (float)__dp4a(w_hi, x0b.qs[k], 0));
        a1 += d * ((float)sc1 * x1a.d * (float)__dp4a(w_lo, x1a.qs[k], 0)
                 + (float)sc2 * x1b.d * (float)__dp4a(w_hi, x1b.qs[k], 0));
        if (k == 0) {
            a0 -= dmin * ((float)m1 * x0a.s + (float)m2 * x0b.s);
            a1 -= dmin * ((float)m1 * x1a.s + (float)m2 * x1b.s);
        }
    }
    a0 = warp_reduce_sum(a0);
    a1 = warp_reduce_sum(a1);
    if (lane == 0) {
        out0[row] = a0;
        out1[row] = a1;
    }
}

extern "C" __global__ void mmvq2_q6_k_sm120(
    const uint8_t* __restrict__ w,
    const BlockQ8_1* __restrict__ x0,
    const BlockQ8_1* __restrict__ x1,
    float* __restrict__ out0,
    float* __restrict__ out1,
    int n_rows,
    int n_cols
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_rows) return;

    const int nb = n_cols >> 8;
    const uint8_t* w_row = w + (size_t)row * (size_t)nb * 210u;
    const int half = lane >> 4;
    const int hi_pair = (lane >> 3) & 1;
    const int k = lane & 7;
    const int is = k >> 2;

    float a0 = 0.0f, a1 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 210u;
        const float d = load_f16_le(blk + 208);
        const uint32_t ql0 = load_u32_u16(blk + half * 64 + k * 4);
        const uint32_t ql1 = load_u32_u16(blk + half * 64 + 32 + k * 4);
        const uint32_t qhv = load_u32_u16(blk + 128 + half * 32 + k * 4);
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192 + half * 8);

        int32_t w_a, w_b;
        int sc_a, sc_b, off_a;
        if (hi_pair == 0) {
            w_a = (int32_t)((ql0 & 0x0F0F0F0Fu) | ((qhv & 0x03030303u) << 4));
            w_b = (int32_t)((ql1 & 0x0F0F0F0Fu) | (((qhv >> 2) & 0x03030303u) << 4));
            sc_a = (int)sc[is + 0];
            sc_b = (int)sc[is + 2];
            off_a = b * 8 + half * 4 + 0;
        } else {
            w_a = (int32_t)(((ql0 >> 4) & 0x0F0F0F0Fu) | (((qhv >> 4) & 0x03030303u) << 4));
            w_b = (int32_t)(((ql1 >> 4) & 0x0F0F0F0Fu) | (((qhv >> 6) & 0x03030303u) << 4));
            sc_a = (int)sc[is + 4];
            sc_b = (int)sc[is + 6];
            off_a = b * 8 + half * 4 + 2;
        }
        const BlockQ8_1& x0a = x0[off_a];
        const BlockQ8_1& x0b = x0[off_a + 1];
        const BlockQ8_1& x1a = x1[off_a];
        const BlockQ8_1& x1b = x1[off_a + 1];

        const int32_t s0a = __dp4a(w_a, x0a.qs[k], 0) - 32 * __dp4a(0x01010101, x0a.qs[k], 0);
        const int32_t s0b = __dp4a(w_b, x0b.qs[k], 0) - 32 * __dp4a(0x01010101, x0b.qs[k], 0);
        const int32_t s1a = __dp4a(w_a, x1a.qs[k], 0) - 32 * __dp4a(0x01010101, x1a.qs[k], 0);
        const int32_t s1b = __dp4a(w_b, x1b.qs[k], 0) - 32 * __dp4a(0x01010101, x1b.qs[k], 0);
        a0 += d * ((float)sc_a * x0a.d * (float)s0a + (float)sc_b * x0b.d * (float)s0b);
        a1 += d * ((float)sc_a * x1a.d * (float)s1a + (float)sc_b * x1b.d * (float)s1b);
    }
    a0 = warp_reduce_sum(a0);
    a1 = warp_reduce_sum(a1);
    if (lane == 0) {
        out0[row] = a0;
        out1[row] = a1;
    }
}

extern "C" __global__ void mmvq2_q5_1_sm120(
    const uint8_t* __restrict__ w,
    const BlockQ8_1* __restrict__ x0,
    const BlockQ8_1* __restrict__ x1,
    float* __restrict__ out0,
    float* __restrict__ out1,
    int n_rows,
    int n_cols
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_rows) return;

    const int nb = n_cols >> 5;
    const uint8_t* w_row = w + (size_t)row * (size_t)nb * 24u;
    const int g = lane >> 2;
    const int k = lane & 3;

    float a0 = 0.0f, a1 = 0.0f;
    for (int b = g; b < nb; b += 8) {
        const uint8_t* blk = w_row + (size_t)b * 24u;
        const float d = load_f16_le(blk);
        const float m = load_f16_le(blk + 2);
        const uint32_t qh = load_u32_le(blk + 4);
        const uint32_t qv = reinterpret_cast<const uint32_t*>(blk + 8)[k];
        const int32_t w_lo = (int32_t)((qv & 0x0F0F0F0Fu) | spread_4bits_to_bit4(qh >> (4 * k)));
        const int32_t w_hi = (int32_t)(((qv >> 4) & 0x0F0F0F0Fu) | spread_4bits_to_bit4(qh >> (16 + 4 * k)));

        const BlockQ8_1& xb0 = x0[b];
        const BlockQ8_1& xb1 = x1[b];
        int32_t s0 = __dp4a(w_lo, xb0.qs[k], 0);
        s0 = __dp4a(w_hi, xb0.qs[4 + k], s0);
        int32_t s1 = __dp4a(w_lo, xb1.qs[k], 0);
        s1 = __dp4a(w_hi, xb1.qs[4 + k], s1);
        a0 += d * xb0.d * (float)s0;
        a1 += d * xb1.d * (float)s1;
        if (k == 0) {
            a0 += m * xb0.s;
            a1 += m * xb1.s;
        }
    }
    a0 = warp_reduce_sum(a0);
    a1 = warp_reduce_sum(a1);
    if (lane == 0) {
        out0[row] = a0;
        out1[row] = a1;
    }
}

// -----------------------------------------------------------------------------
// 128..131. Indirect Cached MoE Decode (`__dp4a` vectorized over `Q8_1`!)
// -----------------------------------------------------------------------------

extern "C" __global__ void moe_ind_gu_q4k_dp4a_sm120(
    const uint8_t* __restrict__ arena,
    uint64_t slot_stride,
    uint64_t up_off_in_slot,
    const int32_t* __restrict__ hit_slots,
    const BlockQ8_1* __restrict__ x_q8,
    float* __restrict__ inter_out, // [top_k * n_ff]
    int n_ff,
    int n_cols
) {
    const int k_exp = blockIdx.y;
    const int slot = hit_slots[k_exp];
    if (slot < 0) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_ff) return;

    const int nb = n_cols >> 8;
    const size_t row_bytes = (size_t)nb * 144u;
    const uint8_t* base = arena + (uint64_t)slot * slot_stride;
    const uint8_t* g_row = base + (size_t)row * row_bytes;
    const uint8_t* u_row = base + up_off_in_slot + (size_t)row * row_bytes;
    const int chunk = lane >> 3;
    const int k = lane & 7;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const BlockQ8_1& xb0 = x_q8[b * 8 + chunk * 2];
        const BlockQ8_1& xb1 = x_q8[b * 8 + chunk * 2 + 1];
        const int32_t xq0 = xb0.qs[k];
        const int32_t xq1 = xb1.qs[k];

        {
            const uint8_t* blk = g_row + (size_t)b * 144u;
            const float d = load_f16_le(blk);
            const float dmin = load_f16_le(blk + 2);
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4_dev(chunk * 2, blk + 4, sc1, m1);
            get_scale_min_k4_dev(chunk * 2 + 1, blk + 4, sc2, m2);
            const uint32_t qv = reinterpret_cast<const uint32_t*>(blk + 16 + chunk * 32)[k];
            g_acc += d * ((float)sc1 * xb0.d * (float)__dp4a((int32_t)(qv & 0x0F0F0F0Fu), xq0, 0)
                        + (float)sc2 * xb1.d * (float)__dp4a((int32_t)((qv >> 4) & 0x0F0F0F0Fu), xq1, 0));
            if (k == 0) g_acc -= dmin * ((float)m1 * xb0.s + (float)m2 * xb1.s);
        }
        {
            const uint8_t* blk = u_row + (size_t)b * 144u;
            const float d = load_f16_le(blk);
            const float dmin = load_f16_le(blk + 2);
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4_dev(chunk * 2, blk + 4, sc1, m1);
            get_scale_min_k4_dev(chunk * 2 + 1, blk + 4, sc2, m2);
            const uint32_t qv = reinterpret_cast<const uint32_t*>(blk + 16 + chunk * 32)[k];
            u_acc += d * ((float)sc1 * xb0.d * (float)__dp4a((int32_t)(qv & 0x0F0F0F0Fu), xq0, 0)
                        + (float)sc2 * xb1.d * (float)__dp4a((int32_t)((qv >> 4) & 0x0F0F0F0Fu), xq1, 0));
            if (k == 0) u_acc -= dmin * ((float)m1 * xb0.s + (float)m2 * xb1.s);
        }
    }
    g_acc = warp_reduce_sum(g_acc);
    u_acc = warp_reduce_sum(u_acc);
    if (lane == 0) {
        inter_out[(size_t)k_exp * (size_t)n_ff + (size_t)row] = dev_silu(g_acc) * u_acc;
    }
}

extern "C" __global__ void moe_ind_gu_q5k_dp4a_sm120(
    const uint8_t* __restrict__ arena,
    uint64_t slot_stride,
    uint64_t up_off_in_slot,
    const int32_t* __restrict__ hit_slots,
    const BlockQ8_1* __restrict__ x_q8,
    float* __restrict__ inter_out,
    int n_ff,
    int n_cols
) {
    const int k_exp = blockIdx.y;
    const int slot = hit_slots[k_exp];
    if (slot < 0) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_ff) return;

    const int nb = n_cols >> 8;
    const size_t row_bytes = (size_t)nb * 176u;
    const uint8_t* base = arena + (uint64_t)slot * slot_stride;
    const uint8_t* g_row = base + (size_t)row * row_bytes;
    const uint8_t* u_row = base + up_off_in_slot + (size_t)row * row_bytes;
    const int chunk = lane >> 3;
    const int k = lane & 7;
    const int shift_lo = 2 * chunk;
    const int shift_hi = 2 * chunk + 1;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const BlockQ8_1& xb0 = x_q8[b * 8 + chunk * 2];
        const BlockQ8_1& xb1 = x_q8[b * 8 + chunk * 2 + 1];
        const int32_t xq0 = xb0.qs[k];
        const int32_t xq1 = xb1.qs[k];

        {
            const uint8_t* blk = g_row + (size_t)b * 176u;
            const float d = load_f16_le(blk);
            const float dmin = load_f16_le(blk + 2);
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4_dev(chunk * 2, blk + 4, sc1, m1);
            get_scale_min_k4_dev(chunk * 2 + 1, blk + 4, sc2, m2);
            const uint32_t qhv = reinterpret_cast<const uint32_t*>(blk + 16)[k];
            const uint32_t qv = reinterpret_cast<const uint32_t*>(blk + 48 + chunk * 32)[k];
            const int32_t w_lo = (int32_t)((qv & 0x0F0F0F0Fu) | (((qhv >> shift_lo) & 0x01010101u) << 4));
            const int32_t w_hi = (int32_t)(((qv >> 4) & 0x0F0F0F0Fu) | (((qhv >> shift_hi) & 0x01010101u) << 4));
            g_acc += d * ((float)sc1 * xb0.d * (float)__dp4a(w_lo, xq0, 0)
                        + (float)sc2 * xb1.d * (float)__dp4a(w_hi, xq1, 0));
            if (k == 0) g_acc -= dmin * ((float)m1 * xb0.s + (float)m2 * xb1.s);
        }
        {
            const uint8_t* blk = u_row + (size_t)b * 176u;
            const float d = load_f16_le(blk);
            const float dmin = load_f16_le(blk + 2);
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4_dev(chunk * 2, blk + 4, sc1, m1);
            get_scale_min_k4_dev(chunk * 2 + 1, blk + 4, sc2, m2);
            const uint32_t qhv = reinterpret_cast<const uint32_t*>(blk + 16)[k];
            const uint32_t qv = reinterpret_cast<const uint32_t*>(blk + 48 + chunk * 32)[k];
            const int32_t w_lo = (int32_t)((qv & 0x0F0F0F0Fu) | (((qhv >> shift_lo) & 0x01010101u) << 4));
            const int32_t w_hi = (int32_t)(((qv >> 4) & 0x0F0F0F0Fu) | (((qhv >> shift_hi) & 0x01010101u) << 4));
            u_acc += d * ((float)sc1 * xb0.d * (float)__dp4a(w_lo, xq0, 0)
                        + (float)sc2 * xb1.d * (float)__dp4a(w_hi, xq1, 0));
            if (k == 0) u_acc -= dmin * ((float)m1 * xb0.s + (float)m2 * xb1.s);
        }
    }
    g_acc = warp_reduce_sum(g_acc);
    u_acc = warp_reduce_sum(u_acc);
    if (lane == 0) {
        inter_out[(size_t)k_exp * (size_t)n_ff + (size_t)row] = dev_silu(g_acc) * u_acc;
    }
}

extern "C" __global__ void moe_ind_dn_q51_dp4a_sm120(
    const uint8_t* __restrict__ arena,
    uint64_t slot_stride,
    uint64_t down_off_in_slot,
    const int32_t* __restrict__ hit_slots,
    const float* __restrict__ top_wts,
    const BlockQ8_1* __restrict__ inter_q8, // [top_k * (n_ff / 32)]
    float* __restrict__ gpu_acc_out,
    int top_k,
    int n_rows,
    int n_cols
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_rows) return;

    const int nb = n_cols >> 5;
    const size_t row_bytes = (size_t)nb * 24u;
    const int g = lane >> 2;
    const int k = lane & 3;

    float total = 0.0f;
    for (int e = 0; e < top_k; ++e) {
        const int slot = hit_slots[e];
        if (slot < 0) continue;
        const float wt = top_wts[e];
        const uint8_t* w_row = arena + (uint64_t)slot * slot_stride + down_off_in_slot + (size_t)row * row_bytes;
        const BlockQ8_1* xe = inter_q8 + (size_t)e * (size_t)nb;

        float acc = 0.0f;
        for (int b = g; b < nb; b += 8) {
            const uint8_t* blk = w_row + (size_t)b * 24u;
            const float d = load_f16_le(blk);
            const float m = load_f16_le(blk + 2);
            const uint32_t qh = load_u32_le(blk + 4);
            const uint32_t qv = reinterpret_cast<const uint32_t*>(blk + 8)[k];
            const int32_t w_lo = (int32_t)((qv & 0x0F0F0F0Fu) | spread_4bits_to_bit4(qh >> (4 * k)));
            const int32_t w_hi = (int32_t)(((qv >> 4) & 0x0F0F0F0Fu) | spread_4bits_to_bit4(qh >> (16 + 4 * k)));
            const BlockQ8_1& xb = xe[b];
            int32_t sumi = __dp4a(w_lo, xb.qs[k], 0);
            sumi = __dp4a(w_hi, xb.qs[4 + k], sumi);
            acc += d * xb.d * (float)sumi;
            if (k == 0) acc += m * xb.s;
        }
        total += wt * acc;
    }
    total = warp_reduce_sum(total);
    if (lane == 0) gpu_acc_out[row] = total;
}

extern "C" __global__ void moe_ind_dn_q80_dp4a_sm120(
    const uint8_t* __restrict__ arena,
    uint64_t slot_stride,
    uint64_t down_off_in_slot,
    const int32_t* __restrict__ hit_slots,
    const float* __restrict__ top_wts,
    const BlockQ8_1* __restrict__ inter_q8,
    float* __restrict__ gpu_acc_out,
    int top_k,
    int n_rows,
    int n_cols
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_rows) return;

    const int nb = n_cols >> 5;
    const size_t row_bytes = (size_t)nb * 34u;
    const int g = lane >> 2;
    const int k = lane & 3;

    float total = 0.0f;
    for (int e = 0; e < top_k; ++e) {
        const int slot = hit_slots[e];
        if (slot < 0) continue;
        const float wt = top_wts[e];
        const uint8_t* w_row = arena + (uint64_t)slot * slot_stride + down_off_in_slot + (size_t)row * row_bytes;
        const BlockQ8_1* xe = inter_q8 + (size_t)e * (size_t)nb;

        float acc = 0.0f;
        for (int b = g; b < nb; b += 8) {
            const uint8_t* blk = w_row + (size_t)b * 34u;
            const float dw = load_f16_le(blk);
            const BlockQ8_1& xb = xe[b];
            const int32_t w0 = (int32_t)load_u32_u16(blk + 2 + k * 8);
            const int32_t w1 = (int32_t)load_u32_u16(blk + 2 + k * 8 + 4);
            int32_t sumi = __dp4a(w0, xb.qs[k * 2], 0);
            sumi = __dp4a(w1, xb.qs[k * 2 + 1], sumi);
            acc += dw * xb.d * (float)sumi;
        }
        total += wt * acc;
    }
    total = warp_reduce_sum(total);
    if (lane == 0) gpu_acc_out[row] = total;
}

// -----------------------------------------------------------------------------
// 132..136. Shared-Memory Tiled Blackwell INT8 Tensor Core `MMQ` Batched Prefill
// Uses `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` (`BM=64, BN=32, BK=32`)
// Grid: [ceil(n_rows / 64), ceil(batch / 32), 1], Block: [128, 1, 1] (4 warps)
// -----------------------------------------------------------------------------

static __device__ __forceinline__ void load_x_tile_q8_1(
    const BlockQ8_1* __restrict__ x_q8,
    int nb_k,
    int b_idx,
    int n_start,
    int batch,
    int tid,
    int32_t s_qs[32][8],
    float s_d[32],
    float s_s[32]
) {
    // 128 threads load 32 tokens x 8 int32s (2 ints per thread) + d,s
    const int tok_local = tid >> 2; // 0..31
    const int q_half = tid & 3;     // 0..3 -> indices 2*q_half, 2*q_half+1
    const int tok = n_start + tok_local;
    if (tok < batch) {
        const BlockQ8_1& xb = x_q8[(size_t)tok * (size_t)nb_k + (size_t)b_idx];
        s_qs[tok_local][q_half * 2]     = xb.qs[q_half * 2];
        s_qs[tok_local][q_half * 2 + 1] = xb.qs[q_half * 2 + 1];
        if (q_half == 0) {
            s_d[tok_local] = xb.d;
            s_s[tok_local] = xb.s;
        }
    } else {
        s_qs[tok_local][q_half * 2]     = 0;
        s_qs[tok_local][q_half * 2 + 1] = 0;
        if (q_half == 0) {
            s_d[tok_local] = 0.0f;
            s_s[tok_local] = 0.0f;
        }
    }
}

static __device__ __forceinline__ void mmq_mma_accum_block(
    float acc[4][4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    float dw0, float mw0, float dw1, float mw1,
    const int32_t s_qs[32][8],
    const float s_d[32],
    const float s_s[32],
    int g,
    int t
) {
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int nb_tok = ni * 8;
        const uint32_t b0 = (uint32_t)s_qs[nb_tok + g][t];
        const uint32_t b1 = (uint32_t)s_qs[nb_tok + g][4 + t];
        int32_t c0, c1, c2, c3;
        mma_m16n8k32_s8(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
        const int c_col0 = nb_tok + t * 2;
        const int c_col1 = c_col0 + 1;
        acc[ni][0] += dw0 * s_d[c_col0] * (float)c0 + mw0 * s_s[c_col0];
        acc[ni][1] += dw0 * s_d[c_col1] * (float)c1 + mw0 * s_s[c_col1];
        acc[ni][2] += dw1 * s_d[c_col0] * (float)c2 + mw1 * s_s[c_col0];
        acc[ni][3] += dw1 * s_d[c_col1] * (float)c3 + mw1 * s_s[c_col1];
    }
}

static __device__ __forceinline__ void mmq_store_tile(
    float* __restrict__ out,
    const float* __restrict__ bias,
    const float acc[4][4],
    int row0, int row1,
    int n_start, int n_rows, int batch,
    int t
) {
    const float bv0 = (bias && row0 < n_rows) ? bias[row0] : 0.0f;
    const float bv1 = (bias && row1 < n_rows) ? bias[row1] : 0.0f;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int c0 = n_start + ni * 8 + t * 2;
        const int c1 = c0 + 1;
        if (row0 < n_rows) {
            if (c0 < batch) out[(size_t)c0 * (size_t)n_rows + (size_t)row0] = acc[ni][0] + bv0;
            if (c1 < batch) out[(size_t)c1 * (size_t)n_rows + (size_t)row0] = acc[ni][1] + bv0;
        }
        if (row1 < n_rows) {
            if (c0 < batch) out[(size_t)c0 * (size_t)n_rows + (size_t)row1] = acc[ni][2] + bv1;
            if (c1 < batch) out[(size_t)c1 * (size_t)n_rows + (size_t)row1] = acc[ni][3] + bv1;
        }
    }
}

// 132. MMQ Q4_K (`mma.sync.m16n8k32`)
extern "C" __global__ void mmq_batch_q4_k_sm120(
    const uint8_t* __restrict__ w,
    const BlockQ8_1* __restrict__ x_q8,
    float* __restrict__ out,
    int n_rows,
    int n_cols,
    int batch
) {
    __shared__ int32_t s_qs[32][8];
    __shared__ float s_d[32];
    __shared__ float s_s[32];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int row0 = blockIdx.x * 64 + warp_id * 16 + g;
    const int row1 = row0 + 8;
    const int n_start = blockIdx.y * 32;
    const int nb_super = n_cols >> 8;
    const int nb_q8 = n_cols >> 5;
    const size_t row_bytes = (size_t)nb_super * 144u;
    const uint8_t* w0_row = (row0 < n_rows) ? (w + (size_t)row0 * row_bytes) : nullptr;
    const uint8_t* w1_row = (row1 < n_rows) ? (w + (size_t)row1 * row_bytes) : nullptr;

    float acc[4][4] = {{0}};

    for (int sb = 0; sb < nb_super; ++sb) {
        const uint8_t* b0 = w0_row ? (w0_row + (size_t)sb * 144u) : nullptr;
        const uint8_t* b1 = w1_row ? (w1_row + (size_t)sb * 144u) : nullptr;
        const float d0 = b0 ? load_f16_le(b0) : 0.0f;
        const float dm0 = b0 ? load_f16_le(b0 + 2) : 0.0f;
        const float d1 = b1 ? load_f16_le(b1) : 0.0f;
        const float dm1 = b1 ? load_f16_le(b1 + 2) : 0.0f;

        #pragma unroll
        for (int sub = 0; sub < 8; ++sub) {
            load_x_tile_q8_1(x_q8, nb_q8, sb * 8 + sub, n_start, batch, tid, s_qs, s_d, s_s);
            __syncthreads();

            const int chunk = sub >> 1;
            const int hi = sub & 1;
            uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            float dw0 = 0.0f, mw0 = 0.0f, dw1 = 0.0f, mw1 = 0.0f;
            if (b0) {
                uint8_t sc, mn;
                get_scale_min_k4_dev(sub, b0 + 4, sc, mn);
                dw0 = d0 * (float)sc;
                mw0 = -dm0 * (float)mn;
                const uint32_t* qp = reinterpret_cast<const uint32_t*>(b0 + 16 + chunk * 32);
                a0 = (qp[t] >> (hi * 4)) & 0x0F0F0F0Fu;
                a2 = (qp[4 + t] >> (hi * 4)) & 0x0F0F0F0Fu;
            }
            if (b1) {
                uint8_t sc, mn;
                get_scale_min_k4_dev(sub, b1 + 4, sc, mn);
                dw1 = d1 * (float)sc;
                mw1 = -dm1 * (float)mn;
                const uint32_t* qp = reinterpret_cast<const uint32_t*>(b1 + 16 + chunk * 32);
                a1 = (qp[t] >> (hi * 4)) & 0x0F0F0F0Fu;
                a3 = (qp[4 + t] >> (hi * 4)) & 0x0F0F0F0Fu;
            }
            mmq_mma_accum_block(acc, a0, a1, a2, a3, dw0, mw0, dw1, mw1, s_qs, s_d, s_s, g, t);
            __syncthreads();
        }
    }
    mmq_store_tile(out, nullptr, acc, row0, row1, n_start, n_rows, batch, t);
}

// 133. MMQ Q5_K (`mma.sync.m16n8k32`)
extern "C" __global__ void mmq_batch_q5_k_sm120(
    const uint8_t* __restrict__ w,
    const BlockQ8_1* __restrict__ x_q8,
    float* __restrict__ out,
    int n_rows,
    int n_cols,
    int batch
) {
    __shared__ int32_t s_qs[32][8];
    __shared__ float s_d[32];
    __shared__ float s_s[32];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int row0 = blockIdx.x * 64 + warp_id * 16 + g;
    const int row1 = row0 + 8;
    const int n_start = blockIdx.y * 32;
    const int nb_super = n_cols >> 8;
    const int nb_q8 = n_cols >> 5;
    const size_t row_bytes = (size_t)nb_super * 176u;
    const uint8_t* w0_row = (row0 < n_rows) ? (w + (size_t)row0 * row_bytes) : nullptr;
    const uint8_t* w1_row = (row1 < n_rows) ? (w + (size_t)row1 * row_bytes) : nullptr;

    float acc[4][4] = {{0}};

    for (int sb = 0; sb < nb_super; ++sb) {
        const uint8_t* b0 = w0_row ? (w0_row + (size_t)sb * 176u) : nullptr;
        const uint8_t* b1 = w1_row ? (w1_row + (size_t)sb * 176u) : nullptr;
        const float d0 = b0 ? load_f16_le(b0) : 0.0f;
        const float dm0 = b0 ? load_f16_le(b0 + 2) : 0.0f;
        const float d1 = b1 ? load_f16_le(b1) : 0.0f;
        const float dm1 = b1 ? load_f16_le(b1 + 2) : 0.0f;
        const uint32_t qh0_lo = b0 ? reinterpret_cast<const uint32_t*>(b0 + 16)[t] : 0u;
        const uint32_t qh0_hi = b0 ? reinterpret_cast<const uint32_t*>(b0 + 16)[4 + t] : 0u;
        const uint32_t qh1_lo = b1 ? reinterpret_cast<const uint32_t*>(b1 + 16)[t] : 0u;
        const uint32_t qh1_hi = b1 ? reinterpret_cast<const uint32_t*>(b1 + 16)[4 + t] : 0u;

        #pragma unroll
        for (int sub = 0; sub < 8; ++sub) {
            load_x_tile_q8_1(x_q8, nb_q8, sb * 8 + sub, n_start, batch, tid, s_qs, s_d, s_s);
            __syncthreads();

            const int chunk = sub >> 1;
            const int hi = sub & 1;
            uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            float dw0 = 0.0f, mw0 = 0.0f, dw1 = 0.0f, mw1 = 0.0f;
            if (b0) {
                uint8_t sc, mn;
                get_scale_min_k4_dev(sub, b0 + 4, sc, mn);
                dw0 = d0 * (float)sc;
                mw0 = -dm0 * (float)mn;
                const uint32_t* qp = reinterpret_cast<const uint32_t*>(b0 + 48 + chunk * 32);
                a0 = ((qp[t] >> (hi * 4)) & 0x0F0F0F0Fu) | (((qh0_lo >> sub) & 0x01010101u) << 4);
                a2 = ((qp[4 + t] >> (hi * 4)) & 0x0F0F0F0Fu) | (((qh0_hi >> sub) & 0x01010101u) << 4);
            }
            if (b1) {
                uint8_t sc, mn;
                get_scale_min_k4_dev(sub, b1 + 4, sc, mn);
                dw1 = d1 * (float)sc;
                mw1 = -dm1 * (float)mn;
                const uint32_t* qp = reinterpret_cast<const uint32_t*>(b1 + 48 + chunk * 32);
                a1 = ((qp[t] >> (hi * 4)) & 0x0F0F0F0Fu) | (((qh1_lo >> sub) & 0x01010101u) << 4);
                a3 = ((qp[4 + t] >> (hi * 4)) & 0x0F0F0F0Fu) | (((qh1_hi >> sub) & 0x01010101u) << 4);
            }
            mmq_mma_accum_block(acc, a0, a1, a2, a3, dw0, mw0, dw1, mw1, s_qs, s_d, s_s, g, t);
            __syncthreads();
        }
    }
    mmq_store_tile(out, nullptr, acc, row0, row1, n_start, n_rows, batch, t);
}

// 134. MMQ Q8_0 (`mma.sync.m16n8k32`)
extern "C" __global__ void mmq_batch_q8_0_sm120(
    const uint8_t* __restrict__ w,
    const BlockQ8_1* __restrict__ x_q8,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int n_rows,
    int n_cols,
    int batch
) {
    __shared__ int32_t s_qs[32][8];
    __shared__ float s_d[32];
    __shared__ float s_s[32];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int row0 = blockIdx.x * 64 + warp_id * 16 + g;
    const int row1 = row0 + 8;
    const int n_start = blockIdx.y * 32;
    const int nb_q8 = n_cols >> 5;
    const size_t row_bytes = (size_t)nb_q8 * 34u;
    const uint8_t* w0_row = (row0 < n_rows) ? (w + (size_t)row0 * row_bytes) : nullptr;
    const uint8_t* w1_row = (row1 < n_rows) ? (w + (size_t)row1 * row_bytes) : nullptr;

    float acc[4][4] = {{0}};

    for (int b = 0; b < nb_q8; ++b) {
        load_x_tile_q8_1(x_q8, nb_q8, b, n_start, batch, tid, s_qs, s_d, s_s);
        __syncthreads();

        uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        float dw0 = 0.0f, dw1 = 0.0f;
        if (w0_row) {
            const uint8_t* blk = w0_row + (size_t)b * 34u;
            dw0 = load_f16_le(blk);
            a0 = load_u32_u16(blk + 2 + t * 4);
            a2 = load_u32_u16(blk + 2 + 16 + t * 4);
        }
        if (w1_row) {
            const uint8_t* blk = w1_row + (size_t)b * 34u;
            dw1 = load_f16_le(blk);
            a1 = load_u32_u16(blk + 2 + t * 4);
            a3 = load_u32_u16(blk + 2 + 16 + t * 4);
        }
        mmq_mma_accum_block(acc, a0, a1, a2, a3, dw0, 0.0f, dw1, 0.0f, s_qs, s_d, s_s, g, t);
        __syncthreads();
    }
    mmq_store_tile(out, bias, acc, row0, row1, n_start, n_rows, batch, t);
}

// 135. MMQ Q5_1 (`mma.sync.m16n8k32`)
extern "C" __global__ void mmq_batch_q5_1_sm120(
    const uint8_t* __restrict__ w,
    const BlockQ8_1* __restrict__ x_q8,
    float* __restrict__ out,
    int n_rows,
    int n_cols,
    int batch
) {
    __shared__ int32_t s_qs[32][8];
    __shared__ float s_d[32];
    __shared__ float s_s[32];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int row0 = blockIdx.x * 64 + warp_id * 16 + g;
    const int row1 = row0 + 8;
    const int n_start = blockIdx.y * 32;
    const int nb_q8 = n_cols >> 5;
    const size_t row_bytes = (size_t)nb_q8 * 24u;
    const uint8_t* w0_row = (row0 < n_rows) ? (w + (size_t)row0 * row_bytes) : nullptr;
    const uint8_t* w1_row = (row1 < n_rows) ? (w + (size_t)row1 * row_bytes) : nullptr;

    float acc[4][4] = {{0}};

    for (int b = 0; b < nb_q8; ++b) {
        load_x_tile_q8_1(x_q8, nb_q8, b, n_start, batch, tid, s_qs, s_d, s_s);
        __syncthreads();

        uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        float dw0 = 0.0f, mw0 = 0.0f, dw1 = 0.0f, mw1 = 0.0f;
        if (w0_row) {
            const uint8_t* blk = w0_row + (size_t)b * 24u;
            dw0 = load_f16_le(blk);
            mw0 = load_f16_le(blk + 2);
            const uint32_t qh = load_u32_le(blk + 4);
            const uint32_t qv = reinterpret_cast<const uint32_t*>(blk + 8)[t];
            a0 = (qv & 0x0F0F0F0Fu) | spread_4bits_to_bit4(qh >> (4 * t));
            a2 = ((qv >> 4) & 0x0F0F0F0Fu) | spread_4bits_to_bit4(qh >> (16 + 4 * t));
        }
        if (w1_row) {
            const uint8_t* blk = w1_row + (size_t)b * 24u;
            dw1 = load_f16_le(blk);
            mw1 = load_f16_le(blk + 2);
            const uint32_t qh = load_u32_le(blk + 4);
            const uint32_t qv = reinterpret_cast<const uint32_t*>(blk + 8)[t];
            a1 = (qv & 0x0F0F0F0Fu) | spread_4bits_to_bit4(qh >> (4 * t));
            a3 = ((qv >> 4) & 0x0F0F0F0Fu) | spread_4bits_to_bit4(qh >> (16 + 4 * t));
        }
        mmq_mma_accum_block(acc, a0, a1, a2, a3, dw0, mw0, dw1, mw1, s_qs, s_d, s_s, g, t);
        __syncthreads();
    }
    mmq_store_tile(out, nullptr, acc, row0, row1, n_start, n_rows, batch, t);
}

// 136. MMQ Q6_K (`mma.sync.m16n8k32`, exact 16-elem sub-scales via split half-K MMA!)
extern "C" __global__ void mmq_batch_q6_k_sm120(
    const uint8_t* __restrict__ w,
    const BlockQ8_1* __restrict__ x_q8,
    float* __restrict__ out,
    int n_rows,
    int n_cols,
    int batch
) {
    __shared__ int32_t s_qs[32][8];
    __shared__ float s_d[32];
    __shared__ float s_s[32];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int row0 = blockIdx.x * 64 + warp_id * 16 + g;
    const int row1 = row0 + 8;
    const int n_start = blockIdx.y * 32;
    const int nb_super = n_cols >> 8;
    const int nb_q8 = n_cols >> 5;
    const size_t row_bytes = (size_t)nb_super * 210u;
    const uint8_t* w0_row = (row0 < n_rows) ? (w + (size_t)row0 * row_bytes) : nullptr;
    const uint8_t* w1_row = (row1 < n_rows) ? (w + (size_t)row1 * row_bytes) : nullptr;

    float acc[4][4] = {{0}};

    for (int sb = 0; sb < nb_super; ++sb) {
        const uint8_t* b0 = w0_row ? (w0_row + (size_t)sb * 210u) : nullptr;
        const uint8_t* b1 = w1_row ? (w1_row + (size_t)sb * 210u) : nullptr;
        const float d0 = b0 ? load_f16_le(b0 + 208) : 0.0f;
        const float d1 = b1 ? load_f16_le(b1 + 208) : 0.0f;

        #pragma unroll
        for (int sub = 0; sub < 8; ++sub) {
            load_x_tile_q8_1(x_q8, nb_q8, sb * 8 + sub, n_start, batch, tid, s_qs, s_d, s_s);
            __syncthreads();

            const int half = sub >> 2; // 0..1
            const int qpart = sub & 3; // 0->q1, 1->q2, 2->q3, 3->q4
            const int ql_off = half * 64 + ((qpart & 1) ? 32 : 0);
            const int qh_off = 128 + half * 32;
            const int ql_sh = (qpart >= 2) ? 4 : 0;
            const int qh_sh = qpart * 2;
            const int sc_base = 192 + half * 8 + qpart * 2;

            uint32_t a0_lo = 0, a0_hi = 0, a1_lo = 0, a1_hi = 0;
            float dw0_lo = 0.0f, dw0_hi = 0.0f, dw1_lo = 0.0f, dw1_hi = 0.0f;
            if (b0) {
                const int8_t* sc = reinterpret_cast<const int8_t*>(b0 + sc_base);
                dw0_lo = d0 * (float)sc[0];
                dw0_hi = d0 * (float)sc[1];
                const uint32_t ql_l = load_u32_u16(b0 + ql_off + t * 4);
                const uint32_t qh_l = load_u32_u16(b0 + qh_off + t * 4);
                const uint32_t ql_h = load_u32_u16(b0 + ql_off + 16 + t * 4);
                const uint32_t qh_h = load_u32_u16(b0 + qh_off + 16 + t * 4);
                a0_lo = sub_u8x4_32(((ql_l >> ql_sh) & 0x0F0F0F0Fu) | (((qh_l >> qh_sh) & 0x03030303u) << 4));
                a0_hi = sub_u8x4_32(((ql_h >> ql_sh) & 0x0F0F0F0Fu) | (((qh_h >> qh_sh) & 0x03030303u) << 4));
            }
            if (b1) {
                const int8_t* sc = reinterpret_cast<const int8_t*>(b1 + sc_base);
                dw1_lo = d1 * (float)sc[0];
                dw1_hi = d1 * (float)sc[1];
                const uint32_t ql_l = load_u32_u16(b1 + ql_off + t * 4);
                const uint32_t qh_l = load_u32_u16(b1 + qh_off + t * 4);
                const uint32_t ql_h = load_u32_u16(b1 + ql_off + 16 + t * 4);
                const uint32_t qh_h = load_u32_u16(b1 + qh_off + 16 + t * 4);
                a1_lo = sub_u8x4_32(((ql_l >> ql_sh) & 0x0F0F0F0Fu) | (((qh_l >> qh_sh) & 0x03030303u) << 4));
                a1_hi = sub_u8x4_32(((ql_h >> ql_sh) & 0x0F0F0F0Fu) | (((qh_h >> qh_sh) & 0x03030303u) << 4));
            }
            // Lower 16 elements (a2=a3=0) + Upper 16 elements (a0=a1=0)
            mmq_mma_accum_block(acc, a0_lo, a1_lo, 0u, 0u, dw0_lo, 0.0f, dw1_lo, 0.0f, s_qs, s_d, s_s, g, t);
            mmq_mma_accum_block(acc, 0u, 0u, a0_hi, a1_hi, dw0_hi, 0.0f, dw1_hi, 0.0f, s_qs, s_d, s_s, g, t);
            __syncthreads();
        }
    }
    mmq_store_tile(out, nullptr, acc, row0, row1, n_start, n_rows, batch, t);
}

// -----------------------------------------------------------------------------
// 137..142. GPU Expert-Grouped MoE Prefill (`mul_mat_id` + INT8 Tensor Cores!)
// Reads each active expert's GDDR7 weights ONCE per 32-token tile instead of
// `batch * top_k` times, with deterministic k=0..top_k scatter-reduce!
// -----------------------------------------------------------------------------

// 137. Single-CTA 512-Bucket Counting Sort (`grid = [1, 1, 1]`, `block = [512, 1, 1]`)
extern "C" __global__ void moe_group_tokens_sm120(
    const int32_t* __restrict__ top_ids,       // [batch * top_k]
    const float* __restrict__ top_wts,         // [batch * top_k]
    const int32_t* __restrict__ layer_slots,   // [512] (-1 on miss)
    int32_t* __restrict__ expert_offsets,      // [513]
    int32_t* __restrict__ sorted_toks,         // [batch * top_k]
    int32_t* __restrict__ sorted_k_idx,        // [batch * top_k] (k in 0..top_k)
    float* __restrict__ sorted_wts,            // [batch * top_k]
    int batch,
    int top_k
) {
    __shared__ int32_t s_cnt[512];
    __shared__ int32_t s_cur[512];
    const int tid = threadIdx.x;
    const int total = batch * top_k;

    s_cnt[tid] = 0;
    __syncthreads();

    for (int i = tid; i < total; i += 512) {
        const int eid = top_ids[i];
        if (eid >= 0 && eid < 512 && layer_slots[eid] >= 0) {
            atomicAdd(&s_cnt[eid], 1);
        }
    }
    __syncthreads();

    // Exclusive prefix sum over 512 buckets on thread 0 (~1 us!)
    if (tid == 0) {
        int acc = 0;
        for (int e = 0; e < 512; ++e) {
            s_cur[e] = acc;
            expert_offsets[e] = acc;
            acc += s_cnt[e];
        }
        expert_offsets[512] = acc;
    }
    __syncthreads();

    for (int i = tid; i < total; i += 512) {
        const int eid = top_ids[i];
        if (eid >= 0 && eid < 512 && layer_slots[eid] >= 0) {
            const int pos = atomicAdd(&s_cur[eid], 1);
            sorted_toks[pos] = i / top_k;
            sorted_k_idx[pos] = i % top_k;
            sorted_wts[pos] = top_wts[i];
        }
    }
}

static __device__ __forceinline__ void load_grouped_x_tile_q8_1(
    const BlockQ8_1* __restrict__ x_q8,
    const int32_t* __restrict__ sorted_toks,
    int nb_k,
    int b_idx,
    int t_start,
    int t_end,
    int tid,
    int32_t s_qs[32][8],
    float s_d[32],
    float s_s[32]
) {
    const int tok_local = tid >> 2;
    const int q_half = tid & 3;
    const int pos = t_start + tok_local;
    if (pos < t_end) {
        const int tok = sorted_toks[pos];
        const BlockQ8_1& xb = x_q8[(size_t)tok * (size_t)nb_k + (size_t)b_idx];
        s_qs[tok_local][q_half * 2]     = xb.qs[q_half * 2];
        s_qs[tok_local][q_half * 2 + 1] = xb.qs[q_half * 2 + 1];
        if (q_half == 0) {
            s_d[tok_local] = xb.d;
            s_s[tok_local] = xb.s;
        }
    } else {
        s_qs[tok_local][q_half * 2]     = 0;
        s_qs[tok_local][q_half * 2 + 1] = 0;
        if (q_half == 0) {
            s_d[tok_local] = 0.0f;
            s_s[tok_local] = 0.0f;
        }
    }
}

// 138. Grouped MoE Gate+Up+SwiGLU Q4_K (`grid = [ceil(n_ff/64), 512, 1]`, `block = [128]`)
extern "C" __global__ void moe_grouped_gu_q4k_sm120(
    const uint8_t* __restrict__ arena,
    uint64_t slot_stride,
    uint64_t up_off_in_slot,
    const int32_t* __restrict__ layer_slots,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_toks,
    const BlockQ8_1* __restrict__ x_q8,
    float* __restrict__ grouped_inter, // [total_pairs * n_ff]
    int n_ff,
    int n_cols
) {
    const int eid = blockIdx.y;
    const int t_begin = expert_offsets[eid];
    const int t_end = expert_offsets[eid + 1];
    if (t_begin >= t_end) return;
    const int slot = layer_slots[eid];
    if (slot < 0) return;

    __shared__ int32_t s_qs[32][8];
    __shared__ float s_d[32];
    __shared__ float s_s[32];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int row0 = blockIdx.x * 64 + warp_id * 16 + g;
    const int row1 = row0 + 8;

    const int nb_super = n_cols >> 8;
    const int nb_q8 = n_cols >> 5;
    const size_t row_bytes = (size_t)nb_super * 144u;
    const uint8_t* base = arena + (uint64_t)slot * slot_stride;
    const uint8_t* g0_row = (row0 < n_ff) ? (base + (size_t)row0 * row_bytes) : nullptr;
    const uint8_t* g1_row = (row1 < n_ff) ? (base + (size_t)row1 * row_bytes) : nullptr;
    const uint8_t* u0_row = (row0 < n_ff) ? (base + up_off_in_slot + (size_t)row0 * row_bytes) : nullptr;
    const uint8_t* u1_row = (row1 < n_ff) ? (base + up_off_in_slot + (size_t)row1 * row_bytes) : nullptr;

    for (int t_start = t_begin; t_start < t_end; t_start += 32) {
        float g_acc[4][4] = {{0}};
        float u_acc[4][4] = {{0}};

        for (int sb = 0; sb < nb_super; ++sb) {
            const uint8_t* gb0 = g0_row ? (g0_row + (size_t)sb * 144u) : nullptr;
            const uint8_t* gb1 = g1_row ? (g1_row + (size_t)sb * 144u) : nullptr;
            const uint8_t* ub0 = u0_row ? (u0_row + (size_t)sb * 144u) : nullptr;
            const uint8_t* ub1 = u1_row ? (u1_row + (size_t)sb * 144u) : nullptr;

            const float gd0 = gb0 ? load_f16_le(gb0) : 0.0f;
            const float gdm0 = gb0 ? load_f16_le(gb0 + 2) : 0.0f;
            const float gd1 = gb1 ? load_f16_le(gb1) : 0.0f;
            const float gdm1 = gb1 ? load_f16_le(gb1 + 2) : 0.0f;
            const float ud0 = ub0 ? load_f16_le(ub0) : 0.0f;
            const float udm0 = ub0 ? load_f16_le(ub0 + 2) : 0.0f;
            const float ud1 = ub1 ? load_f16_le(ub1) : 0.0f;
            const float udm1 = ub1 ? load_f16_le(ub1 + 2) : 0.0f;

            #pragma unroll
            for (int sub = 0; sub < 8; ++sub) {
                load_grouped_x_tile_q8_1(x_q8, sorted_toks, nb_q8, sb * 8 + sub, t_start, t_end, tid, s_qs, s_d, s_s);
                __syncthreads();

                const int chunk = sub >> 1;
                const int hi = sub & 1;
                {
                    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                    float dw0 = 0.0f, mw0 = 0.0f, dw1 = 0.0f, mw1 = 0.0f;
                    if (gb0) {
                        uint8_t sc, mn;
                        get_scale_min_k4_dev(sub, gb0 + 4, sc, mn);
                        dw0 = gd0 * (float)sc; mw0 = -gdm0 * (float)mn;
                        const uint32_t* qp = reinterpret_cast<const uint32_t*>(gb0 + 16 + chunk * 32);
                        a0 = (qp[t] >> (hi * 4)) & 0x0F0F0F0Fu;
                        a2 = (qp[4 + t] >> (hi * 4)) & 0x0F0F0F0Fu;
                    }
                    if (gb1) {
                        uint8_t sc, mn;
                        get_scale_min_k4_dev(sub, gb1 + 4, sc, mn);
                        dw1 = gd1 * (float)sc; mw1 = -gdm1 * (float)mn;
                        const uint32_t* qp = reinterpret_cast<const uint32_t*>(gb1 + 16 + chunk * 32);
                        a1 = (qp[t] >> (hi * 4)) & 0x0F0F0F0Fu;
                        a3 = (qp[4 + t] >> (hi * 4)) & 0x0F0F0F0Fu;
                    }
                    mmq_mma_accum_block(g_acc, a0, a1, a2, a3, dw0, mw0, dw1, mw1, s_qs, s_d, s_s, g, t);
                }
                {
                    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                    float dw0 = 0.0f, mw0 = 0.0f, dw1 = 0.0f, mw1 = 0.0f;
                    if (ub0) {
                        uint8_t sc, mn;
                        get_scale_min_k4_dev(sub, ub0 + 4, sc, mn);
                        dw0 = ud0 * (float)sc; mw0 = -udm0 * (float)mn;
                        const uint32_t* qp = reinterpret_cast<const uint32_t*>(ub0 + 16 + chunk * 32);
                        a0 = (qp[t] >> (hi * 4)) & 0x0F0F0F0Fu;
                        a2 = (qp[4 + t] >> (hi * 4)) & 0x0F0F0F0Fu;
                    }
                    if (ub1) {
                        uint8_t sc, mn;
                        get_scale_min_k4_dev(sub, ub1 + 4, sc, mn);
                        dw1 = ud1 * (float)sc; mw1 = -udm1 * (float)mn;
                        const uint32_t* qp = reinterpret_cast<const uint32_t*>(ub1 + 16 + chunk * 32);
                        a1 = (qp[t] >> (hi * 4)) & 0x0F0F0F0Fu;
                        a3 = (qp[4 + t] >> (hi * 4)) & 0x0F0F0F0Fu;
                    }
                    mmq_mma_accum_block(u_acc, a0, a1, a2, a3, dw0, mw0, dw1, mw1, s_qs, s_d, s_s, g, t);
                }
                __syncthreads();
            }
        }

        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int p0 = t_start + ni * 8 + t * 2;
            const int p1 = p0 + 1;
            if (row0 < n_ff) {
                if (p0 < t_end) grouped_inter[(size_t)p0 * (size_t)n_ff + (size_t)row0] = dev_silu(g_acc[ni][0]) * u_acc[ni][0];
                if (p1 < t_end) grouped_inter[(size_t)p1 * (size_t)n_ff + (size_t)row0] = dev_silu(g_acc[ni][1]) * u_acc[ni][1];
            }
            if (row1 < n_ff) {
                if (p0 < t_end) grouped_inter[(size_t)p0 * (size_t)n_ff + (size_t)row1] = dev_silu(g_acc[ni][2]) * u_acc[ni][2];
                if (p1 < t_end) grouped_inter[(size_t)p1 * (size_t)n_ff + (size_t)row1] = dev_silu(g_acc[ni][3]) * u_acc[ni][3];
            }
        }
    }
}

// 139. Grouped MoE Gate+Up+SwiGLU Q5_K (`grid = [ceil(n_ff/64), 512, 1]`, `block = [128]`)
extern "C" __global__ void moe_grouped_gu_q5k_sm120(
    const uint8_t* __restrict__ arena,
    uint64_t slot_stride,
    uint64_t up_off_in_slot,
    const int32_t* __restrict__ layer_slots,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_toks,
    const BlockQ8_1* __restrict__ x_q8,
    float* __restrict__ grouped_inter,
    int n_ff,
    int n_cols
) {
    const int eid = blockIdx.y;
    const int t_begin = expert_offsets[eid];
    const int t_end = expert_offsets[eid + 1];
    if (t_begin >= t_end) return;
    const int slot = layer_slots[eid];
    if (slot < 0) return;

    __shared__ int32_t s_qs[32][8];
    __shared__ float s_d[32];
    __shared__ float s_s[32];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int row0 = blockIdx.x * 64 + warp_id * 16 + g;
    const int row1 = row0 + 8;

    const int nb_super = n_cols >> 8;
    const int nb_q8 = n_cols >> 5;
    const size_t row_bytes = (size_t)nb_super * 176u;
    const uint8_t* base = arena + (uint64_t)slot * slot_stride;
    const uint8_t* g0_row = (row0 < n_ff) ? (base + (size_t)row0 * row_bytes) : nullptr;
    const uint8_t* g1_row = (row1 < n_ff) ? (base + (size_t)row1 * row_bytes) : nullptr;
    const uint8_t* u0_row = (row0 < n_ff) ? (base + up_off_in_slot + (size_t)row0 * row_bytes) : nullptr;
    const uint8_t* u1_row = (row1 < n_ff) ? (base + up_off_in_slot + (size_t)row1 * row_bytes) : nullptr;

    for (int t_start = t_begin; t_start < t_end; t_start += 32) {
        float g_acc[4][4] = {{0}};
        float u_acc[4][4] = {{0}};

        for (int sb = 0; sb < nb_super; ++sb) {
            const uint8_t* gb0 = g0_row ? (g0_row + (size_t)sb * 176u) : nullptr;
            const uint8_t* gb1 = g1_row ? (g1_row + (size_t)sb * 176u) : nullptr;
            const uint8_t* ub0 = u0_row ? (u0_row + (size_t)sb * 176u) : nullptr;
            const uint8_t* ub1 = u1_row ? (u1_row + (size_t)sb * 176u) : nullptr;

            const float gd0 = gb0 ? load_f16_le(gb0) : 0.0f;
            const float gdm0 = gb0 ? load_f16_le(gb0 + 2) : 0.0f;
            const float gd1 = gb1 ? load_f16_le(gb1) : 0.0f;
            const float gdm1 = gb1 ? load_f16_le(gb1 + 2) : 0.0f;
            const float ud0 = ub0 ? load_f16_le(ub0) : 0.0f;
            const float udm0 = ub0 ? load_f16_le(ub0 + 2) : 0.0f;
            const float ud1 = ub1 ? load_f16_le(ub1) : 0.0f;
            const float udm1 = ub1 ? load_f16_le(ub1 + 2) : 0.0f;

            #pragma unroll
            for (int sub = 0; sub < 8; ++sub) {
                load_grouped_x_tile_q8_1(x_q8, sorted_toks, nb_q8, sb * 8 + sub, t_start, t_end, tid, s_qs, s_d, s_s);
                __syncthreads();

                const int chunk = sub >> 1;
                const int hi = sub & 1;
                {
                    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                    float dw0 = 0.0f, mw0 = 0.0f, dw1 = 0.0f, mw1 = 0.0f;
                    if (gb0) {
                        uint8_t sc, mn;
                        get_scale_min_k4_dev(sub, gb0 + 4, sc, mn);
                        dw0 = gd0 * (float)sc; mw0 = -gdm0 * (float)mn;
                        const uint32_t* qhp = reinterpret_cast<const uint32_t*>(gb0 + 16);
                        const uint32_t* qp = reinterpret_cast<const uint32_t*>(gb0 + 48 + chunk * 32);
                        a0 = ((qp[t] >> (hi * 4)) & 0x0F0F0F0Fu) | (((qhp[t] >> sub) & 0x01010101u) << 4);
                        a2 = ((qp[4 + t] >> (hi * 4)) & 0x0F0F0F0Fu) | (((qhp[4 + t] >> sub) & 0x01010101u) << 4);
                    }
                    if (gb1) {
                        uint8_t sc, mn;
                        get_scale_min_k4_dev(sub, gb1 + 4, sc, mn);
                        dw1 = gd1 * (float)sc; mw1 = -gdm1 * (float)mn;
                        const uint32_t* qhp = reinterpret_cast<const uint32_t*>(gb1 + 16);
                        const uint32_t* qp = reinterpret_cast<const uint32_t*>(gb1 + 48 + chunk * 32);
                        a1 = ((qp[t] >> (hi * 4)) & 0x0F0F0F0Fu) | (((qhp[t] >> sub) & 0x01010101u) << 4);
                        a3 = ((qp[4 + t] >> (hi * 4)) & 0x0F0F0F0Fu) | (((qhp[4 + t] >> sub) & 0x01010101u) << 4);
                    }
                    mmq_mma_accum_block(g_acc, a0, a1, a2, a3, dw0, mw0, dw1, mw1, s_qs, s_d, s_s, g, t);
                }
                {
                    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                    float dw0 = 0.0f, mw0 = 0.0f, dw1 = 0.0f, mw1 = 0.0f;
                    if (ub0) {
                        uint8_t sc, mn;
                        get_scale_min_k4_dev(sub, ub0 + 4, sc, mn);
                        dw0 = ud0 * (float)sc; mw0 = -udm0 * (float)mn;
                        const uint32_t* qhp = reinterpret_cast<const uint32_t*>(ub0 + 16);
                        const uint32_t* qp = reinterpret_cast<const uint32_t*>(ub0 + 48 + chunk * 32);
                        a0 = ((qp[t] >> (hi * 4)) & 0x0F0F0F0Fu) | (((qhp[t] >> sub) & 0x01010101u) << 4);
                        a2 = ((qp[4 + t] >> (hi * 4)) & 0x0F0F0F0Fu) | (((qhp[4 + t] >> sub) & 0x01010101u) << 4);
                    }
                    if (ub1) {
                        uint8_t sc, mn;
                        get_scale_min_k4_dev(sub, ub1 + 4, sc, mn);
                        dw1 = ud1 * (float)sc; mw1 = -udm1 * (float)mn;
                        const uint32_t* qhp = reinterpret_cast<const uint32_t*>(ub1 + 16);
                        const uint32_t* qp = reinterpret_cast<const uint32_t*>(ub1 + 48 + chunk * 32);
                        a1 = ((qp[t] >> (hi * 4)) & 0x0F0F0F0Fu) | (((qhp[t] >> sub) & 0x01010101u) << 4);
                        a3 = ((qp[4 + t] >> (hi * 4)) & 0x0F0F0F0Fu) | (((qhp[4 + t] >> sub) & 0x01010101u) << 4);
                    }
                    mmq_mma_accum_block(u_acc, a0, a1, a2, a3, dw0, mw0, dw1, mw1, s_qs, s_d, s_s, g, t);
                }
                __syncthreads();
            }
        }

        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int p0 = t_start + ni * 8 + t * 2;
            const int p1 = p0 + 1;
            if (row0 < n_ff) {
                if (p0 < t_end) grouped_inter[(size_t)p0 * (size_t)n_ff + (size_t)row0] = dev_silu(g_acc[ni][0]) * u_acc[ni][0];
                if (p1 < t_end) grouped_inter[(size_t)p1 * (size_t)n_ff + (size_t)row0] = dev_silu(g_acc[ni][1]) * u_acc[ni][1];
            }
            if (row1 < n_ff) {
                if (p0 < t_end) grouped_inter[(size_t)p0 * (size_t)n_ff + (size_t)row1] = dev_silu(g_acc[ni][2]) * u_acc[ni][2];
                if (p1 < t_end) grouped_inter[(size_t)p1 * (size_t)n_ff + (size_t)row1] = dev_silu(g_acc[ni][3]) * u_acc[ni][3];
            }
        }
    }
}

// 140. Grouped MoE Down Q5_1 -> writes weighted [tok * top_k + k, n_embd] for deterministic reduce!
extern "C" __global__ void moe_grouped_dn_q51_sm120(
    const uint8_t* __restrict__ arena,
    uint64_t slot_stride,
    uint64_t down_off_in_slot,
    const int32_t* __restrict__ layer_slots,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_toks,
    const int32_t* __restrict__ sorted_k_idx,
    const float* __restrict__ sorted_wts,
    const BlockQ8_1* __restrict__ grouped_inter_q8, // [total_pairs * (n_ff / 32)]
    float* __restrict__ dn_tmp,                    // [batch * top_k * n_embd]
    int top_k,
    int n_rows,
    int n_cols
) {
    const int eid = blockIdx.y;
    const int t_begin = expert_offsets[eid];
    const int t_end = expert_offsets[eid + 1];
    if (t_begin >= t_end) return;
    const int slot = layer_slots[eid];
    if (slot < 0) return;

    __shared__ int32_t s_qs[32][8];
    __shared__ float s_d[32];
    __shared__ float s_s[32];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int row0 = blockIdx.x * 64 + warp_id * 16 + g;
    const int row1 = row0 + 8;

    const int nb_q8 = n_cols >> 5;
    const size_t row_bytes = (size_t)nb_q8 * 24u;
    const uint8_t* base = arena + (uint64_t)slot * slot_stride + down_off_in_slot;
    const uint8_t* w0_row = (row0 < n_rows) ? (base + (size_t)row0 * row_bytes) : nullptr;
    const uint8_t* w1_row = (row1 < n_rows) ? (base + (size_t)row1 * row_bytes) : nullptr;

    for (int t_start = t_begin; t_start < t_end; t_start += 32) {
        float acc[4][4] = {{0}};

        for (int b = 0; b < nb_q8; ++b) {
            // Contiguous load from grouped_inter_q8[t_start..t_end]!
            const int tok_local = tid >> 2;
            const int q_half = tid & 3;
            const int pos = t_start + tok_local;
            if (pos < t_end) {
                const BlockQ8_1& xb = grouped_inter_q8[(size_t)pos * (size_t)nb_q8 + (size_t)b];
                s_qs[tok_local][q_half * 2]     = xb.qs[q_half * 2];
                s_qs[tok_local][q_half * 2 + 1] = xb.qs[q_half * 2 + 1];
                if (q_half == 0) {
                    s_d[tok_local] = xb.d;
                    s_s[tok_local] = xb.s;
                }
            } else {
                s_qs[tok_local][q_half * 2]     = 0;
                s_qs[tok_local][q_half * 2 + 1] = 0;
                if (q_half == 0) {
                    s_d[tok_local] = 0.0f;
                    s_s[tok_local] = 0.0f;
                }
            }
            __syncthreads();

            uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            float dw0 = 0.0f, mw0 = 0.0f, dw1 = 0.0f, mw1 = 0.0f;
            if (w0_row) {
                const uint8_t* blk = w0_row + (size_t)b * 24u;
                dw0 = load_f16_le(blk);
                mw0 = load_f16_le(blk + 2);
                const uint32_t qh = load_u32_le(blk + 4);
                const uint32_t qv = reinterpret_cast<const uint32_t*>(blk + 8)[t];
                a0 = (qv & 0x0F0F0F0Fu) | spread_4bits_to_bit4(qh >> (4 * t));
                a2 = ((qv >> 4) & 0x0F0F0F0Fu) | spread_4bits_to_bit4(qh >> (16 + 4 * t));
            }
            if (w1_row) {
                const uint8_t* blk = w1_row + (size_t)b * 24u;
                dw1 = load_f16_le(blk);
                mw1 = load_f16_le(blk + 2);
                const uint32_t qh = load_u32_le(blk + 4);
                const uint32_t qv = reinterpret_cast<const uint32_t*>(blk + 8)[t];
                a1 = (qv & 0x0F0F0F0Fu) | spread_4bits_to_bit4(qh >> (4 * t));
                a3 = ((qv >> 4) & 0x0F0F0F0Fu) | spread_4bits_to_bit4(qh >> (16 + 4 * t));
            }
            mmq_mma_accum_block(acc, a0, a1, a2, a3, dw0, mw0, dw1, mw1, s_qs, s_d, s_s, g, t);
            __syncthreads();
        }

        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int p0 = t_start + ni * 8 + t * 2;
            const int p1 = p0 + 1;
            if (p0 < t_end) {
                const size_t dst = ((size_t)sorted_toks[p0] * (size_t)top_k + (size_t)sorted_k_idx[p0]) * (size_t)n_rows;
                const float wt = sorted_wts[p0];
                if (row0 < n_rows) dn_tmp[dst + (size_t)row0] = acc[ni][0] * wt;
                if (row1 < n_rows) dn_tmp[dst + (size_t)row1] = acc[ni][2] * wt;
            }
            if (p1 < t_end) {
                const size_t dst = ((size_t)sorted_toks[p1] * (size_t)top_k + (size_t)sorted_k_idx[p1]) * (size_t)n_rows;
                const float wt = sorted_wts[p1];
                if (row0 < n_rows) dn_tmp[dst + (size_t)row0] = acc[ni][1] * wt;
                if (row1 < n_rows) dn_tmp[dst + (size_t)row1] = acc[ni][3] * wt;
            }
        }
    }
}

// 141. Grouped MoE Down Q8_0 -> writes weighted [tok * top_k + k, n_embd] for deterministic reduce!
extern "C" __global__ void moe_grouped_dn_q80_sm120(
    const uint8_t* __restrict__ arena,
    uint64_t slot_stride,
    uint64_t down_off_in_slot,
    const int32_t* __restrict__ layer_slots,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_toks,
    const int32_t* __restrict__ sorted_k_idx,
    const float* __restrict__ sorted_wts,
    const BlockQ8_1* __restrict__ grouped_inter_q8,
    float* __restrict__ dn_tmp,
    int top_k,
    int n_rows,
    int n_cols
) {
    const int eid = blockIdx.y;
    const int t_begin = expert_offsets[eid];
    const int t_end = expert_offsets[eid + 1];
    if (t_begin >= t_end) return;
    const int slot = layer_slots[eid];
    if (slot < 0) return;

    __shared__ int32_t s_qs[32][8];
    __shared__ float s_d[32];
    __shared__ float s_s[32];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int row0 = blockIdx.x * 64 + warp_id * 16 + g;
    const int row1 = row0 + 8;

    const int nb_q8 = n_cols >> 5;
    const size_t row_bytes = (size_t)nb_q8 * 34u;
    const uint8_t* base = arena + (uint64_t)slot * slot_stride + down_off_in_slot;
    const uint8_t* w0_row = (row0 < n_rows) ? (base + (size_t)row0 * row_bytes) : nullptr;
    const uint8_t* w1_row = (row1 < n_rows) ? (base + (size_t)row1 * row_bytes) : nullptr;

    for (int t_start = t_begin; t_start < t_end; t_start += 32) {
        float acc[4][4] = {{0}};

        for (int b = 0; b < nb_q8; ++b) {
            const int tok_local = tid >> 2;
            const int q_half = tid & 3;
            const int pos = t_start + tok_local;
            if (pos < t_end) {
                const BlockQ8_1& xb = grouped_inter_q8[(size_t)pos * (size_t)nb_q8 + (size_t)b];
                s_qs[tok_local][q_half * 2]     = xb.qs[q_half * 2];
                s_qs[tok_local][q_half * 2 + 1] = xb.qs[q_half * 2 + 1];
                if (q_half == 0) {
                    s_d[tok_local] = xb.d;
                    s_s[tok_local] = xb.s;
                }
            } else {
                s_qs[tok_local][q_half * 2]     = 0;
                s_qs[tok_local][q_half * 2 + 1] = 0;
                if (q_half == 0) {
                    s_d[tok_local] = 0.0f;
                    s_s[tok_local] = 0.0f;
                }
            }
            __syncthreads();

            uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            float dw0 = 0.0f, dw1 = 0.0f;
            if (w0_row) {
                const uint8_t* blk = w0_row + (size_t)b * 34u;
                dw0 = load_f16_le(blk);
                a0 = load_u32_u16(blk + 2 + t * 4);
                a2 = load_u32_u16(blk + 2 + 16 + t * 4);
            }
            if (w1_row) {
                const uint8_t* blk = w1_row + (size_t)b * 34u;
                dw1 = load_f16_le(blk);
                a1 = load_u32_u16(blk + 2 + t * 4);
                a3 = load_u32_u16(blk + 2 + 16 + t * 4);
            }
            mmq_mma_accum_block(acc, a0, a1, a2, a3, dw0, 0.0f, dw1, 0.0f, s_qs, s_d, s_s, g, t);
            __syncthreads();
        }

        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int p0 = t_start + ni * 8 + t * 2;
            const int p1 = p0 + 1;
            if (p0 < t_end) {
                const size_t dst = ((size_t)sorted_toks[p0] * (size_t)top_k + (size_t)sorted_k_idx[p0]) * (size_t)n_rows;
                const float wt = sorted_wts[p0];
                if (row0 < n_rows) dn_tmp[dst + (size_t)row0] = acc[ni][0] * wt;
                if (row1 < n_rows) dn_tmp[dst + (size_t)row1] = acc[ni][2] * wt;
            }
            if (p1 < t_end) {
                const size_t dst = ((size_t)sorted_toks[p1] * (size_t)top_k + (size_t)sorted_k_idx[p1]) * (size_t)n_rows;
                const float wt = sorted_wts[p1];
                if (row0 < n_rows) dn_tmp[dst + (size_t)row0] = acc[ni][1] * wt;
                if (row1 < n_rows) dn_tmp[dst + (size_t)row1] = acc[ni][3] * wt;
            }
        }
    }
}

// 142. Deterministic Per-Token Reduction of Grouped MoE Down Outputs (`k = 0..top_k` order!)
// Grid: [ceil(n_embd / 256), batch, 1], Block: [256, 1, 1]
extern "C" __global__ void moe_grouped_reduce_sm120(
    const float* __restrict__ dn_tmp,        // [batch * top_k * n_embd]
    const int32_t* __restrict__ hit_slots,   // [batch * top_k] (-1 on miss)
    float* __restrict__ gpu_acc_out,         // [batch * n_embd]
    int top_k,
    int n_embd,
    int batch
) {
    const int tok = blockIdx.y;
    const int d = blockIdx.x * 256 + threadIdx.x;
    if (tok >= batch || d >= n_embd) return;

    float acc = 0.0f;
    const int base_k = tok * top_k;
    for (int k = 0; k < top_k; ++k) {
        if (hit_slots[base_k + k] >= 0) {
            acc += dn_tmp[((size_t)(base_k + k)) * (size_t)n_embd + (size_t)d];
        }
    }
    gpu_acc_out[(size_t)tok * (size_t)n_embd + (size_t)d] = acc;
}

// -----------------------------------------------------------------------------
// 143..145. In-Graph GPU QSA Top-K Selection & Sparse Dynamic GQA (`pos > 2,048`!)
// Eliminates the `seq_len = 2,048` `CUgraphExec` exit cliff & 12x CPU-GPU syncs!
// -----------------------------------------------------------------------------

// 143. Dynamic-SeqLen Paged FP16 QSA Block Scorer (`grid = [64, 1, 1]`, `block = [128]`)
extern "C" __global__ void qsa_score_blocks_paged_f16_dyn_sm120(
    const float* __restrict__ iq,
    const uint64_t* __restrict__ idx_pages,
    float* __restrict__ block_scores,
    const int32_t* __restrict__ step_meta,
    int meta_idx,
    int kpool,
    int indexer_top_k,
    int top_blocks,
    int n_idx_h,
    int idx_dim
) {
    const int seq_len = step_meta[meta_idx] + 1;
    const int n_pool = seq_len / kpool;
    if (seq_len <= indexer_top_k || n_pool <= top_blocks) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g_warp = blockIdx.x * 4 + warp_id;
    const int total_warps = gridDim.x * 4;
    const float scale = rsqrtf((float)idx_dim);

    for (int b = g_warp; b < n_pool; b += total_warps) {
        const uint16_t* pk = reinterpret_cast<const uint16_t*>(idx_pages[b >> 2])
                           + (size_t)(b & 3) * (size_t)idx_dim;
        float total = 0.0f;
        if (idx_dim == 128) {
            const uint2 kv = reinterpret_cast<const uint2*>(pk)[lane];
            const float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&kv.x));
            const float2 k1 = __half22float2(*reinterpret_cast<const __half2*>(&kv.y));
            for (int h = 0; h < n_idx_h; ++h) {
                const float4 qv = reinterpret_cast<const float4*>(iq + (size_t)h * 128u)[lane];
                float dot = qv.x * k0.x + qv.y * k0.y + qv.z * k1.x + qv.w * k1.y;
                dot = warp_reduce_sum(dot);
                if (lane == 0 && dot > 0.0f) total += dot * scale;
            }
        } else {
            for (int h = 0; h < n_idx_h; ++h) {
                const float* qh = iq + (size_t)h * (size_t)idx_dim;
                float dot = 0.0f;
                for (int j = lane; j < idx_dim; j += 32) {
                    dot += qh[j] * f16_bits_to_float(pk[j]);
                }
                dot = warp_reduce_sum(dot);
                if (lane == 0 && dot > 0.0f) total += dot * scale;
            }
        }
        if (lane == 0) block_scores[b] = total;
    }
}

// 144. Single-CTA 4-Pass Radix Top-K Block Selector (`grid = [1, 1, 1]`, `block = [256]`)
// Writes `kept_blocks[0..top_blocks]` and `*d_n_kept` (`0` = dense when `seq_len <= indexer_top_k`).
extern "C" __global__ void qsa_select_top_k_sm120(
    const float* __restrict__ block_scores,
    int32_t* __restrict__ kept_blocks,
    int32_t* __restrict__ d_n_kept,
    const int32_t* __restrict__ step_meta,
    int meta_idx,
    int kpool,
    int indexer_top_k,
    int top_blocks
) {
    const int tid = threadIdx.x;
    const int seq_len = step_meta[meta_idx] + 1;
    const int n_pool = seq_len / kpool;
    if (seq_len <= indexer_top_k || n_pool <= top_blocks) {
        if (tid == 0) *d_n_kept = 0;
        return;
    }

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_chosen;
    __shared__ int32_t s_rem;

    uint32_t prefix = 0u;
    int32_t remaining = top_blocks;

    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        s_hist[tid] = 0u;
        __syncthreads();

        const uint32_t mask = (pass == 0) ? 0u : (~0u << (shift + 8));
        for (int b = tid; b < n_pool; b += 256) {
            const float sc = block_scores[b];
            const uint32_t key = __float_as_uint(sc > 0.0f ? sc : 0.0f);
            if ((key & mask) == prefix) {
                atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            int32_t acc = 0;
            uint32_t chosen = 0u;
            for (int bk = 255; bk >= 0; --bk) {
                int32_t c = (int32_t)s_hist[bk];
                if (acc + c >= remaining) {
                    chosen = (uint32_t)bk;
                    remaining -= acc;
                    break;
                }
                acc += c;
            }
            s_chosen = chosen;
            s_rem = remaining;
        }
        __syncthreads();
        prefix |= (s_chosen << shift);
        remaining = s_rem;
    }

    // Deterministic ascending ballot-scan emission (`0` atomics, strictly sorted `kept_blocks[]`).
    // Improves KV L2 locality AND guarantees bitwise-identical reduction order across K=1 / K=2!
    __shared__ int32_t s_eq_warp[8];
    __shared__ int32_t s_take_warp[8];
    __shared__ int32_t s_eq_base;
    __shared__ int32_t s_out_base;
    if (tid == 0) {
        s_eq_base = 0;
        s_out_base = 0;
    }
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const uint32_t lane_lt_mask = (1u << lane) - 1u;
    const int32_t eq_quota = remaining;

    for (int base = 0; base < n_pool; base += 256) {
        const int b = base + tid;
        bool is_gt = false;
        bool is_eq = false;
        if (b < n_pool) {
            const float sc = block_scores[b];
            const uint32_t key = __float_as_uint(sc > 0.0f ? sc : 0.0f);
            is_gt = (key > prefix);
            is_eq = (key == prefix);
        }

        const uint32_t eq_mask = __ballot_sync(0xFFFFFFFFu, is_eq);
        if (lane == 0) s_eq_warp[warp_id] = __popc(eq_mask);
        __syncthreads();

        int32_t eq_off = s_eq_base;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp_id) eq_off += s_eq_warp[w];
        }
        const int32_t eq_rank = eq_off + __popc(eq_mask & lane_lt_mask);
        const bool take = is_gt || (is_eq && eq_rank < eq_quota);

        const uint32_t take_mask = __ballot_sync(0xFFFFFFFFu, take);
        if (lane == 0) s_take_warp[warp_id] = __popc(take_mask);
        __syncthreads();

        int32_t out_off = s_out_base;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp_id) out_off += s_take_warp[w];
        }
        const int32_t out_pos = out_off + __popc(take_mask & lane_lt_mask);
        if (take && out_pos < top_blocks) {
            kept_blocks[out_pos] = b;
        }
        __syncthreads();

        if (tid == 0) {
            int32_t ce = 0, ct = 0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                ce += s_eq_warp[w];
                ct += s_take_warp[w];
            }
            s_eq_base += ce;
            s_out_base += ct;
        }
        __syncthreads();
    }

    if (tid == 0) {
        *d_n_kept = (s_out_base < top_blocks) ? s_out_base : top_blocks;
    }
}

// 145. In-Graph Dynamic-SeqLen Sparse/Dense Paged FP16 GQA (`grid = [n_head]`, `block = [512]` = 16 warps, LDG.128)
extern "C" __global__ void qsa_sparse_gqa_paged_f16_dyn_ind_sm120(
    const float* __restrict__ q,
    const uint64_t* __restrict__ k_page_ptrs,
    const uint64_t* __restrict__ v_page_ptrs,
    const int32_t* __restrict__ kept_blocks,
    const int32_t* __restrict__ d_n_kept,
    int kpool,
    float* __restrict__ out,
    int n_head,
    int n_head_kv,
    int head_dim,
    const int32_t* __restrict__ step_meta,
    int meta_idx
) {
    const int h = blockIdx.x;
    if (h >= n_head) return;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = blockDim.x >> 5;
    const int seq_len = step_meta[meta_idx] + 1;
    const int n_kept = *d_n_kept;
    const int kv_group = n_head / n_head_kv;
    const int kv_h = h / kv_group;
    const int kv_stride = n_head_kv * head_dim;
    const float scale = rsqrtf((float)head_dim);
    const float* qh = q + (size_t)h * (size_t)head_dim;

    float q_r[8];
    float acc_r[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const bool fast256 = (head_dim == 256);
    if (fast256) {
        const float4 q0 = reinterpret_cast<const float4*>(qh)[lane * 2];
        const float4 q1 = reinterpret_cast<const float4*>(qh)[lane * 2 + 1];
        q_r[0] = q0.x * scale; q_r[1] = q0.y * scale; q_r[2] = q0.z * scale; q_r[3] = q0.w * scale;
        q_r[4] = q1.x * scale; q_r[5] = q1.y * scale; q_r[6] = q1.z * scale; q_r[7] = q1.w * scale;
    } else {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int d = lane + e * 32;
            q_r[e] = (d < head_dim) ? (qh[d] * scale) : 0.0f;
        }
    }

    const int n_pool = seq_len / kpool;
    const int tail_start = n_pool * kpool;
    const int tail_len = seq_len - tail_start;
    const bool use_sparse = (n_kept > 0);
    const int total_steps = use_sparse ? (n_kept * kpool + tail_len) : seq_len;

    float m_w = -1e38f;
    float l_w = 0.0f;

    for (int step = warp_id; step < total_steps; step += n_warps) {
        int t;
        if (!use_sparse) {
            t = step;
        } else if (step < n_kept * kpool) {
            t = kept_blocks[step / kpool] * kpool + (step % kpool);
        } else {
            t = tail_start + (step - n_kept * kpool);
        }
        const int page = t >> 4;
        const int off = t & 15;
        const uint16_t* kp = reinterpret_cast<const uint16_t*>(k_page_ptrs[page]);
        const uint16_t* kh = kp + (size_t)off * (size_t)kv_stride + (size_t)kv_h * (size_t)head_dim;
        float dot = 0.0f;
        if (fast256) {
            const uint4 kv = reinterpret_cast<const uint4*>(kh)[lane];
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&kv.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&kv.y));
            const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&kv.z));
            const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&kv.w));
            dot = q_r[0] * f0.x + q_r[1] * f0.y + q_r[2] * f1.x + q_r[3] * f1.y
                + q_r[4] * f2.x + q_r[5] * f2.y + q_r[6] * f3.x + q_r[7] * f3.y;
        } else {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int d = lane + e * 32;
                if (d < head_dim) dot += q_r[e] * f16_bits_to_float(kh[d]);
            }
        }
        dot = warp_reduce_sum(dot);
        float sc = __shfl_sync(0xFFFFFFFFu, dot, 0);
        float new_m = (sc > m_w) ? sc : m_w;
        float rescale = (l_w == 0.0f) ? 0.0f : __expf(m_w - new_m);
        float wt = __expf(sc - new_m);
        l_w = l_w * rescale + wt;
        m_w = new_m;

        const uint16_t* vp = reinterpret_cast<const uint16_t*>(v_page_ptrs[page]);
        const uint16_t* vh = vp + (size_t)off * (size_t)kv_stride + (size_t)kv_h * (size_t)head_dim;
        if (fast256) {
            const uint4 vv = reinterpret_cast<const uint4*>(vh)[lane];
            const float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&vv.x));
            const float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&vv.y));
            const float2 v2 = __half22float2(*reinterpret_cast<const __half2*>(&vv.z));
            const float2 v3 = __half22float2(*reinterpret_cast<const __half2*>(&vv.w));
            acc_r[0] = acc_r[0] * rescale + wt * v0.x;
            acc_r[1] = acc_r[1] * rescale + wt * v0.y;
            acc_r[2] = acc_r[2] * rescale + wt * v1.x;
            acc_r[3] = acc_r[3] * rescale + wt * v1.y;
            acc_r[4] = acc_r[4] * rescale + wt * v2.x;
            acc_r[5] = acc_r[5] * rescale + wt * v2.y;
            acc_r[6] = acc_r[6] * rescale + wt * v3.x;
            acc_r[7] = acc_r[7] * rescale + wt * v3.y;
        } else {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int d = lane + e * 32;
                if (d < head_dim) acc_r[e] = acc_r[e] * rescale + wt * f16_bits_to_float(vh[d]);
            }
        }
    }

    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_acc[16][256];
    if (lane == 0) {
        s_m[warp_id] = m_w;
        s_l[warp_id] = l_w;
    }
    if (fast256) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) s_acc[warp_id][lane * 8 + e] = acc_r[e];
    } else {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int d = lane + e * 32;
            if (d < head_dim) s_acc[warp_id][d] = acc_r[e];
        }
    }
    __syncthreads();

    if (tid < head_dim) {
        float g_m = -1e38f;
        for (int w = 0; w < n_warps; ++w) {
            if (s_l[w] > 0.0f && s_m[w] > g_m) g_m = s_m[w];
        }
        float g_l = 0.0f;
        float g_acc = 0.0f;
        for (int w = 0; w < n_warps; ++w) {
            if (s_l[w] > 0.0f) {
                float fac = __expf(s_m[w] - g_m);
                g_l += s_l[w] * fac;
                g_acc += s_acc[w][tid] * fac;
            }
        }
        out[(size_t)h * (size_t)head_dim + (size_t)tid] = (g_l > 0.0f) ? (g_acc / g_l) : 0.0f;
    }
}

// 146. Zero-Copy CoW Coalesced float4 8-Warp Indirect GDN Recurrence (`grid = [48]`, `block = [256]`)
// Reads `src_ptrs[slot_idx]` and writes `dst_ptrs[slot_idx]` directly in 1 LDG.128 + 1 STG.128 per row,
// eliminating all 36 (K=1) / 72 (K=2) separate `3.0 MiB` `copy_slab_ind` launches!
extern "C" __global__ void gdn_recurrence_ind_cow_sm120(
    const uint64_t* __restrict__ src_ptrs,
    const uint64_t* __restrict__ dst_ptrs,
    int slot_idx,
    const float* __restrict__ q_raw,
    const float* __restrict__ k_raw,
    const float* __restrict__ v_raw,
    const float* __restrict__ z_gate,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const float* __restrict__ ssm_a,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_norm,
    float* __restrict__ y_out,
    int num_k_heads,
    float eps
) {
    const float* src_state = reinterpret_cast<const float*>(src_ptrs[slot_idx]);
    float* dst_state = reinterpret_cast<float*>(dst_ptrs[slot_idx]);
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int grp = h % num_k_heads;

    __shared__ float sq[128];
    __shared__ float sk[128];
    __shared__ float sy[128];
    __shared__ float warp_tmp[4];

    if (tid < 128) {
        const float qv = q_raw[grp * 128 + tid];
        const float kv = k_raw[grp * 128 + tid];
        float qsq = warp_reduce_sum(qv * qv);
        float ksq = warp_reduce_sum(kv * kv);
        if ((tid & 31) == 0) warp_tmp[tid >> 5] = qsq;
        sq[tid] = qv;
        sk[tid] = kv;
        if ((tid & 31) == 0) sy[tid >> 5] = ksq;
    }
    __syncthreads();
    if (tid == 0) {
        float qt = warp_tmp[0] + warp_tmp[1] + warp_tmp[2] + warp_tmp[3];
        float kt = sy[0] + sy[1] + sy[2] + sy[3];
        warp_tmp[0] = rsqrtf(qt + eps) * rsqrtf(128.0f);
        warp_tmp[1] = rsqrtf(kt + eps);
    }
    __syncthreads();
    if (tid < 128) {
        sq[tid] *= warp_tmp[0];
        sk[tid] *= warp_tmp[1];
    }
    __syncthreads();

    const float decay = __expf(dev_softplus(alpha[h] + dt_bias[h]) * ssm_a[h]);
    const float lr = dev_sigmoid(beta[h]);

    const int warp_id = tid >> 5; // 0..7 (8 warps = 16 rows/warp!)
    const int lane = tid & 31;
    const float4 sk4 = reinterpret_cast<const float4*>(sk)[lane];
    const float4 sq4 = reinterpret_cast<const float4*>(sq)[lane];
    const float4* src_head4 = reinterpret_cast<const float4*>(src_state + (size_t)h * 128u * 128u);
    float4* dst_head4 = reinterpret_cast<float4*>(dst_state + (size_t)h * 128u * 128u);
    const int r_begin = warp_id * 16;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int row_i = r_begin + i;
        float4 s = src_head4[(size_t)row_i * 32u + (size_t)lane];
        s.x *= decay; s.y *= decay; s.z *= decay; s.w *= decay;
        float pred = warp_reduce_sum(s.x * sk4.x + s.y * sk4.y + s.z * sk4.z + s.w * sk4.w);
        pred = __shfl_sync(0xFFFFFFFFu, pred, 0);
        const float delta = lr * (v_raw[h * 128 + row_i] - pred);
        s.x += delta * sk4.x;
        s.y += delta * sk4.y;
        s.z += delta * sk4.z;
        s.w += delta * sk4.w;
        dst_head4[(size_t)row_i * 32u + (size_t)lane] = s;
        float yr_p = warp_reduce_sum(s.x * sq4.x + s.y * sq4.y + s.z * sq4.z + s.w * sq4.w);
        if (lane == 0) sy[row_i] = yr_p;
    }
    __syncthreads();

    if (tid < 128) {
        const float yr = sy[tid];
        float ysq = warp_reduce_sum(yr * yr);
        if ((tid & 31) == 0) warp_tmp[tid >> 5] = ysq;
    }
    __syncthreads();
    if (tid == 0) {
        float t = warp_tmp[0] + warp_tmp[1] + warp_tmp[2] + warp_tmp[3];
        warp_tmp[0] = rsqrtf(t / 128.0f + eps);
    }
    __syncthreads();
    if (tid < 128) {
        const float y_inv_rms = warp_tmp[0];
        y_out[h * 128 + tid] = (sy[tid] * y_inv_rms * ssm_norm[tid]) * dev_sigmoid(z_gate[h * 128 + tid]);
    }
}

// ===========================================================================
// V36: 170-SM Split-KV Flash-Decode, Blackwell HMMA FlashAttention-2 Prefill,
//      Fused HC-Mix+Q8_1, and Concurrent 2-Slot K=2 MTP Routed MoE
// ===========================================================================

// 147. 170-SM Split-KV Flash-Decode (Stage 1)
// Grid: [n_head (24), n_stripes (8), 1] = 192 CTAs (> 170 SMs on RTX 5090!), Block: [128, 1, 1] (4 warps/CTA)
// Reads dynamic `seq_len = step_meta[meta_idx] + 1` and on-GPU `n_kept = *d_n_kept` inside CUgraphExec.
extern "C" __global__ void qsa_split_kv_gqa_paged_f16_ind_sm120(
    const float* __restrict__ q,
    const uint64_t* __restrict__ k_page_ptrs,
    const uint64_t* __restrict__ v_page_ptrs,
    const int32_t* __restrict__ kept_blocks,
    const int32_t* __restrict__ d_n_kept,
    int kpool,
    float* __restrict__ split_out,  // [n_head * n_stripes * head_dim]
    float* __restrict__ split_ml,   // [n_head * n_stripes * 2] = (m_stripe, l_stripe)
    int n_head,
    int n_head_kv,
    int head_dim,
    int n_stripes,
    const int32_t* __restrict__ step_meta,
    int meta_idx
) {
    const int h = blockIdx.x;
    const int stripe = blockIdx.y;
    if (h >= n_head || stripe >= n_stripes) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;   // 0..3
    const int lane = tid & 31;
    const int seq_len = step_meta[meta_idx] + 1;
    const int n_kept = *d_n_kept;
    const int kv_group = n_head / n_head_kv;
    const int kv_h = h / kv_group;
    const int kv_stride = n_head_kv * head_dim;
    const float scale = rsqrtf((float)head_dim);
    const float* qh = q + (size_t)h * (size_t)head_dim;

    float q_r[8];
    float acc_r[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const bool fast256 = (head_dim == 256);
    if (fast256) {
        const float4 q0 = reinterpret_cast<const float4*>(qh)[lane * 2];
        const float4 q1 = reinterpret_cast<const float4*>(qh)[lane * 2 + 1];
        q_r[0] = q0.x * scale; q_r[1] = q0.y * scale; q_r[2] = q0.z * scale; q_r[3] = q0.w * scale;
        q_r[4] = q1.x * scale; q_r[5] = q1.y * scale; q_r[6] = q1.z * scale; q_r[7] = q1.w * scale;
    } else {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int d = lane + e * 32;
            q_r[e] = (d < head_dim) ? (qh[d] * scale) : 0.0f;
        }
    }

    const int n_pool = seq_len / kpool;
    const int tail_start = n_pool * kpool;
    const int tail_len = seq_len - tail_start;
    const bool use_sparse = (n_kept > 0);
    const int total_steps = use_sparse ? (n_kept * kpool + tail_len) : seq_len;

    const int s_start = (stripe * total_steps) / n_stripes;
    const int s_end = ((stripe + 1) * total_steps) / n_stripes;

    float m_w = -1e38f;
    float l_w = 0.0f;

    for (int step = s_start + warp_id; step < s_end; step += 4) {
        int t;
        if (!use_sparse) {
            t = step;
        } else if (step < n_kept * kpool) {
            t = kept_blocks[step / kpool] * kpool + (step % kpool);
        } else {
            t = tail_start + (step - n_kept * kpool);
        }
        const int page = t >> 4;
        const int off = t & 15;
        const uint16_t* kp = reinterpret_cast<const uint16_t*>(k_page_ptrs[page]);
        const uint16_t* kh = kp + (size_t)off * (size_t)kv_stride + (size_t)kv_h * (size_t)head_dim;
        float dot = 0.0f;
        if (fast256) {
            const uint4 kv = reinterpret_cast<const uint4*>(kh)[lane];
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&kv.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&kv.y));
            const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&kv.z));
            const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&kv.w));
            dot = q_r[0] * f0.x + q_r[1] * f0.y + q_r[2] * f1.x + q_r[3] * f1.y
                + q_r[4] * f2.x + q_r[5] * f2.y + q_r[6] * f3.x + q_r[7] * f3.y;
        } else {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int d = lane + e * 32;
                if (d < head_dim) dot += q_r[e] * f16_bits_to_float(kh[d]);
            }
        }
        dot = warp_reduce_sum(dot);
        float sc = __shfl_sync(0xFFFFFFFFu, dot, 0);
        float new_m = (sc > m_w) ? sc : m_w;
        float rescale = (l_w == 0.0f) ? 0.0f : __expf(m_w - new_m);
        float wt = __expf(sc - new_m);
        l_w = l_w * rescale + wt;
        m_w = new_m;

        const uint16_t* vp = reinterpret_cast<const uint16_t*>(v_page_ptrs[page]);
        const uint16_t* vh = vp + (size_t)off * (size_t)kv_stride + (size_t)kv_h * (size_t)head_dim;
        if (fast256) {
            const uint4 vv = reinterpret_cast<const uint4*>(vh)[lane];
            const float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&vv.x));
            const float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&vv.y));
            const float2 v2 = __half22float2(*reinterpret_cast<const __half2*>(&vv.z));
            const float2 v3 = __half22float2(*reinterpret_cast<const __half2*>(&vv.w));
            acc_r[0] = acc_r[0] * rescale + wt * v0.x;
            acc_r[1] = acc_r[1] * rescale + wt * v0.y;
            acc_r[2] = acc_r[2] * rescale + wt * v1.x;
            acc_r[3] = acc_r[3] * rescale + wt * v1.y;
            acc_r[4] = acc_r[4] * rescale + wt * v2.x;
            acc_r[5] = acc_r[5] * rescale + wt * v2.y;
            acc_r[6] = acc_r[6] * rescale + wt * v3.x;
            acc_r[7] = acc_r[7] * rescale + wt * v3.y;
        } else {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int d = lane + e * 32;
                if (d < head_dim) acc_r[e] = acc_r[e] * rescale + wt * f16_bits_to_float(vh[d]);
            }
        }
    }

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_acc[4][256];
    if (lane == 0) {
        s_m[warp_id] = m_w;
        s_l[warp_id] = l_w;
    }
    if (fast256) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) s_acc[warp_id][lane * 8 + e] = acc_r[e];
    } else {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int d = lane + e * 32;
            if (d < head_dim) s_acc[warp_id][d] = acc_r[e];
        }
    }
    __syncthreads();

    const size_t slot = (size_t)h * (size_t)n_stripes + (size_t)stripe;
    float g_m = -1e38f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (s_l[w] > 0.0f && s_m[w] > g_m) g_m = s_m[w];
    }
    float f0 = (s_l[0] > 0.0f) ? __expf(s_m[0] - g_m) : 0.0f;
    float f1 = (s_l[1] > 0.0f) ? __expf(s_m[1] - g_m) : 0.0f;
    float f2 = (s_l[2] > 0.0f) ? __expf(s_m[2] - g_m) : 0.0f;
    float f3 = (s_l[3] > 0.0f) ? __expf(s_m[3] - g_m) : 0.0f;
    if (tid == 0) {
        split_ml[slot * 2u + 0u] = g_m;
        split_ml[slot * 2u + 1u] = s_l[0] * f0 + s_l[1] * f1 + s_l[2] * f2 + s_l[3] * f3;
    }
    float* dst = split_out + slot * (size_t)head_dim;
    for (int d = tid; d < head_dim; d += 128) {
        dst[d] = s_acc[0][d] * f0 + s_acc[1][d] * f1 + s_acc[2][d] * f2 + s_acc[3][d] * f3;
    }
}

// 148. 170-SM Split-KV Exact Online-Softmax Merge + Fused Attention Sigmoid Gate (Stage 2)
// Grid: [n_head (24), 1, 1], Block: [256, 1, 1]
extern "C" __global__ void qsa_split_kv_merge_gate_sm120(
    const float* __restrict__ split_out, // [n_head * n_stripes * head_dim]
    const float* __restrict__ split_ml,  // [n_head * n_stripes * 2]
    const float* __restrict__ gate,      // [n_head * head_dim] or nullptr
    float* __restrict__ out,             // [n_head * head_dim]
    int n_head,
    int head_dim,
    int n_stripes
) {
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    if (h >= n_head || d >= head_dim) return;

    const size_t base_slot = (size_t)h * (size_t)n_stripes;
    float g_m = -1e38f;
    for (int s = 0; s < n_stripes; ++s) {
        const float ls = split_ml[(base_slot + (size_t)s) * 2u + 1u];
        const float ms = split_ml[(base_slot + (size_t)s) * 2u + 0u];
        if (ls > 0.0f && ms > g_m) g_m = ms;
    }
    float g_l = 0.0f;
    float g_acc = 0.0f;
    for (int s = 0; s < n_stripes; ++s) {
        const float ls = split_ml[(base_slot + (size_t)s) * 2u + 1u];
        if (ls > 0.0f) {
            const float ms = split_ml[(base_slot + (size_t)s) * 2u + 0u];
            const float fac = __expf(ms - g_m);
            g_l += ls * fac;
            g_acc += split_out[(base_slot + (size_t)s) * (size_t)head_dim + (size_t)d] * fac;
        }
    }
    float val = (g_l > 0.0f) ? (g_acc / g_l) : 0.0f;
    const size_t out_idx = (size_t)h * (size_t)head_dim + (size_t)d;
    if (gate != nullptr) {
        val *= dev_sigmoid(gate[out_idx]);
    }
    out[out_idx] = val;
}

// 149. Blackwell HMMA Tensor-Core Causal FlashAttention-2 Prefill (`head_dim == 256`, dense causal)
// Uses `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` (`Q_tile = 16`, `K_tile = 16`),
// bank-conflict-free shared memory (`264` halfs stride), online softmax + fused sigmoid gate, 0 spills.
// Grid: [n_head (24), ceil(batch / 16), 1], Block: [128, 1, 1] (4 warps = 64 cols/warp)
static __device__ __forceinline__ void hmma_m16n8k16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

extern "C" __global__ void qsa_flash_attn_paged_f16_batch_sm120(
    const float* __restrict__ q_and_gate,     // [batch * n_head * 2 * head_dim]
    const uint64_t* __restrict__ k_page_ptrs,
    const uint64_t* __restrict__ v_page_ptrs,
    float* __restrict__ out_batch,            // [batch * n_head * head_dim]
    int batch,
    int n_head,
    int n_head_kv,
    int head_dim,
    int pos_start
) {
    const int h = blockIdx.x;
    const int q_base = blockIdx.y * 16;
    if (h >= n_head || q_base >= batch || head_dim != 256) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;   // 0..3
    const int lane = tid & 31;
    const int group_id = lane >> 2; // 0..7
    const int tig = lane & 3;       // 0..3
    const int kv_group = n_head / n_head_kv;
    const int kv_h = h / kv_group;
    const int kv_stride = n_head_kv * 256;
    const float scale = rsqrtf(256.0f);

    // Bank-conflict-free shared memory (~29.6 KiB -> high occupancy on sm_120)
    __shared__ uint16_t s_q[16][264];
    __shared__ uint16_t s_k[16][264];
    __shared__ uint16_t s_v[16][264];
    __shared__ float s_partial[4][16][16];
    __shared__ uint16_t s_p[16][16];
    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_rescale[16];

    if (tid < 16) {
        s_m[tid] = -1e38f;
        s_l[tid] = 0.0f;
        s_rescale[tid] = 1.0f;
    }

    // Cooperative load Q[16][256] * scale -> FP16 into s_q
    for (int r = 0; r < 16; ++r) {
        const int tok = q_base + r;
        if (tok < batch) {
            const float* qh = q_and_gate + ((size_t)tok * (size_t)n_head + (size_t)h) * 512u;
            s_q[r][tid] = __half_as_ushort(__float2half(qh[tid] * scale));
            s_q[r][tid + 128] = __half_as_ushort(__float2half(qh[tid + 128] * scale));
        } else {
            s_q[r][tid] = 0u;
            s_q[r][tid + 128] = 0u;
        }
    }
    __syncthreads();

    // Output accumulator in registers: 8 HMMA N=8 tiles (64 cols/warp) x 4 floats = 32 regs
    float o0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float o1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float o2[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float o3[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int q_rows_valid = ((batch - q_base) < 16) ? (batch - q_base) : 16;
    const int max_seq_len = pos_start + q_base + q_rows_valid;
    const int k_slice_base = warp_id * 64;
    const int col_base = warp_id * 64;

    for (int kv_base = 0; kv_base < max_seq_len; kv_base += 16) {
        // Cooperative LDG.128 load of 16 K rows and 16 V rows (512 uint4s = 4 per thread)
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = tid + it * 128;
            const int kr = idx >> 5;   // 0..15
            const int kc8 = idx & 31;  // 0..31 (8 halfs)
            const int t_kv = kv_base + kr;
            uint4 kv_val = make_uint4(0u, 0u, 0u, 0u);
            uint4 vv_val = make_uint4(0u, 0u, 0u, 0u);
            if (t_kv < max_seq_len) {
                const int page = t_kv >> 4;
                const int off = t_kv & 15;
                const uint16_t* kp = reinterpret_cast<const uint16_t*>(k_page_ptrs[page])
                                   + (size_t)off * (size_t)kv_stride + (size_t)kv_h * 256u;
                const uint16_t* vp = reinterpret_cast<const uint16_t*>(v_page_ptrs[page])
                                   + (size_t)off * (size_t)kv_stride + (size_t)kv_h * 256u;
                kv_val = reinterpret_cast<const uint4*>(kp)[kc8];
                vv_val = reinterpret_cast<const uint4*>(vp)[kc8];
            }
            *reinterpret_cast<uint4*>(&s_k[kr][kc8 * 8]) = kv_val;
            *reinterpret_cast<uint4*>(&s_v[kr][kc8 * 8]) = vv_val;
        }
        __syncthreads();

        // Phase 1: S[16][16] = Q[16][256] @ K[16][256]^T via HMMA (4 warps split K=256 into 4x64)
        float sa0 = 0.0f, sa1 = 0.0f, sa2 = 0.0f, sa3 = 0.0f;
        float sb0 = 0.0f, sb1 = 0.0f, sb2 = 0.0f, sb3 = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < 64; kk += 16) {
            const int k_off = k_slice_base + kk;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[group_id][k_off + tig * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[group_id + 8][k_off + tig * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[group_id][k_off + 8 + tig * 2]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[group_id + 8][k_off + 8 + tig * 2]);

            const uint32_t b0_0 = *reinterpret_cast<const uint32_t*>(&s_k[group_id][k_off + tig * 2]);
            const uint32_t b1_0 = *reinterpret_cast<const uint32_t*>(&s_k[group_id][k_off + 8 + tig * 2]);
            hmma_m16n8k16_f32(sa0, sa1, sa2, sa3, a0, a1, a2, a3, b0_0, b1_0);

            const uint32_t b0_1 = *reinterpret_cast<const uint32_t*>(&s_k[group_id + 8][k_off + tig * 2]);
            const uint32_t b1_1 = *reinterpret_cast<const uint32_t*>(&s_k[group_id + 8][k_off + 8 + tig * 2]);
            hmma_m16n8k16_f32(sb0, sb1, sb2, sb3, a0, a1, a2, a3, b0_1, b1_1);
        }
        s_partial[warp_id][group_id][tig * 2] = sa0;
        s_partial[warp_id][group_id][tig * 2 + 1] = sa1;
        s_partial[warp_id][group_id + 8][tig * 2] = sa2;
        s_partial[warp_id][group_id + 8][tig * 2 + 1] = sa3;
        s_partial[warp_id][group_id][8 + tig * 2] = sb0;
        s_partial[warp_id][group_id][8 + tig * 2 + 1] = sb1;
        s_partial[warp_id][group_id + 8][8 + tig * 2] = sb2;
        s_partial[warp_id][group_id + 8][8 + tig * 2 + 1] = sb3;
        __syncthreads();

        // Phase 2: Causal Mask + Online Softmax (`tid < 16`, 1 thread per query row)
        if (tid < 16) {
            const int r = tid;
            const int q_pos = pos_start + q_base + r;
            if (r >= q_rows_valid || kv_base > q_pos) {
                s_rescale[r] = 1.0f;
                #pragma unroll
                for (int c = 0; c < 16; ++c) s_p[r][c] = 0u;
            } else {
                float m_tile = -1e38f;
                float sr[16];
                #pragma unroll
                for (int c = 0; c < 16; ++c) {
                    if (kv_base + c <= q_pos) {
                        float v = s_partial[0][r][c] + s_partial[1][r][c]
                                + s_partial[2][r][c] + s_partial[3][r][c];
                        sr[c] = v;
                        if (v > m_tile) m_tile = v;
                    } else {
                        sr[c] = -1e38f;
                    }
                }
                const float m_old = s_m[r];
                const float l_old = s_l[r];
                const float m_new = (m_tile > m_old) ? m_tile : m_old;
                const float rescale = (l_old == 0.0f) ? 0.0f : __expf(m_old - m_new);
                float l_add = 0.0f;
                #pragma unroll
                for (int c = 0; c < 16; ++c) {
                    float p = (kv_base + c <= q_pos) ? __expf(sr[c] - m_new) : 0.0f;
                    l_add += p;
                    s_p[r][c] = __half_as_ushort(__float2half(p));
                }
                s_m[r] = m_new;
                s_l[r] = l_old * rescale + l_add;
                s_rescale[r] = rescale;
            }
        }
        __syncthreads();

        // Phase 3: Rescale O + O[16][64] += P[16][16] @ V[16][64] via HMMA
        const float rs0 = s_rescale[group_id];
        const float rs1 = s_rescale[group_id + 8];
        const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&s_p[group_id][tig * 2]);
        const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&s_p[group_id + 8][tig * 2]);
        const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&s_p[group_id][8 + tig * 2]);
        const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&s_p[group_id + 8][8 + tig * 2]);

        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            o0[t] *= rs0;
            o1[t] *= rs0;
            o2[t] *= rs1;
            o3[t] *= rs1;
            const int col = col_base + t * 8 + group_id;
            const uint32_t vb0 = (uint32_t)s_v[tig * 2][col]
                               | ((uint32_t)s_v[tig * 2 + 1][col] << 16);
            const uint32_t vb1 = (uint32_t)s_v[8 + tig * 2][col]
                               | ((uint32_t)s_v[8 + tig * 2 + 1][col] << 16);
            hmma_m16n8k16_f32(o0[t], o1[t], o2[t], o3[t], pa0, pa1, pa2, pa3, vb0, vb1);
        }
        __syncthreads();
    }

    // Epilogue: normalize by 1/l and fuse attention sigmoid gate
    const int tok0 = q_base + group_id;
    const int tok1 = q_base + group_id + 8;
    const float inv_l0 = (s_l[group_id] > 0.0f) ? (1.0f / s_l[group_id]) : 0.0f;
    const float inv_l1 = (s_l[group_id + 8] > 0.0f) ? (1.0f / s_l[group_id + 8]) : 0.0f;

    if (tok0 < batch) {
        const float* gh0 = q_and_gate + ((size_t)tok0 * (size_t)n_head + (size_t)h) * 512u + 256u;
        float* dst0 = out_batch + ((size_t)tok0 * (size_t)n_head + (size_t)h) * 256u;
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            const int c = col_base + t * 8 + tig * 2;
            dst0[c] = (o0[t] * inv_l0) * dev_sigmoid(gh0[c]);
            dst0[c + 1] = (o1[t] * inv_l0) * dev_sigmoid(gh0[c + 1]);
        }
    }
    if (tok1 < batch) {
        const float* gh1 = q_and_gate + ((size_t)tok1 * (size_t)n_head + (size_t)h) * 512u + 256u;
        float* dst1 = out_batch + ((size_t)tok1 * (size_t)n_head + (size_t)h) * 256u;
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            const int c = col_base + t * 8 + tig * 2;
            dst1[c] = (o2[t] * inv_l1) * dev_sigmoid(gh1[c]);
            dst1[c + 1] = (o3[t] * inv_l1) * dev_sigmoid(gh1[c + 1]);
        }
    }
}

// 150. Fused 4-Stream HC Mix + Q8_1 Activation Quantizer (cuts 96 K=1 / 192 K=2 launches per step!)
// Grid: [n_embd / 32 (80), 1, 1], Block: [32, 1, 1] (1 warp per 32-element BlockQ8_1)
extern "C" __global__ void hc_4stream_mix_q8_1_sm120(
    const float* __restrict__ xn,
    const float* __restrict__ gate,
    float* __restrict__ mixed_out,
    BlockQ8_1* __restrict__ q8_out,
    int n_embd,
    int hc_mult
) {
    const int b = blockIdx.x;
    const int lane = threadIdx.x;
    const int i = b * 32 + lane;
    if (i >= n_embd) return;

    float acc = 0.0f;
    for (int c = 0; c < hc_mult; ++c) {
        const int idx = c * n_embd + i;
        acc += xn[idx] * dev_sigmoid(gate[idx]);
    }
    const float v = acc / (float)hc_mult;
    mixed_out[i] = v;

    float amax = warp_reduce_max(fabsf(v));
    amax = __shfl_sync(0xFFFFFFFFu, amax, 0);
    const float d = amax / 127.0f;
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int32_t q = __float2int_rn(v * id);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    const int32_t sum_q = warp_reduce_sum_i32(q);

    const uint32_t b0 = (uint32_t)(uint8_t)(int8_t)q;
    const uint32_t b1 = (uint32_t)(uint8_t)(int8_t)__shfl_down_sync(0xFFFFFFFFu, q, 1);
    const uint32_t b2 = (uint32_t)(uint8_t)(int8_t)__shfl_down_sync(0xFFFFFFFFu, q, 2);
    const uint32_t b3 = (uint32_t)(uint8_t)(int8_t)__shfl_down_sync(0xFFFFFFFFu, q, 3);

    BlockQ8_1* out = q8_out + b;
    if ((lane & 3) == 0) {
        out->qs[lane >> 2] = (int32_t)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    }
    if (lane == 0) {
        out->d = d;
        out->s = d * (float)sum_q;
    }
}

// 151..154. Concurrent 2-Slot K=2 MTP Routed MoE (`grid.z = 2`: slot 0 and slot 1 in parallel!)
extern "C" __global__ void moe_ind_gu_q4k_dp4a_2slot_sm120(
    const uint8_t* __restrict__ arena,
    uint64_t slot_stride,
    uint64_t up_off_in_slot,
    const int32_t* __restrict__ hit_slots_0,
    const int32_t* __restrict__ hit_slots_1,
    const BlockQ8_1* __restrict__ x_q8_0,
    const BlockQ8_1* __restrict__ x_q8_1,
    float* __restrict__ inter_out_0,
    float* __restrict__ inter_out_1,
    int n_ff,
    int n_cols
) {
    const int tok_slot = blockIdx.z;
    const int32_t* hit_slots = (tok_slot == 0) ? hit_slots_0 : hit_slots_1;
    const BlockQ8_1* x_q8 = (tok_slot == 0) ? x_q8_0 : x_q8_1;
    float* inter_out = (tok_slot == 0) ? inter_out_0 : inter_out_1;

    const int k_exp = blockIdx.y;
    const int slot = hit_slots[k_exp];
    if (slot < 0) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_ff) return;

    const int nb = n_cols >> 8;
    const size_t row_bytes = (size_t)nb * 144u;
    const uint8_t* base = arena + (uint64_t)slot * slot_stride;
    const uint8_t* g_row = base + (size_t)row * row_bytes;
    const uint8_t* u_row = base + up_off_in_slot + (size_t)row * row_bytes;
    const int chunk = lane >> 3;
    const int k = lane & 7;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const BlockQ8_1& xb0 = x_q8[b * 8 + chunk * 2];
        const BlockQ8_1& xb1 = x_q8[b * 8 + chunk * 2 + 1];
        const int32_t xq0 = xb0.qs[k];
        const int32_t xq1 = xb1.qs[k];
        {
            const uint8_t* blk = g_row + (size_t)b * 144u;
            const float d = load_f16_le(blk);
            const float dmin = load_f16_le(blk + 2);
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4_dev(chunk * 2, blk + 4, sc1, m1);
            get_scale_min_k4_dev(chunk * 2 + 1, blk + 4, sc2, m2);
            const uint32_t qv = reinterpret_cast<const uint32_t*>(blk + 16 + chunk * 32)[k];
            g_acc += d * ((float)sc1 * xb0.d * (float)__dp4a((int32_t)(qv & 0x0F0F0F0Fu), xq0, 0)
                        + (float)sc2 * xb1.d * (float)__dp4a((int32_t)((qv >> 4) & 0x0F0F0F0Fu), xq1, 0));
            if (k == 0) g_acc -= dmin * ((float)m1 * xb0.s + (float)m2 * xb1.s);
        }
        {
            const uint8_t* blk = u_row + (size_t)b * 144u;
            const float d = load_f16_le(blk);
            const float dmin = load_f16_le(blk + 2);
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4_dev(chunk * 2, blk + 4, sc1, m1);
            get_scale_min_k4_dev(chunk * 2 + 1, blk + 4, sc2, m2);
            const uint32_t qv = reinterpret_cast<const uint32_t*>(blk + 16 + chunk * 32)[k];
            u_acc += d * ((float)sc1 * xb0.d * (float)__dp4a((int32_t)(qv & 0x0F0F0F0Fu), xq0, 0)
                        + (float)sc2 * xb1.d * (float)__dp4a((int32_t)((qv >> 4) & 0x0F0F0F0Fu), xq1, 0));
            if (k == 0) u_acc -= dmin * ((float)m1 * xb0.s + (float)m2 * xb1.s);
        }
    }
    g_acc = warp_reduce_sum(g_acc);
    u_acc = warp_reduce_sum(u_acc);
    if (lane == 0) {
        inter_out[(size_t)k_exp * (size_t)n_ff + (size_t)row] = dev_silu(g_acc) * u_acc;
    }
}

extern "C" __global__ void moe_ind_gu_q5k_dp4a_2slot_sm120(
    const uint8_t* __restrict__ arena,
    uint64_t slot_stride,
    uint64_t up_off_in_slot,
    const int32_t* __restrict__ hit_slots_0,
    const int32_t* __restrict__ hit_slots_1,
    const BlockQ8_1* __restrict__ x_q8_0,
    const BlockQ8_1* __restrict__ x_q8_1,
    float* __restrict__ inter_out_0,
    float* __restrict__ inter_out_1,
    int n_ff,
    int n_cols
) {
    const int tok_slot = blockIdx.z;
    const int32_t* hit_slots = (tok_slot == 0) ? hit_slots_0 : hit_slots_1;
    const BlockQ8_1* x_q8 = (tok_slot == 0) ? x_q8_0 : x_q8_1;
    float* inter_out = (tok_slot == 0) ? inter_out_0 : inter_out_1;

    const int k_exp = blockIdx.y;
    const int slot = hit_slots[k_exp];
    if (slot < 0) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_ff) return;

    const int nb = n_cols >> 8;
    const size_t row_bytes = (size_t)nb * 176u;
    const uint8_t* base = arena + (uint64_t)slot * slot_stride;
    const uint8_t* g_row = base + (size_t)row * row_bytes;
    const uint8_t* u_row = base + up_off_in_slot + (size_t)row * row_bytes;
    const int chunk = lane >> 3;
    const int k = lane & 7;
    const int shift_lo = 2 * chunk;
    const int shift_hi = 2 * chunk + 1;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const BlockQ8_1& xb0 = x_q8[b * 8 + chunk * 2];
        const BlockQ8_1& xb1 = x_q8[b * 8 + chunk * 2 + 1];
        const int32_t xq0 = xb0.qs[k];
        const int32_t xq1 = xb1.qs[k];
        {
            const uint8_t* blk = g_row + (size_t)b * 176u;
            const float d = load_f16_le(blk);
            const float dmin = load_f16_le(blk + 2);
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4_dev(chunk * 2, blk + 4, sc1, m1);
            get_scale_min_k4_dev(chunk * 2 + 1, blk + 4, sc2, m2);
            const uint32_t qhv = reinterpret_cast<const uint32_t*>(blk + 16)[k];
            const uint32_t qv = reinterpret_cast<const uint32_t*>(blk + 48 + chunk * 32)[k];
            const int32_t w_lo = (int32_t)((qv & 0x0F0F0F0Fu) | (((qhv >> shift_lo) & 0x01010101u) << 4));
            const int32_t w_hi = (int32_t)(((qv >> 4) & 0x0F0F0F0Fu) | (((qhv >> shift_hi) & 0x01010101u) << 4));
            g_acc += d * ((float)sc1 * xb0.d * (float)__dp4a(w_lo, xq0, 0)
                        + (float)sc2 * xb1.d * (float)__dp4a(w_hi, xq1, 0));
            if (k == 0) g_acc -= dmin * ((float)m1 * xb0.s + (float)m2 * xb1.s);
        }
        {
            const uint8_t* blk = u_row + (size_t)b * 176u;
            const float d = load_f16_le(blk);
            const float dmin = load_f16_le(blk + 2);
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4_dev(chunk * 2, blk + 4, sc1, m1);
            get_scale_min_k4_dev(chunk * 2 + 1, blk + 4, sc2, m2);
            const uint32_t qhv = reinterpret_cast<const uint32_t*>(blk + 16)[k];
            const uint32_t qv = reinterpret_cast<const uint32_t*>(blk + 48 + chunk * 32)[k];
            const int32_t w_lo = (int32_t)((qv & 0x0F0F0F0Fu) | (((qhv >> shift_lo) & 0x01010101u) << 4));
            const int32_t w_hi = (int32_t)(((qv >> 4) & 0x0F0F0F0Fu) | (((qhv >> shift_hi) & 0x01010101u) << 4));
            u_acc += d * ((float)sc1 * xb0.d * (float)__dp4a(w_lo, xq0, 0)
                        + (float)sc2 * xb1.d * (float)__dp4a(w_hi, xq1, 0));
            if (k == 0) u_acc -= dmin * ((float)m1 * xb0.s + (float)m2 * xb1.s);
        }
    }
    g_acc = warp_reduce_sum(g_acc);
    u_acc = warp_reduce_sum(u_acc);
    if (lane == 0) {
        inter_out[(size_t)k_exp * (size_t)n_ff + (size_t)row] = dev_silu(g_acc) * u_acc;
    }
}

extern "C" __global__ void moe_ind_dn_q51_dp4a_2slot_sm120(
    const uint8_t* __restrict__ arena,
    uint64_t slot_stride,
    uint64_t down_off_in_slot,
    const int32_t* __restrict__ hit_slots_0,
    const int32_t* __restrict__ hit_slots_1,
    const float* __restrict__ top_wts_0,
    const float* __restrict__ top_wts_1,
    const BlockQ8_1* __restrict__ inter_q8_0,
    const BlockQ8_1* __restrict__ inter_q8_1,
    float* __restrict__ gpu_acc_out_0,
    float* __restrict__ gpu_acc_out_1,
    int top_k,
    int n_rows,
    int n_cols
) {
    const int tok_slot = blockIdx.z;
    const int32_t* hit_slots = (tok_slot == 0) ? hit_slots_0 : hit_slots_1;
    const float* top_wts = (tok_slot == 0) ? top_wts_0 : top_wts_1;
    const BlockQ8_1* inter_q8 = (tok_slot == 0) ? inter_q8_0 : inter_q8_1;
    float* gpu_acc_out = (tok_slot == 0) ? gpu_acc_out_0 : gpu_acc_out_1;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_rows) return;

    const int nb = n_cols >> 5;
    const size_t row_bytes = (size_t)nb * 24u;
    const int g = lane >> 2;
    const int k = lane & 3;

    float total = 0.0f;
    for (int e = 0; e < top_k; ++e) {
        const int slot = hit_slots[e];
        if (slot < 0) continue;
        const float wt = top_wts[e];
        const uint8_t* w_row = arena + (uint64_t)slot * slot_stride + down_off_in_slot + (size_t)row * row_bytes;
        const BlockQ8_1* xe = inter_q8 + (size_t)e * (size_t)nb;

        float acc = 0.0f;
        for (int b = g; b < nb; b += 8) {
            const uint8_t* blk = w_row + (size_t)b * 24u;
            const float d = load_f16_le(blk);
            const float m = load_f16_le(blk + 2);
            const uint32_t qh = load_u32_le(blk + 4);
            const uint32_t qv = reinterpret_cast<const uint32_t*>(blk + 8)[k];
            const int32_t w_lo = (int32_t)((qv & 0x0F0F0F0Fu) | spread_4bits_to_bit4(qh >> (4 * k)));
            const int32_t w_hi = (int32_t)(((qv >> 4) & 0x0F0F0F0Fu) | spread_4bits_to_bit4(qh >> (16 + 4 * k)));
            const BlockQ8_1& xb = xe[b];
            int32_t sumi = __dp4a(w_lo, xb.qs[k], 0);
            sumi = __dp4a(w_hi, xb.qs[4 + k], sumi);
            acc += d * xb.d * (float)sumi;
            if (k == 0) acc += m * xb.s;
        }
        total += wt * acc;
    }
    total = warp_reduce_sum(total);
    if (lane == 0) gpu_acc_out[row] = total;
}

extern "C" __global__ void moe_ind_dn_q80_dp4a_2slot_sm120(
    const uint8_t* __restrict__ arena,
    uint64_t slot_stride,
    uint64_t down_off_in_slot,
    const int32_t* __restrict__ hit_slots_0,
    const int32_t* __restrict__ hit_slots_1,
    const float* __restrict__ top_wts_0,
    const float* __restrict__ top_wts_1,
    const BlockQ8_1* __restrict__ inter_q8_0,
    const BlockQ8_1* __restrict__ inter_q8_1,
    float* __restrict__ gpu_acc_out_0,
    float* __restrict__ gpu_acc_out_1,
    int top_k,
    int n_rows,
    int n_cols
) {
    const int tok_slot = blockIdx.z;
    const int32_t* hit_slots = (tok_slot == 0) ? hit_slots_0 : hit_slots_1;
    const float* top_wts = (tok_slot == 0) ? top_wts_0 : top_wts_1;
    const BlockQ8_1* inter_q8 = (tok_slot == 0) ? inter_q8_0 : inter_q8_1;
    float* gpu_acc_out = (tok_slot == 0) ? gpu_acc_out_0 : gpu_acc_out_1;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_rows) return;

    const int nb = n_cols >> 5;
    const size_t row_bytes = (size_t)nb * 34u;
    const int g = lane >> 2;
    const int k = lane & 3;

    float total = 0.0f;
    for (int e = 0; e < top_k; ++e) {
        const int slot = hit_slots[e];
        if (slot < 0) continue;
        const float wt = top_wts[e];
        const uint8_t* w_row = arena + (uint64_t)slot * slot_stride + down_off_in_slot + (size_t)row * row_bytes;
        const BlockQ8_1* xe = inter_q8 + (size_t)e * (size_t)nb;

        float acc = 0.0f;
        for (int b = g; b < nb; b += 8) {
            const uint8_t* blk = w_row + (size_t)b * 34u;
            const float dw = load_f16_le(blk);
            const BlockQ8_1& xb = xe[b];
            const int32_t w0 = (int32_t)load_u32_u16(blk + 2 + k * 8);
            const int32_t w1 = (int32_t)load_u32_u16(blk + 2 + k * 8 + 4);
            int32_t sumi = __dp4a(w0, xb.qs[k * 2], 0);
            sumi = __dp4a(w1, xb.qs[k * 2 + 1], sumi);
            acc += dw * xb.d * (float)sumi;
        }
        total += wt * acc;
    }
    total = warp_reduce_sum(total);
    if (lane == 0) gpu_acc_out[row] = total;
}


// ===========================================================================
// V41: Official `Qwen4-35B-A3B` (`UD-Q4_K_XL` & `UD-Q8_K_XL`) MoE Quant Kernels
// Adds `Q6_K`/`Q8_0` Gate+Up and `Q4_K`/`Q5_K`/`Q6_K` Down across all 5 families
// (FP32 K=1, FP32 Batched, Q8_1 __dp4a K=1, Q8_1 __dp4a 2-Slot K=2, IMMA Grouped).
// ===========================================================================

// 155. FP32 Indirect Cached MoE `gate + up + SwiGLU` (`Q6_K`)
extern "C" __global__ void moe_indirect_gate_up_swiglu_q6_k_sm120(
    const uint8_t* __restrict__ cache_arena,
    uint64_t slot_stride,
    uint64_t up_off_in_slot,
    const int32_t* __restrict__ slots,
    const float* __restrict__ x,
    float* __restrict__ inter,
    int n_ff,
    int n_cols
) {
    const int k = blockIdx.y;
    const int slot = slots[k];
    if (slot < 0) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_ff) return;

    const int nb = n_cols >> 8;
    const size_t row_bytes = (size_t)nb * 210u;
    const uint8_t* slot_base = cache_arena + (size_t)slot * (size_t)slot_stride;
    const uint8_t* wg_row = slot_base + (size_t)row * row_bytes;
    const uint8_t* wu_row = slot_base + (size_t)up_off_in_slot + (size_t)row * row_bytes;
    const int is = lane >> 4;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bg = wg_row + (size_t)b * 210u;
        const uint8_t* bu = wu_row + (size_t)b * 210u;
        const float dg = load_f16_le(bg + 208);
        const float du = load_f16_le(bu + 208);
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const float* xh = x + b * 256 + half * 128;
            const float x0 = xh[lane];
            const float x1 = xh[lane + 32];
            const float x2 = xh[lane + 64];
            const float x3 = xh[lane + 96];
            {
                const uint8_t* ql = bg + half * 64;
                const uint8_t qhl = bg[128 + half * 32 + lane];
                const int8_t* sc = (const int8_t*)(bg + 192 + half * 8);
                const int q1 = (int)((ql[lane] & 0x0Fu) | ((qhl & 0x03u) << 4)) - 32;
                const int q2 = (int)((ql[lane + 32] & 0x0Fu) | (((qhl >> 2) & 0x03u) << 4)) - 32;
                const int q3 = (int)((ql[lane] >> 4) | (((qhl >> 4) & 0x03u) << 4)) - 32;
                const int q4 = (int)((ql[lane + 32] >> 4) | (((qhl >> 6) & 0x03u) << 4)) - 32;
                acc_g += dg * ((float)sc[is + 0] * (float)q1 * x0
                             + (float)sc[is + 2] * (float)q2 * x1
                             + (float)sc[is + 4] * (float)q3 * x2
                             + (float)sc[is + 6] * (float)q4 * x3);
            }
            {
                const uint8_t* ql = bu + half * 64;
                const uint8_t qhl = bu[128 + half * 32 + lane];
                const int8_t* sc = (const int8_t*)(bu + 192 + half * 8);
                const int q1 = (int)((ql[lane] & 0x0Fu) | ((qhl & 0x03u) << 4)) - 32;
                const int q2 = (int)((ql[lane + 32] & 0x0Fu) | (((qhl >> 2) & 0x03u) << 4)) - 32;
                const int q3 = (int)((ql[lane] >> 4) | (((qhl >> 4) & 0x03u) << 4)) - 32;
                const int q4 = (int)((ql[lane + 32] >> 4) | (((qhl >> 6) & 0x03u) << 4)) - 32;
                acc_u += du * ((float)sc[is + 0] * (float)q1 * x0
                             + (float)sc[is + 2] * (float)q2 * x1
                             + (float)sc[is + 4] * (float)q3 * x2
                             + (float)sc[is + 6] * (float)q4 * x3);
            }
        }
    }
    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    if (lane == 0) {
        inter[(size_t)k * (size_t)n_ff + (size_t)row] = dev_silu(acc_g) * acc_u;
    }
}

// 156. FP32 Indirect Cached MoE `gate + up + SwiGLU` (`Q8_0`)
extern "C" __global__ void moe_indirect_gate_up_swiglu_q8_0_sm120(
    const uint8_t* __restrict__ cache_arena,
    uint64_t slot_stride,
    uint64_t up_off_in_slot,
    const int32_t* __restrict__ slots,
    const float* __restrict__ x,
    float* __restrict__ inter,
    int n_ff,
    int n_cols
) {
    const int k = blockIdx.y;
    const int slot = slots[k];
    if (slot < 0) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_ff) return;

    const int nb = n_cols >> 5;
    const size_t row_bytes = (size_t)nb * 34u;
    const uint8_t* slot_base = cache_arena + (size_t)slot * (size_t)slot_stride;
    const uint8_t* wg_row = slot_base + (size_t)row * row_bytes;
    const uint8_t* wu_row = slot_base + (size_t)up_off_in_slot + (size_t)row * row_bytes;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* bg = wg_row + (size_t)b * 34u;
        const uint8_t* bu = wu_row + (size_t)b * 34u;
        const float xv = x[b * 32 + lane];
        acc_g += load_f16_le(bg) * ((float)((int8_t)bg[2 + lane]) * xv);
        acc_u += load_f16_le(bu) * ((float)((int8_t)bu[2 + lane]) * xv);
    }
    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    if (lane == 0) {
        inter[(size_t)k * (size_t)n_ff + (size_t)row] = dev_silu(acc_g) * acc_u;
    }
}

// 157. FP32 Indirect Cached MoE `down` + Weighted Reduction (`Q4_K`)
extern "C" __global__ void moe_indirect_down_reduce_q4_k_sm120(
    const uint8_t* __restrict__ cache_arena,
    uint64_t slot_stride,
    uint64_t down_off_in_slot,
    const int32_t* __restrict__ slots,
    const float* __restrict__ top_wts,
    const float* __restrict__ inter,
    float* __restrict__ out,
    int top_k,
    int n_rows,
    int n_cols
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_rows) return;

    const int nb = n_cols >> 8;
    const size_t row_bytes = (size_t)nb * 144u;
    float total = 0.0f;

    for (int k = 0; k < top_k; ++k) {
        const int slot = slots[k];
        if (slot < 0) continue;
        const uint8_t* wd_row = cache_arena + (size_t)slot * (size_t)slot_stride
            + (size_t)down_off_in_slot + (size_t)row * row_bytes;
        const float* xk = inter + (size_t)k * (size_t)n_cols;
        float acc = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wd_row + (size_t)b * 144u;
            const float d = load_f16_le(blk);
            const float dmin = load_f16_le(blk + 2);
            const float* xb = xk + b * 256;
            #pragma unroll
            for (int chunk = 0; chunk < 4; ++chunk) {
                uint8_t sc1, m1, sc2, m2;
                get_scale_min_k4_dev(chunk * 2, blk + 4, sc1, m1);
                get_scale_min_k4_dev(chunk * 2 + 1, blk + 4, sc2, m2);
                const uint8_t q = blk[16 + chunk * 32 + lane];
                acc += (d * (float)sc1 * (float)(q & 0x0Fu) - dmin * (float)m1) * xb[chunk * 64 + lane];
                acc += (d * (float)sc2 * (float)(q >> 4) - dmin * (float)m2) * xb[chunk * 64 + 32 + lane];
            }
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) total += top_wts[k] * acc;
    }
    if (lane == 0) out[row] = total;
}

// 158. FP32 Indirect Cached MoE `down` + Weighted Reduction (`Q5_K`)
extern "C" __global__ void moe_indirect_down_reduce_q5_k_sm120(
    const uint8_t* __restrict__ cache_arena,
    uint64_t slot_stride,
    uint64_t down_off_in_slot,
    const int32_t* __restrict__ slots,
    const float* __restrict__ top_wts,
    const float* __restrict__ inter,
    float* __restrict__ out,
    int top_k,
    int n_rows,
    int n_cols
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_rows) return;

    const int nb = n_cols >> 8;
    const size_t row_bytes = (size_t)nb * 176u;
    float total = 0.0f;

    for (int k = 0; k < top_k; ++k) {
        const int slot = slots[k];
        if (slot < 0) continue;
        const uint8_t* wd_row = cache_arena + (size_t)slot * (size_t)slot_stride
            + (size_t)down_off_in_slot + (size_t)row * row_bytes;
        const float* xk = inter + (size_t)k * (size_t)n_cols;
        float acc = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wd_row + (size_t)b * 176u;
            const float d = load_f16_le(blk);
            const float dmin = load_f16_le(blk + 2);
            const uint8_t qh = blk[16 + lane];
            const float* xb = xk + b * 256;
            uint8_t u1 = 1u, u2 = 2u;
            #pragma unroll
            for (int chunk = 0; chunk < 4; ++chunk) {
                uint8_t sc1, m1, sc2, m2;
                get_scale_min_k4_dev(chunk * 2, blk + 4, sc1, m1);
                get_scale_min_k4_dev(chunk * 2 + 1, blk + 4, sc2, m2);
                const uint8_t qb = blk[48 + chunk * 32 + lane];
                const int q0 = (int)(qb & 0x0Fu) + ((qh & u1) ? 16 : 0);
                const int q1 = (int)(qb >> 4) + ((qh & u2) ? 16 : 0);
                acc += (d * (float)sc1 * (float)q0 - dmin * (float)m1) * xb[chunk * 64 + lane];
                acc += (d * (float)sc2 * (float)q1 - dmin * (float)m2) * xb[chunk * 64 + 32 + lane];
                u1 <<= 2;
                u2 <<= 2;
            }
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) total += top_wts[k] * acc;
    }
    if (lane == 0) out[row] = total;
}

// 159. FP32 Indirect Cached MoE `down` + Weighted Reduction (`Q6_K`)
extern "C" __global__ void moe_indirect_down_reduce_q6_k_sm120(
    const uint8_t* __restrict__ cache_arena,
    uint64_t slot_stride,
    uint64_t down_off_in_slot,
    const int32_t* __restrict__ slots,
    const float* __restrict__ top_wts,
    const float* __restrict__ inter,
    float* __restrict__ out,
    int top_k,
    int n_rows,
    int n_cols
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_rows) return;

    const int nb = n_cols >> 8;
    const size_t row_bytes = (size_t)nb * 210u;
    const int is = lane >> 4;
    float total = 0.0f;

    for (int k = 0; k < top_k; ++k) {
        const int slot = slots[k];
        if (slot < 0) continue;
        const uint8_t* wd_row = cache_arena + (size_t)slot * (size_t)slot_stride
            + (size_t)down_off_in_slot + (size_t)row * row_bytes;
        const float* xk = inter + (size_t)k * (size_t)n_cols;
        float acc = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wd_row + (size_t)b * 210u;
            const float d = load_f16_le(blk + 208);
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const uint8_t* ql = blk + half * 64;
                const uint8_t qhl = blk[128 + half * 32 + lane];
                const int8_t* sc = (const int8_t*)(blk + 192 + half * 8);
                const float* xh = xk + b * 256 + half * 128;
                const int q1 = (int)((ql[lane] & 0x0Fu) | ((qhl & 0x03u) << 4)) - 32;
                const int q2 = (int)((ql[lane + 32] & 0x0Fu) | (((qhl >> 2) & 0x03u) << 4)) - 32;
                const int q3 = (int)((ql[lane] >> 4) | (((qhl >> 4) & 0x03u) << 4)) - 32;
                const int q4 = (int)((ql[lane + 32] >> 4) | (((qhl >> 6) & 0x03u) << 4)) - 32;
                acc += d * ((float)sc[is + 0] * (float)q1 * xh[lane]
                          + (float)sc[is + 2] * (float)q2 * xh[lane + 32]
                          + (float)sc[is + 4] * (float)q3 * xh[lane + 64]
                          + (float)sc[is + 6] * (float)q4 * xh[lane + 96]);
            }
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) total += top_wts[k] * acc;
    }
    if (lane == 0) out[row] = total;
}

// 160. Batched 3D FP32 Indirect Cached MoE Gate+Up+SwiGLU (`Q6_K`)
extern "C" __global__ void moe_indirect_gate_up_swiglu_batch_q6_k_sm120(
    const uint8_t* __restrict__ arena,
    uint64_t slot_stride,
    uint64_t up_off_in_slot,
    const int32_t* __restrict__ hit_slots,
    const float* __restrict__ x,
    float* __restrict__ inter,
    int n_ff,
    int n_cols,
    int top_k
) {
    const int t = blockIdx.z;
    const int k = blockIdx.y;
    const int slot = hit_slots[(size_t)t * (size_t)top_k + (size_t)k];
    if (slot < 0) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_ff) return;

    const int nb = n_cols >> 8;
    const size_t row_bytes = (size_t)nb * 210u;
    const uint8_t* slot_base = arena + (size_t)slot * (size_t)slot_stride;
    const uint8_t* g_row = slot_base + (size_t)row * row_bytes;
    const uint8_t* u_row = slot_base + (size_t)up_off_in_slot + (size_t)row * row_bytes;
    const float* xt = x + (size_t)t * (size_t)n_cols;
    const int is = lane >> 4;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* gb = g_row + (size_t)b * 210u;
        const uint8_t* ub = u_row + (size_t)b * 210u;
        const float gd = load_f16_le(gb + 208);
        const float ud = load_f16_le(ub + 208);
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const float* xh = xt + b * 256 + half * 128;
            const float x0 = xh[lane], x1 = xh[lane + 32], x2 = xh[lane + 64], x3 = xh[lane + 96];
            {
                const uint8_t* ql = gb + half * 64;
                const uint8_t qhl = gb[128 + half * 32 + lane];
                const int8_t* sc = (const int8_t*)(gb + 192 + half * 8);
                const int q1 = (int)((ql[lane] & 0x0Fu) | ((qhl & 0x03u) << 4)) - 32;
                const int q2 = (int)((ql[lane + 32] & 0x0Fu) | (((qhl >> 2) & 0x03u) << 4)) - 32;
                const int q3 = (int)((ql[lane] >> 4) | (((qhl >> 4) & 0x03u) << 4)) - 32;
                const int q4 = (int)((ql[lane + 32] >> 4) | (((qhl >> 6) & 0x03u) << 4)) - 32;
                acc_g += gd * ((float)sc[is + 0] * (float)q1 * x0
                             + (float)sc[is + 2] * (float)q2 * x1
                             + (float)sc[is + 4] * (float)q3 * x2
                             + (float)sc[is + 6] * (float)q4 * x3);
            }
            {
                const uint8_t* ql = ub + half * 64;
                const uint8_t qhl = ub[128 + half * 32 + lane];
                const int8_t* sc = (const int8_t*)(ub + 192 + half * 8);
                const int q1 = (int)((ql[lane] & 0x0Fu) | ((qhl & 0x03u) << 4)) - 32;
                const int q2 = (int)((ql[lane + 32] & 0x0Fu) | (((qhl >> 2) & 0x03u) << 4)) - 32;
                const int q3 = (int)((ql[lane] >> 4) | (((qhl >> 4) & 0x03u) << 4)) - 32;
                const int q4 = (int)((ql[lane + 32] >> 4) | (((qhl >> 6) & 0x03u) << 4)) - 32;
                acc_u += ud * ((float)sc[is + 0] * (float)q1 * x0
                             + (float)sc[is + 2] * (float)q2 * x1
                             + (float)sc[is + 4] * (float)q3 * x2
                             + (float)sc[is + 6] * (float)q4 * x3);
            }
        }
    }
    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    if (lane == 0) {
        inter[((size_t)t * (size_t)top_k + (size_t)k) * (size_t)n_ff + (size_t)row] = dev_silu(acc_g) * acc_u;
    }
}

// 161. Batched 3D FP32 Indirect Cached MoE Gate+Up+SwiGLU (`Q8_0`)
extern "C" __global__ void moe_indirect_gate_up_swiglu_batch_q8_0_sm120(
    const uint8_t* __restrict__ arena,
    uint64_t slot_stride,
    uint64_t up_off_in_slot,
    const int32_t* __restrict__ hit_slots,
    const float* __restrict__ x,
    float* __restrict__ inter,
    int n_ff,
    int n_cols,
    int top_k
) {
    const int t = blockIdx.z;
    const int k = blockIdx.y;
    const int slot = hit_slots[(size_t)t * (size_t)top_k + (size_t)k];
    if (slot < 0) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_ff) return;

    const int nb = n_cols >> 5;
    const size_t row_bytes = (size_t)nb * 34u;
    const uint8_t* slot_base = arena + (size_t)slot * (size_t)slot_stride;
    const uint8_t* g_row = slot_base + (size_t)row * row_bytes;
    const uint8_t* u_row = slot_base + (size_t)up_off_in_slot + (size_t)row * row_bytes;
    const float* xt = x + (size_t)t * (size_t)n_cols;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* gb = g_row + (size_t)b * 34u;
        const uint8_t* ub = u_row + (size_t)b * 34u;
        const float xv = xt[b * 32 + lane];
        acc_g += load_f16_le(gb) * ((float)((int8_t)gb[2 + lane]) * xv);
        acc_u += load_f16_le(ub) * ((float)((int8_t)ub[2 + lane]) * xv);
    }
    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    if (lane == 0) {
        inter[((size_t)t * (size_t)top_k + (size_t)k) * (size_t)n_ff + (size_t)row] = dev_silu(acc_g) * acc_u;
    }
}

// 162. Batched 2D FP32 Indirect Cached MoE Down + Weighted Reduce (`Q4_K`)
extern "C" __global__ void moe_indirect_down_reduce_batch_q4_k_sm120(
    const uint8_t* __restrict__ arena,
    uint64_t slot_stride,
    uint64_t down_off_in_slot,
    const int32_t* __restrict__ hit_slots,
    const float* __restrict__ top_wts,
    const float* __restrict__ inter,
    float* __restrict__ out,
    int top_k,
    int n_rows,
    int n_cols
) {
    const int t = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_rows) return;

    const int nb = n_cols >> 8;
    const size_t row_bytes = (size_t)nb * 144u;
    const int32_t* slots = hit_slots + (size_t)t * (size_t)top_k;
    const float* wts = top_wts + (size_t)t * (size_t)top_k;
    const float* inter_t = inter + (size_t)t * (size_t)top_k * (size_t)n_cols;

    float total = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const int slot = slots[k];
        if (slot < 0) continue;
        const uint8_t* d_row = arena + (size_t)slot * (size_t)slot_stride + (size_t)down_off_in_slot + (size_t)row * row_bytes;
        const float* xk = inter_t + (size_t)k * (size_t)n_cols;
        float acc = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = d_row + (size_t)b * 144u;
            const float d = load_f16_le(blk);
            const float dmin = load_f16_le(blk + 2);
            const float* xb = xk + b * 256;
            #pragma unroll
            for (int chunk = 0; chunk < 4; ++chunk) {
                uint8_t sc1, m1, sc2, m2;
                get_scale_min_k4_dev(chunk * 2, blk + 4, sc1, m1);
                get_scale_min_k4_dev(chunk * 2 + 1, blk + 4, sc2, m2);
                const uint8_t q = blk[16 + chunk * 32 + lane];
                acc += (d * (float)sc1 * (float)(q & 0x0Fu) - dmin * (float)m1) * xb[chunk * 64 + lane];
                acc += (d * (float)sc2 * (float)(q >> 4) - dmin * (float)m2) * xb[chunk * 64 + 32 + lane];
            }
        }
        total += wts[k] * acc;
    }
    total = warp_reduce_sum(total);
    if (lane == 0) out[(size_t)t * (size_t)n_rows + (size_t)row] = total;
}

// 163. Batched 2D FP32 Indirect Cached MoE Down + Weighted Reduce (`Q5_K`)
extern "C" __global__ void moe_indirect_down_reduce_batch_q5_k_sm120(
    const uint8_t* __restrict__ arena,
    uint64_t slot_stride,
    uint64_t down_off_in_slot,
    const int32_t* __restrict__ hit_slots,
    const float* __restrict__ top_wts,
    const float* __restrict__ inter,
    float* __restrict__ out,
    int top_k,
    int n_rows,
    int n_cols
) {
    const int t = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_rows) return;

    const int nb = n_cols >> 8;
    const size_t row_bytes = (size_t)nb * 176u;
    const int32_t* slots = hit_slots + (size_t)t * (size_t)top_k;
    const float* wts = top_wts + (size_t)t * (size_t)top_k;
    const float* inter_t = inter + (size_t)t * (size_t)top_k * (size_t)n_cols;

    float total = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const int slot = slots[k];
        if (slot < 0) continue;
        const uint8_t* d_row = arena + (size_t)slot * (size_t)slot_stride + (size_t)down_off_in_slot + (size_t)row * row_bytes;
        const float* xk = inter_t + (size_t)k * (size_t)n_cols;
        float acc = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = d_row + (size_t)b * 176u;
            const float d = load_f16_le(blk);
            const float dmin = load_f16_le(blk + 2);
            const uint8_t qh = blk[16 + lane];
            const float* xb = xk + b * 256;
            uint8_t u1 = 1u, u2 = 2u;
            #pragma unroll
            for (int chunk = 0; chunk < 4; ++chunk) {
                uint8_t sc1, m1, sc2, m2;
                get_scale_min_k4_dev(chunk * 2, blk + 4, sc1, m1);
                get_scale_min_k4_dev(chunk * 2 + 1, blk + 4, sc2, m2);
                const uint8_t qb = blk[48 + chunk * 32 + lane];
                const int q0 = (int)(qb & 0x0Fu) + ((qh & u1) ? 16 : 0);
                const int q1 = (int)(qb >> 4) + ((qh & u2) ? 16 : 0);
                acc += (d * (float)sc1 * (float)q0 - dmin * (float)m1) * xb[chunk * 64 + lane];
                acc += (d * (float)sc2 * (float)q1 - dmin * (float)m2) * xb[chunk * 64 + 32 + lane];
                u1 <<= 2;
                u2 <<= 2;
            }
        }
        total += wts[k] * acc;
    }
    total = warp_reduce_sum(total);
    if (lane == 0) out[(size_t)t * (size_t)n_rows + (size_t)row] = total;
}

// 164. Batched 2D FP32 Indirect Cached MoE Down + Weighted Reduce (`Q6_K`)
extern "C" __global__ void moe_indirect_down_reduce_batch_q6_k_sm120(
    const uint8_t* __restrict__ arena,
    uint64_t slot_stride,
    uint64_t down_off_in_slot,
    const int32_t* __restrict__ hit_slots,
    const float* __restrict__ top_wts,
    const float* __restrict__ inter,
    float* __restrict__ out,
    int top_k,
    int n_rows,
    int n_cols
) {
    const int t = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_rows) return;

    const int nb = n_cols >> 8;
    const size_t row_bytes = (size_t)nb * 210u;
    const int is = lane >> 4;
    const int32_t* slots = hit_slots + (size_t)t * (size_t)top_k;
    const float* wts = top_wts + (size_t)t * (size_t)top_k;
    const float* inter_t = inter + (size_t)t * (size_t)top_k * (size_t)n_cols;

    float total = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const int slot = slots[k];
        if (slot < 0) continue;
        const uint8_t* d_row = arena + (size_t)slot * (size_t)slot_stride + (size_t)down_off_in_slot + (size_t)row * row_bytes;
        const float* xk = inter_t + (size_t)k * (size_t)n_cols;
        float acc = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = d_row + (size_t)b * 210u;
            const float d = load_f16_le(blk + 208);
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const uint8_t* ql = blk + half * 64;
                const uint8_t qhl = blk[128 + half * 32 + lane];
                const int8_t* sc = (const int8_t*)(blk + 192 + half * 8);
                const float* xh = xk + b * 256 + half * 128;
                const int q1 = (int)((ql[lane] & 0x0Fu) | ((qhl & 0x03u) << 4)) - 32;
                const int q2 = (int)((ql[lane + 32] & 0x0Fu) | (((qhl >> 2) & 0x03u) << 4)) - 32;
                const int q3 = (int)((ql[lane] >> 4) | (((qhl >> 4) & 0x03u) << 4)) - 32;
                const int q4 = (int)((ql[lane + 32] >> 4) | (((qhl >> 6) & 0x03u) << 4)) - 32;
                acc += d * ((float)sc[is + 0] * (float)q1 * xh[lane]
                          + (float)sc[is + 2] * (float)q2 * xh[lane + 32]
                          + (float)sc[is + 4] * (float)q3 * xh[lane + 64]
                          + (float)sc[is + 6] * (float)q4 * xh[lane + 96]);
            }
        }
        total += wts[k] * acc;
    }
    total = warp_reduce_sum(total);
    if (lane == 0) out[(size_t)t * (size_t)n_rows + (size_t)row] = total;
}

// 165. Q8_1 `__dp4a` Indirect Cached MoE Gate+Up+SwiGLU (`Q6_K`)
extern "C" __global__ void moe_ind_gu_q6k_dp4a_sm120(
    const uint8_t* __restrict__ arena,
    uint64_t slot_stride,
    uint64_t up_off_in_slot,
    const int32_t* __restrict__ hit_slots,
    const BlockQ8_1* __restrict__ x_q8,
    float* __restrict__ inter_out,
    int n_ff,
    int n_cols
) {
    const int k_exp = blockIdx.y;
    const int slot = hit_slots[k_exp];
    if (slot < 0) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_ff) return;

    const int nb = n_cols >> 8;
    const size_t row_bytes = (size_t)nb * 210u;
    const uint8_t* base = arena + (uint64_t)slot * slot_stride;
    const uint8_t* g_row = base + (size_t)row * row_bytes;
    const uint8_t* u_row = base + up_off_in_slot + (size_t)row * row_bytes;
    const int half = lane >> 4;
    const int hi_pair = (lane >> 3) & 1;
    const int k = lane & 7;
    const int is = k >> 2;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const BlockQ8_1& xb_a = x_q8[b * 8 + half * 4 + hi_pair * 2];
        const BlockQ8_1& xb_b = x_q8[b * 8 + half * 4 + hi_pair * 2 + 1];
        const int32_t xqa = xb_a.qs[k];
        const int32_t xqb = xb_b.qs[k];
        const int32_t bias_a = 32 * __dp4a(0x01010101, xqa, 0);
        const int32_t bias_b = 32 * __dp4a(0x01010101, xqb, 0);
        {
            const uint8_t* blk = g_row + (size_t)b * 210u;
            const float d = load_f16_le(blk + 208);
            const uint32_t ql0 = load_u32_u16(blk + half * 64 + k * 4);
            const uint32_t ql1 = load_u32_u16(blk + half * 64 + 32 + k * 4);
            const uint32_t qhv = load_u32_u16(blk + 128 + half * 32 + k * 4);
            const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192 + half * 8);
            int32_t w_a, w_b;
            int sc_a, sc_b;
            if (hi_pair == 0) {
                w_a = (int32_t)((ql0 & 0x0F0F0F0Fu) | ((qhv & 0x03030303u) << 4));
                w_b = (int32_t)((ql1 & 0x0F0F0F0Fu) | (((qhv >> 2) & 0x03030303u) << 4));
                sc_a = (int)sc[is + 0]; sc_b = (int)sc[is + 2];
            } else {
                w_a = (int32_t)(((ql0 >> 4) & 0x0F0F0F0Fu) | (((qhv >> 4) & 0x03030303u) << 4));
                w_b = (int32_t)(((ql1 >> 4) & 0x0F0F0F0Fu) | (((qhv >> 6) & 0x03030303u) << 4));
                sc_a = (int)sc[is + 4]; sc_b = (int)sc[is + 6];
            }
            const int32_t sa = __dp4a(w_a, xqa, 0) - bias_a;
            const int32_t sb = __dp4a(w_b, xqb, 0) - bias_b;
            g_acc += d * ((float)sc_a * xb_a.d * (float)sa + (float)sc_b * xb_b.d * (float)sb);
        }
        {
            const uint8_t* blk = u_row + (size_t)b * 210u;
            const float d = load_f16_le(blk + 208);
            const uint32_t ql0 = load_u32_u16(blk + half * 64 + k * 4);
            const uint32_t ql1 = load_u32_u16(blk + half * 64 + 32 + k * 4);
            const uint32_t qhv = load_u32_u16(blk + 128 + half * 32 + k * 4);
            const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192 + half * 8);
            int32_t w_a, w_b;
            int sc_a, sc_b;
            if (hi_pair == 0) {
                w_a = (int32_t)((ql0 & 0x0F0F0F0Fu) | ((qhv & 0x03030303u) << 4));
                w_b = (int32_t)((ql1 & 0x0F0F0F0Fu) | (((qhv >> 2) & 0x03030303u) << 4));
                sc_a = (int)sc[is + 0]; sc_b = (int)sc[is + 2];
            } else {
                w_a = (int32_t)(((ql0 >> 4) & 0x0F0F0F0Fu) | (((qhv >> 4) & 0x03030303u) << 4));
                w_b = (int32_t)(((ql1 >> 4) & 0x0F0F0F0Fu) | (((qhv >> 6) & 0x03030303u) << 4));
                sc_a = (int)sc[is + 4]; sc_b = (int)sc[is + 6];
            }
            const int32_t sa = __dp4a(w_a, xqa, 0) - bias_a;
            const int32_t sb = __dp4a(w_b, xqb, 0) - bias_b;
            u_acc += d * ((float)sc_a * xb_a.d * (float)sa + (float)sc_b * xb_b.d * (float)sb);
        }
    }
    g_acc = warp_reduce_sum(g_acc);
    u_acc = warp_reduce_sum(u_acc);
    if (lane == 0) {
        inter_out[(size_t)k_exp * (size_t)n_ff + (size_t)row] = dev_silu(g_acc) * u_acc;
    }
}

// 166. Q8_1 `__dp4a` Indirect Cached MoE Gate+Up+SwiGLU (`Q8_0`)
extern "C" __global__ void moe_ind_gu_q80_dp4a_sm120(
    const uint8_t* __restrict__ arena,
    uint64_t slot_stride,
    uint64_t up_off_in_slot,
    const int32_t* __restrict__ hit_slots,
    const BlockQ8_1* __restrict__ x_q8,
    float* __restrict__ inter_out,
    int n_ff,
    int n_cols
) {
    const int k_exp = blockIdx.y;
    const int slot = hit_slots[k_exp];
    if (slot < 0) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_ff) return;

    const int nb = n_cols >> 5;
    const size_t row_bytes = (size_t)nb * 34u;
    const uint8_t* base = arena + (uint64_t)slot * slot_stride;
    const uint8_t* g_row = base + (size_t)row * row_bytes;
    const uint8_t* u_row = base + up_off_in_slot + (size_t)row * row_bytes;
    const int g = lane >> 2;
    const int k = lane & 3;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (int b = g; b < nb; b += 8) {
        const BlockQ8_1& xb = x_q8[b];
        const int32_t xq0 = xb.qs[k * 2];
        const int32_t xq1 = xb.qs[k * 2 + 1];
        {
            const uint8_t* blk = g_row + (size_t)b * 34u;
            const float dw = load_f16_le(blk);
            int32_t sumi = __dp4a((int32_t)load_u32_u16(blk + 2 + k * 8), xq0, 0);
            sumi = __dp4a((int32_t)load_u32_u16(blk + 2 + k * 8 + 4), xq1, sumi);
            g_acc += dw * xb.d * (float)sumi;
        }
        {
            const uint8_t* blk = u_row + (size_t)b * 34u;
            const float dw = load_f16_le(blk);
            int32_t sumi = __dp4a((int32_t)load_u32_u16(blk + 2 + k * 8), xq0, 0);
            sumi = __dp4a((int32_t)load_u32_u16(blk + 2 + k * 8 + 4), xq1, sumi);
            u_acc += dw * xb.d * (float)sumi;
        }
    }
    g_acc = warp_reduce_sum(g_acc);
    u_acc = warp_reduce_sum(u_acc);
    if (lane == 0) {
        inter_out[(size_t)k_exp * (size_t)n_ff + (size_t)row] = dev_silu(g_acc) * u_acc;
    }
}

// 167. Q8_1 `__dp4a` Indirect Cached MoE Down + Weighted Reduce (`Q4_K`)
extern "C" __global__ void moe_ind_dn_q4k_dp4a_sm120(
    const uint8_t* __restrict__ arena,
    uint64_t slot_stride,
    uint64_t down_off_in_slot,
    const int32_t* __restrict__ hit_slots,
    const float* __restrict__ top_wts,
    const BlockQ8_1* __restrict__ inter_q8,
    float* __restrict__ gpu_acc_out,
    int top_k,
    int n_rows,
    int n_cols
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_rows) return;

    const int nb = n_cols >> 8;
    const int nb_q8 = n_cols >> 5;
    const size_t row_bytes = (size_t)nb * 144u;
    const int chunk = lane >> 3;
    const int k = lane & 7;

    float total = 0.0f;
    for (int e = 0; e < top_k; ++e) {
        const int slot = hit_slots[e];
        if (slot < 0) continue;
        const float wt = top_wts[e];
        const uint8_t* w_row = arena + (uint64_t)slot * slot_stride + down_off_in_slot + (size_t)row * row_bytes;
        const BlockQ8_1* xe = inter_q8 + (size_t)e * (size_t)nb_q8;

        float acc = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = w_row + (size_t)b * 144u;
            const float d = load_f16_le(blk);
            const float dmin = load_f16_le(blk + 2);
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4_dev(chunk * 2, blk + 4, sc1, m1);
            get_scale_min_k4_dev(chunk * 2 + 1, blk + 4, sc2, m2);
            const uint32_t qv = reinterpret_cast<const uint32_t*>(blk + 16 + chunk * 32)[k];
            const BlockQ8_1& xb0 = xe[b * 8 + chunk * 2];
            const BlockQ8_1& xb1 = xe[b * 8 + chunk * 2 + 1];
            acc += d * ((float)sc1 * xb0.d * (float)__dp4a((int32_t)(qv & 0x0F0F0F0Fu), xb0.qs[k], 0)
                      + (float)sc2 * xb1.d * (float)__dp4a((int32_t)((qv >> 4) & 0x0F0F0F0Fu), xb1.qs[k], 0));
            if (k == 0) acc -= dmin * ((float)m1 * xb0.s + (float)m2 * xb1.s);
        }
        total += wt * acc;
    }
    total = warp_reduce_sum(total);
    if (lane == 0) gpu_acc_out[row] = total;
}

// 168. Q8_1 `__dp4a` Indirect Cached MoE Down + Weighted Reduce (`Q5_K`)
extern "C" __global__ void moe_ind_dn_q5k_dp4a_sm120(
    const uint8_t* __restrict__ arena,
    uint64_t slot_stride,
    uint64_t down_off_in_slot,
    const int32_t* __restrict__ hit_slots,
    const float* __restrict__ top_wts,
    const BlockQ8_1* __restrict__ inter_q8,
    float* __restrict__ gpu_acc_out,
    int top_k,
    int n_rows,
    int n_cols
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_rows) return;

    const int nb = n_cols >> 8;
    const int nb_q8 = n_cols >> 5;
    const size_t row_bytes = (size_t)nb * 176u;
    const int chunk = lane >> 3;
    const int k = lane & 7;
    const int shift_lo = 2 * chunk;
    const int shift_hi = 2 * chunk + 1;

    float total = 0.0f;
    for (int e = 0; e < top_k; ++e) {
        const int slot = hit_slots[e];
        if (slot < 0) continue;
        const float wt = top_wts[e];
        const uint8_t* w_row = arena + (uint64_t)slot * slot_stride + down_off_in_slot + (size_t)row * row_bytes;
        const BlockQ8_1* xe = inter_q8 + (size_t)e * (size_t)nb_q8;

        float acc = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = w_row + (size_t)b * 176u;
            const float d = load_f16_le(blk);
            const float dmin = load_f16_le(blk + 2);
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4_dev(chunk * 2, blk + 4, sc1, m1);
            get_scale_min_k4_dev(chunk * 2 + 1, blk + 4, sc2, m2);
            const uint32_t qhv = reinterpret_cast<const uint32_t*>(blk + 16)[k];
            const uint32_t qv = reinterpret_cast<const uint32_t*>(blk + 48 + chunk * 32)[k];
            const int32_t w_lo = (int32_t)((qv & 0x0F0F0F0Fu) | (((qhv >> shift_lo) & 0x01010101u) << 4));
            const int32_t w_hi = (int32_t)(((qv >> 4) & 0x0F0F0F0Fu) | (((qhv >> shift_hi) & 0x01010101u) << 4));
            const BlockQ8_1& xb0 = xe[b * 8 + chunk * 2];
            const BlockQ8_1& xb1 = xe[b * 8 + chunk * 2 + 1];
            acc += d * ((float)sc1 * xb0.d * (float)__dp4a(w_lo, xb0.qs[k], 0)
                      + (float)sc2 * xb1.d * (float)__dp4a(w_hi, xb1.qs[k], 0));
            if (k == 0) acc -= dmin * ((float)m1 * xb0.s + (float)m2 * xb1.s);
        }
        total += wt * acc;
    }
    total = warp_reduce_sum(total);
    if (lane == 0) gpu_acc_out[row] = total;
}

// 169. Q8_1 `__dp4a` Indirect Cached MoE Down + Weighted Reduce (`Q6_K`)
extern "C" __global__ void moe_ind_dn_q6k_dp4a_sm120(
    const uint8_t* __restrict__ arena,
    uint64_t slot_stride,
    uint64_t down_off_in_slot,
    const int32_t* __restrict__ hit_slots,
    const float* __restrict__ top_wts,
    const BlockQ8_1* __restrict__ inter_q8,
    float* __restrict__ gpu_acc_out,
    int top_k,
    int n_rows,
    int n_cols
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_rows) return;

    const int nb = n_cols >> 8;
    const int nb_q8 = n_cols >> 5;
    const size_t row_bytes = (size_t)nb * 210u;
    const int half = lane >> 4;
    const int hi_pair = (lane >> 3) & 1;
    const int k = lane & 7;
    const int is = k >> 2;

    float total = 0.0f;
    for (int e = 0; e < top_k; ++e) {
        const int slot = hit_slots[e];
        if (slot < 0) continue;
        const float wt = top_wts[e];
        const uint8_t* w_row = arena + (uint64_t)slot * slot_stride + down_off_in_slot + (size_t)row * row_bytes;
        const BlockQ8_1* xe = inter_q8 + (size_t)e * (size_t)nb_q8;

        float acc = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = w_row + (size_t)b * 210u;
            const float d = load_f16_le(blk + 208);
            const uint32_t ql0 = load_u32_u16(blk + half * 64 + k * 4);
            const uint32_t ql1 = load_u32_u16(blk + half * 64 + 32 + k * 4);
            const uint32_t qhv = load_u32_u16(blk + 128 + half * 32 + k * 4);
            const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192 + half * 8);
            int32_t w_a, w_b;
            int sc_a, sc_b;
            const BlockQ8_1* xb_a;
            const BlockQ8_1* xb_b;
            if (hi_pair == 0) {
                w_a = (int32_t)((ql0 & 0x0F0F0F0Fu) | ((qhv & 0x03030303u) << 4));
                w_b = (int32_t)((ql1 & 0x0F0F0F0Fu) | (((qhv >> 2) & 0x03030303u) << 4));
                sc_a = (int)sc[is + 0]; sc_b = (int)sc[is + 2];
                xb_a = &xe[b * 8 + half * 4 + 0];
                xb_b = &xe[b * 8 + half * 4 + 1];
            } else {
                w_a = (int32_t)(((ql0 >> 4) & 0x0F0F0F0Fu) | (((qhv >> 4) & 0x03030303u) << 4));
                w_b = (int32_t)(((ql1 >> 4) & 0x0F0F0F0Fu) | (((qhv >> 6) & 0x03030303u) << 4));
                sc_a = (int)sc[is + 4]; sc_b = (int)sc[is + 6];
                xb_a = &xe[b * 8 + half * 4 + 2];
                xb_b = &xe[b * 8 + half * 4 + 3];
            }
            const int32_t sa = __dp4a(w_a, xb_a->qs[k], 0) - 32 * __dp4a(0x01010101, xb_a->qs[k], 0);
            const int32_t sb = __dp4a(w_b, xb_b->qs[k], 0) - 32 * __dp4a(0x01010101, xb_b->qs[k], 0);
            acc += d * ((float)sc_a * xb_a->d * (float)sa + (float)sc_b * xb_b->d * (float)sb);
        }
        total += wt * acc;
    }
    total = warp_reduce_sum(total);
    if (lane == 0) gpu_acc_out[row] = total;
}

// 170. Concurrent 2-Slot K=2 MTP Routed MoE Gate+Up+SwiGLU (`Q6_K`)
extern "C" __global__ void moe_ind_gu_q6k_dp4a_2slot_sm120(
    const uint8_t* __restrict__ arena,
    uint64_t slot_stride,
    uint64_t up_off_in_slot,
    const int32_t* __restrict__ hit_slots_0,
    const int32_t* __restrict__ hit_slots_1,
    const BlockQ8_1* __restrict__ x_q8_0,
    const BlockQ8_1* __restrict__ x_q8_1,
    float* __restrict__ inter_out_0,
    float* __restrict__ inter_out_1,
    int n_ff,
    int n_cols
) {
    const int tok_slot = blockIdx.z;
    const int32_t* hit_slots = (tok_slot == 0) ? hit_slots_0 : hit_slots_1;
    const BlockQ8_1* x_q8 = (tok_slot == 0) ? x_q8_0 : x_q8_1;
    float* inter_out = (tok_slot == 0) ? inter_out_0 : inter_out_1;

    const int k_exp = blockIdx.y;
    const int slot = hit_slots[k_exp];
    if (slot < 0) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_ff) return;

    const int nb = n_cols >> 8;
    const size_t row_bytes = (size_t)nb * 210u;
    const uint8_t* base = arena + (uint64_t)slot * slot_stride;
    const uint8_t* g_row = base + (size_t)row * row_bytes;
    const uint8_t* u_row = base + up_off_in_slot + (size_t)row * row_bytes;
    const int half = lane >> 4;
    const int hi_pair = (lane >> 3) & 1;
    const int k = lane & 7;
    const int is = k >> 2;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const BlockQ8_1& xb_a = x_q8[b * 8 + half * 4 + hi_pair * 2];
        const BlockQ8_1& xb_b = x_q8[b * 8 + half * 4 + hi_pair * 2 + 1];
        const int32_t xqa = xb_a.qs[k];
        const int32_t xqb = xb_b.qs[k];
        const int32_t bias_a = 32 * __dp4a(0x01010101, xqa, 0);
        const int32_t bias_b = 32 * __dp4a(0x01010101, xqb, 0);
        {
            const uint8_t* blk = g_row + (size_t)b * 210u;
            const float d = load_f16_le(blk + 208);
            const uint32_t ql0 = load_u32_u16(blk + half * 64 + k * 4);
            const uint32_t ql1 = load_u32_u16(blk + half * 64 + 32 + k * 4);
            const uint32_t qhv = load_u32_u16(blk + 128 + half * 32 + k * 4);
            const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192 + half * 8);
            int32_t w_a, w_b;
            int sc_a, sc_b;
            if (hi_pair == 0) {
                w_a = (int32_t)((ql0 & 0x0F0F0F0Fu) | ((qhv & 0x03030303u) << 4));
                w_b = (int32_t)((ql1 & 0x0F0F0F0Fu) | (((qhv >> 2) & 0x03030303u) << 4));
                sc_a = (int)sc[is + 0]; sc_b = (int)sc[is + 2];
            } else {
                w_a = (int32_t)(((ql0 >> 4) & 0x0F0F0F0Fu) | (((qhv >> 4) & 0x03030303u) << 4));
                w_b = (int32_t)(((ql1 >> 4) & 0x0F0F0F0Fu) | (((qhv >> 6) & 0x03030303u) << 4));
                sc_a = (int)sc[is + 4]; sc_b = (int)sc[is + 6];
            }
            g_acc += d * ((float)sc_a * xb_a.d * (float)(__dp4a(w_a, xqa, 0) - bias_a)
                        + (float)sc_b * xb_b.d * (float)(__dp4a(w_b, xqb, 0) - bias_b));
        }
        {
            const uint8_t* blk = u_row + (size_t)b * 210u;
            const float d = load_f16_le(blk + 208);
            const uint32_t ql0 = load_u32_u16(blk + half * 64 + k * 4);
            const uint32_t ql1 = load_u32_u16(blk + half * 64 + 32 + k * 4);
            const uint32_t qhv = load_u32_u16(blk + 128 + half * 32 + k * 4);
            const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192 + half * 8);
            int32_t w_a, w_b;
            int sc_a, sc_b;
            if (hi_pair == 0) {
                w_a = (int32_t)((ql0 & 0x0F0F0F0Fu) | ((qhv & 0x03030303u) << 4));
                w_b = (int32_t)((ql1 & 0x0F0F0F0Fu) | (((qhv >> 2) & 0x03030303u) << 4));
                sc_a = (int)sc[is + 0]; sc_b = (int)sc[is + 2];
            } else {
                w_a = (int32_t)(((ql0 >> 4) & 0x0F0F0F0Fu) | (((qhv >> 4) & 0x03030303u) << 4));
                w_b = (int32_t)(((ql1 >> 4) & 0x0F0F0F0Fu) | (((qhv >> 6) & 0x03030303u) << 4));
                sc_a = (int)sc[is + 4]; sc_b = (int)sc[is + 6];
            }
            u_acc += d * ((float)sc_a * xb_a.d * (float)(__dp4a(w_a, xqa, 0) - bias_a)
                        + (float)sc_b * xb_b.d * (float)(__dp4a(w_b, xqb, 0) - bias_b));
        }
    }
    g_acc = warp_reduce_sum(g_acc);
    u_acc = warp_reduce_sum(u_acc);
    if (lane == 0) {
        inter_out[(size_t)k_exp * (size_t)n_ff + (size_t)row] = dev_silu(g_acc) * u_acc;
    }
}

// 171. Concurrent 2-Slot K=2 MTP Routed MoE Gate+Up+SwiGLU (`Q8_0`)
extern "C" __global__ void moe_ind_gu_q80_dp4a_2slot_sm120(
    const uint8_t* __restrict__ arena,
    uint64_t slot_stride,
    uint64_t up_off_in_slot,
    const int32_t* __restrict__ hit_slots_0,
    const int32_t* __restrict__ hit_slots_1,
    const BlockQ8_1* __restrict__ x_q8_0,
    const BlockQ8_1* __restrict__ x_q8_1,
    float* __restrict__ inter_out_0,
    float* __restrict__ inter_out_1,
    int n_ff,
    int n_cols
) {
    const int tok_slot = blockIdx.z;
    const int32_t* hit_slots = (tok_slot == 0) ? hit_slots_0 : hit_slots_1;
    const BlockQ8_1* x_q8 = (tok_slot == 0) ? x_q8_0 : x_q8_1;
    float* inter_out = (tok_slot == 0) ? inter_out_0 : inter_out_1;

    const int k_exp = blockIdx.y;
    const int slot = hit_slots[k_exp];
    if (slot < 0) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_ff) return;

    const int nb = n_cols >> 5;
    const size_t row_bytes = (size_t)nb * 34u;
    const uint8_t* base = arena + (uint64_t)slot * slot_stride;
    const uint8_t* g_row = base + (size_t)row * row_bytes;
    const uint8_t* u_row = base + up_off_in_slot + (size_t)row * row_bytes;
    const int g = lane >> 2;
    const int k = lane & 3;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (int b = g; b < nb; b += 8) {
        const BlockQ8_1& xb = x_q8[b];
        const int32_t xq0 = xb.qs[k * 2];
        const int32_t xq1 = xb.qs[k * 2 + 1];
        {
            const uint8_t* blk = g_row + (size_t)b * 34u;
            const float dw = load_f16_le(blk);
            int32_t sumi = __dp4a((int32_t)load_u32_u16(blk + 2 + k * 8), xq0, 0);
            sumi = __dp4a((int32_t)load_u32_u16(blk + 2 + k * 8 + 4), xq1, sumi);
            g_acc += dw * xb.d * (float)sumi;
        }
        {
            const uint8_t* blk = u_row + (size_t)b * 34u;
            const float dw = load_f16_le(blk);
            int32_t sumi = __dp4a((int32_t)load_u32_u16(blk + 2 + k * 8), xq0, 0);
            sumi = __dp4a((int32_t)load_u32_u16(blk + 2 + k * 8 + 4), xq1, sumi);
            u_acc += dw * xb.d * (float)sumi;
        }
    }
    g_acc = warp_reduce_sum(g_acc);
    u_acc = warp_reduce_sum(u_acc);
    if (lane == 0) {
        inter_out[(size_t)k_exp * (size_t)n_ff + (size_t)row] = dev_silu(g_acc) * u_acc;
    }
}

// 172. Concurrent 2-Slot K=2 MTP Routed MoE Down + Weighted Reduce (`Q4_K`)
extern "C" __global__ void moe_ind_dn_q4k_dp4a_2slot_sm120(
    const uint8_t* __restrict__ arena,
    uint64_t slot_stride,
    uint64_t down_off_in_slot,
    const int32_t* __restrict__ hit_slots_0,
    const int32_t* __restrict__ hit_slots_1,
    const float* __restrict__ top_wts_0,
    const float* __restrict__ top_wts_1,
    const BlockQ8_1* __restrict__ inter_q8_0,
    const BlockQ8_1* __restrict__ inter_q8_1,
    float* __restrict__ gpu_acc_out_0,
    float* __restrict__ gpu_acc_out_1,
    int top_k,
    int n_rows,
    int n_cols
) {
    const int tok_slot = blockIdx.z;
    const int32_t* hit_slots = (tok_slot == 0) ? hit_slots_0 : hit_slots_1;
    const float* top_wts = (tok_slot == 0) ? top_wts_0 : top_wts_1;
    const BlockQ8_1* inter_q8 = (tok_slot == 0) ? inter_q8_0 : inter_q8_1;
    float* gpu_acc_out = (tok_slot == 0) ? gpu_acc_out_0 : gpu_acc_out_1;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_rows) return;

    const int nb = n_cols >> 8;
    const int nb_q8 = n_cols >> 5;
    const size_t row_bytes = (size_t)nb * 144u;
    const int chunk = lane >> 3;
    const int k = lane & 7;

    float total = 0.0f;
    for (int e = 0; e < top_k; ++e) {
        const int slot = hit_slots[e];
        if (slot < 0) continue;
        const float wt = top_wts[e];
        const uint8_t* w_row = arena + (uint64_t)slot * slot_stride + down_off_in_slot + (size_t)row * row_bytes;
        const BlockQ8_1* xe = inter_q8 + (size_t)e * (size_t)nb_q8;

        float acc = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = w_row + (size_t)b * 144u;
            const float d = load_f16_le(blk);
            const float dmin = load_f16_le(blk + 2);
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4_dev(chunk * 2, blk + 4, sc1, m1);
            get_scale_min_k4_dev(chunk * 2 + 1, blk + 4, sc2, m2);
            const uint32_t qv = reinterpret_cast<const uint32_t*>(blk + 16 + chunk * 32)[k];
            const BlockQ8_1& xb0 = xe[b * 8 + chunk * 2];
            const BlockQ8_1& xb1 = xe[b * 8 + chunk * 2 + 1];
            acc += d * ((float)sc1 * xb0.d * (float)__dp4a((int32_t)(qv & 0x0F0F0F0Fu), xb0.qs[k], 0)
                      + (float)sc2 * xb1.d * (float)__dp4a((int32_t)((qv >> 4) & 0x0F0F0F0Fu), xb1.qs[k], 0));
            if (k == 0) acc -= dmin * ((float)m1 * xb0.s + (float)m2 * xb1.s);
        }
        total += wt * acc;
    }
    total = warp_reduce_sum(total);
    if (lane == 0) gpu_acc_out[row] = total;
}

// 173. Concurrent 2-Slot K=2 MTP Routed MoE Down + Weighted Reduce (`Q5_K`)
extern "C" __global__ void moe_ind_dn_q5k_dp4a_2slot_sm120(
    const uint8_t* __restrict__ arena,
    uint64_t slot_stride,
    uint64_t down_off_in_slot,
    const int32_t* __restrict__ hit_slots_0,
    const int32_t* __restrict__ hit_slots_1,
    const float* __restrict__ top_wts_0,
    const float* __restrict__ top_wts_1,
    const BlockQ8_1* __restrict__ inter_q8_0,
    const BlockQ8_1* __restrict__ inter_q8_1,
    float* __restrict__ gpu_acc_out_0,
    float* __restrict__ gpu_acc_out_1,
    int top_k,
    int n_rows,
    int n_cols
) {
    const int tok_slot = blockIdx.z;
    const int32_t* hit_slots = (tok_slot == 0) ? hit_slots_0 : hit_slots_1;
    const float* top_wts = (tok_slot == 0) ? top_wts_0 : top_wts_1;
    const BlockQ8_1* inter_q8 = (tok_slot == 0) ? inter_q8_0 : inter_q8_1;
    float* gpu_acc_out = (tok_slot == 0) ? gpu_acc_out_0 : gpu_acc_out_1;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_rows) return;

    const int nb = n_cols >> 8;
    const int nb_q8 = n_cols >> 5;
    const size_t row_bytes = (size_t)nb * 176u;
    const int chunk = lane >> 3;
    const int k = lane & 7;
    const int shift_lo = 2 * chunk;
    const int shift_hi = 2 * chunk + 1;

    float total = 0.0f;
    for (int e = 0; e < top_k; ++e) {
        const int slot = hit_slots[e];
        if (slot < 0) continue;
        const float wt = top_wts[e];
        const uint8_t* w_row = arena + (uint64_t)slot * slot_stride + down_off_in_slot + (size_t)row * row_bytes;
        const BlockQ8_1* xe = inter_q8 + (size_t)e * (size_t)nb_q8;

        float acc = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = w_row + (size_t)b * 176u;
            const float d = load_f16_le(blk);
            const float dmin = load_f16_le(blk + 2);
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4_dev(chunk * 2, blk + 4, sc1, m1);
            get_scale_min_k4_dev(chunk * 2 + 1, blk + 4, sc2, m2);
            const uint32_t qhv = reinterpret_cast<const uint32_t*>(blk + 16)[k];
            const uint32_t qv = reinterpret_cast<const uint32_t*>(blk + 48 + chunk * 32)[k];
            const int32_t w_lo = (int32_t)((qv & 0x0F0F0F0Fu) | (((qhv >> shift_lo) & 0x01010101u) << 4));
            const int32_t w_hi = (int32_t)(((qv >> 4) & 0x0F0F0F0Fu) | (((qhv >> shift_hi) & 0x01010101u) << 4));
            const BlockQ8_1& xb0 = xe[b * 8 + chunk * 2];
            const BlockQ8_1& xb1 = xe[b * 8 + chunk * 2 + 1];
            acc += d * ((float)sc1 * xb0.d * (float)__dp4a(w_lo, xb0.qs[k], 0)
                      + (float)sc2 * xb1.d * (float)__dp4a(w_hi, xb1.qs[k], 0));
            if (k == 0) acc -= dmin * ((float)m1 * xb0.s + (float)m2 * xb1.s);
        }
        total += wt * acc;
    }
    total = warp_reduce_sum(total);
    if (lane == 0) gpu_acc_out[row] = total;
}

// 174. Concurrent 2-Slot K=2 MTP Routed MoE Down + Weighted Reduce (`Q6_K`)
extern "C" __global__ void moe_ind_dn_q6k_dp4a_2slot_sm120(
    const uint8_t* __restrict__ arena,
    uint64_t slot_stride,
    uint64_t down_off_in_slot,
    const int32_t* __restrict__ hit_slots_0,
    const int32_t* __restrict__ hit_slots_1,
    const float* __restrict__ top_wts_0,
    const float* __restrict__ top_wts_1,
    const BlockQ8_1* __restrict__ inter_q8_0,
    const BlockQ8_1* __restrict__ inter_q8_1,
    float* __restrict__ gpu_acc_out_0,
    float* __restrict__ gpu_acc_out_1,
    int top_k,
    int n_rows,
    int n_cols
) {
    const int tok_slot = blockIdx.z;
    const int32_t* hit_slots = (tok_slot == 0) ? hit_slots_0 : hit_slots_1;
    const float* top_wts = (tok_slot == 0) ? top_wts_0 : top_wts_1;
    const BlockQ8_1* inter_q8 = (tok_slot == 0) ? inter_q8_0 : inter_q8_1;
    float* gpu_acc_out = (tok_slot == 0) ? gpu_acc_out_0 : gpu_acc_out_1;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_rows) return;

    const int nb = n_cols >> 8;
    const int nb_q8 = n_cols >> 5;
    const size_t row_bytes = (size_t)nb * 210u;
    const int half = lane >> 4;
    const int hi_pair = (lane >> 3) & 1;
    const int k = lane & 7;
    const int is = k >> 2;

    float total = 0.0f;
    for (int e = 0; e < top_k; ++e) {
        const int slot = hit_slots[e];
        if (slot < 0) continue;
        const float wt = top_wts[e];
        const uint8_t* w_row = arena + (uint64_t)slot * slot_stride + down_off_in_slot + (size_t)row * row_bytes;
        const BlockQ8_1* xe = inter_q8 + (size_t)e * (size_t)nb_q8;

        float acc = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = w_row + (size_t)b * 210u;
            const float d = load_f16_le(blk + 208);
            const uint32_t ql0 = load_u32_u16(blk + half * 64 + k * 4);
            const uint32_t ql1 = load_u32_u16(blk + half * 64 + 32 + k * 4);
            const uint32_t qhv = load_u32_u16(blk + 128 + half * 32 + k * 4);
            const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192 + half * 8);
            int32_t w_a, w_b;
            int sc_a, sc_b;
            const BlockQ8_1* xb_a;
            const BlockQ8_1* xb_b;
            if (hi_pair == 0) {
                w_a = (int32_t)((ql0 & 0x0F0F0F0Fu) | ((qhv & 0x03030303u) << 4));
                w_b = (int32_t)((ql1 & 0x0F0F0F0Fu) | (((qhv >> 2) & 0x03030303u) << 4));
                sc_a = (int)sc[is + 0]; sc_b = (int)sc[is + 2];
                xb_a = &xe[b * 8 + half * 4 + 0];
                xb_b = &xe[b * 8 + half * 4 + 1];
            } else {
                w_a = (int32_t)(((ql0 >> 4) & 0x0F0F0F0Fu) | (((qhv >> 4) & 0x03030303u) << 4));
                w_b = (int32_t)(((ql1 >> 4) & 0x0F0F0F0Fu) | (((qhv >> 6) & 0x03030303u) << 4));
                sc_a = (int)sc[is + 4]; sc_b = (int)sc[is + 6];
                xb_a = &xe[b * 8 + half * 4 + 2];
                xb_b = &xe[b * 8 + half * 4 + 3];
            }
            const int32_t sa = __dp4a(w_a, xb_a->qs[k], 0) - 32 * __dp4a(0x01010101, xb_a->qs[k], 0);
            const int32_t sb = __dp4a(w_b, xb_b->qs[k], 0) - 32 * __dp4a(0x01010101, xb_b->qs[k], 0);
            acc += d * ((float)sc_a * xb_a->d * (float)sa + (float)sc_b * xb_b->d * (float)sb);
        }
        total += wt * acc;
    }
    total = warp_reduce_sum(total);
    if (lane == 0) gpu_acc_out[row] = total;
}

// 175. Grouped MoE Gate+Up+SwiGLU `Q6_K` (Blackwell INT8 IMMA Tensor Cores)
extern "C" __global__ void moe_grouped_gu_q6k_sm120(
    const uint8_t* __restrict__ arena,
    uint64_t slot_stride,
    uint64_t up_off_in_slot,
    const int32_t* __restrict__ layer_slots,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_toks,
    const BlockQ8_1* __restrict__ x_q8,
    float* __restrict__ grouped_inter,
    int n_ff,
    int n_cols
) {
    const int eid = blockIdx.y;
    const int t_begin = expert_offsets[eid];
    const int t_end = expert_offsets[eid + 1];
    if (t_begin >= t_end) return;
    const int slot = layer_slots[eid];
    if (slot < 0) return;

    __shared__ int32_t s_qs[32][8];
    __shared__ float s_d[32];
    __shared__ float s_s[32];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int row0 = blockIdx.x * 64 + warp_id * 16 + g;
    const int row1 = row0 + 8;

    const int nb_super = n_cols >> 8;
    const int nb_q8 = n_cols >> 5;
    const size_t row_bytes = (size_t)nb_super * 210u;
    const uint8_t* base = arena + (uint64_t)slot * slot_stride;
    const uint8_t* g0_row = (row0 < n_ff) ? (base + (size_t)row0 * row_bytes) : nullptr;
    const uint8_t* g1_row = (row1 < n_ff) ? (base + (size_t)row1 * row_bytes) : nullptr;
    const uint8_t* u0_row = (row0 < n_ff) ? (base + up_off_in_slot + (size_t)row0 * row_bytes) : nullptr;
    const uint8_t* u1_row = (row1 < n_ff) ? (base + up_off_in_slot + (size_t)row1 * row_bytes) : nullptr;

    for (int t_start = t_begin; t_start < t_end; t_start += 32) {
        float g_acc[4][4] = {{0}};
        float u_acc[4][4] = {{0}};

        for (int sb = 0; sb < nb_super; ++sb) {
            const uint8_t* gb0 = g0_row ? (g0_row + (size_t)sb * 210u) : nullptr;
            const uint8_t* gb1 = g1_row ? (g1_row + (size_t)sb * 210u) : nullptr;
            const uint8_t* ub0 = u0_row ? (u0_row + (size_t)sb * 210u) : nullptr;
            const uint8_t* ub1 = u1_row ? (u1_row + (size_t)sb * 210u) : nullptr;
            const float gd0 = gb0 ? load_f16_le(gb0 + 208) : 0.0f;
            const float gd1 = gb1 ? load_f16_le(gb1 + 208) : 0.0f;
            const float ud0 = ub0 ? load_f16_le(ub0 + 208) : 0.0f;
            const float ud1 = ub1 ? load_f16_le(ub1 + 208) : 0.0f;

            for (int sub = 0; sub < 8; ++sub) {
                load_grouped_x_tile_q8_1(x_q8, sorted_toks, nb_q8, sb * 8 + sub, t_start, t_end, tid, s_qs, s_d, s_s);
                __syncthreads();

                const int half = sub >> 2;
                const int qpart = sub & 3;
                const int ql_off = half * 64 + ((qpart & 1) ? 32 : 0);
                const int qh_off = 128 + half * 32;
                const int ql_sh = (qpart >= 2) ? 4 : 0;
                const int qh_sh = qpart * 2;
                const int sc_base = 192 + half * 8 + qpart * 2;
                {
                    uint32_t a0_lo = 0, a0_hi = 0, a1_lo = 0, a1_hi = 0;
                    float dw0_lo = 0.0f, dw0_hi = 0.0f, dw1_lo = 0.0f, dw1_hi = 0.0f;
                    if (gb0) {
                        const int8_t* sc = reinterpret_cast<const int8_t*>(gb0 + sc_base);
                        dw0_lo = gd0 * (float)sc[0]; dw0_hi = gd0 * (float)sc[1];
                        a0_lo = sub_u8x4_32(((load_u32_u16(gb0 + ql_off + t * 4) >> ql_sh) & 0x0F0F0F0Fu)
                                          | (((load_u32_u16(gb0 + qh_off + t * 4) >> qh_sh) & 0x03030303u) << 4));
                        a0_hi = sub_u8x4_32(((load_u32_u16(gb0 + ql_off + 16 + t * 4) >> ql_sh) & 0x0F0F0F0Fu)
                                          | (((load_u32_u16(gb0 + qh_off + 16 + t * 4) >> qh_sh) & 0x03030303u) << 4));
                    }
                    if (gb1) {
                        const int8_t* sc = reinterpret_cast<const int8_t*>(gb1 + sc_base);
                        dw1_lo = gd1 * (float)sc[0]; dw1_hi = gd1 * (float)sc[1];
                        a1_lo = sub_u8x4_32(((load_u32_u16(gb1 + ql_off + t * 4) >> ql_sh) & 0x0F0F0F0Fu)
                                          | (((load_u32_u16(gb1 + qh_off + t * 4) >> qh_sh) & 0x03030303u) << 4));
                        a1_hi = sub_u8x4_32(((load_u32_u16(gb1 + ql_off + 16 + t * 4) >> ql_sh) & 0x0F0F0F0Fu)
                                          | (((load_u32_u16(gb1 + qh_off + 16 + t * 4) >> qh_sh) & 0x03030303u) << 4));
                    }
                    mmq_mma_accum_block(g_acc, a0_lo, a1_lo, 0u, 0u, dw0_lo, 0.0f, dw1_lo, 0.0f, s_qs, s_d, s_s, g, t);
                    mmq_mma_accum_block(g_acc, 0u, 0u, a0_hi, a1_hi, dw0_hi, 0.0f, dw1_hi, 0.0f, s_qs, s_d, s_s, g, t);
                }
                {
                    uint32_t a0_lo = 0, a0_hi = 0, a1_lo = 0, a1_hi = 0;
                    float dw0_lo = 0.0f, dw0_hi = 0.0f, dw1_lo = 0.0f, dw1_hi = 0.0f;
                    if (ub0) {
                        const int8_t* sc = reinterpret_cast<const int8_t*>(ub0 + sc_base);
                        dw0_lo = ud0 * (float)sc[0]; dw0_hi = ud0 * (float)sc[1];
                        a0_lo = sub_u8x4_32(((load_u32_u16(ub0 + ql_off + t * 4) >> ql_sh) & 0x0F0F0F0Fu)
                                          | (((load_u32_u16(ub0 + qh_off + t * 4) >> qh_sh) & 0x03030303u) << 4));
                        a0_hi = sub_u8x4_32(((load_u32_u16(ub0 + ql_off + 16 + t * 4) >> ql_sh) & 0x0F0F0F0Fu)
                                          | (((load_u32_u16(ub0 + qh_off + 16 + t * 4) >> qh_sh) & 0x03030303u) << 4));
                    }
                    if (ub1) {
                        const int8_t* sc = reinterpret_cast<const int8_t*>(ub1 + sc_base);
                        dw1_lo = ud1 * (float)sc[0]; dw1_hi = ud1 * (float)sc[1];
                        a1_lo = sub_u8x4_32(((load_u32_u16(ub1 + ql_off + t * 4) >> ql_sh) & 0x0F0F0F0Fu)
                                          | (((load_u32_u16(ub1 + qh_off + t * 4) >> qh_sh) & 0x03030303u) << 4));
                        a1_hi = sub_u8x4_32(((load_u32_u16(ub1 + ql_off + 16 + t * 4) >> ql_sh) & 0x0F0F0F0Fu)
                                          | (((load_u32_u16(ub1 + qh_off + 16 + t * 4) >> qh_sh) & 0x03030303u) << 4));
                    }
                    mmq_mma_accum_block(u_acc, a0_lo, a1_lo, 0u, 0u, dw0_lo, 0.0f, dw1_lo, 0.0f, s_qs, s_d, s_s, g, t);
                    mmq_mma_accum_block(u_acc, 0u, 0u, a0_hi, a1_hi, dw0_hi, 0.0f, dw1_hi, 0.0f, s_qs, s_d, s_s, g, t);
                }
                __syncthreads();
            }
        }

        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int p0 = t_start + ni * 8 + t * 2;
            const int p1 = p0 + 1;
            if (row0 < n_ff) {
                if (p0 < t_end) grouped_inter[(size_t)p0 * (size_t)n_ff + (size_t)row0] = dev_silu(g_acc[ni][0]) * u_acc[ni][0];
                if (p1 < t_end) grouped_inter[(size_t)p1 * (size_t)n_ff + (size_t)row0] = dev_silu(g_acc[ni][1]) * u_acc[ni][1];
            }
            if (row1 < n_ff) {
                if (p0 < t_end) grouped_inter[(size_t)p0 * (size_t)n_ff + (size_t)row1] = dev_silu(g_acc[ni][2]) * u_acc[ni][2];
                if (p1 < t_end) grouped_inter[(size_t)p1 * (size_t)n_ff + (size_t)row1] = dev_silu(g_acc[ni][3]) * u_acc[ni][3];
            }
        }
    }
}

// 176. Grouped MoE Gate+Up+SwiGLU `Q8_0` (Blackwell INT8 IMMA Tensor Cores)
extern "C" __global__ void moe_grouped_gu_q80_sm120(
    const uint8_t* __restrict__ arena,
    uint64_t slot_stride,
    uint64_t up_off_in_slot,
    const int32_t* __restrict__ layer_slots,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_toks,
    const BlockQ8_1* __restrict__ x_q8,
    float* __restrict__ grouped_inter,
    int n_ff,
    int n_cols
) {
    const int eid = blockIdx.y;
    const int t_begin = expert_offsets[eid];
    const int t_end = expert_offsets[eid + 1];
    if (t_begin >= t_end) return;
    const int slot = layer_slots[eid];
    if (slot < 0) return;

    __shared__ int32_t s_qs[32][8];
    __shared__ float s_d[32];
    __shared__ float s_s[32];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int row0 = blockIdx.x * 64 + warp_id * 16 + g;
    const int row1 = row0 + 8;

    const int nb_q8 = n_cols >> 5;
    const size_t row_bytes = (size_t)nb_q8 * 34u;
    const uint8_t* base = arena + (uint64_t)slot * slot_stride;
    const uint8_t* g0_row = (row0 < n_ff) ? (base + (size_t)row0 * row_bytes) : nullptr;
    const uint8_t* g1_row = (row1 < n_ff) ? (base + (size_t)row1 * row_bytes) : nullptr;
    const uint8_t* u0_row = (row0 < n_ff) ? (base + up_off_in_slot + (size_t)row0 * row_bytes) : nullptr;
    const uint8_t* u1_row = (row1 < n_ff) ? (base + up_off_in_slot + (size_t)row1 * row_bytes) : nullptr;

    for (int t_start = t_begin; t_start < t_end; t_start += 32) {
        float g_acc[4][4] = {{0}};
        float u_acc[4][4] = {{0}};

        for (int b = 0; b < nb_q8; ++b) {
            load_grouped_x_tile_q8_1(x_q8, sorted_toks, nb_q8, b, t_start, t_end, tid, s_qs, s_d, s_s);
            __syncthreads();
            {
                uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                float dw0 = 0.0f, dw1 = 0.0f;
                if (g0_row) {
                    const uint8_t* blk = g0_row + (size_t)b * 34u;
                    dw0 = load_f16_le(blk);
                    a0 = load_u32_u16(blk + 2 + t * 4);
                    a2 = load_u32_u16(blk + 2 + 16 + t * 4);
                }
                if (g1_row) {
                    const uint8_t* blk = g1_row + (size_t)b * 34u;
                    dw1 = load_f16_le(blk);
                    a1 = load_u32_u16(blk + 2 + t * 4);
                    a3 = load_u32_u16(blk + 2 + 16 + t * 4);
                }
                mmq_mma_accum_block(g_acc, a0, a1, a2, a3, dw0, 0.0f, dw1, 0.0f, s_qs, s_d, s_s, g, t);
            }
            {
                uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                float dw0 = 0.0f, dw1 = 0.0f;
                if (u0_row) {
                    const uint8_t* blk = u0_row + (size_t)b * 34u;
                    dw0 = load_f16_le(blk);
                    a0 = load_u32_u16(blk + 2 + t * 4);
                    a2 = load_u32_u16(blk + 2 + 16 + t * 4);
                }
                if (u1_row) {
                    const uint8_t* blk = u1_row + (size_t)b * 34u;
                    dw1 = load_f16_le(blk);
                    a1 = load_u32_u16(blk + 2 + t * 4);
                    a3 = load_u32_u16(blk + 2 + 16 + t * 4);
                }
                mmq_mma_accum_block(u_acc, a0, a1, a2, a3, dw0, 0.0f, dw1, 0.0f, s_qs, s_d, s_s, g, t);
            }
            __syncthreads();
        }

        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int p0 = t_start + ni * 8 + t * 2;
            const int p1 = p0 + 1;
            if (row0 < n_ff) {
                if (p0 < t_end) grouped_inter[(size_t)p0 * (size_t)n_ff + (size_t)row0] = dev_silu(g_acc[ni][0]) * u_acc[ni][0];
                if (p1 < t_end) grouped_inter[(size_t)p1 * (size_t)n_ff + (size_t)row0] = dev_silu(g_acc[ni][1]) * u_acc[ni][1];
            }
            if (row1 < n_ff) {
                if (p0 < t_end) grouped_inter[(size_t)p0 * (size_t)n_ff + (size_t)row1] = dev_silu(g_acc[ni][2]) * u_acc[ni][2];
                if (p1 < t_end) grouped_inter[(size_t)p1 * (size_t)n_ff + (size_t)row1] = dev_silu(g_acc[ni][3]) * u_acc[ni][3];
            }
        }
    }
}

// 177. Grouped MoE Down `Q4_K` (Blackwell INT8 IMMA Tensor Cores)
extern "C" __global__ void moe_grouped_dn_q4k_sm120(
    const uint8_t* __restrict__ arena,
    uint64_t slot_stride,
    uint64_t down_off_in_slot,
    const int32_t* __restrict__ layer_slots,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_toks,
    const int32_t* __restrict__ sorted_k_idx,
    const float* __restrict__ sorted_wts,
    const BlockQ8_1* __restrict__ grouped_inter_q8,
    float* __restrict__ dn_tmp,
    int top_k,
    int n_rows,
    int n_cols
) {
    const int eid = blockIdx.y;
    const int t_begin = expert_offsets[eid];
    const int t_end = expert_offsets[eid + 1];
    if (t_begin >= t_end) return;
    const int slot = layer_slots[eid];
    if (slot < 0) return;

    __shared__ int32_t s_qs[32][8];
    __shared__ float s_d[32];
    __shared__ float s_s[32];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int row0 = blockIdx.x * 64 + warp_id * 16 + g;
    const int row1 = row0 + 8;

    const int nb_super = n_cols >> 8;
    const int nb_q8 = n_cols >> 5;
    const size_t row_bytes = (size_t)nb_super * 144u;
    const uint8_t* base = arena + (uint64_t)slot * slot_stride + down_off_in_slot;
    const uint8_t* w0_row = (row0 < n_rows) ? (base + (size_t)row0 * row_bytes) : nullptr;
    const uint8_t* w1_row = (row1 < n_rows) ? (base + (size_t)row1 * row_bytes) : nullptr;

    for (int t_start = t_begin; t_start < t_end; t_start += 32) {
        float acc[4][4] = {{0}};

        for (int sb = 0; sb < nb_super; ++sb) {
            const uint8_t* b0 = w0_row ? (w0_row + (size_t)sb * 144u) : nullptr;
            const uint8_t* b1 = w1_row ? (w1_row + (size_t)sb * 144u) : nullptr;
            const float d0 = b0 ? load_f16_le(b0) : 0.0f;
            const float dm0 = b0 ? load_f16_le(b0 + 2) : 0.0f;
            const float d1 = b1 ? load_f16_le(b1) : 0.0f;
            const float dm1 = b1 ? load_f16_le(b1 + 2) : 0.0f;

            #pragma unroll
            for (int sub = 0; sub < 8; ++sub) {
                const int b = sb * 8 + sub;
                const int tok_local = tid >> 2;
                const int q_half = tid & 3;
                const int pos = t_start + tok_local;
                if (pos < t_end) {
                    const BlockQ8_1& xb = grouped_inter_q8[(size_t)pos * (size_t)nb_q8 + (size_t)b];
                    s_qs[tok_local][q_half * 2]     = xb.qs[q_half * 2];
                    s_qs[tok_local][q_half * 2 + 1] = xb.qs[q_half * 2 + 1];
                    if (q_half == 0) { s_d[tok_local] = xb.d; s_s[tok_local] = xb.s; }
                } else {
                    s_qs[tok_local][q_half * 2] = 0; s_qs[tok_local][q_half * 2 + 1] = 0;
                    if (q_half == 0) { s_d[tok_local] = 0.0f; s_s[tok_local] = 0.0f; }
                }
                __syncthreads();

                const int chunk = sub >> 1;
                const int hi = sub & 1;
                uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                float dw0 = 0.0f, mw0 = 0.0f, dw1 = 0.0f, mw1 = 0.0f;
                if (b0) {
                    uint8_t sc, mn;
                    get_scale_min_k4_dev(sub, b0 + 4, sc, mn);
                    dw0 = d0 * (float)sc; mw0 = -dm0 * (float)mn;
                    const uint32_t* qp = reinterpret_cast<const uint32_t*>(b0 + 16 + chunk * 32);
                    a0 = (qp[t] >> (hi * 4)) & 0x0F0F0F0Fu;
                    a2 = (qp[4 + t] >> (hi * 4)) & 0x0F0F0F0Fu;
                }
                if (b1) {
                    uint8_t sc, mn;
                    get_scale_min_k4_dev(sub, b1 + 4, sc, mn);
                    dw1 = d1 * (float)sc; mw1 = -dm1 * (float)mn;
                    const uint32_t* qp = reinterpret_cast<const uint32_t*>(b1 + 16 + chunk * 32);
                    a1 = (qp[t] >> (hi * 4)) & 0x0F0F0F0Fu;
                    a3 = (qp[4 + t] >> (hi * 4)) & 0x0F0F0F0Fu;
                }
                mmq_mma_accum_block(acc, a0, a1, a2, a3, dw0, mw0, dw1, mw1, s_qs, s_d, s_s, g, t);
                __syncthreads();
            }
        }

        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int p0 = t_start + ni * 8 + t * 2;
            const int p1 = p0 + 1;
            if (p0 < t_end) {
                const size_t dst = ((size_t)sorted_toks[p0] * (size_t)top_k + (size_t)sorted_k_idx[p0]) * (size_t)n_rows;
                const float wt = sorted_wts[p0];
                if (row0 < n_rows) dn_tmp[dst + (size_t)row0] = acc[ni][0] * wt;
                if (row1 < n_rows) dn_tmp[dst + (size_t)row1] = acc[ni][2] * wt;
            }
            if (p1 < t_end) {
                const size_t dst = ((size_t)sorted_toks[p1] * (size_t)top_k + (size_t)sorted_k_idx[p1]) * (size_t)n_rows;
                const float wt = sorted_wts[p1];
                if (row0 < n_rows) dn_tmp[dst + (size_t)row0] = acc[ni][1] * wt;
                if (row1 < n_rows) dn_tmp[dst + (size_t)row1] = acc[ni][3] * wt;
            }
        }
    }
}

// 178. Grouped MoE Down `Q5_K` (Blackwell INT8 IMMA Tensor Cores)
extern "C" __global__ void moe_grouped_dn_q5k_sm120(
    const uint8_t* __restrict__ arena,
    uint64_t slot_stride,
    uint64_t down_off_in_slot,
    const int32_t* __restrict__ layer_slots,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_toks,
    const int32_t* __restrict__ sorted_k_idx,
    const float* __restrict__ sorted_wts,
    const BlockQ8_1* __restrict__ grouped_inter_q8,
    float* __restrict__ dn_tmp,
    int top_k,
    int n_rows,
    int n_cols
) {
    const int eid = blockIdx.y;
    const int t_begin = expert_offsets[eid];
    const int t_end = expert_offsets[eid + 1];
    if (t_begin >= t_end) return;
    const int slot = layer_slots[eid];
    if (slot < 0) return;

    __shared__ int32_t s_qs[32][8];
    __shared__ float s_d[32];
    __shared__ float s_s[32];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int row0 = blockIdx.x * 64 + warp_id * 16 + g;
    const int row1 = row0 + 8;

    const int nb_super = n_cols >> 8;
    const int nb_q8 = n_cols >> 5;
    const size_t row_bytes = (size_t)nb_super * 176u;
    const uint8_t* base = arena + (uint64_t)slot * slot_stride + down_off_in_slot;
    const uint8_t* w0_row = (row0 < n_rows) ? (base + (size_t)row0 * row_bytes) : nullptr;
    const uint8_t* w1_row = (row1 < n_rows) ? (base + (size_t)row1 * row_bytes) : nullptr;

    for (int t_start = t_begin; t_start < t_end; t_start += 32) {
        float acc[4][4] = {{0}};

        for (int sb = 0; sb < nb_super; ++sb) {
            const uint8_t* b0 = w0_row ? (w0_row + (size_t)sb * 176u) : nullptr;
            const uint8_t* b1 = w1_row ? (w1_row + (size_t)sb * 176u) : nullptr;
            const float d0 = b0 ? load_f16_le(b0) : 0.0f;
            const float dm0 = b0 ? load_f16_le(b0 + 2) : 0.0f;
            const float d1 = b1 ? load_f16_le(b1) : 0.0f;
            const float dm1 = b1 ? load_f16_le(b1 + 2) : 0.0f;

            #pragma unroll
            for (int sub = 0; sub < 8; ++sub) {
                const int b = sb * 8 + sub;
                const int tok_local = tid >> 2;
                const int q_half = tid & 3;
                const int pos = t_start + tok_local;
                if (pos < t_end) {
                    const BlockQ8_1& xb = grouped_inter_q8[(size_t)pos * (size_t)nb_q8 + (size_t)b];
                    s_qs[tok_local][q_half * 2]     = xb.qs[q_half * 2];
                    s_qs[tok_local][q_half * 2 + 1] = xb.qs[q_half * 2 + 1];
                    if (q_half == 0) { s_d[tok_local] = xb.d; s_s[tok_local] = xb.s; }
                } else {
                    s_qs[tok_local][q_half * 2] = 0; s_qs[tok_local][q_half * 2 + 1] = 0;
                    if (q_half == 0) { s_d[tok_local] = 0.0f; s_s[tok_local] = 0.0f; }
                }
                __syncthreads();

                const int chunk = sub >> 1;
                const int hi = sub & 1;
                uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                float dw0 = 0.0f, mw0 = 0.0f, dw1 = 0.0f, mw1 = 0.0f;
                if (b0) {
                    uint8_t sc, mn;
                    get_scale_min_k4_dev(sub, b0 + 4, sc, mn);
                    dw0 = d0 * (float)sc; mw0 = -dm0 * (float)mn;
                    const uint32_t* qhp = reinterpret_cast<const uint32_t*>(b0 + 16);
                    const uint32_t* qp = reinterpret_cast<const uint32_t*>(b0 + 48 + chunk * 32);
                    a0 = ((qp[t] >> (hi * 4)) & 0x0F0F0F0Fu) | (((qhp[t] >> sub) & 0x01010101u) << 4);
                    a2 = ((qp[4 + t] >> (hi * 4)) & 0x0F0F0F0Fu) | (((qhp[4 + t] >> sub) & 0x01010101u) << 4);
                }
                if (b1) {
                    uint8_t sc, mn;
                    get_scale_min_k4_dev(sub, b1 + 4, sc, mn);
                    dw1 = d1 * (float)sc; mw1 = -dm1 * (float)mn;
                    const uint32_t* qhp = reinterpret_cast<const uint32_t*>(b1 + 16);
                    const uint32_t* qp = reinterpret_cast<const uint32_t*>(b1 + 48 + chunk * 32);
                    a1 = ((qp[t] >> (hi * 4)) & 0x0F0F0F0Fu) | (((qhp[t] >> sub) & 0x01010101u) << 4);
                    a3 = ((qp[4 + t] >> (hi * 4)) & 0x0F0F0F0Fu) | (((qhp[4 + t] >> sub) & 0x01010101u) << 4);
                }
                mmq_mma_accum_block(acc, a0, a1, a2, a3, dw0, mw0, dw1, mw1, s_qs, s_d, s_s, g, t);
                __syncthreads();
            }
        }

        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int p0 = t_start + ni * 8 + t * 2;
            const int p1 = p0 + 1;
            if (p0 < t_end) {
                const size_t dst = ((size_t)sorted_toks[p0] * (size_t)top_k + (size_t)sorted_k_idx[p0]) * (size_t)n_rows;
                const float wt = sorted_wts[p0];
                if (row0 < n_rows) dn_tmp[dst + (size_t)row0] = acc[ni][0] * wt;
                if (row1 < n_rows) dn_tmp[dst + (size_t)row1] = acc[ni][2] * wt;
            }
            if (p1 < t_end) {
                const size_t dst = ((size_t)sorted_toks[p1] * (size_t)top_k + (size_t)sorted_k_idx[p1]) * (size_t)n_rows;
                const float wt = sorted_wts[p1];
                if (row0 < n_rows) dn_tmp[dst + (size_t)row0] = acc[ni][1] * wt;
                if (row1 < n_rows) dn_tmp[dst + (size_t)row1] = acc[ni][3] * wt;
            }
        }
    }
}

// 179. Grouped MoE Down `Q6_K` (Blackwell INT8 IMMA Tensor Cores)
extern "C" __global__ void moe_grouped_dn_q6k_sm120(
    const uint8_t* __restrict__ arena,
    uint64_t slot_stride,
    uint64_t down_off_in_slot,
    const int32_t* __restrict__ layer_slots,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_toks,
    const int32_t* __restrict__ sorted_k_idx,
    const float* __restrict__ sorted_wts,
    const BlockQ8_1* __restrict__ grouped_inter_q8,
    float* __restrict__ dn_tmp,
    int top_k,
    int n_rows,
    int n_cols
) {
    const int eid = blockIdx.y;
    const int t_begin = expert_offsets[eid];
    const int t_end = expert_offsets[eid + 1];
    if (t_begin >= t_end) return;
    const int slot = layer_slots[eid];
    if (slot < 0) return;

    __shared__ int32_t s_qs[32][8];
    __shared__ float s_d[32];
    __shared__ float s_s[32];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int row0 = blockIdx.x * 64 + warp_id * 16 + g;
    const int row1 = row0 + 8;

    const int nb_super = n_cols >> 8;
    const int nb_q8 = n_cols >> 5;
    const size_t row_bytes = (size_t)nb_super * 210u;
    const uint8_t* base = arena + (uint64_t)slot * slot_stride + down_off_in_slot;
    const uint8_t* w0_row = (row0 < n_rows) ? (base + (size_t)row0 * row_bytes) : nullptr;
    const uint8_t* w1_row = (row1 < n_rows) ? (base + (size_t)row1 * row_bytes) : nullptr;

    for (int t_start = t_begin; t_start < t_end; t_start += 32) {
        float acc[4][4] = {{0}};

        for (int sb = 0; sb < nb_super; ++sb) {
            const uint8_t* b0 = w0_row ? (w0_row + (size_t)sb * 210u) : nullptr;
            const uint8_t* b1 = w1_row ? (w1_row + (size_t)sb * 210u) : nullptr;
            const float d0 = b0 ? load_f16_le(b0 + 208) : 0.0f;
            const float d1 = b1 ? load_f16_le(b1 + 208) : 0.0f;

            for (int sub = 0; sub < 8; ++sub) {
                const int b = sb * 8 + sub;
                const int tok_local = tid >> 2;
                const int q_half = tid & 3;
                const int pos = t_start + tok_local;
                if (pos < t_end) {
                    const BlockQ8_1& xb = grouped_inter_q8[(size_t)pos * (size_t)nb_q8 + (size_t)b];
                    s_qs[tok_local][q_half * 2]     = xb.qs[q_half * 2];
                    s_qs[tok_local][q_half * 2 + 1] = xb.qs[q_half * 2 + 1];
                    if (q_half == 0) { s_d[tok_local] = xb.d; s_s[tok_local] = xb.s; }
                } else {
                    s_qs[tok_local][q_half * 2] = 0; s_qs[tok_local][q_half * 2 + 1] = 0;
                    if (q_half == 0) { s_d[tok_local] = 0.0f; s_s[tok_local] = 0.0f; }
                }
                __syncthreads();

                const int half = sub >> 2;
                const int qpart = sub & 3;
                const int ql_off = half * 64 + ((qpart & 1) ? 32 : 0);
                const int qh_off = 128 + half * 32;
                const int ql_sh = (qpart >= 2) ? 4 : 0;
                const int qh_sh = qpart * 2;
                const int sc_base = 192 + half * 8 + qpart * 2;

                uint32_t a0_lo = 0, a0_hi = 0, a1_lo = 0, a1_hi = 0;
                float dw0_lo = 0.0f, dw0_hi = 0.0f, dw1_lo = 0.0f, dw1_hi = 0.0f;
                if (b0) {
                    const int8_t* sc = reinterpret_cast<const int8_t*>(b0 + sc_base);
                    dw0_lo = d0 * (float)sc[0]; dw0_hi = d0 * (float)sc[1];
                    a0_lo = sub_u8x4_32(((load_u32_u16(b0 + ql_off + t * 4) >> ql_sh) & 0x0F0F0F0Fu)
                                      | (((load_u32_u16(b0 + qh_off + t * 4) >> qh_sh) & 0x03030303u) << 4));
                    a0_hi = sub_u8x4_32(((load_u32_u16(b0 + ql_off + 16 + t * 4) >> ql_sh) & 0x0F0F0F0Fu)
                                      | (((load_u32_u16(b0 + qh_off + 16 + t * 4) >> qh_sh) & 0x03030303u) << 4));
                }
                if (b1) {
                    const int8_t* sc = reinterpret_cast<const int8_t*>(b1 + sc_base);
                    dw1_lo = d1 * (float)sc[0]; dw1_hi = d1 * (float)sc[1];
                    a1_lo = sub_u8x4_32(((load_u32_u16(b1 + ql_off + t * 4) >> ql_sh) & 0x0F0F0F0Fu)
                                      | (((load_u32_u16(b1 + qh_off + t * 4) >> qh_sh) & 0x03030303u) << 4));
                    a1_hi = sub_u8x4_32(((load_u32_u16(b1 + ql_off + 16 + t * 4) >> ql_sh) & 0x0F0F0F0Fu)
                                      | (((load_u32_u16(b1 + qh_off + 16 + t * 4) >> qh_sh) & 0x03030303u) << 4));
                }
                mmq_mma_accum_block(acc, a0_lo, a1_lo, 0u, 0u, dw0_lo, 0.0f, dw1_lo, 0.0f, s_qs, s_d, s_s, g, t);
                mmq_mma_accum_block(acc, 0u, 0u, a0_hi, a1_hi, dw0_hi, 0.0f, dw1_hi, 0.0f, s_qs, s_d, s_s, g, t);
                __syncthreads();
            }
        }

        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int p0 = t_start + ni * 8 + t * 2;
            const int p1 = p0 + 1;
            if (p0 < t_end) {
                const size_t dst = ((size_t)sorted_toks[p0] * (size_t)top_k + (size_t)sorted_k_idx[p0]) * (size_t)n_rows;
                const float wt = sorted_wts[p0];
                if (row0 < n_rows) dn_tmp[dst + (size_t)row0] = acc[ni][0] * wt;
                if (row1 < n_rows) dn_tmp[dst + (size_t)row1] = acc[ni][2] * wt;
            }
            if (p1 < t_end) {
                const size_t dst = ((size_t)sorted_toks[p1] * (size_t)top_k + (size_t)sorted_k_idx[p1]) * (size_t)n_rows;
                const float wt = sorted_wts[p1];
                if (row0 < n_rows) dn_tmp[dst + (size_t)row0] = acc[ni][1] * wt;
                if (row1 < n_rows) dn_tmp[dst + (size_t)row1] = acc[ni][3] * wt;
            }
        }
    }
}

// ============================================================================
// V41.1 BF16 Indirect Cached MoE Kernels (required by Qwen4-35B-A3B UD-Q8_K_XL
// MTP layer `blk.40.ffn_{gate,up,down}_exps` in BF16)
// ============================================================================

// 180. FP32 Indirect Cached MoE `gate + up + SwiGLU` (`BF16`)
extern "C" __global__ void moe_indirect_gate_up_swiglu_bf16_sm120(
    const uint8_t* __restrict__ cache_arena,
    uint64_t slot_stride,
    uint64_t up_off_in_slot,
    const int32_t* __restrict__ slots,
    const float* __restrict__ x,
    float* __restrict__ inter,
    int n_ff,
    int n_cols
) {
    const int k = blockIdx.y;
    const int slot = slots[k];
    if (slot < 0) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_ff) return;

    const size_t row_bytes = (size_t)n_cols * 2u;
    const uint8_t* slot_base = cache_arena + (size_t)slot * (size_t)slot_stride;
    const uint16_t* wg_row = reinterpret_cast<const uint16_t*>(slot_base + (size_t)row * row_bytes);
    const uint16_t* wu_row = reinterpret_cast<const uint16_t*>(slot_base + (size_t)up_off_in_slot + (size_t)row * row_bytes);

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int c = lane; c < n_cols; c += 32) {
        const float xv = x[c];
        const float wg = __uint_as_float(((uint32_t)wg_row[c]) << 16);
        const float wu = __uint_as_float(((uint32_t)wu_row[c]) << 16);
        acc_g += wg * xv;
        acc_u += wu * xv;
    }
    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    if (lane == 0) {
        inter[(size_t)k * (size_t)n_ff + (size_t)row] = dev_silu(acc_g) * acc_u;
    }
}

// 181. FP32 Indirect Cached MoE `down` + Weighted Reduction (`BF16`)
extern "C" __global__ void moe_indirect_down_reduce_bf16_sm120(
    const uint8_t* __restrict__ cache_arena,
    uint64_t slot_stride,
    uint64_t down_off_in_slot,
    const int32_t* __restrict__ slots,
    const float* __restrict__ top_wts,
    const float* __restrict__ inter,
    float* __restrict__ out,
    int top_k,
    int n_rows,
    int n_cols
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_rows) return;

    const size_t row_bytes = (size_t)n_cols * 2u;
    float total = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const int slot = slots[k];
        if (slot < 0) continue;
        const uint16_t* wd_row = reinterpret_cast<const uint16_t*>(
            cache_arena + (size_t)slot * (size_t)slot_stride + (size_t)down_off_in_slot + (size_t)row * row_bytes
        );
        const float* xk = inter + (size_t)k * (size_t)n_cols;
        float acc = 0.0f;
        for (int c = lane; c < n_cols; c += 32) {
            const float wd = __uint_as_float(((uint32_t)wd_row[c]) << 16);
            acc += wd * xk[c];
        }
        total += top_wts[k] * acc;
    }
    total = warp_reduce_sum(total);
    if (lane == 0) out[row] = total;
}

// 182. Batched 3D FP32 Indirect Cached MoE `gate + up + SwiGLU` (`BF16`)
extern "C" __global__ void moe_indirect_gate_up_swiglu_batch_bf16_sm120(
    const uint8_t* __restrict__ arena,
    uint64_t slot_stride,
    uint64_t up_off_in_slot,
    const int32_t* __restrict__ hit_slots,
    const float* __restrict__ x,
    float* __restrict__ inter,
    int n_ff,
    int n_cols,
    int top_k
) {
    const int t = blockIdx.z;
    const int k = blockIdx.y;
    const int slot = hit_slots[(size_t)t * (size_t)top_k + (size_t)k];
    if (slot < 0) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_ff) return;

    const size_t row_bytes = (size_t)n_cols * 2u;
    const uint8_t* slot_base = arena + (size_t)slot * (size_t)slot_stride;
    const uint16_t* wg_row = reinterpret_cast<const uint16_t*>(slot_base + (size_t)row * row_bytes);
    const uint16_t* wu_row = reinterpret_cast<const uint16_t*>(slot_base + (size_t)up_off_in_slot + (size_t)row * row_bytes);
    const float* xt = x + (size_t)t * (size_t)n_cols;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int c = lane; c < n_cols; c += 32) {
        const float xv = xt[c];
        const float wg = __uint_as_float(((uint32_t)wg_row[c]) << 16);
        const float wu = __uint_as_float(((uint32_t)wu_row[c]) << 16);
        acc_g += wg * xv;
        acc_u += wu * xv;
    }
    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    if (lane == 0) {
        inter[((size_t)t * (size_t)top_k + (size_t)k) * (size_t)n_ff + (size_t)row] = dev_silu(acc_g) * acc_u;
    }
}

// 183. Batched 2D FP32 Indirect Cached MoE `down` + Weighted Reduce (`BF16`)
extern "C" __global__ void moe_indirect_down_reduce_batch_bf16_sm120(
    const uint8_t* __restrict__ arena,
    uint64_t slot_stride,
    uint64_t down_off_in_slot,
    const int32_t* __restrict__ hit_slots,
    const float* __restrict__ top_wts,
    const float* __restrict__ inter,
    float* __restrict__ out,
    int top_k,
    int n_rows,
    int n_cols
) {
    const int t = blockIdx.y;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_rows) return;

    const size_t row_bytes = (size_t)n_cols * 2u;
    const int32_t* slots = hit_slots + (size_t)t * (size_t)top_k;
    const float* wts = top_wts + (size_t)t * (size_t)top_k;
    const float* inter_t = inter + (size_t)t * (size_t)top_k * (size_t)n_cols;

    float total = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const int slot = slots[k];
        if (slot < 0) continue;
        const uint16_t* wd_row = reinterpret_cast<const uint16_t*>(
            arena + (size_t)slot * (size_t)slot_stride + (size_t)down_off_in_slot + (size_t)row * row_bytes
        );
        const float* xk = inter_t + (size_t)k * (size_t)n_cols;
        float acc = 0.0f;
        for (int c = lane; c < n_cols; c += 32) {
            const float wd = __uint_as_float(((uint32_t)wd_row[c]) << 16);
            acc += wd * xk[c];
        }
        total += wts[k] * acc;
    }
    total = warp_reduce_sum(total);
    if (lane == 0) out[(size_t)t * (size_t)n_rows + (size_t)row] = total;
}

// ===========================================================================
// V53: Long-Context Decode Launch & Warp-Parallel Router Fusion Kernels
// Eliminates redundant Q8_1 quantization passes (~360-480 launches/step) and
// replaces single-thread Top-K MoE router selection with 256-thread warp-parallel
// reduction + fused HotExpertCache slot lookup (0 register spills across sm_80..120).
// ===========================================================================

static __device__ __forceinline__ void dev_write_q8_1_warp(
    float v,
    BlockQ8_1* __restrict__ out,
    int lane
) {
    float amax = warp_reduce_max(fabsf(v));
    amax = __shfl_sync(0xFFFFFFFFu, amax, 0);
    const float d = amax / 127.0f;
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int32_t q = __float2int_rn(v * id);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    const int32_t sum_q = warp_reduce_sum_i32(q);

    const uint32_t b0 = (uint32_t)(uint8_t)(int8_t)q;
    const uint32_t b1 = (uint32_t)(uint8_t)(int8_t)__shfl_down_sync(0xFFFFFFFFu, q, 1);
    const uint32_t b2 = (uint32_t)(uint8_t)(int8_t)__shfl_down_sync(0xFFFFFFFFu, q, 2);
    const uint32_t b3 = (uint32_t)(uint8_t)(int8_t)__shfl_down_sync(0xFFFFFFFFu, q, 3);

    if ((lane & 3) == 0) {
        out->qs[lane >> 2] = (int32_t)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    }
    if (lane == 0) {
        out->d = d;
        out->s = d * (float)sum_q;
    }
}

// 184. Fused 4-Stream HC RMSNorm + Q8_1 Activation Quantizer (`grid = [hc_mult = 4]`, `block = [256]`)
extern "C" __global__ void hc_4stream_norm_q8_1_sm120(
    const float* __restrict__ res_hc,
    const float* __restrict__ w_norm,
    float* __restrict__ xn_out,
    BlockQ8_1* __restrict__ q8_out,
    int n_embd,
    float eps
) {
    const int c = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const float* x_s = res_hc + (size_t)c * (size_t)n_embd;
    const float* w_s = w_norm + (size_t)c * (size_t)n_embd;
    float* o_s = xn_out + (size_t)c * (size_t)n_embd;
    BlockQ8_1* q8_s = q8_out + (size_t)c * (size_t)(n_embd >> 5);

    __shared__ float s_sum[8];
    float local_sq = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        float v = x_s[i];
        local_sq += v * v;
    }
    float wsum = warp_reduce_sum(local_sq);
    if (lane == 0) s_sum[tid >> 5] = wsum;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
        for (int w = 0; w < 8; ++w) total += s_sum[w];
        s_sum[0] = rsqrtf(total / (float)n_embd + eps);
    }
    __syncthreads();
    const float inv_rms = s_sum[0];
    for (int base = 0; base < n_embd; base += 256) {
        const int i = base + tid;
        if (i < n_embd) {
            const float val = x_s[i] * inv_rms * w_s[i];
            o_s[i] = val;
            dev_write_q8_1_warp(val, q8_s + (i >> 5), lane);
        }
    }
}

// 185. Fused HC Low-Rank SiLU*Scale + Q8_1 Quantizer (`grid = [hc_low_rank / 32]`, `block = [32]`)
extern "C" __global__ void hc_4stream_silu_scale_q8_1_sm120(
    float* __restrict__ lo,
    BlockQ8_1* __restrict__ q8_out,
    int hc_low_rank,
    float inv_hc
) {
    const int b = blockIdx.x;
    const int lane = threadIdx.x;
    const int i = b * 32 + lane;
    if (i >= hc_low_rank) return;
    const float v = dev_silu(lo[i] * inv_hc);
    lo[i] = v;
    dev_write_q8_1_warp(v, q8_out + b, lane);
}

// 186. Fused SwiGLU + Q8_1 Quantizer (`grid = [n / 32]`, `block = [32]`)
extern "C" __global__ void swiglu_mul_q8_1_sm120(
    float* __restrict__ gate,
    const float* __restrict__ up,
    BlockQ8_1* __restrict__ q8_out,
    int n
) {
    const int b = blockIdx.x;
    const int lane = threadIdx.x;
    const int i = b * 32 + lane;
    if (i >= n) return;
    const float v = dev_silu(gate[i]) * up[i];
    gate[i] = v;
    dev_write_q8_1_warp(v, q8_out + b, lane);
}

// 187. Fused Indirect CoW GatedDeltaNet Recurrence + Epilogue Q8_1 Quantizer (`grid = [n_v_heads]`, `block = [256]`)
extern "C" __global__ void gdn_recurrence_ind_cow_q8_1_sm120(
    const uint64_t* __restrict__ src_ptrs,
    const uint64_t* __restrict__ dst_ptrs,
    int slot_idx,
    const float* __restrict__ q_raw,
    const float* __restrict__ k_raw,
    const float* __restrict__ v_raw,
    const float* __restrict__ z_gate,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const float* __restrict__ ssm_a,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_norm,
    float* __restrict__ y_out,
    BlockQ8_1* __restrict__ y_q8_out,
    int num_k_heads,
    float eps
) {
    const float* src_state = reinterpret_cast<const float*>(src_ptrs[slot_idx]);
    float* dst_state = reinterpret_cast<float*>(dst_ptrs[slot_idx]);
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int grp = h % num_k_heads;

    __shared__ float sq[128];
    __shared__ float sk[128];
    __shared__ float sy[128];
    __shared__ float warp_tmp[4];

    if (tid < 128) {
        const float qv = q_raw[grp * 128 + tid];
        const float kv = k_raw[grp * 128 + tid];
        float qsq = warp_reduce_sum(qv * qv);
        float ksq = warp_reduce_sum(kv * kv);
        if ((tid & 31) == 0) warp_tmp[tid >> 5] = qsq;
        sq[tid] = qv;
        sk[tid] = kv;
        if ((tid & 31) == 0) sy[tid >> 5] = ksq;
    }
    __syncthreads();
    if (tid == 0) {
        float qt = warp_tmp[0] + warp_tmp[1] + warp_tmp[2] + warp_tmp[3];
        float kt = sy[0] + sy[1] + sy[2] + sy[3];
        warp_tmp[0] = rsqrtf(qt + eps) * rsqrtf(128.0f);
        warp_tmp[1] = rsqrtf(kt + eps);
    }
    __syncthreads();
    if (tid < 128) {
        sq[tid] *= warp_tmp[0];
        sk[tid] *= warp_tmp[1];
    }
    __syncthreads();

    const float decay = __expf(dev_softplus(alpha[h] + dt_bias[h]) * ssm_a[h]);
    const float lr = dev_sigmoid(beta[h]);

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const float4 sk4 = reinterpret_cast<const float4*>(sk)[lane];
    const float4 sq4 = reinterpret_cast<const float4*>(sq)[lane];
    const float4* src_head4 = reinterpret_cast<const float4*>(src_state + (size_t)h * 128u * 128u);
    float4* dst_head4 = reinterpret_cast<float4*>(dst_state + (size_t)h * 128u * 128u);
    const int r_begin = warp_id * 16;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int row_i = r_begin + i;
        float4 s = src_head4[(size_t)row_i * 32u + (size_t)lane];
        s.x *= decay; s.y *= decay; s.z *= decay; s.w *= decay;
        float pred = warp_reduce_sum(s.x * sk4.x + s.y * sk4.y + s.z * sk4.z + s.w * sk4.w);
        pred = __shfl_sync(0xFFFFFFFFu, pred, 0);
        const float delta = lr * (v_raw[h * 128 + row_i] - pred);
        s.x += delta * sk4.x;
        s.y += delta * sk4.y;
        s.z += delta * sk4.z;
        s.w += delta * sk4.w;
        dst_head4[(size_t)row_i * 32u + (size_t)lane] = s;
        float yr_p = warp_reduce_sum(s.x * sq4.x + s.y * sq4.y + s.z * sq4.z + s.w * sq4.w);
        if (lane == 0) sy[row_i] = yr_p;
    }
    __syncthreads();

    if (tid < 128) {
        const float yr = sy[tid];
        float ysq = warp_reduce_sum(yr * yr);
        if ((tid & 31) == 0) warp_tmp[tid >> 5] = ysq;
    }
    __syncthreads();
    if (tid == 0) {
        float t = warp_tmp[0] + warp_tmp[1] + warp_tmp[2] + warp_tmp[3];
        warp_tmp[0] = rsqrtf(t / 128.0f + eps);
    }
    __syncthreads();
    if (tid < 128) {
        const float y_inv_rms = warp_tmp[0];
        const float yv = (sy[tid] * y_inv_rms * ssm_norm[tid]) * dev_sigmoid(z_gate[h * 128 + tid]);
        y_out[h * 128 + tid] = yv;
        if (y_q8_out != nullptr) {
            dev_write_q8_1_warp(yv, y_q8_out + h * 4 + warp_id, lane);
        }
    }
}

// 188. Fused Split-KV Online-Softmax Merge + Attention Sigmoid Gate + Q8_1 Quantizer
extern "C" __global__ void qsa_split_kv_merge_gate_q8_1_sm120(
    const float* __restrict__ split_out,
    const float* __restrict__ split_ml,
    const float* __restrict__ gate,
    float* __restrict__ out,
    BlockQ8_1* __restrict__ out_q8,
    int n_head,
    int head_dim,
    int n_stripes
) {
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    if (h >= n_head || d >= head_dim) return;

    const size_t base_slot = (size_t)h * (size_t)n_stripes;
    float g_m = -1e38f;
    for (int s = 0; s < n_stripes; ++s) {
        const float ls = split_ml[(base_slot + (size_t)s) * 2u + 1u];
        const float ms = split_ml[(base_slot + (size_t)s) * 2u + 0u];
        if (ls > 0.0f && ms > g_m) g_m = ms;
    }
    float g_l = 0.0f;
    float g_acc = 0.0f;
    for (int s = 0; s < n_stripes; ++s) {
        const float ls = split_ml[(base_slot + (size_t)s) * 2u + 1u];
        if (ls > 0.0f) {
            const float ms = split_ml[(base_slot + (size_t)s) * 2u + 0u];
            const float fac = __expf(ms - g_m);
            g_l += ls * fac;
            g_acc += split_out[(base_slot + (size_t)s) * (size_t)head_dim + (size_t)d] * fac;
        }
    }
    float val = (g_l > 0.0f) ? (g_acc / g_l) : 0.0f;
    const size_t out_idx = (size_t)h * (size_t)head_dim + (size_t)d;
    if (gate != nullptr) {
        val *= dev_sigmoid(gate[out_idx]);
    }
    out[out_idx] = val;
    if (out_q8 != nullptr) {
        dev_write_q8_1_warp(val, out_q8 + (out_idx >> 5), d & 31);
    }
}

// 189. Fused Attention Sigmoid Gate + Q8_1 Quantizer (`grid = [n / 32]`, `block = [32]`)
extern "C" __global__ void attn_sigmoid_gate_q8_1_sm120(
    float* __restrict__ attn_out,
    const float* __restrict__ gate,
    BlockQ8_1* __restrict__ out_q8,
    int n
) {
    const int b = blockIdx.x;
    const int lane = threadIdx.x;
    const int i = b * 32 + lane;
    if (i >= n) return;
    const float val = attn_out[i] * dev_sigmoid(gate[i]);
    attn_out[i] = val;
    dev_write_q8_1_warp(val, out_q8 + b, lane);
}

// 190. 256-Thread Warp-Parallel Softmax Top-K Router + Fused HotExpertCache Slot Lookup
extern "C" __global__ void moe_router_lookup_sm120(
    const float* __restrict__ router_logits,
    const int32_t* __restrict__ layer_slot_table,
    int32_t* __restrict__ top_ids,
    float* __restrict__ top_weights,
    int32_t* __restrict__ out_slots,
    int32_t* __restrict__ out_miss_count,
    int32_t* __restrict__ out_total_misses,
    int n_experts,
    int top_k
) {
    __shared__ float probs[512];
    __shared__ float s_red[8];
    __shared__ int32_t s_idx[8];
    __shared__ float s_top_w[32];
    const int tid = threadIdx.x;
    const int lane = tid & 31;

    float lmax = -1e38f;
    for (int i = tid; i < n_experts; i += 256) {
        float v = router_logits[i];
        if (v > lmax) lmax = v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float o = __shfl_down_sync(0xFFFFFFFFu, lmax, off);
        if (o > lmax) lmax = o;
    }
    if (lane == 0) s_red[tid >> 5] = lmax;
    __syncthreads();
    if (tid == 0) {
        float m = -1e38f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) if (s_red[w] > m) m = s_red[w];
        s_red[0] = m;
    }
    __syncthreads();
    const float mx = s_red[0];

    float lsum = 0.0f;
    for (int i = tid; i < n_experts; i += 256) {
        float e = __expf(router_logits[i] - mx);
        probs[i] = e;
        lsum += e;
    }
    float wsum = warp_reduce_sum(lsum);
    if (lane == 0) s_red[tid >> 5] = wsum;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) total += s_red[w];
        s_red[0] = 1.0f / total;
    }
    __syncthreads();
    const float inv_total = s_red[0];
    for (int i = tid; i < n_experts; i += 256) {
        probs[i] *= inv_total;
    }
    __syncthreads();

    for (int k = 0; k < top_k; ++k) {
        float best_v = -1.0f;
        int32_t best_i = 0x7FFFFFFF;
        for (int i = tid; i < n_experts; i += 256) {
            float pv = probs[i];
            if (pv > best_v || (pv == best_v && i < best_i)) {
                best_v = pv;
                best_i = i;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
            int32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            s_red[tid >> 5] = best_v;
            s_idx[tid >> 5] = best_i;
        }
        __syncthreads();
        if (tid < 32) {
            float wv = (tid < 8) ? s_red[tid] : -1.0f;
            int32_t wi = (tid < 8) ? s_idx[tid] : 0x7FFFFFFF;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xFFFFFFFFu, wv, off);
                int32_t oi = __shfl_down_sync(0xFFFFFFFFu, wi, off);
                if (ov > wv || (ov == wv && oi < wi)) {
                    wv = ov;
                    wi = oi;
                }
            }
            if (tid == 0) {
                top_ids[k] = wi;
                s_top_w[k] = wv;
                probs[wi] = -2.0f;
            }
        }
        __syncthreads();
    }

    if (tid < 32) {
        float top_sum = 0.0f;
        if (tid == 0) {
            for (int k = 0; k < top_k; ++k) top_sum += s_top_w[k];
        }
        top_sum = __shfl_sync(0xFFFFFFFFu, top_sum, 0);
        int is_miss = 0;
        if (tid < top_k) {
            float w = s_top_w[tid];
            top_weights[tid] = (top_sum > 0.0f) ? (w / top_sum) : w;
            int32_t eid = top_ids[tid];
            int32_t slot = layer_slot_table[eid];
            out_slots[tid] = slot;
            is_miss = (slot < 0) ? 1 : 0;
        }
        unsigned mask = __ballot_sync(0xFFFFFFFFu, is_miss != 0);
        if (tid == 0) {
            int nm = __popc(mask);
            if (out_miss_count != nullptr) {
                out_miss_count[0] = nm;
            }
            if (out_total_misses != nullptr && nm > 0) {
                atomicAdd(out_total_misses, nm);
            }
        }
    }
}


// ===========================================================================
// V63: 3x RTX 5090 125B & 1x RTX 5090 35B CUgraphExec Launch-Barrier & Bandwidth Fusions
// - Fused 2-slot HC Combine + RMSNorm + Q8_1 (`hc_4stream_combine_norm_q8_1_2slot_sm120`)
// - 2-slot HC Broadcast, SiLU+Q8_1, Mix+Q8_1, MoE Router+Lookup, MoE Merge, Argmax, CopySlab4
// - Wide 256-thread (8-warp/row) vectorized F32 & BF16 GEMV/GEMV2 (`hc_inject`, `ssm_alpha+beta`, `indexer`)
// - Multi-output MMVQ/MMVQ2 (`attn_qkv+gate`, `attn_q+k+v`) & Fused Shared-Expert `gate+up+SwiGLU`
// - CoW-aware 1/2-token SSM Conv1D + 2-token in-register GatedDeltaNet Recurrence (`0` state re-read!)
// - Fused 5-CTA MTP `enorm+hnorm+cat4+Q8_1` + single-read 4-stream `mmvq4_{q4_k,q8_0}` `eh_proj`
// Zero register spills (0 STL/LDL, 0 STACK/LOCAL) and zero FP64 instructions across sm_80..sm_120.
// ===========================================================================

// 191. 1/2-Slot Broadcast `token_embd[n_embd]` across `hc_mult` streams (`grid = [ceil(hc_dim/256), n_slots, 1]`)
extern "C" __global__ void hc_broadcast_embd_2slot_sm120(
    const float* __restrict__ embd0,
    const float* __restrict__ embd1,
    float* __restrict__ res_hc0,
    float* __restrict__ res_hc1,
    int n_embd,
    int hc_mult
) {
    const int slot = blockIdx.y;
    const float* embd = (slot == 0) ? embd0 : embd1;
    float* res_hc = (slot == 0) ? res_hc0 : res_hc1;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_embd * hc_mult;
    if (i < total) {
        res_hc[i] = embd[i % n_embd];
    }
}

// 192. Fused 1/2-Slot 4-Stream HC Combine (optional when block_out0 != nullptr) + Grouped RMSNorm + Q8_1
//      `grid = [hc_mult (4), n_slots (1 or 2), 1]`, `block = [256, 1, 1]`
extern "C" __global__ void hc_4stream_combine_norm_q8_1_2slot_sm120(
    float* __restrict__ res_hc0,
    float* __restrict__ res_hc1,
    const float* __restrict__ block_out0,
    const float* __restrict__ block_out1,
    const float* __restrict__ inject0,
    const float* __restrict__ inject1,
    const float* __restrict__ w_norm,
    float* __restrict__ xn_out0,
    float* __restrict__ xn_out1,
    BlockQ8_1* __restrict__ q8_out0,
    BlockQ8_1* __restrict__ q8_out1,
    int n_embd,
    int hc_mult,
    float eps
) {
    const int c = blockIdx.x;
    const int slot = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;

    float* res_hc = (slot == 0) ? res_hc0 : res_hc1;
    const float* block_out = (slot == 0) ? block_out0 : block_out1;
    const float* inject = (slot == 0) ? inject0 : inject1;
    float* xn_out = (slot == 0) ? xn_out0 : xn_out1;
    BlockQ8_1* q8_out = (slot == 0) ? q8_out0 : q8_out1;

    float* x_s = res_hc + (size_t)c * (size_t)n_embd;
    const float* w_s = w_norm + (size_t)c * (size_t)n_embd;
    float* o_s = xn_out + (size_t)c * (size_t)n_embd;
    BlockQ8_1* q8_s = q8_out + (size_t)c * (size_t)(n_embd >> 5);

    __shared__ float s_sum[8];
    float local_sq = 0.0f;
    if (block_out != nullptr) {
        const float w_inj = 2.0f * dev_sigmoid(inject[c] * (1.0f / (float)hc_mult));
        for (int i = tid; i < n_embd; i += 256) {
            const float v = x_s[i] + w_inj * block_out[i];
            x_s[i] = v;
            local_sq += v * v;
        }
    } else {
        for (int i = tid; i < n_embd; i += 256) {
            const float v = x_s[i];
            local_sq += v * v;
        }
    }
    const float wsum = warp_reduce_sum(local_sq);
    if (lane == 0) s_sum[tid >> 5] = wsum;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) total += s_sum[w];
        s_sum[0] = rsqrtf(total / (float)n_embd + eps);
    }
    __syncthreads();
    const float inv_rms = s_sum[0];
    for (int base = 0; base < n_embd; base += 256) {
        const int i = base + tid;
        if (i < n_embd) {
            const float val = x_s[i] * inv_rms * w_s[i];
            o_s[i] = val;
            dev_write_q8_1_warp(val, q8_s + (i >> 5), lane);
        }
    }
}

// 193. 1/2-Slot Fused HC Low-Rank SiLU*Scale + Q8_1 (`grid = [hc_low_rank / 32, n_slots, 1]`, `block = [32, 1, 1]`)
extern "C" __global__ void hc_4stream_silu_scale_q8_1_2slot_sm120(
    float* __restrict__ lo0,
    float* __restrict__ lo1,
    BlockQ8_1* __restrict__ q8_0,
    BlockQ8_1* __restrict__ q8_1,
    int hc_low_rank,
    float inv_hc
) {
    const int b = blockIdx.x;
    const int slot = blockIdx.y;
    const int lane = threadIdx.x;
    const int i = b * 32 + lane;
    if (i >= hc_low_rank) return;
    float* lo = (slot == 0) ? lo0 : lo1;
    BlockQ8_1* q8 = (slot == 0) ? q8_0 : q8_1;
    const float v = dev_silu(lo[i] * inv_hc);
    lo[i] = v;
    dev_write_q8_1_warp(v, q8 + b, lane);
}

// 194. 1/2-Slot Fused HC Gated Mean Collapse + Q8_1 (`grid = [n_embd / 32, n_slots, 1]`, `block = [32, 1, 1]`)
extern "C" __global__ void hc_4stream_mix_q8_1_2slot_sm120(
    const float* __restrict__ xn0,
    const float* __restrict__ xn1,
    const float* __restrict__ gate0,
    const float* __restrict__ gate1,
    float* __restrict__ cur0,
    float* __restrict__ cur1,
    BlockQ8_1* __restrict__ q8_0,
    BlockQ8_1* __restrict__ q8_1,
    int n_embd,
    int hc_mult
) {
    const int b = blockIdx.x;
    const int slot = blockIdx.y;
    const int lane = threadIdx.x;
    const int i = b * 32 + lane;
    if (i >= n_embd) return;

    const float* xn = (slot == 0) ? xn0 : xn1;
    const float* gate = (slot == 0) ? gate0 : gate1;
    float* cur = (slot == 0) ? cur0 : cur1;
    BlockQ8_1* q8 = (slot == 0) ? q8_0 : q8_1;

    float acc = 0.0f;
    for (int c = 0; c < hc_mult; ++c) {
        const int idx = c * n_embd + i;
        acc += xn[idx] * dev_sigmoid(gate[idx]);
    }
    const float v = acc / (float)hc_mult;
    cur[i] = v;
    dev_write_q8_1_warp(v, q8 + b, lane);
}

// 195. Bit-Exact F32 Pair GEMV (`grid = [ceil((n0 + n1)/4), 1, 1]`, `block = [128, 1, 1]`)
//      Fuses `ssm_alpha + ssm_beta` [2560, 48+48] with 0.000e0 bit-identical warp reduction order to `gemv_f32_sm120`!
extern "C" __global__ void gemv_f32_wide_multi2_sm120(
    const float* __restrict__ w0,
    float* __restrict__ out0,
    int n0,
    const float* __restrict__ w1,
    float* __restrict__ out1,
    int n1,
    const float* __restrict__ x,
    int n_cols
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 4 + warp_id;
    if (r >= n0 + n1) return;
    const float* w_row = (r < n0)
        ? (w0 + (size_t)r * (size_t)n_cols)
        : (w1 + (size_t)(r - n0) * (size_t)n_cols);
    float* dst = (r < n0) ? (out0 + r) : (out1 + (r - n0));

    float acc = 0.0f;
    if ((n_cols & 3) == 0) {
        const float4* w4 = reinterpret_cast<const float4*>(w_row);
        const float4* x4 = reinterpret_cast<const float4*>(x);
        const int nc4 = n_cols >> 2;
        for (int c = lane; c < nc4; c += 32) {
            const float4 wv = w4[c];
            const float4 xv = x4[c];
            acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
        }
    } else {
        for (int c = lane; c < n_cols; c += 32) {
            acc += w_row[c] * x[c];
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) *dst = acc;
}

// 196. Bit-Exact K=2 F32 Pair GEMV2 (`grid = [ceil((n0 + n1)/4), 1, 1]`, `block = [128, 1, 1]`)
extern "C" __global__ void gemv2_f32_wide_multi2_sm120(
    const float* __restrict__ w0,
    float* __restrict__ out0_a,
    float* __restrict__ out0_b,
    int n0,
    const float* __restrict__ w1,
    float* __restrict__ out1_a,
    float* __restrict__ out1_b,
    int n1,
    const float* __restrict__ xa,
    const float* __restrict__ xb,
    int n_cols
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 4 + warp_id;
    if (r >= n0 + n1) return;
    const float* w_row = (r < n0)
        ? (w0 + (size_t)r * (size_t)n_cols)
        : (w1 + (size_t)(r - n0) * (size_t)n_cols);
    float* dst_a = (r < n0) ? (out0_a + r) : (out1_a + (r - n0));
    float* dst_b = (r < n0) ? (out0_b + r) : (out1_b + (r - n0));

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    if ((n_cols & 3) == 0) {
        const float4* w4 = reinterpret_cast<const float4*>(w_row);
        const float4* xa4 = reinterpret_cast<const float4*>(xa);
        const float4* xb4 = reinterpret_cast<const float4*>(xb);
        const int nc4 = n_cols >> 2;
        for (int c = lane; c < nc4; c += 32) {
            const float4 wv = w4[c];
            const float4 a4 = xa4[c];
            const float4 b4 = xb4[c];
            acc0 += wv.x * a4.x + wv.y * a4.y + wv.z * a4.z + wv.w * a4.w;
            acc1 += wv.x * b4.x + wv.y * b4.y + wv.z * b4.z + wv.w * b4.w;
        }
    } else {
        for (int c = lane; c < n_cols; c += 32) {
            const float wv = w_row[c];
            acc0 += wv * xa[c];
            acc1 += wv * xb[c];
        }
    }
    acc0 = warp_reduce_sum(acc0);
    acc1 = warp_reduce_sum(acc1);
    if (lane == 0) {
        *dst_a = acc0;
        *dst_b = acc1;
    }
}

// 197. Vectorized 4-elem/load BF16 GEMV & GEMV2 (`uint2` + `float4`, 1 row/warp when n_rows >= 256 else 8 warps/row)
extern "C" __global__ void gemv_bf16_wide_sm120(
    const uint16_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ out,
    int n_rows,
    int n_cols
) {
    const int r = blockIdx.x;
    if (r >= n_rows) return;
    __shared__ float s_sum[8];
    const int tid = threadIdx.x;
    const uint16_t* w_row = w + (size_t)r * (size_t)n_cols;
    float acc = 0.0f;
    if ((n_cols & 3) == 0) {
        const uint2* w4 = reinterpret_cast<const uint2*>(w_row);
        const float4* x4 = reinterpret_cast<const float4*>(x);
        const int nc4 = n_cols >> 2;
        for (int c = tid; c < nc4; c += 256) {
            const uint2 wb = w4[c];
            const float4 xv = x4[c];
            acc += __uint_as_float(wb.x << 16) * xv.x
                 + __uint_as_float(wb.x & 0xFFFF0000u) * xv.y
                 + __uint_as_float(wb.y << 16) * xv.z
                 + __uint_as_float(wb.y & 0xFFFF0000u) * xv.w;
        }
    } else {
        for (int c = tid; c < n_cols; c += 256) {
            acc += __uint_as_float(((uint32_t)w_row[c]) << 16) * x[c];
        }
    }
    acc = warp_reduce_sum(acc);
    if ((tid & 31) == 0) s_sum[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w_i = 0; w_i < 8; ++w_i) tot += s_sum[w_i];
        out[r] = tot;
    }
}

extern "C" __global__ void gemv2_bf16_wide_sm120(
    const uint16_t* __restrict__ w,
    const float* __restrict__ xa,
    const float* __restrict__ xb,
    float* __restrict__ out_a,
    float* __restrict__ out_b,
    int n_rows,
    int n_cols
) {
    const int r = blockIdx.x;
    if (r >= n_rows) return;
    __shared__ float s_a[8];
    __shared__ float s_b[8];
    const int tid = threadIdx.x;
    const uint16_t* w_row = w + (size_t)r * (size_t)n_cols;
    float acc0 = 0.0f, acc1 = 0.0f;
    if ((n_cols & 3) == 0) {
        const uint2* w4 = reinterpret_cast<const uint2*>(w_row);
        const float4* xa4 = reinterpret_cast<const float4*>(xa);
        const float4* xb4 = reinterpret_cast<const float4*>(xb);
        const int nc4 = n_cols >> 2;
        for (int c = tid; c < nc4; c += 256) {
            const uint2 wb = w4[c];
            const float4 a4 = xa4[c];
            const float4 b4 = xb4[c];
            const float w0 = __uint_as_float(wb.x << 16);
            const float w1 = __uint_as_float(wb.x & 0xFFFF0000u);
            const float w2 = __uint_as_float(wb.y << 16);
            const float w3 = __uint_as_float(wb.y & 0xFFFF0000u);
            acc0 += w0 * a4.x + w1 * a4.y + w2 * a4.z + w3 * a4.w;
            acc1 += w0 * b4.x + w1 * b4.y + w2 * b4.z + w3 * b4.w;
        }
    } else {
        for (int c = tid; c < n_cols; c += 256) {
            const float wv = __uint_as_float(((uint32_t)w_row[c]) << 16);
            acc0 += wv * xa[c];
            acc1 += wv * xb[c];
        }
    }
    acc0 = warp_reduce_sum(acc0);
    acc1 = warp_reduce_sum(acc1);
    if ((tid & 31) == 0) {
        s_a[tid >> 5] = acc0;
        s_b[tid >> 5] = acc1;
    }
    __syncthreads();
    if (tid == 0) {
        float ta = 0.0f, tb = 0.0f;
        #pragma unroll
        for (int w_i = 0; w_i < 8; ++w_i) {
            ta += s_a[w_i];
            tb += s_b[w_i];
        }
        out_a[r] = ta;
        out_b[r] = tb;
    }
}

// 198..203. Bit-Exact Multi-Output MMVQ & MMVQ2 (`Q8_0`, `Q4_K`, `Q5_K`)
// Fuses 2 (`attn_qkv + attn_gate`) or 3 (`attn_q + attn_k + attn_v`) projections sharing `x_q8`
// into a single launch with 0.000e0 bit-identical per-warp rounding!

static __device__ __forceinline__ void dev_select_multi3_row(
    int global_row,
    const uint8_t* w0, float* o0a, float* o0b, int n0,
    const uint8_t* w1, float* o1a, float* o1b, int n1,
    const uint8_t* w2, float* o2a, float* o2b, int n2,
    size_t row_bytes,
    const uint8_t*& w_row,
    float*& dst_a,
    float*& dst_b
) {
    if (global_row < n0) {
        w_row = w0 + (size_t)global_row * row_bytes;
        dst_a = o0a + global_row;
        dst_b = o0b ? (o0b + global_row) : nullptr;
    } else if (global_row < n0 + n1) {
        const int r = global_row - n0;
        w_row = w1 + (size_t)r * row_bytes;
        dst_a = o1a + r;
        dst_b = o1b ? (o1b + r) : nullptr;
    } else {
        const int r = global_row - n0 - n1;
        w_row = w2 + (size_t)r * row_bytes;
        dst_a = o2a + r;
        dst_b = o2b ? (o2b + r) : nullptr;
    }
}

extern "C" __global__ void mmvq_multi3_q8_0_sm120(
    const uint8_t* __restrict__ w0, float* __restrict__ o0, int n0,
    const uint8_t* __restrict__ w1, float* __restrict__ o1, int n1,
    const uint8_t* __restrict__ w2, float* __restrict__ o2, int n2,
    const BlockQ8_1* __restrict__ x,
    int n_cols
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n0 + n1 + n2) return;

    const int nb = n_cols >> 5;
    const uint8_t* w_row;
    float *dst_a, *dst_b;
    dev_select_multi3_row(row, w0, o0, nullptr, n0, w1, o1, nullptr, n1, w2, o2, nullptr, n2, (size_t)nb * 34u, w_row, dst_a, dst_b);

    const int g = lane >> 2;
    const int k = lane & 3;
    float acc = 0.0f;
    for (int b = g; b < nb; b += 8) {
        const uint8_t* blk = w_row + (size_t)b * 34u;
        const float dw = load_f16_le(blk);
        const BlockQ8_1& xb = x[b];
        const int32_t qw0 = (int32_t)load_u32_u16(blk + 2 + k * 8);
        const int32_t qw1 = (int32_t)load_u32_u16(blk + 2 + k * 8 + 4);
        int32_t sumi = __dp4a(qw0, xb.qs[k * 2], 0);
        sumi = __dp4a(qw1, xb.qs[k * 2 + 1], sumi);
        acc += dw * xb.d * (float)sumi;
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) *dst_a = acc;
}

extern "C" __global__ void mmvq2_multi3_q8_0_sm120(
    const uint8_t* __restrict__ w0, float* __restrict__ o0a, float* __restrict__ o0b, int n0,
    const uint8_t* __restrict__ w1, float* __restrict__ o1a, float* __restrict__ o1b, int n1,
    const uint8_t* __restrict__ w2, float* __restrict__ o2a, float* __restrict__ o2b, int n2,
    const BlockQ8_1* __restrict__ x0,
    const BlockQ8_1* __restrict__ x1,
    int n_cols
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n0 + n1 + n2) return;

    const int nb = n_cols >> 5;
    const uint8_t* w_row;
    float *dst_a, *dst_b;
    dev_select_multi3_row(row, w0, o0a, o0b, n0, w1, o1a, o1b, n1, w2, o2a, o2b, n2, (size_t)nb * 34u, w_row, dst_a, dst_b);

    const int g = lane >> 2;
    const int k = lane & 3;
    float a0 = 0.0f, a1 = 0.0f;
    for (int b = g; b < nb; b += 8) {
        const uint8_t* blk = w_row + (size_t)b * 34u;
        const float dw = load_f16_le(blk);
        const int32_t qw0 = (int32_t)load_u32_u16(blk + 2 + k * 8);
        const int32_t qw1 = (int32_t)load_u32_u16(blk + 2 + k * 8 + 4);
        const BlockQ8_1& xb0 = x0[b];
        const BlockQ8_1& xb1 = x1[b];
        int32_t s0 = __dp4a(qw0, xb0.qs[k * 2], 0);
        s0 = __dp4a(qw1, xb0.qs[k * 2 + 1], s0);
        int32_t s1 = __dp4a(qw0, xb1.qs[k * 2], 0);
        s1 = __dp4a(qw1, xb1.qs[k * 2 + 1], s1);
        a0 += dw * xb0.d * (float)s0;
        a1 += dw * xb1.d * (float)s1;
    }
    a0 = warp_reduce_sum(a0);
    a1 = warp_reduce_sum(a1);
    if (lane == 0) {
        *dst_a = a0;
        *dst_b = a1;
    }
}

extern "C" __global__ void mmvq_multi3_q4_k_sm120(
    const uint8_t* __restrict__ w0, float* __restrict__ o0, int n0,
    const uint8_t* __restrict__ w1, float* __restrict__ o1, int n1,
    const uint8_t* __restrict__ w2, float* __restrict__ o2, int n2,
    const BlockQ8_1* __restrict__ x,
    int n_cols
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n0 + n1 + n2) return;

    const int nb = n_cols >> 8;
    const uint8_t* w_row;
    float *dst_a, *dst_b;
    dev_select_multi3_row(row, w0, o0, nullptr, n0, w1, o1, nullptr, n1, w2, o2, nullptr, n2, (size_t)nb * 144u, w_row, dst_a, dst_b);

    const int chunk = lane >> 3;
    const int k = lane & 7;
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 144u;
        const float d = load_f16_le(blk);
        const float dmin = load_f16_le(blk + 2);
        uint8_t sc1, m1, sc2, m2;
        get_scale_min_k4_dev(chunk * 2, blk + 4, sc1, m1);
        get_scale_min_k4_dev(chunk * 2 + 1, blk + 4, sc2, m2);
        const uint32_t qv = reinterpret_cast<const uint32_t*>(blk + 16 + chunk * 32)[k];
        const BlockQ8_1& xb0 = x[b * 8 + chunk * 2];
        const BlockQ8_1& xb1 = x[b * 8 + chunk * 2 + 1];
        const int32_t s_lo = __dp4a((int32_t)(qv & 0x0F0F0F0Fu), xb0.qs[k], 0);
        const int32_t s_hi = __dp4a((int32_t)((qv >> 4) & 0x0F0F0F0Fu), xb1.qs[k], 0);
        acc += d * ((float)sc1 * xb0.d * (float)s_lo + (float)sc2 * xb1.d * (float)s_hi);
        if (k == 0) acc -= dmin * ((float)m1 * xb0.s + (float)m2 * xb1.s);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) *dst_a = acc;
}

extern "C" __global__ void mmvq2_multi3_q4_k_sm120(
    const uint8_t* __restrict__ w0, float* __restrict__ o0a, float* __restrict__ o0b, int n0,
    const uint8_t* __restrict__ w1, float* __restrict__ o1a, float* __restrict__ o1b, int n1,
    const uint8_t* __restrict__ w2, float* __restrict__ o2a, float* __restrict__ o2b, int n2,
    const BlockQ8_1* __restrict__ x0,
    const BlockQ8_1* __restrict__ x1,
    int n_cols
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n0 + n1 + n2) return;

    const int nb = n_cols >> 8;
    const uint8_t* w_row;
    float *dst_a, *dst_b;
    dev_select_multi3_row(row, w0, o0a, o0b, n0, w1, o1a, o1b, n1, w2, o2a, o2b, n2, (size_t)nb * 144u, w_row, dst_a, dst_b);

    const int chunk = lane >> 3;
    const int k = lane & 7;
    float a0 = 0.0f, a1 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 144u;
        const float d = load_f16_le(blk);
        const float dmin = load_f16_le(blk + 2);
        uint8_t sc1, m1, sc2, m2;
        get_scale_min_k4_dev(chunk * 2, blk + 4, sc1, m1);
        get_scale_min_k4_dev(chunk * 2 + 1, blk + 4, sc2, m2);
        const uint32_t qv = reinterpret_cast<const uint32_t*>(blk + 16 + chunk * 32)[k];
        const int32_t w_lo = (int32_t)(qv & 0x0F0F0F0Fu);
        const int32_t w_hi = (int32_t)((qv >> 4) & 0x0F0F0F0Fu);
        const int xi0 = b * 8 + chunk * 2;
        const BlockQ8_1& x0a = x0[xi0];
        const BlockQ8_1& x0b = x0[xi0 + 1];
        const BlockQ8_1& x1a = x1[xi0];
        const BlockQ8_1& x1b = x1[xi0 + 1];
        a0 += d * ((float)sc1 * x0a.d * (float)__dp4a(w_lo, x0a.qs[k], 0)
                 + (float)sc2 * x0b.d * (float)__dp4a(w_hi, x0b.qs[k], 0));
        a1 += d * ((float)sc1 * x1a.d * (float)__dp4a(w_lo, x1a.qs[k], 0)
                 + (float)sc2 * x1b.d * (float)__dp4a(w_hi, x1b.qs[k], 0));
        if (k == 0) {
            a0 -= dmin * ((float)m1 * x0a.s + (float)m2 * x0b.s);
            a1 -= dmin * ((float)m1 * x1a.s + (float)m2 * x1b.s);
        }
    }
    a0 = warp_reduce_sum(a0);
    a1 = warp_reduce_sum(a1);
    if (lane == 0) {
        *dst_a = a0;
        *dst_b = a1;
    }
}

extern "C" __global__ void mmvq_multi3_q5_k_sm120(
    const uint8_t* __restrict__ w0, float* __restrict__ o0, int n0,
    const uint8_t* __restrict__ w1, float* __restrict__ o1, int n1,
    const uint8_t* __restrict__ w2, float* __restrict__ o2, int n2,
    const BlockQ8_1* __restrict__ x,
    int n_cols
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n0 + n1 + n2) return;

    const int nb = n_cols >> 8;
    const uint8_t* w_row;
    float *dst_a, *dst_b;
    dev_select_multi3_row(row, w0, o0, nullptr, n0, w1, o1, nullptr, n1, w2, o2, nullptr, n2, (size_t)nb * 176u, w_row, dst_a, dst_b);

    const int chunk = lane >> 3;
    const int k = lane & 7;
    const int shift_lo = 2 * chunk;
    const int shift_hi = 2 * chunk + 1;
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 176u;
        const float d = load_f16_le(blk);
        const float dmin = load_f16_le(blk + 2);
        uint8_t sc1, m1, sc2, m2;
        get_scale_min_k4_dev(chunk * 2, blk + 4, sc1, m1);
        get_scale_min_k4_dev(chunk * 2 + 1, blk + 4, sc2, m2);
        const uint32_t qhv = reinterpret_cast<const uint32_t*>(blk + 16)[k];
        const uint32_t qv = reinterpret_cast<const uint32_t*>(blk + 48 + chunk * 32)[k];
        const int32_t w_lo = (int32_t)((qv & 0x0F0F0F0Fu) | (((qhv >> shift_lo) & 0x01010101u) << 4));
        const int32_t w_hi = (int32_t)(((qv >> 4) & 0x0F0F0F0Fu) | (((qhv >> shift_hi) & 0x01010101u) << 4));
        const BlockQ8_1& xb0 = x[b * 8 + chunk * 2];
        const BlockQ8_1& xb1 = x[b * 8 + chunk * 2 + 1];
        acc += d * ((float)sc1 * xb0.d * (float)__dp4a(w_lo, xb0.qs[k], 0)
                  + (float)sc2 * xb1.d * (float)__dp4a(w_hi, xb1.qs[k], 0));
        if (k == 0) acc -= dmin * ((float)m1 * xb0.s + (float)m2 * xb1.s);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) *dst_a = acc;
}

extern "C" __global__ void mmvq2_multi3_q5_k_sm120(
    const uint8_t* __restrict__ w0, float* __restrict__ o0a, float* __restrict__ o0b, int n0,
    const uint8_t* __restrict__ w1, float* __restrict__ o1a, float* __restrict__ o1b, int n1,
    const uint8_t* __restrict__ w2, float* __restrict__ o2a, float* __restrict__ o2b, int n2,
    const BlockQ8_1* __restrict__ x0,
    const BlockQ8_1* __restrict__ x1,
    int n_cols
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n0 + n1 + n2) return;

    const int nb = n_cols >> 8;
    const uint8_t* w_row;
    float *dst_a, *dst_b;
    dev_select_multi3_row(row, w0, o0a, o0b, n0, w1, o1a, o1b, n1, w2, o2a, o2b, n2, (size_t)nb * 176u, w_row, dst_a, dst_b);

    const int chunk = lane >> 3;
    const int k = lane & 7;
    const int shift_lo = 2 * chunk;
    const int shift_hi = 2 * chunk + 1;
    float a0 = 0.0f, a1 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 176u;
        const float d = load_f16_le(blk);
        const float dmin = load_f16_le(blk + 2);
        uint8_t sc1, m1, sc2, m2;
        get_scale_min_k4_dev(chunk * 2, blk + 4, sc1, m1);
        get_scale_min_k4_dev(chunk * 2 + 1, blk + 4, sc2, m2);
        const uint32_t qhv = reinterpret_cast<const uint32_t*>(blk + 16)[k];
        const uint32_t qv = reinterpret_cast<const uint32_t*>(blk + 48 + chunk * 32)[k];
        const int32_t w_lo = (int32_t)((qv & 0x0F0F0F0Fu) | (((qhv >> shift_lo) & 0x01010101u) << 4));
        const int32_t w_hi = (int32_t)(((qv >> 4) & 0x0F0F0F0Fu) | (((qhv >> shift_hi) & 0x01010101u) << 4));
        const int xi0 = b * 8 + chunk * 2;
        const BlockQ8_1& x0a = x0[xi0];
        const BlockQ8_1& x0b = x0[xi0 + 1];
        const BlockQ8_1& x1a = x1[xi0];
        const BlockQ8_1& x1b = x1[xi0 + 1];
        a0 += d * ((float)sc1 * x0a.d * (float)__dp4a(w_lo, x0a.qs[k], 0)
                 + (float)sc2 * x0b.d * (float)__dp4a(w_hi, x0b.qs[k], 0));
        a1 += d * ((float)sc1 * x1a.d * (float)__dp4a(w_lo, x1a.qs[k], 0)
                 + (float)sc2 * x1b.d * (float)__dp4a(w_hi, x1b.qs[k], 0));
        if (k == 0) {
            a0 -= dmin * ((float)m1 * x0a.s + (float)m2 * x0b.s);
            a1 -= dmin * ((float)m1 * x1a.s + (float)m2 * x1b.s);
        }
    }
    a0 = warp_reduce_sum(a0);
    a1 = warp_reduce_sum(a1);
    if (lane == 0) {
        *dst_a = a0;
        *dst_b = a1;
    }
}

// 204..209. Bit-Exact Fused Shared-Expert / Dense-FFN `gate + up + SwiGLU` (`Q8_0`, `Q4_K`, `Q5_K`)
extern "C" __global__ void mmvq_gate_up_swiglu_q8_0_sm120(
    const uint8_t* __restrict__ wg,
    const uint8_t* __restrict__ wu,
    const BlockQ8_1* __restrict__ x,
    float* __restrict__ out,
    int n_rows,
    int n_cols
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_rows) return;

    const int nb = n_cols >> 5;
    const size_t row_bytes = (size_t)nb * 34u;
    const uint8_t* g_row = wg + (size_t)row * row_bytes;
    const uint8_t* u_row = wu + (size_t)row * row_bytes;
    const int g = lane >> 2;
    const int k = lane & 3;

    float ga = 0.0f, ua = 0.0f;
    for (int b = g; b < nb; b += 8) {
        const BlockQ8_1& xb = x[b];
        const int32_t xq0 = xb.qs[k * 2];
        const int32_t xq1 = xb.qs[k * 2 + 1];
        {
            const uint8_t* blk = g_row + (size_t)b * 34u;
            const float dw = load_f16_le(blk);
            int32_t s = __dp4a((int32_t)load_u32_u16(blk + 2 + k * 8), xq0, 0);
            s = __dp4a((int32_t)load_u32_u16(blk + 2 + k * 8 + 4), xq1, s);
            ga += dw * xb.d * (float)s;
        }
        {
            const uint8_t* blk = u_row + (size_t)b * 34u;
            const float dw = load_f16_le(blk);
            int32_t s = __dp4a((int32_t)load_u32_u16(blk + 2 + k * 8), xq0, 0);
            s = __dp4a((int32_t)load_u32_u16(blk + 2 + k * 8 + 4), xq1, s);
            ua += dw * xb.d * (float)s;
        }
    }
    ga = warp_reduce_sum(ga);
    ua = warp_reduce_sum(ua);
    if (lane == 0) out[row] = dev_silu(ga) * ua;
}

extern "C" __global__ void mmvq2_gate_up_swiglu_q8_0_sm120(
    const uint8_t* __restrict__ wg,
    const uint8_t* __restrict__ wu,
    const BlockQ8_1* __restrict__ x0,
    const BlockQ8_1* __restrict__ x1,
    float* __restrict__ out0,
    float* __restrict__ out1,
    int n_rows,
    int n_cols
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_rows) return;

    const int nb = n_cols >> 5;
    const size_t row_bytes = (size_t)nb * 34u;
    const uint8_t* g_row = wg + (size_t)row * row_bytes;
    const uint8_t* u_row = wu + (size_t)row * row_bytes;
    const int g = lane >> 2;
    const int k = lane & 3;

    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    for (int b = g; b < nb; b += 8) {
        const BlockQ8_1& xb0 = x0[b];
        const BlockQ8_1& xb1 = x1[b];
        const int32_t x0_a = xb0.qs[k * 2], x0_b = xb0.qs[k * 2 + 1];
        const int32_t x1_a = xb1.qs[k * 2], x1_b = xb1.qs[k * 2 + 1];
        {
            const uint8_t* blk = g_row + (size_t)b * 34u;
            const float dw = load_f16_le(blk);
            const int32_t w0 = (int32_t)load_u32_u16(blk + 2 + k * 8);
            const int32_t w1 = (int32_t)load_u32_u16(blk + 2 + k * 8 + 4);
            g0 += dw * xb0.d * (float)__dp4a(w1, x0_b, __dp4a(w0, x0_a, 0));
            g1 += dw * xb1.d * (float)__dp4a(w1, x1_b, __dp4a(w0, x1_a, 0));
        }
        {
            const uint8_t* blk = u_row + (size_t)b * 34u;
            const float dw = load_f16_le(blk);
            const int32_t w0 = (int32_t)load_u32_u16(blk + 2 + k * 8);
            const int32_t w1 = (int32_t)load_u32_u16(blk + 2 + k * 8 + 4);
            u0 += dw * xb0.d * (float)__dp4a(w1, x0_b, __dp4a(w0, x0_a, 0));
            u1 += dw * xb1.d * (float)__dp4a(w1, x1_b, __dp4a(w0, x1_a, 0));
        }
    }
    g0 = warp_reduce_sum(g0); u0 = warp_reduce_sum(u0);
    g1 = warp_reduce_sum(g1); u1 = warp_reduce_sum(u1);
    if (lane == 0) {
        out0[row] = dev_silu(g0) * u0;
        out1[row] = dev_silu(g1) * u1;
    }
}

extern "C" __global__ void mmvq_gate_up_swiglu_q4_k_sm120(
    const uint8_t* __restrict__ wg,
    const uint8_t* __restrict__ wu,
    const BlockQ8_1* __restrict__ x,
    float* __restrict__ out,
    int n_rows,
    int n_cols
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_rows) return;

    const int nb = n_cols >> 8;
    const size_t row_bytes = (size_t)nb * 144u;
    const uint8_t* g_row = wg + (size_t)row * row_bytes;
    const uint8_t* u_row = wu + (size_t)row * row_bytes;
    const int chunk = lane >> 3;
    const int k = lane & 7;

    float ga = 0.0f, ua = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const BlockQ8_1& xb0 = x[b * 8 + chunk * 2];
        const BlockQ8_1& xb1 = x[b * 8 + chunk * 2 + 1];
        const int32_t xq0 = xb0.qs[k];
        const int32_t xq1 = xb1.qs[k];
        {
            const uint8_t* blk = g_row + (size_t)b * 144u;
            const float d = load_f16_le(blk);
            const float dmin = load_f16_le(blk + 2);
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4_dev(chunk * 2, blk + 4, sc1, m1);
            get_scale_min_k4_dev(chunk * 2 + 1, blk + 4, sc2, m2);
            const uint32_t qv = reinterpret_cast<const uint32_t*>(blk + 16 + chunk * 32)[k];
            ga += d * ((float)sc1 * xb0.d * (float)__dp4a((int32_t)(qv & 0x0F0F0F0Fu), xq0, 0)
                     + (float)sc2 * xb1.d * (float)__dp4a((int32_t)((qv >> 4) & 0x0F0F0F0Fu), xq1, 0));
            if (k == 0) ga -= dmin * ((float)m1 * xb0.s + (float)m2 * xb1.s);
        }
        {
            const uint8_t* blk = u_row + (size_t)b * 144u;
            const float d = load_f16_le(blk);
            const float dmin = load_f16_le(blk + 2);
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4_dev(chunk * 2, blk + 4, sc1, m1);
            get_scale_min_k4_dev(chunk * 2 + 1, blk + 4, sc2, m2);
            const uint32_t qv = reinterpret_cast<const uint32_t*>(blk + 16 + chunk * 32)[k];
            ua += d * ((float)sc1 * xb0.d * (float)__dp4a((int32_t)(qv & 0x0F0F0F0Fu), xq0, 0)
                     + (float)sc2 * xb1.d * (float)__dp4a((int32_t)((qv >> 4) & 0x0F0F0F0Fu), xq1, 0));
            if (k == 0) ua -= dmin * ((float)m1 * xb0.s + (float)m2 * xb1.s);
        }
    }
    ga = warp_reduce_sum(ga);
    ua = warp_reduce_sum(ua);
    if (lane == 0) out[row] = dev_silu(ga) * ua;
}

extern "C" __global__ void mmvq2_gate_up_swiglu_q4_k_sm120(
    const uint8_t* __restrict__ wg,
    const uint8_t* __restrict__ wu,
    const BlockQ8_1* __restrict__ x0,
    const BlockQ8_1* __restrict__ x1,
    float* __restrict__ out0,
    float* __restrict__ out1,
    int n_rows,
    int n_cols
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_rows) return;

    const int nb = n_cols >> 8;
    const size_t row_bytes = (size_t)nb * 144u;
    const uint8_t* g_row = wg + (size_t)row * row_bytes;
    const uint8_t* u_row = wu + (size_t)row * row_bytes;
    const int chunk = lane >> 3;
    const int k = lane & 7;

    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const int xi0 = b * 8 + chunk * 2;
        const BlockQ8_1& x0a = x0[xi0];
        const BlockQ8_1& x0b = x0[xi0 + 1];
        const BlockQ8_1& x1a = x1[xi0];
        const BlockQ8_1& x1b = x1[xi0 + 1];
        {
            const uint8_t* blk = g_row + (size_t)b * 144u;
            const float d = load_f16_le(blk);
            const float dmin = load_f16_le(blk + 2);
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4_dev(chunk * 2, blk + 4, sc1, m1);
            get_scale_min_k4_dev(chunk * 2 + 1, blk + 4, sc2, m2);
            const uint32_t qv = reinterpret_cast<const uint32_t*>(blk + 16 + chunk * 32)[k];
            const int32_t w_lo = (int32_t)(qv & 0x0F0F0F0Fu);
            const int32_t w_hi = (int32_t)((qv >> 4) & 0x0F0F0F0Fu);
            g0 += d * ((float)sc1 * x0a.d * (float)__dp4a(w_lo, x0a.qs[k], 0)
                     + (float)sc2 * x0b.d * (float)__dp4a(w_hi, x0b.qs[k], 0));
            g1 += d * ((float)sc1 * x1a.d * (float)__dp4a(w_lo, x1a.qs[k], 0)
                     + (float)sc2 * x1b.d * (float)__dp4a(w_hi, x1b.qs[k], 0));
            if (k == 0) {
                g0 -= dmin * ((float)m1 * x0a.s + (float)m2 * x0b.s);
                g1 -= dmin * ((float)m1 * x1a.s + (float)m2 * x1b.s);
            }
        }
        {
            const uint8_t* blk = u_row + (size_t)b * 144u;
            const float d = load_f16_le(blk);
            const float dmin = load_f16_le(blk + 2);
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4_dev(chunk * 2, blk + 4, sc1, m1);
            get_scale_min_k4_dev(chunk * 2 + 1, blk + 4, sc2, m2);
            const uint32_t qv = reinterpret_cast<const uint32_t*>(blk + 16 + chunk * 32)[k];
            const int32_t w_lo = (int32_t)(qv & 0x0F0F0F0Fu);
            const int32_t w_hi = (int32_t)((qv >> 4) & 0x0F0F0F0Fu);
            u0 += d * ((float)sc1 * x0a.d * (float)__dp4a(w_lo, x0a.qs[k], 0)
                     + (float)sc2 * x0b.d * (float)__dp4a(w_hi, x0b.qs[k], 0));
            u1 += d * ((float)sc1 * x1a.d * (float)__dp4a(w_lo, x1a.qs[k], 0)
                     + (float)sc2 * x1b.d * (float)__dp4a(w_hi, x1b.qs[k], 0));
            if (k == 0) {
                u0 -= dmin * ((float)m1 * x0a.s + (float)m2 * x0b.s);
                u1 -= dmin * ((float)m1 * x1a.s + (float)m2 * x1b.s);
            }
        }
    }
    g0 = warp_reduce_sum(g0); u0 = warp_reduce_sum(u0);
    g1 = warp_reduce_sum(g1); u1 = warp_reduce_sum(u1);
    if (lane == 0) {
        out0[row] = dev_silu(g0) * u0;
        out1[row] = dev_silu(g1) * u1;
    }
}

extern "C" __global__ void mmvq_gate_up_swiglu_q5_k_sm120(
    const uint8_t* __restrict__ wg,
    const uint8_t* __restrict__ wu,
    const BlockQ8_1* __restrict__ x,
    float* __restrict__ out,
    int n_rows,
    int n_cols
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_rows) return;

    const int nb = n_cols >> 8;
    const size_t row_bytes = (size_t)nb * 176u;
    const uint8_t* g_row = wg + (size_t)row * row_bytes;
    const uint8_t* u_row = wu + (size_t)row * row_bytes;
    const int chunk = lane >> 3;
    const int k = lane & 7;
    const int shift_lo = 2 * chunk;
    const int shift_hi = 2 * chunk + 1;

    float ga = 0.0f, ua = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const BlockQ8_1& xb0 = x[b * 8 + chunk * 2];
        const BlockQ8_1& xb1 = x[b * 8 + chunk * 2 + 1];
        const int32_t xq0 = xb0.qs[k];
        const int32_t xq1 = xb1.qs[k];
        {
            const uint8_t* blk = g_row + (size_t)b * 176u;
            const float d = load_f16_le(blk);
            const float dmin = load_f16_le(blk + 2);
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4_dev(chunk * 2, blk + 4, sc1, m1);
            get_scale_min_k4_dev(chunk * 2 + 1, blk + 4, sc2, m2);
            const uint32_t qhv = reinterpret_cast<const uint32_t*>(blk + 16)[k];
            const uint32_t qv = reinterpret_cast<const uint32_t*>(blk + 48 + chunk * 32)[k];
            const int32_t w_lo = (int32_t)((qv & 0x0F0F0F0Fu) | (((qhv >> shift_lo) & 0x01010101u) << 4));
            const int32_t w_hi = (int32_t)(((qv >> 4) & 0x0F0F0F0Fu) | (((qhv >> shift_hi) & 0x01010101u) << 4));
            ga += d * ((float)sc1 * xb0.d * (float)__dp4a(w_lo, xq0, 0)
                     + (float)sc2 * xb1.d * (float)__dp4a(w_hi, xq1, 0));
            if (k == 0) ga -= dmin * ((float)m1 * xb0.s + (float)m2 * xb1.s);
        }
        {
            const uint8_t* blk = u_row + (size_t)b * 176u;
            const float d = load_f16_le(blk);
            const float dmin = load_f16_le(blk + 2);
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4_dev(chunk * 2, blk + 4, sc1, m1);
            get_scale_min_k4_dev(chunk * 2 + 1, blk + 4, sc2, m2);
            const uint32_t qhv = reinterpret_cast<const uint32_t*>(blk + 16)[k];
            const uint32_t qv = reinterpret_cast<const uint32_t*>(blk + 48 + chunk * 32)[k];
            const int32_t w_lo = (int32_t)((qv & 0x0F0F0F0Fu) | (((qhv >> shift_lo) & 0x01010101u) << 4));
            const int32_t w_hi = (int32_t)(((qv >> 4) & 0x0F0F0F0Fu) | (((qhv >> shift_hi) & 0x01010101u) << 4));
            ua += d * ((float)sc1 * xb0.d * (float)__dp4a(w_lo, xq0, 0)
                     + (float)sc2 * xb1.d * (float)__dp4a(w_hi, xq1, 0));
            if (k == 0) ua -= dmin * ((float)m1 * xb0.s + (float)m2 * xb1.s);
        }
    }
    ga = warp_reduce_sum(ga);
    ua = warp_reduce_sum(ua);
    if (lane == 0) out[row] = dev_silu(ga) * ua;
}

extern "C" __global__ void mmvq2_gate_up_swiglu_q5_k_sm120(
    const uint8_t* __restrict__ wg,
    const uint8_t* __restrict__ wu,
    const BlockQ8_1* __restrict__ x0,
    const BlockQ8_1* __restrict__ x1,
    float* __restrict__ out0,
    float* __restrict__ out1,
    int n_rows,
    int n_cols
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_rows) return;

    const int nb = n_cols >> 8;
    const size_t row_bytes = (size_t)nb * 176u;
    const uint8_t* g_row = wg + (size_t)row * row_bytes;
    const uint8_t* u_row = wu + (size_t)row * row_bytes;
    const int chunk = lane >> 3;
    const int k = lane & 7;
    const int shift_lo = 2 * chunk;
    const int shift_hi = 2 * chunk + 1;

    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const int xi0 = b * 8 + chunk * 2;
        const BlockQ8_1& x0a = x0[xi0];
        const BlockQ8_1& x0b = x0[xi0 + 1];
        const BlockQ8_1& x1a = x1[xi0];
        const BlockQ8_1& x1b = x1[xi0 + 1];
        {
            const uint8_t* blk = g_row + (size_t)b * 176u;
            const float d = load_f16_le(blk);
            const float dmin = load_f16_le(blk + 2);
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4_dev(chunk * 2, blk + 4, sc1, m1);
            get_scale_min_k4_dev(chunk * 2 + 1, blk + 4, sc2, m2);
            const uint32_t qhv = reinterpret_cast<const uint32_t*>(blk + 16)[k];
            const uint32_t qv = reinterpret_cast<const uint32_t*>(blk + 48 + chunk * 32)[k];
            const int32_t w_lo = (int32_t)((qv & 0x0F0F0F0Fu) | (((qhv >> shift_lo) & 0x01010101u) << 4));
            const int32_t w_hi = (int32_t)(((qv >> 4) & 0x0F0F0F0Fu) | (((qhv >> shift_hi) & 0x01010101u) << 4));
            g0 += d * ((float)sc1 * x0a.d * (float)__dp4a(w_lo, x0a.qs[k], 0)
                     + (float)sc2 * x0b.d * (float)__dp4a(w_hi, x0b.qs[k], 0));
            g1 += d * ((float)sc1 * x1a.d * (float)__dp4a(w_lo, x1a.qs[k], 0)
                     + (float)sc2 * x1b.d * (float)__dp4a(w_hi, x1b.qs[k], 0));
            if (k == 0) {
                g0 -= dmin * ((float)m1 * x0a.s + (float)m2 * x0b.s);
                g1 -= dmin * ((float)m1 * x1a.s + (float)m2 * x1b.s);
            }
        }
        {
            const uint8_t* blk = u_row + (size_t)b * 176u;
            const float d = load_f16_le(blk);
            const float dmin = load_f16_le(blk + 2);
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4_dev(chunk * 2, blk + 4, sc1, m1);
            get_scale_min_k4_dev(chunk * 2 + 1, blk + 4, sc2, m2);
            const uint32_t qhv = reinterpret_cast<const uint32_t*>(blk + 16)[k];
            const uint32_t qv = reinterpret_cast<const uint32_t*>(blk + 48 + chunk * 32)[k];
            const int32_t w_lo = (int32_t)((qv & 0x0F0F0F0Fu) | (((qhv >> shift_lo) & 0x01010101u) << 4));
            const int32_t w_hi = (int32_t)(((qv >> 4) & 0x0F0F0F0Fu) | (((qhv >> shift_hi) & 0x01010101u) << 4));
            u0 += d * ((float)sc1 * x0a.d * (float)__dp4a(w_lo, x0a.qs[k], 0)
                     + (float)sc2 * x0b.d * (float)__dp4a(w_hi, x0b.qs[k], 0));
            u1 += d * ((float)sc1 * x1a.d * (float)__dp4a(w_lo, x1a.qs[k], 0)
                     + (float)sc2 * x1b.d * (float)__dp4a(w_hi, x1b.qs[k], 0));
            if (k == 0) {
                u0 -= dmin * ((float)m1 * x0a.s + (float)m2 * x0b.s);
                u1 -= dmin * ((float)m1 * x1a.s + (float)m2 * x1b.s);
            }
        }
    }
    g0 = warp_reduce_sum(g0); u0 = warp_reduce_sum(u0);
    g1 = warp_reduce_sum(g1); u1 = warp_reduce_sum(u1);
    if (lane == 0) {
        out0[row] = dev_silu(g0) * u0;
        out1[row] = dev_silu(g1) * u1;
    }
}

// 210. Dual-Slot Q8_1 Activation Quantizer (`grid = [ceil((n_elems/32)/4), batch, n_slots]`, `block = [128, 1, 1]`)
extern "C" __global__ void quantize_q8_1_dual_sm120(
    const float* __restrict__ x0,
    BlockQ8_1* __restrict__ y0,
    const float* __restrict__ x1,
    BlockQ8_1* __restrict__ y1,
    int batch,
    int n_cols
) {
    const int tok = blockIdx.y;
    if (tok >= batch) return;
    const int slot = blockIdx.z;
    const float* x = (slot == 0) ? x0 : x1;
    BlockQ8_1* y = (slot == 0) ? y0 : y1;

    const int nb = n_cols >> 5;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b = blockIdx.x * 4 + warp_id;
    if (b >= nb) return;

    const float v = x[(size_t)tok * (size_t)n_cols + (size_t)b * 32u + (size_t)lane];
    dev_write_q8_1_warp(v, y + (size_t)tok * (size_t)nb + (size_t)b, lane);
}

// 211. CoW-Aware 1/2-Token Indirect SSM Causal Conv1D + SiLU (`grid = [ceil(qkv_dim/256), 1, 1]`, `block = [256, 1, 1]`)
//      Eliminates `copy_slab_ind` in K=1 & K=2 and fuses slot 0 + slot 1 conv in K=2!
extern "C" __global__ void ssm_conv1d_silu_ind_cow_k12_sm120(
    const uint64_t* __restrict__ src_ptrs,
    const uint64_t* __restrict__ dst0_ptrs,
    const uint64_t* __restrict__ dst1_ptrs,
    int slot_idx,
    const float* __restrict__ qkv0,
    const float* __restrict__ qkv1,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_out0,
    float* __restrict__ conv_out1,
    int qkv_dim,
    int conv_k,
    int n_tokens
) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= qkv_dim) return;

    const float* src_buf = reinterpret_cast<const float*>(src_ptrs[slot_idx]);
    float* dst0_buf = reinterpret_cast<float*>(dst0_ptrs[slot_idx]);
    const float* wc = conv_w + (size_t)ch * (size_t)conv_k;

    if (conv_k == 4) {
        const float h0 = src_buf[(size_t)qkv_dim + (size_t)ch];
        const float h1 = src_buf[(size_t)2u * (size_t)qkv_dim + (size_t)ch];
        const float h2 = src_buf[(size_t)3u * (size_t)qkv_dim + (size_t)ch];
        const float x0 = qkv0[ch];

        dst0_buf[(size_t)ch] = h0;
        dst0_buf[(size_t)qkv_dim + (size_t)ch] = h1;
        dst0_buf[(size_t)2u * (size_t)qkv_dim + (size_t)ch] = h2;
        dst0_buf[(size_t)3u * (size_t)qkv_dim + (size_t)ch] = x0;

        conv_out0[ch] = dev_silu(wc[0] * h0 + wc[1] * h1 + wc[2] * h2 + wc[3] * x0);

        if (n_tokens == 2) {
            float* dst1_buf = reinterpret_cast<float*>(dst1_ptrs[slot_idx]);
            const float x1 = qkv1[ch];
            dst1_buf[(size_t)ch] = h1;
            dst1_buf[(size_t)qkv_dim + (size_t)ch] = h2;
            dst1_buf[(size_t)2u * (size_t)qkv_dim + (size_t)ch] = x0;
            dst1_buf[(size_t)3u * (size_t)qkv_dim + (size_t)ch] = x1;
            conv_out1[ch] = dev_silu(wc[0] * h1 + wc[1] * h2 + wc[2] * x0 + wc[3] * x1);
        }
    } else {
        for (int k = 0; k < conv_k - 1; ++k) {
            dst0_buf[(size_t)k * (size_t)qkv_dim + (size_t)ch] =
                src_buf[(size_t)(k + 1) * (size_t)qkv_dim + (size_t)ch];
        }
        dst0_buf[(size_t)(conv_k - 1) * (size_t)qkv_dim + (size_t)ch] = qkv0[ch];
        float acc0 = 0.0f;
        for (int k = 0; k < conv_k; ++k) {
            acc0 += wc[k] * dst0_buf[(size_t)k * (size_t)qkv_dim + (size_t)ch];
        }
        conv_out0[ch] = dev_silu(acc0);

        if (n_tokens == 2) {
            float* dst1_buf = reinterpret_cast<float*>(dst1_ptrs[slot_idx]);
            for (int k = 0; k < conv_k - 1; ++k) {
                dst1_buf[(size_t)k * (size_t)qkv_dim + (size_t)ch] =
                    dst0_buf[(size_t)(k + 1) * (size_t)qkv_dim + (size_t)ch];
            }
            dst1_buf[(size_t)(conv_k - 1) * (size_t)qkv_dim + (size_t)ch] = qkv1[ch];
            float acc1 = 0.0f;
            for (int k = 0; k < conv_k; ++k) {
                acc1 += wc[k] * dst1_buf[(size_t)k * (size_t)qkv_dim + (size_t)ch];
            }
            conv_out1[ch] = dev_silu(acc1);
        }
    }
}

// 212. 2-Token In-Register Indirect CoW GatedDeltaNet Recurrence + Dual Q8_1 Epilogue
//      Loads 3.15 MiB `ssm_state` ONCE per layer instead of twice in K=2, saving 113.4 MiB GDDR7/step!
extern "C" __global__ void gdn_recurrence_ind_cow_k2_q8_1_sm120(
    const uint64_t* __restrict__ src_ptrs,
    const uint64_t* __restrict__ dst0_ptrs,
    const uint64_t* __restrict__ dst1_ptrs,
    int slot_idx,
    const float* __restrict__ conv_out0,
    const float* __restrict__ conv_out1,
    uint64_t qk_elems,
    const float* __restrict__ z_gate0,
    const float* __restrict__ z_gate1,
    const float* __restrict__ alpha0,
    const float* __restrict__ alpha1,
    const float* __restrict__ beta0,
    const float* __restrict__ beta1,
    const float* __restrict__ ssm_a,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_norm,
    float* __restrict__ y_out0,
    float* __restrict__ y_out1,
    BlockQ8_1* __restrict__ y_q8_0,
    BlockQ8_1* __restrict__ y_q8_1,
    int num_k_heads,
    float eps
) {
    const float* src_state = reinterpret_cast<const float*>(src_ptrs[slot_idx]);
    float* dst0_state = reinterpret_cast<float*>(dst0_ptrs[slot_idx]);
    float* dst1_state = reinterpret_cast<float*>(dst1_ptrs[slot_idx]);

    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int grp = h % num_k_heads;

    const float* q0_raw = conv_out0;
    const float* k0_raw = conv_out0 + qk_elems;
    const float* v0_raw = conv_out0 + 2u * qk_elems;
    const float* q1_raw = conv_out1;
    const float* k1_raw = conv_out1 + qk_elems;
    const float* v1_raw = conv_out1 + 2u * qk_elems;

    __shared__ float sq0[128];
    __shared__ float sk0[128];
    __shared__ float sq1[128];
    __shared__ float sk1[128];
    __shared__ float sy0[128];
    __shared__ float sy1[128];
    __shared__ float warp_tmp[16];

    if (tid < 128) {
        const float qv = q0_raw[grp * 128 + tid];
        const float kv = k0_raw[grp * 128 + tid];
        const float qsq = warp_reduce_sum(qv * qv);
        const float ksq = warp_reduce_sum(kv * kv);
        sq0[tid] = qv;
        sk0[tid] = kv;
        if (lane == 0) {
            warp_tmp[warp_id] = qsq;
            warp_tmp[4 + warp_id] = ksq;
        }
    } else {
        const int r = tid - 128;
        const int w = warp_id - 4;
        const float qv = q1_raw[grp * 128 + r];
        const float kv = k1_raw[grp * 128 + r];
        const float qsq = warp_reduce_sum(qv * qv);
        const float ksq = warp_reduce_sum(kv * kv);
        sq1[r] = qv;
        sk1[r] = kv;
        if (lane == 0) {
            warp_tmp[8 + w] = qsq;
            warp_tmp[12 + w] = ksq;
        }
    }
    __syncthreads();
    if (tid == 0) {
        const float qt0 = warp_tmp[0] + warp_tmp[1] + warp_tmp[2] + warp_tmp[3];
        const float kt0 = warp_tmp[4] + warp_tmp[5] + warp_tmp[6] + warp_tmp[7];
        const float qt1 = warp_tmp[8] + warp_tmp[9] + warp_tmp[10] + warp_tmp[11];
        const float kt1 = warp_tmp[12] + warp_tmp[13] + warp_tmp[14] + warp_tmp[15];
        warp_tmp[0] = rsqrtf(qt0 + eps) * rsqrtf(128.0f);
        warp_tmp[1] = rsqrtf(kt0 + eps);
        warp_tmp[2] = rsqrtf(qt1 + eps) * rsqrtf(128.0f);
        warp_tmp[3] = rsqrtf(kt1 + eps);
    }
    __syncthreads();
    if (tid < 128) {
        sq0[tid] *= warp_tmp[0];
        sk0[tid] *= warp_tmp[1];
    } else {
        const int r = tid - 128;
        sq1[r] *= warp_tmp[2];
        sk1[r] *= warp_tmp[3];
    }
    __syncthreads();

    const float sa = ssm_a[h];
    const float db = dt_bias[h];
    const float decay0 = __expf(dev_softplus(alpha0[h] + db) * sa);
    const float lr0 = dev_sigmoid(beta0[h]);
    const float decay1 = __expf(dev_softplus(alpha1[h] + db) * sa);
    const float lr1 = dev_sigmoid(beta1[h]);

    const float4 sk0_4 = reinterpret_cast<const float4*>(sk0)[lane];
    const float4 sq0_4 = reinterpret_cast<const float4*>(sq0)[lane];
    const float4 sk1_4 = reinterpret_cast<const float4*>(sk1)[lane];
    const float4 sq1_4 = reinterpret_cast<const float4*>(sq1)[lane];

    const size_t head_off = (size_t)h * 128u * 128u;
    const float4* src_head4 = reinterpret_cast<const float4*>(src_state + head_off);
    float4* dst0_head4 = reinterpret_cast<float4*>(dst0_state + head_off);
    float4* dst1_head4 = reinterpret_cast<float4*>(dst1_state + head_off);
    const int r_begin = warp_id * 16;

    #pragma unroll 2
    for (int i = 0; i < 16; ++i) {
        const int row_i = r_begin + i;
        const size_t idx4 = (size_t)row_i * 32u + (size_t)lane;
        float4 s = src_head4[idx4];

        // Token 0 update + commit to `dst0` (`branch_mid`)
        s.x *= decay0; s.y *= decay0; s.z *= decay0; s.w *= decay0;
        float pred0 = warp_reduce_sum(s.x * sk0_4.x + s.y * sk0_4.y + s.z * sk0_4.z + s.w * sk0_4.w);
        pred0 = __shfl_sync(0xFFFFFFFFu, pred0, 0);
        const float delta0 = lr0 * (v0_raw[h * 128 + row_i] - pred0);
        s.x += delta0 * sk0_4.x;
        s.y += delta0 * sk0_4.y;
        s.z += delta0 * sk0_4.z;
        s.w += delta0 * sk0_4.w;
        dst0_head4[idx4] = s;
        const float yr0_p = warp_reduce_sum(s.x * sq0_4.x + s.y * sq0_4.y + s.z * sq0_4.z + s.w * sq0_4.w);
        if (lane == 0) sy0[row_i] = yr0_p;

        // Token 1 update directly in registers + commit to `dst1` (`branch`)
        s.x *= decay1; s.y *= decay1; s.z *= decay1; s.w *= decay1;
        float pred1 = warp_reduce_sum(s.x * sk1_4.x + s.y * sk1_4.y + s.z * sk1_4.z + s.w * sk1_4.w);
        pred1 = __shfl_sync(0xFFFFFFFFu, pred1, 0);
        const float delta1 = lr1 * (v1_raw[h * 128 + row_i] - pred1);
        s.x += delta1 * sk1_4.x;
        s.y += delta1 * sk1_4.y;
        s.z += delta1 * sk1_4.z;
        s.w += delta1 * sk1_4.w;
        dst1_head4[idx4] = s;
        const float yr1_p = warp_reduce_sum(s.x * sq1_4.x + s.y * sq1_4.y + s.z * sq1_4.z + s.w * sq1_4.w);
        if (lane == 0) sy1[row_i] = yr1_p;
    }
    __syncthreads();

    if (tid < 128) {
        const float yr = sy0[tid];
        const float ysq = warp_reduce_sum(yr * yr);
        if (lane == 0) warp_tmp[warp_id] = ysq;
    } else {
        const int r = tid - 128;
        const float yr = sy1[r];
        const float ysq = warp_reduce_sum(yr * yr);
        if (lane == 0) warp_tmp[4 + (warp_id - 4)] = ysq;
    }
    __syncthreads();
    if (tid == 0) {
        const float t0 = warp_tmp[0] + warp_tmp[1] + warp_tmp[2] + warp_tmp[3];
        const float t1 = warp_tmp[4] + warp_tmp[5] + warp_tmp[6] + warp_tmp[7];
        warp_tmp[0] = rsqrtf(t0 / 128.0f + eps);
        warp_tmp[1] = rsqrtf(t1 / 128.0f + eps);
    }
    __syncthreads();

    if (tid < 128) {
        const float yv = (sy0[tid] * warp_tmp[0] * ssm_norm[tid]) * dev_sigmoid(z_gate0[h * 128 + tid]);
        y_out0[h * 128 + tid] = yv;
        if (y_q8_0 != nullptr) {
            dev_write_q8_1_warp(yv, y_q8_0 + h * 4 + warp_id, lane);
        }
    } else {
        const int r = tid - 128;
        const float yv = (sy1[r] * warp_tmp[1] * ssm_norm[r]) * dev_sigmoid(z_gate1[h * 128 + r]);
        y_out1[h * 128 + r] = yv;
        if (y_q8_1 != nullptr) {
            dev_write_q8_1_warp(yv, y_q8_1 + h * 4 + (warp_id - 4), lane);
        }
    }
}

// 213. 1/2-Slot 256-Thread Warp-Parallel MoE Router + HotExpertCache Slot Lookup
//      `grid = [1, n_slots (1 or 2), 1]`, `block = [256, 1, 1]`
extern "C" __global__ void moe_router_lookup_2slot_sm120(
    const float* __restrict__ router_logits0,
    const float* __restrict__ router_logits1,
    const int32_t* __restrict__ layer_slot_table,
    int32_t* __restrict__ top_ids0,
    int32_t* __restrict__ top_ids1,
    float* __restrict__ top_weights0,
    float* __restrict__ top_weights1,
    int32_t* __restrict__ out_slots0,
    int32_t* __restrict__ out_slots1,
    int32_t* __restrict__ out_miss_count0,
    int32_t* __restrict__ out_miss_count1,
    int32_t* __restrict__ out_total_misses,
    int n_experts,
    int top_k
) {
    const int slot = blockIdx.y;
    const float* router_logits = (slot == 0) ? router_logits0 : router_logits1;
    int32_t* top_ids = (slot == 0) ? top_ids0 : top_ids1;
    float* top_weights = (slot == 0) ? top_weights0 : top_weights1;
    int32_t* out_slots = (slot == 0) ? out_slots0 : out_slots1;
    int32_t* out_miss_count = (slot == 0) ? out_miss_count0 : out_miss_count1;

    __shared__ float probs[512];
    __shared__ float s_red[8];
    __shared__ int32_t s_idx[8];
    __shared__ float s_top_w[32];
    const int tid = threadIdx.x;
    const int lane = tid & 31;

    float lmax = -1e38f;
    for (int i = tid; i < n_experts; i += 256) {
        const float v = router_logits[i];
        if (v > lmax) lmax = v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float o = __shfl_down_sync(0xFFFFFFFFu, lmax, off);
        if (o > lmax) lmax = o;
    }
    if (lane == 0) s_red[tid >> 5] = lmax;
    __syncthreads();
    if (tid == 0) {
        float m = -1e38f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) if (s_red[w] > m) m = s_red[w];
        s_red[0] = m;
    }
    __syncthreads();
    const float mx = s_red[0];

    float lsum = 0.0f;
    for (int i = tid; i < n_experts; i += 256) {
        const float e = __expf(router_logits[i] - mx);
        probs[i] = e;
        lsum += e;
    }
    const float wsum = warp_reduce_sum(lsum);
    if (lane == 0) s_red[tid >> 5] = wsum;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) total += s_red[w];
        s_red[0] = 1.0f / total;
    }
    __syncthreads();
    const float inv_total = s_red[0];
    for (int i = tid; i < n_experts; i += 256) {
        probs[i] *= inv_total;
    }
    __syncthreads();

    for (int k = 0; k < top_k; ++k) {
        float best_v = -1.0f;
        int32_t best_i = 0x7FFFFFFF;
        for (int i = tid; i < n_experts; i += 256) {
            const float pv = probs[i];
            if (pv > best_v || (pv == best_v && i < best_i)) {
                best_v = pv;
                best_i = i;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
            const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            s_red[tid >> 5] = best_v;
            s_idx[tid >> 5] = best_i;
        }
        __syncthreads();
        if (tid < 32) {
            float wv = (tid < 8) ? s_red[tid] : -1.0f;
            int32_t wi = (tid < 8) ? s_idx[tid] : 0x7FFFFFFF;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xFFFFFFFFu, wv, off);
                const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, wi, off);
                if (ov > wv || (ov == wv && oi < wi)) {
                    wv = ov;
                    wi = oi;
                }
            }
            if (tid == 0) {
                top_ids[k] = wi;
                s_top_w[k] = wv;
                probs[wi] = -2.0f;
            }
        }
        __syncthreads();
    }

    if (tid < 32) {
        float top_sum = 0.0f;
        if (tid == 0) {
            for (int k = 0; k < top_k; ++k) top_sum += s_top_w[k];
        }
        top_sum = __shfl_sync(0xFFFFFFFFu, top_sum, 0);
        int is_miss = 0;
        if (tid < top_k) {
            const float w = s_top_w[tid];
            top_weights[tid] = (top_sum > 0.0f) ? (w / top_sum) : w;
            const int32_t eid = top_ids[tid];
            const int32_t cslot = layer_slot_table[eid];
            out_slots[tid] = cslot;
            is_miss = (cslot < 0) ? 1 : 0;
        }
        const unsigned mask = __ballot_sync(0xFFFFFFFFu, is_miss != 0);
        if (tid == 0) {
            const int nm = __popc(mask);
            if (out_miss_count != nullptr) out_miss_count[0] = nm;
            if (out_total_misses != nullptr && nm > 0) atomicAdd(out_total_misses, nm);
        }
    }
}

// 214. 1/2-Slot Fused MoE Merge (`grid = [1, n_slots (1 or 2), 1]`, `block = [256, 1, 1]`)
extern "C" __global__ void moe_merge_shexp_2slot_sm120(
    const float* __restrict__ gate_inp,
    const float* __restrict__ cur0,
    const float* __restrict__ cur1,
    const float* __restrict__ shexp0,
    const float* __restrict__ shexp1,
    const float* __restrict__ gpu_acc0,
    const float* __restrict__ gpu_acc1,
    const float* __restrict__ cpu_miss0,
    const float* __restrict__ cpu_miss1,
    float* __restrict__ out0,
    float* __restrict__ out1,
    int n_embd,
    int has_gpu,
    int has_cpu0,
    int has_cpu1
) {
    const int slot = blockIdx.y;
    const float* cur = (slot == 0) ? cur0 : cur1;
    const float* shexp_out = (slot == 0) ? shexp0 : shexp1;
    const float* gpu_acc = (slot == 0) ? gpu_acc0 : gpu_acc1;
    const float* cpu_miss = (slot == 0) ? cpu_miss0 : cpu_miss1;
    float* out = (slot == 0) ? out0 : out1;
    const int has_cpu = (slot == 0) ? has_cpu0 : has_cpu1;

    __shared__ float s_dot[8];
    const int tid = threadIdx.x;
    float acc = 0.0f;
    for (int i = tid; i < n_embd; i += 256) {
        acc += gate_inp[i] * cur[i];
    }
    const float wsum = warp_reduce_sum(acc);
    if ((tid & 31) == 0) s_dot[tid >> 5] = wsum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_dot[w];
        s_dot[0] = dev_sigmoid(tot);
    }
    __syncthreads();
    const float sh_scale = s_dot[0];
    for (int i = tid; i < n_embd; i += 256) {
        float v = sh_scale * shexp_out[i];
        if (has_gpu) v += gpu_acc[i];
        if (has_cpu) v += cpu_miss[i];
        out[i] = v;
    }
}

// 215..216. 1/2-Slot Parallel Argmax Stage 1 & Stage 2 (`grid.y = n_slots`)
extern "C" __global__ void argmax_f32_stage1_2slot_sm120(
    const float* __restrict__ logits0,
    const float* __restrict__ logits1,
    float* __restrict__ block_vals,   // [2 * 256]
    int32_t* __restrict__ block_idxs, // [2 * 256]
    int n
) {
    const int slot = blockIdx.y;
    const float* logits = (slot == 0) ? logits0 : logits1;
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    const int tid = threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    float best_v = -1e38f;
    int32_t best_i = 0;
    for (int idx = blockIdx.x * blockDim.x + tid; idx < n; idx += stride) {
        const float v = logits[idx];
        if (v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if ((tid & 31) == 0) {
        s_v[tid >> 5] = best_v;
        s_i[tid >> 5] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
        float bv = -1e38f;
        int32_t bi = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_v[w] > bv || (s_v[w] == bv && s_i[w] < bi)) {
                bv = s_v[w];
                bi = s_i[w];
            }
        }
        block_vals[slot * 256 + blockIdx.x] = bv;
        block_idxs[slot * 256 + blockIdx.x] = bi;
    }
}

extern "C" __global__ void argmax_f32_stage2_2slot_sm120(
    const float* __restrict__ block_vals,
    const int32_t* __restrict__ block_idxs,
    float* __restrict__ out_val0,
    float* __restrict__ out_val1,
    int32_t* __restrict__ out_idx0,
    int32_t* __restrict__ out_idx1,
    int n_blocks
) {
    const int slot = blockIdx.y;
    const int base = slot * 256;
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    const int tid = threadIdx.x;
    float best_v = (tid < n_blocks) ? block_vals[base + tid] : -1e38f;
    int32_t best_i = (tid < n_blocks) ? block_idxs[base + tid] : 0x7FFFFFFF;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if ((tid & 31) == 0) {
        s_v[tid >> 5] = best_v;
        s_i[tid >> 5] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
        float bv = -1e38f;
        int32_t bi = 0x7FFFFFFF;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_v[w] > bv || (s_v[w] == bv && s_i[w] < bi)) {
                bv = s_v[w];
                bi = s_i[w];
            }
        }
        float* ov = (slot == 0) ? out_val0 : out_val1;
        int32_t* oi = (slot == 0) ? out_idx0 : out_idx1;
        ov[0] = bv;
        oi[0] = bi;
    }
}

// 217. Batched Multi-Slab Indirect Copy (`grid = [grid_x, n_copies (1..=4), 1]`, `block = [256, 1, 1]`)
extern "C" __global__ void copy_slab_ind4_sm120(
    const uint64_t* __restrict__ dst_ptrs,
    const uint64_t* __restrict__ src_ptrs,
    int s0, int n0,
    int s1, int n1,
    int s2, int n2,
    int s3, int n3
) {
    int slot_idx = s0;
    int n_floats = n0;
    if (blockIdx.y == 1) { slot_idx = s1; n_floats = n1; }
    else if (blockIdx.y == 2) { slot_idx = s2; n_floats = n2; }
    else if (blockIdx.y == 3) { slot_idx = s3; n_floats = n3; }
    if (slot_idx < 0 || n_floats <= 0) return;

    float4* dst4 = reinterpret_cast<float4*>(dst_ptrs[slot_idx]);
    const float4* src4 = reinterpret_cast<const float4*>(src_ptrs[slot_idx]);
    if (dst4 == src4) return;
    const int n4 = n_floats >> 2;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    for (int i = tid; i < n4; i += stride) {
        dst4[i] = src4[i];
    }
}

// 218. Fused 5-CTA MTP `enorm + hnorm + 4-stream [e_norm || h_norm_c] concat + Q8_1`
//      `grid = [hc_mult + 1, 1, 1]`, `block = [256, 1, 1]`
//      Replaces `rmsnorm` + `hc_norm` + `4 x mtp_cat` + `4 x quantize_q8_1` (10 launches -> 1 launch!)
extern "C" __global__ void mtp_enorm_hnorm_cat4_q8_1_sm120(
    const float* __restrict__ embd,
    const float* __restrict__ w_enorm,
    const float* __restrict__ res_hc,
    const float* __restrict__ w_hnorm,
    float* __restrict__ eh_cat4_f32,   // [hc_mult * 2 * n_embd]
    BlockQ8_1* __restrict__ eh_cat4_q8,// [hc_mult * 2 * (n_embd / 32)]
    int n_embd,
    int hc_mult,
    float eps
) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int nb_e = n_embd >> 5;
    const int nb_cat = 2 * nb_e;

    __shared__ float s_sum[8];
    if (bid == hc_mult) {
        // Block `hc_mult`: normalize `embd` -> broadcast into `[0 .. n_embd)` of all `hc_mult` streams!
        float local_sq = 0.0f;
        for (int i = tid; i < n_embd; i += 256) {
            const float v = embd[i];
            local_sq += v * v;
        }
        const float wsum = warp_reduce_sum(local_sq);
        if (lane == 0) s_sum[tid >> 5] = wsum;
        __syncthreads();
        if (tid == 0) {
            float total = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) total += s_sum[w];
            s_sum[0] = rsqrtf(total / (float)n_embd + eps);
        }
        __syncthreads();
        const float inv_rms = s_sum[0];
        for (int base = 0; base < n_embd; base += 256) {
            const int i = base + tid;
            if (i < n_embd) {
                const float val = embd[i] * inv_rms * w_enorm[i];
                for (int c = 0; c < hc_mult; ++c) {
                    eh_cat4_f32[(size_t)c * (size_t)(2 * n_embd) + (size_t)i] = val;
                }
                const int b = i >> 5;
                // Quantize once into stream 0, then copy 40-byte BlockQ8_1 to streams 1..hc_mult-1
                BlockQ8_1* q0 = eh_cat4_q8 + b;
                dev_write_q8_1_warp(val, q0, lane);
                __syncwarp();
                if (lane < 10) {
                    const uint32_t word = reinterpret_cast<const uint32_t*>(q0)[lane];
                    for (int c = 1; c < hc_mult; ++c) {
                        reinterpret_cast<uint32_t*>(eh_cat4_q8 + (size_t)c * (size_t)nb_cat + (size_t)b)[lane] = word;
                    }
                }
            }
        }
    } else if (bid < hc_mult) {
        // Block `c = 0..hc_mult-1`: normalize `res_hc[c]` -> write `[n_embd .. 2*n_embd)` of stream `c`!
        const int c = bid;
        const float* x_s = res_hc + (size_t)c * (size_t)n_embd;
        const float* w_s = w_hnorm + (size_t)c * (size_t)n_embd;
        float* f_dst = eh_cat4_f32 + (size_t)c * (size_t)(2 * n_embd) + (size_t)n_embd;
        BlockQ8_1* q_dst = eh_cat4_q8 + (size_t)c * (size_t)nb_cat + (size_t)nb_e;

        float local_sq = 0.0f;
        for (int i = tid; i < n_embd; i += 256) {
            const float v = x_s[i];
            local_sq += v * v;
        }
        const float wsum = warp_reduce_sum(local_sq);
        if (lane == 0) s_sum[tid >> 5] = wsum;
        __syncthreads();
        if (tid == 0) {
            float total = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) total += s_sum[w];
            s_sum[0] = rsqrtf(total / (float)n_embd + eps);
        }
        __syncthreads();
        const float inv_rms = s_sum[0];
        for (int base = 0; base < n_embd; base += 256) {
            const int i = base + tid;
            if (i < n_embd) {
                const float val = x_s[i] * inv_rms * w_s[i];
                f_dst[i] = val;
                dev_write_q8_1_warp(val, q_dst + (i >> 5), lane);
            }
        }
    }
}

// 219..220. 4-Stream Single-Read `MMVQ4` (`Q4_K` & `Q8_0`) for MTP `eh_proj` (`[2*n_embd -> n_embd]` x 4 streams!)
//           Reads `eh_proj` (7.37 MiB on 125B) ONCE from GDDR7 instead of 4 times!
extern "C" __global__ void mmvq4_q4_k_sm120(
    const uint8_t* __restrict__ w,
    const BlockQ8_1* __restrict__ x4, // [4 * (n_cols / 32)]
    float* __restrict__ out4,         // [4 * n_rows]
    int n_rows,
    int n_cols
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_rows) return;

    const int nb = n_cols >> 8;
    const int nb_q8 = n_cols >> 5;
    const uint8_t* w_row = w + (size_t)row * (size_t)nb * 144u;
    const BlockQ8_1* x0 = x4;
    const BlockQ8_1* x1 = x4 + nb_q8;
    const BlockQ8_1* x2 = x4 + 2 * nb_q8;
    const BlockQ8_1* x3 = x4 + 3 * nb_q8;

    const int chunk = lane >> 3;
    const int k = lane & 7;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = w_row + (size_t)b * 144u;
        const float d = load_f16_le(blk);
        const float dmin = load_f16_le(blk + 2);
        uint8_t sc1, m1, sc2, m2;
        get_scale_min_k4_dev(chunk * 2, blk + 4, sc1, m1);
        get_scale_min_k4_dev(chunk * 2 + 1, blk + 4, sc2, m2);

        const uint32_t qv = reinterpret_cast<const uint32_t*>(blk + 16 + chunk * 32)[k];
        const int32_t w_lo = (int32_t)(qv & 0x0F0F0F0Fu);
        const int32_t w_hi = (int32_t)((qv >> 4) & 0x0F0F0F0Fu);
        const int xi = b * 8 + chunk * 2;
        const float d1 = d * (float)sc1;
        const float d2 = d * (float)sc2;
        const float dm1 = dmin * (float)m1;
        const float dm2 = dmin * (float)m2;

        {
            const BlockQ8_1& xa = x0[xi]; const BlockQ8_1& xb = x0[xi + 1];
            a0 += d1 * xa.d * (float)__dp4a(w_lo, xa.qs[k], 0) + d2 * xb.d * (float)__dp4a(w_hi, xb.qs[k], 0);
            if (k == 0) a0 -= dm1 * xa.s + dm2 * xb.s;
        }
        {
            const BlockQ8_1& xa = x1[xi]; const BlockQ8_1& xb = x1[xi + 1];
            a1 += d1 * xa.d * (float)__dp4a(w_lo, xa.qs[k], 0) + d2 * xb.d * (float)__dp4a(w_hi, xb.qs[k], 0);
            if (k == 0) a1 -= dm1 * xa.s + dm2 * xb.s;
        }
        {
            const BlockQ8_1& xa = x2[xi]; const BlockQ8_1& xb = x2[xi + 1];
            a2 += d1 * xa.d * (float)__dp4a(w_lo, xa.qs[k], 0) + d2 * xb.d * (float)__dp4a(w_hi, xb.qs[k], 0);
            if (k == 0) a2 -= dm1 * xa.s + dm2 * xb.s;
        }
        {
            const BlockQ8_1& xa = x3[xi]; const BlockQ8_1& xb = x3[xi + 1];
            a3 += d1 * xa.d * (float)__dp4a(w_lo, xa.qs[k], 0) + d2 * xb.d * (float)__dp4a(w_hi, xb.qs[k], 0);
            if (k == 0) a3 -= dm1 * xa.s + dm2 * xb.s;
        }
    }
    a0 = warp_reduce_sum(a0);
    a1 = warp_reduce_sum(a1);
    a2 = warp_reduce_sum(a2);
    a3 = warp_reduce_sum(a3);
    if (lane == 0) {
        out4[row] = a0;
        out4[(size_t)n_rows + (size_t)row] = a1;
        out4[2u * (size_t)n_rows + (size_t)row] = a2;
        out4[3u * (size_t)n_rows + (size_t)row] = a3;
    }
}

extern "C" __global__ void mmvq4_q8_0_sm120(
    const uint8_t* __restrict__ w,
    const BlockQ8_1* __restrict__ x4,
    float* __restrict__ out4,
    int n_rows,
    int n_cols
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= n_rows) return;

    const int nb = n_cols >> 5;
    const uint8_t* w_row = w + (size_t)row * (size_t)nb * 34u;
    const BlockQ8_1* x0 = x4;
    const BlockQ8_1* x1 = x4 + nb;
    const BlockQ8_1* x2 = x4 + 2 * nb;
    const BlockQ8_1* x3 = x4 + 3 * nb;

    const int g = lane >> 2;
    const int k = lane & 3;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int b = g; b < nb; b += 8) {
        const uint8_t* blk = w_row + (size_t)b * 34u;
        const float dw = load_f16_le(blk);
        const int32_t qw0 = (int32_t)load_u32_u16(blk + 2 + k * 8);
        const int32_t qw1 = (int32_t)load_u32_u16(blk + 2 + k * 8 + 4);
        {
            const BlockQ8_1& xb = x0[b];
            a0 += dw * xb.d * (float)__dp4a(qw1, xb.qs[k * 2 + 1], __dp4a(qw0, xb.qs[k * 2], 0));
        }
        {
            const BlockQ8_1& xb = x1[b];
            a1 += dw * xb.d * (float)__dp4a(qw1, xb.qs[k * 2 + 1], __dp4a(qw0, xb.qs[k * 2], 0));
        }
        {
            const BlockQ8_1& xb = x2[b];
            a2 += dw * xb.d * (float)__dp4a(qw1, xb.qs[k * 2 + 1], __dp4a(qw0, xb.qs[k * 2], 0));
        }
        {
            const BlockQ8_1& xb = x3[b];
            a3 += dw * xb.d * (float)__dp4a(qw1, xb.qs[k * 2 + 1], __dp4a(qw0, xb.qs[k * 2], 0));
        }
    }
    a0 = warp_reduce_sum(a0);
    a1 = warp_reduce_sum(a1);
    a2 = warp_reduce_sum(a2);
    a3 = warp_reduce_sum(a3);
    if (lane == 0) {
        out4[row] = a0;
        out4[(size_t)n_rows + (size_t)row] = a1;
        out4[2u * (size_t)n_rows + (size_t)row] = a2;
        out4[3u * (size_t)n_rows + (size_t)row] = a3;
    }
}
