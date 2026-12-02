// Crucible Horizon 4 Pre-Flight (V12) — Blackwell `sm_120` SASS Kernel Suite
//
// Zero cuBLAS, zero cuDNN: every quantized GEMV, `qwen4exp` architectural operator,
// and `Qwen2.5` full-model decode primitive is implemented directly for `sm_120`
// (`BLACKWELL_COMPUTE_B` `0xCEC0`, `QMDV05_00`).
//
// Compile:
//   /usr/local/cuda/bin/nvcc -arch=sm_120 -O3 -cubin crucible/gb202/kernels/qwen4_sm120.cu -o target/qwen4_sm120.cubin

#include <cuda_fp16.h>
#include <stdint.h>

static __device__ __forceinline__ float load_f16_le(const uint8_t* p) {
    uint16_t h = (uint16_t)p[0] | ((uint16_t)p[1] << 8);
    __half hh = *reinterpret_cast<const __half*>(&h);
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
    for (int c = lane; c < n_cols; c += 32) {
        acc += w_row[c] * x[c];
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
        double freq = 1.0 / pow((double)freq_base, (2.0 * (double)i) / (double)head_dim);
        double ang = (double)pos * freq;
        float s = (float)sin(ang);
        float c = (float)cos(ang);
        const int base = h * head_dim;
        float x0 = q[base + i];
        float x1 = q[base + i + half];
        q[base + i] = x0 * c - x1 * s;
        q[base + i + half] = x0 * s + x1 * c;
    }

    if (idx < total_kv_pairs) {
        const int h = idx / half;
        const int i = idx % half;
        double freq = 1.0 / pow((double)freq_base, (2.0 * (double)i) / (double)head_dim);
        double ang = (double)pos * freq;
        float s = (float)sin(ang);
        float c = (float)cos(ang);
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
