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
    __shared__ double s_ss[4];
    float* v = conv_out + (size_t)grp * (size_t)d;

    double val = (tid < d) ? (double)v[tid] : 0.0;
    double sq = val * val;
    // Warp sum in double
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    }
    if ((tid & 31) == 0) s_ss[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        for (int w = 0; w < (blockDim.x >> 5); ++w) tot += s_ss[w];
        s_ss[0] = 1.0 / sqrt(tot + (double)eps);
    }
    __syncthreads();
    if (tid < d) {
        v[tid] = (float)(val * s_ss[0]);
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
        double freq = 1.0 / pow((double)freq_base, (2.0 * (double)tid) / (double)rope_dim);
        double ang = (double)pos * freq;
        float s = (float)sin(ang);
        float c = (float)cos(ang);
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
        double freq = 1.0 / pow((double)freq_base, (2.0 * (double)tid) / (double)rope_dim);
        double ang = (double)pos * freq;
        float s = (float)sin(ang);
        float c = (float)cos(ang);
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
        double freq = 1.0 / pow((double)freq_base, (2.0 * (double)tid) / (double)rope_dim);
        double ang = (double)block_start * freq;
        float s = (float)sin(ang);
        float c = (float)cos(ang);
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
    for (int c = lane; c < n_cols; c += 32) {
        float wv = w_row[c];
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
        double freq = 1.0 / pow((double)freq_base, (2.0 * (double)i) / (double)head_dim);
        double ang = (double)pos * freq;
        float s = (float)sin(ang);
        float c = (float)cos(ang);
        const int base = h * head_dim;
        float g0 = d_q[base + i];
        float g1 = d_q[base + i + half];
        d_q[base + i] = g0 * c + g1 * s;
        d_q[base + i + half] = -g0 * s + g1 * c;
    }

    if (idx < total_kv_pairs) {
        const int h = idx / half;
        const int i = idx % half;
        double freq = 1.0 / pow((double)freq_base, (2.0 * (double)i) / (double)head_dim);
        double ang = (double)pos * freq;
        float s = (float)sin(ang);
        float c = (float)cos(ang);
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
        double freq = 1.0 / pow((double)freq_base, (2.0 * (double)tid) / (double)rope_dim);
        double ang = (double)pos * freq;
        float s = (float)sin(ang);
        float c = (float)cos(ang);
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
        double freq = 1.0 / pow((double)freq_base, (2.0 * (double)tid) / (double)rope_dim);
        double ang = (double)pos * freq;
        float s = (float)sin(ang);
        float c = (float)cos(ang);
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
        double freq = 1.0 / pow((double)freq_base, (2.0 * (double)tid) / (double)rope_dim);
        double ang = (double)block_start * freq;
        float s = (float)sin(ang);
        float c = (float)cos(ang);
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
    __shared__ double s_inj[4][8];
    const int tid = threadIdx.x;
    const float inv_hc = 1.0f / (float)hc_mult;
    float w_c[4];
    float dw_c[4];
    for (int c = 0; c < hc_mult; ++c) {
        float s = dev_sigmoid(inject[c] * inv_hc);
        w_c[c] = 2.0f * s;
        dw_c[c] = 2.0f * s * (1.0f - s) * inv_hc;
    }
    double acc_inj[4] = {0.0, 0.0, 0.0, 0.0};
    for (int i = tid; i < n_embd; i += blockDim.x) {
        float db = 0.0f;
        float bo = block_out[i];
        for (int c = 0; c < hc_mult; ++c) {
            float dr = d_res_out[(size_t)c * (size_t)n_embd + (size_t)i];
            db += w_c[c] * dr;
            acc_inj[c] += (double)bo * (double)dr;
        }
        d_block_out[i] = db;
    }
    for (int c = 0; c < hc_mult; ++c) {
        double v = acc_inj[c];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if ((tid & 31) == 0) s_inj[c][tid >> 5] = v;
    }
    __syncthreads();
    if (tid == 0 && d_inject != nullptr) {
        for (int c = 0; c < hc_mult; ++c) {
            double tot = 0.0;
            for (int w = 0; w < (blockDim.x >> 5); ++w) tot += s_inj[c][w];
            d_inject[c] = (float)(tot * (double)dw_c[c]);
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
    const double eff_pos = (double)block_start / (double)yarn_scale;
    if (tid < half) {
        double freq = 1.0 / pow((double)freq_base, (2.0 * (double)tid) / (double)rope_dim);
        double ang = eff_pos * freq;
        float s = (float)sin(ang);
        float c = (float)cos(ang);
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
    const double eff_pos = (double)block_start / (double)yarn_scale;
    if (tid < half) {
        double freq = 1.0 / pow((double)freq_base, (2.0 * (double)tid) / (double)rope_dim);
        double ang = eff_pos * freq;
        float s = (float)sin(ang);
        float c = (float)cos(ang);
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

    float cbuf[8];
    float cw[8];
    const float* wc = conv_w + (size_t)ch * (size_t)conv_k;
    for (int k = 0; k < conv_k; ++k) {
        cbuf[k] = conv_buf[(size_t)k * (size_t)qkv_dim + (size_t)ch];
        cw[k] = wc[k];
    }

    for (int t = 0; t < batch; ++t) {
        for (int k = 0; k < conv_k - 1; ++k) {
            cbuf[k] = cbuf[k + 1];
        }
        const size_t off = (size_t)t * (size_t)qkv_dim + (size_t)ch;
        cbuf[conv_k - 1] = qkv_io[off];

        float acc = 0.0f;
        for (int k = 0; k < conv_k; ++k) {
            acc += cw[k] * cbuf[k];
        }
        qkv_io[off] = dev_silu(acc);
    }

    for (int k = 0; k < conv_k; ++k) {
        conv_buf[(size_t)k * (size_t)qkv_dim + (size_t)ch] = cbuf[k];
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
        double freq = 1.0 / pow((double)freq_base, (2.0 * (double)tid) / (double)rope_dim);
        double ang = (double)pos * freq;
        float s = (float)sin(ang);
        float c = (float)cos(ang);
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
        double freq = 1.0 / pow((double)freq_base, (2.0 * (double)tid) / (double)rope_dim);
        double ang = (double)pos * freq;
        float s = (float)sin(ang);
        float c = (float)cos(ang);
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
        const double eff_pos = (double)block_start / (double)yarn_scale;
        if (tid < half) {
            double freq = 1.0 / pow((double)freq_base, (2.0 * (double)tid) / (double)rope_dim);
            double ang = eff_pos * freq;
            float s = (float)sin(ang);
            float c = (float)cos(ang);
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
    const bool use_sparse = (kept_batch != nullptr) && (seq_len > indexer_top_k) && (n_pool > top_blocks);
    const int32_t* kept_t = use_sparse ? (kept_batch + (size_t)tok * (size_t)top_blocks) : nullptr;
    const int total_steps = use_sparse ? (top_blocks * kpool + tail_len) : seq_len;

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
        float v = (g_l > 0.0f) ? (g_acc / g_l) : 0.0f;
        out_batch[((size_t)tok * (size_t)n_head + (size_t)h) * (size_t)head_dim + (size_t)tid] =
            v * dev_sigmoid(gh[tid]);
    }
}
