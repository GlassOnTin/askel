#!/usr/bin/env python3
"""
Plane C (0000:01:00.0, CUDA 13.3 Driver API) + CPU FP64 Reference Parity Runner
for Crucible Horizon 2 Stage C (V7).

Loads the exact host-assembled `.cache/sm120_stage_c.cubin` SASS binary on Plane C
RTX 5090 (`0000:01:00.0`), runs every Stage C primitive and the composed
4-prefill + 4-decode Hybrid-SSM + Paged-Attention + Sparse-MoE + LoRA block,
computes exact FNV-1a-64 digests + CPU FP64 max-abs & relative-L2 errors, and
optionally compares them bit-for-bit against a bare-metal `0000:49:00.0` JSON log.
"""

import ctypes
import json
import math
import struct
import sys

# Fixed Stage C dimensions (must match crucible/gb202/src/stage_c.rs)
MAT_M = 16
MAT_N = 64
MAT_K = 128
BLOCK_K = 32
LORA_RANK = 8
LORA_SCALE = 0.25

DIM = 128
N_HEADS = 4
HEAD_DIM = 32
STATE_DIM = 16
D_FF = 64
N_EXPERTS = 16
TOP_K = 4
KV_PAGE_TOKENS = 4
PREFILL_TOKENS = 4
DECODE_TOKENS = 4
TOTAL_TOKENS = PREFILL_TOKENS + DECODE_TOKENS  # 8 (crosses 2 VRAM KV pages)
RMS_EPS = 1e-5


def fnv1a64(data: bytes) -> int:
    h = 0xCBF29CE484222325
    for b in data:
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def f32_bits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", v))[0]


def bits_to_f32(b: int) -> float:
    return struct.unpack("<f", struct.pack("<I", b & 0xFFFFFFFF))[0]


def f32_to_bf16(v: float) -> int:
    b = f32_bits(v)
    return ((b + 0x7FFF + ((b >> 16) & 1)) >> 16) & 0xFFFF


def bf16_to_f32(h: int) -> float:
    return bits_to_f32((h & 0xFFFF) << 16)


def e4m3_to_f64(byte: int) -> float:
    sign = -1.0 if (byte & 0x80) else 1.0
    exp = (byte >> 3) & 0xF
    mant = byte & 0x7
    if exp == 0xF and mant == 0x7:
        return float("nan")
    if exp == 0:
        return sign * (mant / 8.0) * (2.0 ** -6)
    return sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))


# Precompute E4M3FN lookup table for fast exact nearest-value quantization
E4M3_VALS = [(b, e4m3_to_f64(b)) for b in range(256) if not ((b & 0x7F) == 0x7F)]


def f64_to_e4m3(v: float) -> int:
    if v > 448.0:
        v = 448.0
    elif v < -448.0:
        v = -448.0
    best_b = 0
    best_err = 1e30
    for b, ev in E4M3_VALS:
        err = abs(ev - v)
        if err < best_err:
            best_err = err
            best_b = b
    return best_b


class XorShift64:
    def __init__(self, seed: int):
        self.state = seed & 0xFFFFFFFFFFFFFFFF

    def next_u64(self) -> int:
        x = self.state
        x ^= (x << 13) & 0xFFFFFFFFFFFFFFFF
        x ^= (x >> 7) & 0xFFFFFFFFFFFFFFFF
        x ^= (x << 17) & 0xFFFFFFFFFFFFFFFF
        self.state = x
        return x

    def next_f32(self, scale: float) -> float:
        # Signed integer in [-127..127] scaled by scale/128.0 (exact match in Rust)
        raw = (self.next_u64() % 255) - 127
        return bits_to_f32(f32_bits(float(raw) * (scale / 128.0)))


def gen_f32_vec(seed: int, n: int, scale: float) -> list[float]:
    rng = XorShift64(seed)
    return [rng.next_f32(scale) for _ in range(n)]


def gen_bf16_vec(seed: int, n: int, scale: float) -> list[int]:
    return [f32_to_bf16(v) for v in gen_f32_vec(seed, n, scale)]


def gen_fp8_blocks(seed: int, n: int, k: int, scale: float) -> tuple[bytes, list[float]]:
    vals = gen_f32_vec(seed, n * k, scale)
    num_blocks = k // BLOCK_K
    fp8_bytes = bytearray(n * k)
    scales = [0.0] * (n * num_blocks)
    for row in range(n):
        for blk in range(num_blocks):
            base = row * k + blk * BLOCK_K
            block_vals = vals[base : base + BLOCK_K]
            m_abs = max(abs(x) for x in block_vals)
            sc = bits_to_f32(f32_bits(m_abs / 240.0 if m_abs > 1e-6 else 1.0))
            scales[row * num_blocks + blk] = sc
            for i in range(BLOCK_K):
                fp8_bytes[base + i] = f64_to_e4m3(block_vals[i] / sc)
    return bytes(fp8_bytes), scales


def gen_q4_0_blocks(seed: int, n: int, k: int, scale: float) -> tuple[bytes, list[float]]:
    vals = gen_f32_vec(seed, n * k, scale)
    num_blocks = k // BLOCK_K
    nibbles = bytearray(n * (k // 2))
    scales = [0.0] * (n * num_blocks)
    for row in range(n):
        for blk in range(num_blocks):
            base = row * k + blk * BLOCK_K
            block_vals = vals[base : base + BLOCK_K]
            m_abs = max(abs(x) for x in block_vals)
            sc = bits_to_f32(f32_bits(m_abs / 7.0 if m_abs > 1e-6 else 1.0))
            scales[row * num_blocks + blk] = sc
            for bi in range(16):
                v0 = block_vals[bi * 2] / sc
                v1 = block_vals[bi * 2 + 1] / sc
                q0 = max(-8, min(7, int(math.floor(v0 + 0.5)))) + 8
                q1 = max(-8, min(7, int(math.floor(v1 + 0.5)))) + 8
                nibbles[row * (k // 2) + blk * 16 + bi] = (q1 << 4) | (q0 & 0xF)
    return bytes(nibbles), scales


def gen_rope_tables(max_seq: int, head_dim: int) -> tuple[list[float], list[float]]:
    half = head_dim // 2
    cos_tab = []
    sin_tab = []
    for pos in range(max_seq):
        for i in range(half):
            # theta = pos / (10000 ** (2*i / head_dim))
            freq = 1.0 / (10000.0 ** ((2.0 * i) / float(head_dim)))
            ang = float(pos) * freq
            cos_tab.append(bits_to_f32(f32_bits(math.cos(ang))))
            sin_tab.append(bits_to_f32(f32_bits(math.sin(ang))))
    return cos_tab, sin_tab


def pack_f32(vals: list[float]) -> bytes:
    return struct.pack(f"<{len(vals)}f", *vals)


def unpack_f32(buf: bytes) -> list[float]:
    return list(struct.unpack(f"<{len(buf)//4}f", buf))


def pack_u16(vals: list[int]) -> bytes:
    return struct.pack(f"<{len(vals)}H", *vals)


def pack_u64(vals: list[int]) -> bytes:
    return struct.pack(f"<{len(vals)}Q", *vals)


def error_metrics(gpu_vals: list[float], ref_f64: list[float]) -> tuple[float, float]:
    max_abs = 0.0
    num = 0.0
    den = 0.0
    for g, r in zip(gpu_vals, ref_f64):
        d = abs(float(g) - r)
        if d > max_abs:
            max_abs = d
        num += d * d
        den += r * r
    rel_l2 = math.sqrt(num / den) if den > 0.0 else math.sqrt(num)
    return max_abs, rel_l2


# ---------------------------------------------------------------------------
# Pure CPU FP64 Reference Implementations (honest math, zero shortcuts)
# ---------------------------------------------------------------------------
def cpu_rmsnorm_rope(x, gamma, cos_tab, sin_tab, n_tokens, dim, head_dim, pos_offset, eps):
    out = [0.0] * (n_tokens * dim)
    half = head_dim // 2
    for t in range(n_tokens):
        row = x[t * dim : (t + 1) * dim]
        mean_sq = sum(v * v for v in row) / float(dim)
        inv_rms = 1.0 / math.sqrt(mean_sq + eps)
        normed = [row[d] * inv_rms * gamma[d] for d in range(dim)]
        if cos_tab is None:
            for d in range(dim):
                out[t * dim + d] = normed[d]
        else:
            pos = pos_offset + t
            for h in range(dim // head_dim):
                hb = h * head_dim
                for i in range(half):
                    c = cos_tab[pos * half + i]
                    s = sin_tab[pos * half + i]
                    x0 = normed[hb + i]
                    x1 = normed[hb + i + half]
                    out[t * dim + hb + i] = x0 * c - x1 * s
                    out[t * dim + hb + i + half] = x0 * s + x1 * c
    return out


def cpu_matmul_bf16_lora(x_bf16, w_bf16, lora_a, lora_b, m, n, k, rank, lora_scale):
    xf = [bf16_to_f32(v) for v in x_bf16]
    wf = [bf16_to_f32(v) for v in w_bf16]
    out = [0.0] * (m * n)
    for row in range(m):
        for col in range(n):
            acc = sum(xf[row * k + kk] * wf[col * k + kk] for kk in range(k))
            if rank > 0:
                for r in range(rank):
                    dot = sum(xf[row * k + kk] * lora_a[r * k + kk] for kk in range(k))
                    acc += lora_scale * dot * lora_b[col * rank + r]
            out[row * n + col] = acc
    return out


def cpu_matmul_fp8(x, w_fp8, w_scales, m, n, k, block_k):
    num_blocks = k // block_k
    out = [0.0] * (m * n)
    for row in range(m):
        for col in range(n):
            acc = 0.0
            for kk in range(k):
                w = e4m3_to_f64(w_fp8[col * k + kk]) * w_scales[col * num_blocks + kk // block_k]
                acc += x[row * k + kk] * w
            out[row * n + col] = acc
    return out


def cpu_matmul_q4_0_lora(x, w_nibbles, w_scales, lora_a, lora_b, m, n, k, rank, lora_scale):
    num_blocks = k // BLOCK_K
    out = [0.0] * (m * n)
    for row in range(m):
        for col in range(n):
            acc = 0.0
            for blk in range(num_blocks):
                sc = w_scales[col * num_blocks + blk]
                bacc = 0.0
                for bi in range(16):
                    byte = w_nibbles[col * (k // 2) + blk * 16 + bi]
                    q0 = float((byte & 0xF) - 8)
                    q1 = float(((byte >> 4) & 0xF) - 8)
                    bacc += x[row * k + blk * 32 + bi * 2] * q0
                    bacc += x[row * k + blk * 32 + bi * 2 + 1] * q1
                acc += bacc * sc
            if rank > 0:
                for r in range(rank):
                    dot = sum(x[row * k + kk] * lora_a[r * k + kk] for kk in range(k))
                    acc += lora_scale * dot * lora_b[col * rank + r]
            out[row * n + col] = acc
    return out


def cpu_moe_router_topk(x, w_router, n_tokens, dim, n_experts, top_k):
    ids = []
    weights = []
    for t in range(n_tokens):
        logits = [
            sum(x[t * dim + d] * w_router[e * dim + d] for d in range(dim))
            for e in range(n_experts)
        ]
        used = [False] * n_experts
        sel_id = []
        sel_val = []
        for _ in range(top_k):
            best_e = 0
            best_v = -1e30
            for e in range(n_experts):
                if not used[e] and logits[e] > best_v:
                    best_v = logits[e]
                    best_e = e
            used[best_e] = True
            sel_id.append(best_e)
            sel_val.append(best_v)
        mx = max(sel_val)
        exps = [math.exp(v - mx) for v in sel_val]
        s = sum(exps)
        ids.extend(sel_id)
        weights.extend([v / s for v in exps])
    return ids, weights


def cpu_moe_swiglu(x, residual, ids, weights, w_gate, w_up, w_down, lora_a, lora_b, n_tokens, dim, d_ff, top_k, rank, lora_scale):
    out = [0.0] * (n_tokens * dim)
    wg = [bf16_to_f32(v) for v in w_gate]
    wu = [bf16_to_f32(v) for v in w_up]
    wd = [bf16_to_f32(v) for v in w_down]
    for t in range(n_tokens):
        xt = x[t * dim : (t + 1) * dim]
        acc = list(residual[t * dim : (t + 1) * dim]) if residual is not None else [0.0] * dim
        for k_idx in range(top_k):
            e = ids[t * top_k + k_idx]
            wk = weights[t * top_k + k_idx]
            eb = e * d_ff * dim
            act = [0.0] * d_ff
            for f in range(d_ff):
                g = sum(xt[d] * wg[eb + f * dim + d] for d in range(dim))
                u = sum(xt[d] * wu[eb + f * dim + d] for d in range(dim))
                act[f] = (g / (1.0 + math.exp(-g))) * u
            for d in range(dim):
                oe = sum(act[f] * wd[eb + d * d_ff + f] for f in range(d_ff))
                acc[d] += wk * oe
        if rank > 0:
            h_lora = [sum(xt[d] * lora_a[r * dim + d] for d in range(dim)) for r in range(rank)]
            for d in range(dim):
                acc[d] += lora_scale * sum(h_lora[r] * lora_b[d * rank + r] for r in range(rank))
        for d in range(dim):
            out[t * dim + d] = acc[d]
    return out


def cpu_ssm_step(x, residual, w_in, w_out, ssm_state, dim, n_heads, state_dim, head_dim):
    win = [bf16_to_f32(v) for v in w_in]
    wout = [bf16_to_f32(v) for v in w_out]
    n_hs = n_heads * state_dim
    off_k = n_hs * dim
    off_v = 2 * n_hs * dim
    off_g = off_v + dim * dim
    q = [sum(x[d] * win[i * dim + d] for d in range(dim)) for i in range(n_hs)]
    k = [sum(x[d] * win[off_k + i * dim + d] for d in range(dim)) / math.sqrt(state_dim) for i in range(n_hs)]
    v = [sum(x[d] * win[off_v + i * dim + d] for d in range(dim)) for i in range(dim)]
    alpha = [1.0 / (1.0 + math.exp(-sum(x[d] * win[off_g + h * dim + d] for d in range(dim)))) for h in range(n_heads)]
    y = [0.0] * dim
    for h in range(n_heads):
        for j in range(head_dim):
            acc = 0.0
            for i in range(state_dim):
                sidx = h * state_dim * head_dim + i * head_dim + j
                s_new = alpha[h] * ssm_state[sidx] + k[h * state_dim + i] * v[h * head_dim + j]
                ssm_state[sidx] = s_new
                acc += q[h * state_dim + i] * s_new
            y[h * head_dim + j] = acc
    out = [
        (residual[d] if residual is not None else 0.0) + sum(y[kk] * wout[d * dim + kk] for kk in range(dim))
        for d in range(dim)
    ]
    return out


def cpu_paged_attn_step(x, residual, w_qkv, w_o, kv_pages, pos, dim, n_heads, head_dim, page_tokens):
    wqkv = [bf16_to_f32(v) for v in w_qkv]
    wo = [bf16_to_f32(v) for v in w_o]
    q = [sum(x[kk] * wqkv[d * dim + kk] for kk in range(dim)) for d in range(dim)]
    k = [sum(x[kk] * wqkv[(dim + d) * dim + kk] for kk in range(dim)) for d in range(dim)]
    v = [sum(x[kk] * wqkv[(2 * dim + d) * dim + kk] for kk in range(dim)) for d in range(dim)]
    p_idx = pos // page_tokens
    slot = pos % page_tokens
    v_off = page_tokens * dim
    for d in range(dim):
        kv_pages[p_idx][slot * dim + d] = k[d]
        kv_pages[p_idx][v_off + slot * dim + d] = v[d]
    attn_out = [0.0] * dim
    inv_sqrt = 1.0 / math.sqrt(head_dim)
    for h in range(n_heads):
        scores = []
        for p in range(pos + 1):
            pp = p // page_tokens
            ps = p % page_tokens
            dot = sum(q[h * head_dim + j] * kv_pages[pp][ps * dim + h * head_dim + j] for j in range(head_dim))
            scores.append(dot * inv_sqrt)
        mx = max(scores)
        exps = [math.exp(s - mx) for s in scores]
        se = sum(exps)
        probs = [e / se for e in exps]
        for j in range(head_dim):
            val = 0.0
            for p in range(pos + 1):
                pp = p // page_tokens
                ps = p % page_tokens
                val += probs[p] * kv_pages[pp][v_off + ps * dim + h * head_dim + j]
            attn_out[h * head_dim + j] = val
    out = [
        (residual[d] if residual is not None else 0.0) + sum(attn_out[kk] * wo[d * dim + kk] for kk in range(dim))
        for d in range(dim)
    ]
    return out


# ---------------------------------------------------------------------------
# CUDA Driver API Helper targeting Plane C 0000:01:00.0 ONLY
# ---------------------------------------------------------------------------
class CudaDriver:
    def __init__(self, target_bdf="0000:01:00.0"):
        self.lib = ctypes.CDLL("libcuda.so.1")
        self._check(self.lib.cuInit(0), "cuInit")
        count = ctypes.c_int(0)
        self._check(self.lib.cuDeviceGetCount(ctypes.byref(count)), "cuDeviceGetCount")
        chosen = None
        for idx in range(count.value):
            dev = ctypes.c_int(0)
            self._check(self.lib.cuDeviceGet(ctypes.byref(dev), idx), "cuDeviceGet")
            buf = ctypes.create_string_buffer(32)
            self._check(self.lib.cuDeviceGetPCIBusId(buf, 32, dev), "cuDeviceGetPCIBusId")
            bdf = buf.value.decode().lower()
            if bdf == target_bdf.lower():
                chosen = dev
                break
        if chosen is None:
            raise RuntimeError(f"Plane C target GPU {target_bdf} not found among {count.value} CUDA devices")
        self.dev = chosen
        self.ctx = ctypes.c_void_p()
        self._check(self.lib.cuCtxCreate_v2(ctypes.byref(self.ctx), 0, self.dev), "cuCtxCreate_v2")
        self.allocs = []

    def _check(self, rc, name):
        if rc != 0:
            raise RuntimeError(f"CUDA driver call {name} failed with error {rc}")

    def load_module(self, cubin_bytes: bytes):
        mod = ctypes.c_void_p()
        self._check(self.lib.cuModuleLoadData(ctypes.byref(mod), cubin_bytes), "cuModuleLoadData")
        return mod

    def get_func(self, mod, name: str):
        fn = ctypes.c_void_p()
        self._check(self.lib.cuModuleGetFunction(ctypes.byref(fn), mod, name.encode()), f"get_func({name})")
        return fn

    def alloc_h2d(self, data: bytes) -> int:
        ptr = ctypes.c_uint64(0)
        self._check(self.lib.cuMemAlloc_v2(ctypes.byref(ptr), max(len(data), 4)), "cuMemAlloc_v2")
        if len(data) > 0:
            self._check(self.lib.cuMemcpyHtoD_v2(ptr, data, len(data)), "cuMemcpyHtoD_v2")
        self.allocs.append(ptr)
        return ptr.value

    def alloc_zero(self, nbytes: int) -> int:
        return self.alloc_h2d(bytes(nbytes))

    def d2h(self, ptr: int, nbytes: int) -> bytes:
        buf = ctypes.create_string_buffer(nbytes)
        self._check(self.lib.cuMemcpyDtoH_v2(buf, ctypes.c_uint64(ptr), nbytes), "cuMemcpyDtoH_v2")
        return buf.raw

    def launch(self, fn, grid, block, args):
        c_args = []
        ptrs = (ctypes.c_void_p * len(args))()
        for i, (kind, val) in enumerate(args):
            if kind == "u64":
                c = ctypes.c_uint64(val)
            elif kind == "u32":
                c = ctypes.c_uint32(val)
            elif kind == "f32":
                c = ctypes.c_float(val)
            else:
                raise ValueError(kind)
            c_args.append(c)
            ptrs[i] = ctypes.cast(ctypes.pointer(c), ctypes.c_void_p)
        self._check(
            self.lib.cuLaunchKernel(
                fn,
                grid[0], grid[1], grid[2],
                block[0], block[1], block[2],
                0, None, ptrs, None,
            ),
            "cuLaunchKernel",
        )
        self._check(self.lib.cuCtxSynchronize(), "cuCtxSynchronize")

    def close(self):
        for p in self.allocs:
            self.lib.cuMemFree_v2(p)
        self.lib.cuCtxDestroy_v2(self.ctx)


def compare_bare_metal_log(results: dict, log_path: str) -> None:
    stage_c = None
    with open(log_path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if '"event":"gb202_stage_c"' in s:
                idx = s.find("{")
                stage_c = json.loads(s[idx:])
                break
    if stage_c is None:
        raise RuntimeError(f"no gb202_stage_c JSON event found in {log_path}")

    checks = [
        ("rmsnorm_rope", results["rmsnorm_rope"]["fnv1a64"], stage_c["rmsnorm_rope_fnv1a64"]),
        ("bf16_mma_lora", results["bf16_mma_lora"]["fnv1a64"], stage_c["bf16_mma_lora_fnv1a64"]),
        ("fp8_e4m3", results["fp8_e4m3"]["fnv1a64"], stage_c["fp8_e4m3_fnv1a64"]),
        ("q4_0_lora", results["q4_0_lora"]["fnv1a64"], stage_c["q4_0_lora_fnv1a64"]),
        (
            "composed_final_hidden",
            results["composed_hybrid_block"]["final_hidden_fnv1a64"],
            stage_c["final_hidden_fnv1a64"],
        ),
        (
            "composed_ssm_state",
            results["composed_hybrid_block"]["ssm_state_fnv1a64"],
            stage_c["ssm_state_fnv1a64"],
        ),
        (
            "composed_kv_pages",
            results["composed_hybrid_block"]["kv_pages_fnv1a64"],
            stage_c["kv_pages_fnv1a64"],
        ),
        (
            "composed_kv_page0",
            results["composed_hybrid_block"]["kv_page0_fnv1a64"],
            stage_c["kv_page0_fnv1a64"],
        ),
        (
            "composed_kv_page1",
            results["composed_hybrid_block"]["kv_page1_fnv1a64"],
            stage_c["kv_page1_fnv1a64"],
        ),
        (
            "composed_router_expert_ids",
            results["composed_hybrid_block"]["router_expert_ids"],
            stage_c["router_expert_ids"],
        ),
    ]
    mismatches = []
    for name, ref_val, bm_val in checks:
        if ref_val != bm_val:
            mismatches.append((name, ref_val, bm_val))
    results["bare_metal_parity"] = {
        "log_path": log_path,
        "checks_passed": len(checks) - len(mismatches),
        "checks_total": len(checks),
        "bit_exact": len(mismatches) == 0,
    }
    if mismatches:
        raise RuntimeError(f"Plane C vs bare-metal parity mismatches: {mismatches}")


def main():
    cubin_path = ".cache/sm120_stage_c.cubin"
    compare_log = None
    args = sys.argv[1:]
    i = 0
    while i < len(args):
        if args[i] == "--compare-log" and i + 1 < len(args):
            compare_log = args[i + 1]
            i += 2
        else:
            cubin_path = args[i]
            i += 1
    cubin = open(cubin_path, "rb").read()
    cu = CudaDriver("0000:01:00.0")
    mod = cu.load_module(cubin)

    fn_rms = cu.get_func(mod, "crucible_rmsnorm_rope")
    fn_bf16 = cu.get_func(mod, "crucible_matmul_bf16_mma_lora")
    fn_fp8 = cu.get_func(mod, "crucible_matmul_fp8_e4m3")
    fn_q4 = cu.get_func(mod, "crucible_matmul_q4_0_lora")
    fn_router = cu.get_func(mod, "crucible_moe_router_topk")
    fn_moe = cu.get_func(mod, "crucible_moe_swiglu_combine")
    fn_attn = cu.get_func(mod, "crucible_paged_causal_attn")
    fn_ssm = cu.get_func(mod, "crucible_ssm_recurrent_step")

    results = {}

    # 1. RMSNorm + RoPE standalone (4 tokens x 128)
    rms_x = gen_f32_vec(0x7001, 4 * DIM, 1.0)
    rms_g = [1.0 + v for v in gen_f32_vec(0x7002, DIM, 0.25)]
    cos_tab, sin_tab = gen_rope_tables(TOTAL_TOKENS, HEAD_DIM)
    d_rms_x = cu.alloc_h2d(pack_f32(rms_x))
    d_rms_g = cu.alloc_h2d(pack_f32(rms_g))
    d_cos = cu.alloc_h2d(pack_f32(cos_tab))
    d_sin = cu.alloc_h2d(pack_f32(sin_tab))
    d_rms_out = cu.alloc_zero(4 * DIM * 4)
    cu.launch(fn_rms, (4, 1, 1), (DIM, 1, 1), [
        ("u64", d_rms_x), ("u64", d_rms_g), ("u64", d_cos), ("u64", d_sin),
        ("u64", d_rms_out), ("u32", 4), ("u32", DIM), ("u32", HEAD_DIM), ("u32", 0), ("f32", RMS_EPS),
    ])
    rms_bytes = cu.d2h(d_rms_out, 4 * DIM * 4)
    rms_ref = cpu_rmsnorm_rope(rms_x, rms_g, cos_tab, sin_tab, 4, DIM, HEAD_DIM, 0, RMS_EPS)
    mx, rl2 = error_metrics(unpack_f32(rms_bytes), rms_ref)
    results["rmsnorm_rope"] = {"fnv1a64": f"0x{fnv1a64(rms_bytes):016x}", "max_abs_err": mx, "rel_l2_err": rl2}

    # 2. BF16 Hardware Tensor Core MMA + LoRA (16 x 64 x 128, rank=8)
    bf16_x = gen_bf16_vec(0x7101, MAT_M * MAT_K, 0.5)
    bf16_w = gen_bf16_vec(0x7102, MAT_N * MAT_K, 0.5)
    lora_a = gen_f32_vec(0x7103, LORA_RANK * MAT_K, 0.25)
    lora_b = gen_f32_vec(0x7104, MAT_N * LORA_RANK, 0.25)
    d_bx = cu.alloc_h2d(pack_u16(bf16_x))
    d_bw = cu.alloc_h2d(pack_u16(bf16_w))
    d_la = cu.alloc_h2d(pack_f32(lora_a))
    d_lb = cu.alloc_h2d(pack_f32(lora_b))
    d_bo = cu.alloc_zero(MAT_M * MAT_N * 4)
    cu.launch(fn_bf16, (MAT_N // 8, MAT_M // 16, 1), (32, 1, 1), [
        ("u64", d_bx), ("u64", d_bw), ("u64", d_la), ("u64", d_lb), ("u64", d_bo),
        ("u32", MAT_M), ("u32", MAT_N), ("u32", MAT_K), ("u32", LORA_RANK), ("f32", LORA_SCALE),
    ])
    bf16_bytes = cu.d2h(d_bo, MAT_M * MAT_N * 4)
    bf16_ref = cpu_matmul_bf16_lora(bf16_x, bf16_w, lora_a, lora_b, MAT_M, MAT_N, MAT_K, LORA_RANK, LORA_SCALE)
    mx, rl2 = error_metrics(unpack_f32(bf16_bytes), bf16_ref)
    results["bf16_mma_lora"] = {"fnv1a64": f"0x{fnv1a64(bf16_bytes):016x}", "max_abs_err": mx, "rel_l2_err": rl2}

    # 3. FP8 E4M3 Hardware Unpack Block-Scaled MatMul (16 x 64 x 128)
    fp8_x = gen_f32_vec(0x7201, MAT_M * MAT_K, 0.5)
    fp8_w, fp8_sc = gen_fp8_blocks(0x7202, MAT_N, MAT_K, 0.5)
    d_fx = cu.alloc_h2d(pack_f32(fp8_x))
    d_fw = cu.alloc_h2d(fp8_w)
    d_fs = cu.alloc_h2d(pack_f32(fp8_sc))
    d_fo = cu.alloc_zero(MAT_M * MAT_N * 4)
    cu.launch(fn_fp8, (MAT_N // 16, MAT_M // 16, 1), (16, 16, 1), [
        ("u64", d_fx), ("u64", d_fw), ("u64", d_fs), ("u64", d_fo),
        ("u32", MAT_M), ("u32", MAT_N), ("u32", MAT_K), ("u32", BLOCK_K),
    ])
    fp8_bytes = cu.d2h(d_fo, MAT_M * MAT_N * 4)
    fp8_ref = cpu_matmul_fp8(fp8_x, fp8_w, fp8_sc, MAT_M, MAT_N, MAT_K, BLOCK_K)
    mx, rl2 = error_metrics(unpack_f32(fp8_bytes), fp8_ref)
    results["fp8_e4m3"] = {"fnv1a64": f"0x{fnv1a64(fp8_bytes):016x}", "max_abs_err": mx, "rel_l2_err": rl2}

    # 4. Q4_0 Block-Scaled Dequant MatMul + LoRA (16 x 64 x 128, rank=8)
    q4_x = gen_f32_vec(0x7301, MAT_M * MAT_K, 0.5)
    q4_nib, q4_sc = gen_q4_0_blocks(0x7302, MAT_N, MAT_K, 0.5)
    d_qx = cu.alloc_h2d(pack_f32(q4_x))
    d_qn = cu.alloc_h2d(q4_nib)
    d_qs = cu.alloc_h2d(pack_f32(q4_sc))
    d_qo = cu.alloc_zero(MAT_M * MAT_N * 4)
    cu.launch(fn_q4, (MAT_N // 16, MAT_M // 16, 1), (16, 16, 1), [
        ("u64", d_qx), ("u64", d_qn), ("u64", d_qs), ("u64", d_la), ("u64", d_lb), ("u64", d_qo),
        ("u32", MAT_M), ("u32", MAT_N), ("u32", MAT_K), ("u32", LORA_RANK), ("f32", LORA_SCALE),
    ])
    q4_bytes = cu.d2h(d_qo, MAT_M * MAT_N * 4)
    q4_ref = cpu_matmul_q4_0_lora(q4_x, q4_nib, q4_sc, lora_a, lora_b, MAT_M, MAT_N, MAT_K, LORA_RANK, LORA_SCALE)
    mx, rl2 = error_metrics(unpack_f32(q4_bytes), q4_ref)
    results["q4_0_lora"] = {"fnv1a64": f"0x{fnv1a64(q4_bytes):016x}", "max_abs_err": mx, "rel_l2_err": rl2}

    # 5. Composed Hybrid Block: 4-Prefill + 4-Decode
    #    RMSNorm+RoPE -> Hybrid SSM (VRAM S) -> RMSNorm+RoPE -> Paged Causal Attn (2 VRAM KV pages)
    #    -> RMSNorm -> Sparse Grouped MoE (E=16, K=4, SwiGLU) + active LoRA delta (rank=8)
    g1 = [1.0 + v for v in gen_f32_vec(0x8001, DIM, 0.15)]
    g2 = [1.0 + v for v in gen_f32_vec(0x8002, DIM, 0.15)]
    g3 = [1.0 + v for v in gen_f32_vec(0x8003, DIM, 0.15)]
    n_hs = N_HEADS * STATE_DIM
    w_ssm_in = gen_bf16_vec(0x8010, (2 * n_hs + DIM + N_HEADS) * DIM, 0.18)
    w_ssm_out = gen_bf16_vec(0x8011, DIM * DIM, 0.18)
    w_qkv = gen_bf16_vec(0x8020, 3 * DIM * DIM, 0.18)
    w_o = gen_bf16_vec(0x8021, DIM * DIM, 0.18)
    w_router = gen_f32_vec(0x8030, N_EXPERTS * DIM, 0.25)
    w_gate = gen_bf16_vec(0x8031, N_EXPERTS * D_FF * DIM, 0.18)
    w_up = gen_bf16_vec(0x8032, N_EXPERTS * D_FF * DIM, 0.18)
    w_down = gen_bf16_vec(0x8033, N_EXPERTS * DIM * D_FF, 0.18)
    moe_la = gen_f32_vec(0x8040, LORA_RANK * DIM, 0.2)
    moe_lb = gen_f32_vec(0x8041, DIM * LORA_RANK, 0.2)

    prefill_x = gen_f32_vec(0x8100, PREFILL_TOKENS * DIM, 0.6)

    d_g1 = cu.alloc_h2d(pack_f32(g1))
    d_g2 = cu.alloc_h2d(pack_f32(g2))
    d_g3 = cu.alloc_h2d(pack_f32(g3))
    d_ssm_in = cu.alloc_h2d(pack_u16(w_ssm_in))
    d_ssm_out = cu.alloc_h2d(pack_u16(w_ssm_out))
    d_qkv = cu.alloc_h2d(pack_u16(w_qkv))
    d_wo = cu.alloc_h2d(pack_u16(w_o))
    d_router = cu.alloc_h2d(pack_f32(w_router))
    d_wg = cu.alloc_h2d(pack_u16(w_gate))
    d_wu = cu.alloc_h2d(pack_u16(w_up))
    d_wd = cu.alloc_h2d(pack_u16(w_down))
    d_mla = cu.alloc_h2d(pack_f32(moe_la))
    d_mlb = cu.alloc_h2d(pack_f32(moe_lb))

    # Persistent VRAM state handles: ssm_state + 2 KV pages + page table
    ssm_elems = N_HEADS * STATE_DIM * HEAD_DIM
    kv_page_elems = 2 * KV_PAGE_TOKENS * DIM
    d_ssm_state = cu.alloc_zero(ssm_elems * 4)
    d_kv_p0 = cu.alloc_zero(kv_page_elems * 4)
    d_kv_p1 = cu.alloc_zero(kv_page_elems * 4)
    d_kv_pt = cu.alloc_h2d(pack_u64([d_kv_p0, d_kv_p1]))

    d_cur = cu.alloc_zero(DIM * 4)
    d_tmp1 = cu.alloc_zero(DIM * 4)
    d_tmp2 = cu.alloc_zero(DIM * 4)
    d_eids = cu.alloc_zero(TOP_K * 4)
    d_ewts = cu.alloc_zero(TOP_K * 4)

    cpu_ssm = [0.0] * ssm_elems
    cpu_kv = [[0.0] * kv_page_elems, [0.0] * kv_page_elems]

    all_expert_ids = []
    gpu_final_tokens = []
    cpu_final_tokens = []

    gpu_prev = None
    cpu_prev = None
    for pos in range(TOTAL_TOKENS):
        if pos < PREFILL_TOKENS:
            tok_g = prefill_x[pos * DIM : (pos + 1) * DIM]
            tok_c = list(tok_g)
        else:
            tok_g = gpu_prev
            tok_c = cpu_prev

        cu._check(cu.lib.cuMemcpyHtoD_v2(ctypes.c_uint64(d_cur), pack_f32(tok_g), DIM * 4), "h2d_cur")

        # 1. RMSNorm + RoPE -> d_tmp1
        cu.launch(fn_rms, (1, 1, 1), (DIM, 1, 1), [
            ("u64", d_cur), ("u64", d_g1), ("u64", d_cos), ("u64", d_sin),
            ("u64", d_tmp1), ("u32", 1), ("u32", DIM), ("u32", HEAD_DIM), ("u32", pos), ("f32", RMS_EPS),
        ])
        # 2. Hybrid SSM step (updates d_ssm_state in VRAM, residual = d_cur) -> d_tmp2
        cu.launch(fn_ssm, (1, 1, 1), (DIM, 1, 1), [
            ("u64", d_tmp1), ("u64", d_cur), ("u64", d_ssm_in), ("u64", d_ssm_out),
            ("u64", d_ssm_state), ("u64", d_tmp2), ("u32", DIM), ("u32", N_HEADS), ("u32", STATE_DIM), ("u32", HEAD_DIM),
        ])
        # 3. RMSNorm + RoPE -> d_tmp1
        cu.launch(fn_rms, (1, 1, 1), (DIM, 1, 1), [
            ("u64", d_tmp2), ("u64", d_g2), ("u64", d_cos), ("u64", d_sin),
            ("u64", d_tmp1), ("u32", 1), ("u32", DIM), ("u32", HEAD_DIM), ("u32", pos), ("f32", RMS_EPS),
        ])
        # 4. Paged Causal Attention (writes K/V into d_kv_p0/d_kv_p1, residual = d_tmp2) -> d_cur
        cu.launch(fn_attn, (1, 1, 1), (DIM, 1, 1), [
            ("u64", d_tmp1), ("u64", d_tmp2), ("u64", d_qkv), ("u64", d_wo),
            ("u64", d_kv_pt), ("u64", d_cur), ("u32", pos), ("u32", DIM),
            ("u32", N_HEADS), ("u32", HEAD_DIM), ("u32", KV_PAGE_TOKENS),
        ])
        # 5. Pure RMSNorm (cos == 0) -> d_tmp1
        cu.launch(fn_rms, (1, 1, 1), (DIM, 1, 1), [
            ("u64", d_cur), ("u64", d_g3), ("u64", 0), ("u64", 0),
            ("u64", d_tmp1), ("u32", 1), ("u32", DIM), ("u32", HEAD_DIM), ("u32", pos), ("f32", RMS_EPS),
        ])
        # 6. Sparse MoE Router Top-K -> d_eids, d_ewts
        cu.launch(fn_router, (1, 1, 1), (32, 1, 1), [
            ("u64", d_tmp1), ("u64", d_router), ("u64", d_eids), ("u64", d_ewts),
            ("u32", 1), ("u32", DIM), ("u32", N_EXPERTS), ("u32", TOP_K),
        ])
        # 7. Sparse Grouped MoE SwiGLU + Active LoRA + Residual(d_cur) -> d_tmp2
        cu.launch(fn_moe, (1, 1, 1), (DIM, 1, 1), [
            ("u64", d_tmp1), ("u64", d_cur), ("u64", d_eids), ("u64", d_ewts),
            ("u64", d_wg), ("u64", d_wu), ("u64", d_wd), ("u64", d_mla), ("u64", d_mlb),
            ("u64", d_tmp2), ("u32", 1), ("u32", DIM), ("u32", D_FF), ("u32", TOP_K),
            ("u32", LORA_RANK), ("f32", LORA_SCALE),
        ])

        out_bytes = cu.d2h(d_tmp2, DIM * 4)
        eids = list(struct.unpack(f"<{TOP_K}I", cu.d2h(d_eids, TOP_K * 4)))
        all_expert_ids.append(eids)
        gpu_prev = unpack_f32(out_bytes)
        gpu_final_tokens.extend(gpu_prev)

        # CPU FP64 step
        c1 = cpu_rmsnorm_rope(tok_c, g1, cos_tab, sin_tab, 1, DIM, HEAD_DIM, pos, RMS_EPS)
        c2 = cpu_ssm_step(c1, tok_c, w_ssm_in, w_ssm_out, cpu_ssm, DIM, N_HEADS, STATE_DIM, HEAD_DIM)
        c3 = cpu_rmsnorm_rope(c2, g2, cos_tab, sin_tab, 1, DIM, HEAD_DIM, pos, RMS_EPS)
        c4 = cpu_paged_attn_step(c3, c2, w_qkv, w_o, cpu_kv, pos, DIM, N_HEADS, HEAD_DIM, KV_PAGE_TOKENS)
        c5 = cpu_rmsnorm_rope(c4, g3, None, None, 1, DIM, HEAD_DIM, pos, RMS_EPS)
        c_ids, c_wts = cpu_moe_router_topk(c5, w_router, 1, DIM, N_EXPERTS, TOP_K)
        assert c_ids == eids, f"Router Top-K mismatch at pos={pos}: GPU={eids} vs CPU={c_ids}"
        cpu_prev = cpu_moe_swiglu(c5, c4, c_ids, c_wts, w_gate, w_up, w_down, moe_la, moe_lb, 1, DIM, D_FF, TOP_K, LORA_RANK, LORA_SCALE)
        cpu_final_tokens.extend(cpu_prev)

    ssm_bytes = cu.d2h(d_ssm_state, ssm_elems * 4)
    kv0_bytes = cu.d2h(d_kv_p0, kv_page_elems * 4)
    kv1_bytes = cu.d2h(d_kv_p1, kv_page_elems * 4)
    kv_all_bytes = kv0_bytes + kv1_bytes
    final_hidden_bytes = pack_f32(gpu_final_tokens)

    h_mx, h_rl2 = error_metrics(gpu_final_tokens, cpu_final_tokens)
    s_mx, s_rl2 = error_metrics(unpack_f32(ssm_bytes), cpu_ssm)
    k_mx, k_rl2 = error_metrics(unpack_f32(kv_all_bytes), cpu_kv[0] + cpu_kv[1])

    results["composed_hybrid_block"] = {
        "final_hidden_fnv1a64": f"0x{fnv1a64(final_hidden_bytes):016x}",
        "final_hidden_max_abs_err": h_mx,
        "final_hidden_rel_l2_err": h_rl2,
        "ssm_state_fnv1a64": f"0x{fnv1a64(ssm_bytes):016x}",
        "ssm_state_max_abs_err": s_mx,
        "ssm_state_rel_l2_err": s_rl2,
        "kv_pages_fnv1a64": f"0x{fnv1a64(kv_all_bytes):016x}",
        "kv_page0_fnv1a64": f"0x{fnv1a64(kv0_bytes):016x}",
        "kv_page1_fnv1a64": f"0x{fnv1a64(kv1_bytes):016x}",
        "kv_pages_max_abs_err": k_mx,
        "kv_pages_rel_l2_err": k_rl2,
        "router_expert_ids": all_expert_ids,
    }

    cu.close()
    if compare_log is not None:
        compare_bare_metal_log(results, compare_log)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
