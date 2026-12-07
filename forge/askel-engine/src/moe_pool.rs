//! Persistent Multi-Thread AVX-512 VNNI Sparse MoE Worker Pool:
//! - Spin-then-park atomic generation barrier (`< 1 µs` hot wakeup, `0%` idle CPU)
//! - Single-token cache-miss evaluation (`eval_subset`, `1..=16` experts) with fused VNNI
//! - `K=2` `MTP` grouped evaluation (`eval_grouped_k2`, row-tiled across all physical cores,
//!   reading shared experts ONCE from DDR5 across both tokens)
//! - V22 Group-by-Expert Batched Prefill (`eval_grouped_batch`, `B <= 256` tokens) with
//!   8/4/2/1-token register-blocked AVX-512 VNNI micro-kernels and deterministic `f64` reduction.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use askel_runtime::gguf::GgmlType;
use askel_runtime::quant_k::{
    dot_ggml_row_multi, dot_q4_k_q8_k, dot_q4_k_q8_k_multi, dot_q5_1_q8_0, dot_q5_1_q8_0_multi,
    dot_q5_k_q8_k, dot_q5_k_q8_k_multi, dot_q8_0_q8_0, dot_q8_0_q8_0_multi, gemv_ggml,
    quantize_row_q8_0, quantize_row_q8_k, BlockQ8K, BlockQ8_0, QK_K,
};

/// Spin iterations before a worker parks on the condvar (~150 us on Zen 5).
const SPIN_ITERS_BEFORE_PARK: u32 = 8_000;

/// Empirically tuned default MoE worker thread count (physical cores on Zen 5, overridable via
/// `ASKEL_MOE_THREADS`, with `CRUCIBLE_MOE_THREADS` fallback).
pub fn default_moe_threads() -> usize {
    if let Ok(val) = askel_runtime::askel_env("MOE_THREADS") {
        if let Ok(n) = val.trim().parse::<usize>() {
            if n >= 1 {
                return n.min(64);
            }
        }
    }
    let logical = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(16);
    if logical >= 32 {
        // Prefer 16 physical cores on 16C/32T SMT CPUs (avoids AVX-512 port contention & tail stragglers).
        16
    } else {
        logical.min(16).max(1)
    }
}

#[inline(always)]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline(always)]
fn supports_vnni_gate_up(t: GgmlType, n_embd: usize) -> bool {
    matches!(t, GgmlType::Q4K | GgmlType::Q5K) && (n_embd % QK_K == 0)
}

#[inline(always)]
fn supports_vnni_down(t: GgmlType, n_ff: usize) -> bool {
    matches!(t, GgmlType::Q5_1 | GgmlType::Q8_0) && (n_ff % 32 == 0)
}

/// Group of tokens in a prefill chunk (`B <= 256`) that all routed to `expert_id` and missed GPU cache.
#[derive(Debug, Clone)]
pub struct ExpertTokenGroup {
    pub expert_id: usize,
    pub tokens: Vec<(usize, f32)>, // (tok_idx_in_chunk, router_weight)
}

/// Compact `K=2` missed expert entry (shared across token 0 and/or draft token 1).
#[derive(Debug, Clone, Copy)]
pub struct K2ExpertEntry {
    pub expert_id: usize,
    pub mask: u8,       // bit 0 = tok0 uses this expert, bit 1 = tok1 uses this expert
    pub wts: [f32; 2],  // router weight for tok0 / tok1
}

struct MoeJob {
    cur_ptr: usize,
    gate_base: usize,
    up_base: usize,
    down_base: usize,
    gate_type: GgmlType,
    up_type: GgmlType,
    down_type: GgmlType,
    gate_row_b: usize,
    up_row_b: usize,
    down_row_b: usize,
    gate_exp_b: usize,
    up_exp_b: usize,
    down_exp_b: usize,
    n_embd: usize,
    n_ff: usize,
    count: usize,
    ids: [i32; 16],
    wts: [f32; 16],
    inter_ptr: usize,
    out_ptr: usize,
    // V22 VNNI pre-quantized activation pointers:
    use_vnni_gu: bool,
    use_vnni_down: bool,
    cur_q8k_ptr: usize,       // *const BlockQ8K ([batch_size * nb_embd])
    nb_embd_k: usize,
    inter_q8_0_ptr: usize,    // *mut BlockQ8_0 ([max_slots * nb_ff])
    nb_ff_q8: usize,
    // V22 Phase-5/6 K=2 grouped decode fields:
    k2_entries_ptr: usize,    // *const K2ExpertEntry
    k2_entries_len: usize,
    k2_out1_ptr: usize,       // *mut f32 (slot 1 output)
    // V21/V22 Phase-3/4 group-by-expert batched prefill fields:
    batch_size: usize,
    groups_ptr: usize,
    groups_len: usize,
    worker_outs_ptr: usize,   // *const Vec<Vec<f64>> (deterministic f64 accumulation across workers)
}

impl MoeJob {
    fn empty() -> Self {
        Self {
            cur_ptr: 0,
            gate_base: 0,
            up_base: 0,
            down_base: 0,
            gate_type: GgmlType::Q4K,
            up_type: GgmlType::Q4K,
            down_type: GgmlType::Q5_1,
            gate_row_b: 0,
            up_row_b: 0,
            down_row_b: 0,
            gate_exp_b: 0,
            up_exp_b: 0,
            down_exp_b: 0,
            n_embd: 0,
            n_ff: 0,
            count: 0,
            ids: [0; 16],
            wts: [0.0; 16],
            inter_ptr: 0,
            out_ptr: 0,
            use_vnni_gu: false,
            use_vnni_down: false,
            cur_q8k_ptr: 0,
            nb_embd_k: 0,
            inter_q8_0_ptr: 0,
            nb_ff_q8: 0,
            k2_entries_ptr: 0,
            k2_entries_len: 0,
            k2_out1_ptr: 0,
            batch_size: 0,
            groups_ptr: 0,
            groups_len: 0,
            worker_outs_ptr: 0,
        }
    }
}

struct SharedState {
    n_workers: usize,
    shutdown: AtomicBool,
    phase: AtomicUsize,
    generation: AtomicU64,
    parked_workers: AtomicUsize,
    park_mu: Mutex<u64>,
    cv_start: Condvar,
    done_count: AtomicUsize,
    next_tile: AtomicUsize,
    job: std::cell::UnsafeCell<MoeJob>,
}

unsafe impl Sync for SharedState {}
unsafe impl Send for SharedState {}

pub struct MoeThreadPool {
    state: Arc<SharedState>,
    handles: Vec<JoinHandle<()>>,
    inter_buf: Vec<f32>,
    cur_q8k_buf: Vec<BlockQ8K>,
    inter_q8_0_buf: Vec<BlockQ8_0>,
    worker_batch_outs: Vec<Vec<f64>>,
    vnni_enabled: bool,
}

impl MoeThreadPool {
    pub fn new(n_threads: usize, max_top_k: usize, n_ff: usize) -> Self {
        let n_workers = n_threads.max(1);
        let vnni_enabled = askel_runtime::askel_env("DISABLE_VNNI")
            .map(|v| v != "1" && !v.eq_ignore_ascii_case("true"))
            .unwrap_or(true);
        let state = Arc::new(SharedState {
            n_workers,
            shutdown: AtomicBool::new(false),
            phase: AtomicUsize::new(0),
            generation: AtomicU64::new(0),
            parked_workers: AtomicUsize::new(0),
            park_mu: Mutex::new(0),
            cv_start: Condvar::new(),
            done_count: AtomicUsize::new(0),
            next_tile: AtomicUsize::new(0),
            job: std::cell::UnsafeCell::new(MoeJob::empty()),
        });

        let mut handles = Vec::with_capacity(n_workers);
        for wid in 0..n_workers {
            let st = Arc::clone(&state);
            handles.push(thread::spawn(move || worker_loop(wid, st)));
        }

        // Reserve enough intermediate space for K=2 (up to 20 unique experts * 2 tokens = 40 slots).
        let max_slots = (max_top_k * 4).max(40);
        Self {
            state,
            handles,
            inter_buf: vec![0.0f32; max_slots * n_ff],
            cur_q8k_buf: Vec::new(),
            inter_q8_0_buf: vec![BlockQ8_0::default(); max_slots * (n_ff / 32).max(1)],
            worker_batch_outs: (0..n_workers).map(|_| Vec::new()).collect(),
            vnni_enabled,
        }
    }

    pub fn set_vnni_enabled(&mut self, enabled: bool) {
        self.vnni_enabled = enabled;
    }

    pub fn vnni_enabled(&self) -> bool {
        self.vnni_enabled
    }

    #[allow(clippy::too_many_arguments)]
    pub fn eval_subset(
        &mut self,
        cur: &[f32],
        ids: &[i32],
        wts: &[f32],
        gate_all: &[u8],
        up_all: &[u8],
        down_all: &[u8],
        gate_type: GgmlType,
        up_type: GgmlType,
        down_type: GgmlType,
        gate_row_b: usize,
        up_row_b: usize,
        down_row_b: usize,
        n_embd: usize,
        n_ff: usize,
        out: &mut [f32],
    ) {
        let count = ids.len();
        if count == 0 {
            out.fill(0.0);
            return;
        }
        let use_vnni_gu = self.vnni_enabled
            && supports_vnni_gate_up(gate_type, n_embd)
            && supports_vnni_gate_up(up_type, n_embd);
        let use_vnni_down = self.vnni_enabled && supports_vnni_down(down_type, n_ff);
        let nb_embd_k = n_embd / QK_K;
        let nb_ff_q8 = n_ff / 32;

        if use_vnni_gu {
            if self.cur_q8k_buf.len() < nb_embd_k {
                self.cur_q8k_buf.resize(nb_embd_k, BlockQ8K::default());
            }
            quantize_row_q8_k(&cur[..n_embd], &mut self.cur_q8k_buf[..nb_embd_k]);
        }
        if self.inter_buf.len() < count * n_ff {
            self.inter_buf.resize(count * n_ff, 0.0);
        }
        if use_vnni_down && self.inter_q8_0_buf.len() < count * nb_ff_q8 {
            self.inter_q8_0_buf
                .resize(count * nb_ff_q8, BlockQ8_0::default());
        }

        unsafe {
            let job = &mut *self.state.job.get();
            job.cur_ptr = cur.as_ptr() as usize;
            job.gate_base = gate_all.as_ptr() as usize;
            job.up_base = up_all.as_ptr() as usize;
            job.down_base = down_all.as_ptr() as usize;
            job.gate_type = gate_type;
            job.up_type = up_type;
            job.down_type = down_type;
            job.gate_row_b = gate_row_b;
            job.up_row_b = up_row_b;
            job.down_row_b = down_row_b;
            job.gate_exp_b = n_ff * gate_row_b;
            job.up_exp_b = n_ff * up_row_b;
            job.down_exp_b = n_embd * down_row_b;
            job.n_embd = n_embd;
            job.n_ff = n_ff;
            job.count = count;
            for k in 0..count {
                job.ids[k] = ids[k];
                job.wts[k] = wts[k];
            }
            job.inter_ptr = self.inter_buf.as_mut_ptr() as usize;
            job.out_ptr = out.as_mut_ptr() as usize;
            job.use_vnni_gu = use_vnni_gu;
            job.use_vnni_down = use_vnni_down;
            job.cur_q8k_ptr = self.cur_q8k_buf.as_ptr() as usize;
            job.nb_embd_k = nb_embd_k;
            job.inter_q8_0_ptr = self.inter_q8_0_buf.as_mut_ptr() as usize;
            job.nb_ff_q8 = nb_ff_q8;
        }
        self.run_phase(1);
        if use_vnni_down {
            for k in 0..count {
                let src = &self.inter_buf[k * n_ff..(k + 1) * n_ff];
                let dst = &mut self.inter_q8_0_buf[k * nb_ff_q8..(k + 1) * nb_ff_q8];
                quantize_row_q8_0(src, dst);
            }
        }
        self.run_phase(2);
    }

    /// V22 `K=2` `MTP` grouped CPU MoE evaluation:
    /// Groups missed experts across both `slot=0` and `slot=1` so any expert routed by BOTH tokens
    /// is read **ONCE** from DDR5, while keeping all physical cores 100% utilized via row-tiling!
    #[allow(clippy::too_many_arguments)]
    pub fn eval_grouped_k2(
        &mut self,
        cur0: &[f32],
        cur1: &[f32],
        entries: &[K2ExpertEntry],
        gate_all: &[u8],
        up_all: &[u8],
        down_all: &[u8],
        gate_type: GgmlType,
        up_type: GgmlType,
        down_type: GgmlType,
        gate_row_b: usize,
        up_row_b: usize,
        down_row_b: usize,
        n_embd: usize,
        n_ff: usize,
        out0: &mut [f32],
        out1: &mut [f32],
    ) {
        if entries.is_empty() {
            out0.fill(0.0);
            out1.fill(0.0);
            return;
        }
        let use_vnni_gu = self.vnni_enabled
            && supports_vnni_gate_up(gate_type, n_embd)
            && supports_vnni_gate_up(up_type, n_embd);
        let use_vnni_down = self.vnni_enabled && supports_vnni_down(down_type, n_ff);
        let nb_embd_k = n_embd / QK_K;
        let nb_ff_q8 = n_ff / 32;

        // Quantize BOTH tokens' `cur` ONCE into `cur_q8k_buf[0..2*nb_embd_k]`
        if use_vnni_gu {
            if self.cur_q8k_buf.len() < 2 * nb_embd_k {
                self.cur_q8k_buf.resize(2 * nb_embd_k, BlockQ8K::default());
            }
            quantize_row_q8_k(&cur0[..n_embd], &mut self.cur_q8k_buf[..nb_embd_k]);
            quantize_row_q8_k(
                &cur1[..n_embd],
                &mut self.cur_q8k_buf[nb_embd_k..2 * nb_embd_k],
            );
        }
        // Each entry reserves 2 slots in `inter_buf` and `inter_q8_0_buf`: `(2*e + 0)` for tok0, `(2*e + 1)` for tok1
        let need_slots = entries.len() * 2;
        if self.inter_buf.len() < need_slots * n_ff {
            self.inter_buf.resize(need_slots * n_ff, 0.0);
        }
        if use_vnni_down && self.inter_q8_0_buf.len() < need_slots * nb_ff_q8 {
            self.inter_q8_0_buf
                .resize(need_slots * nb_ff_q8, BlockQ8_0::default());
        }

        // Pack both FP32 `cur0, cur1` pointers only needed for non-VNNI fallback: reuse `groups_ptr` for cur1
        unsafe {
            let job = &mut *self.state.job.get();
            job.cur_ptr = cur0.as_ptr() as usize;
            job.groups_ptr = cur1.as_ptr() as usize;
            job.gate_base = gate_all.as_ptr() as usize;
            job.up_base = up_all.as_ptr() as usize;
            job.down_base = down_all.as_ptr() as usize;
            job.gate_type = gate_type;
            job.up_type = up_type;
            job.down_type = down_type;
            job.gate_row_b = gate_row_b;
            job.up_row_b = up_row_b;
            job.down_row_b = down_row_b;
            job.gate_exp_b = n_ff * gate_row_b;
            job.up_exp_b = n_ff * up_row_b;
            job.down_exp_b = n_embd * down_row_b;
            job.n_embd = n_embd;
            job.n_ff = n_ff;
            job.inter_ptr = self.inter_buf.as_mut_ptr() as usize;
            job.out_ptr = out0.as_mut_ptr() as usize;
            job.k2_out1_ptr = out1.as_mut_ptr() as usize;
            job.k2_entries_ptr = entries.as_ptr() as usize;
            job.k2_entries_len = entries.len();
            job.use_vnni_gu = use_vnni_gu;
            job.use_vnni_down = use_vnni_down;
            job.cur_q8k_ptr = self.cur_q8k_buf.as_ptr() as usize;
            job.nb_embd_k = nb_embd_k;
            job.inter_q8_0_ptr = self.inter_q8_0_buf.as_mut_ptr() as usize;
            job.nb_ff_q8 = nb_ff_q8;
        }
        self.run_phase(5);
        if use_vnni_down {
            for (ei, ent) in entries.iter().enumerate() {
                if (ent.mask & 1) != 0 {
                    let s = ei * 2;
                    quantize_row_q8_0(
                        &self.inter_buf[s * n_ff..(s + 1) * n_ff],
                        &mut self.inter_q8_0_buf[s * nb_ff_q8..(s + 1) * nb_ff_q8],
                    );
                }
                if (ent.mask & 2) != 0 {
                    let s = ei * 2 + 1;
                    quantize_row_q8_0(
                        &self.inter_buf[s * n_ff..(s + 1) * n_ff],
                        &mut self.inter_q8_0_buf[s * nb_ff_q8..(s + 1) * nb_ff_q8],
                    );
                }
            }
        }
        self.run_phase(6);
    }

    /// V22 Group-by-Expert Batched CPU AVX-512 VNNI MoE evaluation (`B <= 256` tokens):
    /// Quantizes all `batch_size` activation vectors ONCE per layer (`BlockQ8K`), then each
    /// `ExpertTokenGroup` reads its quantized `(gate, up, down)` rows **ONCE** from DDR5 using
    /// 8/4/2/1-token register-blocked VNNI micro-kernels and deterministic `f64` reduction.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_grouped_batch(
        &mut self,
        batch_cur: &[f32],
        batch_size: usize,
        groups: &[ExpertTokenGroup],
        gate_all: &[u8],
        up_all: &[u8],
        down_all: &[u8],
        gate_type: GgmlType,
        up_type: GgmlType,
        down_type: GgmlType,
        gate_row_b: usize,
        up_row_b: usize,
        down_row_b: usize,
        n_embd: usize,
        n_ff: usize,
        batch_out: &mut [f32],
    ) {
        let out_elems = batch_size * n_embd;
        batch_out[..out_elems].fill(0.0);
        if groups.is_empty() || batch_size == 0 {
            return;
        }
        for wb in &mut self.worker_batch_outs {
            if wb.len() < out_elems {
                wb.resize(out_elems, 0.0);
            }
        }
        let use_vnni_gu = self.vnni_enabled
            && supports_vnni_gate_up(gate_type, n_embd)
            && supports_vnni_gate_up(up_type, n_embd);
        let use_vnni_down = self.vnni_enabled && supports_vnni_down(down_type, n_ff);
        let nb_embd_k = n_embd / QK_K;
        let nb_ff_q8 = n_ff / 32;

        if use_vnni_gu {
            let need = batch_size * nb_embd_k;
            if self.cur_q8k_buf.len() < need {
                self.cur_q8k_buf.resize(need, BlockQ8K::default());
            }
            for t in 0..batch_size {
                quantize_row_q8_k(
                    &batch_cur[t * n_embd..(t + 1) * n_embd],
                    &mut self.cur_q8k_buf[t * nb_embd_k..(t + 1) * nb_embd_k],
                );
            }
        }

        unsafe {
            let job = &mut *self.state.job.get();
            job.cur_ptr = batch_cur.as_ptr() as usize;
            job.gate_base = gate_all.as_ptr() as usize;
            job.up_base = up_all.as_ptr() as usize;
            job.down_base = down_all.as_ptr() as usize;
            job.gate_type = gate_type;
            job.up_type = up_type;
            job.down_type = down_type;
            job.gate_row_b = gate_row_b;
            job.up_row_b = up_row_b;
            job.down_row_b = down_row_b;
            job.gate_exp_b = n_ff * gate_row_b;
            job.up_exp_b = n_ff * up_row_b;
            job.down_exp_b = n_embd * down_row_b;
            job.n_embd = n_embd;
            job.n_ff = n_ff;
            job.batch_size = batch_size;
            job.groups_ptr = groups.as_ptr() as usize;
            job.groups_len = groups.len();
            job.worker_outs_ptr = self.worker_batch_outs.as_mut_ptr() as usize;
            job.out_ptr = batch_out.as_mut_ptr() as usize;
            job.use_vnni_gu = use_vnni_gu;
            job.use_vnni_down = use_vnni_down;
            job.cur_q8k_ptr = self.cur_q8k_buf.as_ptr() as usize;
            job.nb_embd_k = nb_embd_k;
            job.nb_ff_q8 = nb_ff_q8;
        }
        self.run_phase(3);
        self.run_phase(4);
    }

    fn run_phase(&self, phase_id: usize) {
        self.state.next_tile.store(0, Ordering::Relaxed);
        self.state.done_count.store(0, Ordering::Relaxed);
        self.state.phase.store(phase_id, Ordering::Relaxed);
        let new_gen = self.state.generation.fetch_add(1, Ordering::Release) + 1;
        // Wake parked workers only if any have actually transitioned to condvar sleep.
        if self.state.parked_workers.load(Ordering::Acquire) > 0 {
            let mut g = self.state.park_mu.lock().unwrap();
            *g = new_gen;
            self.state.cv_start.notify_all();
        }
        // Low-latency atomic spin completion check (zero mutex contention on hot path).
        while self.state.done_count.load(Ordering::Acquire) < self.state.n_workers {
            std::hint::spin_loop();
        }
    }
}

impl Drop for MoeThreadPool {
    fn drop(&mut self) {
        self.state.shutdown.store(true, Ordering::SeqCst);
        let new_gen = self.state.generation.fetch_add(1, Ordering::SeqCst) + 1;
        {
            let mut g = self.state.park_mu.lock().unwrap();
            *g = new_gen;
            self.state.cv_start.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

#[inline(always)]
fn dot_gu_vnni_1(t: GgmlType, row: &[u8], x: &[BlockQ8K]) -> f32 {
    match t {
        GgmlType::Q4K => dot_q4_k_q8_k(row, x),
        GgmlType::Q5K => dot_q5_k_q8_k(row, x),
        _ => 0.0,
    }
}

#[inline(always)]
fn dot_gu_vnni_multi(t: GgmlType, row: &[u8], xs: &[&[BlockQ8K]], out: &mut [f32]) {
    match t {
        GgmlType::Q4K => dot_q4_k_q8_k_multi(row, xs, out),
        GgmlType::Q5K => dot_q5_k_q8_k_multi(row, xs, out),
        _ => {}
    }
}

#[inline(always)]
fn dot_down_vnni_1(t: GgmlType, row: &[u8], x: &[BlockQ8_0]) -> f32 {
    match t {
        GgmlType::Q5_1 => dot_q5_1_q8_0(row, x),
        GgmlType::Q8_0 => dot_q8_0_q8_0(row, x),
        _ => 0.0,
    }
}

#[inline(always)]
fn dot_down_vnni_multi(t: GgmlType, row: &[u8], xs: &[&[BlockQ8_0]], out: &mut [f32]) {
    match t {
        GgmlType::Q5_1 => dot_q5_1_q8_0_multi(row, xs, out),
        GgmlType::Q8_0 => dot_q8_0_q8_0_multi(row, xs, out),
        _ => {}
    }
}

fn worker_loop(wid: usize, st: Arc<SharedState>) {
    let mut seen_gen = 0u64;
    let mut tmp_g = [0.0f32; 64];
    let mut tmp_u = [0.0f32; 64];
    let mut tmp_d = [0.0f32; 160];
    // Reused thread-local scratch for Phase 3 group-by-expert batched prefill
    let mut scratch_deq: Vec<f32> = Vec::new();
    let mut group_inter: Vec<f32> = Vec::new();
    let mut group_inter_q8_0: Vec<BlockQ8_0> = Vec::new();
    let mut dots_g: Vec<f32> = Vec::new();
    let mut dots_u: Vec<f32> = Vec::new();
    let mut dots_d: Vec<f32> = Vec::new();

    loop {
        // Spin-then-park wakeup: sub-microsecond latency on active inference, 0% CPU when idle.
        let mut cur_gen = st.generation.load(Ordering::Acquire);
        if cur_gen == seen_gen {
            let mut spins = 0u32;
            while cur_gen == seen_gen && spins < SPIN_ITERS_BEFORE_PARK {
                std::hint::spin_loop();
                spins += 1;
                cur_gen = st.generation.load(Ordering::Acquire);
            }
            if cur_gen == seen_gen {
                st.parked_workers.fetch_add(1, Ordering::AcqRel);
                let mut g = st.park_mu.lock().unwrap();
                loop {
                    cur_gen = st.generation.load(Ordering::Acquire);
                    if cur_gen != seen_gen || st.shutdown.load(Ordering::Acquire) {
                        break;
                    }
                    g = st.cv_start.wait(g).unwrap();
                }
                drop(g);
                st.parked_workers.fetch_sub(1, Ordering::AcqRel);
            }
        }
        seen_gen = cur_gen;
        if st.shutdown.load(Ordering::Acquire) {
            return;
        }
        let phase = st.phase.load(Ordering::Acquire);
        let job = unsafe { &*st.job.get() };

        if phase == 1 {
            // Single-token Gate + Up + SwiGLU (row-tiled across all cores, VNNI fast path)
            const TILE_R: usize = 64;
            let tiles_per_exp = job.n_ff.div_ceil(TILE_R);
            let total_tiles = job.count * tiles_per_exp;
            let cur = unsafe { std::slice::from_raw_parts(job.cur_ptr as *const f32, job.n_embd) };
            let cur_q8k = if job.use_vnni_gu {
                unsafe { std::slice::from_raw_parts(job.cur_q8k_ptr as *const BlockQ8K, job.nb_embd_k) }
            } else {
                &[]
            };
            loop {
                let t = st.next_tile.fetch_add(1, Ordering::Relaxed);
                if t >= total_tiles {
                    break;
                }
                let k = t / tiles_per_exp;
                let r0 = (t % tiles_per_exp) * TILE_R;
                let r_cnt = (job.n_ff - r0).min(TILE_R);
                let e_idx = job.ids[k] as usize;
                let g_off = e_idx * job.gate_exp_b + r0 * job.gate_row_b;
                let u_off = e_idx * job.up_exp_b + r0 * job.up_row_b;
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(
                        (job.inter_ptr as *mut f32).add(k * job.n_ff + r0),
                        r_cnt,
                    )
                };
                if job.use_vnni_gu {
                    for i in 0..r_cnt {
                        let g_row = unsafe {
                            std::slice::from_raw_parts(
                                (job.gate_base + g_off + i * job.gate_row_b) as *const u8,
                                job.gate_row_b,
                            )
                        };
                        let u_row = unsafe {
                            std::slice::from_raw_parts(
                                (job.up_base + u_off + i * job.up_row_b) as *const u8,
                                job.up_row_b,
                            )
                        };
                        let gv = dot_gu_vnni_1(job.gate_type, g_row, cur_q8k);
                        let uv = dot_gu_vnni_1(job.up_type, u_row, cur_q8k);
                        dst[i] = silu(gv) * uv;
                    }
                } else {
                    let g_sl = unsafe {
                        std::slice::from_raw_parts(
                            (job.gate_base + g_off) as *const u8,
                            r_cnt * job.gate_row_b,
                        )
                    };
                    let u_sl = unsafe {
                        std::slice::from_raw_parts(
                            (job.up_base + u_off) as *const u8,
                            r_cnt * job.up_row_b,
                        )
                    };
                    let _ = gemv_ggml(job.gate_type, g_sl, r_cnt, job.n_embd, cur, &mut tmp_g[..r_cnt], 1);
                    let _ = gemv_ggml(job.up_type, u_sl, r_cnt, job.n_embd, cur, &mut tmp_u[..r_cnt], 1);
                    for i in 0..r_cnt {
                        dst[i] = silu(tmp_g[i]) * tmp_u[i];
                    }
                }
            }
        } else if phase == 2 {
            // Single-token Down projection (row-tiled across all cores, VNNI fast path)
            const TILE_O: usize = 160;
            let total_tiles = job.n_embd.div_ceil(TILE_O);
            let mut acc = [0.0f64; TILE_O];
            loop {
                let t = st.next_tile.fetch_add(1, Ordering::Relaxed);
                if t >= total_tiles {
                    break;
                }
                let r0 = t * TILE_O;
                let r_cnt = (job.n_embd - r0).min(TILE_O);
                acc[..r_cnt].fill(0.0);
                for k in 0..job.count {
                    let e_idx = job.ids[k] as usize;
                    let wt = job.wts[k] as f64;
                    let d_off = e_idx * job.down_exp_b + r0 * job.down_row_b;
                    if job.use_vnni_down {
                        let inter_q = unsafe {
                            std::slice::from_raw_parts(
                                (job.inter_q8_0_ptr as *const BlockQ8_0).add(k * job.nb_ff_q8),
                                job.nb_ff_q8,
                            )
                        };
                        for i in 0..r_cnt {
                            let d_row = unsafe {
                                std::slice::from_raw_parts(
                                    (job.down_base + d_off + i * job.down_row_b) as *const u8,
                                    job.down_row_b,
                                )
                            };
                            let dv = dot_down_vnni_1(job.down_type, d_row, inter_q);
                            acc[i] += wt * (dv as f64);
                        }
                    } else {
                        let d_sl = unsafe {
                            std::slice::from_raw_parts(
                                (job.down_base + d_off) as *const u8,
                                r_cnt * job.down_row_b,
                            )
                        };
                        let inter_k = unsafe {
                            std::slice::from_raw_parts(
                                (job.inter_ptr as *const f32).add(k * job.n_ff),
                                job.n_ff,
                            )
                        };
                        let _ = gemv_ggml(job.down_type, d_sl, r_cnt, job.n_ff, inter_k, &mut tmp_d[..r_cnt], 1);
                        for i in 0..r_cnt {
                            acc[i] += wt * (tmp_d[i] as f64);
                        }
                    }
                }
                let dst = unsafe {
                    std::slice::from_raw_parts_mut((job.out_ptr as *mut f32).add(r0), r_cnt)
                };
                for i in 0..r_cnt {
                    dst[i] = acc[i] as f32;
                }
            }
        } else if phase == 3 {
            // V22 Group-by-Expert Batched Prefill using 8/4/2/1-token AVX-512 VNNI micro-kernels!
            let groups = unsafe {
                std::slice::from_raw_parts(job.groups_ptr as *const ExpertTokenGroup, job.groups_len)
            };
            let batch_cur = unsafe {
                std::slice::from_raw_parts(
                    job.cur_ptr as *const f32,
                    job.batch_size * job.n_embd,
                )
            };
            let batch_q8k = if job.use_vnni_gu {
                unsafe {
                    std::slice::from_raw_parts(
                        job.cur_q8k_ptr as *const BlockQ8K,
                        job.batch_size * job.nb_embd_k,
                    )
                }
            } else {
                &[]
            };
            let my_out: &mut [f64] = unsafe {
                let vec_ptr = (job.worker_outs_ptr as *mut Vec<f64>).add(wid);
                std::slice::from_raw_parts_mut(
                    (*vec_ptr).as_mut_ptr(),
                    job.batch_size * job.n_embd,
                )
            };
            my_out.fill(0.0);
            if !job.use_vnni_gu || !job.use_vnni_down {
                let max_col = job.n_embd.max(job.n_ff);
                if scratch_deq.len() < max_col {
                    scratch_deq.resize(max_col, 0.0);
                }
            }

            let mut x_refs: Vec<&[f32]> = Vec::with_capacity(64);
            let mut x_q8k_refs: Vec<&[BlockQ8K]> = Vec::with_capacity(64);

            // Dynamic LPT work-stealing over descending-size groups (minimizes straggler tail).
            loop {
                let g_idx = st.next_tile.fetch_add(1, Ordering::Relaxed);
                if g_idx >= groups.len() {
                    break;
                }
                let grp = &groups[g_idx];
                let m = grp.tokens.len();
                if m == 0 {
                    continue;
                }
                let e_idx = grp.expert_id;

                if group_inter.len() < m * job.n_ff {
                    group_inter.resize(m * job.n_ff, 0.0);
                }
                if dots_g.len() < m {
                    dots_g.resize(m, 0.0);
                    dots_u.resize(m, 0.0);
                    dots_d.resize(m, 0.0);
                }

                // 1. Gate + Up + SwiGLU: read each row r in 0..n_ff ONCE for all m tokens!
                let g_base = job.gate_base + e_idx * job.gate_exp_b;
                let u_base = job.up_base + e_idx * job.up_exp_b;
                if job.use_vnni_gu {
                    x_q8k_refs.clear();
                    for &(tok_i, _) in &grp.tokens {
                        x_q8k_refs.push(&batch_q8k[tok_i * job.nb_embd_k..(tok_i + 1) * job.nb_embd_k]);
                    }
                    for r in 0..job.n_ff {
                        let g_row = unsafe {
                            std::slice::from_raw_parts(
                                (g_base + r * job.gate_row_b) as *const u8,
                                job.gate_row_b,
                            )
                        };
                        let u_row = unsafe {
                            std::slice::from_raw_parts(
                                (u_base + r * job.up_row_b) as *const u8,
                                job.up_row_b,
                            )
                        };
                        dot_gu_vnni_multi(job.gate_type, g_row, &x_q8k_refs, &mut dots_g[..m]);
                        dot_gu_vnni_multi(job.up_type, u_row, &x_q8k_refs, &mut dots_u[..m]);
                        for k in 0..m {
                            group_inter[k * job.n_ff + r] = silu(dots_g[k]) * dots_u[k];
                        }
                    }
                } else {
                    x_refs.clear();
                    for &(tok_i, _) in &grp.tokens {
                        x_refs.push(&batch_cur[tok_i * job.n_embd..(tok_i + 1) * job.n_embd]);
                    }
                    for r in 0..job.n_ff {
                        let g_row = unsafe {
                            std::slice::from_raw_parts(
                                (g_base + r * job.gate_row_b) as *const u8,
                                job.gate_row_b,
                            )
                        };
                        let u_row = unsafe {
                            std::slice::from_raw_parts(
                                (u_base + r * job.up_row_b) as *const u8,
                                job.up_row_b,
                            )
                        };
                        let _ = dot_ggml_row_multi(
                            job.gate_type,
                            g_row,
                            &x_refs,
                            &mut scratch_deq[..job.n_embd],
                            &mut dots_g[..m],
                        );
                        let _ = dot_ggml_row_multi(
                            job.up_type,
                            u_row,
                            &x_refs,
                            &mut scratch_deq[..job.n_embd],
                            &mut dots_u[..m],
                        );
                        for k in 0..m {
                            group_inter[k * job.n_ff + r] = silu(dots_g[k]) * dots_u[k];
                        }
                    }
                }

                // 2. Down projection: quantize `group_inter` ONCE per token, then read each row ONCE!
                let d_base = job.down_base + e_idx * job.down_exp_b;
                if job.use_vnni_down {
                    let need_q = m * job.nb_ff_q8;
                    if group_inter_q8_0.len() < need_q {
                        group_inter_q8_0.resize(need_q, BlockQ8_0::default());
                    }
                    for k in 0..m {
                        quantize_row_q8_0(
                            &group_inter[k * job.n_ff..(k + 1) * job.n_ff],
                            &mut group_inter_q8_0[k * job.nb_ff_q8..(k + 1) * job.nb_ff_q8],
                        );
                    }
                    let mut inter_q8_refs: Vec<&[BlockQ8_0]> = Vec::with_capacity(m);
                    for k in 0..m {
                        inter_q8_refs.push(&group_inter_q8_0[k * job.nb_ff_q8..(k + 1) * job.nb_ff_q8]);
                    }
                    for r in 0..job.n_embd {
                        let d_row = unsafe {
                            std::slice::from_raw_parts(
                                (d_base + r * job.down_row_b) as *const u8,
                                job.down_row_b,
                            )
                        };
                        dot_down_vnni_multi(job.down_type, d_row, &inter_q8_refs, &mut dots_d[..m]);
                        for (k, &(tok_i, wt)) in grp.tokens.iter().enumerate() {
                            my_out[tok_i * job.n_embd + r] += (wt as f64) * (dots_d[k] as f64);
                        }
                    }
                } else {
                    let mut inter_refs: Vec<&[f32]> = Vec::with_capacity(m);
                    for k in 0..m {
                        inter_refs.push(&group_inter[k * job.n_ff..(k + 1) * job.n_ff]);
                    }
                    for r in 0..job.n_embd {
                        let d_row = unsafe {
                            std::slice::from_raw_parts(
                                (d_base + r * job.down_row_b) as *const u8,
                                job.down_row_b,
                            )
                        };
                        let _ = dot_ggml_row_multi(
                            job.down_type,
                            d_row,
                            &inter_refs,
                            &mut scratch_deq[..job.n_ff],
                            &mut dots_d[..m],
                        );
                        for (k, &(tok_i, wt)) in grp.tokens.iter().enumerate() {
                            my_out[tok_i * job.n_embd + r] += (wt as f64) * (dots_d[k] as f64);
                        }
                    }
                }
            }
        } else if phase == 4 {
            // Deterministic f64 parallel reduction across `n_workers` worker accumulators into `batch_out`!
            let total_elems = job.batch_size * job.n_embd;
            let chunk = total_elems.div_ceil(st.n_workers);
            let start = wid * chunk;
            let end = (start + chunk).min(total_elems);
            if start < end {
                let len = end - start;
                let dst = unsafe {
                    std::slice::from_raw_parts_mut((job.out_ptr as *mut f32).add(start), len)
                };
                for i in 0..len {
                    let mut acc = 0.0f64;
                    for w in 0..st.n_workers {
                        let v = unsafe {
                            let vec_ptr = (job.worker_outs_ptr as *const Vec<f64>).add(w);
                            *(*vec_ptr).as_ptr().add(start + i)
                        };
                        acc += v;
                    }
                    dst[i] = acc as f32;
                }
            }
        } else if phase == 5 {
            // V22 K=2 Grouped Gate + Up + SwiGLU (row-tiled across ALL cores, shared experts read ONCE!)
            const TILE_R: usize = 64;
            let entries = unsafe {
                std::slice::from_raw_parts(job.k2_entries_ptr as *const K2ExpertEntry, job.k2_entries_len)
            };
            let tiles_per_exp = job.n_ff.div_ceil(TILE_R);
            let total_tiles = entries.len() * tiles_per_exp;
            let cur0 = unsafe { std::slice::from_raw_parts(job.cur_ptr as *const f32, job.n_embd) };
            let cur1 = unsafe { std::slice::from_raw_parts(job.groups_ptr as *const f32, job.n_embd) };
            let (q0, q1) = if job.use_vnni_gu {
                unsafe {
                    let base = job.cur_q8k_ptr as *const BlockQ8K;
                    (
                        std::slice::from_raw_parts(base, job.nb_embd_k),
                        std::slice::from_raw_parts(base.add(job.nb_embd_k), job.nb_embd_k),
                    )
                }
            } else {
                (&[][..], &[][..])
            };
            let q_both = [q0, q1];
            loop {
                let t = st.next_tile.fetch_add(1, Ordering::Relaxed);
                if t >= total_tiles {
                    break;
                }
                let ei = t / tiles_per_exp;
                let r0 = (t % tiles_per_exp) * TILE_R;
                let r_cnt = (job.n_ff - r0).min(TILE_R);
                let ent = entries[ei];
                let g_off = ent.expert_id * job.gate_exp_b + r0 * job.gate_row_b;
                let u_off = ent.expert_id * job.up_exp_b + r0 * job.up_row_b;
                let dst0 = unsafe {
                    std::slice::from_raw_parts_mut(
                        (job.inter_ptr as *mut f32).add((ei * 2) * job.n_ff + r0),
                        r_cnt,
                    )
                };
                let dst1 = unsafe {
                    std::slice::from_raw_parts_mut(
                        (job.inter_ptr as *mut f32).add((ei * 2 + 1) * job.n_ff + r0),
                        r_cnt,
                    )
                };
                if job.use_vnni_gu {
                    if ent.mask == 3 {
                        let mut dg = [0.0f32; 2];
                        let mut du = [0.0f32; 2];
                        for i in 0..r_cnt {
                            let g_row = unsafe {
                                std::slice::from_raw_parts(
                                    (job.gate_base + g_off + i * job.gate_row_b) as *const u8,
                                    job.gate_row_b,
                                )
                            };
                            let u_row = unsafe {
                                std::slice::from_raw_parts(
                                    (job.up_base + u_off + i * job.up_row_b) as *const u8,
                                    job.up_row_b,
                                )
                            };
                            dot_gu_vnni_multi(job.gate_type, g_row, &q_both, &mut dg);
                            dot_gu_vnni_multi(job.up_type, u_row, &q_both, &mut du);
                            dst0[i] = silu(dg[0]) * du[0];
                            dst1[i] = silu(dg[1]) * du[1];
                        }
                    } else if (ent.mask & 1) != 0 {
                        for i in 0..r_cnt {
                            let g_row = unsafe {
                                std::slice::from_raw_parts(
                                    (job.gate_base + g_off + i * job.gate_row_b) as *const u8,
                                    job.gate_row_b,
                                )
                            };
                            let u_row = unsafe {
                                std::slice::from_raw_parts(
                                    (job.up_base + u_off + i * job.up_row_b) as *const u8,
                                    job.up_row_b,
                                )
                            };
                            dst0[i] = silu(dot_gu_vnni_1(job.gate_type, g_row, q0))
                                * dot_gu_vnni_1(job.up_type, u_row, q0);
                        }
                    } else if (ent.mask & 2) != 0 {
                        for i in 0..r_cnt {
                            let g_row = unsafe {
                                std::slice::from_raw_parts(
                                    (job.gate_base + g_off + i * job.gate_row_b) as *const u8,
                                    job.gate_row_b,
                                )
                            };
                            let u_row = unsafe {
                                std::slice::from_raw_parts(
                                    (job.up_base + u_off + i * job.up_row_b) as *const u8,
                                    job.up_row_b,
                                )
                            };
                            dst1[i] = silu(dot_gu_vnni_1(job.gate_type, g_row, q1))
                                * dot_gu_vnni_1(job.up_type, u_row, q1);
                        }
                    }
                } else {
                    let g_sl = unsafe {
                        std::slice::from_raw_parts(
                            (job.gate_base + g_off) as *const u8,
                            r_cnt * job.gate_row_b,
                        )
                    };
                    let u_sl = unsafe {
                        std::slice::from_raw_parts(
                            (job.up_base + u_off) as *const u8,
                            r_cnt * job.up_row_b,
                        )
                    };
                    if (ent.mask & 1) != 0 {
                        let _ = gemv_ggml(job.gate_type, g_sl, r_cnt, job.n_embd, cur0, &mut tmp_g[..r_cnt], 1);
                        let _ = gemv_ggml(job.up_type, u_sl, r_cnt, job.n_embd, cur0, &mut tmp_u[..r_cnt], 1);
                        for i in 0..r_cnt {
                            dst0[i] = silu(tmp_g[i]) * tmp_u[i];
                        }
                    }
                    if (ent.mask & 2) != 0 {
                        let _ = gemv_ggml(job.gate_type, g_sl, r_cnt, job.n_embd, cur1, &mut tmp_g[..r_cnt], 1);
                        let _ = gemv_ggml(job.up_type, u_sl, r_cnt, job.n_embd, cur1, &mut tmp_u[..r_cnt], 1);
                        for i in 0..r_cnt {
                            dst1[i] = silu(tmp_g[i]) * tmp_u[i];
                        }
                    }
                }
            }
        } else if phase == 6 {
            // V22 K=2 Grouped Down projection (row-tiled across ALL cores, shared experts read ONCE!)
            const TILE_O: usize = 160;
            let entries = unsafe {
                std::slice::from_raw_parts(job.k2_entries_ptr as *const K2ExpertEntry, job.k2_entries_len)
            };
            let total_tiles = job.n_embd.div_ceil(TILE_O);
            let mut acc0 = [0.0f64; TILE_O];
            let mut acc1 = [0.0f64; TILE_O];
            loop {
                let t = st.next_tile.fetch_add(1, Ordering::Relaxed);
                if t >= total_tiles {
                    break;
                }
                let r0 = t * TILE_O;
                let r_cnt = (job.n_embd - r0).min(TILE_O);
                acc0[..r_cnt].fill(0.0);
                acc1[..r_cnt].fill(0.0);
                for (ei, &ent) in entries.iter().enumerate() {
                    let d_off = ent.expert_id * job.down_exp_b + r0 * job.down_row_b;
                    if job.use_vnni_down {
                        if ent.mask == 3 {
                            let iq0 = unsafe {
                                std::slice::from_raw_parts(
                                    (job.inter_q8_0_ptr as *const BlockQ8_0).add((ei * 2) * job.nb_ff_q8),
                                    job.nb_ff_q8,
                                )
                            };
                            let iq1 = unsafe {
                                std::slice::from_raw_parts(
                                    (job.inter_q8_0_ptr as *const BlockQ8_0).add((ei * 2 + 1) * job.nb_ff_q8),
                                    job.nb_ff_q8,
                                )
                            };
                            let iq_both = [iq0, iq1];
                            let mut dd = [0.0f32; 2];
                            let w0 = ent.wts[0] as f64;
                            let w1 = ent.wts[1] as f64;
                            for i in 0..r_cnt {
                                let d_row = unsafe {
                                    std::slice::from_raw_parts(
                                        (job.down_base + d_off + i * job.down_row_b) as *const u8,
                                        job.down_row_b,
                                    )
                                };
                                dot_down_vnni_multi(job.down_type, d_row, &iq_both, &mut dd);
                                acc0[i] += w0 * (dd[0] as f64);
                                acc1[i] += w1 * (dd[1] as f64);
                            }
                        } else if (ent.mask & 1) != 0 {
                            let iq0 = unsafe {
                                std::slice::from_raw_parts(
                                    (job.inter_q8_0_ptr as *const BlockQ8_0).add((ei * 2) * job.nb_ff_q8),
                                    job.nb_ff_q8,
                                )
                            };
                            let w0 = ent.wts[0] as f64;
                            for i in 0..r_cnt {
                                let d_row = unsafe {
                                    std::slice::from_raw_parts(
                                        (job.down_base + d_off + i * job.down_row_b) as *const u8,
                                        job.down_row_b,
                                    )
                                };
                                acc0[i] += w0 * (dot_down_vnni_1(job.down_type, d_row, iq0) as f64);
                            }
                        } else if (ent.mask & 2) != 0 {
                            let iq1 = unsafe {
                                std::slice::from_raw_parts(
                                    (job.inter_q8_0_ptr as *const BlockQ8_0).add((ei * 2 + 1) * job.nb_ff_q8),
                                    job.nb_ff_q8,
                                )
                            };
                            let w1 = ent.wts[1] as f64;
                            for i in 0..r_cnt {
                                let d_row = unsafe {
                                    std::slice::from_raw_parts(
                                        (job.down_base + d_off + i * job.down_row_b) as *const u8,
                                        job.down_row_b,
                                    )
                                };
                                acc1[i] += w1 * (dot_down_vnni_1(job.down_type, d_row, iq1) as f64);
                            }
                        }
                    } else {
                        let d_sl = unsafe {
                            std::slice::from_raw_parts(
                                (job.down_base + d_off) as *const u8,
                                r_cnt * job.down_row_b,
                            )
                        };
                        if (ent.mask & 1) != 0 {
                            let inter_k = unsafe {
                                std::slice::from_raw_parts(
                                    (job.inter_ptr as *const f32).add((ei * 2) * job.n_ff),
                                    job.n_ff,
                                )
                            };
                            let _ = gemv_ggml(job.down_type, d_sl, r_cnt, job.n_ff, inter_k, &mut tmp_d[..r_cnt], 1);
                            let w0 = ent.wts[0] as f64;
                            for i in 0..r_cnt {
                                acc0[i] += w0 * (tmp_d[i] as f64);
                            }
                        }
                        if (ent.mask & 2) != 0 {
                            let inter_k = unsafe {
                                std::slice::from_raw_parts(
                                    (job.inter_ptr as *const f32).add((ei * 2 + 1) * job.n_ff),
                                    job.n_ff,
                                )
                            };
                            let _ = gemv_ggml(job.down_type, d_sl, r_cnt, job.n_ff, inter_k, &mut tmp_d[..r_cnt], 1);
                            let w1 = ent.wts[1] as f64;
                            for i in 0..r_cnt {
                                acc1[i] += w1 * (tmp_d[i] as f64);
                            }
                        }
                    }
                }
                let dst0 = unsafe {
                    std::slice::from_raw_parts_mut((job.out_ptr as *mut f32).add(r0), r_cnt)
                };
                let dst1 = unsafe {
                    std::slice::from_raw_parts_mut((job.k2_out1_ptr as *mut f32).add(r0), r_cnt)
                };
                for i in 0..r_cnt {
                    dst0[i] = acc0[i] as f32;
                    dst1[i] = acc1[i] as f32;
                }
            }
        }

        st.done_count.fetch_add(1, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use askel_runtime::quant_k::row_byte_stride;

    #[test]
    fn grouped_batch_cpu_moe_matches_single_token_eval_subset_exactly() {
        let n_embd = 256usize;
        let n_ff = 64usize;
        let n_exp = 4usize;
        let batch = 5usize;

        let g_rb = row_byte_stride(GgmlType::Q4K, n_embd).unwrap();
        let d_rb = row_byte_stride(GgmlType::Q5_1, n_ff).unwrap();
        let mut gate_all = vec![0u8; n_exp * n_ff * g_rb];
        let mut up_all = vec![0u8; n_exp * n_ff * g_rb];
        let mut down_all = vec![0u8; n_exp * n_embd * d_rb];

        let mut s = 0x1234_5678_9ABC_DEF1u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        for buf in [&mut gate_all, &mut up_all] {
            for blk in buf.chunks_exact_mut(144) {
                blk[0] = 0x00;
                blk[1] = 0x24; // small f16 scale
                blk[2] = 0x00;
                blk[3] = 0x20;
                for b in &mut blk[4..144] {
                    *b = (next() & 0xFF) as u8;
                }
            }
        }
        for blk in down_all.chunks_exact_mut(24) {
            blk[0] = 0x00;
            blk[1] = 0x28;
            blk[2] = 0x00;
            blk[3] = 0xA4;
            for b in &mut blk[4..24] {
                *b = (next() & 0xFF) as u8;
            }
        }

        let mut batch_cur = vec![0.0f32; batch * n_embd];
        for v in &mut batch_cur {
            *v = ((next() % 200) as f32 - 100.0) * 0.01;
        }

        let routing: Vec<Vec<(i32, f32)>> = vec![
            vec![(0, 0.6), (2, 0.4)],
            vec![(0, 0.3), (1, 0.7)],
            vec![(2, 0.5), (3, 0.5)],
            vec![(0, 0.8), (2, 0.2)],
            vec![(1, 0.4), (3, 0.6)],
        ];

        let mut pool = MoeThreadPool::new(4, 10, n_ff);
        let mut seq_out = vec![0.0f32; batch * n_embd];
        for t in 0..batch {
            let ids: Vec<i32> = routing[t].iter().map(|&(e, _)| e).collect();
            let wts: Vec<f32> = routing[t].iter().map(|&(_, w)| w).collect();
            pool.eval_subset(
                &batch_cur[t * n_embd..(t + 1) * n_embd],
                &ids,
                &wts,
                &gate_all,
                &up_all,
                &down_all,
                GgmlType::Q4K,
                GgmlType::Q4K,
                GgmlType::Q5_1,
                g_rb,
                g_rb,
                d_rb,
                n_embd,
                n_ff,
                &mut seq_out[t * n_embd..(t + 1) * n_embd],
            );
        }

        let mut groups: Vec<ExpertTokenGroup> = (0..n_exp)
            .map(|e| ExpertTokenGroup {
                expert_id: e,
                tokens: Vec::new(),
            })
            .collect();
        for (t, r) in routing.iter().enumerate() {
            for &(e, w) in r {
                groups[e as usize].tokens.push((t, w));
            }
        }
        let active_groups: Vec<ExpertTokenGroup> =
            groups.into_iter().filter(|g| !g.tokens.is_empty()).collect();

        let mut grp_out = vec![0.0f32; batch * n_embd];
        pool.eval_grouped_batch(
            &batch_cur,
            batch,
            &active_groups,
            &gate_all,
            &up_all,
            &down_all,
            GgmlType::Q4K,
            GgmlType::Q4K,
            GgmlType::Q5_1,
            g_rb,
            g_rb,
            d_rb,
            n_embd,
            n_ff,
            &mut grp_out,
        );

        let mut max_abs = 0.0f32;
        for (&a, &b) in seq_out.iter().zip(grp_out.iter()) {
            max_abs = max_abs.max((a - b).abs());
        }
        assert!(
            max_abs < 1e-4,
            "VNNI grouped batch vs eval_subset max_abs={max_abs}"
        );

        // Also test K=2 grouped evaluation on tokens 0 and 1 (shared expert 0, disjoint experts 1 & 2)!
        let k2_entries = vec![
            K2ExpertEntry { expert_id: 0, mask: 3, wts: [0.6, 0.3] },
            K2ExpertEntry { expert_id: 1, mask: 2, wts: [0.0, 0.7] },
            K2ExpertEntry { expert_id: 2, mask: 1, wts: [0.4, 0.0] },
        ];
        let mut k2_out0 = vec![0.0f32; n_embd];
        let mut k2_out1 = vec![0.0f32; n_embd];
        pool.eval_grouped_k2(
            &batch_cur[0..n_embd],
            &batch_cur[n_embd..2 * n_embd],
            &k2_entries,
            &gate_all,
            &up_all,
            &down_all,
            GgmlType::Q4K,
            GgmlType::Q4K,
            GgmlType::Q5_1,
            g_rb,
            g_rb,
            d_rb,
            n_embd,
            n_ff,
            &mut k2_out0,
            &mut k2_out1,
        );
        let mut max_k2 = 0.0f32;
        for i in 0..n_embd {
            max_k2 = max_k2.max((seq_out[i] - k2_out0[i]).abs());
            max_k2 = max_k2.max((seq_out[n_embd + i] - k2_out1[i]).abs());
        }
        assert!(max_k2 < 1e-4, "VNNI K=2 grouped vs eval_subset max_abs={max_k2}");
    }
}
