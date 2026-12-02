//! Persistent 16-Thread AVX-512 Sparse MoE Worker Pool for `Qwen3.8-Flash-Next` (`125B`).
//!
//! Zero per-layer thread creation overhead: evaluates all `10` active experts in parallel across
//! `16` persistent OS threads in two deterministic barrier phases:
//! - Phase A: `10 × 10 = 100` tiles (`64` rows/tile) computing `inter[k][r] = silu(gate) * up`
//! - Phase B: `16` tiles (`160` rows/tile) computing `moe_out[r] = sum_{k=0..10} wt[k] * down_k[r]`
//! Accumulation across `k = 0..10` is strictly ordered so outputs are bit-identical across runs.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use crucible_runtime::gguf::GgmlType;
use crucible_runtime::quant_k::gemv_ggml;

#[inline(always)]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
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
    top_k: usize,
    top_ids: [i32; 16],
    top_wts: [f32; 16],
    inter_ptr: usize,
    out_ptr: usize,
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
            top_k: 0,
            top_ids: [0; 16],
            top_wts: [0.0; 16],
            inter_ptr: 0,
            out_ptr: 0,
        }
    }
}

struct SharedState {
    n_workers: usize,
    shutdown: AtomicBool,
    phase: AtomicUsize, // 0 = idle, 1 = Phase A (gate+up), 2 = Phase B (down)
    generation: Mutex<u64>,
    cv_start: Condvar,
    done_count: Mutex<usize>,
    cv_done: Condvar,
    next_tile: AtomicUsize,
    job: std::cell::UnsafeCell<MoeJob>,
}

unsafe impl Sync for SharedState {}
unsafe impl Send for SharedState {}

pub struct MoeThreadPool {
    state: Arc<SharedState>,
    handles: Vec<JoinHandle<()>>,
    inter_buf: Vec<f32>,
}

impl MoeThreadPool {
    pub fn new(n_threads: usize, max_top_k: usize, n_ff: usize) -> Self {
        let n_workers = n_threads.max(1);
        let state = Arc::new(SharedState {
            n_workers,
            shutdown: AtomicBool::new(false),
            phase: AtomicUsize::new(0),
            generation: Mutex::new(0),
            cv_start: Condvar::new(),
            done_count: Mutex::new(0),
            cv_done: Condvar::new(),
            next_tile: AtomicUsize::new(0),
            job: std::cell::UnsafeCell::new(MoeJob::empty()),
        });

        let mut handles = Vec::with_capacity(n_workers);
        for _ in 0..n_workers {
            let st = Arc::clone(&state);
            handles.push(thread::spawn(move || worker_loop(st)));
        }

        Self {
            state,
            handles,
            inter_buf: vec![0.0f32; max_top_k * n_ff],
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn eval_top_k(
        &mut self,
        cur: &[f32],
        top_ids: &[i32],
        top_wts: &[f32],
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
        let top_k = top_ids.len();
        debug_assert!(top_k <= 16);
        debug_assert!(self.inter_buf.len() >= top_k * n_ff);
        debug_assert_eq!(out.len(), n_embd);

        // Populate job struct while workers are idle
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
            job.top_k = top_k;
            for k in 0..top_k {
                job.top_ids[k] = top_ids[k];
                job.top_wts[k] = top_wts[k];
            }
            job.inter_ptr = self.inter_buf.as_mut_ptr() as usize;
            job.out_ptr = out.as_mut_ptr() as usize;
        }

        // Phase A: Gate + Up + SwiGLU across all `top_k` active experts
        self.run_phase(1);
        // Phase B: Down projection + deterministic weighted sum across `k = 0..top_k`
        self.run_phase(2);
    }

    fn run_phase(&self, phase_id: usize) {
        self.state.next_tile.store(0, Ordering::Release);
        self.state.phase.store(phase_id, Ordering::Release);
        {
            let mut dc = self.state.done_count.lock().unwrap();
            *dc = 0;
        }
        {
            let mut gen = self.state.generation.lock().unwrap();
            *gen += 1;
            self.state.cv_start.notify_all();
        }
        let mut dc = self.state.done_count.lock().unwrap();
        while *dc < self.state.n_workers {
            dc = self.state.cv_done.wait(dc).unwrap();
        }
    }
}

impl Drop for MoeThreadPool {
    fn drop(&mut self) {
        self.state.shutdown.store(true, Ordering::SeqCst);
        {
            let mut gen = self.state.generation.lock().unwrap();
            *gen += 1;
            self.state.cv_start.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

fn worker_loop(st: Arc<SharedState>) {
    let mut seen_gen = 0u64;
    let mut tmp_g = [0.0f32; 64];
    let mut tmp_u = [0.0f32; 64];
    let mut tmp_d = [0.0f32; 160];

    loop {
        {
            let mut gen = st.generation.lock().unwrap();
            while *gen == seen_gen {
                gen = st.cv_start.wait(gen).unwrap();
            }
            seen_gen = *gen;
        }
        if st.shutdown.load(Ordering::Acquire) {
            return;
        }
        let phase = st.phase.load(Ordering::Acquire);
        let job = unsafe { &*st.job.get() };

        if phase == 1 {
            // Phase A: tiles of `64` rows across `top_k` experts
            const TILE_R: usize = 64;
            let tiles_per_exp = job.n_ff.div_ceil(TILE_R);
            let total_tiles = job.top_k * tiles_per_exp;
            let cur = unsafe { std::slice::from_raw_parts(job.cur_ptr as *const f32, job.n_embd) };

            loop {
                let t = st.next_tile.fetch_add(1, Ordering::Relaxed);
                if t >= total_tiles {
                    break;
                }
                let k = t / tiles_per_exp;
                let r0 = (t % tiles_per_exp) * TILE_R;
                let r_cnt = (job.n_ff - r0).min(TILE_R);
                let e_idx = job.top_ids[k] as usize;

                let g_off = e_idx * job.gate_exp_b + r0 * job.gate_row_b;
                let u_off = e_idx * job.up_exp_b + r0 * job.up_row_b;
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

                let dst = unsafe {
                    std::slice::from_raw_parts_mut(
                        (job.inter_ptr as *mut f32).add(k * job.n_ff + r0),
                        r_cnt,
                    )
                };
                for i in 0..r_cnt {
                    dst[i] = silu(tmp_g[i]) * tmp_u[i];
                }
            }
        } else if phase == 2 {
            // Phase B: tiles of `160` output rows across `n_embd` (2560 / 160 = 16 exact tiles!)
            const TILE_O: usize = 160;
            let total_tiles = job.n_embd.div_ceil(TILE_O);
            let mut acc = [0.0f32; TILE_O];

            loop {
                let t = st.next_tile.fetch_add(1, Ordering::Relaxed);
                if t >= total_tiles {
                    break;
                }
                let r0 = t * TILE_O;
                let r_cnt = (job.n_embd - r0).min(TILE_O);
                acc[..r_cnt].fill(0.0);

                // Strictly ordered k = 0..top_k for bit-exact determinism
                for k in 0..job.top_k {
                    let e_idx = job.top_ids[k] as usize;
                    let wt = job.top_wts[k];
                    let d_off = e_idx * job.down_exp_b + r0 * job.down_row_b;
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
                        acc[i] += wt * tmp_d[i];
                    }
                }

                let dst = unsafe {
                    std::slice::from_raw_parts_mut((job.out_ptr as *mut f32).add(r0), r_cnt)
                };
                dst.copy_from_slice(&acc[..r_cnt]);
            }
        }

        let mut dc = st.done_count.lock().unwrap();
        *dc += 1;
        if *dc == st.n_workers {
            st.cv_done.notify_one();
        }
    }
}
