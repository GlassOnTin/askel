//! Persistent Multi-Thread AVX-512 Sparse MoE Worker Pool:
//! - Single-token cache-miss subset evaluation (`eval_subset`, `1..=16` experts)
//! - V21 Group-by-Expert Batched Prefill evaluation (`eval_grouped_batch`, `B <= 64` tokens):
//!   groups `(tok_idx, weight)` pairs by `expert_id` so every `Q4_K`/`Q5_K`/`Q5_1`/`Q8_0` expert
//!   weight matrix is read **ONCE** from host DDR5 across all tokens in the chunk routed to it,
//!   with ONE wake-up barrier per layer and zero lock contention inside the worker loop!

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use crucible_runtime::gguf::GgmlType;
use crucible_runtime::quant_k::{dot_ggml_row_multi, gemv_ggml};

#[inline(always)]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Group of tokens in a prefill chunk (`B <= 64`) that all routed to `expert_id` and missed GPU cache.
#[derive(Debug, Clone)]
pub struct ExpertTokenGroup {
    pub expert_id: usize,
    pub tokens: Vec<(usize, f32)>, // (tok_idx_in_chunk, router_weight)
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
    // V21 Phase-3 group-by-expert batched prefill fields:
    batch_size: usize,
    groups_ptr: usize,
    groups_len: usize,
    worker_outs_ptr: usize, // *const Vec<Vec<f64>> (deterministic f64 accumulation across workers)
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
    worker_batch_outs: Vec<Vec<f64>>,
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
        for wid in 0..n_workers {
            let st = Arc::clone(&state);
            handles.push(thread::spawn(move || worker_loop(wid, st)));
        }

        Self {
            state,
            handles,
            inter_buf: vec![0.0f32; max_top_k * n_ff],
            worker_batch_outs: (0..n_workers).map(|_| Vec::new()).collect(),
        }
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
        }
        self.run_phase(1);
        self.run_phase(2);
    }

    /// V21 Group-by-Expert Batched CPU AVX-512 MoE evaluation (`B <= 64` tokens):
    /// Each `ExpertTokenGroup` reads its quantized `(gate, up, down)` weight rows **ONCE** from
    /// host DDR5 and computes dot products across all tokens in the chunk assigned to that expert.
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
        }
        self.run_phase(3);
        self.run_phase(4);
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

fn worker_loop(wid: usize, st: Arc<SharedState>) {
    let mut seen_gen = 0u64;
    let mut tmp_g = [0.0f32; 64];
    let mut tmp_u = [0.0f32; 64];
    let mut tmp_d = [0.0f32; 160];
    // Reused thread-local scratch for Phase 3 group-by-expert batched prefill
    let mut scratch_deq: Vec<f32> = Vec::new();
    let mut group_inter: Vec<f32> = Vec::new();
    let mut dots_g: Vec<f32> = Vec::new();
    let mut dots_u: Vec<f32> = Vec::new();
    let mut dots_d: Vec<f32> = Vec::new();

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
            const TILE_R: usize = 64;
            let tiles_per_exp = job.n_ff.div_ceil(TILE_R);
            let total_tiles = job.count * tiles_per_exp;
            let cur = unsafe { std::slice::from_raw_parts(job.cur_ptr as *const f32, job.n_embd) };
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
                for k in 0..job.count {
                    let e_idx = job.ids[k] as usize;
                    let wt = job.wts[k];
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
        } else if phase == 3 {
            // V21 Group-by-Expert Batched Prefill: each worker pulls one ExpertTokenGroup at a time,
            // reads each quantized row of (gate, up, down) ONCE from DDR5, and computes all `m` tokens
            // routed to that expert simultaneously!
            let groups = unsafe {
                std::slice::from_raw_parts(job.groups_ptr as *const ExpertTokenGroup, job.groups_len)
            };
            let batch_cur = unsafe {
                std::slice::from_raw_parts(
                    job.cur_ptr as *const f32,
                    job.batch_size * job.n_embd,
                )
            };
            let my_out: &mut [f64] = unsafe {
                let vec_ptr = (job.worker_outs_ptr as *mut Vec<f64>).add(wid);
                std::slice::from_raw_parts_mut(
                    (*vec_ptr).as_mut_ptr(),
                    job.batch_size * job.n_embd,
                )
            };
            my_out.fill(0.0);
            let max_col = job.n_embd.max(job.n_ff);
            if scratch_deq.len() < max_col {
                scratch_deq.resize(max_col, 0.0);
            }

            let mut x_refs: Vec<&[f32]> = Vec::with_capacity(64);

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
                x_refs.clear();
                for &(tok_i, _) in &grp.tokens {
                    x_refs.push(&batch_cur[tok_i * job.n_embd..(tok_i + 1) * job.n_embd]);
                }

                // 1. Gate + Up + SwiGLU: read each row r in 0..n_ff ONCE for all m tokens!
                let g_base = job.gate_base + e_idx * job.gate_exp_b;
                let u_base = job.up_base + e_idx * job.up_exp_b;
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

                // 2. Down projection: read each row r in 0..n_embd ONCE for all m tokens!
                let mut inter_refs: Vec<&[f32]> = Vec::with_capacity(m);
                for k in 0..m {
                    inter_refs.push(&group_inter[k * job.n_ff..(k + 1) * job.n_ff]);
                }
                let d_base = job.down_base + e_idx * job.down_exp_b;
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
        }

        let mut dc = st.done_count.lock().unwrap();
        *dc += 1;
        if *dc == st.n_workers {
            st.cv_done.notify_one();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crucible_runtime::quant_k::row_byte_stride;

    #[test]
    fn grouped_batch_cpu_moe_matches_single_token_eval_subset_exactly() {
        let n_embd = 256usize;
        let n_ff = 64usize;
        let n_exp = 4usize;
        let batch = 5usize;

        let g_rb = row_byte_stride(GgmlType::Q8_0, n_embd).unwrap();
        let d_rb = row_byte_stride(GgmlType::Q8_0, n_ff).unwrap();
        let mut gate_all = vec![0u8; n_exp * n_ff * g_rb];
        let mut up_all = vec![0u8; n_exp * n_ff * g_rb];
        let mut down_all = vec![0u8; n_exp * n_embd * d_rb];

        // Fill deterministic valid Q8_0 blocks (f16 scale = 0x3400 = 0.25)
        let mut s = 0x1234_5678_9ABC_DEF1u64;
        for buf in [&mut gate_all, &mut up_all, &mut down_all] {
            for blk in buf.chunks_exact_mut(34) {
                blk[0] = 0x00;
                blk[1] = 0x2C; // small f16 scale = 0.0625
                for b in &mut blk[2..34] {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    *b = ((s & 0x1F) as i8 - 16) as u8;
                }
            }
        }

        let mut batch_cur = vec![0.0f32; batch * n_embd];
        for v in &mut batch_cur {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            *v = ((s % 200) as f32 - 100.0) * 0.01;
        }

        // Token routing: multiple tokens share experts 0 and 2!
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
                GgmlType::Q8_0,
                GgmlType::Q8_0,
                GgmlType::Q8_0,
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
            GgmlType::Q8_0,
            GgmlType::Q8_0,
            GgmlType::Q8_0,
            g_rb,
            g_rb,
            d_rb,
            n_embd,
            n_ff,
            &mut grp_out,
        );

        let mut max_abs = 0.0f32;
        let mut max_rel = 0.0f32;
        for (&a, &b) in seq_out.iter().zip(grp_out.iter()) {
            let diff = (a - b).abs();
            max_abs = max_abs.max(diff);
            let denom = a.abs().max(b.abs()).max(1e-6);
            max_rel = max_rel.max(diff / denom);
        }
        assert!(
            max_abs < 1e-4 && max_rel < 1e-3,
            "grouped vs sequential CPU MoE max_abs={max_abs} max_rel={max_rel}"
        );
    }
}
