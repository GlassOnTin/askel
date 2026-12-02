//! Dynamic Bounded Hot-Expert GDDR7 VRAM Cache with O(1) Lookup & Clock-LRU Eviction.
//!
//! Pre-allocates a single contiguous GDDR7 slab (`capacity_slots × SLOT_STRIDE_BYTES`) out of
//! `0000:01:00.0`'s free `24+ GiB` headroom so zero `cuMemAlloc` fragmentation occurs during decode.

use std::collections::HashMap;

use crate::cuda_driver::{CUdeviceptr, CUstream, CudaContext, DevBuf};

/// Max byte size of a single `(gate, up, down)` expert triple across all 49 blocks:
/// - `Q5_K` gate (1.07 MiB) + `Q5_K` up (1.07 MiB) + `Q8_0` down (1.66 MiB) = `3.80 MiB` -> `4.00 MiB` aligned!
pub const EXPERT_SLOT_STRIDE: usize = 4 * 1024 * 1024; // 4 MiB per expert slot

#[derive(Debug, Clone, Copy)]
pub struct CachedExpertPtrs {
    pub gate_va: CUdeviceptr,
    pub up_va: CUdeviceptr,
    pub down_va: CUdeviceptr,
}

#[derive(Clone, Copy)]
struct SlotMeta {
    key: Option<(u16, u16)>,
    gate_va: CUdeviceptr,
    up_va: CUdeviceptr,
    down_va: CUdeviceptr,
    ref_bit: bool,
}

pub struct HotExpertCache<'ctx> {
    arena: DevBuf<'ctx>,
    capacity: usize,
    slots: Vec<SlotMeta>,
    map: HashMap<(u16, u16), usize>,
    next_free: usize,
    clock_hand: usize,
    pub hits: u64,
    pub misses: u64,
    pub promotions: u64,
    pub evictions: u64,
}

impl<'ctx> HotExpertCache<'ctx> {
    pub fn new(ctx: &'ctx CudaContext, capacity_slots: usize) -> Result<Self, String> {
        let total_bytes = capacity_slots * EXPERT_SLOT_STRIDE;
        let arena = ctx.alloc_uninit(total_bytes)?;
        let slots = (0..capacity_slots)
            .map(|_| SlotMeta {
                key: None,
                gate_va: 0,
                up_va: 0,
                down_va: 0,
                ref_bit: false,
            })
            .collect();
        Ok(Self {
            arena,
            capacity: capacity_slots,
            slots,
            map: HashMap::with_capacity(capacity_slots * 2),
            next_free: 0,
            clock_hand: 0,
            hits: 0,
            misses: 0,
            promotions: 0,
            evictions: 0,
        })
    }

    pub fn capacity_mib(&self) -> f64 {
        (self.capacity * EXPERT_SLOT_STRIDE) as f64 / (1024.0 * 1024.0)
    }

    pub fn occupied(&self) -> usize {
        self.map.len()
    }

    pub fn reset_stats(&mut self) {
        self.hits = 0;
        self.misses = 0;
        self.promotions = 0;
        self.evictions = 0;
    }

    pub fn hit_rate(&self) -> f64 {
        let tot = self.hits + self.misses;
        if tot == 0 {
            0.0
        } else {
            (self.hits as f64) / (tot as f64)
        }
    }

    #[inline]
    pub fn lookup(&mut self, layer: u16, expert_id: u16) -> Option<CachedExpertPtrs> {
        if let Some(&slot_idx) = self.map.get(&(layer, expert_id)) {
            let s = &mut self.slots[slot_idx];
            s.ref_bit = true;
            self.hits += 1;
            Some(CachedExpertPtrs {
                gate_va: s.gate_va,
                up_va: s.up_va,
                down_va: s.down_va,
            })
        } else {
            self.misses += 1;
            None
        }
    }

    /// Promote a cache-miss `(layer, expert_id)` triple `(gate, up, down)` into GDDR7 on `stream`.
    /// Uses Clock-LRU eviction when the cache reaches `capacity` slots.
    pub fn promote(
        &mut self,
        ctx: &CudaContext,
        stream: CUstream,
        layer: u16,
        expert_id: u16,
        gate_bytes: &[u8],
        up_bytes: &[u8],
        down_bytes: &[u8],
    ) -> Result<CachedExpertPtrs, String> {
        if let Some(&slot_idx) = self.map.get(&(layer, expert_id)) {
            let s = &mut self.slots[slot_idx];
            s.ref_bit = true;
            return Ok(CachedExpertPtrs {
                gate_va: s.gate_va,
                up_va: s.up_va,
                down_va: s.down_va,
            });
        }

        let align256 = |n: usize| (n + 255) & !255;
        let g_al = align256(gate_bytes.len());
        let u_al = align256(up_bytes.len());
        let d_al = align256(down_bytes.len());
        if g_al + u_al + d_al > EXPERT_SLOT_STRIDE {
            return Err(format!(
                "expert ({layer},{expert_id}) size {} > slot stride {EXPERT_SLOT_STRIDE}",
                g_al + u_al + d_al
            ));
        }

        let slot_idx = if self.next_free < self.capacity {
            let idx = self.next_free;
            self.next_free += 1;
            idx
        } else {
            // Clock-LRU scan
            let victim = loop {
                let idx = self.clock_hand;
                self.clock_hand = (self.clock_hand + 1) % self.capacity;
                if !self.slots[idx].ref_bit {
                    break idx;
                }
                self.slots[idx].ref_bit = false;
            };
            if let Some(old_key) = self.slots[victim].key.take() {
                self.map.remove(&old_key);
                self.evictions += 1;
            }
            victim
        };

        let base_va = self.arena.ptr + (slot_idx * EXPERT_SLOT_STRIDE) as u64;
        let gate_va = base_va;
        let up_va = gate_va + g_al as u64;
        let down_va = up_va + u_al as u64;

        ctx.copy_htod_async(gate_va, gate_bytes, stream)?;
        ctx.copy_htod_async(up_va, up_bytes, stream)?;
        ctx.copy_htod_async(down_va, down_bytes, stream)?;

        self.slots[slot_idx] = SlotMeta {
            key: Some((layer, expert_id)),
            gate_va,
            up_va,
            down_va,
            ref_bit: true,
        };
        self.map.insert((layer, expert_id), slot_idx);
        self.promotions += 1;

        Ok(CachedExpertPtrs {
            gate_va,
            up_va,
            down_va,
        })
    }
}
