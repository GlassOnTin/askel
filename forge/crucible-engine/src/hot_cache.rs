//! GPU-Resident `HotExpertCache` (`20 GiB` GDDR7 + `98 KiB` GPU-Resident Slot Lookup Table).
//!
//! Mirrors `(layer, expert_id) -> slot_idx` (`-1` on miss) inside `d_slot_table[49 * 512]` in
//! GDDR7 so `moe_lookup_slots_sm120` + fused 2D-grid indirect `sm_120` kernels execute all 10
//! cached experts directly on GPU with zero per-expert host dispatch!

use std::collections::HashMap;

use crate::cuda_driver::{CUdeviceptr, CUstream, CudaContext, DevBuf};

pub const EXPERT_SLOT_STRIDE: usize = 4 * 1024 * 1024; // 4 MiB per expert slot
pub const MAX_CACHE_LAYERS: usize = 49; // 48 trunk + 1 MTP
pub const EXPERTS_PER_LAYER: usize = 512;

#[derive(Clone, Copy)]
struct SlotMeta {
    key: Option<(u16, u16)>,
    ref_bit: bool,
}

pub struct GpuHotExpertCache<'ctx> {
    arena: DevBuf<'ctx>,
    /// `49 × 512 × i32 = 100,352 B` (`~98 KiB`) GPU-resident lookup table (`-1` = miss).
    d_slot_table: DevBuf<'ctx>,
    pub capacity: usize,
    slots: Vec<SlotMeta>,
    map: HashMap<(u16, u16), usize>,
    next_free: usize,
    clock_hand: usize,
    pub hits: u64,
    pub misses: u64,
    pub promotions: u64,
    pub evictions: u64,
}

impl<'ctx> GpuHotExpertCache<'ctx> {
    pub fn new(ctx: &'ctx CudaContext, capacity_slots: usize) -> Result<Self, String> {
        let total_bytes = capacity_slots * EXPERT_SLOT_STRIDE;
        let arena = ctx.alloc_uninit(total_bytes)?;
        let table_elems = MAX_CACHE_LAYERS * EXPERTS_PER_LAYER;
        let d_slot_table = ctx.alloc_uninit(table_elems * 4)?;
        // Initialize every entry to `-1` (`0xFFFF_FFFF`) in GDDR7!
        ctx.memset_u32(&d_slot_table, 0xFFFF_FFFFu32, table_elems)?;

        let slots = (0..capacity_slots)
            .map(|_| SlotMeta {
                key: None,
                ref_bit: false,
            })
            .collect();
        Ok(Self {
            arena,
            d_slot_table,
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

    #[inline]
    pub fn arena_ptr(&self) -> CUdeviceptr {
        self.arena.ptr
    }

    #[inline]
    #[allow(dead_code)]
    pub fn slot_table_bytes(&self) -> usize {
        self.d_slot_table.len
    }

    #[inline]
    pub fn layer_table_ptr(&self, layer_idx: usize) -> CUdeviceptr {
        self.d_slot_table.ptr + (layer_idx * EXPERTS_PER_LAYER * 4) as u64
    }

    #[allow(dead_code)]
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
    pub fn is_resident(&mut self, layer: u16, expert_id: u16) -> Option<usize> {
        if let Some(&slot_idx) = self.map.get(&(layer, expert_id)) {
            self.slots[slot_idx].ref_bit = true;
            Some(slot_idx)
        } else {
            None
        }
    }

    /// Deliberately evict a specific `(layer, expert_id)` from BOTH CPU map and GPU `d_slot_table`
    /// (used by Deliverable 1's forced cache-eviction fast-path rollback negative test!).
    pub fn force_evict_expert(
        &mut self,
        ctx: &CudaContext,
        stream: CUstream,
        layer: u16,
        expert_id: u16,
    ) -> Result<bool, String> {
        if let Some(slot_idx) = self.map.remove(&(layer, expert_id)) {
            self.slots[slot_idx].key = None;
            self.slots[slot_idx].ref_bit = false;
            let neg1 = [-1i32; 1];
            let va = self.d_slot_table.ptr
                + ((layer as usize) * EXPERTS_PER_LAYER + (expert_id as usize)) as u64 * 4;
            ctx.copy_htod_async(va, &neg1, stream)?;
            ctx.stream_sync(stream)?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Return all resident expert IDs currently cached for `layer`.
    #[allow(dead_code)]
    pub fn resident_experts_in_layer(&self, layer: u16) -> Vec<u16> {
        let mut out = Vec::new();
        for &(l, e) in self.map.keys() {
            if l == layer {
                out.push(e);
            }
        }
        out.sort_unstable();
        out
    }

    /// Promote `(layer, expert_id)` into GDDR7 and update `d_slot_table` (clearing any evicted entry to `-1`).
    pub fn promote(
        &mut self,
        ctx: &CudaContext,
        stream: CUstream,
        layer: u16,
        expert_id: u16,
        gate_bytes: &[u8],
        up_bytes: &[u8],
        down_bytes: &[u8],
    ) -> Result<usize, String> {
        if let Some(&slot_idx) = self.map.get(&(layer, expert_id)) {
            self.slots[slot_idx].ref_bit = true;
            return Ok(slot_idx);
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
            let victim = loop {
                let idx = self.clock_hand;
                self.clock_hand = (self.clock_hand + 1) % self.capacity;
                if !self.slots[idx].ref_bit {
                    break idx;
                }
                self.slots[idx].ref_bit = false;
            };
            if let Some((old_l, old_e)) = self.slots[victim].key.take() {
                self.map.remove(&(old_l, old_e));
                // Clear evicted entry to `-1` in GPU-resident `d_slot_table`!
                let neg1 = [-1i32; 1];
                let old_va = self.d_slot_table.ptr
                    + ((old_l as usize) * EXPERTS_PER_LAYER + (old_e as usize)) as u64 * 4;
                ctx.copy_htod_async(old_va, &neg1, stream)?;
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

        let slot_i32 = [slot_idx as i32; 1];
        let new_va = self.d_slot_table.ptr
            + ((layer as usize) * EXPERTS_PER_LAYER + (expert_id as usize)) as u64 * 4;
        ctx.copy_htod_async(new_va, &slot_i32, stream)?;

        self.slots[slot_idx] = SlotMeta {
            key: Some((layer, expert_id)),
            ref_bit: true,
        };
        self.map.insert((layer, expert_id), slot_idx);
        self.promotions += 1;
        Ok(slot_idx)
    }
}
