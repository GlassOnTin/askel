//! GPU-Resident `HotExpertCache` with dynamic tight `slot_stride`, per-layer full-residency
//! tracking (enabling zero-sync GPU-only MoE dispatch when `512/512` experts are resident),
//! and startup bulk pre-warming (`V34`).
//!
//! Mirrors `(layer, expert_id) -> slot_idx` (`-1` on miss) inside `d_slot_table[49 * 512]` in
//! GDDR7 so `moe_lookup_slots_sm120` + fused 2D-grid indirect `sm_120` kernels execute cached
//! experts directly on GPU with zero per-expert host dispatch.

use std::collections::HashMap;

use crate::cuda_driver::{CUdeviceptr, CUstream, CudaContext, DevBuf, PinnedBuf};

pub const EXPERT_SLOT_STRIDE: usize = 4 * 1024 * 1024; // Legacy default 4 MiB ceiling
pub const MAX_CACHE_LAYERS: usize = 49; // 48 trunk + 1 MTP
pub const EXPERTS_PER_LAYER: usize = 512;
/// Reserve ~2.0 GiB of GDDR7 per GPU for paged KV/SSM slabs, CUDA graphs, and driver overhead.
pub const HOT_CACHE_VRAM_MARGIN_BYTES: usize = 2_147_483_648; // 2.0 GiB

#[inline]
pub const fn align256(n: usize) -> usize {
    (n + 255) & !255
}

/// Compute the tightest 256-byte-aligned per-expert `slot_stride` covering `(g, u, d)` sizes
/// across a stage's assigned layers.
pub fn compute_stage_slot_stride(layer_expert_triples: &[(usize, usize, usize)]) -> usize {
    let mut max_b = 0usize;
    for &(g, u, d) in layer_expert_triples {
        let total = align256(g) + align256(u) + align256(d);
        if total > max_b {
            max_b = total;
        }
    }
    if max_b == 0 {
        EXPERT_SLOT_STRIDE
    } else {
        align256(max_b)
    }
}

/// Compute dynamic `HotExpertCache` slot capacity from `free_vram_bytes` after trunk/scratch
/// allocation, reserving `margin_bytes` for KV/SSM slabs & CUDA graphs and capping at
/// `max_stage_experts` (`n_stage_layers * 512`).
pub fn compute_dynamic_cache_slots(
    free_vram_bytes: usize,
    margin_bytes: usize,
    slot_stride: usize,
    max_stage_experts: usize,
) -> usize {
    if slot_stride == 0 || max_stage_experts == 0 {
        return 0;
    }
    let usable = free_vram_bytes.saturating_sub(margin_bytes);
    (usable / slot_stride).min(max_stage_experts)
}

/// Plan startup expert pre-warming across `n_trunk_layers` (local indices `0..n_trunk_layers`)
/// plus optional MTP layer (local index `n_trunk_layers`).
///
/// Strategy (`V34`):
/// - Packs complete `512/512` trunk layers first so as many layers as possible reach
///   `is_layer_fully_resident() == true` (bypassing per-layer `ev_lookup` sync completely!).
/// - Distributes remaining slots evenly across partially-filled layers (including MTP if present).
///
/// Returns `(local_layer_idx, expert_count_to_load)` pairs whose sum `<= capacity_slots`.
pub fn plan_prewarm_layers(
    n_trunk_layers: usize,
    has_mtp: bool,
    capacity_slots: usize,
) -> Vec<(usize, usize)> {
    plan_prewarm_layers_for_experts(n_trunk_layers, has_mtp, capacity_slots, EXPERTS_PER_LAYER)
}

/// Plan startup expert pre-warming parameterized by `n_experts_per_layer` (`256` on `Qwen4-35B-A3B`,
/// `512` on `125B`), packing complete `N/N` trunk layers first.
pub fn plan_prewarm_layers_for_experts(
    n_trunk_layers: usize,
    has_mtp: bool,
    capacity_slots: usize,
    n_experts_per_layer: usize,
) -> Vec<(usize, usize)> {
    let total_layers = n_trunk_layers + usize::from(has_mtp);
    let n_exp = n_experts_per_layer.clamp(1, EXPERTS_PER_LAYER);
    if total_layers == 0 || capacity_slots == 0 {
        return Vec::new();
    }
    let mut counts = vec![0usize; total_layers];
    let mut remaining = capacity_slots;

    // 1. Fill full N/N trunk layers first (maximum zero-sync 100%-resident layers!)
    for c in counts.iter_mut().take(n_trunk_layers) {
        if remaining >= n_exp {
            *c = n_exp;
            remaining -= n_exp;
        } else {
            break;
        }
    }

    // 2. If MTP exists and we still have >= n_exp slots left, fill MTP completely too.
    if has_mtp && remaining >= n_exp {
        counts[n_trunk_layers] = n_exp;
        remaining -= n_exp;
    }

    // 3. Distribute any remaining slots evenly across all not-yet-full layers.
    if remaining > 0 {
        let partial: Vec<usize> = counts
            .iter()
            .enumerate()
            .filter_map(|(i, &c)| (c < n_exp).then_some(i))
            .collect();
        if !partial.is_empty() {
            let base = remaining / partial.len();
            let extra = remaining % partial.len();
            for (k, &idx) in partial.iter().enumerate() {
                let add = base + usize::from(k < extra);
                counts[idx] = (counts[idx] + add).min(n_exp);
            }
        }
    }

    counts
        .into_iter()
        .enumerate()
        .filter(|&(_, c)| c > 0)
        .collect()
}

#[derive(Clone, Copy)]
struct SlotMeta {
    key: Option<(u16, u16)>,
    ref_bit: bool,
}

pub struct GpuHotExpertCache<'ctx> {
    arena: DevBuf<'ctx>,
    /// Optional per-layer exact-stride `512/512` pinned arenas (`2.930 MiB` for 43/49 layers!).
    /// When `layer_pinned[layer]` is `Some((buf, stride))`, all `512` experts of `layer` live
    /// contiguously at `buf.ptr + eid * stride` with zero padding waste and zero evictions.
    layer_pinned: Vec<Option<(DevBuf<'ctx>, usize)>>,
    /// `49 × 512 × i32 = 100,352 B` (`~98 KiB`) GPU-resident lookup table (`-1` = miss).
    d_slot_table: DevBuf<'ctx>,
    pub capacity: usize,
    pub slot_stride: usize,
    /// Actual expert count per layer (`256` on `Qwen4-35B-A3B`, `512` on `125B`), while
    /// `d_slot_table` keeps fixed `EXPERTS_PER_LAYER = 512` row stride for CUDA kernels.
    pub n_experts_per_layer: usize,
    pinned_exact_experts: usize,
    layer_resident: [u16; MAX_CACHE_LAYERS],
    slots: Vec<SlotMeta>,
    map: HashMap<(u16, u16), usize>,
    next_free: usize,
    pinned_slots: usize,
    clock_hand: usize,
    pub hits: u64,
    pub misses: u64,
    pub promotions: u64,
    pub evictions: u64,
}

impl<'ctx> GpuHotExpertCache<'ctx> {
    pub fn new(ctx: &'ctx CudaContext, capacity_slots: usize) -> Result<Self, String> {
        Self::new_with_stride(ctx, capacity_slots, EXPERT_SLOT_STRIDE)
    }

    pub fn new_with_stride(
        ctx: &'ctx CudaContext,
        capacity_slots: usize,
        slot_stride: usize,
    ) -> Result<Self, String> {
        Self::new_with_stride_for_experts(ctx, capacity_slots, slot_stride, EXPERTS_PER_LAYER)
    }

    pub fn new_with_stride_for_experts(
        ctx: &'ctx CudaContext,
        capacity_slots: usize,
        slot_stride: usize,
        n_experts_per_layer: usize,
    ) -> Result<Self, String> {
        if slot_stride < 256 || slot_stride % 256 != 0 {
            return Err(format!(
                "invalid HotExpertCache slot_stride {slot_stride} (must be >= 256 and 256-byte aligned)"
            ));
        }
        let n_exp = n_experts_per_layer.clamp(1, EXPERTS_PER_LAYER);
        let total_bytes = capacity_slots
            .checked_mul(slot_stride)
            .ok_or_else(|| "HotExpertCache total_bytes overflow".to_string())?;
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
            layer_pinned: Vec::new(),
            d_slot_table,
            capacity: capacity_slots,
            slot_stride,
            n_experts_per_layer: n_exp,
            pinned_exact_experts: 0,
            layer_resident: [0u16; MAX_CACHE_LAYERS],
            slots,
            map: HashMap::with_capacity(capacity_slots * 2),
            next_free: 0,
            pinned_slots: 0,
            clock_hand: 0,
            hits: 0,
            misses: 0,
            promotions: 0,
            evictions: 0,
        })
    }

    /// Dynamic per-layer exact-stride allocator (`V34`): packs as many complete `N/N` layers
    /// as fit in `free_vram - margin` using each layer's EXACT 256-byte-aligned expert stride,
    /// then allocates any leftover usable VRAM as a shared LRU `arena` for remaining partial layers.
    pub fn new_dynamic_exact(
        ctx: &'ctx CudaContext,
        layer_strides: &[usize],
        free_vram_bytes: usize,
        margin_bytes: usize,
    ) -> Result<Self, String> {
        Self::new_dynamic_exact_for_experts(
            ctx,
            layer_strides,
            EXPERTS_PER_LAYER,
            free_vram_bytes,
            margin_bytes,
        )
    }

    pub fn new_dynamic_exact_for_experts(
        ctx: &'ctx CudaContext,
        layer_strides: &[usize],
        n_experts_per_layer: usize,
        free_vram_bytes: usize,
        margin_bytes: usize,
    ) -> Result<Self, String> {
        let n_exp = n_experts_per_layer.clamp(1, EXPERTS_PER_LAYER);
        let mut usable = free_vram_bytes.saturating_sub(margin_bytes);
        let mut layer_pinned: Vec<Option<(DevBuf<'ctx>, usize)>> = Vec::with_capacity(layer_strides.len());
        let mut pinned_layers = 0usize;
        let mut max_unpinned_stride = 0usize;

        for &ls in layer_strides {
            let stride = align256(ls.max(256));
            let layer_bytes = n_exp.saturating_mul(stride);
            if layer_bytes <= usable {
                let buf = ctx.alloc_uninit(layer_bytes)?;
                usable -= layer_bytes;
                layer_pinned.push(Some((buf, stride)));
                pinned_layers += 1;
            } else {
                layer_pinned.push(None);
                if stride > max_unpinned_stride {
                    max_unpinned_stride = stride;
                }
            }
        }

        let unpinned_layers = layer_strides.len().saturating_sub(pinned_layers);
        let shared_stride = if max_unpinned_stride > 0 {
            max_unpinned_stride
        } else {
            layer_strides
                .iter()
                .copied()
                .max()
                .map(|s| align256(s.max(256)))
                .unwrap_or(EXPERT_SLOT_STRIDE)
        };
        let shared_slots = if unpinned_layers == 0 {
            0
        } else {
            (usable / shared_stride).min(unpinned_layers * n_exp)
        };

        let arena_bytes = if shared_slots > 0 {
            shared_slots
                .checked_mul(shared_stride)
                .ok_or("HotExpertCache shared arena size overflow")?
        } else {
            256
        };
        let arena = ctx.alloc_uninit(arena_bytes)?;
        let table_elems = MAX_CACHE_LAYERS * EXPERTS_PER_LAYER;
        let d_slot_table = ctx.alloc_uninit(table_elems * 4)?;
        ctx.memset_u32(&d_slot_table, 0xFFFF_FFFFu32, table_elems)?;

        let slots = (0..shared_slots)
            .map(|_| SlotMeta {
                key: None,
                ref_bit: false,
            })
            .collect();
        Ok(Self {
            arena,
            layer_pinned,
            d_slot_table,
            capacity: shared_slots,
            slot_stride: shared_stride,
            n_experts_per_layer: n_exp,
            pinned_exact_experts: 0,
            layer_resident: [0u16; MAX_CACHE_LAYERS],
            slots,
            map: HashMap::with_capacity(shared_slots * 2),
            next_free: 0,
            pinned_slots: 0,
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
    pub fn arena_ptr_for_layer(&self, layer: usize) -> CUdeviceptr {
        if let Some(Some((ref buf, _))) = self.layer_pinned.get(layer) {
            buf.ptr
        } else {
            self.arena.ptr
        }
    }

    #[inline]
    pub fn slot_stride(&self) -> usize {
        self.slot_stride
    }

    #[inline]
    pub fn slot_stride_for_layer(&self, layer: usize) -> usize {
        if let Some(Some((_, stride))) = self.layer_pinned.get(layer) {
            *stride
        } else {
            self.slot_stride
        }
    }

    #[inline]
    pub fn pinned_layer_arena(&self, layer: usize) -> Option<(CUdeviceptr, usize)> {
        self.layer_pinned
            .get(layer)
            .and_then(|o| o.as_ref())
            .map(|(b, s)| (b.ptr, *s))
    }

    pub fn mark_pinned_layer_loaded(&mut self, layer: usize, host_slot_table: &mut [i32]) {
        let base = layer * EXPERTS_PER_LAYER;
        let n_exp = self.n_experts_per_layer;
        for eid in 0..n_exp {
            if base + eid < host_slot_table.len() {
                host_slot_table[base + eid] = eid as i32;
            }
        }
        if layer < MAX_CACHE_LAYERS {
            let prev = self.layer_resident[layer] as usize;
            self.layer_resident[layer] = n_exp as u16;
            self.pinned_exact_experts += n_exp.saturating_sub(prev);
        }
    }

    #[inline]
    pub fn total_capacity_slots(&self) -> usize {
        let exact_cap = self
            .layer_pinned
            .iter()
            .filter(|o| o.is_some())
            .count()
            * self.n_experts_per_layer;
        exact_cap + self.capacity
    }

    #[inline]
    pub fn is_layer_fully_resident(&self, layer: usize) -> bool {
        layer < MAX_CACHE_LAYERS
            && (self.layer_resident[layer] as usize) >= self.n_experts_per_layer
    }

    #[inline]
    pub fn layer_resident_count(&self, layer: usize) -> usize {
        if layer < MAX_CACHE_LAYERS {
            self.layer_resident[layer] as usize
        } else {
            0
        }
    }

    pub fn full_layer_count(&self) -> usize {
        self.layer_resident
            .iter()
            .filter(|&&c| (c as usize) >= self.n_experts_per_layer)
            .count()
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
        let pinned_b: usize = self
            .layer_pinned
            .iter()
            .filter_map(|o| o.as_ref().map(|(b, _)| b.len))
            .sum();
        (pinned_b + self.capacity * self.slot_stride) as f64 / (1024.0 * 1024.0)
    }

    pub fn occupied(&self) -> usize {
        self.pinned_exact_experts + self.map.len()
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
        if self.pinned_layer_arena(layer as usize).is_some()
            && self.is_layer_fully_resident(layer as usize)
        {
            return Some(expert_id as usize);
        }
        if let Some(&slot_idx) = self.map.get(&(layer, expert_id)) {
            self.slots[slot_idx].ref_bit = true;
            Some(slot_idx)
        } else {
            None
        }
    }

    /// Deliberately evict a specific `(layer, expert_id)` from BOTH CPU map and GPU `d_slot_table`.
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
            if (layer as usize) < MAX_CACHE_LAYERS {
                self.layer_resident[layer as usize] =
                    self.layer_resident[layer as usize].saturating_sub(1);
            }
            let va = self.d_slot_table.ptr
                + ((layer as usize) * EXPERTS_PER_LAYER + (expert_id as usize)) as u64 * 4;
            ctx.memset_u32_ptr_async(va, 0xFFFF_FFFFu32, 1, stream)?;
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

    /// Fast bulk startup pre-warm helper: packs `(gate, up, down)` into a caller-owned pinned
    /// staging buffer (`staging.len() >= self.slot_stride`), issues ONE `copy_htod_async`, and
    /// records `slot_idx` in `host_slot_table` (uploaded once at end of pre-warm via
    /// [`Self::upload_slot_table`]).
    #[allow(clippy::too_many_arguments)]
    pub fn prewarm_expert_pinned(
        &mut self,
        ctx: &CudaContext,
        stream: CUstream,
        staging: &mut PinnedBuf<'_, u8>,
        host_slot_table: &mut [i32],
        layer: u16,
        expert_id: u16,
        gate_bytes: &[u8],
        up_bytes: &[u8],
        down_bytes: &[u8],
    ) -> Result<usize, String> {
        if let Some(&slot_idx) = self.map.get(&(layer, expert_id)) {
            return Ok(slot_idx);
        }
        if self.next_free >= self.capacity {
            return Err("HotExpertCache prewarm exceeded capacity".into());
        }
        let g_al = align256(gate_bytes.len());
        let u_al = align256(up_bytes.len());
        let d_al = align256(down_bytes.len());
        let packed_len = g_al + u_al + d_al;
        if packed_len > self.slot_stride {
            return Err(format!(
                "expert ({layer},{expert_id}) size {packed_len} > slot stride {}",
                self.slot_stride
            ));
        }

        let slot_idx = self.next_free;
        self.next_free += 1;

        let dst = staging.as_mut_slice();
        dst[..gate_bytes.len()].copy_from_slice(gate_bytes);
        dst[g_al..g_al + up_bytes.len()].copy_from_slice(up_bytes);
        dst[g_al + u_al..g_al + u_al + down_bytes.len()].copy_from_slice(down_bytes);

        let base_va = self.arena.ptr + (slot_idx * self.slot_stride) as u64;
        ctx.copy_htod_async(base_va, &dst[..packed_len], stream)?;

        let tbl_idx = (layer as usize) * EXPERTS_PER_LAYER + (expert_id as usize);
        if tbl_idx < host_slot_table.len() {
            host_slot_table[tbl_idx] = slot_idx as i32;
        }
        self.slots[slot_idx] = SlotMeta {
            key: Some((layer, expert_id)),
            ref_bit: true,
        };
        self.map.insert((layer, expert_id), slot_idx);
        if (layer as usize) < MAX_CACHE_LAYERS {
            self.layer_resident[layer as usize] =
                self.layer_resident[layer as usize].saturating_add(1);
        }
        Ok(slot_idx)
    }

    /// Reserve `count` contiguous slots for `(layer, start_eid..start_eid+count)`, pack all
    /// experts at stride `self.slot_stride` inside `staging`, and upload the whole batch in ONE
    /// contiguous `copy_htod_async` (eliminating per-expert USB4 round-trip sync stalls!).
    #[allow(clippy::too_many_arguments)]
    pub fn prewarm_batch_pinned(
        &mut self,
        ctx: &CudaContext,
        stream: CUstream,
        staging: &mut PinnedBuf<'_, u8>,
        host_slot_table: &mut [i32],
        layer: u16,
        start_eid: usize,
        count: usize,
        raw: &[u8],
        g_base: usize,
        g_eb: usize,
        u_base: usize,
        u_eb: usize,
        d_base: usize,
        d_eb: usize,
    ) -> Result<usize, String> {
        if count == 0 {
            return Ok(0);
        }
        let g_al = align256(g_eb);
        let u_al = align256(u_eb);
        let d_al = align256(d_eb);
        let packed_len = g_al + u_al + d_al;
        if packed_len > self.slot_stride {
            return Err(format!(
                "layer {layer} expert size {packed_len} > slot stride {}",
                self.slot_stride
            ));
        }
        if self.next_free + count > self.capacity {
            return Err(format!(
                "HotExpertCache batch prewarm exceeded capacity ({} + {} > {})",
                self.next_free, count, self.capacity
            ));
        }
        let start_slot = self.next_free;
        let stride = self.slot_stride;
        let total_bytes = count * stride;
        let dst = &mut staging.as_mut_slice()[..total_bytes];

        for i in 0..count {
            let eid = start_eid + i;
            let off = i * stride;
            let g_off = g_base + eid * g_eb;
            let u_off = u_base + eid * u_eb;
            let d_off = d_base + eid * d_eb;
            dst[off..off + g_eb].copy_from_slice(&raw[g_off..g_off + g_eb]);
            dst[off + g_al..off + g_al + u_eb].copy_from_slice(&raw[u_off..u_off + u_eb]);
            dst[off + g_al + u_al..off + g_al + u_al + d_eb]
                .copy_from_slice(&raw[d_off..d_off + d_eb]);

            let slot_idx = start_slot + i;
            let tbl_idx = (layer as usize) * EXPERTS_PER_LAYER + eid;
            if tbl_idx < host_slot_table.len() {
                host_slot_table[tbl_idx] = slot_idx as i32;
            }
            self.slots[slot_idx] = SlotMeta {
                key: Some((layer, eid as u16)),
                ref_bit: true,
            };
            self.map.insert((layer, eid as u16), slot_idx);
        }
        self.next_free += count;
        if (layer as usize) < MAX_CACHE_LAYERS {
            self.layer_resident[layer as usize] =
                self.layer_resident[layer as usize].saturating_add(count as u16);
        }

        let base_va = self.arena.ptr + (start_slot * stride) as u64;
        ctx.copy_htod_async(base_va, dst, stream)?;
        Ok(count)
    }

    /// Upload the full `49 × 512 × i32` host shadow slot table to GDDR7 in a single transfer.
    pub fn upload_slot_table(
        &self,
        ctx: &CudaContext,
        host_slot_table: &[i32],
    ) -> Result<(), String> {
        let expected = MAX_CACHE_LAYERS * EXPERTS_PER_LAYER;
        if host_slot_table.len() != expected {
            return Err(format!(
                "host_slot_table len {} != expected {expected}",
                host_slot_table.len()
            ));
        }
        ctx.copy_htod_sync(self.d_slot_table.ptr, host_slot_table)
    }

    /// Pin the contiguous prefix of slots belonging to `512/512` fully-resident layers so
    /// CLOCK eviction on partial layers can NEVER evict a full zero-sync layer!
    pub fn pin_full_layers(&mut self) -> usize {
        let mut pinned = 0usize;
        while pinned < self.next_free {
            if let Some((layer, _)) = self.slots[pinned].key {
                if self.is_layer_fully_resident(layer as usize) {
                    pinned += 1;
                    continue;
                }
            }
            break;
        }
        self.pinned_slots = pinned;
        if self.clock_hand < pinned {
            self.clock_hand = pinned;
        }
        pinned
    }

    /// Promote `(layer, expert_id)` into GDDR7 and update `d_slot_table` (clearing any evicted entry to `-1`).
    #[allow(clippy::too_many_arguments)]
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

        let g_al = align256(gate_bytes.len());
        let u_al = align256(up_bytes.len());
        let d_al = align256(down_bytes.len());
        if g_al + u_al + d_al > self.slot_stride {
            return Err(format!(
                "expert ({layer},{expert_id}) size {} > slot stride {}",
                g_al + u_al + d_al,
                self.slot_stride
            ));
        }

        let slot_idx = if self.next_free < self.capacity {
            let idx = self.next_free;
            self.next_free += 1;
            idx
        } else {
            let evictable = self.capacity.saturating_sub(self.pinned_slots);
            if evictable == 0 {
                return Ok(0);
            }
            if self.clock_hand < self.pinned_slots || self.clock_hand >= self.capacity {
                self.clock_hand = self.pinned_slots;
            }
            let victim = loop {
                let idx = self.clock_hand;
                self.clock_hand =
                    self.pinned_slots + ((idx - self.pinned_slots + 1) % evictable);
                if !self.slots[idx].ref_bit {
                    break idx;
                }
                self.slots[idx].ref_bit = false;
            };
            if let Some((old_l, old_e)) = self.slots[victim].key.take() {
                self.map.remove(&(old_l, old_e));
                if (old_l as usize) < MAX_CACHE_LAYERS {
                    self.layer_resident[old_l as usize] =
                        self.layer_resident[old_l as usize].saturating_sub(1);
                }
                // Clear evicted entry to `-1` in GPU-resident `d_slot_table` directly via command stream!
                let old_va = self.d_slot_table.ptr
                    + ((old_l as usize) * EXPERTS_PER_LAYER + (old_e as usize)) as u64 * 4;
                ctx.memset_u32_ptr_async(old_va, 0xFFFF_FFFFu32, 1, stream)?;
                self.evictions += 1;
            }
            victim
        };

        let base_va = self.arena.ptr + (slot_idx * self.slot_stride) as u64;
        let gate_va = base_va;
        let up_va = gate_va + g_al as u64;
        let down_va = up_va + u_al as u64;

        ctx.copy_htod_async(gate_va, gate_bytes, stream)?;
        ctx.copy_htod_async(up_va, up_bytes, stream)?;
        ctx.copy_htod_async(down_va, down_bytes, stream)?;

        let new_va = self.d_slot_table.ptr
            + ((layer as usize) * EXPERTS_PER_LAYER + (expert_id as usize)) as u64 * 4;
        ctx.memset_u32_ptr_async(new_va, slot_idx as u32, 1, stream)?;

        self.slots[slot_idx] = SlotMeta {
            key: Some((layer, expert_id)),
            ref_bit: true,
        };
        self.map.insert((layer, expert_id), slot_idx);
        if (layer as usize) < MAX_CACHE_LAYERS {
            self.layer_resident[layer as usize] =
                self.layer_resident[layer as usize].saturating_add(1);
        }
        self.promotions += 1;
        Ok(slot_idx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tight_slot_stride_and_dynamic_capacity_math() {
        // Exact Qwen3.8-Flash-Next Q4_K+Q5_1 vs Q4_K+Q8_0 vs Q5_K+Q8_0 expert sizes
        let q4k = 640 * (2560 / 256) * 144; // 921,600 B
        let q5k = 640 * (2560 / 256) * 176; // 1,126,400 B
        let q51 = 2560 * (640 / 32) * 24;   // 1,228,800 B
        let q80 = 2560 * (640 / 32) * 34;   // 1,740,800 B

        // Stage 1 (layers 16..32): mix of (Q4K,Q4K,Q5_1) and (Q4K,Q4K,Q8_0) -> 3,584,000 B (3.418 MiB)
        let s1 = compute_stage_slot_stride(&[(q4k, q4k, q51), (q4k, q4k, q80)]);
        assert_eq!(s1, 3_584_000);
        assert_eq!(s1 % 256, 0);

        // Stage 0 (layers 0..16): includes blk.2 (Q5K,Q5K,Q8_0) -> 3,993,600 B (3.809 MiB)
        let s0 = compute_stage_slot_stride(&[(q4k, q4k, q51), (q5k, q5k, q80)]);
        assert_eq!(s0, 3_993_600);
        assert!(s0 < EXPERT_SLOT_STRIDE);

        // 29.8 GiB free on Stage 1 (after 1.28 GiB trunk + 0.6 GiB scratch) -> caps at 8,192 (100%!)
        let free_s1 = (29.8 * 1024.0 * 1024.0 * 1024.0) as usize;
        let cap_s1 = compute_dynamic_cache_slots(free_s1, HOT_CACHE_VRAM_MARGIN_BYTES, s1, 16 * 512);
        assert_eq!(cap_s1, 8192);

        // 28.0 GiB free on Stage 0 -> fits ~6,900+ slots (> 5,632 legacy!)
        let free_s0 = (28.0 * 1024.0 * 1024.0 * 1024.0) as usize;
        let cap_s0 = compute_dynamic_cache_slots(free_s0, HOT_CACHE_VRAM_MARGIN_BYTES, s0, 16 * 512);
        assert!(cap_s0 > 6800 && cap_s0 <= 8192, "unexpected cap_s0={cap_s0}");
    }

    #[test]
    fn prewarm_plan_packs_full_layers_first_then_distributes_remainder() {
        // 16 trunk layers + MTP, 7,800 slots -> 15 full 512/512 trunk layers (7,680) + 120 split across blk 15 & MTP
        let plan = plan_prewarm_layers(16, true, 7800);
        let full: usize = plan.iter().filter(|&&(_, c)| c == 512).count();
        let total: usize = plan.iter().map(|&(_, c)| c).sum();
        assert_eq!(full, 15);
        assert_eq!(total, 7800);
        assert_eq!(plan[15], (15, 60));
        assert_eq!(plan[16], (16, 60));

        // 16 trunk layers, 8,192 slots -> all 16 layers 512/512!
        let plan_full = plan_prewarm_layers(16, false, 8192);
        assert_eq!(plan_full.len(), 16);
        assert!(plan_full.iter().all(|&(_, c)| c == 512));
    }
}
