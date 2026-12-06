//! Cross-conversation KV store, keyed in fixed-size token blocks.
//!
//! A prompt's K/V rows never change once written, so the rows one request materialized can seed
//! any later request that starts with the same tokens — a new conversation, an evicted slot, or a
//! different chat on the same model. The slot pool already reuses KV between its own slots
//! (`ParallelSeam::checkout` seeds from a free slot); this store is the same idea with the rows in
//! a tier of stores, so the reuse survives eviction and outlives the conversation that produced it.
//!
//! Rows are stored per 128-token block, chained: a block's id hashes its predecessor's id with its
//! own tokens, so a block only matches at the position it was written at (rope makes rows
//! position-bound) and ten conversations sharing a system prompt keep ONE copy of it.
//!
//! The payoff is the prefill it skips: 8k of KV uploads over PCIe in about 0.12 s, while
//! re-prefilling the same tokens costs tens of seconds.

use crate::Config;
use anyhow::{anyhow, ensure, Result};
use infr_core::backend::Backend;
use infr_core::config::KvBackend;
use infr_core::{DType, Metadata, TensorInfo, WeightSource};
use std::collections::HashMap;
use std::sync::Arc;

#[cfg(test)]
use super::weights::SlotView;
use super::{
    kv_tier::{
        decode_meta, encode_meta, is_live_window, BlockMeta, Bounded, BudgetedStore, DeviceKv, Fnv,
        KvRows, KvStore, RedbKv, RedisKv, Tiered, BLOCK_ID_FLOOR, FORMATS_META_ID,
        LIVE_WINDOW_BASE,
    },
    pool::{PagedSlot, SlotMap},
    weights::{RecurrentSnap, SeamKv},
};
use infr_vulkan::paged::PAGE_ROWS;

/// Tokens per stored block. Smaller blocks share more (a 600-token system prompt with two
/// different tails stores each half once) at the price of one download per new block.
pub(crate) const BLOCK_TOKENS: usize = 128;

/// Below this many shared tokens the upload costs more than re-prefilling them.
pub(crate) const MIN_PREFIX_TOKENS: usize = 256;

/// Whole blocks in one KV page: a retained page covers exactly this many chained blocks.
const BLOCKS_PER_PAGE: usize = PAGE_ROWS / BLOCK_TOKENS;
const _: () = assert!(PAGE_ROWS.is_multiple_of(BLOCK_TOKENS));

/// Rows a capture keeps: every row the slot wrote, so the reply is reusable too. A recurrent model
/// resumes only from a snapshot, which prefill takes at prompt boundaries, so its reply rows would
/// never be read back.
pub(crate) fn capture_upto(cfg: &Config, kv: &SeamKv, prompt_len: usize) -> usize {
    if cfg.has_recurrent_state() {
        prompt_len
    } else {
        kv.cached_len()
    }
}

/// Chain id of a block: the previous block's id mixed with this block's tokens, kept below
/// [`BLOCK_ID_FLOOR`] so a hash can never land on a live window's extent or a metadata id.
///
/// FNV-1a, not `DefaultHasher`: the ids are written to a tier, so they must not change with the
/// toolchain. Every lookup also compares the token ids, so a collision costs a miss, and a
/// capture under a colliding id replaces the older block.
fn block_id(prev: u64, tokens: &[u32]) -> u64 {
    let mut h = Fnv::new();
    h.bytes(&prev.to_le_bytes());
    for t in tokens {
        h.bytes(&t.to_le_bytes());
    }
    h.0 % BLOCK_ID_FLOOR
}

/// Version of the [`store_key`] derivation; bump it so blocks keyed the old way become unreachable.
const KEY_NAMESPACE_VERSION: u64 = 3;

/// Namespace of a model's blocks: geometry, name, quantization and every tensor's name/dtype/shape;
/// two files agreeing on all of those yet holding different weights still collide.
pub(crate) fn store_key(model: &super::model::SeamModel) -> u64 {
    let w = model.weights();
    weights_key(model.config(), w.metadata(), w.tensors())
}

/// The pure part of [`store_key`]: only file metadata and the tensor table, nothing host-specific,
/// so byte-identical files on two hosts share one namespace.
fn weights_key(cfg: &Config, meta: &Metadata, tensors: &[TensorInfo]) -> u64 {
    let mut h = Fnv::new();
    h.bytes(&KEY_NAMESPACE_VERSION.to_le_bytes());
    for v in [
        cfg.n_layer,
        cfg.n_embd,
        cfg.n_head,
        cfg.n_kv,
        cfg.head_dim,
        cfg.rope_dim,
        cfg.n_ctx_train,
        cfg.vocab,
        cfg.n_ff,
    ] {
        h.bytes(&(v as u64).to_le_bytes());
    }
    // Rotary embedding. The same weights rope differently under another theta, scaling or
    // section layout, and the cached keys carry those angles — while no tensor shape moves when
    // only that metadata changes. Per layer, so an arch whose SWA and full layers differ is
    // covered without knowing how that split is configured.
    for l in 0..cfg.n_layer {
        h.bytes(&cfg.layer_rope_theta(l).to_bits().to_le_bytes());
        h.bytes(&(cfg.layer_rope_dim(l) as u64).to_le_bytes());
    }
    for f in [
        cfg.compress_rope_theta,
        cfg.rope_scaling_factor,
        cfg.rope_yarn_beta_fast,
        cfg.rope_yarn_beta_slow,
        cfg.rope_yarn_log_mul,
        cfg.rope_attn_factor,
    ] {
        h.bytes(&f.to_bits().to_le_bytes());
    }
    for v in [
        cfg.rope_scaling_orig_ctx as u64,
        cfg.qk_rope_dim as u64,
        cfg.no_rope_step as u64,
        u64::from(cfg.rope_scaling_yarn),
        u64::from(cfg.rope_freq_factors),
    ] {
        h.bytes(&v.to_le_bytes());
    }
    for s in cfg.rope_sections {
        h.bytes(&(s as u64).to_le_bytes());
    }
    // A presence tag before each optional field keeps an absent key distinct from any value.
    for key in ["general.architecture", "general.name"] {
        match meta.str(key) {
            Some(s) => {
                h.bytes(&[1]);
                hash_str(&mut h, s);
            }
            None => h.bytes(&[0]),
        }
    }
    for key in ["general.file_type", "general.quantization_version"] {
        match meta.u64(key) {
            Some(v) => {
                h.bytes(&[1]);
                h.bytes(&v.to_le_bytes());
            }
            None => h.bytes(&[0]),
        }
    }
    h.bytes(&(tensors.len() as u64).to_le_bytes());
    for t in tensors {
        hash_str(&mut h, &t.name);
        // The variant name, not its discriminant: inserting a new DType must not move every key.
        hash_str(&mut h, &format!("{:?}", t.dtype));
        h.bytes(&(t.shape.len() as u64).to_le_bytes());
        for d in &t.shape {
            h.bytes(&(*d as u64).to_le_bytes());
        }
    }
    h.0
}

/// A length-prefixed string, so adjacent fields can't run into each other.
fn hash_str(h: &mut Fnv, s: &str) {
    h.bytes(&(s.len() as u64).to_le_bytes());
    h.bytes(s.as_bytes());
}

/// A KV dtype's tag in the formats blob.
fn fmt_tag(d: DType) -> Option<u8> {
    Some(match d {
        DType::F32 => 1,
        DType::F16 => 2,
        DType::Bf16 => 3,
        DType::Q8_0 => 4,
        DType::Q4_0 => 5,
        DType::Q4_1 => 6,
        DType::Q5_0 => 7,
        DType::Q5_1 => 8,
        DType::Iq4Nl => 9,
        DType::Turbo2 => 10,
        DType::Turbo3 => 11,
        DType::Turbo4 => 12,
        _ => return None,
    })
}

fn fmt_from_tag(tag: u8) -> Option<DType> {
    Some(match tag {
        1 => DType::F32,
        2 => DType::F16,
        3 => DType::Bf16,
        4 => DType::Q8_0,
        5 => DType::Q4_0,
        6 => DType::Q4_1,
        7 => DType::Q5_0,
        8 => DType::Q5_1,
        9 => DType::Iq4Nl,
        10 => DType::Turbo2,
        11 => DType::Turbo3,
        12 => DType::Turbo4,
        _ => return None,
    })
}

/// The formats blob: the KV layouts every stored block was captured with.
fn encode_formats(k_fmt: DType, v_fmt: DType) -> Option<Vec<u8>> {
    let mut blob = vec![1, fmt_tag(k_fmt)?, fmt_tag(v_fmt)?];
    let mut h = Fnv::new();
    h.bytes(&blob);
    blob.extend_from_slice(&h.0.to_le_bytes());
    Some(blob)
}

fn decode_formats(blob: &[u8]) -> Option<(DType, DType)> {
    if blob.len() != 11 || blob[0] != 1 {
        return None;
    }
    let mut h = Fnv::new();
    h.bytes(&blob[..3]);
    if blob[3..] != h.0.to_le_bytes() {
        return None;
    }
    Some((fmt_from_tag(blob[1])?, fmt_from_tag(blob[2])?))
}

/// The index entry of one stored block: `tokens.len()` token ids whose rows are extent `id`.
///
/// The length is `BLOCK_TOKENS` except for the tail of a captured prefix, which may be short; a
/// short block only ever matches at the end of a prompt.
struct Entry {
    tokens: Vec<u32>,
    /// Rows plus snapshot, what `stats` reports.
    bytes: usize,
    /// A recurrent-state snapshot rides at the block's end inside the same extent.
    snap: bool,
    /// The slot's write position when the block was captured (see [`BlockMeta::captured_end`]).
    captured_end: usize,
    /// Rows past the block's last token, on a chain's last block only (see
    /// [`BlockMeta::tail_rows`]).
    tail_rows: usize,
    /// The store holds the block's extent. `false` for a block only a resident page map holds.
    stored: bool,
}

/// A parked conversation's pages, kept in the pool instead of copied out: the first
/// `map.len()` whole pages of the chain `blocks` names. A restore adopts them by reference.
struct Resident {
    map: SlotMap,
    /// Chained ids of the full blocks the pages hold, from token 0.
    blocks: Vec<u64>,
    tokens: Vec<u32>,
    /// LRU stamp; the oldest resident is spilled first.
    tick: u64,
}

/// The prefix cache: a token index over content-addressed block extents in `S`.
///
/// Rows are kept per 128-token block, chained: a block's id hashes its predecessor's id with its
/// own tokens, so a block only matches at the position it was written at (rope makes rows
/// position-bound) and ten conversations sharing a system prompt keep one copy of it. A block's
/// rows and its recurrent snapshot are one extent `id`, so an eviction moves or drops both.
pub(crate) struct BlockCache<S: KvStore> {
    store: S,
    index: HashMap<u64, Entry>,
    /// Whether `[[kv.block]]` configured a cache at all.
    enabled: bool,
    /// The KV layouts the blocks were captured with; a dtype change invalidates every block.
    k_fmt: DType,
    v_fmt: DType,
    /// The formats the store's blob already records, so a capture rewrites it only on a change.
    formats_saved: Option<(DType, DType)>,
    /// Parked page maps, held in the pool until a restore adopts them or pressure spills them.
    resident: Vec<Resident>,
    /// Most pages the residents may hold together: the `vram` tier's size. `None` leaves them
    /// bounded only by the pool's free pages.
    resident_cap: Option<usize>,
    tick: u64,
    /// Restores that read rows from the store, and the tokens they read.
    pub(crate) restores: u64,
    pub(crate) restored_tokens: u64,
    pub(crate) captures: u64,
    /// Restores that adopted a resident's pages, and the tokens those pages held.
    pub(crate) resident_hits: u64,
    pub(crate) resident_tokens: u64,
    /// Residents given back to the pool under page pressure.
    pub(crate) resident_spills: u64,
    /// A store-backed window: steps taken, bytes of the window written out and read back, the
    /// last step's bytes, and live windows hydrated into a slot without a re-prefill.
    pub(crate) mirror_steps: u64,
    pub(crate) mirror_written: u64,
    pub(crate) mirror_read: u64,
    pub(crate) mirror_last: u64,
    pub(crate) hydrated: u64,
    pub(crate) hydrated_tokens: u64,
    /// The live window's rows coming back from the store, reused across test steps so a mirrored
    /// window allocates nothing per token.
    #[cfg(test)]
    mirror_down: KvRows,
}

impl<S: KvStore> BlockCache<S> {
    /// Build a cache over `store`. A disabled cache returns immediately from every call, so the
    /// engine pays nothing for a feature nobody asked for. Loading reads the index only, never a
    /// block's bytes.
    pub(crate) fn new(store: S, enabled: bool) -> Self {
        let mut cache = Self {
            store,
            index: HashMap::new(),
            enabled,
            k_fmt: DType::F16,
            v_fmt: DType::F16,
            formats_saved: None,
            resident: Vec::new(),
            resident_cap: None,
            tick: 0,
            restores: 0,
            restored_tokens: 0,
            captures: 0,
            resident_hits: 0,
            resident_tokens: 0,
            resident_spills: 0,
            mirror_steps: 0,
            mirror_written: 0,
            mirror_read: 0,
            mirror_last: 0,
            hydrated: 0,
            hydrated_tokens: 0,
            #[cfg(test)]
            mirror_down: KvRows::default(),
        };
        if enabled {
            cache.load();
        }
        cache
    }

    /// Fill the index from the store's extent ids and their metadata. A missing or unreadable
    /// formats blob leaves the cache empty; it never fails startup.
    fn load(&mut self) {
        let started = std::time::Instant::now();
        tracing::debug!("kv store: loading the block index");
        let formats = match self.store.meta(FORMATS_META_ID) {
            Ok(Some(blob)) => blob,
            Ok(None) => {
                tracing::debug!("kv store: no saved blocks; starting empty");
                return;
            }
            Err(e) => {
                tracing::warn!(error = %e, "kv store: reading the saved formats failed");
                return;
            }
        };
        let Some((k_fmt, v_fmt)) = decode_formats(&formats) else {
            tracing::warn!("kv store: the saved formats are unreadable; starting empty");
            return;
        };
        self.k_fmt = k_fmt;
        self.v_fmt = v_fmt;
        self.formats_saved = Some((k_fmt, v_fmt));
        let ids = match self.store.extents() {
            Ok(ids) => ids,
            Err(e) => {
                tracing::warn!(error = %e, "kv store: listing the saved extents failed");
                return;
            }
        };
        let stored = ids.len();
        let ids: Vec<u64> = ids
            .into_iter()
            .filter(|id| *id != FORMATS_META_ID && !is_live_window(*id))
            .collect();
        tracing::debug!(
            extents = stored,
            blocks = ids.len(),
            k_fmt = ?k_fmt,
            v_fmt = ?v_fmt,
            "kv store: reading the saved block index"
        );
        let metas = match self.store.metas(&ids) {
            Ok(metas) => metas,
            Err(e) => {
                tracing::warn!(error = %e, "kv store: reading the saved index entries failed");
                return;
            }
        };
        let mut dropped = 0u64;
        for (id, meta) in ids.into_iter().zip(metas) {
            if let Some(blob) = meta {
                match decode_meta(&blob) {
                    Ok(m) => {
                        self.index.insert(
                            id,
                            Entry {
                                tokens: m.tokens,
                                bytes: m.bytes,
                                snap: m.snap,
                                captured_end: m.captured_end,
                                tail_rows: m.tail_rows,
                                stored: true,
                            },
                        );
                    }
                    Err(e) => {
                        dropped += 1;
                        tracing::warn!(id, error = %e, "kv store: dropped a block's bad index entry")
                    }
                }
            }
        }
        tracing::info!(
            blocks = self.index.len(),
            bytes = self.index.values().map(|e| e.bytes).sum::<usize>(),
            dropped,
            elapsed_ms = started.elapsed().as_millis() as i64,
            "kv store: loaded the saved prefix index"
        );
    }

    pub(crate) fn enabled(&self) -> bool {
        self.enabled
    }

    /// Drop the live-window extents no slot of this engine owns: a previous run with a wider
    /// `--parallel`, or a store-led run whose slots are gone. They are exempt from eviction, so a
    /// bounded store that kept them would stay over budget for good.
    pub(crate) fn reserve_windows(&mut self, slots: usize) -> Result<usize> {
        let ids = self.store.extents()?;
        let mut dropped = 0;
        for id in ids.into_iter().filter(|id| is_live_window(*id)) {
            if (LIVE_WINDOW_BASE - id) as usize >= slots {
                self.store.remove(id)?;
                dropped += 1;
            }
        }
        if dropped > 0 {
            tracing::info!(
                dropped,
                slots,
                "kv store: dropped live windows no slot owns"
            );
        }
        Ok(dropped)
    }

    /// Store the rows downloaded from a live window as extent `id`, recording the tokens they
    /// match when those changed. Returns the bytes written.
    ///
    /// Split from the device side (see [`super::Mirror`]) so a slot's step does not hold the
    /// shared store lock across its download and upload: the transfers touch buffers, not the
    /// index, and one slot's copy must not stall every other slot's cache lookups.
    pub(crate) fn mirror_put(
        &mut self,
        id: u64,
        rows: KvRows,
        meta: Option<&[u32]>,
    ) -> Result<u64> {
        let bytes = rows.bytes() as u64;
        let snap = rows.snap.is_some();
        let captured_end = rows.rows;
        self.store.put(id, 0, rows)?;
        if let Some(tokens) = meta {
            let m = BlockMeta {
                tokens: tokens.to_vec(),
                snap,
                bytes: bytes as usize,
                captured_end,
                tail_rows: 0,
            };
            self.store.set_meta(id, &encode_meta(&m))?;
        }
        self.mirror_written += bytes;
        Ok(bytes)
    }

    /// Read extent `id`'s rows `0..rows` back into `down`, insisting it holds exactly `expect`
    /// bytes: the store's answer to what was just written, which is what makes it authoritative.
    pub(crate) fn mirror_read(
        &mut self,
        id: u64,
        rows: usize,
        expect: u64,
        down: &mut KvRows,
    ) -> Result<()> {
        down.clear();
        ensure!(
            self.store.get(id, 0..rows, down)?,
            "kv store: the live window left the store one step after writing it"
        );
        ensure!(
            down.bytes() as u64 == expect,
            "kv store: the live window came back as {} bytes, not {expect}",
            down.bytes()
        );
        self.mirror_read += expect;
        self.mirror_steps += 1;
        self.mirror_last = expect;
        Ok(())
    }

    /// One step of `slot`'s live window through the store: download rows `0..slot.rows`, write
    /// them as extent `id`, read them back, and write the store's answer into the slot. The
    /// engine's steps go through [`super::Mirror`], which runs the transfers outside the lock;
    /// this is the same sequence composition for tests.
    #[cfg(test)]
    pub(crate) fn mirror_step(
        &mut self,
        be: &dyn Backend,
        cfg: &Config,
        slot: SlotView<'_>,
        id: u64,
        meta: Option<&[u32]>,
    ) -> Result<()> {
        let rows = slot.rows;
        ensure!(rows > 0, "kv store: a live window of no rows");
        let mut up = KvRows::default();
        DeviceKv::on(id, be, cfg, slot).get(id, 0..rows, &mut up)?;
        let bytes = self.mirror_put(id, up, meta)?;
        let mut down = std::mem::take(&mut self.mirror_down);
        let read = self.mirror_read(id, rows, bytes, &mut down);
        self.mirror_down = down;
        read?;
        DeviceKv::on(id, be, cfg, slot).write(id, 0, &self.mirror_down)
    }

    /// Load extent `id`'s window into `kv` when its recorded tokens are a prefix of `prompt`.
    ///
    /// The mirror's counterpart to a block restore, and why a second process resumes without a
    /// re-prefill: the window is row-exact, so `ParallelSeam::generate` tries it before the block
    /// index. Anything it cannot prove applies is refused — including every model whose cache
    /// carries state the rows do not (see `Config::has_unrewindable_state`): the extent holds K/V
    /// rows and recurrent snapshots, not DeepSeek V4's compressor rings, so restoring one there
    /// would leave the state that produced those rows behind.
    pub(crate) fn hydrate(
        &mut self,
        be: &dyn Backend,
        cfg: &Config,
        kv: &mut SeamKv,
        prompt: &[u32],
        id: u64,
    ) -> Result<usize> {
        if cfg.has_unrewindable_state() {
            return Ok(0);
        }
        let Some(blob) = self.store.meta(id)? else {
            return Ok(0);
        };
        let BlockMeta {
            tokens,
            snap,
            captured_end,
            ..
        } = decode_meta(&blob)?;
        // The rows were written under one pair of KV formats; another pair is not a cache miss
        // that a re-prefill repairs, it is a different row layout for the same extent.
        if self.k_fmt != kv.k_fmt || self.v_fmt != kv.v_fmt {
            tracing::debug!(
                stored = ?(self.k_fmt, self.v_fmt),
                wanted = ?(kv.k_fmt, kv.v_fmt),
                "kv store: the stored window has other KV formats"
            );
            return Ok(0);
        }
        // The runner never starts a prefill past `prompt.len() - 1` (one token has to be fed to
        // sample from), so a longer prefix would not be used even if the store held it.
        let n = super::common_prefix_len(&tokens, prompt).min(prompt.len().saturating_sub(1));
        if n < MIN_PREFIX_TOKENS || n <= kv.cached_len() {
            return Ok(0);
        }
        // A ring recycled the rows before `written_end`; a window that long is not in the store
        // either (its first rows were never mirrored).
        let ring = kv.window_ring_rows(be, cfg);
        if ring.is_some_and(|rows| n > rows) {
            return Ok(0);
        }
        // A ring keeps only its newest rows, so an extent captured after it wrapped no longer
        // holds this window's first rows: nothing to adopt, and nothing worth reading.
        if ring.is_some_and(|rows| captured_end > rows) {
            tracing::debug!(
                captured_end,
                n,
                "kv store: the stored window was captured below the rows this one reads"
            );
            return Ok(0);
        }
        let mut rows = KvRows::default();
        if !self.store.get(id, 0..n, &mut rows)? {
            return Ok(0);
        }
        // A snapshot travels with the extent's LAST row only, so a shorter prefix has none.
        if snap && rows.snap.is_none() {
            return Ok(0);
        }
        // A wrapped ring leaves the oldest rows in no layer at all: the extent's token metadata
        // still names them, the rows it holds start later. Adopting that window would claim rows
        // the attention kernel never receives, so require every layer to cover them — the same
        // check a block restore makes.
        for l in 0..cfg.n_layer {
            if cfg.is_recurrent_layer(l) {
                continue;
            }
            let from = kv.row_layout(be, cfg, l).oldest_resident(n);
            if from < n && !rows.layers.get(l).is_some_and(|r| r.covers(from..n)) {
                tracing::debug!(
                    layer = l,
                    need = from,
                    "kv store: the stored window misses the rows a layer still attends to"
                );
                return Ok(0);
            }
        }
        if let Some(p) = kv.paged.as_mut() {
            // Hydration is an optimisation: pages it cannot get are a re-prefill, not a failure.
            if p.make_private(be, 0, n).is_err() {
                tracing::debug!(rows = n, "kv store: no pages for the stored window");
                return Ok(0);
            }
        }
        if let Err(e) = DeviceKv::new(id, be, cfg, kv).put(id, 0, rows) {
            // Some layers may have landed before the failing one; the slot cannot claim a prefix
            // its rows no longer match.
            kv.reset();
            return Err(e);
        }
        kv.cached.clear();
        kv.cached.extend_from_slice(&tokens[..n]);
        kv.written_end = n;
        self.hydrated += 1;
        self.hydrated_tokens += n as u64;
        tracing::debug!(id, rows = n, "kv store: adopted the stored window");
        Ok(n)
    }

    /// Store block `id`'s rows and index it, replacing any block under the same id. `rows` may
    /// hold more than the block's tokens: a chain's last block also carries the rows a prefill
    /// wrote past them.
    fn insert(
        &mut self,
        id: u64,
        tokens: Vec<u32>,
        rows: KvRows,
        captured_end: usize,
    ) -> Result<()> {
        let bytes = rows.bytes();
        let snap = rows.snap.is_some();
        let tail_rows = rows.rows.saturating_sub(tokens.len());
        self.store.put(id, 0, rows)?;
        self.index.insert(
            id,
            Entry {
                tokens,
                bytes,
                snap,
                captured_end,
                tail_rows,
                stored: true,
            },
        );
        self.write_meta(id)
    }

    /// Rewrite the block's extent with `snap` at its end, so the rows and their state evict
    /// together.
    fn attach(&mut self, id: u64, snap: Arc<RecurrentSnap>) -> Result<bool> {
        let Some(entry) = self.index.get(&id) else {
            return Ok(false);
        };
        let (len, tail) = (entry.tokens.len(), entry.tail_rows);
        let mut rows = KvRows::default();
        if !self.store.get(id, 0..len + tail, &mut rows)? {
            self.drop_entry(id);
            return Ok(false);
        }
        rows.snap = Some(snap);
        let bytes = rows.bytes();
        self.store.put(id, 0, rows)?;
        let entry = self.index.get_mut(&id).expect("an indexed block");
        entry.bytes = bytes;
        entry.snap = true;
        self.write_meta(id)?;
        Ok(true)
    }

    /// Persist the block's index entry beside its extent.
    fn write_meta(&mut self, id: u64) -> Result<()> {
        let Some(entry) = self.index.get(&id) else {
            return Ok(());
        };
        let blob = encode_meta(&BlockMeta {
            tokens: entry.tokens.clone(),
            snap: entry.snap,
            bytes: entry.bytes,
            captured_end: entry.captured_end,
            tail_rows: entry.tail_rows,
        });
        self.store.set_meta(id, &blob)
    }

    fn drop_entry(&mut self, id: u64) {
        let Some(entry) = self.index.remove(&id) else {
            return;
        };
        if !entry.stored {
            return;
        }
        if let Err(e) = self.store.remove(id) {
            tracing::warn!(error = %e, "kv store: dropping a block's extent failed");
        }
    }

    fn clear(&mut self) {
        self.resident.clear();
        let ids: Vec<u64> = self.index.keys().copied().collect();
        for id in ids {
            self.drop_entry(id);
        }
    }

    /// Whether the store holds block `id` with exactly `tokens`.
    fn find(&self, id: u64, tokens: &[u32]) -> bool {
        self.index
            .get(&id)
            .is_some_and(|e| e.stored && e.tokens == tokens)
    }

    /// Whether a resident page map holds block `id`.
    fn resident_covers(&self, id: u64) -> bool {
        self.resident.iter().any(|r| r.blocks.contains(&id))
    }

    /// Walk `prompt` block by block; return the tokens covered by the leading stored run and the
    /// ids of the blocks that cover them, with their use stamped.
    fn matched(&mut self, prompt: &[u32]) -> (usize, Vec<u64>) {
        let mut id = 0u64;
        let mut n = 0usize;
        let mut hits = Vec::new();
        while n < prompt.len() {
            let len = BLOCK_TOKENS.min(prompt.len() - n);
            let Some((next, take)) = self.longest_block(id, &prompt[n..n + len]) else {
                break;
            };
            id = next;
            hits.push(id);
            n += take;
        }
        (n, hits)
    }

    /// The longest stored block whose tokens are a prefix of `window`, chained after `prev`.
    ///
    /// A chain's last block is the tail of whatever prefix was captured, so it can be shorter than
    /// [`BLOCK_TOKENS`], and a prompt that continues past it still matches it — which is the whole
    /// of a continuing conversation's reuse. Only the length actually stored has an entry, so the
    /// scan costs one index lookup per length and no store call until one hits.
    fn longest_block(&mut self, prev: u64, window: &[u32]) -> Option<(u64, usize)> {
        for len in (1..=window.len()).rev() {
            let id = block_id(prev, &window[..len]);
            let Some(entry) = self.index.get(&id) else {
                continue;
            };
            if entry.tokens != window[..len] {
                continue;
            }
            let stored = entry.stored;
            if stored && self.store.contains(id) {
                return Some((id, len));
            }
            if self.resident_covers(id) {
                if let Some(entry) = self.index.get_mut(&id) {
                    entry.stored = false;
                }
                return Some((id, len));
            }
            // The store evicted it and no resident kept its rows: drop the dead entry.
            self.index.remove(&id);
        }
        None
    }

    /// Copy the longest stored run of blocks into `kv` (a device upload per layer per run of
    /// present rows) and mark those tokens materialized. Returns the number of tokens restored.
    ///
    /// A sliding-window ring is written at each block's own ring position (`start % rows`), so a
    /// prefix longer than the ring still seeds it: the newest blocks overwrite the oldest, which
    /// is exactly the window attention will read. That also lets a destination whose own cache has
    /// wrapped take a restore — the ring it lays down replaces every row the window reads — so the
    /// only refusal is a match that ends below the rows its blocks kept.
    pub(crate) fn restore(
        &mut self,
        be: &dyn Backend,
        cfg: &Config,
        kv: &mut SeamKv,
        prompt: &[u32],
    ) -> Result<usize> {
        if !self.enabled() && self.resident.is_empty() {
            return Ok(0);
        }
        let started = std::time::Instant::now();
        let (mut p, hits) = self.matched(prompt);
        tracing::debug!(
            prompt = prompt.len(),
            matched = p,
            blocks = hits.len(),
            "kv store: restore matched"
        );
        if p < MIN_PREFIX_TOKENS || self.k_fmt != kv.k_fmt || self.v_fmt != kv.v_fmt {
            return Ok(0);
        }
        p = p.min(kv.max_ctx);
        let ring = kv.window_ring_rows(be, cfg);
        let len = |id: &u64| self.index[id].tokens.len();
        let mut keep = Vec::new();
        let mut n = 0usize;
        for id in hits {
            if n + len(&id) > p {
                break;
            }
            n += len(&id);
            keep.push(id);
        }
        // A recurrent model's rows are useless without the state they were written beside: only a
        // block carrying a snapshot can seed it, and everything after that block must be prefilled.
        if cfg.has_recurrent_state() {
            let Some(at) = keep.iter().rposition(|id| self.index[id].snap) else {
                return Ok(0);
            };
            keep.truncate(at + 1);
            n = keep.iter().map(len).sum();
        }
        if n < MIN_PREFIX_TOKENS {
            return Ok(0);
        }
        // Whole pages a resident already holds are adopted in place; only the blocks past them
        // are read from the store.
        let adopt = self.resident_for(kv, prompt, &keep);
        let first = adopt.map_or(0, |(_, pages)| pages * PAGE_ROWS);
        let tail = adopt.map_or(0, |(_, pages)| pages * BLOCKS_PER_PAGE);
        // The last block of a chain carries the rows a prefill wrote past its tokens, so the ring
        // a restore rebuilds ends where the captured slot's did, not at the match.
        let claimed = n + keep.last().map_or(0, |id| self.index[id].tail_rows);
        // A ring holds only the rows it had when its block was captured, so a match that ends
        // below that floor would seed the window with rows from a conversation that is gone: the
        // answer is a miss, and the index can give it before a block is read.
        if let Some(ring) = ring {
            let want = claimed.saturating_sub(ring).max(first);
            if !self.seeds_window(&keep, want, ring) {
                tracing::debug!(
                    matched = n,
                    want,
                    ring,
                    "kv store: the match ends below the rows the ring kept"
                );
                return Ok(0);
            }
        }
        let mut rows = KvRows::default();
        let mut n = first;
        for id in &keep[tail..] {
            let len = self.index[id].tokens.len();
            let read = len + self.index[id].tail_rows;
            match self.store.get(*id, 0..read, &mut rows) {
                Ok(true) => n += len,
                // Adopted pages are a prefix on their own; the rest prefills.
                Ok(false) if adopt.is_some() => break,
                Ok(false) => return Ok(0),
                Err(e) => {
                    // A damaged extent is a cache miss, never a failed request.
                    tracing::warn!(id, error = %e, "kv store: dropping an unreadable block");
                    self.drop_entry(*id);
                    return Ok(0);
                }
            }
        }
        // What the store actually answered, rows past the match included.
        let written = first + rows.rows;
        // Every row attention will read must be there: a window layer keeps only the newest rows
        // it has, and a restore that cannot fill that window must re-prefill instead.
        for l in 0..cfg.n_layer {
            if cfg.is_recurrent_layer(l) {
                continue;
            }
            let need = kv
                .row_layout(be, cfg, l)
                .oldest_resident(written)
                .max(first)..written;
            let held = need.start - first..need.end - first;
            if !need.is_empty() && !rows.layers.get(l).is_some_and(|r| r.covers(held)) {
                tracing::debug!(layer = l, need = ?need, "kv store: the stored blocks miss the window");
                return Ok(0);
            }
        }
        if let (Some((i, pages)), Some(p)) = (adopt, kv.paged.as_mut()) {
            p.map.share_prefix(&self.resident[i].map, pages)?;
            p.stale = true;
            self.tick += 1;
            self.resident[i].tick = self.tick;
            // The tail's pages may be the ones another resident holds.
            self.spill(page_deficit(p, first, written));
        }
        if written > first {
            if let Err(e) = upload_prefix(be, cfg, kv, first, written, rows) {
                // The map holds another conversation's rows now: give the pages back rather than
                // leave the slot claiming a prefix it no longer has.
                kv.reset();
                return Err(e);
            }
            self.restores += 1;
            self.restored_tokens += (n - first) as u64;
        }
        if adopt.is_some() {
            self.resident_hits += 1;
            self.resident_tokens += first as u64;
            tracing::debug!(
                adopted = first,
                read = written - first,
                "kv store: resumed from resident pages"
            );
        }
        kv.written_end = written;
        kv.cached = prompt[..n].to_vec();
        tracing::debug!(
            tokens = n,
            written,
            adopted = first,
            read = written - first,
            elapsed_ms = started.elapsed().as_millis() as i64,
            "kv store: restore filled the window"
        );
        Ok(n)
    }

    /// Whether the chain holds the rows a window layer reads once `kv` claims `n` rows: the ring's
    /// window starts at `want`, and a block keeps nothing from below the floor its own capture
    /// left. The chain is captured front to back, so the block the window starts in carries the
    /// highest floor of the blocks the window touches; the layers' own answer is checked again
    /// once the rows are in hand.
    fn seeds_window(&self, keep: &[u64], want: usize, ring: usize) -> bool {
        let mut start = 0usize;
        for id in keep {
            let len = self.index[id].tokens.len();
            if start + len > want {
                return want >= self.index[id].captured_end.saturating_sub(ring);
            }
            start += len;
        }
        true
    }

    /// The resident holding the most whole pages of `keep`'s chain, and that page count. Only a
    /// paged slot on the same pool can adopt.
    fn resident_for(&self, kv: &SeamKv, prompt: &[u32], keep: &[u64]) -> Option<(usize, usize)> {
        let pool = kv.paged.as_ref()?.map.pool();
        self.resident
            .iter()
            .enumerate()
            .filter(|(_, r)| Arc::ptr_eq(r.map.pool(), pool))
            .map(|(i, r)| {
                let blocks = r.blocks.iter().zip(keep).take_while(|(a, b)| a == b);
                (i, (blocks.count() / BLOCKS_PER_PAGE).min(r.map.len()))
            })
            .filter(|&(i, pages)| {
                let rows = pages * PAGE_ROWS;
                pages > 0 && self.resident[i].tokens.get(..rows) == prompt.get(..rows)
            })
            .max_by_key(|&(_, pages)| pages)
    }

    /// Keep a parked slot's pages in the pool instead of copying them device to device: its map moves into a
    /// resident entry over the whole pages its tokens fill, and the slot is left with none.
    /// `false` when the slot cannot be retained — linear, a layer outside the pool (a window
    /// ring, a recurrent state, a compressed cache), or under one page of tokens — so the caller
    /// resets it as before.
    pub(crate) fn retain(&mut self, be: &dyn Backend, cfg: &Config, kv: &mut SeamKv) -> bool {
        let Some(held) = kv.paged.as_ref().map(|p| p.map.len()) else {
            return false;
        };
        // A page holds every pooled layer's rows; a layer outside the pool would come back empty.
        if super::retention_refusal(cfg).is_some() {
            return false;
        }
        let pages = (kv.cached.len().min(kv.max_ctx) / PAGE_ROWS).min(held);
        // Past the retention budget on its own, these pages would only evict themselves.
        if pages == 0 || self.resident_cap.is_some_and(|cap| pages > cap) {
            return false;
        }
        if self.k_fmt != kv.k_fmt || self.v_fmt != kv.v_fmt {
            self.clear();
            self.k_fmt = kv.k_fmt;
            self.v_fmt = kv.v_fmt;
        }
        // Demote before the pages can be freed: blocks the storage tier lacks are written down now,
        // so an eviction or spill later only drops the device copy.
        if let Err(e) = self.capture(be, cfg, kv, pages * PAGE_ROWS) {
            tracing::warn!(error = %e, "kv store: capturing retained pages failed");
        }
        let tokens = kv.cached[..pages * PAGE_ROWS].to_vec();
        let mut blocks = Vec::with_capacity(pages * BLOCKS_PER_PAGE);
        let mut id = 0u64;
        for block in tokens.chunks(BLOCK_TOKENS) {
            id = block_id(id, block);
            match self.index.get(&id) {
                Some(e) if e.tokens == block => {}
                // Colliding ids: the stored block keeps the id and these pages are not kept.
                Some(_) => return false,
                None => {
                    self.index.insert(
                        id,
                        Entry {
                            tokens: block.to_vec(),
                            bytes: 0,
                            snap: false,
                            // Pages only: this model has no layer outside the pool, so no ring
                            // can have recycled a row (`retention_refusal`).
                            captured_end: 0,
                            tail_rows: 0,
                            stored: false,
                        },
                    );
                }
            }
            blocks.push(id);
        }
        let mut map = kv.paged.as_mut().expect("checked above").take_map();
        map.truncate(pages);
        // A shorter resident on the same chain holds nothing this one does not.
        self.resident
            .retain(|r| !(r.blocks.len() <= blocks.len() && blocks.starts_with(&r.blocks)));
        self.tick += 1;
        self.resident.push(Resident {
            map,
            blocks,
            tokens,
            tick: self.tick,
        });
        let mut evicted = 0;
        while self
            .resident_cap
            .is_some_and(|cap| self.resident_pages() > cap)
            && self.evict_lru()
        {
            evicted += 1;
        }
        self.resident_spills += evicted;
        tracing::debug!(
            pages,
            residents = self.resident.len(),
            "kv store: kept a parked slot's pages"
        );
        true
    }

    /// Bound the pages residents hold together. Takes effect at the next [`retain`](Self::retain).
    pub(crate) fn set_resident_cap(&mut self, pages: Option<usize>) {
        self.resident_cap = pages;
    }

    /// Distinct physical pages the residents hold together; a page two residents share counts once.
    pub(crate) fn resident_pages(&self) -> usize {
        self.resident
            .iter()
            .flat_map(|r| r.map.physical())
            .collect::<std::collections::HashSet<u32>>()
            .len()
    }

    /// Drop the least recently used resident, forgetting the blocks only it held. `false` when
    /// there is none.
    fn evict_lru(&mut self) -> bool {
        let Some(i) = (0..self.resident.len()).min_by_key(|&i| self.resident[i].tick) else {
            return false;
        };
        let gone = self.resident.swap_remove(i);
        for id in &gone.blocks {
            let only_here = self.index.get(id).is_some_and(|e| !e.stored);
            if only_here && !self.resident_covers(*id) {
                self.index.remove(id);
            }
        }
        true
    }

    /// Give residents' pages back to the pool, least recently used first, until `pages` more are
    /// free or none is left. A block only a resident held is forgotten with it. Returns how many
    /// residents went.
    pub(crate) fn spill(&mut self, pages: usize) -> usize {
        let Some(pool) = self.resident.first().map(|r| Arc::clone(r.map.pool())) else {
            return 0;
        };
        let want = pool.free_pages() + pages;
        let mut spilled = 0;
        while pool.free_pages() < want && self.evict_lru() {
            spilled += 1;
        }
        self.resident_spills += spilled as u64;
        if spilled > 0 {
            tracing::debug!(
                spilled,
                free = pool.free_pages(),
                "kv store: spilled resident pages"
            );
        }
        spilled
    }

    /// Spill residents until `kv` can hold `rows` rows: the pages its run still has to allocate
    /// for rows past what it already cached, less the pages the pool has free. Returns how many
    /// residents went.
    pub(crate) fn make_room(&mut self, kv: &SeamKv, rows: usize) -> usize {
        let Some(p) = kv.paged.as_ref() else {
            return 0;
        };
        if self.resident.is_empty() {
            return 0;
        }
        self.spill(page_deficit(p, kv.cached.len(), rows.min(kv.max_ctx)))
    }

    /// Capture `kv`'s first `upto` rows as reusable blocks. Returns the token count kept.
    ///
    /// Blocks already stored are skipped, so a conversation that extends its own prefix keeps only
    /// the new suffix. A recurrent layer has no per-position rows: its state rides along as a
    /// snapshot on the block that ends where the state was captured, and a restore needs one.
    pub(crate) fn capture(
        &mut self,
        be: &dyn Backend,
        cfg: &Config,
        kv: &SeamKv,
        upto: usize,
    ) -> Result<usize> {
        if !self.enabled() {
            return Ok(0);
        }
        let p = upto.min(kv.cached.len()).min(kv.max_ctx);
        tracing::debug!(
            upto,
            cached = kv.cached.len(),
            p,
            snaps = kv.recurrent_snaps.len(),
            "kv store: capture plan"
        );
        if p < MIN_PREFIX_TOKENS {
            return Ok(0);
        }
        if self.k_fmt != kv.k_fmt || self.v_fmt != kv.v_fmt {
            self.clear();
            self.k_fmt = kv.k_fmt;
            self.v_fmt = kv.v_fmt;
        }
        if self.formats_saved != Some((self.k_fmt, self.v_fmt)) {
            if let Some(blob) = encode_formats(self.k_fmt, self.v_fmt) {
                self.store.set_meta(FORMATS_META_ID, &blob)?;
                self.formats_saved = Some((self.k_fmt, self.v_fmt));
            }
        }
        let tokens = &kv.cached[..p];
        let mut id = 0u64;
        let mut start = 0usize;
        let mut last = 0usize;
        let mut missing: Vec<(usize, usize, u64)> = Vec::new();
        while start < p {
            let len = BLOCK_TOKENS.min(p - start);
            id = block_id(id, &tokens[start..start + len]);
            // Keep the chain complete from token 0: a block whose ring rows were recycled is
            // still stored (with its tokens and any full-attention rows), so `matched` can walk
            // across it to the newest snapshot.
            if !self.find(id, &tokens[start..start + len]) {
                missing.push((start, len, id));
            }
            last = start;
            start += len;
        }
        // The slot's write position, not `p`: a prefill writes whole chunks, so the rows between
        // `p` and it belong to positions the conversation never had and sit in the ring slots a
        // decode reads. Capturing only `p` would leave every ring restore a window short, and
        // carrying them costs one chunk of rows on the chain's last block.
        let written = kv.written_end.max(kv.cached.len()).min(kv.max_ctx);
        let tail = if p == kv.cached.len() {
            written.saturating_sub(p)
        } else {
            0
        };
        if missing.is_empty() && tail == 0 {
            self.attach_snapshots(&kv.recurrent_snaps, &kv.cached, p, None)?;
            return Ok(0);
        }
        // One download per layer from the first new block; blocks already stored in between are
        // read and dropped, and rows a ring recycled come back absent.
        let from = missing.first().map_or(last, |m| m.0);
        let end = p + tail;
        let started = std::time::Instant::now();
        tracing::debug!(
            from,
            rows = end - from,
            blocks = missing.len(),
            tail,
            "kv store: capture starts"
        );
        let mut all = KvRows::default();
        DeviceKv::new(SLOT, be, cfg, kv).get(SLOT, from..end, &mut all)?;
        for (start, len, id) in &missing {
            // The chain's last block is written below, with the rows past its tokens.
            if tail > 0 && *start == last {
                continue;
            }
            let mut rows = KvRows::default();
            rows.append(&all, start - from..start - from + len)?;
            rows.snap = None;
            let block = tokens[*start..*start + *len].to_vec();
            self.insert(*id, block, rows, written)?;
        }
        // The chain's last block carries the rows past its tokens, so a restore can rebuild the
        // ring whole. Stored even when the block itself was already there: it gains the tail.
        if tail > 0 {
            let mut rows = KvRows::default();
            rows.append(&all, last - from..end - from)?;
            rows.snap = None;
            self.insert(id, tokens[last..].to_vec(), rows, written)?;
            tracing::debug!(at = last, tail, "kv store: kept the ring tail");
        }
        self.attach_snapshots(&kv.recurrent_snaps, &kv.cached, p, all.snap.take())?;
        self.captures += 1;
        tracing::info!(
            rows = p,
            blocks = missing.len(),
            bytes = all.bytes(),
            elapsed_ms = started.elapsed().as_millis() as i64,
            "kv store: saved a prefix"
        );
        Ok(p)
    }

    /// Attach the slot's recurrent-state snapshots to the blocks that end at their positions.
    /// Only snapshots whose whole chain is present can ever restore, and a block's state is the
    /// same whichever turn wrote it, so an already-attached snapshot is kept. `at_p` is a copy of
    /// the snapshot at `p` already taken, used instead of cloning it again.
    fn attach_snapshots(
        &mut self,
        snaps: &[RecurrentSnap],
        tokens: &[u32],
        p: usize,
        mut at_p: Option<Arc<RecurrentSnap>>,
    ) -> Result<()> {
        for snap in snaps {
            if snap.pos == 0 || snap.pos > p {
                continue;
            }
            let Some(id) = self.block_at(tokens, snap.pos) else {
                continue;
            };
            if !self.index[&id].snap {
                let shared = match at_p.take() {
                    Some(s) if s.pos == snap.pos => s,
                    other => {
                        at_p = other;
                        Arc::new(snap.clone())
                    }
                };
                self.attach(id, shared)?;
                tracing::debug!(pos = snap.pos, "kv store: attached a recurrent snapshot");
            }
        }
        Ok(())
    }

    /// The stored block ending at token `pos`, when the chain covers it exactly.
    fn block_at(&self, tokens: &[u32], pos: usize) -> Option<u64> {
        if pos == 0 || !pos.is_multiple_of(BLOCK_TOKENS) || pos > tokens.len() {
            return None;
        }
        let mut id = 0u64;
        let mut start = 0usize;
        while start < pos {
            let len = BLOCK_TOKENS.min(pos - start);
            id = block_id(id, &tokens[start..start + len]);
            start += len;
        }
        self.find(id, &tokens[pos - BLOCK_TOKENS..pos])
            .then_some(id)
    }
}

/// Strip credentials from a URL before it reaches a log line.
pub(crate) fn redact(url: &str) -> String {
    match url.split_once("://") {
        Some((scheme, rest)) => match rest.rsplit_once('@') {
            Some((_, host)) => format!("{scheme}://{host}"),
            None => url.to_string(),
        },
        None => url.to_string(),
    }
}

/// The store `[[kv.block]]` declares: one backend per entry, fastest first, folded so an eviction
/// from one entry demotes into the next and a read promotes back up. `None` when the cache is off.
/// A block store that cannot be opened costs only that store: log and keep the rest. A malformed
/// section is an error.
pub(crate) fn prefix_store_for(
    kv: &crate::EngineConfig,
    key: u64,
) -> anyhow::Result<Option<Box<dyn KvStore>>> {
    let blocks = kv.kv.layout().map_err(|e| anyhow!(e))?.blocks;
    if blocks.is_empty() {
        tracing::debug!("kv store: no [[kv.block]] entries; the prefix cache is off");
    }
    let started = std::time::Instant::now();
    let mut chain: Option<Box<dyn KvStore>> = None;
    for (i, block) in blocks.iter().enumerate().rev() {
        let opened = match open_block(block, key) {
            Ok(opened) => opened,
            Err(e) => {
                tracing::warn!(block = %block.describe(), error = %e, "kv store: dropping a block store");
                continue;
            }
        };
        tracing::info!(block = %block.describe(), "kv store: block store {i} of {}", blocks.len());
        chain = match chain {
            Some(slow) => match opened {
                Opened::Budgeted(fast) => Some(Box::new(Tiered::new(fast, slow))),
                // Only a redis store opens this way, and only when it sits above another store.
                // `Config::load` refuses that list; a caller that skipped the check gets the same
                // answer here rather than a chain the placement does not name.
                Opened::Plain(_) => anyhow::bail!(
                    "kv store: block store {i} ({}) cannot sit above another store, because it does \
                     not evict; declare the bounded store first",
                    block.describe()
                ),
            },
            None => Some(match opened {
                Opened::Budgeted(store) => Box::new(Bounded::new(store)),
                Opened::Plain(store) => store,
            }),
        };
    }
    if chain.is_some() {
        tracing::info!(
            store_entries = blocks.len(),
            elapsed_ms = started.elapsed().as_millis() as i64,
            "kv store: opened the block chain"
        );
    }
    Ok(chain)
}

/// A block store that can demote (it has a budget) or one that cannot (the server owns its
/// eviction).
enum Opened {
    Budgeted(Box<dyn BudgetedStore>),
    Plain(Box<dyn KvStore>),
}

fn open_block(block: &infr_core::config::KvBlock, key: u64) -> anyhow::Result<Opened> {
    let Some(backend) = block.backend else {
        return Err(anyhow!("`backend` is required (redb or redis)"));
    };
    match backend {
        KvBackend::Redb => {
            if block.url.is_some() {
                return Err(anyhow!(
                    "a redb block store keeps its blocks in `path`, and `url` belongs to a redis one"
                ));
            }
            let size = match block.size {
                None => infr_core::config::KV_REDB_DEFAULT_BYTES,
                Some(infr_core::SizeSpec::Percent(_)) => {
                    return Err(anyhow!(
                        "a block store `size` is bytes, not a share of something"
                    ))
                }
                Some(infr_core::SizeSpec::Bytes(0)) => {
                    return Err(anyhow!("a block store `size` has to be more than zero"))
                }
                Some(infr_core::SizeSpec::Bytes(bytes)) => bytes,
            };
            let store = match &block.path {
                Some(path) => RedbKv::open_file(path, key, size as usize)?,
                None => RedbKv::open_memory(key, size as usize)?,
            };
            Ok(Opened::Budgeted(Box::new(store)))
        }
        KvBackend::Redis => {
            if block.path.is_some() {
                return Err(anyhow!(
                    "a redis block store is named by `url`, and `path` belongs to a redb one"
                ));
            }
            if block.size.is_some() {
                tracing::warn!(
                    block = %block.describe(),
                    "kv store: a redis block store is budgeted by the server, so `size` is ignored"
                );
            }
            let url = block
                .url
                .as_deref()
                .ok_or_else(|| anyhow!("a redis block store needs a `url`"))?;
            RedisKv::connect(url, key)
                .map(|store| Opened::Plain(Box::new(store)))
                .map_err(|e| anyhow!("{}: {e}", redact(url)))
        }
        KvBackend::Vram | KvBackend::Host => Err(anyhow!(
            "{backend} memory holds live rows, not blocks; declare it under `[[kv.window]]`"
        )),
    }
}

/// The device slot's extent id inside [`DeviceKv`] while the cache reads or writes it.
const SLOT: u64 = 0;

/// Pages `p` still has to allocate to hold rows `from..rows` that the pool does not have free.
/// A page it shares counts once, since the first write splits it.
fn page_deficit(p: &PagedSlot, from: usize, rows: usize) -> usize {
    let pool = p.map.pool();
    let rows = rows.min(pool.slot_rows());
    let first = from.min(rows) / PAGE_ROWS;
    let need = (first..rows.div_ceil(PAGE_ROWS))
        .filter(|&j| !p.map.is_private(j))
        .count();
    need.saturating_sub(pool.free_pages())
}

/// Write restored rows `first..n` into `kv`, splitting any page they share first.
fn upload_prefix(
    be: &dyn Backend,
    cfg: &Config,
    kv: &mut SeamKv,
    first: usize,
    n: usize,
    rows: KvRows,
) -> Result<()> {
    if let Some(p) = kv.paged.as_mut() {
        p.make_private(be, first, n)?;
    }
    DeviceKv::new(SLOT, be, cfg, kv).put(SLOT, first, rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::seam::kv_tier::live_window_id;
    use crate::seam::kv_tier::{decode_rows, encode_rows, BudgetedStore, LayerRows};
    use crate::seam::rows::{read_rows, write_rows};
    use infr_core::MetaValue;
    use std::path::Path;

    type Cache = BlockCache<RedbKv>;

    /// A cache over redb's in-memory backend, unbounded.
    fn cache() -> Cache {
        Cache::new(RedbKv::open_memory(0, 1 << 20).unwrap(), true)
    }

    /// The first `n` rows of extent `id`, read back through the store's own `get`.
    fn held<S: KvStore>(store: &mut S, id: u64, n: usize) -> KvRows {
        let mut out = KvRows::default();
        assert!(store.get(id, 0..n, &mut out).unwrap(), "extent {id:x}");
        out
    }

    fn tokens(seed: u32, n: usize) -> Vec<u32> {
        (0..n as u32).map(|i| seed * 1000 + i).collect()
    }

    /// Index the chain for `tokens` as if it had just been captured, each block counted as
    /// `bytes`. Returns the block ids.
    fn seed(s: &mut Cache, tokens: &[u32], bytes: usize) -> Vec<u64> {
        let mut id = 0u64;
        let mut n = 0usize;
        let mut ids = Vec::new();
        while n < tokens.len() {
            let len = BLOCK_TOKENS.min(tokens.len() - n);
            let block = &tokens[n..n + len];
            id = block_id(id, block);
            let rows = KvRows {
                rows: len,
                ..KvRows::default()
            };
            s.insert(id, block.to_vec(), rows, tokens.len()).unwrap();
            s.index.get_mut(&id).unwrap().bytes = bytes;
            s.write_meta(id).unwrap();
            ids.push(id);
            n += len;
        }
        ids
    }

    fn entry<'a>(s: &'a Cache, tokens: &[u32]) -> &'a Entry {
        s.index
            .values()
            .find(|e| e.tokens == tokens)
            .expect("a block with these tokens")
    }

    #[test]
    fn matched_walks_the_chain_and_stops_at_a_gap() {
        let a = tokens(1, 300);
        let mut s = cache();
        seed(&mut s, &a, 1);
        assert_eq!(s.matched(&a).0, 300);
        let mut extended = a.clone();
        extended.extend([7, 8, 9]);
        // The short tail block matches, and the prompt continues past it: prefill resumes at 300.
        assert_eq!(s.matched(&extended).0, 300);
        let mut diverged = a.clone();
        diverged[150] = 99;
        assert_eq!(s.matched(&diverged).0, BLOCK_TOKENS);
    }

    #[test]
    fn a_gone_extent_forgets_its_entry_and_stops_the_walk() {
        let a = tokens(1, 300);
        let mut s = cache();
        let ids = seed(&mut s, &a, 1);
        s.store.remove(ids[1]).unwrap();
        assert_eq!(s.matched(&a).0, BLOCK_TOKENS);
        assert!(!s.index.contains_key(&ids[1]));
    }

    #[test]
    fn shared_blocks_are_stored_once() {
        let a = tokens(1, 300);
        let mut b = a[..256].to_vec();
        b.extend(tokens(2, 200));
        let mut s = cache();
        seed(&mut s, &a, 1);
        assert_eq!(s.index.len(), 3);
        // The second prompt shares two blocks and adds two of its own.
        assert_eq!(s.matched(&b).0, 256);
        seed(&mut s, &b[256..], 1);
        assert_eq!(s.index.len(), 5);
        assert_eq!(entry(&s, &b[384..]).tokens.len(), 72);
    }

    #[test]
    fn block_at_names_only_a_complete_chain_position() {
        let a = tokens(1, 300);
        let mut s = cache();
        seed(&mut s, &a, 1);
        assert!(s.block_at(&a, 0).is_none());
        assert!(s.block_at(&a, 128).is_some());
        assert!(s.block_at(&a, 256).is_some());
        // The short tail block only answers for its own end.
        assert!(s.block_at(&a, 300).is_none());
        // A different token at the position breaks the chain hash.
        let mut b = a.clone();
        b[128] ^= 1;
        assert!(s.block_at(&b, 256).is_none());
    }

    fn snap(pos: usize) -> RecurrentSnap {
        RecurrentSnap {
            pos,
            k: vec![(0, vec![7u8; 64])],
            v: vec![(0, vec![9u8; 32])],
            bytes: 96,
        }
    }

    #[test]
    fn a_snapshot_rides_the_block_that_ends_at_it() {
        let a = tokens(1, 512);
        let mut s = cache();
        seed(&mut s, &a, 1);
        s.attach_snapshots(&[snap(512)], &a, 512, None).unwrap();
        let id = s.block_at(&a, 512).expect("block at 512");
        assert_eq!(s.index[&id].bytes, 96);
        assert!(s.index[&id].snap);
        let snap = held(&mut s.store, id, BLOCK_TOKENS).snap;
        assert_eq!(snap.expect("the snapshot in the block extent").pos, 512);
        // The stored metadata names the snapshot, so a reload rebuilds the index.
        let meta = decode_meta(&s.store.meta(id).unwrap().unwrap()).unwrap();
        assert!(meta.snap);
        assert_eq!(meta.bytes, 96);
    }

    #[test]
    fn formats_load_from_the_store() {
        let mut store = RedbKv::open_memory(0, 1 << 20).unwrap();
        let blob = encode_formats(DType::Q8_0, DType::F16).unwrap();
        store.set_meta(FORMATS_META_ID, &blob).unwrap();
        assert_eq!(decode_formats(&blob), Some((DType::Q8_0, DType::F16)));
        let cache = BlockCache::new(store, true);
        assert_eq!((cache.k_fmt, cache.v_fmt), (DType::Q8_0, DType::F16));
    }

    /// The chain id must not move with the toolchain: it is the key of every block in a lower
    /// tier, so a hash change would silently turn every stored prefix into a miss.
    #[test]
    fn block_ids_are_stable_across_releases() {
        assert_eq!(block_id(0, &[1, 2, 3]), 0x973d_5966_9a25_a835);
    }

    #[test]
    #[ignore = "needs a throwaway Redis/Valkey in INFR_TEST_REDIS_URL"]
    fn a_redis_store_round_trips_extents_and_metas() {
        let url = std::env::var("INFR_TEST_REDIS_URL").expect("set INFR_TEST_REDIS_URL");
        let key = 0x1234_5678_9abc_def0 ^ u64::from(std::process::id());
        let mut store = RedisKv::connect(&url, key).expect("connect");
        for id in store.extents().expect("list") {
            store.remove(id).expect("clear");
        }
        let a = KvRows::whole(3, vec![vec![1; 6]], vec![vec![4; 3]]);
        let mut b = KvRows::whole(6, vec![vec![6; 12]], vec![vec![8; 6]]);
        b.snap = Some(Arc::new(RecurrentSnap {
            pos: 6,
            k: vec![(0, vec![7; 8])],
            v: vec![(1, vec![9; 4])],
            bytes: 12,
        }));
        store.put(11, 0, a.clone()).unwrap();
        store.put(22, 0, b.clone()).unwrap();
        store.set_meta(11, b"three").unwrap();
        store.set_meta(22, b"six").unwrap();
        assert_eq!(store.extents().unwrap(), vec![11, 22]);
        assert_eq!(store.meta(11).unwrap().as_deref(), Some(&b"three"[..]));

        let mut got = KvRows::default();
        assert!(store.get(22, 0..6, &mut got).unwrap());
        assert_eq!(got.layers, b.layers);
        let snap = got.snap.expect("the snapshot");
        assert_eq!((snap.pos, snap.k[0].1.len()), (6, 8));

        store.remove(11).unwrap();
        assert_eq!(store.extents().unwrap(), vec![22]);
        assert!(!store.contains(11));
        let mut gone = KvRows::default();
        assert!(!store.get(11, 0..3, &mut gone).unwrap());
        store.remove(22).unwrap();
        assert!(store.extents().unwrap().is_empty());
    }

    #[test]
    fn the_rows_codec_keeps_partial_layers_and_the_snapshot() {
        let mut split = KvRows::whole(3, vec![vec![1; 6]], vec![vec![2; 3]]);
        split.layers.push(LayerRows {
            k: vec![3; 4],
            v: vec![4; 2],
            runs: vec![0..1, 2..3],
        });
        split.snap = Some(Arc::new(RecurrentSnap {
            pos: 3,
            k: vec![(1, vec![5; 3])],
            v: vec![(2, vec![6; 2])],
            bytes: 5,
        }));
        let blob = encode_rows(0, &split);
        let (first, got) = decode_rows(&blob).unwrap();
        assert_eq!(first, 0);
        assert_eq!(got.rows, 3);
        assert_eq!(got.layers[1].runs, vec![0..1, 2..3]);
        assert_eq!(got.layers[1].k, split.layers[1].k);
        let snap = got.snap.expect("snapshot");
        assert_eq!(
            (snap.pos, snap.k.clone(), snap.bytes),
            (3, vec![(1, vec![5; 3])], 5)
        );
    }

    fn temp_dir() -> tempfile::TempDir {
        tempfile::tempdir().expect("a temporary directory")
    }

    /// Three extents, each in its own `Durability::None` commit, then one flush on drop: the next
    /// open must see all three.
    #[test]
    fn three_extents_in_separate_commits_survive_a_reopen() {
        let dir = temp_dir();
        let path = dir.path().join("kv.redb");
        {
            let mut d = RedbKv::open_file(&path, 1, 1 << 20).unwrap();
            for id in 1..=3u64 {
                d.put(
                    id,
                    0,
                    KvRows::whole(1, vec![vec![id as u8; 4]], vec![vec![0; 2]]),
                )
                .unwrap();
                d.set_meta(id, b"m").unwrap();
            }
        }
        let mut d = RedbKv::open_file(&path, 1, 1 << 20).unwrap();
        let mut ids = d.extents().unwrap();
        ids.sort_unstable();
        assert_eq!(
            ids,
            vec![1, 2, 3],
            "every commit is in the file after the flush"
        );
    }

    #[test]
    fn a_disk_store_round_trips_and_survives_a_reopen() {
        let dir = temp_dir();
        let path = dir.path().join("kv.redb");
        let key = 0x55u64;
        {
            let mut d = RedbKv::open_file(&path, key, 1 << 20).unwrap();
            let a = KvRows::whole(2, vec![vec![1; 8]], vec![vec![2; 4]]);
            d.put(1, 0, a.clone()).unwrap();
            d.set_meta(1, b"one").unwrap();
            d.put(2, 0, KvRows::whole(3, vec![vec![3; 12]], vec![vec![4; 6]]))
                .unwrap();
            d.set_meta(2, b"two").unwrap();
            assert!(d.contains(1));
            let mut out = KvRows::default();
            assert!(d.get(1, 0..2, &mut out).unwrap());
            assert_eq!(out.layers, a.layers);
            assert_eq!(d.meta(1).unwrap().as_deref(), Some(&b"one"[..]));
            let mut ids = d.extents().unwrap();
            ids.sort_unstable();
            assert_eq!(ids, vec![1, 2]);
            d.remove(2).unwrap();
            assert!(!d.contains(2));
        }
        {
            let mut d = RedbKv::open_file(&path, key, 1 << 20).unwrap();
            assert!(d.contains(1));
            assert_eq!(d.meta(1).unwrap().as_deref(), Some(&b"one"[..]));
            let mut out = KvRows::default();
            assert!(d.get(1, 0..2, &mut out).unwrap());
            assert_eq!(out.layers[0].k, vec![1; 8]);
            assert_eq!(d.extents().unwrap(), vec![1]);
        }
        // Another model's key sees none of it.
        let mut other = RedbKv::open_file(&path, key + 1, 1 << 20).unwrap();
        assert!(other.extents().unwrap().is_empty());
    }

    #[test]
    fn a_journal_file_is_not_mistaken_for_a_database() {
        let dir = temp_dir();
        let path = dir.path().join("kv.journal");
        std::fs::write(&path, b"INFRKV02 not a redb database").unwrap();
        assert!(RedbKv::open_file(&path, 1, 1 << 20).is_err());
    }

    #[test]
    fn a_disk_store_takes_its_lru_in_order() {
        let dir = temp_dir();
        let path = dir.path().join("kv.redb");
        let mut d = RedbKv::open_file(&path, 1, 1 << 20).unwrap();
        d.put(1, 0, KvRows::whole(1, vec![vec![1]], vec![vec![2]]))
            .unwrap();
        d.put(2, 0, KvRows::whole(1, vec![vec![3]], vec![vec![4]]))
            .unwrap();
        let mut out = KvRows::default();
        d.get(1, 0..1, &mut out).unwrap();
        let taken = d.take_lru().expect("an extent");
        assert_eq!((taken.id, taken.first, taken.rows.rows), (2, 0, 1));
        assert!(!d.contains(2));
        assert!(d.contains(1));
    }

    #[test]
    fn tiered_demotes_on_overflow_and_promotes_on_read() {
        let mut t = Tiered::new(
            RedbKv::open_memory(0, 8).unwrap(),
            RedbKv::open_memory(1, 0).unwrap(),
        );
        let a = KvRows::whole(1, vec![vec![1; 4]], vec![vec![2; 2]]);
        let b = KvRows::whole(1, vec![vec![3; 4]], vec![vec![4; 2]]);
        t.put(1, 0, a.clone()).unwrap();
        t.put(2, 0, b.clone()).unwrap();
        assert!(!t.fast().contains(1), "the older extent left RAM");
        assert!(t.slow().contains(1), "and landed in the slow tier");
        assert!(t.fast().contains(2));
        assert_eq!(held(t.fast_mut(), 2, 1).layers, b.layers);
        assert_eq!(held(t.slow_mut(), 1, 1).layers, a.layers);

        let mut got = KvRows::default();
        assert!(t.get(1, 0..1, &mut got).unwrap());
        assert_eq!(got.layers, a.layers);
        assert!(t.fast().contains(1), "a read promotes the extent");
        assert!(t.slow().contains(1), "the slow copy stays");
        assert_eq!(held(t.fast_mut(), 1, 1).layers, a.layers);
        assert_eq!(held(t.slow_mut(), 1, 1).layers, a.layers);
    }

    #[test]
    fn tiered_keeps_the_only_extent_even_over_budget() {
        let mut t = Tiered::new(
            RedbKv::open_memory(0, 4).unwrap(),
            RedbKv::open_memory(1, 0).unwrap(),
        );
        let a = KvRows::whole(1, vec![vec![1; 4]], vec![vec![2; 2]]);
        t.put(1, 0, a.clone()).unwrap();
        assert!(t.fast().contains(1));
        assert!(!t.slow().contains(1));
    }

    /// A promotion must not leave the fast tier over budget: the read that just happened stays,
    /// and whatever became least recently used goes down.
    #[test]
    fn a_promotion_settles_the_fast_tier() {
        let mut t = Tiered::new(
            RedbKv::open_memory(0, 8).unwrap(),
            RedbKv::open_memory(1, 0).unwrap(),
        );
        t.put(1, 0, KvRows::whole(1, vec![vec![1; 4]], vec![vec![2; 2]]))
            .unwrap();
        t.put(2, 0, KvRows::whole(1, vec![vec![3; 4]], vec![vec![4; 2]]))
            .unwrap();
        assert!(t.slow().contains(1) && t.fast().contains(2));

        let mut got = KvRows::default();
        assert!(t.get(1, 0..1, &mut got).unwrap());
        assert!(t.fast().contains(1), "the read stays in RAM");
        assert!(!t.fast().contains(2), "the other block went down");
        assert!(t.slow().contains(2));
        assert!(t.fast().used() <= t.fast().capacity());
    }

    /// The index entry travels with the rows: a promoted block carries the meta that names its
    /// tokens up with it, so a start that loads the fast tier alone still finds the block.
    #[test]
    fn a_promotion_carries_the_index_entry_up() {
        let mut t = Tiered::new(
            RedbKv::open_memory(0, 8).unwrap(),
            RedbKv::open_memory(1, 0).unwrap(),
        );
        let rows = KvRows::whole(1, vec![vec![1; 4]], vec![vec![2; 2]]);
        t.put(1, 0, rows).unwrap();
        t.fast_mut().set_meta(1, b"entry").unwrap();
        t.slow_mut().set_meta(1, b"entry").unwrap();
        t.put(2, 0, KvRows::whole(1, vec![vec![3; 4]], vec![vec![4; 2]]))
            .unwrap();
        assert!(!t.fast().contains(1), "1 was demoted by the second write");

        let mut got = KvRows::default();
        assert!(t.get(1, 0..1, &mut got).unwrap());
        assert_eq!(
            t.fast_mut().meta(1).unwrap().as_deref(),
            Some(&b"entry"[..])
        );
    }

    /// A redb block store gets 1 GiB when its entry names no size, which is what
    /// `--set kv.block=redb` builds; a field that belongs to the other backend is refused instead
    /// of ignored.
    #[test]
    fn a_block_store_is_checked_against_its_backend() {
        use infr_core::SizeSpec;
        let block = |backend: KvBackend| infr_core::config::KvBlock {
            backend: Some(backend),
            ..Default::default()
        };
        let Ok(Opened::Budgeted(redb)) = open_block(&block(KvBackend::Redb), 7) else {
            panic!("a redb block store with no size opens")
        };
        assert_eq!(
            redb.capacity(),
            infr_core::config::KV_REDB_DEFAULT_BYTES as usize
        );

        let wrong_url = infr_core::config::KvBlock {
            url: Some("redis://127.0.0.1:1/0".into()),
            ..block(KvBackend::Redb)
        };
        assert!(open_block(&wrong_url, 7).is_err(), "redb has no url");

        let wrong_path = infr_core::config::KvBlock {
            path: Some(std::path::PathBuf::from("/tmp/kv.redb")),
            ..block(KvBackend::Redis)
        };
        assert!(open_block(&wrong_path, 7).is_err(), "redis has no path");

        for size in [SizeSpec::Bytes(0), SizeSpec::Percent(0.5)] {
            let bad = infr_core::config::KvBlock {
                size: Some(size),
                ..block(KvBackend::Redb)
            };
            assert!(open_block(&bad, 7).is_err(), "{size:?} is not a budget");
        }
    }

    fn engine_with(blocks: Vec<infr_core::config::KvBlock>) -> crate::EngineConfig {
        let mut ec = crate::EngineConfig::default();
        ec.kv.block = blocks;
        ec
    }

    fn block_of(backend: KvBackend, size: Option<u64>) -> infr_core::config::KvBlock {
        infr_core::config::KvBlock {
            backend: Some(backend),
            size: size.map(infr_core::SizeSpec::Bytes),
            ..Default::default()
        }
    }

    fn entry_of(backend: KvBackend, size: Option<u64>) -> infr_core::config::WindowEntry {
        infr_core::config::WindowEntry {
            backend: Some(backend),
            size: size.map(infr_core::SizeSpec::Bytes),
        }
    }

    /// Windows hold live rows, not blocks: a config of only windows keeps the prefix cache off,
    /// and the chain is built from `[[kv.block]]` alone.
    #[test]
    fn windows_are_not_stores() {
        let redb = block_of(KvBackend::Redb, Some(1 << 20));
        for windows in [
            vec![entry_of(KvBackend::Vram, Some(1 << 20))],
            vec![entry_of(KvBackend::Host, Some(1 << 20))],
            vec![
                entry_of(KvBackend::Vram, Some(1 << 20)),
                entry_of(KvBackend::Host, Some(1 << 20)),
            ],
        ] {
            let mut ec = engine_with(Vec::new());
            ec.kv.window = windows.clone();
            assert!(prefix_store_for(&ec, 7).unwrap().is_none(), "{windows:?}");
            ec.kv.block = vec![redb.clone()];
            assert!(prefix_store_for(&ec, 7).unwrap().is_some(), "{windows:?}");
        }
        assert!(prefix_store_for(&engine_with(vec![redb]), 7)
            .unwrap()
            .is_some());
        assert!(prefix_store_for(&engine_with(Vec::new()), 7)
            .unwrap()
            .is_none());
    }

    /// A window backend in the block list, or a malformed block, is an error rather than a
    /// dropped store.
    #[test]
    fn a_misplaced_or_malformed_block_is_an_error() {
        for backend in [KvBackend::Vram, KvBackend::Host] {
            let bad = engine_with(vec![block_of(backend, Some(1 << 20))]);
            let Err(err) = prefix_store_for(&bad, 7) else {
                panic!("{backend} is a window, not a block store")
            };
            assert!(
                err.to_string().contains("kv.block[0]")
                    && err.to_string().contains("[[kv.window]]"),
                "{err}"
            );
            assert!(open_block(&block_of(backend, Some(1)), 7).is_err());
        }
        let zero = engine_with(vec![block_of(KvBackend::Redb, Some(0))]);
        assert!(prefix_store_for(&zero, 7).is_err());
        let redis_first = engine_with(vec![
            infr_core::config::KvBlock {
                url: Some("redis://127.0.0.1:1/0".into()),
                ..block_of(KvBackend::Redis, None)
            },
            block_of(KvBackend::Redb, Some(1 << 20)),
        ]);
        let Err(err) = prefix_store_for(&redis_first, 7) else {
            panic!("a redis block store above another store must be refused")
        };
        assert!(err.to_string().contains("kv.block[0] (redis)"), "{err}");
    }

    /// A block rewritten while an older copy sits below it must not leave that copy behind: the
    /// next start would load the stale rows, snapshot flag and all.
    #[test]
    fn a_rewritten_extent_drops_the_stale_copy_below_it() {
        let mut t = Tiered::new(
            RedbKv::open_memory(0, 8).unwrap(),
            RedbKv::open_memory(1, 0).unwrap(),
        );
        t.put(1, 0, KvRows::whole(1, vec![vec![1; 4]], vec![vec![2; 2]]))
            .unwrap();
        t.put(2, 0, KvRows::whole(1, vec![vec![3; 4]], vec![vec![4; 2]]))
            .unwrap();
        assert!(t.slow().contains(1));
        t.set_meta(1, b"old").unwrap();

        let newer = KvRows::whole(1, vec![vec![9; 4]], vec![vec![9; 2]]);
        t.put(1, 0, newer.clone()).unwrap();
        assert!(!t.slow().contains(1), "the stale copy is gone");
        assert!(t.fast().contains(1));
        let mut got = KvRows::default();
        assert!(t.get(1, 0..1, &mut got).unwrap());
        assert_eq!(got.layers, newer.layers);
    }

    /// A budgeted store with nothing below it drops its own LRU instead of growing past the cap.
    #[test]
    fn a_bounded_store_drops_its_own_lru() {
        let mut b = Bounded::new(RedbKv::open_memory(0, 8).unwrap());
        b.put(1, 0, KvRows::whole(1, vec![vec![1; 4]], vec![vec![2; 2]]))
            .unwrap();
        b.put(2, 0, KvRows::whole(1, vec![vec![3; 4]], vec![vec![4; 2]]))
            .unwrap();
        assert!(!b.contains(1), "the older extent was dropped");
        assert!(b.contains(2));
    }

    const ROW: usize = 32;

    /// Two attention layers of 32-element f16 rows; with `window`, layer 0 is a sliding window.
    fn slot_cfg(window: usize) -> Config {
        Config {
            n_layer: 2,
            n_head: 4,
            n_kv: 2,
            n_embd: 64,
            head_dim: 16,
            rope_dim: 16,
            head_dim_swa: 16,
            n_kv_swa: 2,
            swa_window: window,
            swa_pattern: if window > 0 { 2 } else { 0 },
            ..Default::default()
        }
    }

    /// The bytes of logical row `r` of layer `l`'s side `side` in the test slots.
    fn row_data(l: usize, side: u16, r: usize) -> Vec<u8> {
        let v = (r as u16) ^ ((l as u16) << 12) ^ (side << 14);
        (0..ROW).flat_map(|_| v.to_le_bytes()).collect()
    }

    /// A slot holding `n` tokens, every row written through its own layout.
    fn filled_slot(be: &dyn Backend, cfg: &Config, ring: bool, n: usize) -> SeamKv {
        filled_slot_to(be, cfg, ring, n, n)
    }

    /// A slot holding `n` tokens whose buffers carry rows through `written`: a prefill writes whole
    /// chunks, so the rows past the tokens are real rows in the ring at positions the conversation
    /// never had.
    fn filled_slot_to(
        be: &dyn Backend,
        cfg: &Config,
        ring: bool,
        n: usize,
        written: usize,
    ) -> SeamKv {
        let mut kv = SeamKv::for_test(be, cfg, 1024, ring, 56, DType::F16).unwrap();
        for l in 0..cfg.n_layer {
            let layout = kv.row_layout(be, cfg, l);
            for (side, buf) in [(0, &kv.kbufs[l]), (1, &kv.vbufs[l])] {
                let data: Vec<u8> = (0..written).flat_map(|r| row_data(l, side, r)).collect();
                write_rows(
                    be,
                    buf.as_ref(),
                    DType::F16,
                    ROW,
                    &*layout,
                    0..written,
                    &data,
                )
                .unwrap();
            }
        }
        kv.cached = tokens(3, n);
        kv.written_end = written;
        kv
    }

    fn read_side(
        be: &dyn Backend,
        cfg: &Config,
        kv: &SeamKv,
        l: usize,
        side: u16,
        rows: std::ops::Range<usize>,
    ) -> Vec<u8> {
        let layout = kv.row_layout(be, cfg, l);
        let buf = if side == 0 {
            &kv.kbufs[l]
        } else {
            &kv.vbufs[l]
        };
        let mut out = vec![0u8; rows.len() * ROW * 2];
        read_rows(be, buf.as_ref(), DType::F16, ROW, &*layout, rows, &mut out).unwrap();
        out
    }

    /// A capture keeps the reply's rows too; a recurrent model can only resume at a snapshot,
    /// which prefill takes at prompt boundaries, so its reply rows would never be read back.
    #[test]
    fn capture_upto_follows_what_the_slot_wrote() {
        let be = infr_cpu::CpuBackend::new();
        let cfg = slot_cfg(0);
        let mut kv = SeamKv::for_test(&be, &cfg, 1024, false, 56, DType::F16).unwrap();
        kv.cached = tokens(1, 400);
        assert_eq!(capture_upto(&cfg, &kv, 256), 400);

        let rec = Config {
            lfm3: true,
            shortconv_layers: vec![true, false],
            shortconv_l_cache: 4,
            ..slot_cfg(0)
        };
        assert!(rec.has_recurrent_state());
        assert_eq!(capture_upto(&rec, &kv, 256), 256);
    }

    #[test]
    fn a_linear_slot_round_trips_through_the_cache() {
        let be = infr_cpu::CpuBackend::new();
        let cfg = slot_cfg(0);
        let src = filled_slot(&be, &cfg, false, 300);
        let mut s = cache();
        assert_eq!(s.capture(&be, &cfg, &src, 300).unwrap(), 300);
        assert_eq!(s.index.len(), 3);
        // Capturing the same prefix again stores nothing new.
        assert_eq!(s.capture(&be, &cfg, &src, 300).unwrap(), 0);
        assert_eq!(s.captures, 1);

        let mut dst = SeamKv::for_test(&be, &cfg, 1024, false, 56, DType::F16).unwrap();
        assert_eq!(s.restore(&be, &cfg, &mut dst, &src.cached).unwrap(), 300);
        assert_eq!(dst.cached, src.cached);
        assert_eq!((s.restores, s.restored_tokens), (1, 300));
        for l in 0..2 {
            for side in 0..2 {
                let want: Vec<u8> = (0..300).flat_map(|r| row_data(l, side, r)).collect();
                assert_eq!(
                    read_side(&be, &cfg, &dst, l, side, 0..300),
                    want,
                    "layer {l} side {side}"
                );
            }
        }
    }

    /// A wrapped ring keeps only its window: the block that straddles the window's start stores
    /// the rows of it that are still resident, and the restore writes the window back in place.
    #[test]
    fn a_wrapped_ring_round_trips_its_window() {
        let be = infr_cpu::CpuBackend::new();
        let cfg = slot_cfg(200);
        let n = 700;
        let src = filled_slot(&be, &cfg, true, n);
        let ring = src.window_ring_rows(&be, &cfg).expect("a ring");
        assert_eq!(ring, 256);
        let mut s = cache();
        assert_eq!(s.capture(&be, &cfg, &src, n).unwrap(), n);
        let ids = s.matched(&src.cached).1;
        assert_eq!(ids.len(), 6);
        // The window starts at row 444: blocks below it are empty, the one straddling it keeps
        // the rows from 444 on, and the rest are whole.
        for (j, id) in ids.iter().enumerate() {
            let len = BLOCK_TOKENS.min(n - j * BLOCK_TOKENS);
            let rows = held(&mut s.store, *id, len);
            let runs = &rows.layers[0].runs;
            let run = (runs.len() == 1).then(|| runs[0].clone());
            match j {
                0..=2 => assert!(runs.is_empty(), "block {j}"),
                3 => assert_eq!(run, Some(60..128), "block {j}"),
                4 => assert_eq!(run, Some(0..BLOCK_TOKENS), "block {j}"),
                _ => assert_eq!(run, Some(0..60), "block {j}"),
            }
            assert!(!rows.layers[1].k.is_empty());
        }

        let mut dst = SeamKv::for_test(&be, &cfg, 1024, true, 56, DType::F16).unwrap();
        assert_eq!(s.restore(&be, &cfg, &mut dst, &src.cached).unwrap(), n);
        for side in 0..2 {
            for l in 0..2 {
                let from = dst.row_layout(&be, &cfg, l).oldest_resident(n);
                let want: Vec<u8> = (from..n).flat_map(|r| row_data(l, side, r)).collect();
                assert_eq!(
                    read_side(&be, &cfg, &dst, l, side, from..n),
                    want,
                    "layer {l} side {side} from row {from}"
                );
            }
        }
    }

    /// A capture keeps only the rows a ring still held at the slot's write position, so a prompt
    /// whose match ends below that position cannot seed the ring: the answer comes from the index,
    /// before a block is read. The prompt that replays the captured tokens still resumes (B245).
    #[test]
    fn a_restore_below_the_rings_floor_misses_without_reading_a_block() {
        let be = infr_cpu::CpuBackend::new();
        let cfg = slot_cfg(200);
        let n = 700; // five full blocks and a 60-token tail: not a block boundary
        let src = filled_slot(&be, &cfg, true, n);
        assert_eq!(src.window_ring_rows(&be, &cfg), Some(256));
        let mut s = cache();
        assert_eq!(s.capture(&be, &cfg, &src, n).unwrap(), n);
        let ids = s.matched(&src.cached).1;
        let meta = decode_meta(&s.store.meta(ids[2]).unwrap().unwrap()).unwrap();
        assert_eq!(meta.captured_end, n, "the capture position is persisted");

        // Four blocks match and the fifth differs: the window it would seed starts at 256, where
        // the ring held nothing — its rows began at 444 (700 - 256).
        let mut prompt = tokens(3, 512);
        prompt.extend(tokens(4, 200));
        assert_eq!(s.matched(&prompt).0, 512);
        let reads = s.store.block_reads();
        let mut dst = SeamKv::for_test(&be, &cfg, 1024, true, 56, DType::F16).unwrap();
        assert_eq!(s.restore(&be, &cfg, &mut dst, &prompt).unwrap(), 0);
        assert_eq!(s.store.block_reads(), reads, "the miss cost no block read");
        assert_eq!((s.restores, s.restored_tokens), (0, 0));
        assert!(dst.cached.is_empty());

        // A prompt that continues the capture ends above the floor and reseeds the whole window.
        let mut continued = src.cached.clone();
        continued.extend(tokens(5, 40));
        assert_eq!(
            s.matched(&continued).0,
            n,
            "the short tail block is matched"
        );
        assert_eq!(s.restore(&be, &cfg, &mut dst, &continued).unwrap(), n);
        assert_eq!(dst.cached, continued[..n]);
        for l in 0..cfg.n_layer {
            let from = dst.row_layout(&be, &cfg, l).oldest_resident(n);
            for side in 0..2 {
                let want: Vec<u8> = (from..n).flat_map(|r| row_data(l, side, r)).collect();
                assert_eq!(
                    read_side(&be, &cfg, &dst, l, side, from..n),
                    want,
                    "layer {l} side {side} from row {from}"
                );
            }
        }
        assert_eq!(
            dst.row_layout(&be, &cfg, 0).oldest_resident(n),
            444,
            "the ring's window is what a restore had to fill"
        );
    }

    /// A paged slot of `n` written rows over `pool`, its pages reserved through `n`.
    fn paged_slot(
        be: &dyn Backend,
        cfg: &Config,
        pool: &Arc<crate::seam::KvPool>,
        n: usize,
    ) -> SeamKv {
        let mut kv = SeamKv::for_test(be, cfg, 1024, false, 56, DType::F16).unwrap();
        kv.attach_paged(be, cfg, pool).unwrap();
        kv.paged.as_mut().unwrap().reserve_rows(be, n).unwrap();
        for l in 0..cfg.n_layer {
            let layout = kv.row_layout(be, cfg, l);
            for (side, buf) in [(0, &kv.kbufs[l]), (1, &kv.vbufs[l])] {
                let data: Vec<u8> = (0..n).flat_map(|r| row_data(l, side, r)).collect();
                write_rows(be, buf.as_ref(), DType::F16, ROW, &*layout, 0..n, &data).unwrap();
            }
        }
        kv.cached = tokens(3, n);
        kv.written_end = n;
        kv
    }

    fn assert_rows(be: &dyn Backend, cfg: &Config, kv: &SeamKv, rows: std::ops::Range<usize>) {
        for l in 0..cfg.n_layer {
            for side in 0..2 {
                let want: Vec<u8> = rows.clone().flat_map(|r| row_data(l, side, r)).collect();
                let got = read_side(be, cfg, kv, l, side, rows.clone());
                assert_eq!(got, want, "layer {l} side {side}");
            }
        }
    }

    /// A parked paged slot keeps its whole pages; resuming adopts them by reference, so only the
    /// partial page past them is read from the store, and the adopter's write into a shared page
    /// splits it instead of touching the resident's copy.
    #[test]
    fn a_parked_paged_slot_resumes_from_its_pages() {
        let be = infr_cpu::CpuBackend::new();
        let cfg = slot_cfg(0);
        let pool = crate::seam::KvPool::new(&be, &cfg, 1024, DType::F16, DType::F16, 5).unwrap();
        let n = 600;
        let mut src = paged_slot(&be, &cfg, &pool, n);
        let mut s = cache();
        assert_eq!(s.capture(&be, &cfg, &src, n).unwrap(), n);
        assert!(
            s.retain(&be, &cfg, &mut src),
            "a paged slot with a whole page is kept"
        );
        src.reset();
        assert_eq!(
            pool.used_pages(),
            1,
            "the partial page went back, the whole one stayed"
        );
        let page = s.resident[0].map.page(0);

        let mut dst = SeamKv::for_test(&be, &cfg, 1024, false, 56, DType::F16).unwrap();
        dst.attach_paged(&be, &cfg, &pool).unwrap();
        // The short tail block only matches at the end of a prompt: a resend of the same tokens.
        let prompt = tokens(3, n);
        assert_eq!(s.restore(&be, &cfg, &mut dst, &prompt).unwrap(), n);
        let p = dst.paged.as_ref().unwrap();
        assert_eq!(p.map.page(0), page, "the first page is the resident's");
        assert!(!p.map.is_private(0));
        assert_eq!((s.resident_hits, s.resident_tokens), (1, 512));
        assert_eq!(
            (s.restores, s.restored_tokens),
            (1, 88),
            "only the partial page came from the store"
        );
        assert_eq!(dst.cached, prompt[..n]);
        assert_rows(&be, &cfg, &dst, 0..n);

        dst.paged
            .as_mut()
            .unwrap()
            .make_private(&be, 500, 520)
            .unwrap();
        assert_ne!(dst.paged.as_ref().unwrap().map.page(0), page);
        assert_eq!(s.resident[0].map.page(0), page);
        assert_rows(&be, &cfg, &dst, 0..n);
    }

    /// Without a store, a resident is still adopted; spilling it forgets its blocks and gives
    /// its pages back.
    #[test]
    fn residents_work_without_a_store_and_spill_their_pages() {
        let be = infr_cpu::CpuBackend::new();
        let cfg = slot_cfg(0);
        let pool = crate::seam::KvPool::new(&be, &cfg, 1024, DType::F16, DType::F16, 5).unwrap();
        let mut s = Cache::new(RedbKv::open_memory(0, 1 << 20).unwrap(), false);
        let mut src = paged_slot(&be, &cfg, &pool, 1100);
        assert_eq!(s.capture(&be, &cfg, &src, 1100).unwrap(), 0);
        assert!(s.retain(&be, &cfg, &mut src));
        src.reset();
        assert_eq!(pool.used_pages(), 2);
        assert_eq!(s.index.len(), 8, "two pages of four blocks each");

        let mut dst = SeamKv::for_test(&be, &cfg, 1024, false, 56, DType::F16).unwrap();
        dst.attach_paged(&be, &cfg, &pool).unwrap();
        let prompt = tokens(3, 1100);
        assert_eq!(s.restore(&be, &cfg, &mut dst, &prompt).unwrap(), 1024);
        assert_eq!((s.resident_hits, s.restores), (1, 0));
        assert_rows(&be, &cfg, &dst, 0..1024);
        dst.reset();

        assert_eq!(s.spill(1), 1);
        assert_eq!(s.resident_spills, 1);
        assert!(
            s.index.is_empty(),
            "blocks only the resident held are forgotten"
        );
        assert_eq!(pool.used_pages(), 0);
        assert_eq!(s.restore(&be, &cfg, &mut dst, &prompt).unwrap(), 0);
    }

    /// Free pages that cover the run's writes keep the residents: only a real shortfall spills.
    #[test]
    fn making_room_keeps_residents_the_free_pages_cover() {
        let be = infr_cpu::CpuBackend::new();
        let cfg = slot_cfg(0);
        let pool = crate::seam::KvPool::new(&be, &cfg, 2048, DType::F16, DType::F16, 8).unwrap();
        let mut s = cache();
        let mut src = paged_slot(&be, &cfg, &pool, 600);
        s.capture(&be, &cfg, &src, 600).unwrap();
        assert!(s.retain(&be, &cfg, &mut src), "a whole page is kept");
        src.reset();

        let mut dst = SeamKv::for_test(&be, &cfg, 2048, false, 56, DType::F16).unwrap();
        dst.attach_paged(&be, &cfg, &pool).unwrap();
        let prompt = tokens(3, 600);
        assert_eq!(s.restore(&be, &cfg, &mut dst, &prompt).unwrap(), 600);
        assert!(pool.free_pages() >= 3, "room for the tail");

        assert_eq!(s.make_room(&dst, 1600), 0, "free pages cover the writes");
        assert_eq!(s.resident.len(), 1, "the resident survived");
        assert_eq!(s.resident_spills, 0);

        assert_eq!(s.make_room(&dst, 1024), 0, "the tail page is already held");
        assert_eq!(s.resident.len(), 1);
    }

    /// `[kv.pages]` is a reservation beside the live windows: a paged session whose window is
    /// full still has the reserve's bytes of pool left for retained pages. A pool sized by the
    /// reserve alone cannot even hold the window.
    #[test]
    #[cfg(any())] // kv.paged's sizing math is not ported onto upstream's seam yet
    fn a_full_window_leaves_the_pages_reserve_free_in_the_pool() {
        let be = infr_cpu::CpuBackend::new();
        let cfg = slot_cfg(0);
        let page_bytes = crate::seam::kv_page_bytes(&cfg, DType::F16, DType::F16);
        let window_pages = 2usize;
        let tier_pages = 3usize;
        let mut ec = engine_with(Vec::new());
        ec.kv.pages = infr_core::config::KvPages {
            declared: true,
            size: Some(infr_core::SizeSpec::Bytes(tier_pages as u64 * page_bytes)),
        };
        // The zero page rides on top of the windows, as `paged_pages_for` counts it.
        let windows = (1 + window_pages) as u64 * page_bytes;
        let cap = crate::seam::kv_pool_cap_bytes(&ec, windows, 0)
            .unwrap()
            .unwrap();
        let pages = crate::seam::pool_pages_for_cap(cap, page_bytes).unwrap();
        assert_eq!(pages, 1 + window_pages + tier_pages);

        let pool =
            crate::seam::KvPool::new(&be, &cfg, 1024, DType::F16, DType::F16, pages).unwrap();
        assert_eq!(
            pool.page_bytes(),
            page_bytes,
            "the sizer and the pool agree"
        );
        let slot = paged_slot(&be, &cfg, &pool, window_pages * 512);
        assert_eq!(pool.used_pages(), window_pages);
        assert_eq!(pool.free_pages(), tier_pages);
        assert_eq!(pool.free_pages() as u64 * page_bytes, ec_tier(&ec));
        drop(slot);
    }

    /// A whole `host` window bounds the page pool at its size, and a store chain built beside it
    /// parks and resumes conversations like any other: the retained pages resume with no upload,
    /// and a conversation the pool had to give back restores from the block store.
    #[test]
    #[cfg(any())] // kv.paged's sizing math is not ported onto upstream's seam yet
    fn a_whole_host_window_parks_and_resumes_through_its_chain() {
        let be = infr_cpu::CpuBackend::new();
        let cfg = slot_cfg(0);
        let page_bytes = crate::seam::kv_page_bytes(&cfg, DType::F16, DType::F16);
        let host_pages = 7usize;
        let fmts = (DType::F16, DType::F16);
        let slot_bytes = crate::seam::kv_paged_slot_bytes(&cfg, 1024, false, 1, fmts, 1);
        let mut ec = engine_with(vec![block_of(KvBackend::Redb, Some(1 << 20))]);
        ec.kv.window = vec![entry_of(
            KvBackend::Host,
            Some(host_pages as u64 * page_bytes + slot_bytes),
        )];
        let windows = 12 * page_bytes;
        let cap = crate::seam::kv_pool_cap_bytes(&ec, windows, slot_bytes)
            .unwrap()
            .unwrap();
        let pages = crate::seam::pool_pages_for_cap(cap, page_bytes).unwrap();
        assert_eq!(
            pages, host_pages,
            "the window, not the pool default, bounds the pool"
        );
        assert_eq!(crate::seam::retained_pages(&ec, page_bytes), None);

        let pool =
            crate::seam::KvPool::new(&be, &cfg, 1024, DType::F16, DType::F16, pages).unwrap();
        let store = prefix_store_for(&ec, 7)
            .unwrap()
            .expect("a redb block store beside the host window");
        let mut s = BlockCache::new(store, true);
        s.set_resident_cap(Some(4));
        for seed in [3, 4, 5] {
            park_conversation(&be, &cfg, &pool, &mut s, seed);
        }
        assert_eq!(
            s.resident_spills, 1,
            "two conversations fit the retained cap"
        );
        let _spilled = resume_conversation(&be, &cfg, &pool, &mut s, 3);
        assert_eq!(s.restores, 1, "the oldest came back from the store");
        let _kept = resume_conversation(&be, &cfg, &pool, &mut s, 5);
        assert_eq!(s.restores, 1, "the retained one uploaded nothing");
        assert_eq!(s.resident_hits, 1);
    }

    #[cfg(any())] // kv.paged's sizing math is not ported onto upstream's seam yet
    fn ec_tier(ec: &crate::EngineConfig) -> u64 {
        crate::seam::device_pages_bytes(ec).unwrap()
    }

    /// Retained pages are capped at the reserve: the oldest resident goes first, and a park larger
    /// than the whole budget is not retained at all.
    #[test]
    #[cfg(any())] // kv.paged's sizing math is not ported onto upstream's seam yet
    fn residents_are_capped_at_the_pages_reserve() {
        let be = infr_cpu::CpuBackend::new();
        let cfg = slot_cfg(0);
        let pool = crate::seam::KvPool::new(&be, &cfg, 1024, DType::F16, DType::F16, 12).unwrap();
        let park = |s: &mut Cache, seed: u32| {
            let mut kv = paged_slot(&be, &cfg, &pool, 1024);
            kv.cached = tokens(seed, 1024);
            assert!(s.retain(&be, &cfg, &mut kv));
        };

        let mut open = cache();
        park(&mut open, 3);
        park(&mut open, 4);
        assert_eq!(open.resident.len(), 2, "no reserve, no retention cap");

        let mut s = cache();
        s.set_resident_cap(Some(2));
        park(&mut s, 3);
        park(&mut s, 4);
        assert_eq!(s.resident_pages(), 2);
        assert_eq!(s.resident.len(), 1);
        assert_eq!(
            s.resident[0].tokens,
            tokens(4, 1024),
            "the oldest went first"
        );
        assert_eq!(s.resident_spills, 1);

        s.set_resident_cap(Some(1));
        let mut big = paged_slot(&be, &cfg, &pool, 1024);
        big.cached = tokens(5, 1024);
        assert!(
            !s.retain(&be, &cfg, &mut big),
            "two pages cannot fit a one-page budget"
        );
        assert_eq!(
            big.paged.as_ref().unwrap().map.len(),
            2,
            "the slot keeps its pages"
        );
    }

    /// Two retained branches that share a prefix page hold three physical pages, not four, so a
    /// three-page budget keeps both.
    #[test]
    fn the_resident_cap_counts_a_shared_page_once() {
        let be = infr_cpu::CpuBackend::new();
        let cfg = slot_cfg(0);
        let pool = crate::seam::KvPool::new(&be, &cfg, 1024, DType::F16, DType::F16, 12).unwrap();
        let mut s = cache();
        s.set_resident_cap(Some(3));

        let trunk = tokens(7, 512);
        let mut a = paged_slot(&be, &cfg, &pool, 1024);
        a.cached = [trunk.clone(), tokens(8, 512)].concat();
        let mut b = paged_slot(&be, &cfg, &pool, 1024);
        b.paged
            .as_mut()
            .unwrap()
            .map
            .share_prefix(&a.paged.as_ref().unwrap().map, 1)
            .unwrap();
        b.cached = [trunk, tokens(9, 512)].concat();

        assert!(s.retain(&be, &cfg, &mut a));
        assert!(s.retain(&be, &cfg, &mut b));
        assert_eq!(s.resident.len(), 2, "neither branch was evicted");
        assert_eq!(s.resident_pages(), 3);
        assert_eq!(s.resident_spills, 0);
    }

    /// Park a two-page conversation `seed` into `s` through `retain` alone, which also writes the
    /// storage tier; the production park path captures first and then retains.
    fn park_conversation(
        be: &dyn Backend,
        cfg: &Config,
        pool: &Arc<crate::seam::KvPool>,
        s: &mut BlockCache<impl KvStore>,
        seed: u32,
    ) {
        let mut kv = paged_slot(be, cfg, pool, 1024);
        kv.cached = tokens(seed, 1024);
        assert!(s.retain(be, cfg, &mut kv));
    }

    /// A fresh paged slot resumed onto conversation `seed`.
    fn resume_conversation(
        be: &dyn Backend,
        cfg: &Config,
        pool: &Arc<crate::seam::KvPool>,
        s: &mut BlockCache<impl KvStore>,
        seed: u32,
    ) -> SeamKv {
        let mut dst = SeamKv::for_test(be, cfg, 1024, false, 56, DType::F16).unwrap();
        dst.attach_paged(be, cfg, pool).unwrap();
        assert_eq!(
            s.restore(be, cfg, &mut dst, &tokens(seed, 1024)).unwrap(),
            1024
        );
        assert_eq!(dst.cached, tokens(seed, 1024));
        assert_rows(be, cfg, &dst, 0..1024);
        dst
    }

    /// A cap eviction demotes: the evicted conversation's blocks were written to the storage tier
    /// before its pages went back, so it restores from there with equal rows, while the survivors
    /// resume from their pages with no upload.
    #[test]
    fn a_cap_eviction_demotes_into_the_storage_tier() {
        let be = infr_cpu::CpuBackend::new();
        let cfg = slot_cfg(0);
        let pool = crate::seam::KvPool::new(&be, &cfg, 1024, DType::F16, DType::F16, 12).unwrap();
        let mut s = cache();
        s.set_resident_cap(Some(4));
        for seed in [3, 4, 5] {
            park_conversation(&be, &cfg, &pool, &mut s, seed);
        }
        assert_eq!((s.resident.len(), s.resident_pages()), (2, 4));
        assert_eq!(s.resident_spills, 1);
        assert_eq!(pool.used_pages(), 4, "the evicted pages went back");
        let evicted = tokens(3, 1024);
        assert!(s.resident.iter().all(|r| r.tokens != evicted));
        let (n, ids) = s.matched(&evicted);
        assert_eq!((n, ids.len()), (1024, 8), "the store holds the whole chain");
        assert!(ids.iter().all(|id| s.index[id].stored));

        let _from_store = resume_conversation(&be, &cfg, &pool, &mut s, 3);
        assert_eq!((s.restores, s.restored_tokens), (1, 1024));
        assert_eq!(s.resident_hits, 0);

        for (i, seed) in [4u32, 5].into_iter().enumerate() {
            let _kept = resume_conversation(&be, &cfg, &pool, &mut s, seed);
            assert_eq!(s.restores, 1, "seed {seed} uploaded nothing");
            assert_eq!(s.restored_tokens, 1024);
            assert_eq!(
                (s.resident_hits, s.resident_tokens),
                (i as u64 + 1, 1024 * (i as u64 + 1))
            );
        }
    }

    /// A restore that falls through to the store fills the live slot, and parking it again
    /// re-enters the retained set: the next resume adopts its pages instead of reading the store.
    #[test]
    fn a_store_restore_lands_in_the_slot_and_can_be_retained_again() {
        let be = infr_cpu::CpuBackend::new();
        let cfg = slot_cfg(0);
        let pool = crate::seam::KvPool::new(&be, &cfg, 1024, DType::F16, DType::F16, 12).unwrap();
        let mut s = cache();
        s.set_resident_cap(Some(4));
        for seed in [3, 4, 5] {
            park_conversation(&be, &cfg, &pool, &mut s, seed);
        }

        let mut live = resume_conversation(&be, &cfg, &pool, &mut s, 3);
        assert_eq!((s.restores, s.resident_hits), (1, 0));
        assert_eq!(live.paged.as_ref().unwrap().map.len(), 2);
        assert!(live.paged.as_ref().unwrap().map.is_private(0));

        assert!(s.retain(&be, &cfg, &mut live));
        assert_eq!(
            s.resident_pages(),
            4,
            "the cap evicted the oldest to make room"
        );
        assert!(s.resident.iter().any(|r| r.tokens == tokens(3, 1024)));
        assert!(s.resident.iter().all(|r| r.tokens != tokens(4, 1024)));

        let _again = resume_conversation(&be, &cfg, &pool, &mut s, 3);
        assert_eq!((s.restores, s.resident_hits), (1, 1), "no second upload");
        let _demoted = resume_conversation(&be, &cfg, &pool, &mut s, 4);
        assert_eq!((s.restores, s.restored_tokens), (2, 2048));
    }

    /// The cap counts retained pages only: a live window the cap would otherwise exceed on its
    /// own is never evicted, and evicting a resident a live slot shares frees nothing that slot maps.
    #[test]
    fn eviction_leaves_a_live_slots_shared_pages_alone() {
        let be = infr_cpu::CpuBackend::new();
        let cfg = slot_cfg(0);
        let pool = crate::seam::KvPool::new(&be, &cfg, 1024, DType::F16, DType::F16, 12).unwrap();
        let mut s = cache();
        s.set_resident_cap(Some(2));
        let _window = paged_slot(&be, &cfg, &pool, 1024);

        park_conversation(&be, &cfg, &pool, &mut s, 3);
        assert_eq!(pool.used_pages(), 4, "a live window plus one retained");
        assert_eq!((s.resident.len(), s.resident_spills), (1, 0));

        let sharer = resume_conversation(&be, &cfg, &pool, &mut s, 3);
        assert!(!sharer.paged.as_ref().unwrap().map.is_private(0));
        let mut other = paged_slot(&be, &cfg, &pool, 1024);
        other.cached = tokens(4, 1024);
        let used = pool.used_pages();
        assert_eq!(used, 6);
        assert!(s.retain(&be, &cfg, &mut other));

        assert_eq!(s.resident_spills, 1, "conversation 3 was the oldest");
        assert!(s.resident.iter().all(|r| r.tokens != tokens(3, 1024)));
        assert_eq!(pool.used_pages(), used, "the sharer still holds the pages");
        assert_rows(&be, &cfg, &sharer, 0..1024);
        drop(sharer);
        assert_eq!(pool.used_pages(), used - 2);
    }

    /// A restore whose blocks cannot fill the destination's window re-prefills instead of leaving
    /// rows attention will read unwritten.
    #[test]
    fn a_restore_into_a_wider_ring_refuses() {
        let be = infr_cpu::CpuBackend::new();
        let src_cfg = slot_cfg(200);
        let n = 700;
        let src = filled_slot(&be, &src_cfg, true, n);
        let mut s = cache();
        s.capture(&be, &src_cfg, &src, n).unwrap();

        let dst_cfg = slot_cfg(400);
        let mut dst = SeamKv::for_test(&be, &dst_cfg, 1024, true, 56, DType::F16).unwrap();
        assert_eq!(dst.window_ring_rows(&be, &dst_cfg), Some(512));
        assert_eq!(s.restore(&be, &dst_cfg, &mut dst, &src.cached).unwrap(), 0);
        assert!(dst.cached.is_empty());
    }

    /// A prefill writes whole chunks, so the slot's ring also holds rows for positions the
    /// conversation never had. Those rows recycle real ones (the ring's floor comes from the row
    /// count actually written, not the cached prefix) and a decode reads them, so the chain's last
    /// block keeps them: a restore then rebuilds the ring the source had, whole (B245).
    #[test]
    fn a_capture_keeps_the_rows_a_chain_wrote_past_the_prompt() {
        let be = infr_cpu::CpuBackend::new();
        let cfg = slot_cfg(200);
        let src = filled_slot_to(&be, &cfg, true, 600, 800);
        let mut s = cache();
        assert_eq!(s.capture(&be, &cfg, &src, 600).unwrap(), 600);
        let ids = s.matched(&src.cached).1;
        assert_eq!(ids.len(), 5);
        // Rows below 544 are gone: the block over 512..640 keeps 544..600, then the 200 rows the
        // prefill wrote past them.
        let rows = held(&mut s.store, ids[4], 88 + 200);
        assert_eq!(rows.layers[0].runs, vec![32..288]);
        assert_eq!(s.index[&ids[4]].tail_rows, 200);
        assert_eq!(s.index[&ids[3]].tail_rows, 0, "only the chain's last block");

        // A match that stops at the fourth block leaves the tail behind, and its own ring window
        // starts below the floor this capture left: a miss, decided before a block is read.
        let shorter = tokens(3, 512);
        let mut dst = SeamKv::for_test(&be, &cfg, 1024, true, 56, DType::F16).unwrap();
        let reads = s.store.block_reads();
        assert_eq!(s.restore(&be, &cfg, &mut dst, &shorter).unwrap(), 0);
        assert_eq!(s.store.block_reads(), reads);
        assert!(dst.cached.is_empty());

        // The restore claims the 600 tokens and lays down the ring as it stood at 800.
        let mut dst = SeamKv::for_test(&be, &cfg, 1024, true, 56, DType::F16).unwrap();
        assert_eq!(s.restore(&be, &cfg, &mut dst, &src.cached).unwrap(), 600);
        assert_eq!(dst.cached, src.cached);
        assert_eq!(
            dst.written_end, 800,
            "the ring's write position came back too"
        );
        for l in 0..cfg.n_layer {
            let from = dst.row_layout(&be, &cfg, l).oldest_resident(800);
            for side in 0..2 {
                let want: Vec<u8> = (from..800).flat_map(|r| row_data(l, side, r)).collect();
                assert_eq!(
                    read_side(&be, &cfg, &dst, l, side, from..800),
                    want,
                    "layer {l} side {side} from row {from}"
                );
            }
        }
    }

    /// One block of the two-layer test slot, in bytes.
    fn block_bytes(cfg: &Config) -> usize {
        cfg.n_layer * BLOCK_TOKENS * ROW * 2 * 2
    }

    type RedbCache = BlockCache<Tiered<RedbKv, RedbKv>>;

    fn redb_cache(path: &Path, cap: usize, key: u64) -> RedbCache {
        let local = RedbKv::open_file(path, key, 1 << 20).unwrap();
        BlockCache::new(
            Tiered::new(RedbKv::open_memory(0, cap).unwrap(), local),
            true,
        )
    }

    fn assert_slot_rows(be: &dyn Backend, cfg: &Config, kv: &SeamKv, n: usize) {
        for l in 0..cfg.n_layer {
            for side in 0..2 {
                let want: Vec<u8> = (0..n).flat_map(|r| row_data(l, side, r)).collect();
                assert_eq!(
                    read_side(be, cfg, kv, l, side, 0..n),
                    want,
                    "layer {l} side {side}"
                );
            }
        }
    }

    #[test]
    fn a_block_evicted_from_ram_restores_from_disk_across_a_restart() {
        let be = infr_cpu::CpuBackend::new();
        let cfg = slot_cfg(0);
        let dir = temp_dir();
        let path = dir.path().join("kv.redb");
        let key = 0x99u64;
        let src = filled_slot(&be, &cfg, false, 300);
        let cap = block_bytes(&cfg);
        {
            let mut s = redb_cache(&path, cap, key);
            assert_eq!(s.capture(&be, &cfg, &src, 300).unwrap(), 300);
            let ids = s.matched(&src.cached).1;
            assert_eq!(ids.len(), 3);
            assert!(
                !s.store.fast().contains(ids[0]),
                "RAM dropped the first block"
            );
            assert!(
                s.store.slow().contains(ids[0]),
                "disk holds the first block"
            );
            assert!(s.store.fast().contains(ids[2]), "RAM kept the tail");

            let mut dst = SeamKv::for_test(&be, &cfg, 1024, false, 56, DType::F16).unwrap();
            assert_eq!(s.restore(&be, &cfg, &mut dst, &src.cached).unwrap(), 300);
            assert_slot_rows(&be, &cfg, &dst, 300);
        }
        {
            // The restart path: the index comes back from extents and metas alone, and the
            // restore above moved every block through disk, so all three are there.
            let mut s = redb_cache(&path, cap, key);
            assert_eq!(s.index.len(), 3);
            assert_eq!(
                s.store.slow().block_reads(),
                0,
                "index loaded without block reads"
            );
            assert_eq!((s.k_fmt, s.v_fmt), (DType::F16, DType::F16));
            let mut dst = SeamKv::for_test(&be, &cfg, 1024, false, 56, DType::F16).unwrap();
            assert_eq!(s.restore(&be, &cfg, &mut dst, &src.cached).unwrap(), 300);
            assert_slot_rows(&be, &cfg, &dst, 300);
        }
    }

    /// A damaged extent is a cache miss, never a failed request: the block is dropped and the
    /// prompt re-prefills.
    #[test]
    fn a_damaged_disk_extent_is_a_miss() {
        use crate::seam::kv_tier::REDB_EXTENTS;

        let be = infr_cpu::CpuBackend::new();
        let cfg = slot_cfg(0);
        let dir = temp_dir();
        let path = dir.path().join("kv.redb");
        let key = 0x77u64;
        let src = filled_slot(&be, &cfg, false, 300);
        let cap = block_bytes(&cfg);
        let first = {
            let mut s = redb_cache(&path, cap, key);
            s.capture(&be, &cfg, &src, 300).unwrap();
            let ids = s.matched(&src.cached).1;
            assert!(
                !s.store.fast().contains(ids[0]),
                "the oldest block went to disk"
            );
            ids[0]
        };
        {
            let db = redb::Database::create(&path).unwrap();
            let txn = db.begin_write().unwrap();
            {
                let mut table = txn.open_table(REDB_EXTENTS).unwrap();
                table.insert((key, first), b"not rows".as_slice()).unwrap();
            }
            txn.commit().unwrap();
        }

        let mut s = redb_cache(&path, cap, key);
        assert!(s.index.contains_key(&first), "the index still names it");
        let mut dst = SeamKv::for_test(&be, &cfg, 1024, false, 56, DType::F16).unwrap();
        assert_eq!(s.restore(&be, &cfg, &mut dst, &src.cached).unwrap(), 0);
        assert!(dst.cached.is_empty());
        assert!(!s.store.contains(first), "the damaged extent was dropped");
        assert!(!s.index.contains_key(&first));
    }

    #[test]
    fn a_ram_cache_with_a_tiny_budget_keeps_and_misses_the_right_blocks() {
        let be = infr_cpu::CpuBackend::new();
        let cfg = slot_cfg(0);
        let a = filled_slot(&be, &cfg, false, 300);
        let mut b = filled_slot(&be, &cfg, false, 300);
        b.cached = tokens(4, 300);
        let cap = block_bytes(&cfg);
        let mut s: BlockCache<Tiered<RedbKv, RedbKv>> = BlockCache::new(
            Tiered::new(
                RedbKv::open_memory(0, cap).unwrap(),
                RedbKv::open_memory(1, 0).unwrap(),
            ),
            true,
        );
        assert_eq!(s.capture(&be, &cfg, &a, 300).unwrap(), 300);
        assert_eq!(s.capture(&be, &cfg, &b, 300).unwrap(), 300);
        let a_ids = s.matched(&a.cached).1;
        assert_eq!(a_ids.len(), 3);
        assert!(
            !s.store.fast().contains(a_ids[0]),
            "the RAM tier dropped the first block"
        );
        assert!(s.store.slow().contains(a_ids[0]));

        // What the tiers still hold restores, rows and all.
        let mut dst = SeamKv::for_test(&be, &cfg, 1024, false, 56, DType::F16).unwrap();
        assert_eq!(s.restore(&be, &cfg, &mut dst, &b.cached).unwrap(), 300);
        assert_slot_rows(&be, &cfg, &dst, 300);

        // A block gone from both tiers is a miss, not a half restore.
        for id in a_ids {
            s.store.remove(id).unwrap();
        }
        let mut dst = SeamKv::for_test(&be, &cfg, 1024, false, 56, DType::F16).unwrap();
        assert_eq!(s.restore(&be, &cfg, &mut dst, &a.cached).unwrap(), 0);
        assert!(dst.cached.is_empty());
    }

    /// A small model's file metadata and tensor table.
    fn key_inputs() -> (Config, Metadata, Vec<TensorInfo>) {
        let mut meta = Metadata::default();
        let kv = &mut meta.kv;
        kv.insert(
            "general.architecture".into(),
            MetaValue::Str("llama".into()),
        );
        kv.insert("general.name".into(), MetaValue::Str("base".into()));
        kv.insert("general.file_type".into(), MetaValue::U64(7));
        kv.insert("general.quantization_version".into(), MetaValue::U64(2));
        let tensor = |name: &str, dtype, shape: &[usize]| TensorInfo {
            name: name.into(),
            shape: shape.to_vec(),
            dtype,
            offset: 0,
            nbytes: 0,
        };
        let tensors = vec![
            tensor("token_embd.weight", DType::Q8_0, &[64, 256]),
            tensor("blk.0.attn_q.weight", DType::Q8_0, &[64, 64]),
            tensor("output_norm.weight", DType::F32, &[64]),
        ];
        (slot_cfg(0), meta, tensors)
    }

    #[test]
    fn weights_key_tracks_the_weights_not_just_the_geometry() {
        let (cfg, meta, tensors) = key_inputs();
        let base = weights_key(&cfg, &meta, &tensors);
        assert_eq!(base, weights_key(&cfg, &meta.clone(), &tensors.clone()));

        let mut c = cfg.clone();
        c.n_embd += 1;
        assert_ne!(base, weights_key(&c, &meta, &tensors));

        let mut c = cfg.clone();
        c.rope_theta = 10_000.0;
        assert_ne!(base, weights_key(&c, &meta, &tensors));

        let mut c = cfg.clone();
        c.rope_scaling_yarn = !c.rope_scaling_yarn;
        assert_ne!(base, weights_key(&c, &meta, &tensors));

        let mut m = meta.clone();
        m.kv.insert("general.name".into(), MetaValue::Str("finetune".into()));
        assert_ne!(base, weights_key(&cfg, &m, &tensors));

        let mut m = meta.clone();
        m.kv.insert("general.file_type".into(), MetaValue::U64(15));
        assert_ne!(base, weights_key(&cfg, &m, &tensors));

        let mut t = tensors.clone();
        t[1].dtype = DType::Q4K;
        assert_ne!(base, weights_key(&cfg, &meta, &t));

        let mut t = tensors.clone();
        t[1].shape = vec![64, 128];
        assert_ne!(base, weights_key(&cfg, &meta, &t));
    }

    #[test]
    fn weights_key_without_optional_metadata() {
        let (cfg, meta, tensors) = key_inputs();
        let mut m = meta.clone();
        m.kv.remove("general.name");
        m.kv.remove("general.quantization_version");
        let bare = weights_key(&cfg, &m, &tensors);
        assert_ne!(bare, weights_key(&cfg, &meta, &tensors));
        assert_eq!(bare, weights_key(&cfg, &m, &tensors));
    }

    /// The rows a slot of `n` tokens holds, as its own device download reports them.
    fn window_of(be: &dyn Backend, cfg: &Config, kv: &SeamKv, id: u64) -> KvRows {
        let mut out = KvRows::default();
        assert!(
            DeviceKv::new(id, be, cfg, kv)
                .get(id, 0..kv.written_end, &mut out)
                .unwrap(),
            "the slot holds its own rows"
        );
        out
    }

    /// The metadata a store holds for `kv`'s whole live window, as `mirror_put` would write it.
    fn window_meta(kv: &SeamKv, bytes: usize) -> Vec<u8> {
        encode_meta(&BlockMeta {
            tokens: kv.cached.clone(),
            snap: false,
            bytes,
            captured_end: kv.written_end,
            tail_rows: 0,
        })
    }

    /// Every step moves the whole window out to the store and back: both byte totals advance by
    /// the window's bytes, the extent in the store is that window, and the slot still holds it.
    #[test]
    fn a_mirror_step_round_trips_the_window_every_time() {
        let be = infr_cpu::CpuBackend::new();
        let cfg = slot_cfg(0);
        let mut c = cache();
        let kv = filled_slot(&be, &cfg, false, 4);
        let id = live_window_id(0);
        let window = window_of(&be, &cfg, &kv, id).bytes();
        assert_eq!(
            window,
            4 * 2 * 2 * ROW * 2,
            "4 rows of 2 layers, k and v, f16"
        );

        for step in 1..=2u64 {
            let meta = (step == 1).then_some(&kv.cached[..]);
            c.mirror_step(&be, &cfg, kv.view(), id, meta).unwrap();
            assert_eq!(
                (
                    c.mirror_steps,
                    c.mirror_written,
                    c.mirror_read,
                    c.mirror_last
                ),
                (
                    step,
                    window as u64 * step,
                    window as u64 * step,
                    window as u64
                )
            );
            let stored = held(&mut c.store, id, 4);
            assert_eq!(stored.bytes(), window);
            assert_eq!(window_of(&be, &cfg, &kv, id).layers, stored.layers);
        }

        // The metadata names the window's tokens, which is what a later process reads to decide
        // whether the extent applies at all.
        let blob = c.store.meta(id).unwrap().expect("the window has metadata");
        let meta = decode_meta(&blob).unwrap();
        assert_eq!(meta.tokens, kv.cached);
        assert_eq!((meta.snap, meta.bytes), (false, window));
        assert_eq!(meta.captured_end, kv.written_end);
    }

    /// A store that hands back something else than it was given: the slot must end up holding the
    /// STORE's answer, which is the property that makes the store authoritative.
    #[derive(Default)]
    struct Inverting {
        rows: std::collections::HashMap<u64, KvRows>,
        metas: std::collections::HashMap<u64, Vec<u8>>,
    }

    impl KvStore for Inverting {
        fn get(&mut self, id: u64, rows: std::ops::Range<usize>, out: &mut KvRows) -> Result<bool> {
            let Some(stored) = self.rows.get(&id) else {
                return Ok(false);
            };
            out.append(stored, rows)?;
            for layer in &mut out.layers {
                layer.k.iter_mut().for_each(|b| *b = !*b);
                layer.v.iter_mut().for_each(|b| *b = !*b);
            }
            Ok(true)
        }

        fn put(&mut self, id: u64, _first: usize, rows: KvRows) -> Result<()> {
            self.rows.insert(id, rows);
            Ok(())
        }

        fn remove(&mut self, id: u64) -> Result<()> {
            self.rows.remove(&id);
            self.metas.remove(&id);
            Ok(())
        }

        fn contains(&self, id: u64) -> bool {
            self.rows.contains_key(&id)
        }

        fn extents(&mut self) -> Result<Vec<u64>> {
            Ok(self.rows.keys().copied().collect())
        }

        fn meta(&mut self, id: u64) -> Result<Option<Vec<u8>>> {
            Ok(self.metas.get(&id).cloned())
        }

        fn set_meta(&mut self, id: u64, meta: &[u8]) -> Result<()> {
            self.metas.insert(id, meta.to_vec());
            Ok(())
        }

        fn metas(&mut self, ids: &[u64]) -> Result<Vec<Option<Vec<u8>>>> {
            Ok(ids.iter().map(|id| self.metas.get(id).cloned()).collect())
        }
    }

    /// The read-back half is not decoration: whatever the store answers is written into the slot.
    #[test]
    fn a_mirror_step_writes_the_store_answer_back_into_the_slot() {
        let be = infr_cpu::CpuBackend::new();
        let cfg = slot_cfg(0);
        let id = live_window_id(1);
        let mut c = BlockCache::new(Inverting::default(), true);
        let kv = filled_slot(&be, &cfg, false, 3);
        let before = window_of(&be, &cfg, &kv, id);

        c.mirror_step(&be, &cfg, kv.view(), id, None).unwrap();
        let after = window_of(&be, &cfg, &kv, id);
        for (l, (was, now)) in before.layers.iter().zip(&after.layers).enumerate() {
            assert_eq!(now.runs, was.runs, "layer {l} keeps its runs");
            assert!(
                now.k.iter().zip(&was.k).all(|(n, w)| *n == !*w),
                "layer {l} k"
            );
            assert!(
                now.v.iter().zip(&was.v).all(|(n, w)| *n == !*w),
                "layer {l} v"
            );
        }
    }

    /// A window the store already holds is loaded into a fresh slot instead of being prefilled
    /// again — and only when the tokens it was written for are a prefix of the new prompt.
    #[test]
    fn a_stored_window_hydrates_a_fresh_slot() {
        let be = infr_cpu::CpuBackend::new();
        let cfg = slot_cfg(0);
        let mut c = cache();
        let kv = filled_slot(&be, &cfg, false, MIN_PREFIX_TOKENS + 4);
        let id = live_window_id(2);
        c.mirror_step(&be, &cfg, kv.view(), id, Some(&kv.cached))
            .unwrap();
        let stored = window_of(&be, &cfg, &kv, id);

        let mut fresh = SeamKv::for_test(&be, &cfg, 1024, false, 56, DType::F16).unwrap();
        let mut prompt = kv.cached.clone();
        prompt.push(9999);
        let n = c.hydrate(&be, &cfg, &mut fresh, &prompt, id).unwrap();
        assert_eq!(n, kv.cached.len());
        assert_eq!(fresh.cached, kv.cached);
        assert_eq!(fresh.written_end, n);
        assert_eq!(window_of(&be, &cfg, &fresh, id).layers, stored.layers);
        assert_eq!((c.hydrated, c.hydrated_tokens), (1, n as u64));

        // A prompt that only shares a short prefix does not take the window.
        let mut other = prompt.clone();
        other[MIN_PREFIX_TOKENS / 2] ^= 1;
        let mut second = SeamKv::for_test(&be, &cfg, 1024, false, 56, DType::F16).unwrap();
        assert_eq!(c.hydrate(&be, &cfg, &mut second, &other, id).unwrap(), 0);
        assert!(second.cached.is_empty() && second.written_end == 0);

        // Nor a slot that already sits past what the store holds.
        assert_eq!(c.hydrate(&be, &cfg, &mut fresh, &prompt, id).unwrap(), 0);
    }

    /// A store that answers with damaged rows: a layer left out, as a wrapped ring's extent does,
    /// or bytes that are not the ones written. Hydration has to refuse the answer before it
    /// uploads any of it.
    #[derive(Default)]
    struct Damaged {
        rows: std::collections::HashMap<u64, KvRows>,
        metas: std::collections::HashMap<u64, Vec<u8>>,
        drop_layer: Option<usize>,
        inflate: usize,
    }

    impl KvStore for Damaged {
        fn get(&mut self, id: u64, rows: std::ops::Range<usize>, out: &mut KvRows) -> Result<bool> {
            let Some(stored) = self.rows.get(&id) else {
                return Ok(false);
            };
            out.append(stored, rows)?;
            if let Some(l) = self.drop_layer {
                if let Some(layer) = out.layers.get_mut(l) {
                    *layer = LayerRows::default();
                }
            }
            if self.inflate > 0 {
                if let Some(layer) = out.layers.last_mut() {
                    layer.k.extend(vec![0u8; self.inflate]);
                }
            }
            Ok(true)
        }

        fn put(&mut self, id: u64, _first: usize, rows: KvRows) -> Result<()> {
            self.rows.insert(id, rows);
            Ok(())
        }

        fn remove(&mut self, id: u64) -> Result<()> {
            self.rows.remove(&id);
            self.metas.remove(&id);
            Ok(())
        }

        fn contains(&self, id: u64) -> bool {
            self.rows.contains_key(&id)
        }

        fn extents(&mut self) -> Result<Vec<u64>> {
            Ok(self.rows.keys().copied().collect())
        }

        fn meta(&mut self, id: u64) -> Result<Option<Vec<u8>>> {
            Ok(self.metas.get(&id).cloned())
        }

        fn set_meta(&mut self, id: u64, meta: &[u8]) -> Result<()> {
            self.metas.insert(id, meta.to_vec());
            Ok(())
        }

        fn metas(&mut self, ids: &[u64]) -> Result<Vec<Option<Vec<u8>>>> {
            Ok(ids.iter().map(|id| self.metas.get(id).cloned()).collect())
        }
    }

    /// A window whose extent does not cover the rows a layer still attends to is a miss, not an
    /// adoption: the metadata names the tokens it was written for, the wrapped ring does not hold
    /// them any more, and returning success would leave the kernel reading rows nobody wrote.
    #[test]
    fn a_stored_window_that_drops_a_layer_is_refused() {
        let be = infr_cpu::CpuBackend::new();
        let cfg = slot_cfg(0);
        let kv = filled_slot(&be, &cfg, false, MIN_PREFIX_TOKENS + 4);
        let id = live_window_id(3);
        let mut store = Damaged {
            drop_layer: Some(1),
            ..Default::default()
        };
        let window = window_of(&be, &cfg, &kv, id);
        let bytes = window.bytes();
        store.rows.insert(id, window);
        store.metas.insert(id, window_meta(&kv, bytes));
        let mut c = BlockCache::new(store, true);
        let mut fresh = SeamKv::for_test(&be, &cfg, 1024, false, 56, DType::F16).unwrap();
        let mut prompt = kv.cached.clone();
        prompt.push(9999);

        assert_eq!(c.hydrate(&be, &cfg, &mut fresh, &prompt, id).unwrap(), 0);
        assert!(fresh.cached.is_empty() && fresh.written_end == 0);
        assert_eq!((c.hydrated, c.hydrated_tokens), (0, 0));
    }

    /// A window written under other KV formats is a layout mismatch, not a stale prefix, and the
    /// slot must not take any of it.
    #[test]
    fn a_stored_window_in_other_kv_formats_is_refused() {
        let be = infr_cpu::CpuBackend::new();
        let cfg = slot_cfg(0);
        let mut c = cache();
        let kv = filled_slot(&be, &cfg, false, MIN_PREFIX_TOKENS + 4);
        let id = live_window_id(4);
        c.mirror_step(&be, &cfg, kv.view(), id, Some(&kv.cached))
            .unwrap();
        let mut prompt = kv.cached.clone();
        prompt.push(9999);

        let mut q8 = SeamKv::for_test(&be, &cfg, 1024, false, 56, DType::Q8_0).unwrap();
        assert_eq!(c.hydrate(&be, &cfg, &mut q8, &prompt, id).unwrap(), 0);
        assert!(q8.cached.is_empty() && q8.written_end == 0);
        // The same window still applies to a slot in the formats it was written with.
        let mut f16 = SeamKv::for_test(&be, &cfg, 1024, false, 56, DType::F16).unwrap();
        assert_eq!(
            c.hydrate(&be, &cfg, &mut f16, &prompt, id).unwrap(),
            kv.cached.len()
        );
    }

    /// A layer that fails mid-upload leaves the slot claiming a prefix its rows no longer match;
    /// the claim has to go, or a later request matching the old tokens reuses garbage.
    #[test]
    fn a_failed_hydration_clears_the_slots_claim() {
        let be = infr_cpu::CpuBackend::new();
        let cfg = slot_cfg(0);
        let kv = filled_slot(&be, &cfg, false, MIN_PREFIX_TOKENS + 4);
        let id = live_window_id(5);
        let mut store = Damaged {
            inflate: 8,
            ..Default::default()
        };
        let window = window_of(&be, &cfg, &kv, id);
        let bytes = window.bytes();
        store.rows.insert(id, window);
        store.metas.insert(id, window_meta(&kv, bytes));
        let mut c = BlockCache::new(store, true);
        let mut stale = SeamKv::for_test(&be, &cfg, 1024, false, 56, DType::F16).unwrap();
        stale.cached = tokens(9, 5);
        stale.written_end = 5;
        let mut prompt = kv.cached.clone();
        prompt.push(9999);

        assert!(c.hydrate(&be, &cfg, &mut stale, &prompt, id).is_err());
        assert!(stale.cached.is_empty() && stale.written_end == 0);
    }

    /// Live windows are exempt from eviction, so one whose slot this engine does not have would
    /// stay charged to a bounded store for good; opening drops it.
    #[test]
    fn a_live_window_no_slot_owns_is_dropped_at_open() {
        let be = infr_cpu::CpuBackend::new();
        let cfg = slot_cfg(0);
        let mut c = cache();
        let kv = filled_slot(&be, &cfg, false, MIN_PREFIX_TOKENS + 4);
        for slot in [0usize, 5] {
            c.mirror_step(&be, &cfg, kv.view(), live_window_id(slot), Some(&kv.cached))
                .unwrap();
        }

        assert_eq!(c.reserve_windows(1).unwrap(), 1);
        assert!(c.store.contains(live_window_id(0)));
        assert!(!c.store.contains(live_window_id(5)));
    }

    /// The reserved band only separates live windows from blocks if no hash can reach it.
    #[test]
    fn a_block_id_never_lands_on_a_reserved_extent() {
        for i in 0..1024u64 {
            let id = block_id(i, &[i as u32, 7]);
            assert!(id < BLOCK_ID_FLOOR, "{id:x}");
            assert!(!is_live_window(id), "{id:x}");
        }
    }

    /// A step rewrites the extent's metadata when the window's tokens change under the same count:
    /// a rewind that keeps the length would otherwise leave the metadata naming another
    /// conversation's tokens, and that is what a later process reads to decide whether to adopt a
    /// stored window at all.
    #[test]
    fn a_step_rewrites_the_metadata_when_the_tokens_change_under_the_same_count() {
        let be = infr_cpu::CpuBackend::new();
        let cfg = slot_cfg(0);
        let shared = std::sync::Arc::new(std::sync::Mutex::new(BlockCache::new(
            Box::new(RedbKv::open_memory(0, 1 << 20).unwrap()) as Box<dyn KvStore>,
            true,
        )));
        let window = std::sync::Arc::new(crate::seam::LiveWindow::new(shared.clone()));
        let mut kv = filled_slot(&be, &cfg, false, 3);
        let slot = 3;
        crate::seam::attach_mirror(&mut kv, &window, slot).unwrap();
        let id = live_window_id(slot);
        let mirror = kv.mirror.clone().expect("the slot mirrors");
        let named = || {
            let mut c = shared.lock().unwrap();
            let blob = c.store.meta(id).unwrap().expect("the window has metadata");
            decode_meta(&blob).unwrap().tokens
        };

        mirror.step(&be, &cfg, kv.view()).unwrap();
        assert_eq!(named(), kv.cached, "the first step names the window");

        kv.cached[1] ^= 1;
        mirror.step(&be, &cfg, kv.view()).unwrap();
        assert_eq!(named(), kv.cached, "the same count, different tokens");
    }
}
