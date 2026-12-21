//! Cross-conversation KV store, keyed in fixed-size token blocks.
//!
//! A prompt's K/V rows never change once written, so the rows one request materialized can seed
//! any later request that starts with the same tokens — a new conversation, an evicted slot, or a
//! different chat on the same model. The slot pool already reuses KV between its own slots
//! (`ParallelSeam::checkout` seeds from a free slot); this store is the same idea with the rows in
//! a chain of stores, so the reuse survives eviction and outlives the conversation that produced
//! it.
//!
//! Rows are stored per 128-token block, chained: a block's id hashes its predecessor's id with its
//! own tokens, so a block only matches at the position it was written at (rope makes rows
//! position-bound) and ten conversations sharing a system prompt keep ONE copy of it.
//!
//! The payoff is the prefill it skips: 8k of KV uploads over PCIe in about 0.12 s, while
//! re-prefilling the same tokens costs tens of seconds.

use crate::Config;
use anyhow::{anyhow, Result};
use infr_core::backend::Backend;
use infr_core::config::KvBackend;
use infr_core::{DType, Metadata, TensorInfo, WeightSource};
use std::collections::HashMap;

use super::{
    kv_tier::{
        decode_meta, encode_meta, BlockMeta, Bounded, BudgetedStore, DeviceKv, Fnv, KvRows,
        KvStore, RedbKv, SlotView, Tiered, WriteBehind, FORMATS_META_ID,
    },
    weights::SeamKv,
};

/// Tokens per stored block. Smaller blocks share more (a 600-token system prompt with two
/// different tails stores each half once) at the price of one download per new block.
pub(crate) const BLOCK_TOKENS: usize = 128;

/// Below this many shared tokens the upload costs more than re-prefilling them.
pub(crate) const MIN_PREFIX_TOKENS: usize = 256;

/// Chain id of a block: the previous block's id mixed with this block's tokens, kept below
/// [`FORMATS_META_ID`] so a hash can never land on the formats entry.
///
/// FNV-1a, not `DefaultHasher`: the ids are written to a store, so they must not change with the
/// toolchain. Every lookup also compares the token ids, so a collision costs a miss, and a
/// capture under a colliding id replaces the older block.
fn block_id(prev: u64, tokens: &[u32]) -> u64 {
    let mut h = Fnv::new();
    h.bytes(&prev.to_le_bytes());
    for t in tokens {
        h.bytes(&t.to_le_bytes());
    }
    h.0 % FORMATS_META_ID
}

/// Version of the [`store_key`] derivation; bump it so blocks keyed the old way become unreachable.
const KEY_NAMESPACE_VERSION: u64 = 4;

/// Namespace of a model's blocks: geometry, name, quantization and every tensor's name/dtype/shape;
/// two files agreeing on all of those yet holding different weights still collide.
pub(crate) fn store_key(model: &super::model::SeamModel) -> u64 {
    let w = model.gguf();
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
/// The length is `BLOCK_TOKENS` except for the tail of a captured prefix, which may be short.
/// A short block matches a prompt's corresponding tokens at any point now, not only at the
/// end: the rows it holds are keyed to its chain position, and a prompt that agrees with its
/// tokens up to the divergence point reuses exactly that many rows (the partial-block hit in
/// [`BlockCache::matched`]).
struct Entry {
    tokens: Vec<u32>,
    /// The rows' bytes, what `stats` reports.
    bytes: usize,
    /// The slot's write position when the block was captured (see [`BlockMeta::captured_end`]).
    captured_end: usize,
    /// Rows past the block's last token, on a chain's last block only (see
    /// [`BlockMeta::tail_rows`]).
    tail_rows: usize,
    /// The first logical row (relative to the whole captured prefix, not this block) whose
    /// rows this block still holds on a window layer: rows below it were recycled out of the
    /// ring before the capture. `0` when no window layer held the block short.
    /// [`usize::MAX`] when the entry predates meta v5 (the caller then derives the floor
    /// from `captured_end`).
    held_from: usize,
}

/// The prefix cache: a token index over content-addressed block extents in `S`.
///
/// Rows are kept per 128-token block, chained: a block's id hashes its predecessor's id with its
/// own tokens, so a block only matches at the position it was written at (rope makes rows
/// position-bound) and ten conversations sharing a system prompt keep one copy of it.
///
/// A model whose cache carries state its rows do not (`Config::has_unrewindable_state`: a
/// recurrent layer, a DeepSeek V4 compressor ring) is never captured or restored: the rows alone
/// would resume without the state that produced them.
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
    /// Restores that read rows from the store, and the tokens they read.
    pub(crate) restores: u64,
    pub(crate) restored_tokens: u64,
    pub(crate) captures: u64,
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
            restores: 0,
            restored_tokens: 0,
            captures: 0,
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
        let ids: Vec<u64> = match self.store.extents() {
            Ok(ids) => ids
                .into_iter()
                .filter(|id| *id != FORMATS_META_ID)
                .collect(),
            Err(e) => {
                tracing::warn!(error = %e, "kv store: listing the saved extents failed");
                return;
            }
        };
        let metas = match self.store.metas(&ids) {
            Ok(metas) => metas,
            Err(e) => {
                tracing::warn!(error = %e, "kv store: reading the saved index entries failed");
                return;
            }
        };
        let mut dropped = 0u64;
        for (id, meta) in ids.into_iter().zip(metas) {
            let Some(blob) = meta else { continue };
            match decode_meta(&blob) {
                Ok(m) => {
                    self.index.insert(
                        id,
                        Entry {
                            tokens: m.tokens,
                            bytes: m.bytes,
                            captured_end: m.captured_end,
                            tail_rows: m.tail_rows,
                            held_from: m.held_from,
                        },
                    );
                }
                Err(e) => {
                    dropped += 1;
                    tracing::warn!(id, error = %e, "kv store: dropped a block's bad index entry")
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

    /// Store block `id`'s rows and index it, replacing any block under the same id. `rows` may
    /// hold more than the block's tokens: a chain's last block also carries the rows a prefill
    /// wrote past them.
    fn insert(
        &mut self,
        id: u64,
        tokens: Vec<u32>,
        rows: KvRows,
        captured_end: usize,
        held_from: usize,
    ) -> Result<()> {
        let bytes = rows.bytes();
        let tail_rows = rows.rows.saturating_sub(tokens.len());
        self.store.put(id, 0, rows)?;
        self.index.insert(
            id,
            Entry {
                tokens,
                bytes,
                captured_end,
                tail_rows,
                held_from,
            },
        );
        self.write_meta(id)
    }

    /// Persist the block's index entry beside its extent.
    fn write_meta(&mut self, id: u64) -> Result<()> {
        let Some(entry) = self.index.get(&id) else {
            return Ok(());
        };
        let blob = encode_meta(&BlockMeta {
            tokens: entry.tokens.clone(),
            bytes: entry.bytes,
            captured_end: entry.captured_end,
            tail_rows: entry.tail_rows,
            held_from: entry.held_from,
        });
        self.store.set_meta(id, &blob)
    }

    fn drop_entry(&mut self, id: u64) {
        if self.index.remove(&id).is_none() {
            return;
        }
        if let Err(e) = self.store.remove(id) {
            tracing::warn!(error = %e, "kv store: dropping a block's extent failed");
        }
    }

    fn clear(&mut self) {
        let ids: Vec<u64> = self.index.keys().copied().collect();
        for id in ids {
            self.drop_entry(id);
        }
    }

    /// Whether the store holds block `id` with exactly `tokens`.
    fn find(&self, id: u64, tokens: &[u32]) -> bool {
        self.index.get(&id).is_some_and(|e| e.tokens == tokens)
    }

    /// Walk `prompt` block by block; return the tokens covered by the leading stored run and the
    /// ids of the blocks that cover them.
    ///
    /// Whole blocks match first, as before. When a full block misses, the walk falls back to
    /// the longest stored block chained after the same predecessor whose tokens are a prefix
    /// of the prompt's remaining window -- including a block longer than the window, matched
    /// partially. That is the fork case: two conversations sharing a system prompt diverge
    /// inside a block (at token 710 of block 5, say), and the rows up to the divergence are
    /// identical because KV rows are position-bound but otherwise independent of what follows.
    /// The walk then stops: the prompt has diverged from every stored chain at that point, so
    /// no later block can match either.
    ///
    /// `hits` always holds whole stored blocks; when the walk ends on a partial match the
    /// last hit's entry covers more tokens than the prompt reuses, and `restore` reads only
    /// the matched prefix of its rows.
    fn matched(&mut self, prompt: &[u32]) -> (usize, Vec<u64>) {
        let mut id = 0u64;
        let mut n = 0usize;
        let mut hits = Vec::new();
        while n < prompt.len() {
            let len = BLOCK_TOKENS.min(prompt.len() - n);
            let Some((next, take)) = self.longest_block(id, &prompt[n..n + len]) else {
                // No whole block: a stored block chained here may still share a leading
                // prefix with the prompt (the forked-conversation case). Take the longest
                // such prefix and stop -- the token after it differs from every stored
                // chain, so nothing further down can match.
                match self.partial_block(id, &prompt[n..]) {
                    Some((bid, take)) if take > 0 => {
                        hits.push(bid);
                        n += take;
                    }
                    _ => {}
                }
                break;
            };
            // A short whole match (`take < len`) is a chain's tail: nothing is chained
            // after it, so the walk ends here either way -- but a *different* block
            // chained after the same predecessor may share more of the prompt before
            // diverging than the tail covers. Take whichever reaches further.
            if take < len {
                let (bid, btake) = match self.partial_block(id, &prompt[n..]) {
                    Some((pid, ptake)) if ptake > take => (pid, ptake),
                    _ => (next, take),
                };
                hits.push(bid);
                n += btake;
                break;
            }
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
            if self.store.contains(id) {
                return Some((id, len));
            }
            // The store evicted it: drop the dead entry.
            self.index.remove(&id);
        }
        None
    }

    /// The longest leading run `window` shares with a stored block chained after `prev`, and
    /// that block's id -- the partial-block hit for a prompt that forks a stored conversation
    /// inside a block.
    ///
    /// Candidates are the stored blocks whose id is `block_id(prev, tokens)` for some token
    /// list: unknowable without their tokens, so this scans the index for entries chained
    /// after `prev`. The chain predecessor is not stored in an entry, so candidates are
    /// filtered by `block_id(prev, entry.tokens) == id` -- one hash per entry, no store
    /// call until one hits. The shared run is then the common prefix of the entry's tokens
    /// and `window`, capped at the block length.
    ///
    /// Only invoked when no whole block matched at this position, so the scan runs at most
    /// once per restore, at the divergence point. An evicted candidate is dropped and the
    /// next-best sharing block (a shorter tail chained after the same `prev`) still counts.
    fn partial_block(&mut self, prev: u64, window: &[u32]) -> Option<(u64, usize)> {
        let mut best: Option<(u64, usize)> = None;
        let ids: Vec<u64> = self.index.keys().copied().collect();
        for id in ids {
            let Some(entry) = self.index.get(&id) else {
                continue;
            };
            if block_id(prev, &entry.tokens) != id {
                continue;
            }
            let take = entry
                .tokens
                .iter()
                .zip(window.iter())
                .take_while(|(a, b)| a == b)
                .count();
            if take == 0 {
                continue;
            }
            if self.store.contains(id) {
                if best.is_none_or(|(_, b)| take > b) {
                    best = Some((id, take));
                }
            } else {
                // The store evicted it: drop the dead entry and keep looking -- a shorter
                // tail chained after the same predecessor may still share a prefix.
                self.index.remove(&id);
            }
        }
        best
    }

    /// Copy the longest stored run of blocks into `kv` (a device upload per layer per run of
    /// present rows) and mark those tokens materialized. Returns the number of tokens restored.
    ///
    /// The run may end inside a block (a prompt forked from a stored conversation mid-block):
    /// only the matched prefix of that block's rows is read, and the rows past the match --
    /// including any tail -- are left behind, because they belong to tokens this prompt does
    /// not have.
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
        if !self.enabled() || cfg.has_unrewindable_state() {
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
        // The slot already holds at least this much of the prompt: nothing to gain, and
        // overwriting it would shorten what the slot can reuse.
        if kv.prefix_score(prompt) >= p {
            return Ok(0);
        }
        let ring = kv.window_ring_rows(be, cfg);
        // `keep` holds every matched block whole plus, when the match ends inside a block,
        // that block read only up to the match. `partial` is the matched tail inside the
        // last kept block (0 when the match ends on a boundary or at a short tail).
        let len = |id: &u64| self.index[id].tokens.len();
        let mut keep: Vec<u64> = Vec::new();
        let mut n = 0usize;
        let mut partial = 0usize;
        for id in hits {
            let blen = len(&id);
            if n + blen <= p {
                n += blen;
                keep.push(id);
            } else if p > n {
                partial = p - n;
                keep.push(id);
                n = p;
            } else {
                break;
            }
        }
        if n < MIN_PREFIX_TOKENS {
            return Ok(0);
        }
        // The last block of a chain carries the rows a prefill wrote past its tokens, so the ring
        // a restore rebuilds ends where the captured slot's did, not at the match -- but only
        // when the prompt actually continues that chain (matched the block whole). A partial
        // match ends at its own tokens: its tail belongs to a conversation this prompt forked
        // away from, and claiming it would seed the ring with rows past the divergence.
        let tail = if partial == 0 {
            keep.last().map_or(0, |id| self.index[id].tail_rows)
        } else {
            0
        };
        let claimed = n + tail;
        // A ring holds only the rows it had when its block was captured, so a match that ends
        // below that floor would seed the window with rows from a conversation that is gone: the
        // answer is a miss, and the index can give it before a block is read.
        if let Some(ring) = ring {
            let want = claimed.saturating_sub(ring);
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
        for (i, id) in keep.iter().enumerate() {
            // Only the chain's last block may carry a tail past its tokens, and only a
            // whole match claims it (`tail` above). Every block is READ whole -- its
            // tokens plus any tail -- even when the match ends inside the last block:
            // a tiered store promotes a read-from-row-0 extent into its fast tier, and
            // promoting only the matched prefix would replace the fast copy with a
            // truncated extent whose later full read then fails. The partial case slices
            // the matched prefix out of the whole block instead (at most one block's
            // upload beyond the match, against a whole re-prefill saved).
            let entry = &self.index[id];
            let whole = entry.tokens.len() + entry.tail_rows;
            let want = if partial > 0 && i + 1 == keep.len() {
                partial
            } else {
                whole
            };
            if want == whole {
                match self.store.get(*id, 0..whole, &mut rows) {
                    Ok(true) => {}
                    Ok(false) => return Ok(0),
                    Err(e) => {
                        // A damaged extent is a cache miss, never a failed request.
                        tracing::warn!(id, error = %e, "kv store: dropping an unreadable block");
                        self.drop_entry(*id);
                        return Ok(0);
                    }
                }
            } else {
                let mut hit = KvRows::default();
                match self.store.get(*id, 0..whole, &mut hit) {
                    Ok(true) => {}
                    Ok(false) => return Ok(0),
                    Err(e) => {
                        tracing::warn!(id, error = %e, "kv store: dropping an unreadable block");
                        self.drop_entry(*id);
                        return Ok(0);
                    }
                }
                match rows.append(&hit, 0..want) {
                    Ok(()) => {}
                    Err(e) => {
                        tracing::warn!(id, error = %e, "kv store: dropping an unreadable block");
                        self.drop_entry(*id);
                        return Ok(0);
                    }
                }
            }
        }
        // What the store actually answered, rows past the match included. A tail captured under a
        // longer context than this slot has is a miss, not a failed upload.
        let written = rows.rows;
        if written > kv.max_ctx {
            return Ok(0);
        }
        // Every row attention will read must be there: a window layer keeps only the newest rows
        // it has, and a restore that cannot fill that window must re-prefill instead.
        for l in 0..cfg.n_layer {
            if cfg.is_recurrent_layer(l) {
                continue;
            }
            let need = kv.row_layout(be, cfg, l).oldest_resident(written)..written;
            if !need.is_empty() && !rows.layers.get(l).is_some_and(|r| r.covers(need.clone())) {
                tracing::debug!(layer = l, need = ?need, "kv store: the stored blocks miss the window");
                return Ok(0);
            }
        }
        // The slot's rows are about to stop matching its tokens, so it claims none until the
        // upload has landed.
        kv.reset();
        if let Err(e) = DeviceKv::new(SLOT, be, cfg, kv).put(SLOT, 0, rows) {
            kv.reset();
            return Err(e);
        }
        self.restores += 1;
        self.restored_tokens += n as u64;
        // A partial match's `written` is the match itself (its tail was not read), so the
        // slot's write position lands exactly at the divergence; the runner prefills from
        // there on the prompt's own tokens.
        kv.written_end = written;
        kv.cached = prompt[..n].to_vec();
        tracing::debug!(
            tokens = n,
            written,
            elapsed_ms = started.elapsed().as_millis() as i64,
            "kv store: restore filled the window"
        );
        Ok(n)
    }

    /// The floor below which a window layer held nothing when `entry` was captured: the first
    /// logical row (relative to the captured prefix) whose rows the block still holds.
    ///
    /// Meta v5 records it directly (`held_from`, set at capture from the rows actually held).
    /// A v4 entry records 0 there, and the floor is derived the way it always was: the ring
    /// kept `written - ring .. written` at capture, and `written` is `captured_end` -- so the
    /// floor is `captured_end - ring`, floored at the block's own start (a block captured
    /// before the ring wrapped holds everything, and the derivation must not invent a gap
    /// below its first row). `block_start` is the logical position of the block's first
    /// token in its chain.
    fn held_floor(&self, entry: &Entry, block_start: usize, ring: usize) -> usize {
        if entry.held_from != usize::MAX {
            return entry.held_from;
        }
        entry.captured_end.saturating_sub(ring).max(block_start)
    }

    /// Whether the chain holds the rows a window layer reads once `kv` claims `claimed` rows:
    /// the ring's window starts at `claimed - ring`, and a block keeps nothing from below the
    /// floor its own capture left. The chain is captured front to back, so the block the
    /// window starts in carries the highest floor of the blocks the window touches; the
    /// layers' own answer is checked again once the rows are in hand.
    ///
    /// Every block overlapping `[want, claimed)` must hold its slice of the window:
    /// `held_from(block) <= max(want, block_start)`. Checking only the block containing
    /// `want` was enough when a whole chain came from one capture (one ring floor,
    /// monotone along the chain); entries from different captures -- a chain extended
    /// by a later capture, a partial hit ending inside a block captured under a longer
    /// tail -- need not be monotone, so each overlapping block answers for itself. Still
    /// index-only: no block is read to decide it.
    fn seeds_window(&self, keep: &[u64], want: usize, ring: usize) -> bool {
        let mut start = 0usize;
        for id in keep {
            let len = self.index[id].tokens.len();
            let end = start + len;
            if end > want {
                let floor = self.held_floor(&self.index[id], start, ring);
                if floor > want.max(start) {
                    return false;
                }
            }
            start = end;
        }
        true
    }

    /// Capture `kv`'s first `upto` rows as reusable blocks. Returns the token count kept.
    ///
    /// Blocks already stored are skipped, so a conversation that extends its own prefix keeps only
    /// the new suffix.
    pub(crate) fn capture(
        &mut self,
        be: &dyn Backend,
        cfg: &Config,
        kv: &SeamKv,
        upto: usize,
    ) -> Result<usize> {
        self.capture_slot(be, cfg, kv.view(), &kv.cached, upto, true)
    }

    /// Write-through capture: store every complete block of `tokens` whose `rows` KV rows are
    /// live on the slot, without waiting for the turn to end or storing a short tail. Safe at a
    /// point where every layer has written rows `0..rows` (a chunk boundary or decode step), so a
    /// concurrent or later request can restore the prefix while this one is still generating.
    pub(crate) fn capture_progress(
        &mut self,
        be: &dyn Backend,
        cfg: &Config,
        slot: SlotView<'_>,
        tokens: &[u32],
        rows: usize,
    ) -> Result<usize> {
        self.capture_slot(be, cfg, slot, tokens, rows, false)
    }

    fn capture_slot(
        &mut self,
        be: &dyn Backend,
        cfg: &Config,
        slot: SlotView<'_>,
        token_stream: &[u32],
        upto: usize,
        with_tail: bool,
    ) -> Result<usize> {
        if !self.enabled() || cfg.has_unrewindable_state() {
            return Ok(0);
        }
        let p = upto.min(token_stream.len()).min(slot.max_ctx);
        if p < MIN_PREFIX_TOKENS {
            return Ok(0);
        }
        if self.k_fmt != slot.k_fmt || self.v_fmt != slot.v_fmt {
            self.clear();
            self.k_fmt = slot.k_fmt;
            self.v_fmt = slot.v_fmt;
        }
        if self.formats_saved != Some((self.k_fmt, self.v_fmt)) {
            if let Some(blob) = encode_formats(self.k_fmt, self.v_fmt) {
                self.store.set_meta(FORMATS_META_ID, &blob)?;
                self.formats_saved = Some((self.k_fmt, self.v_fmt));
            }
        }
        let p = if with_tail { p } else { p - p % BLOCK_TOKENS };
        if p < BLOCK_TOKENS {
            return Ok(0);
        }
        let tokens = &token_stream[..p];
        let mut id = 0u64;
        let mut start = 0usize;
        let mut last = 0usize;
        let mut missing: Vec<(usize, usize, u64)> = Vec::new();
        while start < p {
            let len = BLOCK_TOKENS.min(p - start);
            id = block_id(id, &tokens[start..start + len]);
            // Keep the chain complete from token 0: a block whose ring rows were recycled is
            // still stored (with its tokens and any full-attention rows), so `matched` can walk
            // across it.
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
        let written = slot.rows.max(slot.cached).min(slot.max_ctx);
        let tail = if with_tail && p == slot.cached {
            written.saturating_sub(p)
        } else {
            0
        };
        if missing.is_empty() && tail == 0 {
            return Ok(0);
        }
        // One download per layer from the first new block; blocks already stored in between are
        // read and dropped, and rows a ring recycled come back absent.
        let from = missing.first().map_or(last, |m| m.0);
        let end = p + tail;
        let started = std::time::Instant::now();
        let mut all = KvRows::default();
        DeviceKv::from_view(SLOT, be, cfg, slot).get(SLOT, from..end, &mut all)?;
        for (start, len, id) in &missing {
            // The chain's last block is written below, with the rows past its tokens.
            if tail > 0 && *start == last {
                continue;
            }
            let mut rows = KvRows::default();
            rows.append(&all, start - from..start - from + len)?;
            let block = tokens[*start..*start + *len].to_vec();
            self.insert(
                *id,
                block,
                rows,
                written,
                held_from(cfg, &all, from, *start, *len),
            )?;
        }
        // The chain's last block carries the rows past its tokens, so a restore can rebuild the
        // ring whole. Stored even when the block itself was already there: it gains the tail.
        if tail > 0 {
            let mut rows = KvRows::default();
            rows.append(&all, last - from..end - from)?;
            self.insert(
                id,
                tokens[last..].to_vec(),
                rows,
                written,
                held_from(cfg, &all, from, last, end - last),
            )?;
        }
        self.captures += 1;
        if with_tail {
            tracing::info!(
                rows = p,
                blocks = missing.len(),
                bytes = all.bytes(),
                elapsed_ms = started.elapsed().as_millis() as i64,
                "kv store: saved a prefix"
            );
        } else {
            tracing::debug!(
                rows = p,
                blocks = missing.len(),
                bytes = all.bytes(),
                elapsed_ms = started.elapsed().as_millis() as i64,
                "kv store: wrote a prefix block"
            );
        }
        Ok(p)
    }
}

/// The first logical row a block's window layers still held in `all` (read starting at `from`):
/// the start of each window layer's first run intersecting `[start, start + len)`, and the
/// maximum over window layers (the first row held on *every* window layer). A block whose window
/// layers hold nothing in range gets `start + len`; full-attention layers do not lower the floor,
/// and with no window layer the floor is the block's start.
fn held_from(cfg: &Config, all: &KvRows, from: usize, start: usize, len: usize) -> usize {
    let mut floor = start;
    let mut any_swa = false;
    for (l, layer) in all.layers.iter().enumerate() {
        if !cfg.is_swa_layer(l) {
            continue;
        }
        any_swa = true;
        let mut first = start + len;
        for run in &layer.runs {
            let s = run.start.max(start - from);
            let e = run.end.min(start - from + len);
            if s < e {
                first = first.min(from + s);
            }
        }
        floor = floor.max(first.min(start + len));
    }
    if any_swa {
        floor
    } else {
        start
    }
}

/// The store `[[kv.block]]` declares: one backend per entry, fastest first, folded so an eviction
/// from one entry demotes into the next and a read promotes back up. `None` when the cache is off.
/// A block store that cannot be opened costs only that store: log and keep the rest. A malformed
/// list is an error.
pub(crate) fn prefix_store_for(
    ec: &crate::EngineConfig,
    key: u64,
) -> anyhow::Result<Option<Box<dyn KvStore>>> {
    ec.kv.check().map_err(|e| anyhow!("{e}"))?;
    let blocks = &ec.kv.block;
    if blocks.is_empty() {
        tracing::debug!("kv store: no [[kv.block]] entries; the prefix cache is off");
        return Ok(None);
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
                // `KvCfg::check` refuses a redis entry above another one, so this is a caller that
                // skipped it.
                #[cfg(feature = "kv-redis")]
                Opened::Plain(_) => anyhow::bail!(
                    "kv store: kv.block.{i} ({}) cannot sit above another store, because it does \
                     not evict; declare the bounded store first",
                    block.describe()
                ),
            },
            None => {
                let slow: Box<dyn KvStore> = match opened {
                    Opened::Budgeted(store) => Box::new(Bounded::new(store)),
                    #[cfg(feature = "kv-redis")]
                    Opened::Plain(store) => store,
                };
                // This is the slowest tier, and everything above it demotes into it: put its
                // writes on a worker thread so a disk write never holds up the request. A lone
                // entry has nothing above it, so it stays direct.
                if blocks.len() > 1 {
                    match WriteBehind::new(slow) {
                        Ok(behind) => Some(Box::new(behind) as Box<dyn KvStore>),
                        Err(e) => {
                            tracing::warn!(error = %e, "kv store: no write-behind thread; dropping the slowest store");
                            None
                        }
                    }
                } else {
                    Some(slow)
                }
            }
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
    #[cfg(feature = "kv-redis")]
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
        KvBackend::Redis => open_redis(block, key),
    }
}

#[cfg(feature = "kv-redis")]
fn open_redis(block: &infr_core::config::KvBlock, key: u64) -> anyhow::Result<Opened> {
    if block.path.is_some() {
        return Err(anyhow!(
            "a redis block store is named by `url`, and `path` belongs to a redb one"
        ));
    }
    let url = block
        .url
        .as_deref()
        .ok_or_else(|| anyhow!("a redis block store needs a `url`"))?;
    super::kv_tier::RedisKv::connect(url, key)
        .map(|store| Opened::Plain(Box::new(store)))
        .map_err(|e| anyhow!("{}: {e}", infr_core::config::redact_url(url)))
}

#[cfg(not(feature = "kv-redis"))]
fn open_redis(_block: &infr_core::config::KvBlock, _key: u64) -> anyhow::Result<Opened> {
    Err(anyhow!(
        "a redis block store needs a build with the `kv-redis` feature"
    ))
}

/// The device slot's extent id inside [`DeviceKv`] while the cache reads or writes it.
const SLOT: u64 = 0;

#[cfg(test)]
#[path = "kv_store_tests.rs"]
mod tests;
