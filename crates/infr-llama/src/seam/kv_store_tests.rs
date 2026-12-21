use super::*;
use crate::seam::kv_tier::{decode_rows, encode_rows, LayerRows};
use crate::seam::rows::{read_rows, write_rows};
use infr_core::MetaValue;
use std::path::Path;

type Cache = BlockCache<RedbKv>;

/// A cache over redb's in-memory backend.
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

/// Index the chain for `tokens` as if it had just been captured, each block counted as `bytes`.
/// Returns the block ids.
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
        s.insert(id, block.to_vec(), rows, tokens.len(), n).unwrap();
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
    // Diverging inside the second block still matches up to the divergence (partial hit).
    assert_eq!(s.matched(&diverged).0, 150);
}

/// A prompt forked from a stored conversation inside a block reuses every row up to the
/// divergence -- not just the whole blocks before it. This is the partial-block hit: the
/// block straddling the fork is matched partially, and the walk stops there.
#[test]
fn matched_takes_a_partial_block_at_a_fork() {
    // Stored chain: 6 blocks (the last short at 60). The fork shares 700 tokens with it
    // (diverges 10 tokens into block 5, which spans 640..768) then runs its own way.
    let stored = tokens(3, 700);
    let mut s = cache();
    let ids = seed(&mut s, &stored, 1);
    let mut fork = stored.clone();
    fork[650] = 99;
    fork.extend(tokens(4, 100));
    assert_eq!(s.matched(&fork).0, 650);
    // Five whole blocks plus the straddling block (640..768), matched partially to 650.
    assert_eq!(s.matched(&fork).1, ids[..6]);
    // The fork continues past the stored tail: still stops at the divergence point.
    let mut cont = stored.clone();
    cont.extend(tokens(5, 40));
    assert_eq!(s.matched(&cont).0, 700);
    // A fork inside the first block shares nothing whole.
    let mut early = tokens(3, 300);
    early[5] = 99;
    assert_eq!(s.matched(&early).0, 5);
}

/// Two chains fork after the same predecessor: one ends in a 60-token tail, the other
/// continues with a full block. A prompt following the longer chain past the tail's end
/// takes the partial hit on the longer block, not the whole short tail.
#[test]
fn matched_prefers_the_longer_partial_block_over_a_short_tail() {
    let a = tokens(3, 700); // five blocks + a 60-token tail at 640..700
    let mut b = a[..640].to_vec();
    b.extend(tokens(4, 160)); // a full block at 640..768, then a tail
    let mut s = cache();
    seed(&mut s, &a, 1);
    seed(&mut s, &b, 1);
    // Follows B to token 740 (100 into its block), then diverges.
    let mut prompt = b[..740].to_vec();
    prompt.push(99); // diverges at token 740, 100 into B's block
    prompt.extend(tokens(5, 40));
    assert_eq!(s.matched(&prompt).0, 740);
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
fn formats_load_from_the_store() {
    let mut store = RedbKv::open_memory(0, 1 << 20).unwrap();
    let blob = encode_formats(DType::Q8_0, DType::F16).unwrap();
    store.set_meta(FORMATS_META_ID, &blob).unwrap();
    assert_eq!(decode_formats(&blob), Some((DType::Q8_0, DType::F16)));
    let cache = BlockCache::new(store, true);
    assert_eq!((cache.k_fmt, cache.v_fmt), (DType::Q8_0, DType::F16));
}

/// The chain id must not move with the toolchain: it is the key of every block in a lower store,
/// so a hash change would silently turn every stored prefix into a miss.
#[test]
fn block_ids_are_stable_across_releases() {
    assert_eq!(block_id(0, &[1, 2, 3]), 0x973d_5966_9a25_a835);
}

/// The formats entry only stays out of the extent namespace if no hash can reach it.
#[test]
fn a_block_id_never_lands_on_the_formats_entry() {
    for i in 0..1024u64 {
        let id = block_id(i, &[i as u32, 7]);
        assert!(id < FORMATS_META_ID, "{id:x}");
    }
}

#[cfg(feature = "kv-redis")]
#[test]
#[ignore = "needs a throwaway Redis/Valkey in INFR_TEST_REDIS_URL"]
fn a_redis_store_round_trips_extents_and_metas() {
    let url = std::env::var("INFR_TEST_REDIS_URL").expect("set INFR_TEST_REDIS_URL");
    let key = 0x1234_5678_9abc_def0 ^ u64::from(std::process::id());
    let mut store = crate::seam::kv_tier::RedisKv::connect(&url, key).expect("connect");
    for id in store.extents().expect("list") {
        store.remove(id).expect("clear");
    }
    let a = KvRows::whole(3, vec![vec![1; 6]], vec![vec![4; 3]]);
    let b = KvRows::whole(6, vec![vec![6; 12]], vec![vec![8; 6]]);
    store.put(11, 0, a.clone()).unwrap();
    store.put(22, 0, b.clone()).unwrap();
    store.set_meta(11, b"three").unwrap();
    store.set_meta(22, b"six").unwrap();
    assert_eq!(store.extents().unwrap(), vec![11, 22]);
    assert_eq!(store.meta(11).unwrap().as_deref(), Some(&b"three"[..]));

    let mut got = KvRows::default();
    assert!(store.get(22, 0..6, &mut got).unwrap());
    assert_eq!(got.layers, b.layers);

    store.remove(11).unwrap();
    assert_eq!(store.extents().unwrap(), vec![22]);
    assert!(!store.contains(11));
    let mut gone = KvRows::default();
    assert!(!store.get(11, 0..3, &mut gone).unwrap());
    store.remove(22).unwrap();
    assert!(store.extents().unwrap().is_empty());
}

#[test]
fn the_rows_codec_keeps_partial_layers() {
    let mut split = KvRows::whole(3, vec![vec![1; 6]], vec![vec![2; 3]]);
    split.layers.push(LayerRows {
        k: vec![3; 4],
        v: vec![4; 2],
        runs: vec![0..1, 2..3],
    });
    let blob = encode_rows(0, &split);
    let (first, got) = decode_rows(&blob).unwrap();
    assert_eq!(first, 0);
    assert_eq!(got.rows, 3);
    assert_eq!(got.layers[1].runs, vec![0..1, 2..3]);
    assert_eq!(got.layers[1].k, split.layers[1].k);

    // A flipped byte fails the checksum instead of decoding as other rows.
    let mut bad = blob.clone();
    bad[20] ^= 1;
    assert!(decode_rows(&bad).is_err());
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
fn a_file_that_is_not_a_database_is_refused() {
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
    assert!(t.slow().contains(1), "and landed in the slow store");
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

/// A promotion must not leave the fast store over budget: the read that just happened stays, and
/// whatever became least recently used goes down.
#[test]
fn a_promotion_settles_the_fast_store() {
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

/// The index entry travels with the rows: a promoted block carries the meta that names its tokens
/// up with it, so a start that loads the fast store alone still finds the block.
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
/// `--set kv.block=redb` builds; a field that belongs to the other backend is refused instead of
/// ignored.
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

/// No `[[kv.block]]` keeps the prefix cache off; one entry turns it on.
#[test]
fn the_cache_is_on_only_with_a_block_entry() {
    assert!(prefix_store_for(&engine_with(Vec::new()), 7)
        .unwrap()
        .is_none());
    let redb = block_of(KvBackend::Redb, Some(1 << 20));
    assert!(prefix_store_for(&engine_with(vec![redb]), 7)
        .unwrap()
        .is_some());
}

/// A malformed block list is an error rather than a dropped store.
#[test]
fn a_misplaced_or_malformed_block_is_an_error() {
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
    assert!(err.to_string().contains("kv.block.0"), "{err}");
}

/// Without the `kv-redis` feature a redis entry names the feature instead of silently opening
/// nothing.
#[cfg(not(feature = "kv-redis"))]
#[test]
fn a_redis_entry_without_the_feature_names_it() {
    let redis = infr_core::config::KvBlock {
        url: Some("redis://127.0.0.1:1/0".into()),
        ..block_of(KvBackend::Redis, None)
    };
    let Err(err) = open_block(&redis, 7) else {
        panic!("a redis store opened in a build without the client")
    };
    assert!(err.to_string().contains("kv-redis"), "{err}");
}

/// A block rewritten while an older copy sits below it must not leave that copy behind: the next
/// start would load the stale rows.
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
fn filled_slot_to(be: &dyn Backend, cfg: &Config, ring: bool, n: usize, written: usize) -> SeamKv {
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

fn fresh(be: &dyn Backend, cfg: &Config, ring: bool) -> SeamKv {
    SeamKv::for_test(be, cfg, 1024, ring, 56, DType::F16).unwrap()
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

    let mut dst = fresh(&be, &cfg, false);
    assert_eq!(s.restore(&be, &cfg, &mut dst, &src.cached).unwrap(), 300);
    assert_eq!(dst.cached, src.cached);
    assert_eq!((s.restores, s.restored_tokens), (1, 300));
    assert_slot_rows(&be, &cfg, &dst, 300);
}

/// A prompt forked from the stored conversation inside a block restores exactly the shared
/// leading tokens: the partial block's rows past the divergence are not read, and the slot
/// claims the fork point as its write position so the runner prefills only the suffix.
#[test]
fn a_forked_prompt_restores_the_shared_leading_rows() {
    let be = infr_cpu::CpuBackend::new();
    let cfg = slot_cfg(0);
    let src = filled_slot(&be, &cfg, false, 700);
    let mut s = cache();
    assert_eq!(s.capture(&be, &cfg, &src, 700).unwrap(), 700);

    // Diverges at token 650, inside the block spanning 640..768.
    let mut fork = src.cached.clone();
    fork[650] = 99;
    fork.extend(tokens(4, 50));
    let mut dst = fresh(&be, &cfg, false);
    assert_eq!(s.restore(&be, &cfg, &mut dst, &fork).unwrap(), 650);
    assert_eq!(dst.cached, fork[..650]);
    assert_eq!(dst.written_end, 650);
    assert_eq!((s.restores, s.restored_tokens), (1, 650));
    assert_slot_rows(&be, &cfg, &dst, 650);

    // A fork that shares less than the restore floor is still a miss: 200 < 256.
    let mut early = src.cached.clone();
    early[200] = 99;
    let mut dst = fresh(&be, &cfg, false);
    assert_eq!(s.restore(&be, &cfg, &mut dst, &early).unwrap(), 0);
    assert!(dst.cached.is_empty());
}

/// Write-through capture stores complete blocks as soon as their rows materialize, so a later
/// request can restore the prefix while the capturing turn is still running; it stores no short
/// tail until the turn-end capture.
#[test]
fn progress_capture_stores_complete_blocks_incrementally() {
    let be = infr_cpu::CpuBackend::new();
    let cfg = slot_cfg(0);
    let src = filled_slot(&be, &cfg, false, 700);
    let stream = src.cached.clone();
    let mut s = cache();
    assert_eq!(
        s.capture_progress(&be, &cfg, src.view(), &stream, 400)
            .unwrap(),
        384
    );
    assert_eq!(s.index.len(), 3, "three full blocks, no short tail");
    assert!(s.index.values().all(|e| e.tokens.len() == BLOCK_TOKENS));

    // A fork inside the next block restores the three stored blocks now.
    let mut fork = stream.clone();
    fork[450] = 99;
    let mut dst = fresh(&be, &cfg, false);
    assert_eq!(s.restore(&be, &cfg, &mut dst, &fork).unwrap(), 384);
    assert_eq!(dst.cached, fork[..384]);
    assert_slot_rows(&be, &cfg, &dst, 384);

    // Once the row stream reaches 512 the fourth block is stored and the same fork takes its
    // partial hit up to the divergence.
    assert_eq!(
        s.capture_progress(&be, &cfg, src.view(), &stream, 512)
            .unwrap(),
        512
    );
    assert_eq!(s.index.len(), 4);
    let mut dst = fresh(&be, &cfg, false);
    assert_eq!(s.restore(&be, &cfg, &mut dst, &fork).unwrap(), 450);
    assert_eq!(dst.cached, fork[..450]);
    assert_slot_rows(&be, &cfg, &dst, 450);

    // Re-capturing a prefix already stored writes nothing.
    assert_eq!(
        s.capture_progress(&be, &cfg, src.view(), &stream, 512)
            .unwrap(),
        0
    );
    assert_eq!(s.index.len(), 4);

    // The turn-end capture adds the short tail the write-through pass left out.
    assert_eq!(s.capture(&be, &cfg, &src, 700).unwrap(), 700);
    assert!(s.index.values().any(|e| e.tokens.len() == 60));
}

/// Write-through capture on a sliding-window model records the block floors at the position its
/// rows were read at, so a later request extends the prefix and restores its whole window.
#[test]
fn progress_capture_restores_a_ring_window() {
    let be = infr_cpu::CpuBackend::new();
    let cfg = slot_cfg(200);
    let src = filled_slot(&be, &cfg, true, 512);
    let stream = src.cached.clone();
    let mut s = cache();
    assert_eq!(
        s.capture_progress(&be, &cfg, src.view(), &stream, 512)
            .unwrap(),
        512
    );
    let mut cont = stream.clone();
    cont.extend(tokens(9, 16));
    let mut dst = fresh(&be, &cfg, true);
    assert_eq!(s.restore(&be, &cfg, &mut dst, &cont).unwrap(), 512);
    assert_eq!(dst.cached, stream);
    for side in 0..2 {
        for l in 0..2 {
            let from = dst.row_layout(&be, &cfg, l).oldest_resident(512);
            let want: Vec<u8> = (from..512).flat_map(|r| row_data(l, side, r)).collect();
            assert_eq!(
                read_side(&be, &cfg, &dst, l, side, from..512),
                want,
                "layer {l} side {side} from row {from}"
            );
        }
    }
}

/// A slot that already holds the stored prefix keeps its own rows: the restore would only
/// shorten what it can reuse.
#[test]
fn a_slot_holding_the_prefix_is_not_restored_over() {
    let be = infr_cpu::CpuBackend::new();
    let cfg = slot_cfg(0);
    let src = filled_slot(&be, &cfg, false, 300);
    let mut s = cache();
    s.capture(&be, &cfg, &src, 300).unwrap();
    let mut longer = filled_slot(&be, &cfg, false, 400);
    let prompt = longer.cached.clone();
    assert_eq!(s.restore(&be, &cfg, &mut longer, &prompt).unwrap(), 0);
    assert_eq!(longer.cached.len(), 400);
    assert_eq!(s.restores, 0);
}

/// A model whose cache holds state the rows do not is neither captured nor restored.
#[test]
fn a_recurrent_model_skips_the_cache() {
    let be = infr_cpu::CpuBackend::new();
    let cfg = Config {
        lfm3: true,
        shortconv_layers: vec![true, false],
        shortconv_l_cache: 4,
        ..slot_cfg(0)
    };
    assert!(cfg.has_unrewindable_state());
    let src = filled_slot(&be, &slot_cfg(0), false, 300);
    let mut s = cache();
    assert_eq!(s.capture(&be, &cfg, &src, 300).unwrap(), 0);
    assert!(s.index.is_empty());
    s.capture(&be, &slot_cfg(0), &src, 300).unwrap();
    let mut dst = fresh(&be, &slot_cfg(0), false);
    assert_eq!(s.restore(&be, &cfg, &mut dst, &src.cached).unwrap(), 0);
    assert!(dst.cached.is_empty());
}

/// A wrapped ring keeps only its window: the block that straddles the window's start stores the
/// rows of it that are still resident, and the restore writes the window back in place.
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
    // The window starts at row 444: blocks below it are empty, the one straddling it keeps the
    // rows from 444 on, and the rest are whole.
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

    let mut dst = fresh(&be, &cfg, true);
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

/// A capture keeps only the rows a ring still held at the slot's write position, so a prompt whose
/// match ends below that position cannot seed the ring: the answer comes from the index, before a
/// block is read. The prompt that replays the captured tokens still resumes (`docs/backlog.md`
/// B245).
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

    // Four blocks match and the fifth differs: the window it would seed starts at 256, where the
    // ring held nothing — its rows began at 444 (700 - 256).
    let mut prompt = tokens(3, 512);
    prompt.extend(tokens(4, 200));
    assert_eq!(s.matched(&prompt).0, 512);
    let reads = s.store.block_reads();
    let mut dst = fresh(&be, &cfg, true);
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

/// On a wrapped ring, a fork inside a block restores only when its window is actually
/// held. Ring R=256, capture written W: the capture holds window rows [W-R, W). A fork
/// diverging at D claims D rows and needs window [D-R, D), which is held iff D >= W --
/// i.e. only an extension of the capture, never a divergence before its end. The rows
/// below the floor were recycled before the capture and do not exist in the store; no
/// matching rule can conjure them. (Full-attention rows below the floor *are* held, but a
/// restore must seed every layer attention reads, so the window decides.) Assert the
/// boundary: miss at W-5, decided from the index before any block is read; hit at W.
#[test]
fn a_ring_fork_restores_only_when_its_window_is_held() {
    let be = infr_cpu::CpuBackend::new();
    let cfg = slot_cfg(200);
    // The test slot's window is 256 rows (ring above); 700 tokens wraps it twice over.
    let n = 700;
    let src = filled_slot(&be, &cfg, true, n);
    assert_eq!(src.window_ring_rows(&be, &cfg), Some(256));
    let mut s = cache();
    assert_eq!(s.capture(&be, &cfg, &src, n).unwrap(), n);

    let mut fork = src.cached.clone();
    fork[n - 5] = 99;
    fork.extend(tokens(6, 20));
    assert_eq!(s.matched(&fork).0, n - 5);
    let reads = s.store.block_reads();
    let mut dst = fresh(&be, &cfg, true);
    assert_eq!(s.restore(&be, &cfg, &mut dst, &fork).unwrap(), 0);
    assert_eq!(s.store.block_reads(), reads, "the miss cost no block read");
    assert!(dst.cached.is_empty());

    // At the capture end the fork's window is exactly the held window: it restores.
    let mut cont = src.cached.clone();
    cont.extend(tokens(7, 90));
    let mut dst = fresh(&be, &cfg, true);
    assert_eq!(s.restore(&be, &cfg, &mut dst, &cont).unwrap(), n);
    assert_eq!(dst.cached, src.cached);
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
    let mut dst = fresh(&be, &dst_cfg, true);
    assert_eq!(dst.window_ring_rows(&be, &dst_cfg), Some(512));
    assert_eq!(s.restore(&be, &dst_cfg, &mut dst, &src.cached).unwrap(), 0);
    assert!(dst.cached.is_empty());
}

/// A prefill writes whole chunks, so the slot's ring also holds rows for positions the
/// conversation never had. Those rows recycle real ones (the ring's floor comes from the row count
/// actually written, not the cached prefix) and a decode reads them, so the chain's last block
/// keeps them: a restore then rebuilds the ring the source had, whole (`docs/backlog.md` B245).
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
    let mut dst = fresh(&be, &cfg, true);
    let reads = s.store.block_reads();
    assert_eq!(s.restore(&be, &cfg, &mut dst, &shorter).unwrap(), 0);
    assert_eq!(s.store.block_reads(), reads);
    assert!(dst.cached.is_empty());

    // The restore claims the 600 tokens and lays down the ring as it stood at 800.
    let mut dst = fresh(&be, &cfg, true);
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

        let mut dst = fresh(&be, &cfg, false);
        assert_eq!(s.restore(&be, &cfg, &mut dst, &src.cached).unwrap(), 300);
        assert_slot_rows(&be, &cfg, &dst, 300);
    }
    {
        // The restart path: the index comes back from extents and metas alone, and the restore
        // above moved every block through disk, so all three are there.
        let mut s = redb_cache(&path, cap, key);
        assert_eq!(s.index.len(), 3);
        assert_eq!(
            s.store.slow().block_reads(),
            0,
            "index loaded without block reads"
        );
        assert_eq!((s.k_fmt, s.v_fmt), (DType::F16, DType::F16));
        let mut dst = fresh(&be, &cfg, false);
        assert_eq!(s.restore(&be, &cfg, &mut dst, &src.cached).unwrap(), 300);
        assert_slot_rows(&be, &cfg, &dst, 300);
    }
}

/// A damaged extent is a cache miss, never a failed request: the block is dropped and the prompt
/// re-prefills.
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
    let mut dst = fresh(&be, &cfg, false);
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
        "the RAM store dropped the first block"
    );
    assert!(s.store.slow().contains(a_ids[0]));

    // What the stores still hold restores, rows and all.
    let mut dst = fresh(&be, &cfg, false);
    assert_eq!(s.restore(&be, &cfg, &mut dst, &b.cached).unwrap(), 300);
    assert_slot_rows(&be, &cfg, &dst, 300);

    // A block gone from both stores is a miss, not a half restore.
    for id in a_ids {
        s.store.remove(id).unwrap();
    }
    let mut dst = fresh(&be, &cfg, false);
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
