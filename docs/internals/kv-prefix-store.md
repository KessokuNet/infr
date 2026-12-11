# The KV prefix store

`[[kv.block]]` keeps prefilled K/V outside the slot so a later conversation that
starts with the same text skips that part of its prefill. It is a cache, not an
allocator: a slot's rows stay in its own buffers, and a restore is a bulk upload
of the matched prefix back into them. It does not extend the context window, and
it never holds live rows; `kv.overflow` is still what places a window that does
not fit in VRAM.

## How a request uses it

`crates/infr-llama/src/seam/kv_store.rs` keys captured K/V in 128-token blocks
(`BLOCK_TOKENS`). A block's id is an FNV hash of the previous block's id and its
own tokens, so an id names the whole prefix up to that block, and it is stable
across toolchains (`DefaultHasher` is not). The chain is salted with
`store_key`, built from the model's shape, its tensor table and its rope
settings, so two models never read each other's rows. The store also records
the K/V formats its blocks were captured in; a restore into a cache of another
format is a miss, and the first capture in a new format clears the store.

`ParallelSeam::generate` walks the chain from token 0 as far as the prompt
agrees. When at least `MIN_PREFIX_TOKENS` (256) match and the slot does not
already hold a longer prefix, it resets the slot and uploads each layer's
matched run in one copy, then prefills only the rest. After the reply it
captures the slot's rows for every complete block not yet stored. A sliding-
window layer's ring is captured with the rows past the prompt it still holds,
so a restore seeds the ring the way prefill would have left it.

The store is skipped, and a request behaves exactly as without it, when:

- the request carries a tenant, since tenants are isolated from each other;
- the model has recurrent state that cannot be rewound to a block boundary
  (DeltaNet and other `has_unrewindable_state` models);
- a restore fails or its tail would not fit the slot; the error is logged and
  the request prefills from scratch.

## The stores

One `[[kv.block]]` entry per store, fastest first; `docs/config.md` lists the
fields. `backend = "redb"` is one database, in a file when `path` is set (the
prefixes survive a restart) or in memory otherwise, capped at `size` with LRU
eviction. `backend = "redis"` (also spelled `valkey`) puts the same blocks in
Redis or Valkey under a per-model key prefix, so several servers can share one
cache; it needs the `kv-redis` cargo feature and must be the last entry. A write
that no longer fits a tier is demoted to the next one, and a read that hits a
lower tier promotes the block back. A startup reads only the block ids and their
metadata, never the rows.

Rows are stored in the cache's own format. On Vulkan a q8_0 cache is planar
(scales apart from quants), and the store converts it to the packed GGUF layout
on capture and back on restore, so a store written by one backend reads on
another.

## What a restore costs

Measured on the fork before this port, on an RX 580 with Qwen2.5-0.5B-Instruct
q4_k_m, one slot, 4k context, a 2k-token prompt and one generated token, after a
warm-up run built the pipelines:

| Store                         | Prompt tokens | First call | Same prompt again | Speedup |
| ----------------------------- | ------------: | ---------: | ----------------: | ------: |
| `redb`, no `path` (in memory) |          1999 |     864 ms |             43 ms |     20× |
| `redb`, `path` on NVMe        |          2000 |     856 ms |             43 ms |     20× |
| `redis` on loopback           |          2000 |     862 ms |             43 ms |     20× |

All three land on the same figure because the upload, not the store, is the
floor. At longer prompts the gain is the prefill avoided: 4096 tokens went from
2095 ms to 77 ms, and 31561 tokens from 38.5 s to 593 ms. A restore still
uploads the whole matched prefix over PCIe, so at very long context it costs
seconds and keeps a second copy in host RAM; sharing pages between live slots
(the fork's `kv.paged`) is the mechanism that avoids that, and it has not been
re-landed.
