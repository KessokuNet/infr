# Re-landing the fork's features

The fork's `main` carries features upstream does not have. While
`reconcile/20261208` re-expresses them on `kryptic/main`, this file is the list of
record: one bullet per feature, and a greppable marker for every feature that is
actually on the branch. `main` stays untouched until the reconcile branch is
green.

The 2026-11-17 sync (`092c6ff2`) had made `main` byte-identical to
`kryptic-sh/infr`, which dropped every fork-only feature from the tree. They live
in `backup/pre-upstream-merge-1117` (`ae92380b`) and the fork's branches. To see
what is still missing, compare patches:

    git cherry HEAD backup/pre-upstream-merge-1117

A `+` line is a commit whose patch is not in `HEAD` by patch id. Resolutions
that differ from the original commit also show as `+`, so check the subject
before re-applying one.

## Server

- **Idle exit and systemd socket activation** — `serve.idle_timeout_secs` /
  `INFR_SERVE_IDLE_SECS` ends the process cleanly after a quiet interval, and
  `serve_state` imports the one systemd TCP or Unix listener from `LISTEN_FDS`
  instead of binding `--addr`. **Dropped by `a590feb6` on 2026-12-06** ("port
  the fork's surface onto upstream's rewritten vulkan and server"), which removed
  `mod idle`, the activity middleware, `server_shutdown` and the `ReqCtx` lease
  from `lib.rs`, leaving `idle.rs`, `idle_tests.rs` and `uds_tests.rs` dead files.
  Re-landed on upstream's router/serve loop; the two test modules are back in the
  build.
  <!-- wired: sym:INFR_SERVE_IDLE_SECS sym:serve.idle_timeout_secs file:pkg/systemd/infr@.socket file:pkg/systemd/infr@.service test:listener_exits_on_idle_and_closes_unused_keepalive test:systemd_socket_activation_serves_and_exits -->
- **Per-request thinking switch** — `reasoning_effort`
  (`none`/`minimal`/`low`/`medium`/`high`), `chat_template_kwargs`
  (`enable_thinking`), `think` and `think_max_tokens`. The effort levels resolve
  to the `sampling.think_budget_*` table, and the decode loop enforces the
  budget with `ThinkBlock`/`ThinkTracker`: at the limit it emits the template's
  own close sequence instead of sampling.
  <!-- wired: sym:reasoning_effort sym:think_max_tokens sym:ThinkBlock test:thinking_switch_parses_every_spelling test:the_effort_levels_reach_the_generator_as_different_budgets test:budget_forces_the_close_after_exactly_the_allowed_tokens -->
- **`/v1/completions` with request-level `logit_bias`** — already upstream
  at the cut; kept here as a marker so a later merge cannot drop it silently.
  <!-- wired: sym:logit_bias test:returns_a_text_completion test:a_token_array_prompt_says_token_arrays_are_unsupported -->
- **Body limit sized for inline images** — `serve.max_body_bytes` /
  `INFR_SERVE_MAX_BODY_BYTES`; already upstream at the cut.
  <!-- wired: sym:max_body_bytes test:the_body_limit_is_configurable -->
- **`§auth` on the headers** — the bearer check is a `require_auth` layer, so an
  unauthenticated request is refused before its body is buffered; already
  upstream at the cut.
  <!-- wired: sym:require_auth test:the_bearer_check_does_not_wait_for_the_body -->

## KV — the cross-conversation prefix store

- **Cross-conversation prefix store** — `[[kv.block]]` entries (`redb` in a
  file or in memory, `redis`/`valkey` behind the `kv-redis` cargo feature) keep
  128-token blocks of captured K/V; `ParallelSeam` restores the longest stored
  prefix before prefill and captures new complete blocks write-through as they
  materialize during prefill and decode (the turn-end capture adds the tail). Ring layers
  carry the rows past the prompt so a restore seeds the window. Re-expressed on
  upstream's `SeamKv`, with ranged `Backend::upload_at`/`download_at` and the
  planar q8 conversion in `seam/rows.rs`. A request with a tenant, and a model
  with unrewindable recurrent state, skip it. See
  `docs/internals/kv-prefix-store.md`.
  <!-- wired: sym:BlockCache sym:prefix_store_for sym:kv_store_stats sym:kv-redis sym:upload_at file:crates/infr-llama/src/seam/kv_store.rs file:crates/infr-llama/src/seam/kv_tier.rs file:crates/infr-llama/src/seam/rows.rs file:crates/infr-core/src/config/kv.rs test:a_linear_slot_round_trips_through_the_cache test:a_wrapped_ring_round_trips_its_window test:tiered_demotes_on_overflow_and_promotes_on_read test:a_recurrent_model_skips_the_cache test:block_chains_keep_the_store_rules test:ranged_transfers_default_to_the_named_bytes_only -->
- **Push-constant block guard** (`7d2b4341`) — pipeline creation refuses a
  shader whose declared push block is larger than what its call site pushes, so
  an unpushed tail can no longer be read from driver memory. Upstream's call
  sites over-push in places, which Vulkan allows, so the guard refuses only the
  under-fill.
  <!-- wired: sym:check_push_constant_block sym:push_block_bytes test:a_push_block_the_call_site_under_fills_is_refused test:kv_and_attention_shaders_declare_the_block_their_call_site_pushes -->

Not carried, with the reason:

- **Forward paging** (`kv.paged`/`INFR_KV_PAGED`, `[kv.pages]`,
  `KvPool`/`PagedSlot`, `seam/pool.rs`, `infr-vulkan/src/paged.rs`, the
  `kv_paged_session`, `kv_paged_graph` and `attn_paged_pool` tests): disabled at
  the fork tip (`Capabilities::kv_paging` false, the pool never built, the
  Vulkan paged dispatch lost in the fork's own merge). The working version is
  `cb700481`, against an upstream 762 commits older; re-porting its page-table
  reads onto upstream's reworked attention needs a GPU to verify.
- **`[[kv.window]]`**: at the fork tip it re-spelled `kv.overflow`,
  `overflow_vram_mb` and `overflow_reserve_mb`, and its host cap was never read.
  Upstream's `kv.overflow` stays the placement knob, unchanged; the
  `kv_host_tier` tests and the spill messages of `0a4186f6` went with it.
- **Store-backed window** (`store_backed`, `seam/mirror.rs`, the
  `kv_store_backed` and `kv_tier_latency` tests): the mirror's per-step hook was
  never wired, and the fork's own measurement showed a 5–10× decode loss.
- **Recurrent snapshots in the store** (`d91e072f`): no producer at the fork
  tip; recurrent models skip the store instead.
- **MoE expert budget at the configured KV pair** (`56510c86`) and **releasing
  uploaded weight pages** (`bbd5ce64`): superseded by upstream's
  `moe_kv_estimate` and `paging.release_uploaded`.
- **Plans 14, 16, 18, 19, 20** (paged boot, dynamic KV, tiers, KV anywhere, cold
  format): they plan the paging and window work above, so they wait for it.

## Models and CLI

- **Seed-Coder pre-tokenizer** — `tokenizer.ggml.pre = "seed-coder"` (Seed-Coder
  8B, Zeta 2/2.1) splits with llama.cpp's `SEED_CODER` regex instead of the
  GPT-2 fallback. Re-expressed as a row of upstream's `BPE_PRE_TYPES` table.
  <!-- wired: sym:SEED_CODER_PRE_RE sym:"seed-coder" test:seed_coder_pre_split_boundaries_match_the_reference_regex test:mapped_pre_types_split_like_the_reference -->
- **`infr ls` / `infr rm` and copyable quant tags** — `Store::list`,
  `Store::model_tag` and `Store::remove` in `infr-hub`, the two subcommands in
  the CLI. Upstream's `pick_gguf` gained the fork's exact-path preference so a
  listed `org/repo:<dir>/<file>.gguf` tag resolves to that file. The CLI
  wiring had been dropped on the fork's own `main` by `bceb2d33`; restored from
  `04343797` / `4ac946cb`.
  <!-- wired: sym:cmd_ls sym:cmd_rm sym:model_tag file:crates/infr-hub/src/manage.rs test:model_tags_resolve_to_the_listed_files test:remove_one_quant_keeps_the_others test:explicit_filename_prefers_the_full_path_over_a_basename_match -->
- **Gemma 4 MTP draft** — `crate::mtp::gemma4` (`Gemma4Assistant`,
  `Gemma4Mtp`, `generate_vulkan`) wired into `DenseSeamChat::generate` ahead of
  the qwen35 head, with `SeamKv::kv_layer` and `SeamModel::path` beside it.
  Re-expressed from `cc656b6d` on upstream's `Gguf`-only seam; the fork's
  `kv.paged` refusal went with paging (another slice), and the driver gained
  upstream's placement scope and request cancellation. As on the fork's tip,
  speculative verify still refuses PLE (E2B/E4B) and MoE targets.
  <!-- wired: sym:wants_gemma4_mtp sym:Gemma4Assistant sym:kv_layer file:crates/infr-llama/src/mtp/gemma4.rs test:the_sibling_draft_model_is_the_first_mtp_gguf_beside_the_target -->
- **Chrome-trace span timeline** — `prof.trace` / `INFR_PROF_TRACE`, recorded
  by `infr-prof-rt`'s span guard and published from the CLI beside `prof.out`.
  Re-expressed from `2a16ca43` on upstream's poison-tolerant reporter.
  <!-- wired: sym:INFR_PROF_TRACE sym:set_trace_out file:crates/infr-prof-rt/src/timeline.rs test:the_timeline_is_chrome_trace_json_with_one_slice_per_span test:trim_keeps_the_tail -->

## Embeddings — the text tower

- **EmbeddingGemma 2, `infr embed` and `POST /v1/embeddings`** — the
  `gemma-embedding2` text tower on the CPU, Vulkan and Metal, with
  `AttnMask::Banded` for its symmetric sliding window, mean pooling and
  Matryoshka `dimensions`. **Dropped by `a590feb6` and `bceb2d33`**: the fork
  tip still parsed the arch but had lost the CLI command, the route, the
  runner's mask and the head width. Re-landed from `04612345`, `36a2362c`,
  `f6bde6c0` and `ea49af21`; plan 22 became
  [plan 37](37-embedding-models.md). The Metal half is not compiled on Linux.
  <!-- wired: sym:GEMMA_EMBEDDING2 sym:BANDED_WINDOW_FLAG sym:ATTNSPLIT_BAND_KERNEL sym:embeddings_handler file:crates/infr-llama/src/seam/embed.rs file:crates/infr-server/src/embeddings.rs file:docs/embeddings.md test:banded_attention_matches_f64_reference test:a_string_input_is_one_embedding_with_usage test:mean_pool_averages_and_normalizes test:embeddinggemma_ranks_a_paraphrase_above_an_unrelated_text test:attention_banded_matches_reference -->

## Still on `main`, waiting for a later slice

- **Image input and the mmproj vision tower** — `serve.mmproj` /
  `INFR_MMPROJ`, `serve.image_max_tokens`, `seam/vision.rs`, the encoder and the
  chat path's `image_url` parts. The text embedding tower landed on its own (see
  the Embeddings section); the image half was still being ported when the slice
  stopped, so nothing in the tree names `INFR_MMPROJ` yet.
- **Qwen4-Exp reference path** — the CPU reference implementation, its fixtures
  and `docs/qwen4-exp.md`. Upstream carries `qwen4` only as a tokenizer
  pre-type mapping, so this is still fork-only work.
- **`infr perplexity`**, the fork's README section and the `justfile` — CLI and
  doc conveniences, not yet re-landed. (`docs/legacy-gpus.md` was re-landed as
  [devices/rx580-radv.md](../perf/devices/rx580-radv.md), updated for the
  upstreamed `kq_fma` tier.)
- **Forward paging and the KV paged reads** (`kv.paged`, `KvPool`/`PagedSlot`,
  `seam/pool.rs`, `infr-vulkan/src/paged.rs`, `kv.store_mb`): see "Not carried,
  with the reason" in the KV section above.

## Skipped as superseded by upstream

- **EXL3** — the fork's own `Exl3Source`, `Op::LinearExl3`, `infr-safetensors`,
  `exl3_*` shaders and Gemma 4 / Qwen3.5 loaders are dropped in favour of
  upstream's EXL3 (`DType::Exl3`, native trellis GEMV and dequant, the Hadamard
  fold, `exl3.native` / `exl3_mmv.*` tuning). Upstream loads EXL3 directories for
  `qwen2`, `qwen3` and `lfm3` only, so the fork's Gemma 4 and Qwen3.5 EXL3
  loaders are lost rather than re-expressed.
- **Vulkan kernels** — upstream already carries the fork's `native_gemv_kq_fma`
  decode and verify, the fp32 K-quant prefill GEMM (`NcGemm::KqFma`), GQA decode
  as the `attn_decode_gqa_heads` schedule, the compute-only queue family, OUTS4,
  the Q4_K metadata packing, the decode-chunk floor, `linear_f32_mo` and the
  bandwidth tests. What remains of the fork's shader diffs is 2-12 lines each.
  `weights_as_ssbo` is dropped: it was measured as a loss on the RX 580.
- `feat(vulkan): split the first forward on slow discrete GPUs` — upstream has
  its own decode/prefill submit caps and `EarlySubmit`.
- `refactor(vulkan): generic kq_fma names` / `style: cargo fmt the wave64-native
SG64 twin generation` / `fix(core): keep the norm's input unchanged...` —
  the latter targets the rmsnorm fusion pattern upstream removed.
- `feat(llama): support per-layer-missing attn_k/attn_k_norm`,
  `fix(llama): don't hard-error on missing attn_k for KV-owning layers` —
  upstream loads `attn_k` behind `has_wk[l]`.
- `feat(vulkan): fp32 Q4_0 prefill GEMM` — upstream's `quant_linear` covers it.

## Not re-landed

See `docs/backlog.md` (B-RELAND) for what each one needs:

- the store kernels' params-based row base (`p_rb`).
- split-K prefill attention (`22a2c948`), small-turn attention + K-quant
  linears (`05eb5b55`), mmv OUTS4 K-tail (`eea45032`), compare benchmark
  overrides (`c79c4034`), fused RmsNorm consumers (the `plan_rmsnorm_linear`
  planner no longer exists in core).
- Gemma 4 vision chat input and image embeddings (`serve.mmproj`,
  `serve.image_max_tokens`, `media.rs`, `vision.rs`, `4c5f1002`): the fork
  ran the `mmproj` tower as a separate CPU forward on the `gemm`, `image` and
  `base64` crates, the design upstream declined in `docs/backlog.md`
  B-IMAGE-INPUT, and at the fork tip both paths bailed as "not wired into this
  seam build yet". Image input waits on [plan 29](29-image-input.md).

## Vulkan — wave64-native subgroup GEMV

- **Wave64-native subgroup GEMV** (`gemv_sg.wave64_native`, default off): the
  `-DSG=64` Q6_K decode GEMV twins, re-expressed as a tuning parameter.
  Measured on the RX 580 (RADV POLARIS10) against Qwen3-4B `Q4_K_M` `tg128`, two
  rounds: the twin takes its own kernel from 48-56 GB/s to 88-97 GB/s, but the
  subgroup GEMV family loses to the fp32 `gemv.kq_fma` GEMV upstream picks on
  that card (27.9-29.8 against 62.4-64.2 t/s at depth 0, 19.8-22.7 against
  39.3-41.0 at 4096), so the default stays off and `kq_fma` supersedes it on
  GCN. The build remains for a wave64 device where `kq_fma` is not the choice.
  <!-- wired: sym:gemv_sg.wave64_native sym:native_sg64_streamed_build_spv test:wave64_native_sg_gemv_matches_the_host_reference -->

## Feature markers

`scripts/check-fork-markers.sh` runs in CI. It reads every `wired:` comment
above and fails when:

- a `sym:` does not appear, as a fixed string, anywhere under `crates/` or
  `pkg/`;
- a `file:` does not exist;
- a `test:` function (`fn NAME(`) does not exist under `crates/`.

A marker is proof that the feature is wired, not merely that a file survived: a
symbol in a file upstream owns is exactly how idle exit disappeared, so the
`test:` beside it is the real check. Add markers when a feature is re-landed,
and only then. A doc claim CI does not check is the failure this section exists
to prevent.
