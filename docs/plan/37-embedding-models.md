# Plan 37: embedding models

Status: P1 to P3 and the Metal backend landed: `infr embed` and `POST /v1/embeddings` serve text
embeddings on CPU, Vulkan and Metal. P4 (image embeddings) is not built and waits on plan 29. Text
matched `llama-embedding` at cosine 0.9993 to 0.9999 on the CPU and 0.9998 to 0.9999 on Vulkan when
this first landed on the fork (2026-11-27, a Polaris RX 580); after the move onto the current seam
the CPU path was rerun on the Q8_0 file (paraphrase 0.9095 against unrelated 0.7064, unit norm,
truncation renormalized) but not compared with llama.cpp again, and the Vulkan and Metal paths were
not rerun.

## Problem

infr ran autoregressive decoders only: every graph ran causal attention, the head predicted vocab
logits, and there was no pooling step and no embeddings route. A feature-extraction model could not
even be loaded.

The first target is EmbeddingGemma 2 (`unsloth/embeddinggemma-2-GGUF`), a 270M text tower. The
reference implementation is llama.cpp's `src/models/gemma-embedding2.cpp` (arch string
`gemma-embedding2`).

## The model, measured from the Q8_0 file

- `general.architecture = gemma-embedding2`, 24 layers, `n_embd` 512, FF 2048, vocab 262144,
  head_count 4, eps 1e-6, no KV sharing.
- SWA pattern 5:1 (period 6). SWA layers: head_dim 256, 2 KV heads, rope dim 256, base 1e4. Full
  layers (5, 11, 17, 23): head_dim 512, 1 KV head, rope dim 512, base 1e6.
- `attention.causal = false`; `attention.sliding_window = 1024` with llama.cpp's
  `LLAMA_SWA_TYPE_SYMMETRIC`, so an SWA layer's row `i` attends `|p0 - p1| <= 512` in both
  directions and a full layer attends the whole input.
- `embedding_length_per_layer_input` 512; the per-layer inputs are projection-only (`inp_gate`,
  `proj`, `post_norm`, `layer_output_scale`) over the model-level `per_layer_model_proj` and
  `per_layer_proj_norm`; there is no `per_layer_token_embd` table.
- Mean pooling, `embedding_length_out = 768` via `output_norm` then `output.weight` (`[768, 512]`),
  no softcap.

## Design

**The forward pass is the existing dense forward, taken whole.** Tokenize with the model's
`<bos>`/`<eos>` (both are pooled rows; dropping the EOS moves the vector by about 0.1 cosine), run
one batched pass over the whole input with `max_new = 0`, and read the per-position head rows from
that pass's `verify` output. The ordinary prefill withholds the last token for the decode loop,
which an embedding pass never runs, so the teacher-forced batched branch is the one that covers
every row. It is dense-only, which every embedding arch is.

**The head is the embedding projection.** `Config::head_rows()` is `n_embd_out` when the GGUF
carries `embedding_length_out` and `vocab` otherwise; the LM-head `Op::Linear`, the softcap and
argmax widths and the logits buffers use it. The projection is linear, so pooling the projected rows
equals projecting the pooled hidden state: mean over positions, L2 normalize, then Matryoshka
truncation (`dimensions`) followed by a second normalize, which the model card requires.

**Masks.** A full-attention layer takes `AttnMask::Canvas { lo: 0 }` (every row attends
`[0, kv_len)`). An SWA layer takes the new `AttnMask::Banded { half }` with `half = swa_window / 2`,
llama.cpp's symmetric arm. The CPU executor clips each row to `[abs - half, abs + half + 1)`.

On Vulkan the band rides `attn_partial.comp`, the only kernel with a per-row softmax range, marked by
the high bit of the `window` push constant; the flash, coopmat and rows-batched tiers are excluded,
and the batched pass is not flagged as an MTP verify, whose tier masks each row at its causal end. A
band reads forward, so the chunk grid spans `[0, kv_len)` (base 0) and the SWA ring cache has to hold
every row the pass touches: an input longer than the ring is refused with a named error rather than
read past. On Metal the band is `ATTNSPLIT_BAND_KERNEL`, routed before the causal tiers; canvas and
banded share `split_kv_kernel`'s threadgroup-cap choice. MLA refuses the mask on every backend.

**Per-layer inputs without the token table.** `build_per_layer_embd` returns `None` when the file
has no `per_layer_token_embd.weight`; the runner gates the table's gather and upload on the tensor,
not on `n_embd_per_layer`, and the prologue uses the projection and its norm alone, without the
`(proj + emb)/√2` combine.

**Surface.** `infr embed <model> -p <text> [--dimensions N]` prints an OpenAI-shaped JSON list.
`POST /v1/embeddings` takes `input` (a string or up to 256 strings), `model`, `dimensions` and
`encoding_format` (`float` or `base64`), and returns `object: "list"`, `data[].embedding` with its
`index`, and `usage`. Token-id arrays are refused because they skip the `<bos>`/`<eos>` framing.
`infr serve` keeps an embedding model off the concurrent slot engine, so the route runs on the
serialised seam's `ChatModel::embed`. Instruction prefixes stay the caller's and are documented in
[`../embeddings.md`](../embeddings.md).

## Phases

- **P1: text tower, CPU.** Arch constant, config parse (`n_embd_out`, `non_causal`), the banded
  mask in the CPU executor, `head_rows()`, host pooling, `infr embed`. Closed on cosine ≥ 0.999
  against `llama-embedding`.
- **P2: `/v1/embeddings`.** Route, `dimensions`, `encoding_format`, the batch cap, the API key and
  `Host` check every route has.
- **P3: Vulkan.** The band in `attn_partial.comp` and the adapter's eligibility, `EmbedBackend::Vulkan`,
  and the serve routing above. GPU against CPU 0.9995 to 0.9999.
- **P4: image embeddings.** Not built. The fork's version ran the `mmproj` vision tower as a separate
  CPU forward on the `gemm` crate, the design upstream declined for image input (`docs/backlog.md`
  B-IMAGE-INPUT); it waits on plan 29's encoder on the seam.
- **Metal.** `EmbedBackend::Metal`, the band kernel and the Metal chat models' `embed`. Not run on
  Apple hardware; `attention_banded_matches_reference` in `crates/infr-metal/tests/parity.rs` checks
  the kernel against the CPU where a Metal GPU is present.

## Non-goals

- Generation from an embedding model: the chat routes refuse it.
- Audio and video embeddings.

## Verification

`banded_attention_matches_f64_reference` (`crates/infr-llama/tests/seam_op_parity.rs`) pins the CPU
band against an f64 reference; the `embed` unit tests cover pooling, truncation and the refusals;
`crates/infr-server/src/embeddings.rs` tests the route against a stub generator; and the ignored
`embeddinggemma_ranks_a_paraphrase_above_an_unrelated_text` (`crates/infr-llama/tests/embedding_gemma.rs`)
runs the real Q8_0 file on the CPU. Parity vectors come from
`llama-embedding -m embeddinggemma-2-Q8_0.gguf -ngl 0 -c 512 --embd-output-format json -p <text>`.
