# Embeddings

infr serves embedding models through the same OpenAI-shaped surface as everything else: `infr embed`
on the CLI and `POST /v1/embeddings` over HTTP. The first (and currently only) architecture is
**EmbeddingGemma 2**, `general.architecture = gemma-embedding2`, a 270M text tower with a
mean-pooled 768-wide head. Design and measurements:
[plan/37-embedding-models.md](plan/37-embedding-models.md).

## CLI

```sh
infr embed unsloth/embeddinggemma-2-GGUF:Q8_0 -p "cat"

# Matryoshka truncation: 768/512/256/128 are the trained widths; the vector is renormalized
infr embed <model.gguf> -p "cat" --dimensions 256

# the same forward on the CPU reference backend
infr embed <model.gguf> --dev cpu -p "cat"
```

Output is an OpenAI-shaped JSON list on stdout, one `{object, index, embedding}` entry per `-p`, in
argument order. `--dev` picks the backend as it does for `infr run`: the first discrete Vulkan GPU
by default, `cpu`, or `metal` on macOS.

## HTTP

```sh
curl -s localhost:8080/v1/embeddings -H 'content-type: application/json' -d '{
  "model": "embeddinggemma-2",
  "input": ["cat", "a dog"],
  "dimensions": 256
}'
```

`input` takes a string or an array of strings, at most 256 per request. Token-id arrays are refused:
they would skip the model's own `<bos>`/`<eos>` framing, which changes the vector. `dimensions`
truncates to the leading entries and renormalizes; `encoding_format` is `float` (the default) or
`base64` (the little-endian f32 bytes). `usage.prompt_tokens` is the real token count, `<bos>` and
`<eos>` included. A model without an embedding head answers `500` naming the reason.

An embedding model skips the concurrent slot engine in `infr serve`: the route runs on the serialised
seam, one request at a time, so generation-style batching does not apply. The chat routes refuse an
embedding model, which has no decode path.

## Instruction prefixes

Quality depends on the task prefix the model was trained with. infr does not inject one, so prepend
it yourself. The pairs from the model card:

| task               | query side                                    | document side                                   |
| ------------------ | --------------------------------------------- | ----------------------------------------------- |
| search             | `task: search result \| query: {query}`       | `title: {title} \| text: {content}`             |
| question answering | `task: question answering \| query: {question}` | `title: {title} \| text: {passage}`           |
| fact checking      | `task: fact checking \| query: {claim}`       | `title: {title} \| text: {evidence}`            |
| code search        | `task: code retrieval \| query: {query}`      | `title: {title or filename} \| text: {code}`    |
| classification     | `task: classification \| query: {content}`    | none                                            |
| clustering         | `task: clustering \| query: {content}`        | none                                            |
| similarity         | `task: sentence similarity \| query: {content}` | none                                          |

The prefix moves the vector a lot (the unprefixed text sits at about 0.90 cosine from the prefixed
one), so index and query with the same convention.

## Backends

CPU, Vulkan and Metal run the same batched forward and pool on the host. On Vulkan the
sliding-window layers' symmetric band runs on the split-K attention kernel only, and a pass longer
than the sliding-window ring (1024 tokens on EmbeddingGemma 2) is refused rather than reading rows
the ring has overwritten; run those inputs with `--dev cpu`. Metal has its own band kernel, checked
against the CPU by an ignored parity test that needs an Apple GPU.

Image input through the model's `mmproj` is not supported: image input on the seam is
[plan 29](plan/29-image-input.md)'s work.
