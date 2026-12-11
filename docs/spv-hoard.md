# `spv-hoard` — the build-time SPIR-V cache, out of tree

**What it is.** `infr-vulkan/build.rs` compiles ~950 GLSL variants to SPIR-V with
`glslc`. Without a cache, every build-script rerun recompiles all of them, even
when one shader changed. [`spv-hoard`][repo] keys each output on the `glslc`
build itself, the shared flags, the per-variant defines, the shader source and
every file the compiler reports reading — the dependency list `glslc -MD`
writes, with a content hash per file — and keeps the results under
`<target>/shader-cache/v3`. A rerun compiles only what changed; hitting the
cache also skips starting a process per variant, which is most of the win on
Windows.

The cache's contract, which the crate's tests pin down: the key is SHA-256 over
every input, so two variants cannot collide; the include list is the compiler's,
never a source scan; and a missing or unreadable dependency is a miss, never a
stale `.spv`. `SPV_HOARD_STATS=1` makes a build print hits, misses and `glslc`
runs, so a silent regression is visible in the log.

**Why it is a separate repository.** It used to be `crates/spv-hoard` in this
workspace. Twice an upstream rebase dropped it — the second time it took the
call site in `build.rs` with it and left the manifest's build-dependency line
declared and unused, so the cache silently stopped existing while `Cargo.toml`
still said it did. A crate with no consumer inside upstream is invisible to the
merge that resolves the fork's patches. Out of tree it cannot happen quietly:
the dependency is a tag, so cargo either resolves it or fails loudly, and a
rebase that touches `crates/infr-vulkan/Cargo.toml` produces a conflict instead
of deleting files.

[repo]: https://git.cappuchino.xyz/KessokuNet/spv-hoard

## Where infr pins it

`crates/infr-vulkan/Cargo.toml`:

```toml
[build-dependencies]
spv-hoard = { git = "https://git.cappuchino.xyz/KessokuNet/spv-hoard", tag = "v0.2.3" }
```

The commit a build actually uses is in `Cargo.lock`
(`source = "git+https://git.cappuchino.xyz/KessokuNet/spv-hoard?tag=v0.2.3#<sha>"`),
so moving the tag does not change a locked build — only `cargo update -p
spv-hoard` does. There is a GitHub mirror at
`github.com/KessokuNet/spv-hoard` with the same content under different commits
(and a different `v0.1.0`); **Forgejo is the one to depend on** — a tag that
means two commits on two hosts is a trap for whoever builds next.

## Working on both at once

A tag per change is not a workflow. Point cargo at a local checkout with a
`[patch]` stanza in the workspace root `Cargo.toml` — a local edit, never
committed:

```toml
[patch."https://git.cappuchino.xyz/KessokuNet/spv-hoard"]
spv-hoard = { path = "../spv-hoard" }
```

The key is the dependency's URL _without_ the `?tag=`: cargo matches the source,
not the ref. The stanza can live in the workspace `Cargo.toml` or in
`.cargo/config.toml` (cargo applies it from either; checked on 1.100) — it is a
local edit either way, never committed. Check which source won with

```sh
cargo tree -p infr-vulkan -e build | grep spv-hoard
```

and remove the stanza plus run `cargo update -p spv-hoard` when done. Editing
the pinned tag to `branch = "main"` is the other way to follow the repository
without cutting a release, at the cost of a `Cargo.lock` that moves on every
update.

## Cutting a release

In the spv-hoard repo: bump `version` in its `Cargo.toml`, commit, then
`git tag -a vX.Y.Z -m "spv-hoard X.Y.Z"` and push the tag. In infr: bump the
`tag` in `crates/infr-vulkan/Cargo.toml`, run `cargo update -p spv-hoard`, and
commit both together — the lock alone is not a usable change.

## What this costs the release job

`infr-vulkan` is published to crates.io, and crates.io does not accept a
dependency that is only a git URL: `cargo publish` wants a `version` in the
dependency. Publishing infr-vulkan from a tagged release now needs `spv-hoard`
on crates.io as well, with the dependency written as both
`version = "0.1.0"` and `git`/`tag` — cargo publishes the version and drops the
git source. Until that release exists, the publish job fails on infr-vulkan.
