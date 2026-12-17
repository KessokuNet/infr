# AMD Radeon RX 580 (Polaris 10, GCN4, 8 GB) — Mesa RADV

| Row                  | Value                                                                                                                                                                            |
| -------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| GPU and architecture | AMD Radeon RX 580, Polaris 10 (GCN4, gfx803); wave64-only subgroups; no hardware-accelerated int8 dot product                                                                    |
| Device memory        | 8 GB GDDR5                                                                                                                                                                       |
| Host                 | AMD Ryzen 5 5600 (6-core); 23 GiB total memory; memory type, configured speed and channel count not recorded                                                                     |
| Driver               | Mesa RADV 26.3.1 (`vulkaninfo` driverInfo `Mesa 26.3.1`, device `AMD Radeon RX 580 Series (RADV POLARIS10)`; `INFR_DEV=Vulkan0`)                                                 |
| OS                   | Ultramarine Linux 44, kernel 7.3.6-200.fc44.x86_64                                                                                                                               |
| Owner                | `kikuri`                                                                                                                                                                         |
| Last full sweep      | none on current `main` yet; the dense-model sweeps below are from 2026-11 on the pre-rebase fork main, and the newest entry is the paged-MoE campaign at `b070d3b3` (2026-12-15) |

Performance figures recorded on this device. Each entry names its metric, the
model or shape, the driver version and the date, and keeps the raw number beside
any ratio (AGENTS.md, "Performance claims").

The index — what a column means, how to rebuild the oracle and rerun a sweep,
and one summary per device — is [`../results.md`](../results.md).

This is the fork's baseline hardware: the cheap used Polaris card the
low-capability Vulkan work targets (see
[plan 12](../../plan/12-low-capability-vulkan.md)). The page re-lands the
pre-rebase fork's `docs/legacy-gpus.md`, updated for current `main`: the
`kq_fma` tier — the fp32 FMA prefill GEMM and decode/verify GEMVs standing in
for the dp4a kernels GCN emulates in ALU, wave64 support, and the
first-forward submit split for slow discrete GPUs — is upstream now and
switches on automatically when the device does not report int8 dot as
hardware-accelerated. `weights_as_ssbo` was measured a loss on this card and
dropped; see [`../../kernel-tuning.md`](../../kernel-tuning.md) and
[`../../config.md`](../../config.md) for the current knobs.

Serving on 8 GB:

- Pass `--ctx` (e.g. `--ctx 8192`). At the default 131k context, placement
  falls back to a 256-row prefill chunk, which slows prefill and breaks
  KV-prefix reuse between chat turns on Gemma's sliding-window layers.
- A larger `--ubatch` (e.g. `1024`) gives more room for prefix reuse after
  long replies, if it fits.

## Summary table

No full sweep has been run on current `main` yet, so there is no table. The
dated entries below are the record.

## What the table says

- Dense models (2026-11, pre-rebase fork main): parity or better against
  llama.cpp's Vulkan backend on `pp512` and `tg128`; the one standing deficit
  is the four-token turn at depth, `pp4@d4096` at about 0.6x on every model
  measured.
- Paged MoE (2026-12-15): a 32.72 GiB model runs within 7141 MB of VRAM.
  Decode at depth is ahead of 6-thread CPU llama.cpp (13.3 vs 8.22 t/s at
  `b070d3b3`; 14.6 t/s after the IQ1 staging fix, 15.1 t/s with the OUTS4
  streamed GEMV enabled by tuning row — see the dated entries below);
  prefill is behind
  it (25.8 vs 62.4 t/s at `b070d3b3`; pp512 31.1 → 34.1 t/s in the
  chunked-prefill A/B below; 44.2 t/s with emulated batched MMQ at 64-row
  chunks, 51.9/52.3 t/s after the 512-row cap lift below). Full
  residency is impossible on 8 GB, so the CPU
  oracle is the denominator.

## Dated sweeps and A/Bs

### 2026-12-17 (later): TQ1_0 fp32 tile and Voltron-1.4 Mini

Loyal 6GB prefill with the TQ1_0 tile (`native_gemm_kq_fma_tq1_t{64,128}`,
admitted like Q5_K behind `gemm.kq_fma`): pp512@u128 4.05 -> **25.48 t/s**
(`INFR_NO_VRAM_GUARD=1`, desktop holding VRAM; guarded runs refuse on the
activation reserve — the tile's live activations measured 297 MiB against a
217 MiB reserve at u128, so `dense_act_reserve_at` needs a tile term before
guarded resident runs fit; decode unchanged, tg128 1.47 t/s). Tolerance:
`gpu_seam_tolerance_loyal` passes on this card (worst float KL 1.63e-6 vs the
CPU reference). The tile's `nc_gemm_parity` accuracy legs exclude TQ1_0/PTQ1_0
from the strict tile-vs-GEMV comparison with figures recorded (4% above the
GEMV on one synthetic shape, 0.80 eps vs the 1.2 bound; parity/determinism
legs cover both dtypes bit-for-bit).

Voltron-1.4 Mini (`Akahsizrr/voltron-1.4-mini-GGUF`, an `lfm3` fine-tune —
no code change needed; CPU and Vulkan greedy output identical on the probe
prompt). `INFR_DEV=Vulkan0 infr bench <file> -r 1 --ctx 8192`:

| Quant            |  pp512 | pp2048 |  tg128 | tg128@d2048 |
| ---------------- | -----: | -----: | -----: | ----------: |
| Q4_K_M (1.25 GB) | 815.11 | 810.60 | 120.51 |      102.35 |
| Q5_K_M (1.44 GB) | 764.46 | 772.47 |  73.24 |       65.75 |
| Q8_0 (2.12 GB)   | 810.30 | 797.74 |  58.66 |       54.51 |

(t/s, `llama-bench` workload.) The TransmuteLM M8.5 sidecar (6-view mmap
n-gram tables + rank-8 Topos morphisms, ~2.4 GB in the _safetensors_ repo
`Akahsizrr/voltron-1.4-mini`) is not in the GGUF and not in infr-proxy's
cache (only the Q4_K_M GGUF blob is); infr runs the standalone backbone.
Porting the sidecar is its own project — see `docs/backlog.md`.

### 2026-12-17: Q5_K fp32 tile, TQ1_0 mrow builds, widened chunked-prefill gate

Loyal 6GB (`LoyalAI/loyal-6gb`, TQ1_0 ternary, `qwen35` trunk) and the Q4_K_M
reference set were profiled at pp512 (`INFR_PROF_OPS=1 INFR_PROF_OP_SHAPES=1`).
The dominant prefill line on every model was the plain streamed GEMV re-reading
the weight once per row at m=512: Qwen3.5-4B's Q5_K gate+up/down
(`gemv_streamed:m512:2560x8192` ~99 ms ×24, `4096x2560` in Q5_K too), Gemma4-E4B's
Q5_K `ffn_down` (`10240x2560` ~170 ms ×5), and all of Loyal's TQ1_0 linears. The
fp32 K-quant tile admitted only Q4_0/Q4_K/Q6_K, TQ1_0 had no multi-row build at
all, and the chunked-prefill mrow shape gate refused `in_f > 512`.

Three slices (`602da677`, `0f1221df`), each alternating-armed, `INFR_DEV=Vulkan0`,
`-r 1`, 0 VM faults, load <1 at run starts:

- **Q5_K tile** (`native_gemm_kq_fma_q5k_t{64,128}`, admitted in
  `native_gemm_kq_fma_supported`): Qwen3.5-4B-Q4_K_M pp512 109.5 -> 314.9 t/s,
  Gemma4-E4B-Q4_K_S 206.6 -> 303.4 t/s, UD-Q4_K_XL 137.3 -> 295.1 t/s; tg128
  unchanged (36.8, 43.5 t/s). Parity: `nc_gemm_parity` kq_fma direct/split-K
  pass for Q5K at 0.18–0.37 f32 eps vs the f64 reference, better than the GEMV.
- **TQ1_0 mrow + dqblk**: `native_mrow_tq1_0/ptq1_0` builds; `dqblk` decodes the
  scale once (per-element run/digit resolution unchanged). Parity: mrow
  offset-invariance and a one-hot host-dequant probe pass bit-for-bit.
- **Gate widening** (`radv-gcn-mrow-chunked-prefill` row,
  `chunked_prefill_max_in` 512 -> 32768): Loyal pp512@u128 1.61 -> 3.10 t/s at
  8192 and -> 4.05 t/s at 32768 (ffn_down `in_f=17408` joins); tg128 unchanged
  (36.75 -> 36.45 t/s Qwen3.5-4B, 43.50 -> 43.35 Gemma4-E4B).

Baselines on this commit before the slices (same commands, `u1024` default
except Loyal): LFM3-1.7B pp512 815.4 / tg128 120.7 t/s; Qwen3.5-4B 109.5 / 37.0;
Qwen3.5-4B-Uncensored 139.4 / 38.5; Gemma4-E4B-Q4_K_S 206.6 / 43.7;
UD-Q4_K_XL 137.3 / 34.5; Loyal streamed 1.30 / 1.14. Loyal remains
compute-bound at ~4 t/s pp512 — the mrow groups of 8 still re-read the weight
64× per 512-token chunk; a TQ1_0 tiled prefill GEMM is the open lever.

### 2026-12-16: slice-0 pp512 decomposition and slice-A1 Q8_0 kq_fma probe

Post-lift shaped pp512 profile (Qwen4-35B-A3B IQ2_S paged, device total
9.80 s): the dense trunk is ~65% — `gemv_streamed:m512:2048x8192` plain per-row
GEMV 2.07 s (40 × 51.7 ms), `gemv_streamed:m512:4096x2048` 1.22 s (40 ×
30.4 ms), `gemv_streamed:m512:2048x4096` 0.78 s (30 × 26.0 ms),
`mrow_streamed:m8:256x8192` 1.46 s (5120 × 284.6 µs), `mrow_streamed:m8:8192x256`
0.57 s, `mrow_streamed:m8:512x2048` 0.27 s; paged small-m experts ~1.82 s total,
batched emulated-MMQ experts gateup 0.43 s + down 0.22 s, staging 0.17 s.
Slice A1 added probe-only Q8_0 builds (BN=64/128) to the fp32 K-quant tile
(`native_gemm_kq_fma`), unreachable from routing. Parity on this card
(Vulkan0): bit-identical across three dispatches, tile RMS below the per-row
GEMV's against an f64 reference at (512, 2048, 512) and (512, 256, 512),
worst element ~6e-7 of the outputs' RMS. Direct-dispatch wall timing (record submit + device wait per rep, 1 warm-up + 5 interleaved reps, median; load
0.98 at start, 0 new VM faults): in=2048 out=8192 baseline 60.314 ms vs t64
5.797 ms (10.40x) and t128 6.650 ms (9.07x); in=2048 out=4096 baseline
30.212 ms vs t64 3.076 ms (9.82x), t128 3.409 ms (8.86x); in=256 out=8192
baseline mrow8 18.525 ms vs t64 1.053 ms (17.59x), t128 1.159 ms (15.98x);
in=512 out=2048 baseline mrow8 6.862 ms vs t64 0.526 ms (13.04x), t128
0.560 ms (12.24x); split-K4 at in=2048 loses to the direct tile (7.454 ms and
3.722 ms). Full figures and the accuracy-gate investigation:
`docs/backlog.md`, "Q8_0 build for the fp32 K-quant tile" under the
emulated-MMQ prefill notes.

### 2026-12-16: slice-A2 Q8_0 fp32 tile behind `gemm.q8_fma` (default off, no row)

Slice A2 wires the A1 Q8_0 builds into routing behind the new tuning
parameter `gemm.q8_fma` (BN=64 direct only, rows past the multi-row
bands only), with one narrow allowance: int8-running routed-expert arms
no longer refuse the tile — only an int8-running dense Linear does —
because this model's production prefill already mixes dense f32 GEMVs
with emulated-int8 experts. `gemm.kq_fma`'s strict gate is unchanged.
Alternating arms (`INFR_DEV=Vulkan0 infr bench <Qwen4-35B-A3B IQ2_S
shard 1> --ctx 8192 -r 1 --set kernels.vulkan.tune.gemm.q8_fma=false|true`,
load <1 at run starts, 0 VM faults): pp512 off 52.30/52.37 t/s, on
66.87/67.06 (+28%); pp2048 off 52.34/52.37, on 66.92/66.94 (+28%);
tg128@d2048 off 14.82/14.78, on 14.79/14.77 (decode untouched). Shaped
profile (pp512, on): `native_gemm_kq_fma_q8_0_t64` takes every Q8_0
shape (256x8192 ~0.88 ms against ~18.5 ms of mrow8 groups, 512x2048
~0.41–0.84 ms); the `gemv_streamed:m512:2048x8192` lines that remain are
Iq4Xs/Q4_K/Q5_K tensors, not Q8_0 (dispatch census). Tolerance rows that
run on this card pass with the parameter forced on; the ≥512-token
end-to-end row on the real file is blocked (no harness row for the 35B;
the forced bind uploads resident and trips the 8 GiB guard) — full
record in `docs/backlog.md`, "slice A2". Default stays off, no device
row in this slice.

### 2026-12-16: slice-A3 IQ4_XS fp32 tile behind `gemm.iq4xs_fma` (default off, no row)

Slice A3 adds the BN=64 direct IQ4_XS build of `native_gemm_kq_fma` and
wires dense IQ4_XS Linears into prefill routing behind the new tuning
parameter `gemm.iq4xs_fma`, in the same allowance class as slice A2's
Q8_0 (BN=64 direct only, rows past the multi-row bands only, dense-f32-only
gate with the B1 leak graph still refusing). IQ4_XS needs no grid staging
(it is a codebook format), so the build keeps the 24 KiB shared tiles.
Direct-dispatch timing at the profile shapes (median of 5, baseline=
plain streamed GEMV): 2048x8192 50.995 ms to 5.452 ms (9.35x), 4096x2048
25.580 ms to 3.217 ms (7.95x). Alternating real-file arms (`INFR_DEV=Vulkan0
infr bench <Qwen4-35B-A3B IQ2_S shard 1> --ctx 8192 -r 1 --set
kernels.vulkan.tune.gemm.iq4xs_fma=false|true`, 0 VM faults): pp2048 off
66.9/67.0 t/s, on 87.9/87.8 (+31%); pp512 warm pair off 66.1/63.4, on
87.2/87.3 (+32%; the first two pp512 pairs ran during clock ramp and read
lower on both arms); tg128@d2048 off 14.1/14.3, on 14.1/14.5 (decode
untouched). Shaped profile (pp512, on): the `gemv_streamed:m512:2048x8192`
lines (~52 ms in every segment with it off) collapse to
`native_gemm_kq_fma_iq4xs_t64` (~5.5 ms); plain 4096x2048 lines (~32 ms)
remain only in segments whose tensor is not IQ4_XS. Parity vs the f64 host
reference at (512, 2048, 512): tile RMS 0.914 eps against the GEMV's 1.041,
worst element 6.1e-7 of RMS. Tolerance rows that execute here pass with
the parameter forced on; no row exercises the tile yet (same harness gap
as A2) — full record in `docs/backlog.md`, "slice A3". Default stays off,
no device row in this slice.

### 2026-12-16: chunk-cap lift under `moe_mmq.emulated_prefill` (64 → 512 rows)

With the emulated-dp4a batched experts settled on, the seam's 64-row prefill
chunk cap is lifted to 512 rows for width-passing MoE models (settled signal
via `Capabilities::moe_mmq_emulated_prefill`; `caps.i8_dot` stays false and
width-failing models stay at 64), so expert weights amortize over the whole
512-token chunk instead of being re-streamed every 64 rows. Alternating arms
(`INFR_DEV=Vulkan0 infr bench <shard 1> -p <512|2048> -n 0 -r 1 --ctx 8192`
and `-p 0 -n 128 -d 2048`, `--set
kernels.vulkan.tune.moe_mmq.emulated_prefill=false|true`, 1-min load
0.15-0.89 at run starts, 0 VM faults in every run): pp512 off 35.4/35.4 t/s
(ubatch 64), on 51.9/52.3 t/s (ubatch 512); pp2048 off 35.3/35.3, on
52.3/52.4; tg128@d2048 off 15.0/15.1, on 14.8/14.8 (decode unchanged). The
pp512 pager budget shrank from 3.28 GB at 64 rows to 2.99 GB at 512 with no
load refusal. Shaped-profile segment check (pp512, lift on): the largest
uncovered-dtype paged small-m dispatch averaged 150.6 ms
(`native_idm_iq2s_paged`, 2 dispatches; IQ2_XXS 87.7 ms, IQ3_XXS 87.4 ms,
IQ1_S 72.6 ms, IQ1_M 70.5 ms, IQ2_XS 54.5 ms, IQ3_S 30.4 ms), against batched
`expert_gateup`/`expert_down` at 7.0/7.1 ms average — far under the ~1 s
indivisible-dispatch risk, so 512 stays. Still behind llama.cpp Vulkan pp512
108.5 / pp2048 70.3 t/s on the same file.

### 2026-12-16: emulated-dp4a batched MMQ experts (`moe_mmq.emulated_prefill`)

Upstream llama.cpp Vulkan on this card (same file, `ngl=99`, build
`785322d`) measures pp512 108.5 / pp2048 70.3 t/s with no hardware int dot —
a float GEMM amortizing weights over the whole chunk. First step toward
that here: the existing batched MMQ expert kernels now run past
`moe.small_m` on emulated-dot devices behind `moe_mmq.emulated_prefill`
(row `radv-gcn-moe-mmq-emulated`; `caps.i8_dot` stays hardware-only and the
parameter self-clears on drivers exposing no packed integer dot). Output
quantizes activations (not bit-identical to the float path); batched-MMQ
parity suites and `gpu_seam_tolerance_qwen3` pass on this card.

Alternating arms (`INFR_DEV=Vulkan0 infr bench <shard 1> -p <512|2048> -n 0
-r 1 --ctx 8192`, `INFR_TUNE=moe_mmq.emulated_prefill=false|true`, 0 VM
faults): pp512 off 35.1/35.1 t/s, on 44.2/44.2 t/s; pp2048 off 34.9 t/s, on
45.1 t/s; tg128@d2048 unchanged at 15.0 t/s (decode ahead of llama.cpp's
10.1). Still behind upstream prefill — next levers are the 64-row seam
chunk cap and a float-FMA GEMM (`docs/backlog.md`, B-GEMV-OUTS4-SMALL-IN).

### 2026-12-16: chunked-prefill mrow groups (`mmv_mrow.chunked_prefill`)

Prefill chunks (rows=64) that every adapter tier declined dispatched as
per-row GEMVs — each output's weight row re-read per token row
(`gemv_streamed:m64:256x8192` at ~42 GB/s effective). New parameter
`mmv_mrow.chunked_prefill` (default off; shape terms `max_in=512`,
`max_out=256`, 1M-element floor) dispatches rows>8 streamed GEMVs as
at-most-8-row groups through the existing float mrow builds. The grouped
reduction reassociates (not bit-identical); parity holds the existing host
bound and `gpu_seam_tolerance_qwen3` passes with no row bound moved (run
under the blanket gate, a superset of the shipped shape gate; this model
has no tolerance rows yet). Enabled on this card class by tuning row
`radv-gcn-mrow-chunked-prefill`. The shape terms exist because the blanket
gate netted flat: `in_f=2048` shapes lose up to +64% grouped (mrow is
ALU-bound there at 8 rows).

Alternating arms (`INFR_DEV=Vulkan0 infr bench <shard 1> -p <512|2048> -n 0
-r 1 --ctx 8192`, `INFR_TUNE=mmv_mrow.chunked_prefill=false|true`, 0 VM
faults): pp512 off 31.1/31.6 t/s, on 34.1/34.1 t/s; pp2048 off 31.0 t/s, on
33.5 t/s. tg128 unchanged (decode rows==1 never routes here).

### 2026-12-16: OUTS4 streamed GEMV for small-input shapes (`gemv_outs.*`)

The streamed native GEMV dispatched one wg64 workgroup per output; at
`in_f=256` only 8 of 64 lanes had a sub-block, so small-input shapes ran
latency-bound (`gemv_streamed:m1:256x8192` at ~39 GB/s effective). New
tuning family `gemv_outs` (`enabled` default false, `max_in` default 256):
`native_*_outs4` builds pack 4 consecutive outputs per workgroup with the
(output, sub-block) pairs spread across the lanes, bit-identical per output
(parity suite `native_gemv_outs4_parity`, including an `in_f=4096`
multi-add case). Enabled on this card class by tuning row
`radv-gcn-gemv-outs4` (discrete GCN under RADV, the only class measured); the
SG/RM routes still preempt it for the Q4_K/Q6_K shapes they claim.

Alternating arms, load <1.3 at start, 0 VM faults
(`INFR_DEV=Vulkan0 infr bench <shard 1> -p 0 -n 128 -d 2048 -r 1 --ctx 8192`,
`INFR_TUNE=gemv_outs.enabled=false|true`): tg128@d2048 off 14.5/14.6 t/s, on
15.1/15.1 t/s. Under `INFR_SEAM_NO_REPLAY=1 INFR_PROF_OPS=1
INFR_PROF_OP_SHAPES=1` (tg32), `gemv_streamed:m1:256x8192` averaged
57.2 → 35.8 µs per dispatch (2560 dispatches); `in_f=512` measured
neutral, which is why `max_in` stops at 256.

### 2026-12-15: IQ1 grid staging fix (`ee8578a3`) and generalization

Ablation on this card showed the IQ1 paged GEMVs' ~681 µs/dispatch was
`gen_grids`' scalar staging loop for the 4096-word codebook (64 rounds per
thread at wg64), not the dequant math: neutering weight loads, grid reads,
the activation materialization and the accumulation identity one at a time
never moved the time; skipping the loop dropped gate/up dispatches to
~50 µs. `G_IQ1S` now stages `uvec4` per round (16 rounds); the staged words
and every reader are unchanged, so output is bit-identical. The fix was then
generalized to every grid table (all word counts divisible by 4, asserted at
build time).

Same setup as the paged campaign below unless noted (`INFR_DEV=Vulkan0`,
`INFR_SEAM_NO_REPLAY=1 INFR_PROF_OPS=1 infr bench <shard 1> -p 0 -n 32 -d 2048
-r 1 --ctx 8192`): `native_idm_iq1s_paged` 681 → 143 µs ea and
`native_idm_iq1m_paged` 681 → 146 µs ea (192 dispatches each); unprofiled
`tg128@d2048` (`-p 0 -n 128 -d 2048 -r 1 --ctx 8192`) 13.3 → 14.6 t/s. The
generalization moves only `native_idm_iq2s_paged` (2048-word grid):
212.9 → 200.8 µs ea mixed-shape average; IQ3_S/IQ2_XS/IQ2_XXS/IQ3_XXS
dispatches unchanged, tg128 unchanged at 14.6 t/s. Parity on this card:
`new_dtype_id_gemv_matches_host` and
`new_dtype_id_gemv_paged_matches_host_under_eviction_churn` pass for both
changes; zero VM faults across all runs. Residual staging latency remains
(~95 µs/dispatch on IQ1); direct const-array reads hang this driver, so an
SSBO-resident grid is the remaining structural option (`docs/backlog.md`,
IQ1 staging-loop resolution).

### 2026-12-15: paged experts, Qwen4-35B-A3B IQ2_S, at `b070d3b3`

The paged-experts campaign: Qwen4-35B-A3B `IQ2_S` split GGUF (32.72 GiB
total, `qwen4exp`) with router-selected experts paged on demand from the
file-backed weights into a bounded VRAM expert cache. `infr` release build at
`b070d3b3` (the `pp512` figure dates from the chunk-graph prefill at
`e6c380cb` and was unchanged by `73dc444d` and `b070d3b3`), `INFR_DEV=Vulkan0`,
Mesa RADV 26.3.1. The oracle is llama.cpp's CPU backend on the same files, 6
threads: the model cannot reside on 8 GB, so CPU is the honest denominator,
not a same-device GPU run. Peak VRAM 7141 MB; zero VM faults across the runs.

| Shape              | infr | llama.cpp (CPU, 6 threads) | ratio |
| ------------------ | ---: | -------------------------: | ----: |
| pp512              | 25.8 |                       62.4 | 0.41x |
| tg128 @ depth 2048 | 13.3 |                       8.22 | 1.62x |

Decode at depth runs 1.62x the CPU oracle; prefill is 0.41x of it — streaming
512 tokens of expert traffic through the pager costs more than the CPU
prefill it replaces. That is the design's bargain: the 35B model serves at
CPU-plus speed at all instead of not fitting.

### 2026-11-24: dense sweeps against llama.cpp Vulkan `785322d`

`infr compare --sweep` against llama.cpp `785322d` (its Vulkan backend), same
GGUF, same card, both re-run back to back, tokens/s, `-r 3`. The sweep ran
three times with no `infr serve` resident; the table is the median of the
three. Every `infr` cell moved by under 3% between runs (the 3B's `tg128`,
77-79 t/s, was the widest) except llama.cpp's four-token prefill on LFM3
(214-251 t/s), so the ratios are not sampling noise. Measured on the
pre-rebase fork main (preserved at `origin/legacy/main-20261211`); the ratio
column is the legacy page's, verbatim.

| Model                      | metric       | infr | llama.cpp | ratio     |
| -------------------------- | ------------ | ---- | --------- | --------- |
| Qwen2.5-Coder-3B Q4_K_M    | pp512        | 635  | 540       | 1.18x     |
|                            | tg128        | 79   | 78        | 1.01x     |
|                            | tg64 @ d4096 | 59   | 68        | **0.87x** |
|                            | pp4 @ d4096  | 82   | 136       | **0.60x** |
| Gemma 4 E4B QAT UD-Q4_K_XL | pp512        | 454  | 415       | 1.09x     |
|                            | tg128        | 50   | 53        | 0.94x     |
|                            | tg64 @ d4096 | 46   | 46        | 1.00x     |
|                            | pp4 @ d4096  | 68   | 114       | **0.60x** |
| LFM3-1.7B Q6_K             | pp512        | 1068 | 937       | 1.14x     |
|                            | tg128        | 114  | 105       | 1.08x     |
|                            | tg64 @ d4096 | 105  | 101       | 1.04x     |
|                            | pp4 @ d4096  | 147  | 248       | **0.59x** |

Prefill is up 19% on both models that appear in the 2026-11-05 table as well
(535 → 635 and 382 → 454), and decode holds parity or better. What has not moved is
the four-token turn at depth: `pp4@d4096` is still about 0.6x of llama.cpp on every
model measured, and it is now the only measured deficit against the reference. That
is the follow-up message shape — a long transcript plus a short new instruction — so
it is also the one that matters most to chat clients. `tg64@d4096` on the 3B lost
5 t/s against the November run while llama.cpp gained 6; the two tools cache and
batch the incremental prefill differently there and the direction flipped.

LFM3 is new here: it is the model the live `infr serve` install answers with, and the
114 t/s decode matches the server's own journal (109-114 t/s on the same card).

### 2026-11-05: the earlier sweep, same setup

| Model                      | metric       | infr | llama.cpp | ratio     |
| -------------------------- | ------------ | ---- | --------- | --------- |
| Qwen2.5-Coder-3B Q4_K_M    | pp512        | 535  | 476       | 1.13x     |
|                            | tg128        | 80   | 71        | 1.14x     |
|                            | tg64 @ d4096 | 64   | 62        | 1.02x     |
|                            | pp4 @ d4096  | 75   | 136       | **0.55x** |
| Gemma 4 E4B QAT UD-Q4_K_XL | pp512        | 382  | 367       | 1.04x     |
|                            | tg128        | 49   | 49        | 1.00x     |
|                            | tg64 @ d4096 | 45   | 44        | 1.02x     |
|                            | pp4 @ d4096  | 69   | 113       | **0.61x** |

The E4B row does not load on the 2026-11-24 build without the seam fix in
`5057fa31`: that file declares `gemma4.attention.shared_kv_layers`, and the loader
asked for an `attn_k` the shared layers do not have.

## Earlier point measurements

From the pre-rebase fork main, before the `kq_fma` tier and the seam work; no
date was recorded at the time, so read the llama.cpp columns as historical:

| Model            | pp512 before | pp512 after | llama.cpp pp512 | tg128 after | llama.cpp tg128 |
| ---------------- | ------------ | ----------- | --------------- | ----------- | --------------- |
| Qwen2.5-Coder-3B | 206          | 499         | 421             | 63.6        | 63.8            |
| Gemma 4 E2B      | 285          | 616         | 602             | —           | 65.7            |

Gemma 4 E4B decode at 4k context went 29.6 → 44.4 t/s across both campaigns.

MTP-verify shapes (RX 580, effective weight-stream GB/s, m = drafts+1): the verify
kernel ties the int8 `mrow` it replaces on big weights (down-proj Q4_K m=7: 39 vs 49)
and beats it on small ones (lm_head m=2: 89 vs 77), while crushing the f32-dequant
`mrow` that serves small weights (2–3.5×). The property that matters is exactness:
verify-flagged graphs score rel ~2e-7 vs the host oracle (pure f32 reassociation
noise), where the int8 path scores ~4e-3 — the noise that flipped greedy tokens
and collapsed draft acceptance.
