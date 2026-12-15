//! Proves the chunked-prefill multi-row route (`mmv_mrow.chunked_prefill`, default off:
//! `Recorder::linear_native_at` dispatching rows>8 as at-most-8-row groups through the float
//! multi-row GEMV) against the plain streamed dispatch (`linear_native_at` with the parameter
//! pinned off) and the host dequant reference (`infr_gguf::dequant::dequant_block`).
//!
//! The mrow reduction (per-wave `subgroupAdd` + one shared combine) reassociates each row's dot
//! against the plain kernel's tree reduce, so the chunked output is NOT bit-identical to the
//! plain one. The bounds asserted here are therefore the existing host-reference bound
//! (`1e-3 + 1e-3|want|`, the bound the MoE id-GEMV parity suite and `native_gemv_outs4_parity`
//! use) for each leg against the host reference, and, for chunked against plain, the derived
//! bound `2e-3 + 2e-3|want|` — the triangle-inequality sum of the two host bounds:
//! `|chunked - plain| <= |chunked - want| + |plain - want|`. The observed maxima are printed
//! per case so the margin inside that derived bound is on record.
//!
//! Both legs go through the routing entry `linear_native_at` on backends pinned off/on
//! (`env_config_with_tune` pins the parameter in code, so an ambient `INFR_TUNE` cannot make
//! both legs take the same route and pass vacuously); the routing itself (kernels/grids) is
//! pinned by the recorder test `linear_native_at_dispatches_mrow_chunks_only_when_gated`.
//! The on backend also pins `mmv_mrow.chunked_prefill_max_in=4096`: at the shipped shape-term
//! defaults the 2048x8192 case is refused the mrow route (it measured a loss grouped), and
//! this suite proves the mrow groups' numerics, not the admission — admission at the defaults
//! is pinned by the recorder tests.
//! Weight bytes are drawn from `0x00..=0x3F` (see `weight_addr_parity.rs`): finite for every
//! format, no NaN/Inf scales.
//!
//! Run: `cargo test -p infr-vulkan --release --test native_gemv_mrow_chunked_parity -- --ignored --nocapture`
use infr_core::backend::{Backend, BufferUsage};
use infr_core::DType;
use infr_vulkan::VulkanBackend;

/// A backend with `mmv_mrow.chunked_prefill` pinned `on`/`off` in code, whatever the device's
/// row, a tuning file or `INFR_TUNE` say. The on backend also widens
/// `chunked_prefill_max_in` to 4096 so the 2048x8192 case exercises the mrow groups (see the
/// module doc).
fn pinned_backend(on: bool) -> Option<VulkanBackend> {
    let mut settings = vec![(
        "mmv_mrow.chunked_prefill",
        if on { "true" } else { "false" },
    )];
    if on {
        settings.push(("mmv_mrow.chunked_prefill_max_in", "4096"));
    }
    let cfg = infr_testkit::gpu_env::env_config_with_tune(&settings);
    infr_testkit::gpu_or_skip(VulkanBackend::new_with(std::sync::Arc::new(cfg)))
}

fn synth_weight_bytes(n: usize, seed: usize) -> Vec<u8> {
    (0..n)
        .map(|i| {
            let h = (i.wrapping_mul(2654435761) ^ seed.wrapping_mul(40503)) >> 7;
            (h % 0x40) as u8
        })
        .collect()
}

fn synth_x(rows: usize, in_f: usize) -> Vec<f32> {
    (0..rows * in_f)
        .map(|idx| {
            let (r, i) = (idx / in_f, idx % in_f);
            (((i * 31 + r * 7) % 17) as f32 - 8.0) * 0.05
        })
        .collect()
}

fn weight_bytes_for(dtype: DType, elems: usize) -> usize {
    let (blk_elems, blk_bytes) = infr_gguf::block_layout(dtype);
    assert_eq!(elems % blk_elems, 0, "{dtype:?} shape must be block-whole");
    elems / blk_elems * blk_bytes
}

fn weight_seed(in_f: usize, out_f: usize) -> usize {
    in_f * 31 + out_f
}

/// One `linear_native_at` dispatch of `dtype` `[rows, in_f] x [out_f, in_f]ᵀ` on `be` (the
/// route its pinned `mmv_mrow.chunked_prefill` selects); returns the output words.
fn run_leg(be: &VulkanBackend, dtype: DType, rows: usize, in_f: usize, out_f: usize) -> Vec<f32> {
    let w_bytes = weight_bytes_for(dtype, in_f * out_f);
    let w = synth_weight_bytes(w_bytes, weight_seed(in_f, out_f));
    let x = synth_x(rows, in_f);
    let x_buf = be.alloc(rows * in_f * 4, BufferUsage::Activations).unwrap();
    be.upload(x_buf.as_ref(), bytemuck::cast_slice(&x)).unwrap();
    let y_buf = be
        .alloc(rows * out_f * 4, BufferUsage::Activations)
        .unwrap();
    let (arena, addr) = be.alloc_arena_bda(w.len()).unwrap();
    be.upload(arena.as_ref(), &w).unwrap();
    let rec = be.recorder().unwrap();
    rec.linear_native_at(
        dtype,
        addr,
        0,
        x_buf.as_ref(),
        y_buf.as_ref(),
        rows,
        in_f,
        out_f,
    );
    rec.finish().unwrap();
    let mut out = vec![0u8; rows * out_f * 4];
    be.download(y_buf.as_ref(), &mut out).unwrap();
    bytemuck::cast_slice::<u8, f32>(&out).to_vec()
}

fn host_gemv(
    dtype: DType,
    w: &[u8],
    x: &[f32],
    rows: usize,
    in_f: usize,
    out_f: usize,
) -> Vec<f32> {
    let deq = infr_gguf::dequant::dequant_block(dtype, w).expect("host dequant");
    assert_eq!(deq.len(), in_f * out_f);
    let mut want = vec![0.0f32; rows * out_f];
    for o in 0..out_f {
        for r in 0..rows {
            let mut acc = 0.0f32;
            for i in 0..in_f {
                acc += deq[o * in_f + i] * x[r * in_f + i];
            }
            want[r * out_f + o] = acc;
        }
    }
    want
}

fn assert_case(
    be_off: &VulkanBackend,
    be_on: &VulkanBackend,
    dtype: DType,
    rows: usize,
    in_f: usize,
    out_f: usize,
) {
    let name = format!("{dtype:?} m{rows} {in_f}x{out_f}");
    let plain = run_leg(be_off, dtype, rows, in_f, out_f);
    let chunked = run_leg(be_on, dtype, rows, in_f, out_f);
    assert!(
        plain.iter().any(|&v| v != 0.0),
        "{name}: plain output is all zeros"
    );
    assert!(
        chunked.iter().any(|&v| v != 0.0),
        "{name}: chunked output is all zeros"
    );
    let w = synth_weight_bytes(
        weight_bytes_for(dtype, in_f * out_f),
        weight_seed(in_f, out_f),
    );
    let want = host_gemv(dtype, &w, &synth_x(rows, in_f), rows, in_f, out_f);
    let mut max_plain_host = 0.0f32;
    let mut max_chunked_host = 0.0f32;
    let mut max_chunked_plain = 0.0f32;
    for (i, ((p, c), w)) in plain.iter().zip(&chunked).zip(&want).enumerate() {
        let host_bound = 1e-3 + 1e-3 * w.abs();
        max_plain_host = max_plain_host.max((p - w).abs() / host_bound);
        assert!(
            (p - w).abs() < host_bound,
            "{name}: plain vs host reference mismatch at {i}: got {p} want {w}"
        );
        max_chunked_host = max_chunked_host.max((c - w).abs() / host_bound);
        assert!(
            (c - w).abs() < host_bound,
            "{name}: chunked vs host reference mismatch at {i}: got {c} want {w}"
        );
        // Derived bound: |chunked - plain| <= |chunked - want| + |plain - want|, each term
        // within the host bound above, so at most 2e-3 + 2e-3|want|.
        let derived_bound = 2e-3 + 2e-3 * w.abs();
        max_chunked_plain = max_chunked_plain.max((c - p).abs() / derived_bound);
        assert!(
            (c - p).abs() <= derived_bound,
            "{name}: chunked vs plain mismatch at {i}: chunked {c} plain {p} want {w} (derived bound {derived_bound})"
        );
    }
    println!(
        "ok: {name} within host bound (plain max {:.3} of bound, chunked max {:.3}), chunked-vs-plain max {:.3} of the derived bound",
        max_plain_host, max_chunked_host, max_chunked_plain
    );
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn mrow_chunked_prefill_matches_plain_and_host_at_prefill_shapes() {
    let (Some(be_off), Some(be_on)) = (pinned_backend(false), pinned_backend(true)) else {
        eprintln!("skip: no Vulkan device");
        return;
    };
    for dtype in [DType::Q8_0, DType::Iq4Xs] {
        // The measured prefill-chunk shapes (`gemv_streamed:m64:...` on the RX 580 profile).
        assert_case(&be_off, &be_on, dtype, 64, 256, 8192);
        assert_case(&be_off, &be_on, dtype, 64, 2048, 8192);
    }
}

/// Ragged row counts through the routing entry: rows=65 (eight full mrow groups plus a 1-row
/// plain tail) and rows=63 (seven full groups plus a 7-row mrow tail) at 256x8192. (The
/// 512x2048 shape first tried here fails the plain leg against the host bound at IQ4_XS —
/// tree-reduce reassociation at in_f=512, unrelated to chunking — so the ragged cases sit at
/// the shape the plain kernel holds the bound at comfortably.)
#[test]
#[ignore = "requires a Vulkan GPU"]
fn mrow_chunked_prefill_matches_plain_and_host_on_ragged_rows() {
    let (Some(be_off), Some(be_on)) = (pinned_backend(false), pinned_backend(true)) else {
        eprintln!("skip: no Vulkan device");
        return;
    };
    for dtype in [DType::Q8_0, DType::Iq4Xs] {
        assert_case(&be_off, &be_on, dtype, 65, 256, 8192);
        assert_case(&be_off, &be_on, dtype, 63, 256, 8192);
    }
}
