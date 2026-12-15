//! Proves the OUTS=4 multi-output streamed native GEMV (`native_gemv.comp -DOUTS4`,
//! `gemv_outs.*`) is BIT-IDENTICAL to the plain streamed build (`Recorder::linear_native_at`
//! with the parameter at its shipped default, off) — each (output, sub-block) dot lands in its
//! logical slot in the plain kernel's accumulation order, same sequential-in-w dot, same
//! tree-reduce per output; only the workgroup packing and lane assignment differ — and that
//! both stay within the usual host-reference bound
//! (`infr_gguf::dequant::dequant_block`, the bound the MoE id-GEMV parity suite uses).
//!
//! The plain leg goes through `linear_native_at` on a backend pinned to
//! `gemv_outs.enabled=false` (`pinned_off_backend` sets `INFR_TUNE` before constructing it, so
//! an ambient tune cannot make both legs dispatch OUTS4 and pass vacuously); the OUTS4 leg
//! calls `linear_native_outs4_at` directly, the
//! same direct-entry pattern `linear_native_rm_at`'s offset-invariance test uses. The ragged-tail
//! case (out_f % 4 != 0) is driven through the direct entry only — production routing refuses it
//! and the recorder routing test (`linear_native_at_dispatches_outs4_only_when_gated`) pins that
//! refusal to the plain kernel/grid.
//!
//! Weight bytes are drawn from `0x00..=0x3F` (see `weight_addr_parity.rs`): finite for every
//! format, no NaN/Inf scales.
//!
//! Run: `cargo test -p infr-vulkan --test native_gemv_outs4_parity -- --ignored --nocapture`
use infr_core::backend::{Backend, BufferUsage};
use infr_core::DType;
use infr_vulkan::VulkanBackend;

/// A backend whose tuning resolution pins `gemv_outs.enabled=false`: the plain leg must
/// dispatch the plain build no matter what `INFR_TUNE` the test process inherited.
fn pinned_off_backend() -> Option<VulkanBackend> {
    std::env::set_var("INFR_TUNE", "gemv_outs.enabled=false");
    infr_testkit::gpu_or_skip(VulkanBackend::new())
}

fn synth_weight_bytes(n: usize, seed: usize) -> Vec<u8> {
    (0..n)
        .map(|i| {
            let h = (i.wrapping_mul(2654435761) ^ seed.wrapping_mul(40503)) >> 7;
            (h % 0x40) as u8
        })
        .collect()
}

fn synth_x(n: usize) -> Vec<f32> {
    (0..n).map(|i| ((i % 17) as f32 - 8.0) * 0.05).collect()
}

fn weight_bytes_for(dtype: DType, elems: usize) -> usize {
    let (blk_elems, blk_bytes) = infr_gguf::block_layout(dtype);
    assert_eq!(elems % blk_elems, 0, "{dtype:?} shape must be block-whole");
    elems / blk_elems * blk_bytes
}

/// Byte offset a tensor sits at inside a shared arena: whole blocks and 256-byte aligned
/// (the same construction as `weight_addr_parity.rs::nonzero_off`).
fn nonzero_off(dtype: DType) -> usize {
    const ALIGN: usize = 256;
    let (_, blk_bytes) = infr_gguf::block_layout(dtype);
    let (mut a, mut b) = (blk_bytes, ALIGN);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    blk_bytes / a * ALIGN
}

#[derive(Clone, Copy, PartialEq)]
enum Leg {
    Plain,
    Outs4,
}

/// One dispatch of `dtype` GEMV `in_f x out_f` (rows=1) against `w` in a BDA arena parked at
/// arena offset 0 (`off == 0`) or behind a garbage prefix; returns the output words.
fn run_leg(
    be: &VulkanBackend,
    dtype: DType,
    in_f: usize,
    out_f: usize,
    leg: Leg,
    off: usize,
) -> Vec<u32> {
    let w_bytes = weight_bytes_for(dtype, in_f * out_f);
    let w = synth_weight_bytes(w_bytes, in_f * 31 + out_f);
    let x = synth_x(in_f);
    let x_buf = be.alloc(in_f * 4, BufferUsage::Activations).unwrap();
    be.upload(x_buf.as_ref(), bytemuck::cast_slice(&x)).unwrap();
    let y_buf = be.alloc(out_f * 4, BufferUsage::Activations).unwrap();
    let mut backing = if off > 0 {
        synth_weight_bytes(off, 0xBAD)
    } else {
        Vec::new()
    };
    backing.extend_from_slice(&w);
    let (arena, addr0) = be.alloc_arena_bda(backing.len()).unwrap();
    be.upload(arena.as_ref(), &backing).unwrap();
    let rec = be.recorder().unwrap();
    match leg {
        Leg::Plain => rec.linear_native_at(
            dtype,
            addr0 + off as u64,
            0,
            x_buf.as_ref(),
            y_buf.as_ref(),
            1,
            in_f,
            out_f,
        ),
        Leg::Outs4 => rec.linear_native_outs4_at(
            dtype,
            addr0 + off as u64,
            0,
            x_buf.as_ref(),
            y_buf.as_ref(),
            in_f,
            out_f,
        ),
    }
    rec.finish().unwrap();
    let mut out = vec![0u8; out_f * 4];
    be.download(y_buf.as_ref(), &mut out).unwrap();
    bytemuck::cast_slice::<u8, u32>(&out).to_vec()
}

fn host_gemv(dtype: DType, w: &[u8], x: &[f32], in_f: usize, out_f: usize) -> Vec<f32> {
    let deq = infr_gguf::dequant::dequant_block(dtype, w).expect("host dequant");
    assert_eq!(deq.len(), in_f * out_f);
    (0..out_f)
        .map(|o| (0..in_f).map(|i| deq[o * in_f + i] * x[i]).sum::<f32>())
        .collect()
}

fn assert_case(be: &VulkanBackend, dtype: DType, in_f: usize, out_f: usize) {
    let name = format!("{dtype:?} {in_f}x{out_f}");
    let plain = run_leg(be, dtype, in_f, out_f, Leg::Plain, 0);
    let outs4 = run_leg(be, dtype, in_f, out_f, Leg::Outs4, 0);
    assert!(
        plain.iter().any(|&b| b != 0),
        "{name}: plain output is all zeros"
    );
    assert_eq!(
        plain, outs4,
        "{name}: OUTS4 output is not bit-identical to the plain build"
    );
    // Host reference within the existing bound (moe_id_gemv_new_formats_parity::assert_close).
    let w = synth_weight_bytes(weight_bytes_for(dtype, in_f * out_f), in_f * 31 + out_f);
    let want = host_gemv(dtype, &w, &synth_x(in_f), in_f, out_f);
    let got: Vec<f32> = outs4.iter().map(|&b| f32::from_bits(b)).collect();
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!(
            (g - w).abs() < 1e-3 + 1e-3 * w.abs(),
            "{name}: OUTS4 vs host reference mismatch at {i}: got {g} want {w}"
        );
    }
    println!("ok: {name} bit-identical to plain, host reference within bound");
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn native_gemv_outs4_matches_plain_bit_identical() {
    let Some(be) = pinned_off_backend() else {
        eprintln!("skip: no Vulkan device");
        return;
    };
    for dtype in [DType::Q8_0, DType::Q4K, DType::Iq4Xs, DType::Iq2S] {
        // The measured latency-bound small-in shapes, plus a small whole-group shape.
        assert_case(&be, dtype, 256, 8192);
        assert_case(&be, dtype, 512, 2048);
        assert_case(&be, dtype, 256, 64);
    }
    // in_f=4096: nsub=128, so npair=512 > 64 lanes — slots take multiple adds, exercising
    // the increasing-s slot-reuse order the small shapes cannot reach (production routing
    // refuses this width at the default max_in; the direct entry is what is proven here).
    for dtype in [DType::Q8_0, DType::Q4K] {
        assert_case(&be, dtype, 4096, 64);
    }
}

/// OUTS4 reads its weight through the same BDA arena addressing as the plain build: parked
/// behind a garbage prefix at a non-zero offset it must still match the plain build at offset 0.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn native_gemv_outs4_matches_plain_at_nonzero_arena_offset() {
    let Some(be) = pinned_off_backend() else {
        eprintln!("skip: no Vulkan device");
        return;
    };
    for dtype in [DType::Q8_0, DType::Q4K, DType::Iq4Xs] {
        let plain = run_leg(&be, dtype, 256, 64, Leg::Plain, 0);
        let outs4 = run_leg(&be, dtype, 256, 64, Leg::Outs4, nonzero_off(dtype));
        assert_eq!(
            plain, outs4,
            "{dtype:?}: OUTS4 at a non-zero arena offset diverged"
        );
        println!("ok: {dtype:?} OUTS4 at non-zero arena offset bit-identical");
    }
}

/// A ragged output tail through the direct entry: the shader's per-output guards must leave
/// the tail outputs unwritten-seeming-equal — i.e. compute exactly the plain build's outputs
/// for out_f % 4 != 0 (production routing refuses this shape outright; see the routing test).
#[test]
#[ignore = "requires a Vulkan GPU"]
fn native_gemv_outs4_matches_plain_on_ragged_out_f() {
    let Some(be) = pinned_off_backend() else {
        eprintln!("skip: no Vulkan device");
        return;
    };
    for dtype in [DType::Q8_0, DType::Q4K] {
        assert_case(&be, dtype, 256, 66);
    }
}
