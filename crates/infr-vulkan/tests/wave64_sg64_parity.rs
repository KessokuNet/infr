//! Wave64-native (`-DSG=64`, plain full-wave subgroup ops) vs emulated (`-DSG=32` workgroups run
//! as 32-lane halves through `wave64.glsl`) decode GEMV for the Q6_K projection band
//! (`native_gemv_sg.comp`, `gemv_sg.wave64_native`).
//!
//! The two builds partition the float accumulation differently, so each leg is held to a host f64
//! reference with a reassociation-tolerant bound rather than to the other leg. On a wave64 device
//! the test also asserts that the native leg built a `*_sg64` kernel and the emulated leg did not;
//! elsewhere the SG=64 builds are never selected and only the reference check runs.
//!
//! Run: `cargo test -p infr-vulkan --test wave64_sg64_parity -- --ignored --nocapture`
use infr_core::backend::{Backend, Buffer, BufferUsage};
use infr_core::DType;
use infr_vulkan::VulkanBackend;

/// Largest error either leg may show, relative to the row's summed magnitudes: about 80 f32 ulps,
/// room for any summation order over these widths.
const REL_BOUND: f64 = 1e-5;

fn backend(native: bool) -> Option<VulkanBackend> {
    let value = if native { "true" } else { "false" };
    let cfg = infr_testkit::gpu_env::env_config_with_tune(&[("gemv_sg.wave64_native", value)]);
    infr_testkit::gpu_or_skip(VulkanBackend::new_with(std::sync::Arc::new(cfg)))
}

fn run_leg(
    be: &VulkanBackend,
    w: &[u8],
    xv: &[f32],
    in_f: usize,
    out_f: usize,
    nr: u32,
) -> Vec<f32> {
    let (arena, addr) = be.alloc_arena_bda(w.len()).unwrap();
    be.upload(arena.as_ref(), w).unwrap();
    let x = be.alloc(xv.len() * 4, BufferUsage::Activations).unwrap();
    be.upload(x.as_ref(), bytemuck::cast_slice(xv)).unwrap();
    let y = be.alloc(out_f * 4, BufferUsage::Activations).unwrap();
    let rec = be.recorder().unwrap();
    rec.linear_native_sg_at(DType::Q6K, addr, 0, x.as_ref(), y.as_ref(), in_f, out_f, nr);
    rec.finish().unwrap();
    let mut got = vec![0f32; out_f];
    be.download(y.as_ref(), bytemuck::cast_slice_mut(&mut got))
        .unwrap();
    got
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn wave64_native_sg_gemv_matches_the_host_reference() {
    let (Some(native), Some(emulated)) = (backend(true), backend(false)) else {
        return;
    };
    // Decode shapes in the subgroup GEMV's band (Q6_K down / o projections).
    for (in_f, out_f) in [(4096usize, 4096usize), (4096, 2048), (12288, 4096)] {
        let (w, _) =
            infr_testkit::case_inputs(infr_testkit::LinearCase::new(DType::Q6K, 1, in_f, out_f));
        let wq = infr_testkit::dequant_oracle(DType::Q6K, &w);
        let xv = infr_testkit::gen_f32(in_f, 11 + in_f);
        for nr in [2u32, 4, 8] {
            let got_nat = run_leg(&native, &w, &xv, in_f, out_f, nr);
            let got_emu = run_leg(&emulated, &w, &xv, in_f, out_f, nr);
            // Error relative to the summed magnitudes, the quantity f32 rounding scales with, so
            // both legs answer to the same bound whatever their summation order.
            let (mut rel_nat, mut rel_emu, mut max_cross) = (0f64, 0f64, 0f32);
            for o in 0..out_f {
                let row = &wq[o * in_f..(o + 1) * in_f];
                let (mut want, mut mag) = (0f64, 0f64);
                for (a, b) in row.iter().zip(&xv) {
                    want += *a as f64 * *b as f64;
                    mag += (*a as f64 * *b as f64).abs();
                }
                let mag = mag.max(f64::MIN_POSITIVE);
                rel_nat = rel_nat.max((got_nat[o] as f64 - want).abs() / mag);
                rel_emu = rel_emu.max((got_emu[o] as f64 - want).abs() / mag);
                max_cross = max_cross.max((got_nat[o] - got_emu[o]).abs());
            }
            println!(
                "Q6_K {in_f}x{out_f} nr {nr}: max |err|/sum|a*b| native {rel_nat:.2e}, emulated \
                 {rel_emu:.2e}; max cross-leg diff {max_cross:.3e}"
            );
            assert!(
                rel_nat <= REL_BOUND,
                "{in_f}x{out_f} nr {nr}: native {rel_nat:.2e}"
            );
            assert!(
                rel_emu <= REL_BOUND,
                "{in_f}x{out_f} nr {nr}: emulated {rel_emu:.2e}"
            );
        }
    }
    let nat = native.built_kernel_names();
    let emu = emulated.built_kernel_names();
    if nat.iter().any(|n| n.ends_with("_sg64")) {
        assert!(
            emu.iter().all(|n| !n.ends_with("_sg64")),
            "the emulated leg built an _sg64 kernel: {emu:?}"
        );
    } else {
        println!("not a wave64 device: no _sg64 kernel was selected, reference check only");
    }
}

/// Cold-weight bandwidth A/B of the two legs at Q6_K decode shapes, the working set sized past the
/// device's last-level cache so the figure is DRAM bandwidth. `finish()` submits and waits, so the
/// host timer is GPU time.
///
/// Run: `cargo test -p infr-vulkan --test wave64_sg64_parity wave64_sg64_bw -- --ignored --nocapture`
#[test]
#[ignore = "requires a Vulkan GPU (perf micro-bench)"]
fn wave64_sg64_bw() {
    let (Some(native), Some(emulated)) = (backend(true), backend(false)) else {
        return;
    };
    for (label, in_f, out_f) in [("o", 4096usize, 4096usize), ("down", 12288, 4096)] {
        let (w, _) =
            infr_testkit::case_inputs(infr_testkit::LinearCase::new(DType::Q6K, 1, in_f, out_f));
        let wbytes = w.len();
        let n_w = (200usize << 20).div_ceil(wbytes).clamp(3, 24);
        let xv = infr_testkit::gen_f32(in_f, 3 + in_f);
        let prep = |be: &VulkanBackend| {
            let ws: Vec<(Box<dyn Buffer>, u64)> = (0..n_w)
                .map(|_| {
                    let (a, addr) = be.alloc_arena_bda(wbytes).unwrap();
                    be.upload(a.as_ref(), &w).unwrap();
                    (a, addr)
                })
                .collect();
            let x = be.alloc(in_f * 4, BufferUsage::Activations).unwrap();
            be.upload(x.as_ref(), bytemuck::cast_slice(&xv)).unwrap();
            let y = be.alloc(out_f * 4, BufferUsage::Activations).unwrap();
            (ws, x, y)
        };
        let reps = (n_w * 4).max(40);
        let bench = |be: &VulkanBackend,
                     ws: &[(Box<dyn Buffer>, u64)],
                     x: &dyn Buffer,
                     y: &dyn Buffer,
                     nr: u32|
         -> f64 {
            let run = || {
                let rec = be.recorder().unwrap();
                for r in 0..reps {
                    rec.linear_native_sg_at(DType::Q6K, ws[r % n_w].1, 0, x, y, in_f, out_f, nr);
                }
                rec.finish().unwrap();
            };
            run();
            let t = std::time::Instant::now();
            run();
            let us = t.elapsed().as_secs_f64() * 1e6 / reps as f64;
            wbytes as f64 / (us * 1e-6) / 1e9
        };
        let (nws, nx, ny) = prep(&native);
        let (ews, ex, ey) = prep(&emulated);
        for nr in [2u32, 8] {
            let (mut nat, mut emu) = (0f64, 0f64);
            for _ in 0..5 {
                emu = emu.max(bench(&emulated, &ews, ex.as_ref(), ey.as_ref(), nr));
                nat = nat.max(bench(&native, &nws, nx.as_ref(), ny.as_ref(), nr));
            }
            println!(
                "{label} {in_f}x{out_f} Q6_K nr {nr}: sg64-native {nat:.1} GB/s, sg32-emulated {emu:.1} GB/s ({:+.1}%)",
                (nat / emu - 1.0) * 100.0
            );
        }
    }
}
