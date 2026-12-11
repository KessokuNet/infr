//! Declaring round-to-nearest-even for 16-bit floats on a compiled SPIR-V module.
//!
//! SPIR-V leaves the rounding of a conversion to `float16_t` implementation-defined unless the
//! module declares a rounding mode, and drivers disagree: RADV rounds to nearest even, while AMD's
//! proprietary driver truncates on RDNA2 — so every f16 the shaders store (the KV cache, the Q8
//! activation scales) came out up to one ulp low there, and a device's arithmetic stopped matching
//! every other device's. `glslc` has no flag for execution modes, so rather than editing every
//! shader and building each one twice (llama.cpp's `_rte` variants), [`with_rte_f16`] adds the
//! declaration to a module at pipeline-creation time. The caller decides where: only on devices
//! that report `shaderRoundingModeRTEFloat16` (the declaration is invalid elsewhere) AND were seen
//! to truncate by default (see `VulkanBackend::arm_f16_rounding`).
//!
//! Transcribed from the SPIR-V specification (unified, 1.6): the physical layout (§2.3), the
//! logical layout (§2.4) and the enumerant values below.

/// SPIR-V's magic number, the module's first word.
const MAGIC: u32 = 0x0723_0203;
/// Words before the first instruction: magic, version, generator, bound, schema.
const HEADER_WORDS: usize = 5;
/// Float controls are core from SPIR-V 1.4; earlier modules would also need
/// `OpExtension "SPV_KHR_float_controls"`, which is not worth supporting — every shader here is
/// built for `vulkan1.3`, i.e. SPIR-V 1.6.
const MIN_VERSION: u32 = 0x0001_0400;

const OP_CAPABILITY: u32 = 17;
const OP_ENTRY_POINT: u32 = 15;
const OP_EXECUTION_MODE: u32 = 16;
const OP_TYPE_FLOAT: u32 = 22;
/// `Capability RoundingModeRTE`.
const CAPABILITY_ROUNDING_MODE_RTE: u32 = 4467;
/// `ExecutionMode RoundingModeRTE`, whose one literal is the float width it applies to.
const EXECUTION_MODE_ROUNDING_MODE_RTE: u32 = 4462;
/// `ExecutionMode LocalSize`, whose three literals are the workgroup's x, y and z extents.
const EXECUTION_MODE_LOCAL_SIZE: u32 = 17;
const F16_WIDTH: u32 = 16;

/// One instruction's first word: word count in the high half, opcode in the low.
const fn inst_word(word_count: u32, opcode: u32) -> u32 {
    (word_count << 16) | opcode
}

/// `spv` with `RoundingModeRTE` for 16-bit floats declared on every entry point, or `None` when
/// there is nothing to do: the module has no 16-bit float type, already declares the capability,
/// predates SPIR-V 1.4, or is not well-formed enough to patch safely. `None` means "use `spv`
/// unchanged", so a malformed module still reaches the driver's own validation, not a panic here.
pub(crate) fn with_rte_f16(spv: &[u32]) -> Option<Vec<u32>> {
    if spv.len() < HEADER_WORDS || spv[0] != MAGIC || spv[1] < MIN_VERSION {
        return None;
    }
    let mut last_capability_end = None;
    let mut last_entry_point_end = None;
    let mut entry_points = Vec::new();
    let mut has_f16 = false;
    let mut at = HEADER_WORDS;
    while at < spv.len() {
        let word_count = (spv[at] >> 16) as usize;
        let opcode = spv[at] & 0xffff;
        if word_count == 0 || at + word_count > spv.len() {
            return None;
        }
        let operands = &spv[at + 1..at + word_count];
        match opcode {
            OP_CAPABILITY => {
                if operands.first() == Some(&CAPABILITY_ROUNDING_MODE_RTE) {
                    return None;
                }
                last_capability_end = Some(at + word_count);
            }
            // Operands: execution model, entry-point <id>, name, interface <id>s.
            OP_ENTRY_POINT => {
                entry_points.push(*operands.get(1)?);
                last_entry_point_end = Some(at + word_count);
            }
            // Operands: result <id>, width (then an optional encoding).
            OP_TYPE_FLOAT => has_f16 |= operands.get(1) == Some(&F16_WIDTH),
            _ => {}
        }
        at += word_count;
    }
    let (capability_at, modes_at) = (last_capability_end?, last_entry_point_end?);
    if !has_f16 || modes_at < capability_at {
        return None;
    }

    let mut out = Vec::with_capacity(spv.len() + 2 + 4 * entry_points.len());
    out.extend_from_slice(&spv[..capability_at]);
    out.extend([inst_word(2, OP_CAPABILITY), CAPABILITY_ROUNDING_MODE_RTE]);
    out.extend_from_slice(&spv[capability_at..modes_at]);
    // Execution modes come straight after the entry points (logical layout, §2.4), in any order.
    for id in entry_points {
        out.extend([
            inst_word(4, OP_EXECUTION_MODE),
            id,
            EXECUTION_MODE_ROUNDING_MODE_RTE,
            F16_WIDTH,
        ]);
    }
    out.extend_from_slice(&spv[modes_at..]);
    Some(out)
}

/// The workgroup size `spv` declares with a literal `LocalSize` execution mode, or `None` when it
/// declares none (a size set through specialization constants, which no shader here uses) or is
/// not well-formed enough to read.
pub(crate) fn local_size(spv: &[u32]) -> Option<[u32; 3]> {
    if spv.len() < HEADER_WORDS || spv[0] != MAGIC {
        return None;
    }
    let mut at = HEADER_WORDS;
    while at < spv.len() {
        let word_count = (spv[at] >> 16) as usize;
        if word_count == 0 || at + word_count > spv.len() {
            return None;
        }
        // Operands: entry-point <id>, mode, then the mode's literals.
        if let [OP_EXECUTION_MODE_WORD, _, EXECUTION_MODE_LOCAL_SIZE, x, y, z] =
            spv[at..at + word_count]
        {
            return Some([x, y, z]);
        }
        at += word_count;
    }
    None
}

/// Opcodes and enums the push-constant block reader below walks (SPIR-V 1.6 unified
/// specification §3). `OpTypeFloat` is already named by the rounding-mode patch.
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_VECTOR: u32 = 23;
const OP_TYPE_MATRIX: u32 = 24;
const OP_TYPE_ARRAY: u32 = 28;
const OP_TYPE_STRUCT: u32 = 30;
const OP_TYPE_POINTER: u32 = 32;
const OP_CONSTANT: u32 = 43;
const OP_VARIABLE: u32 = 59;
const OP_MEMBER_DECORATE: u32 = 72;
const DECORATION_OFFSET: u32 = 35;
const STORAGE_CLASS_PUSH_CONSTANT: u32 = 9;

/// Type id to its opcode and operands.
type TypeMap<'a> = std::collections::HashMap<u32, (u32, &'a [u32])>;

/// The byte size of the `push_constant` block `spv` declares, or `None` when it declares none (or
/// is too malformed to read).
///
/// Vulkan requires the pipeline layout's push-constant range to cover the block the shader
/// declares (VUID-VkComputePipelineCreateInfo-layout-10069), so a host that pushes fewer bytes
/// leaves the tail of the block reading driver-owned memory. This reader is what lets
/// [`crate::caps::check_push_constant_block`] refuse that at pipeline creation.
pub(crate) fn push_block_bytes(spv: &[u32]) -> Option<u32> {
    if spv.len() < HEADER_WORDS || spv[0] != MAGIC {
        return None;
    }
    let mut types: TypeMap<'_> = std::collections::HashMap::new();
    let mut consts: std::collections::HashMap<u32, u64> = std::collections::HashMap::new();
    let mut member_offsets: std::collections::HashMap<(u32, u32), u32> =
        std::collections::HashMap::new();
    let mut push_constant_ptrs: Vec<u32> = Vec::new();
    let mut at = HEADER_WORDS;
    while at < spv.len() {
        let word_count = (spv[at] >> 16) as usize;
        let opcode = spv[at] & 0xffff;
        if word_count == 0 || at + word_count > spv.len() {
            return None;
        }
        let operands = &spv[at + 1..at + word_count];
        match opcode {
            OP_TYPE_INT | OP_TYPE_FLOAT | OP_TYPE_VECTOR | OP_TYPE_MATRIX | OP_TYPE_ARRAY
            | OP_TYPE_STRUCT | OP_TYPE_POINTER => {
                if let Some(&id) = operands.first() {
                    types.insert(id, (opcode, operands));
                }
            }
            // Operands: result type, result <id>, then the value (one word for our widths).
            OP_CONSTANT => {
                if let (Some(&id), Some(&value)) = (operands.get(1), operands.get(2)) {
                    consts.insert(id, u64::from(value));
                }
            }
            // Operands: type, result <id>, storage class.
            OP_VARIABLE => {
                if operands.get(2) == Some(&STORAGE_CLASS_PUSH_CONSTANT) {
                    if let Some(&ty) = operands.first() {
                        push_constant_ptrs.push(ty);
                    }
                }
            }
            // Operands: structure type, member index, decoration, then its literals.
            OP_MEMBER_DECORATE => {
                if let [structure, member, DECORATION_OFFSET, offset, ..] = *operands {
                    member_offsets.insert((structure, member), offset);
                }
            }
            _ => {}
        }
        at += word_count;
    }
    let mut best = None::<u32>;
    for ty in push_constant_ptrs {
        // The variable's type is a pointer to the block struct.
        let (op, ops) = *types.get(&ty)?;
        if op != OP_TYPE_POINTER {
            return None;
        }
        let end = struct_bytes(&types, &consts, &member_offsets, *ops.get(2)?, 0)?;
        best = Some(best.map_or(end, |b| b.max(end)));
    }
    best
}

/// The end offset (bytes) of `structure`: the largest member offset plus that member's size.
fn struct_bytes(
    types: &TypeMap<'_>,
    consts: &std::collections::HashMap<u32, u64>,
    offsets: &std::collections::HashMap<(u32, u32), u32>,
    structure: u32,
    depth: usize,
) -> Option<u32> {
    // A malformed or cyclic type graph reads as "cannot tell", which the caller passes.
    if depth > 8 {
        return None;
    }
    let (op, ops) = *types.get(&structure)?;
    if op != OP_TYPE_STRUCT {
        return None;
    }
    let mut end = 0u32;
    for (i, &member) in ops.iter().enumerate().skip(1) {
        let offset = *offsets.get(&(structure, i as u32 - 1)).unwrap_or(&0);
        let size = type_bytes(types, consts, offsets, member, depth + 1)?;
        end = end.max(offset + size);
    }
    Some(end)
}

/// The byte size of the plain type `id`.
fn type_bytes(
    types: &TypeMap<'_>,
    consts: &std::collections::HashMap<u32, u64>,
    offsets: &std::collections::HashMap<(u32, u32), u32>,
    id: u32,
    depth: usize,
) -> Option<u32> {
    if depth > 8 {
        return None;
    }
    let (op, ops) = *types.get(&id)?;
    let bytes = match op {
        // Operands: result <id>, width.
        OP_TYPE_INT | OP_TYPE_FLOAT => ops.get(1).copied()? / 8,
        // Operands: result <id>, component (or column) type, count.
        OP_TYPE_VECTOR | OP_TYPE_MATRIX => {
            ops.get(2).copied()? * type_bytes(types, consts, offsets, *ops.get(1)?, depth + 1)?
        }
        // Operands: result <id>, element type, length <id>.
        OP_TYPE_ARRAY => {
            let len = u32::try_from(*consts.get(ops.get(2)?)?).ok()?;
            len * type_bytes(types, consts, offsets, *ops.get(1)?, depth + 1)?
        }
        OP_TYPE_STRUCT => struct_bytes(types, consts, offsets, id, depth + 1)?,
        _ => return None,
    };
    Some(bytes)
}

/// The first word of a `LocalSize` instruction: six words, `OpExecutionMode`.
const OP_EXECUTION_MODE_WORD: u32 = inst_word(6, OP_EXECUTION_MODE);

const OP_DECORATE: u32 = 71;
/// `Decoration BuiltIn`, whose one literal is the built-in.
const DECORATION_BUILT_IN: u32 = 11;
/// `BuiltIn NumWorkgroups`: GLSL's `gl_NumWorkGroups`.
const BUILT_IN_NUM_WORKGROUPS: u32 = 24;

/// Whether `spv` declares `gl_NumWorkGroups` (an `OpDecorate … BuiltIn NumWorkgroups`). A shader
/// that does not cannot tell how many workgroups its dispatch has, so the same grid recorded as
/// several `vkCmdDispatchBase` ranges runs every workgroup exactly as one dispatch would (see
/// `crate::work`). A module too malformed to read answers `true`, the answer that forbids the
/// split.
pub(crate) fn reads_num_workgroups(spv: &[u32]) -> bool {
    if spv.len() < HEADER_WORDS || spv[0] != MAGIC {
        return true;
    }
    let mut at = HEADER_WORDS;
    while at < spv.len() {
        let word_count = (spv[at] >> 16) as usize;
        if word_count == 0 || at + word_count > spv.len() {
            return true;
        }
        // Operands: target <id>, decoration, then the decoration's literals.
        if let [w, _, DECORATION_BUILT_IN, BUILT_IN_NUM_WORKGROUPS] = spv[at..at + word_count] {
            if w == inst_word(4, OP_DECORATE) {
                return true;
            }
        }
        at += word_count;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A minimal compute module: `Shader` and `Float16` capabilities, a memory model, one entry
    /// point `%1 "main"`, its `LocalSize`, and `%2 = OpTypeFloat width`. Only the layout matters;
    /// no body is needed to exercise the patch.
    fn module(version: u32, float_width: u32) -> Vec<u32> {
        let name = u32::from_le_bytes(*b"main");
        vec![
            MAGIC,
            version,
            0,
            3,
            0,
            inst_word(2, OP_CAPABILITY),
            1, // Shader
            inst_word(2, OP_CAPABILITY),
            9, // Float16
            inst_word(3, 14),
            0,
            1, // OpMemoryModel Logical GLSL450
            inst_word(5, OP_ENTRY_POINT),
            5, // GLCompute
            1,
            name,
            0, // "main\0" padded to a whole word
            inst_word(6, OP_EXECUTION_MODE),
            1,
            17, // LocalSize 64 1 1
            64,
            1,
            1,
            inst_word(3, OP_TYPE_FLOAT),
            2,
            float_width,
        ]
    }

    #[test]
    fn declares_the_capability_and_the_mode_where_the_layout_puts_them() {
        let spv = module(0x0001_0600, 16);
        let got = with_rte_f16(&spv).expect("an f16 module is patched");
        let mut want = spv[..9].to_vec();
        want.extend([inst_word(2, OP_CAPABILITY), CAPABILITY_ROUNDING_MODE_RTE]);
        want.extend_from_slice(&spv[9..17]);
        want.extend([inst_word(4, OP_EXECUTION_MODE), 1, 4462, 16]);
        want.extend_from_slice(&spv[17..]);
        assert_eq!(got, want);
        assert_eq!(with_rte_f16(&got), None, "patching twice must be a no-op");
    }

    #[test]
    fn leaves_modules_it_cannot_or_need_not_patch_alone() {
        assert_eq!(with_rte_f16(&module(0x0001_0600, 32)), None, "no f16 type");
        assert_eq!(with_rte_f16(&module(0x0001_0300, 16)), None, "SPIR-V 1.3");
        let mut truncated = module(0x0001_0600, 16);
        truncated.truncate(truncated.len() - 1);
        assert_eq!(
            with_rte_f16(&truncated),
            None,
            "instruction runs past the end"
        );
        let mut not_spirv = module(0x0001_0600, 16);
        not_spirv[0] = 0;
        assert_eq!(with_rte_f16(&not_spirv), None, "bad magic");
    }

    #[test]
    fn reads_the_local_size() {
        assert_eq!(local_size(&module(0x0001_0600, 16)), Some([64, 1, 1]));
        let mut truncated = module(0x0001_0600, 16);
        truncated.truncate(20);
        assert_eq!(local_size(&truncated), None, "LocalSize runs past the end");
    }

    /// Every shader this crate builds declares its workgroup size as a literal `LocalSize`, so the
    /// device-limit check in `ops::try_make_compute_kernel` sees every kernel rather than skipping
    /// the ones it cannot read.
    #[test]
    fn every_built_shader_declares_a_readable_local_size() {
        let (mut n, mut widest) = (0, 0);
        for entry in std::fs::read_dir(env!("OUT_DIR")).expect("OUT_DIR") {
            let path = entry.expect("dir entry").path();
            if path.extension().is_none_or(|e| e != "spv") {
                continue;
            }
            let words = crate::gemm::spv_words(&std::fs::read(&path).expect("read spv"));
            let local = local_size(&words)
                .unwrap_or_else(|| panic!("{} declares no readable LocalSize", path.display()));
            widest = widest.max(local.iter().product::<u32>());
            n += 1;
        }
        assert!(
            n > 0,
            "no .spv files in OUT_DIR — the check ran over nothing"
        );
        assert_eq!(
            local_size(crate::gemm::rmsnorm_wide_spv()),
            Some([widest, 1, 1]),
            "rmsnorm's -DWIDE build is the widest workgroup here"
        );
    }

    #[test]
    fn finds_a_num_workgroups_decoration() {
        let plain = module(0x0001_0600, 16);
        assert!(!reads_num_workgroups(&plain));
        let mut decorated = plain.clone();
        // OpDecorate %3 BuiltIn NumWorkgroups, after the execution mode.
        decorated.splice(23..23, [inst_word(4, OP_DECORATE), 3, 11, 24]);
        assert!(reads_num_workgroups(&decorated));
        let mut other = plain.clone();
        // BuiltIn WorkgroupId (26) is not NumWorkgroups.
        other.splice(23..23, [inst_word(4, OP_DECORATE), 3, 11, 26]);
        assert!(!reads_num_workgroups(&other));
        let mut truncated = decorated.clone();
        truncated.truncate(25);
        assert!(reads_num_workgroups(&truncated), "unreadable answers true");
        // Real shaders: the GEMV recovers its flat index from gl_NumWorkGroups.x; the dp4a
        // K-quant GEMM reads only gl_WorkGroupID.
        assert!(reads_num_workgroups(
            crate::gemm::native_streamed_build_spv(infr_core::DType::Q4K, false)
                .expect("GEMV build")
                .1
        ));
        assert!(!reads_num_workgroups(
            crate::gemm::native_gemm_dp4a_kq_spv(infr_core::DType::Q4K)
                .expect("dp4a build")
                .1
        ));
    }

    /// A real shader from this crate's build, not just the hand-written module above: the patch
    /// finds its f16 type and entry point, and adds exactly the two instructions (6 words).
    #[test]
    fn patches_a_real_f16_shader() {
        let spv = crate::gemm::store_f16_spv();
        let got = with_rte_f16(spv).expect("store_f16 (the KV-cache store) has an f16 type");
        assert_eq!(got.len(), spv.len() + 6);
    }

    /// The push-constant block a KV-store or attention shader declares is the block its recorder
    /// call site pushes. A shader that declared more (page-table words left behind in
    /// `store_f16_dyn_bda` and `attn_partial_bda`) read the tail from driver memory and wrote the
    /// KV row wherever those words pointed. The pushed sizes are the `push` arrays the recorder's
    /// `store_*` / `quant_kv` / `attn_*` methods fill: 60 bytes for an attention pass that reads the
    /// cache by device address, 44 for the bound one.
    #[test]
    fn kv_and_attention_shaders_declare_the_block_their_call_site_pushes() {
        use crate::gemm::*;
        let all: [(&str, &[u32], u32); 46] = [
            ("store_q8", store_q8_spv(), 24),
            ("store_q8_f16", store_q8_f16_spv(), 24),
            ("store_q8_dyn", store_q8_dyn_spv(), 24),
            ("store_q8_f16_dyn", store_q8_f16_dyn_spv(), 24),
            ("store_f16", store_f16_spv(), 16),
            ("store_f16_dyn", store_f16_dyn_spv(), 16),
            ("store_f16_bda", store_f16_bda_spv(), 24),
            ("store_f16_dyn_bda", store_f16_dyn_bda_spv(), 24),
            ("store_kv_f32", store_kv_f32_spv(), 16),
            ("store_kv_bf16", store_kv_bf16_spv(), 16),
            ("quant_kv_q4_0", quant_kv_q4_0_spv(), 16),
            ("quant_kv_q4_0_f16", quant_kv_q4_0_f16_spv(), 16),
            ("dequant_q8_f16", dequant_q8_f16_spv(), 16),
            ("attn_decode", attn_decode_spv(), 60),
            ("attn_decode_swa", attn_decode_swa_spv(), 60),
            ("attn_decode_dynac", attn_decode_dynac_spv(), 60),
            ("attn_decode_swa_dynac", attn_decode_swa_dynac_spv(), 60),
            ("attn_decode_g2", attn_decode_g2_spv(), 60),
            ("attn_decode_g2_dynac", attn_decode_g2_dynac_spv(), 60),
            ("attn_decode_g4", attn_decode_g4_spv(), 60),
            ("attn_decode_g4_dynac", attn_decode_g4_dynac_spv(), 60),
            ("attn_decode_hd256", attn_decode_hd256_spv(), 60),
            ("attn_decode_hd256_swa", attn_decode_hd256_swa_spv(), 60),
            ("attn_decode_hd256_dynac", attn_decode_hd256_dynac_spv(), 60),
            ("attn_decode_hd512", attn_decode_hd512_spv(), 60),
            ("attn_decode_hd512_swa", attn_decode_hd512_swa_spv(), 60),
            ("attn_decode_hd512_dynac", attn_decode_hd512_dynac_spv(), 60),
            ("attn_partial", attn_partial_spv(), 44),
            ("attn_partial_bda", attn_partial_bda_spv(), 60),
            ("attn_partial_nohd", attn_partial_nohd_spv(), 44),
            ("attn_partial_nohd_bda", attn_partial_nohd_bda_spv(), 60),
            ("attn_partial_kq8", attn_partial_kq8_spv(), 44),
            ("attn_partial_kq8_bda", attn_partial_kq8_bda_spv(), 60),
            ("attn_partial_vq8", attn_partial_vq8_spv(), 44),
            ("attn_partial_vq8_bda", attn_partial_vq8_bda_spv(), 60),
            ("attn_partial_q8", attn_partial_q8_spv(), 44),
            ("attn_partial_q8_bda", attn_partial_q8_bda_spv(), 60),
            ("attn_partial_dyn", attn_partial_dyn_spv(), 44),
            ("attn_partial_dyn_bda", attn_partial_dyn_bda_spv(), 60),
            ("attn_partial_dyn_nohd", attn_partial_dyn_nohd_spv(), 44),
            (
                "attn_partial_dyn_nohd_bda",
                attn_partial_dyn_nohd_bda_spv(),
                60,
            ),
            ("attn_partial_dyn_q8", attn_partial_dyn_q8_spv(), 44),
            ("attn_partial_dynac_nohd", attn_partial_dynac_nohd_spv(), 44),
            ("attn_partial_dynac_q8", attn_partial_dynac_q8_spv(), 44),
            ("attn_partial_dynac_bda", attn_partial_dynac_bda_spv(), 60),
            (
                "attn_partial_dynac_q8_bda",
                attn_partial_dynac_q8_bda_spv(),
                60,
            ),
        ];
        for (name, spv, pushed) in all {
            assert_eq!(
                push_block_bytes(spv),
                Some(pushed),
                "{name}: the shader's declared push block must equal what its call site pushes"
            );
        }
    }
}
