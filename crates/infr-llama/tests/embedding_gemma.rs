//! EmbeddingGemma 2 on the CPU reference backend, end to end on the real checkpoint: the pooled
//! vector's shape and norm, Matryoshka truncation, and that the embedding ranks a paraphrase above
//! an unrelated text. Run by hand where the model is cached:
//!
//! ```text
//! infr pull unsloth/embeddinggemma-2-GGUF:Q8_0
//! cargo test -p infr-llama --test embedding_gemma -- --ignored --nocapture
//! ```

use infr_llama::{EmbedBackend, EngineConfig, SeamModel};

const REPO: &str = "unsloth--embeddinggemma-2-GGUF";
const FILE: &str = "embeddinggemma-2-Q8_0.gguf";

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norm(v: &[f32]) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>().sqrt()
}

#[test]
#[ignore = "needs unsloth/embeddinggemma-2-GGUF Q8_0 in the HF cache"]
fn embeddinggemma_ranks_a_paraphrase_above_an_unrelated_text() {
    let Some(path) = infr_hub::Store::discover()
        .ok()
        .and_then(|s| s.snapshot_file(REPO, FILE))
    else {
        assert!(
            std::env::var_os("INFR_TEST_REQUIRE_MODELS").is_none(),
            "{FILE} is not in the HF cache, and INFR_TEST_REQUIRE_MODELS requires it"
        );
        eprintln!("skip: {FILE} not in the HF cache");
        return;
    };
    let mut cfg = EngineConfig::default();
    infr_testkit::honour_env(&mut cfg);
    let model = SeamModel::load_with(&path, None, std::sync::Arc::new(cfg)).expect("model load");
    let embed = |text: &str, dims: Option<usize>| {
        model.embed(text, dims, EmbedBackend::Cpu).expect("embed")
    };
    let prefix = "task: sentence similarity | query: ";
    let (cat, cat_tokens) = embed(&format!("{prefix}a cat sat on the mat"), None);
    let (kitten, _) = embed(&format!("{prefix}a kitten rested on the rug"), None);
    let (tax, _) = embed(&format!("{prefix}quarterly tax filing deadlines"), None);
    assert_eq!(cat.len(), 768, "EmbeddingGemma 2's head is 768 wide");
    // BOS and EOS frame the text, and both are pooled.
    assert!(cat_tokens > 2, "{cat_tokens} tokens");
    for v in [&cat, &kitten, &tax] {
        assert!((norm(v) - 1.0).abs() < 1e-4, "norm {}", norm(v));
    }
    let (near, far) = (cosine(&cat, &kitten), cosine(&cat, &tax));
    println!("cat~kitten {near:.4}, cat~tax {far:.4}");
    assert!(
        near > far + 0.1,
        "paraphrase {near:.4} vs unrelated {far:.4}"
    );

    let (short, _) = embed(&format!("{prefix}a cat sat on the mat"), Some(256));
    assert_eq!(short.len(), 256);
    assert!((norm(&short) - 1.0).abs() < 1e-4, "norm {}", norm(&short));
    // The truncated vector is the full one's leading entries, renormalized.
    let lead = norm(&cat[..256]);
    for (s, c) in short.iter().zip(&cat[..256]) {
        assert!((s - c / lead).abs() < 1e-5, "{s} vs {}", c / lead);
    }
}
