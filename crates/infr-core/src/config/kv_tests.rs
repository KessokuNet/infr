//! `[[kv.block]]`: the prefix store's list of block stores, from a config file and from `--set`,
//! and the load-time rules each entry is held to.

use std::path::Path;

use super::{cli, file, Config, ConfigError, ConfigOverrides, KvBackend, KvBlock, PartialConfig};
use crate::SizeSpec;

const GIB: u64 = 1 << 30;

fn parsed(text: &str) -> (PartialConfig, Vec<String>) {
    file::parse_str(text, Path::new("infr.toml")).unwrap_or_else(|e| panic!("{text}: {e}"))
}

fn file_err(text: &str) -> String {
    match file::parse_str(text, Path::new("infr.toml")) {
        Err(ConfigError::Value { path, message }) => format!("{path}: {message}"),
        other => panic!("{text}: expected a value error, got {other:?}"),
    }
}

/// The error [`Config::resolve`] gives a file, as `path: message`.
fn resolve_err(text: &str) -> String {
    match Config::resolve(&[parsed(text).0]) {
        Err(ConfigError::Value { path, message }) => format!("{path}: {message}"),
        other => panic!("{text}: expected a value error, got {other:?}"),
    }
}

fn block(backend: KvBackend) -> KvBlock {
    KvBlock {
        backend: Some(backend),
        ..KvBlock::default()
    }
}

#[test]
fn a_block_list_parses_from_a_config_file_and_a_typo_reaches_the_warning() {
    let (partial, warnings) = parsed(
        "[kv]\ntype_k = \"q8_0\"\n\n[[kv.block]]\nbackend = \"redb\"\nsize = \"1g\"\n\n\
         [[kv.block]]\nbackend = \"valkey\"\nurl = \"redis://127.0.0.1:6379/2\"\nbogus = 1\n",
    );
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(warnings[0].contains("kv.block.1.bogus"), "{}", warnings[0]);
    let cfg = Config::resolve(&[partial]).expect("a valid chain");
    let blocks = &cfg.kv.block;
    assert_eq!(blocks.len(), 2);
    assert_eq!(blocks[0].backend, Some(KvBackend::Redb));
    assert_eq!(blocks[0].bytes(), Some(GIB));
    assert!(
        blocks[0].path.is_none(),
        "an unset path keeps redb in memory"
    );
    assert_eq!(blocks[1].backend, Some(KvBackend::Redis));
    assert_eq!(blocks[1].url.as_deref(), Some("redis://127.0.0.1:6379/2"));
}

#[test]
fn no_block_section_leaves_the_store_off() {
    assert!(Config::default().kv.block.is_empty());
    let cfg = Config::resolve(&[parsed("[kv]\nslots = 2\n").0]).expect("valid");
    assert!(cfg.kv.block.is_empty());
}

#[test]
fn set_names_backends_and_addresses_one_field() {
    let set = |sets: &[&str]| {
        let o = ConfigOverrides {
            sets: sets.iter().map(|s| s.to_string()).collect(),
            ..Default::default()
        };
        let (layer, _) = cli::parse_reporting(&o)?;
        Config::resolve(&[layer])
    };
    let cfg = set(&["kv.block=redb"]).expect("one in-memory redb store");
    assert_eq!(cfg.kv.block, vec![block(KvBackend::Redb)]);
    let cfg = set(&["kv.block.0.backend=redb", "kv.block.0.size=2g"]).expect("valid");
    assert_eq!(cfg.kv.block[0].size, Some(SizeSpec::Bytes(2 * GIB)));
    assert!(set(&["kv.block=vram"]).is_err(), "only stores are blocks");
}

#[test]
fn a_higher_layer_replaces_the_whole_list() {
    let file = parsed(
        "[[kv.block]]\nbackend = \"redb\"\n\n[[kv.block]]\nbackend = \"redis\"\nurl = \"redis://x\"\n",
    )
    .0;
    let o = ConfigOverrides {
        sets: vec!["kv.block=redb".to_string()],
        ..Default::default()
    };
    let (cli, _) = cli::parse_reporting(&o).expect("parses");
    let cfg = Config::resolve(&[file, cli]).expect("valid");
    assert_eq!(cfg.kv.block, vec![block(KvBackend::Redb)]);
}

#[test]
fn an_empty_or_backendless_entry_is_refused_with_its_index() {
    let err = file_err("[[kv.block]]\nbackend = \"redb\"\n\n[[kv.block]]\n");
    assert!(err.starts_with("kv.block.1"), "{err}");
    let err = resolve_err("[[kv.block]]\npath = \"/tmp/kv.redb\"\n");
    assert!(err.starts_with("kv.block.0.backend"), "{err}");
    let err = file_err("[[kv.block]]\nbackend = \"lmcache\"\n");
    assert!(
        err.contains("lmcache") && err.contains("redb, redis"),
        "{err}"
    );
}

#[test]
fn block_chains_keep_the_store_rules() {
    let redis = |url: &str| KvBlock {
        url: Some(url.to_string()),
        ..block(KvBackend::Redis)
    };
    let check = |blocks: Vec<KvBlock>| {
        let mut kv = Config::default().kv;
        kv.block = blocks;
        kv.check().map_err(|e| e.to_string())
    };
    for ok in [
        vec![block(KvBackend::Redb)],
        vec![block(KvBackend::Redb), block(KvBackend::Redb)],
        vec![block(KvBackend::Redb), redis("redis://x")],
        vec![redis("rediss://u:p@x")],
    ] {
        assert!(check(ok.clone()).is_ok(), "{ok:?}");
    }
    let sized = |size| KvBlock {
        size: Some(size),
        ..block(KvBackend::Redb)
    };
    let cases = [
        (vec![block(KvBackend::Redis)], "kv.block.0.url"),
        (
            vec![redis("redis://x"), block(KvBackend::Redb)],
            "kv.block.0.backend",
        ),
        (
            vec![KvBlock {
                size: Some(SizeSpec::Bytes(GIB)),
                ..redis("redis://x")
            }],
            "kv.block.0.size",
        ),
        (
            vec![KvBlock {
                path: Some("/tmp/x".into()),
                ..redis("redis://x")
            }],
            "kv.block.0.path",
        ),
        (
            vec![KvBlock {
                url: Some("redis://x".into()),
                ..block(KvBackend::Redb)
            }],
            "kv.block.0.url",
        ),
        (vec![sized(SizeSpec::Bytes(0))], "kv.block.0.size"),
        (vec![sized(SizeSpec::Percent(0.5))], "kv.block.0.size"),
    ];
    for (blocks, field) in cases {
        let err = check(blocks.clone()).expect_err(&format!("{blocks:?}"));
        assert!(err.contains(field), "{blocks:?}: {err}");
    }
}

#[test]
fn a_logged_block_loses_its_credentials() {
    let b = KvBlock {
        url: Some("rediss://user:secret@cache.internal:6380/1".into()),
        ..block(KvBackend::Redis)
    };
    let line = b.describe();
    assert!(!line.contains("secret") && !line.contains("user"), "{line}");
    assert!(line.contains("rediss://cache.internal:6380/1"), "{line}");
    assert_eq!(block(KvBackend::Redb).describe(), "redb memory");
}
