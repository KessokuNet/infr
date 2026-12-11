//! `[[kv.block]]`: the stores the cross-conversation KV prefix cache keeps its 128-token blocks
//! in, fastest first. An eviction from one entry demotes into the next, and a read that misses an
//! entry falls through and promotes the block back up.

use std::path::PathBuf;

use crate::SizeSpec;

use super::{ConfigError, KvCfg};

/// Bytes a `redb` block store keeps when its entry names no `size`.
pub const KV_REDB_DEFAULT_BYTES: u64 = 1 << 30;

/// What a `[[kv.block]]` entry is backed by.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvBackend {
    /// Local: a database file, or memory when `path` is unset.
    Redb,
    /// A shared server (`valkey` is accepted as a spelling).
    Redis,
}

impl std::str::FromStr for KvBackend {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "redb" => Ok(Self::Redb),
            "redis" | "valkey" => Ok(Self::Redis),
            other => Err(format!("unknown kv block backend {other:?} (redb, redis)")),
        }
    }
}

impl std::fmt::Display for KvBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Redb => "redb",
            Self::Redis => "redis",
        })
    }
}

/// One `[[kv.block]]` entry: a place the prefix cache keeps 128-token blocks.
///
/// The list is a chain: entry 0 is the fastest, an eviction from it demotes into entry 1, and so
/// on. Every entry but the last has to be able to evict, which a `redis` entry cannot: the server
/// owns that policy.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct KvBlock {
    /// `redb` or `redis`. `None` only while a config is being assembled; an entry that loads
    /// without one is an error.
    pub backend: Option<KvBackend>,
    /// `redb`: bytes kept before evicting (or demoting, when an entry follows). Default 1 GiB.
    pub size: Option<SizeSpec>,
    /// `redb`: the database file. Unset keeps the database in memory.
    pub path: Option<PathBuf>,
    /// `redis`: the server URL (`redis://`, `rediss://`, `valkey://`).
    pub url: Option<String>,
}

impl KvBlock {
    /// The bytes this entry keeps, or `None` for an entry with no byte budget.
    pub fn bytes(&self) -> Option<u64> {
        match self.size {
            Some(SizeSpec::Bytes(b)) => Some(b),
            _ => None,
        }
    }

    /// A one-line description for logs, with any credentials stripped from a `url`.
    pub fn describe(&self) -> String {
        let backend = self
            .backend
            .map_or_else(|| "?".to_string(), |b| b.to_string());
        let where_ = self
            .path
            .as_ref()
            .map(|p| p.display().to_string())
            .or_else(|| self.url.as_deref().map(redact_url))
            .unwrap_or_else(|| "memory".to_string());
        match self.bytes() {
            Some(b) => format!("{backend} {where_} ({b} bytes)"),
            None => format!("{backend} {where_}"),
        }
    }
}

/// `scheme://user:secret@host` as `scheme://host`: a URL in a log line keeps its shape and loses
/// its credentials.
pub fn redact_url(url: &str) -> String {
    match url.split_once("://") {
        Some((scheme, rest)) => match rest.rsplit_once('@') {
            Some((_, host)) => format!("{scheme}://{host}"),
            None => url.to_string(),
        },
        None => url.to_string(),
    }
}

/// Validate `[[kv.block]]`: each entry names its backend and only that backend's fields, a `redb`
/// size is bytes above zero, and no `redis` entry sits above another store (the server owns its
/// eviction, so it cannot be the bounded half of a chain).
fn check_blocks(blocks: &[KvBlock]) -> Result<(), ConfigError> {
    let err = |i: usize, field: &str, message: String| ConfigError::Value {
        path: format!("kv.block.{i}.{field}"),
        message,
    };
    for (i, block) in blocks.iter().enumerate() {
        let Some(backend) = block.backend else {
            return Err(err(
                i,
                "backend",
                "`backend` is required (redb or redis)".into(),
            ));
        };
        match backend {
            KvBackend::Redb => {
                if block.url.is_some() {
                    return Err(err(
                        i,
                        "url",
                        "a redb block store keeps its blocks in `path`; `url` belongs to a redis \
                         one"
                        .into(),
                    ));
                }
                match block.size {
                    Some(SizeSpec::Bytes(0)) => {
                        return Err(err(i, "size", "`size` has to be more than zero".into()))
                    }
                    Some(SizeSpec::Percent(_)) => {
                        return Err(err(
                            i,
                            "size",
                            "`size` is bytes, not a share of something".into(),
                        ))
                    }
                    _ => {}
                }
            }
            KvBackend::Redis => {
                if block.path.is_some() {
                    return Err(err(
                        i,
                        "path",
                        "a redis block store is named by `url`; `path` belongs to a redb one"
                            .into(),
                    ));
                }
                if block.url.is_none() {
                    return Err(err(i, "url", "a redis block store needs a `url`".into()));
                }
                if block.size.is_some() {
                    return Err(err(
                        i,
                        "size",
                        "a redis block store's budget belongs to the server, so it takes no \
                         `size`"
                            .into(),
                    ));
                }
                if i + 1 < blocks.len() {
                    return Err(err(
                        i,
                        "backend",
                        "a redis block store cannot have another store below it: the server owns \
                         its budget, so it cannot demote; declare the redb entry first"
                            .into(),
                    ));
                }
            }
        }
    }
    Ok(())
}

impl KvCfg {
    /// The load-time checks of the section: every `[[kv.block]]` entry is well formed.
    pub fn check(&self) -> Result<(), ConfigError> {
        check_blocks(&self.block)
    }
}
