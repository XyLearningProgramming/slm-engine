use crate::error::Error;
use crate::error::Result;
use crate::kernels::CacheFormat;
use crate::kernels::KvLayout;

use super::super::kv_bytes::StateGroup;
use super::super::kv_bytes::state_group;

/// Every group's blocks come from the one cache pool, and a block is one key/value page wide,
/// so whatever it holds has that many bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheSpec {
    FullAttention {
        layers: usize,
        kv_heads: usize,
        head_dim: usize,
    },
    /// The recurrent state of a group of delta-net layers; a sequence holds two state pages of
    /// `bytes_per_sequence` bytes each per group.
    RecurrentState {
        layers: usize,
        bytes_per_sequence: usize,
    },
}

/// The pool's layout from the model's cache specs: the one attention cache's `KvLayout` and one
/// state group per recurrent group, each sized against the attention block's bytes. A model
/// without exactly one attention cache, or whose state pages span different numbers of blocks,
/// is refused.
pub(crate) fn cache_layout(
    specs: &[CacheSpec],
    block_tokens: usize,
    format: Option<CacheFormat>,
) -> Result<(KvLayout, Vec<StateGroup>)> {
    let mut attention = specs.iter().filter_map(|spec| match *spec {
        CacheSpec::FullAttention {
            layers,
            kv_heads,
            head_dim,
        } => Some(KvLayout {
            n_kv_heads: kv_heads,
            head_dim,
            block_tokens,
            pages_per_block: layers,
            format: format.unwrap_or_else(|| CacheFormat::for_head_dim(head_dim)),
        }),
        CacheSpec::RecurrentState { .. } => None,
    });
    let layout = attention
        .next()
        .ok_or_else(|| Error::Cache("missing attention cache".into()))?;
    if attention.next().is_some() {
        return Err(Error::Cache("multiple attention caches".into()));
    }
    let bytes = layout
        .pool_block_bytes()
        .ok_or_else(|| Error::Cache("invalid attention cache dimensions".into()))?;
    let mut groups = Vec::new();
    for spec in specs {
        if let CacheSpec::RecurrentState {
            layers,
            bytes_per_sequence,
        } = *spec
        {
            groups.push(state_group(layers, bytes_per_sequence, bytes)?);
        }
    }
    if groups
        .windows(2)
        .any(|g| g[0].blocks_per_page != g[1].blocks_per_page)
    {
        return Err(Error::Cache(
            "recurrent groups need a common number of blocks per page".into(),
        ));
    }
    Ok((layout, groups))
}
