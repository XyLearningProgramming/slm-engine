use crate::config::CacheConfig;
use crate::error::{Error, Result};
use crate::kernels::KvLayout;
use std::mem::size_of;

/// What one group of a model's layers keeps in the cache, and how a sequence uses it. Every
/// group's blocks come from the one cache pool, so a block has the same number of bytes
/// whatever it holds: `CacheConfig::block_size` tokens of key/value rows, or a sequence's
/// recurrent state padded to the block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheSpec {
    /// Key/value rows for the model's attention layers, one row per token. A sequence holds a
    /// block per `block_size` tokens until it is released, and a full block is reusable by a
    /// later sequence with the same tokens.
    FullAttention {
        layers: usize,
        kv_heads: usize,
        head_dim: usize,
    },
    /// One recurrent state per sequence for the model's delta-net layers. A step reads one of
    /// the sequence's two live state blocks and writes the other, so the state from before the
    /// step stays in the block that was read; a block is reusable only at a block boundary,
    /// together with the key/value blocks of the same tokens.
    RecurrentState {
        layers: usize,
        bytes_per_sequence: usize,
    },
}

pub type BlockTable = Vec<u32>;

/// A sequence's two live recurrent state blocks, once the sequence holds any.
#[derive(Debug, Clone, Copy, Default)]
pub struct StateBlocks {
    live: Option<[u32; 2]>,
    reading: usize,
}

impl StateBlocks {
    /// The block the current step reads and the one it writes, in that order.
    pub fn current(&self) -> Option<(u32, u32)> {
        let live = self.live?;
        Some((live[self.reading], live[1 - self.reading]))
    }

    /// Swaps the roles for the next step.
    pub fn flip(&mut self) {
        self.reading = 1 - self.reading;
    }
}

/// The cache pool: one free list of equally sized blocks, each holding a page for every layer
/// of every group of the model.
pub struct KVCacheManager {
    layout: KvLayout,
    k: Vec<Vec<u8>>,
    v: Vec<Vec<u8>>,
    state: Vec<Vec<f32>>,
    /// 32-bit floats of one sequence's state in one delta layer.
    state_floats: usize,
    /// 32-bit floats of one block's page in one delta layer; at least `state_floats`.
    state_page_floats: usize,
    free: Vec<u32>,
    /// Whether the model has delta layers; a model without them takes no state blocks.
    has_state: bool,
}

/// The caches of one step, borrowed from the cache manager.
pub struct CacheStore<'a> {
    layout: KvLayout,
    k: &'a mut [Vec<u8>],
    v: &'a mut [Vec<u8>],
    state: &'a mut [Vec<f32>],
    state_floats: usize,
    state_page_floats: usize,
}

impl CacheStore<'_> {
    pub fn layout(&self) -> KvLayout {
        self.layout
    }

    /// The key and value cache of attention layer `layer`.
    pub fn kv(&mut self, layer: usize) -> (&mut [u8], &mut [u8]) {
        (&mut self.k[layer][..], &mut self.v[layer][..])
    }

    /// The recurrent state of layer `layer` in state block `block`.
    pub fn state(&mut self, layer: usize, block: u32) -> &mut [f32] {
        let start = block as usize * self.state_page_floats;
        &mut self.state[layer][start..][..self.state_floats]
    }

    /// The recurrent state of layer `layer` in two different state blocks, the first one
    /// returned for the first id.
    pub fn state_pair(
        &mut self,
        layer: usize,
        first: u32,
        second: u32,
    ) -> (&mut [f32], &mut [f32]) {
        assert_ne!(
            first, second,
            "a sequence reads and writes different state blocks"
        );
        let (low, high) = (first.min(second), first.max(second));
        let (low_start, high_start) = (
            low as usize * self.state_page_floats,
            high as usize * self.state_page_floats,
        );
        let floats = self.state_floats;
        let (below, above) = self.state[layer].split_at_mut(high_start);
        let low_state = &mut below[low_start..][..floats];
        let high_state = &mut above[..floats];
        if first < second {
            (low_state, high_state)
        } else {
            (high_state, low_state)
        }
    }
}

impl KVCacheManager {
    /// Builds the pool from the model's cache specs and the sizes resolved in `config`, which
    /// made every group's page fit one block.
    pub fn new(specs: &[CacheSpec], config: &CacheConfig) -> Result<Self> {
        let mut layout = KvLayout {
            n_kv_heads: 0,
            head_dim: 0,
            block_tokens: config.block_size,
            format: config.kv_cache_dtype,
        };
        let mut k = Vec::new();
        let mut v = Vec::new();
        let mut state = Vec::new();
        let mut state_floats = 0;
        let mut state_page_floats = 0;
        for spec in specs {
            match *spec {
                CacheSpec::FullAttention {
                    layers,
                    kv_heads,
                    head_dim,
                } => {
                    if !k.is_empty() {
                        return Err(Error::Cache(
                            "the model asks for more than one key/value cache".into(),
                        ));
                    }
                    layout.n_kv_heads = kv_heads;
                    layout.head_dim = head_dim;
                    if layers * 2 * layout.block_bytes() != config.bytes_per_block {
                        return Err(Error::Cache(format!(
                            "{} key/value layers of {} bytes do not fill a block of {} bytes",
                            layers,
                            2 * layout.block_bytes(),
                            config.bytes_per_block
                        )));
                    }
                    let slab = || vec![0u8; config.num_blocks * layout.block_bytes()];
                    k = (0..layers).map(|_| slab()).collect();
                    v = (0..layers).map(|_| slab()).collect();
                }
                CacheSpec::RecurrentState {
                    layers,
                    bytes_per_sequence,
                } => {
                    if !state.is_empty() {
                        return Err(Error::Cache(
                            "the model asks for more than one recurrent state cache".into(),
                        ));
                    }
                    if layers == 0 || bytes_per_sequence % size_of::<f32>() != 0 {
                        return Err(Error::Cache(
                            "a recurrent state cache needs layers, and a state must be a whole number of 32-bit floats".into(),
                        ));
                    }
                    let page = config.bytes_per_block / layers;
                    if page < bytes_per_sequence || !page.is_multiple_of(size_of::<f32>()) {
                        return Err(Error::Cache(format!(
                            "a block of {} bytes cannot give each of {layers} state layers a page of at least {bytes_per_sequence} bytes in whole 32-bit floats",
                            config.bytes_per_block
                        )));
                    }
                    state_floats = bytes_per_sequence / size_of::<f32>();
                    state_page_floats = page / size_of::<f32>();
                    state = (0..layers)
                        .map(|_| vec![0.0; config.num_blocks * state_page_floats])
                        .collect();
                }
            }
        }
        let has_state = !state.is_empty();
        Ok(Self {
            layout,
            k,
            v,
            state,
            state_floats,
            state_page_floats,
            free: (0..config.num_blocks as u32).rev().collect(),
            has_state,
        })
    }

    pub fn store(&mut self) -> CacheStore<'_> {
        CacheStore {
            layout: self.layout,
            k: &mut self.k,
            v: &mut self.v,
            state: &mut self.state,
            state_floats: self.state_floats,
            state_page_floats: self.state_page_floats,
        }
    }

    pub fn block_size(&self) -> usize {
        self.layout.block_tokens
    }

    fn take(&mut self, what: &str) -> Result<u32> {
        self.free
            .pop()
            .ok_or_else(|| Error::Cache(format!("the {what} blocks are all in use")))
    }

    /// Grows a sequence's key/value table until it holds `num_computed_tokens + num_new_tokens`
    /// tokens. Fails when the pool has no block left.
    pub fn allocate_slots(
        &mut self,
        table: &mut BlockTable,
        num_computed_tokens: usize,
        num_new_tokens: usize,
    ) -> Result<()> {
        let needed = (num_computed_tokens + num_new_tokens).div_ceil(self.layout.block_tokens);
        let missing = needed.saturating_sub(table.len());
        if missing > self.free.len() {
            return Err(Error::Cache("the key/value blocks are all in use".into()));
        }
        for _ in 0..missing {
            table.push(self.take("key/value")?);
        }
        Ok(())
    }

    /// Whether the pool could hold `tokens` more tokens for a sequence that has read
    /// `num_computed_tokens` so far, over the blocks it already holds.
    pub fn has_slots_for(
        &self,
        table_len: usize,
        num_computed_tokens: usize,
        num_new_tokens: usize,
    ) -> bool {
        let needed = (num_computed_tokens + num_new_tokens).div_ceil(self.layout.block_tokens);
        needed.saturating_sub(table_len) <= self.free.len()
    }

    pub fn free(&mut self, table: &[u32]) {
        self.free.extend_from_slice(table);
    }

    /// Releases everything a sequence holds, so it starts over when it is scheduled again.
    pub fn free_sequence(&mut self, sequence: &mut crate::engine::Sequence) {
        self.free(&sequence.blocks);
        self.free_state(&mut sequence.state);
        sequence.blocks.clear();
        sequence.num_computed_tokens = 0;
    }

    /// How many blocks are free.
    pub fn num_free_blocks(&self) -> usize {
        self.free.len()
    }

    /// Hands out a sequence's two state blocks, with their state set to zero.
    pub fn allocate_state(&mut self, state: &mut StateBlocks) -> Result<()> {
        if !self.has_state {
            return Ok(());
        }
        let mut live = [0; 2];
        for slot in &mut live {
            let block = self.take("state")?;
            let start = block as usize * self.state_page_floats;
            for layer in &mut self.state {
                layer[start..][..self.state_floats].fill(0.0);
            }
            *slot = block;
        }
        state.live = Some(live);
        state.reading = 0;
        Ok(())
    }

    pub fn free_state(&mut self, state: &mut StateBlocks) {
        if let Some(live) = state.live.take() {
            self.free.extend_from_slice(&live);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::CacheFormat;

    /// Two attention layers of one key/value head of size 2, and three delta layers of 12
    /// bytes of state each. A block holds 12 tokens of key/value rows, or one state padded
    /// from 36 to 64 bytes a layer.
    fn config(num_blocks: usize) -> CacheConfig {
        CacheConfig {
            bytes_per_block: 192,
            block_size: 12,
            kv_cache_dtype: CacheFormat::F16,
            num_blocks,
        }
    }

    fn kv() -> CacheSpec {
        CacheSpec::FullAttention {
            layers: 2,
            kv_heads: 1,
            head_dim: 2,
        }
    }

    fn state() -> CacheSpec {
        CacheSpec::RecurrentState {
            layers: 3,
            bytes_per_sequence: 12,
        }
    }

    #[test]
    fn grows_a_table_with_the_sequence() {
        let mut manager = KVCacheManager::new(&[kv(), state()], &config(3)).unwrap();
        let mut table = BlockTable::new();
        manager.allocate_slots(&mut table, 0, 3).unwrap();
        assert_eq!(table, [0]);
        manager.allocate_slots(&mut table, 3, 10).unwrap();
        assert_eq!(table, [0, 1]);
        let store = manager.store();
        assert_eq!(store.layout().block_bytes(), 48);
        assert_eq!(store.k.len(), 2);
        assert_eq!(store.state.len(), 3);
        assert_eq!(manager.block_size(), 12);
    }

    #[test]
    fn refuses_a_sequence_beyond_the_pool() {
        let mut manager = KVCacheManager::new(&[kv()], &config(2)).unwrap();
        let mut table = BlockTable::new();
        manager.allocate_slots(&mut table, 0, 24).unwrap();
        assert_eq!(table, [0, 1]);
        let err = manager.allocate_slots(&mut table, 24, 1).err().unwrap();
        assert_eq!(
            err.to_string(),
            "cache: the key/value blocks are all in use"
        );
    }

    #[test]
    fn hands_out_freed_blocks_again() {
        let mut manager = KVCacheManager::new(&[kv()], &config(2)).unwrap();
        let mut table = BlockTable::new();
        manager.allocate_slots(&mut table, 0, 24).unwrap();
        manager.free(&table);
        table.clear();
        manager.allocate_slots(&mut table, 0, 1).unwrap();
        assert_eq!(table.len(), 1);
        assert_eq!(manager.num_free_blocks(), 1);
    }

    #[test]
    fn hands_out_zeroed_state_blocks_in_pairs_and_swaps_them() {
        let mut manager = KVCacheManager::new(&[state()], &config(2)).unwrap();
        let mut blocks = StateBlocks::default();
        assert_eq!(blocks.current(), None);
        manager.allocate_state(&mut blocks).unwrap();
        let (read, write) = blocks.current().unwrap();
        assert_ne!(read, write);
        manager.store().state(0, write).fill(1.0);
        blocks.flip();
        assert_eq!(blocks.current(), Some((write, read)));
        let mut spare = StateBlocks::default();
        let err = manager.allocate_state(&mut spare).err().unwrap();
        assert_eq!(err.to_string(), "cache: the state blocks are all in use");
        manager.free_state(&mut blocks);
        assert_eq!(blocks.current(), None);
        manager.allocate_state(&mut blocks).unwrap();
        let (read, write) = blocks.current().unwrap();
        assert!(manager.store().state(2, write).iter().all(|&v| v == 0.0));
        assert!(manager.store().state(2, read).iter().all(|&v| v == 0.0));
    }

    #[test]
    fn every_group_draws_from_the_one_pool() {
        let mut manager = KVCacheManager::new(&[kv(), state()], &config(3)).unwrap();
        manager.allocate_state(&mut StateBlocks::default()).unwrap();
        let mut table = BlockTable::new();
        manager.allocate_slots(&mut table, 0, 12).unwrap();
        assert_eq!(manager.num_free_blocks(), 0);
        let err = manager.allocate_slots(&mut table, 12, 1).err().unwrap();
        assert_eq!(
            err.to_string(),
            "cache: the key/value blocks are all in use"
        );
        let err = manager
            .allocate_state(&mut StateBlocks::default())
            .err()
            .unwrap();
        assert_eq!(err.to_string(), "cache: the state blocks are all in use");
    }

    #[test]
    fn rejects_specs_that_do_not_fit_the_block() {
        let err = KVCacheManager::new(&[kv(), kv()], &config(1))
            .err()
            .unwrap();
        assert_eq!(
            err.to_string(),
            "cache: the model asks for more than one key/value cache"
        );
        let err = KVCacheManager::new(&[state(), state()], &config(1))
            .err()
            .unwrap();
        assert_eq!(
            err.to_string(),
            "cache: the model asks for more than one recurrent state cache"
        );
        let small = CacheConfig {
            bytes_per_block: 96,
            ..config(1)
        };
        let err = KVCacheManager::new(&[kv(), state()], &small).err().unwrap();
        assert_eq!(
            err.to_string(),
            "cache: 2 key/value layers of 96 bytes do not fill a block of 96 bytes"
        );
        let short = CacheConfig {
            bytes_per_block: 128,
            ..config(1)
        };
        let err = KVCacheManager::new(&[state()], &short).err().unwrap();
        assert!(
            err.to_string()
                .contains("cannot give each of 3 state layers")
        );
    }
}
