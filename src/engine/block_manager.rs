use crate::config::Config;
use crate::error::{Error, Result};
use crate::kernels::KvLayout;
use std::mem::size_of;

/// What one group of a model's layers needs from the cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheSpec {
    /// Key/value blocks for the model's attention layers; a block id stands for one block in
    /// every one of these layers.
    FullAttention {
        layers: usize,
        kv_heads: usize,
        head_dim: usize,
    },
    /// One fixed-size block per sequence for the recurrent state of the model's delta-net
    ///    /// layers; never shared, since a state summarizes the whole sequence so far.
    RecurrentState {
        layers: usize,
        bytes_per_sequence: usize,
    },
}

pub type BlockTable = Vec<u32>;

/// The cache pools: every layer's key/value slabs and state slabs, and which blocks are free.
pub struct BlockManager {
    kv: PagedPool,
    state: StatePool,
}

struct PagedPool {
    layout: KvLayout,
    k: Vec<Vec<u8>>,
    v: Vec<Vec<u8>>,
    free: Vec<u32>,
}

struct StatePool {
    layers: Vec<Vec<f32>>,
    floats_per_block: usize,
    free: Vec<u32>,
}

/// The caches of one step, borrowed from the block manager.
pub struct CacheStore<'a> {
    layout: KvLayout,
    state_floats: usize,
    k: &'a mut [Vec<u8>],
    v: &'a mut [Vec<u8>],
    state: &'a mut [Vec<f32>],
}

impl CacheStore<'_> {
    pub fn layout(&self) -> KvLayout {
        self.layout
    }

    /// The key and value cache of attention layer `layer`.
    pub fn kv(&mut self, layer: usize) -> (&mut [u8], &mut [u8]) {
        (&mut self.k[layer][..], &mut self.v[layer][..])
    }

    /// The recurrent state of layer `layer` for the sequence that holds state block `block`.
    pub fn state(&mut self, layer: usize, block: u32) -> &mut [f32] {
        let floats = self.state_floats;
        &mut self.state[layer][block as usize * floats..][..floats]
    }
}

impl BlockManager {
    pub fn new(specs: &[CacheSpec], config: &Config) -> Result<Self> {
        if config.block_tokens == 0 {
            return Err(Error::Cache("a block holds no tokens".into()));
        }
        let mut kv = None;
        let mut state = None;
        for spec in specs {
            match *spec {
                CacheSpec::FullAttention {
                    layers,
                    kv_heads,
                    head_dim,
                } => {
                    if kv.is_some() {
                        return Err(Error::Cache(
                            "the model asks for more than one key/value cache".into(),
                        ));
                    }
                    let layout = KvLayout {
                        n_kv_heads: kv_heads,
                        head_dim,
                        block_tokens: config.block_tokens,
                        format: config.cache_format,
                    };
                    let bytes = config
                        .kv_blocks
                        .checked_mul(layout.block_bytes())
                        .ok_or_else(|| {
                            Error::Cache("the key/value cache overflows in size".into())
                        })?;
                    let slab = || vec![0u8; bytes];
                    kv = Some(PagedPool {
                        layout,
                        k: (0..layers).map(|_| slab()).collect(),
                        v: (0..layers).map(|_| slab()).collect(),
                        free: (0..config.kv_blocks as u32).rev().collect(),
                    });
                }
                CacheSpec::RecurrentState {
                    layers,
                    bytes_per_sequence,
                } => {
                    if state.is_some() {
                        return Err(Error::Cache(
                            "the model asks for more than one recurrent state cache".into(),
                        ));
                    }
                    if bytes_per_sequence % size_of::<f32>() != 0 {
                        return Err(Error::Cache(
                            "a state block is not a whole number of 32-bit floats".into(),
                        ));
                    }
                    let floats_per_block = bytes_per_sequence / size_of::<f32>();
                    let floats = config
                        .max_sequences
                        .checked_mul(floats_per_block)
                        .ok_or_else(|| Error::Cache("the state cache overflows in size".into()))?;
                    state = Some(StatePool {
                        layers: (0..layers).map(|_| vec![0.0; floats]).collect(),
                        floats_per_block,
                        free: (0..config.max_sequences as u32).rev().collect(),
                    });
                }
            }
        }
        Ok(Self {
            kv: kv.unwrap_or(PagedPool {
                layout: KvLayout {
                    n_kv_heads: 0,
                    head_dim: 0,
                    block_tokens: config.block_tokens,
                    format: config.cache_format,
                },
                k: Vec::new(),
                v: Vec::new(),
                free: Vec::new(),
            }),
            state: state.unwrap_or(StatePool {
                layers: Vec::new(),
                floats_per_block: 0,
                free: Vec::new(),
            }),
        })
    }

    pub fn store(&mut self) -> CacheStore<'_> {
        CacheStore {
            layout: self.kv.layout,
            state_floats: self.state.floats_per_block,
            k: &mut self.kv.k,
            v: &mut self.kv.v,
            state: &mut self.state.layers,
        }
    }

    /// Grows a sequence's table until it holds `cached + new` tokens.
    pub fn allocate(&mut self, table: &mut BlockTable, cached: usize, new: usize) -> Result<()> {
        let needed = (cached + new).div_ceil(self.kv.layout.block_tokens);
        while table.len() < needed {
            let block = self
                .kv
                .free
                .pop()
                .ok_or_else(|| Error::Cache("the key/value blocks are all in use".into()))?;
            table.push(block);
        }
        Ok(())
    }

    pub fn free(&mut self, table: &[u32]) {
        self.kv.free.extend_from_slice(table);
    }

    /// Hands out a state block with every layer's part set to zero.
    pub fn allocate_state(&mut self) -> Result<u32> {
        let block = self
            .state
            .free
            .pop()
            .ok_or_else(|| Error::Cache("the state blocks are all in use".into()))?;
        let floats = self.state.floats_per_block;
        for layer in &mut self.state.layers {
            layer[block as usize * floats..][..floats].fill(0.0);
        }
        Ok(block)
    }

    pub fn free_state(&mut self, block: u32) {
        self.state.free.push(block);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> Config {
        Config {
            block_tokens: 4,
            kv_blocks: 2,
            max_sequences: 1,
            ..Config::default()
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
        let mut manager = BlockManager::new(&[kv(), state()], &config()).unwrap();
        let mut table = BlockTable::new();
        manager.allocate(&mut table, 0, 3).unwrap();
        assert_eq!(table, [0]);
        manager.allocate(&mut table, 3, 2).unwrap();
        assert_eq!(table, [0, 1]);
        let store = manager.store();
        assert_eq!(store.layout().block_bytes(), 16);
        assert_eq!(store.k.len(), 2);
        assert_eq!(store.state[0].len(), 3);
    }

    #[test]
    fn refuses_a_sequence_beyond_the_pool() {
        let mut manager = BlockManager::new(&[kv()], &config()).unwrap();
        let mut table = BlockTable::new();
        manager.allocate(&mut table, 0, 8).unwrap();
        assert_eq!(table, [0, 1]);
        let err = manager.allocate(&mut table, 8, 1).err().unwrap();
        assert_eq!(
            err.to_string(),
            "cache: the key/value blocks are all in use"
        );
    }

    #[test]
    fn hands_out_freed_blocks_again() {
        let mut manager = BlockManager::new(&[kv()], &config()).unwrap();
        let mut table = BlockTable::new();
        manager.allocate(&mut table, 0, 8).unwrap();
        manager.free(&table);
        table.clear();
        manager.allocate(&mut table, 0, 1).unwrap();
        assert_eq!(table, [1]);
    }

    #[test]
    fn hands_out_each_state_block_once_and_empty() {
        let mut manager = BlockManager::new(&[state()], &config()).unwrap();
        assert_eq!(manager.allocate_state().unwrap(), 0);
        manager.store().state(0, 0).fill(1.0);
        let err = manager.allocate_state().err().unwrap();
        assert_eq!(err.to_string(), "cache: the state blocks are all in use");
        manager.free_state(0);
        assert_eq!(manager.allocate_state().unwrap(), 0);
        assert!(manager.store().state(2, 0).iter().all(|&v| v == 0.0));
    }

    #[test]
    fn rejects_a_second_cache_of_one_kind() {
        let err = BlockManager::new(&[kv(), kv()], &config()).err().unwrap();
        assert_eq!(
            err.to_string(),
            "cache: the model asks for more than one key/value cache"
        );
        let err = BlockManager::new(&[state(), state()], &config())
            .err()
            .unwrap();
        assert_eq!(
            err.to_string(),
            "cache: the model asks for more than one recurrent state cache"
        );
    }
}
