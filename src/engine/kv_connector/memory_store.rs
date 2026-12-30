use super::BlockKind;
use super::BlockRef;
use super::ConnectorMeta;
use super::ConnectorPair;
use super::Matched;
use super::SchedulerConnector;
use super::WorkerConnector;
use crate::config::EngineConfig;
use crate::engine::block_pool::BlockHash;
use crate::engine::kv_bytes::KVBytes;
use crate::error::Error;
use crate::error::Result;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::Mutex;

/// An unbounded test connector that keeps blocks in this process's memory under their hashes: the simplest
/// store, and the shape of one that keeps them on a local drive. A finished request's full
/// key/value blocks and the state it kept at its last block boundary are stored for later requests.
#[derive(Debug, Default)]
pub struct MemoryStore;

impl MemoryStore {
    pub fn build(_: &EngineConfig) -> Result<ConnectorPair> {
        let store = Arc::new(Mutex::new(HashMap::new()));
        Ok((
            Box::new(Scheduler {
                store: store.clone(),
                state_groups: 0,
                fragments: 0,
                submitted: HashMap::new(),
                block_size: 0,
                loads: HashMap::new(),
                saves: HashMap::new(),
            }),
            Box::new(Worker {
                store,
                meta: ConnectorMeta::default(),
            }),
        ))
    }
}

type Store = Arc<Mutex<HashMap<(BlockHash, BlockKind), Vec<u8>>>>;

struct Scheduler {
    store: Store,
    state_groups: usize,
    fragments: usize,
    submitted: HashMap<u64, Vec<BlockRef>>,
    block_size: usize,
    /// The blocks each running request loads, until its first batch is prepared.
    loads: HashMap<u64, Vec<BlockRef>>,
    /// The blocks of finished requests, until the executor stored them.
    saves: HashMap<u64, Vec<BlockRef>>,
}

impl Scheduler {
    /// How many whole blocks of a prefix the store holds, the key/value blocks and the state at a
    /// block boundary together, for the longest such prefix.
    fn matched_blocks(&self, hashes: &[BlockHash], local: usize) -> usize {
        let store = self.store.lock().expect("the store");
        let available = hashes[local..]
            .iter()
            .take_while(|&&hash| store.contains_key(&(hash, BlockKind::KeyValue)))
            .count();
        for extra in (1..=available).rev() {
            let boundary = hashes[local + extra - 1];
            if (0..self.state_groups).all(|group| {
                (0..self.fragments).all(|fragment| {
                    store.contains_key(&(boundary, BlockKind::State { group, fragment }))
                })
            }) {
                return extra;
            }
        }
        0
    }
}

impl SchedulerConnector for Scheduler {
    fn bind_cache_layout(&mut self, groups: usize, fragments: usize, block_size: usize) {
        self.state_groups = groups;
        self.fragments = fragments;
        self.block_size = block_size;
    }

    fn get_num_new_matched_tokens(
        &mut self,
        _request_id: u64,
        hashes: &[BlockHash],
        num_computed_tokens: usize,
    ) -> Matched {
        let local = num_computed_tokens / self.block_size;
        let pending = self.saves.values().chain(self.submitted.values());
        if pending
            .flatten()
            .any(|block| block.kind == BlockKind::KeyValue && hashes[local..].contains(&block.hash))
        {
            return Matched::Pending;
        }
        let matched = self.matched_blocks(hashes, local);
        match matched {
            0 => Matched::None,
            blocks => Matched::Tokens(blocks * self.block_size),
        }
    }

    fn schedule_load(&mut self, request_id: u64, blocks: Vec<BlockRef>) {
        self.loads.insert(request_id, blocks);
    }

    fn request_finished(&mut self, request_id: u64, blocks: &[BlockRef]) -> bool {
        if blocks.is_empty() {
            return false;
        }
        self.saves.insert(request_id, blocks.to_vec());
        true
    }

    fn build_connector_meta(&mut self) -> ConnectorMeta {
        let loads = self.loads.drain().flat_map(|(_, blocks)| blocks).collect();
        let saves: Vec<_> = self.saves.drain().collect();
        self.submitted.extend(saves.iter().cloned());
        ConnectorMeta { loads, saves }
    }

    fn saves_done(&mut self, request_ids: &[u64]) -> Vec<u64> {
        request_ids
            .iter()
            .copied()
            .filter(|id| self.submitted.remove(id).is_some())
            .collect()
    }

    fn has_pending_saves(&self) -> bool {
        !self.saves.is_empty() || !self.submitted.is_empty()
    }
}

struct Worker {
    store: Store,
    meta: ConnectorMeta,
}

impl WorkerConnector for Worker {
    fn bind_connector_meta(&mut self, meta: ConnectorMeta) {
        self.meta = meta;
    }

    fn start_load_kv(&mut self, bytes: &mut KVBytes) -> Result<()> {
        let store = self.store.lock().expect("the store");
        for load in &self.meta.loads {
            let block = store
                .get(&(load.hash, load.kind))
                .ok_or_else(|| Error::Cache("the store lost a block".into()))?;
            bytes.write_block(load.block_id, block);
        }
        Ok(())
    }

    fn wait_for_save(&mut self, bytes: &KVBytes) -> Result<Vec<u64>> {
        let mut store = self.store.lock().expect("the store");
        let mut stored = Vec::new();
        for (request_id, blocks) in &self.meta.saves {
            for block in blocks {
                store.insert((block.hash, block.kind), bytes.read_block(block.block_id));
            }
            stored.push(*request_id);
        }
        Ok(stored)
    }
}
