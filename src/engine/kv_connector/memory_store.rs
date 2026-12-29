use super::BlockHash;
use super::BlockKind;
use super::BlockRef;
use super::ConnectorMeta;
use super::ConnectorPair;
use super::Matched;
use super::SchedulerConnector;
use super::WorkerConnector;
use crate::config::EngineConfig;
use crate::engine::kv_bytes::KVBytes;
use crate::error::Error;
use crate::error::Result;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::Mutex;

/// A connector that keeps blocks in this process's memory under their hashes: the simplest
/// store, and the shape of one that keeps them on a local drive. A finished request's full
/// key/value blocks and the recurrent state it kept at a block boundary are stored, and a
/// later request whose tokens match starts from them instead of reading them again.
#[derive(Debug, Default)]
pub struct MemoryStore;

impl MemoryStore {
    pub fn build(_: &EngineConfig) -> Result<ConnectorPair> {
        let store = Arc::new(Mutex::new(HashMap::new()));
        Ok((
            Box::new(Scheduler {
                store: store.clone(),
                state_groups: 0,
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
    block_size: usize,
    /// The blocks each running request loads, until its first batch is prepared.
    loads: HashMap<u64, Vec<BlockRef>>,
    /// The blocks of finished requests, until the executor stored them.
    saves: HashMap<u64, Vec<BlockRef>>,
}

impl Scheduler {
    /// How many whole blocks of a prefix the store holds: the key/value blocks of the first
    /// `n` blocks and the state of every recurrent group at the end of block `n`, for the
    /// longest such `n`. A sequence stores its state at its last block boundary only, so that
    /// is where a later request with the same tokens can start.
    fn matched_blocks(&self, hashes: &[BlockHash]) -> usize {
        let store = self.store.lock().expect("the store");
        // The last block is always read again, as in the local prefix cache, to get its logits.
        for blocks in (1..hashes.len().saturating_sub(1) + 1).rev() {
            let boundary = hashes[blocks - 1];
            let state = (0..self.state_groups)
                .all(|group| store.contains_key(&(boundary, BlockKind::State { group })));
            if state && (0..blocks).all(|i| store.contains_key(&(hashes[i], BlockKind::KeyValue))) {
                return blocks;
            }
        }
        0
    }
}

impl SchedulerConnector for Scheduler {
    fn bind_cache_layout(&mut self, state_groups: usize, block_size: usize) {
        self.state_groups = state_groups;
        self.block_size = block_size;
    }

    fn get_num_new_matched_tokens(&mut self, _request_id: u64, hashes: &[BlockHash]) -> Matched {
        let pending =
            self.saves.values().flatten().any(|block| {
                hashes.contains(&block.hash) && matches!(block.kind, BlockKind::KeyValue)
            });
        if pending {
            // A request with these tokens is being stored; asking again after the next batch
            // finds it.
            return Matched::Pending;
        }
        match self.matched_blocks(hashes) {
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
        let saves = self.saves.iter().map(|(id, b)| (*id, b.clone())).collect();
        ConnectorMeta { loads, saves }
    }

    fn saves_done(&mut self, request_ids: &[u64]) -> Vec<u64> {
        let done: Vec<u64> = self
            .saves
            .keys()
            .filter(|id| request_ids.contains(id))
            .copied()
            .collect();
        for id in &done {
            self.saves.remove(id);
        }
        done
    }

    fn has_pending_saves(&self) -> bool {
        !self.saves.is_empty()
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
