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
use std::collections::HashSet;
use std::sync::Arc;
use std::sync::Mutex;

/// An unbounded test connector that keeps blocks in this process's memory under their hashes: the simplest
/// store, and the shape of one that keeps them on a local drive. A finished request's full
/// key/value blocks and the state it kept at its last block boundary are stored for later requests.
#[derive(Debug, Default)]
pub struct MemoryStore;

impl MemoryStore {
    pub fn build(_: &EngineConfig) -> Result<ConnectorPair> {
        let scheduler = Scheduler::default();
        let worker = Worker {
            store: scheduler.store.clone(),
            meta: ConnectorMeta::default(),
        };
        Ok((Box::new(scheduler), Box::new(worker)))
    }
}

type BlockKey = (BlockHash, BlockKind);
type Store = Arc<Mutex<HashMap<BlockKey, Vec<u8>>>>;

#[derive(Default)]
struct Scheduler {
    store: Store,
    state_keys: Vec<BlockKind>,
    block_size: usize,
    meta: ConnectorMeta,
    /// A second request can offer the same blocks before the first save finishes.
    pending: HashSet<BlockKey>,
    submitted: HashMap<u64, Vec<BlockKey>>,
}

impl Scheduler {
    /// How many whole blocks of a prefix the store holds, the key/value blocks and the state at a
    /// block boundary together, for the longest such prefix.
    fn matched_blocks(&self, hashes: &[BlockHash]) -> usize {
        let store = self.store.lock().expect("the store");
        let available = hashes
            .iter()
            .take_while(|&&hash| store.contains_key(&(hash, BlockKind::KeyValue)))
            .count();
        hashes[..available]
            .iter()
            .rposition(|&hash| {
                self.state_keys
                    .iter()
                    .all(|&kind| store.contains_key(&(hash, kind)))
            })
            .map_or(0, |i| i + 1)
    }
}

impl SchedulerConnector for Scheduler {
    fn bind_cache_layout(&mut self, groups: usize, fragments: usize, block_size: usize) {
        self.state_keys = (0..groups)
            .flat_map(|group| {
                (0..fragments).map(move |fragment| BlockKind::State { group, fragment })
            })
            .collect();
        self.block_size = block_size;
    }

    fn get_num_new_matched_tokens(
        &mut self,
        _request_id: u64,
        hashes: &[BlockHash],
        num_computed_tokens: usize,
    ) -> Matched {
        let hashes = &hashes[num_computed_tokens / self.block_size..];
        if self.pending.iter().any(|(hash, _)| hashes.contains(hash)) {
            return Matched::Pending;
        }
        let matched = self.matched_blocks(hashes);
        match matched {
            0 => Matched::None,
            blocks => Matched::Tokens(blocks * self.block_size),
        }
    }

    fn schedule_load(&mut self, _request_id: u64, blocks: Vec<BlockRef>) {
        self.meta.loads.extend(blocks);
    }

    fn request_finished(&mut self, request_id: u64, blocks: &[BlockRef]) -> bool {
        let store = self.store.lock().expect("the store");
        let missing: Vec<_> = blocks
            .iter()
            .copied()
            .filter(|block| {
                let key = (block.hash, block.kind);
                !store.contains_key(&key) && self.pending.insert(key)
            })
            .collect();
        if missing.is_empty() {
            return false;
        }
        self.meta.saves.push((request_id, missing));
        true
    }

    fn build_connector_meta(&mut self) -> ConnectorMeta {
        let meta = std::mem::take(&mut self.meta);
        for (id, blocks) in &meta.saves {
            self.submitted
                .insert(*id, blocks.iter().map(|b| (b.hash, b.kind)).collect());
        }
        meta
    }

    fn saves_done(&mut self, request_ids: &[u64]) -> Vec<u64> {
        request_ids
            .iter()
            .copied()
            .filter(|id| {
                let Some(keys) = self.submitted.remove(id) else {
                    return false;
                };
                for key in keys {
                    self.pending.remove(&key);
                }
                true
            })
            .collect()
    }

    fn has_pending_saves(&self) -> bool {
        !self.pending.is_empty()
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stores_only_missing_keys_and_waits_for_a_state_only_save() {
        let mut scheduler = Scheduler::default();
        scheduler.bind_cache_layout(1, 2, 4);
        let blocks = BlockRef::from_groups(&[0], &[11], [&[1, 2][..]].into_iter());
        let missing = blocks[2];
        {
            let mut store = scheduler.store.lock().unwrap();
            for block in &blocks[..2] {
                store.insert((block.hash, block.kind), vec![1]);
            }
        }
        assert!(scheduler.request_finished(1, &blocks));
        assert!(!scheduler.request_finished(2, &blocks));
        assert_eq!(
            scheduler.get_num_new_matched_tokens(3, &[11], 0),
            Matched::Pending
        );
        assert_eq!(scheduler.build_connector_meta().saves, [(1, vec![missing])]);
        assert!(!scheduler.request_finished(4, &blocks));
        assert_eq!(
            scheduler.get_num_new_matched_tokens(3, &[11], 0),
            Matched::Pending
        );
        scheduler
            .store
            .lock()
            .unwrap()
            .insert((missing.hash, missing.kind), vec![2]);
        assert_eq!(scheduler.saves_done(&[1]), [1]);
        assert_eq!(
            scheduler.get_num_new_matched_tokens(3, &[11], 0),
            Matched::Tokens(4)
        );
        assert!(!scheduler.request_finished(5, &blocks));
        assert!(!scheduler.has_pending_saves());
        assert!(scheduler.build_connector_meta().is_empty());
    }

    #[test]
    fn a_missing_fragment_falls_back_to_the_last_complete_boundary() {
        let mut scheduler = Scheduler::default();
        scheduler.bind_cache_layout(2, 2, 4);
        let hashes = [11, 22, 33];
        let missing = (
            33,
            BlockKind::State {
                group: 1,
                fragment: 1,
            },
        );
        {
            let mut store = scheduler.store.lock().unwrap();
            for hash in [22, 33] {
                let pages = [&[7, 3][..], &[8, 5][..]];
                for block in BlockRef::from_groups(&[1], &[hash], pages.into_iter()) {
                    store.insert((block.hash, block.kind), vec![block.block_id as u8]);
                }
            }
            assert_eq!(store.remove(&missing), Some(vec![5]));
        }
        // The first block is local. Only the second and third need to be in the store.
        assert_eq!(
            scheduler.get_num_new_matched_tokens(1, &hashes, 4),
            Matched::Tokens(4)
        );
        assert_eq!(
            scheduler.get_num_new_matched_tokens(1, &hashes, 8),
            Matched::None
        );
        scheduler.store.lock().unwrap().insert(missing, vec![5]);
        assert_eq!(
            scheduler.get_num_new_matched_tokens(1, &hashes, 4),
            Matched::Tokens(8)
        );
        assert_eq!(
            scheduler.get_num_new_matched_tokens(1, &hashes, 0),
            Matched::None
        );
    }
}
