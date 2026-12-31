use super::super::{
    BlockKind, BlockRef, ConnectorMeta, ConnectorPair, LoadResult, Matched, SchedulerConnector,
};
use super::index::Index;
use super::io::{self, Job, Queues};
use crate::config::EngineConfig;
use crate::engine::BlockHash;
use crate::error::{Error, Result};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::Ordering;

pub(in crate::engine::kv_connector) fn build(config: &EngineConfig) -> Result<ConnectorPair> {
    let ssd = config
        .local_ssd
        .as_ref()
        .ok_or_else(|| Error::Config("missing local_ssd settings".into()))?;
    let block_bytes = config.cache.bytes_per_block;
    let index = Index::new(ssd.slots(block_bytes)?);
    let (io, worker) = io::open(ssd, block_bytes)?;
    let scheduler = Scheduler {
        io,
        index,
        block_size: config.cache.block_size,
        state: Vec::new(),
        loads: HashMap::new(),
        saves: VecDeque::new(),
        meta: ConnectorMeta::default(),
    };
    Ok((Box::new(scheduler), Box::new(worker)))
}

struct Scheduler {
    io: Queues,
    index: Index,
    block_size: usize,
    state: Vec<BlockKind>,
    loads: HashMap<u64, Vec<BlockRef>>,
    // A staged request ID may be reused before its write finishes. The one
    // writer always acknowledges jobs in submission order.
    saves: VecDeque<(u64, Vec<BlockRef>)>,
    meta: ConnectorMeta,
}

impl SchedulerConnector for Scheduler {
    fn bind_cache_layout(&mut self, groups: usize, fragments: usize, block_size: usize) {
        self.block_size = block_size;
        self.state = (0..groups)
            .flat_map(|group| {
                (0..fragments).map(move |fragment| BlockKind::State { group, fragment })
            })
            .collect();
    }

    fn get_num_new_matched_tokens(
        &mut self,
        _: u64,
        hashes: &[BlockHash],
        local: usize,
    ) -> Matched {
        self.index.lookup(
            &hashes[local / self.block_size..],
            &self.state,
            self.block_size,
        )
    }

    fn load_async(&self) -> bool {
        true
    }

    fn schedule_load(&mut self, id: u64, blocks: Vec<BlockRef>) {
        let slots = self.index.load(&blocks);
        self.io
            .read
            .send(Job { id, slots })
            .expect("the reader lives with the worker");
        self.meta.loads.extend_from_slice(&blocks);
        self.loads.insert(id, blocks);
    }

    fn get_finished(&mut self) -> Vec<LoadResult> {
        self.io
            .loaded
            .try_iter()
            .inspect(|result| {
                let blocks = self
                    .loads
                    .remove(&result.request_id)
                    .expect("pending SSD load");
                self.index.finish(&blocks, result.success);
            })
            .collect()
    }

    fn request_finished(&mut self, id: u64, blocks: &[BlockRef]) -> bool {
        let Some(kv) = blocks
            .len()
            .checked_sub(self.state.len())
            .filter(|&n| n > 0)
        else {
            return false;
        };
        let boundary = blocks[kv - 1].hash;
        if blocks[kv..]
            .iter()
            .zip(&self.state)
            .any(|(b, &kind)| b.kind != kind || b.hash != boundary)
        {
            return false;
        }
        let (missing, slots) = self.index.save(blocks);
        if missing.is_empty() {
            return false;
        }
        if self.io.write.send(Job { id, slots }).is_err() {
            self.index.finish(&missing, false);
            return false;
        }
        self.meta.saves.push((id, missing.clone()));
        self.saves.push_back((id, missing));
        true
    }

    fn build_connector_meta(&mut self) -> ConnectorMeta {
        std::mem::take(&mut self.meta)
    }

    fn saves_done(&mut self, staged: &[u64]) -> Vec<u64> {
        for (id, success) in self.io.stored.try_iter() {
            let (expected, blocks) = self.saves.pop_front().expect("pending SSD save");
            assert_eq!(id, expected);
            self.index.finish(&blocks, success);
        }
        // The disk index stays pending, but the writer now owns the bytes.
        staged.to_vec()
    }

    fn has_pending_saves(&self) -> bool {
        !self.saves.is_empty()
    }

    fn needs_worker(&self) -> bool {
        !self.meta.is_empty() || self.io.ready.load(Ordering::Acquire)
    }
}
