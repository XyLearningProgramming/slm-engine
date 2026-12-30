use crate::config::EngineConfig;
use crate::engine::block_pool::BlockHash;
use crate::engine::kv_bytes::KVBytes;
use crate::error::Result;

/// What one pool block a connector stores or loads holds: key/value rows, or the recurrent state a
/// delta layer group kept at a block boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BlockKind {
    KeyValue,
    /// The fragment is the block's index in the group's state page, independent of
    /// its physical location in the pool.
    State {
        group: usize,
        fragment: usize,
    },
}

/// One pool block a connector stores or loads, with the hash of the tokens it belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockRef {
    pub block_id: u32,
    pub hash: BlockHash,
    pub kind: BlockKind,
}

impl BlockRef {
    /// Both transfer directions use the same keys. KV blocks have one hash each,
    /// and all fragments of the state at the final boundary share its hash.
    pub(crate) fn from_groups<'a>(
        kv: &[u32],
        hashes: &[BlockHash],
        pages: impl Iterator<Item = &'a [u32]>,
    ) -> Vec<Self> {
        debug_assert_eq!(kv.len(), hashes.len());
        let mut blocks: Vec<_> = kv
            .iter()
            .zip(hashes)
            .map(|(&block_id, &hash)| Self {
                block_id,
                hash,
                kind: BlockKind::KeyValue,
            })
            .collect();
        if let Some(&hash) = hashes.last() {
            for (group, page) in pages.enumerate() {
                for (fragment, &block_id) in page.iter().enumerate() {
                    blocks.push(Self {
                        block_id,
                        hash,
                        kind: BlockKind::State { group, fragment },
                    });
                }
            }
        }
        blocks
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Matched {
    None,
    /// The store adds this many tokens beyond the local hit, a whole number of blocks.
    Tokens(usize),
    /// The store cannot say yet; the request waits and is asked again.
    Pending,
}

/// An asynchronous load has stopped writing to its private destinations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoadResult {
    pub request_id: u64,
    pub success: bool,
}

/// The work the scheduler side hands the executor side with a batch: blocks to fill from the store
/// before the model reads them, and finished requests whose blocks to store.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ConnectorMeta {
    pub loads: Vec<BlockRef>,
    pub saves: Vec<(u64, Vec<BlockRef>)>,
}

impl ConnectorMeta {
    pub fn is_empty(&self) -> bool {
        self.loads.is_empty() && self.saves.is_empty()
    }
}

/// The scheduler's half of a connector, as vLLM v1's connector in the scheduler role; it runs on
/// the engine core's thread and decides what comes from and goes to the store.
pub trait SchedulerConnector: Send {
    /// A stored boundary can resume only with all fragments of every recurrent
    /// group, as well as the KV prefix.
    fn bind_cache_layout(&mut self, _groups: usize, _fragments: usize, _block_size: usize) {}

    /// The caller excludes the final token from hashes. Return additional tokens beyond
    /// num_computed_tokens, in whole blocks, as in vLLM v1.
    fn get_num_new_matched_tokens(
        &mut self,
        request_id: u64,
        hashes: &[BlockHash],
        num_computed_tokens: usize,
    ) -> Matched;

    /// The blocks of a request that the executor fills from the store.
    fn schedule_load(&mut self, request_id: u64, blocks: Vec<BlockRef>);

    /// Defer the first forward until `get_finished` reports the load, as in vLLM v1.
    fn load_async(&self) -> bool {
        false
    }

    /// Drain completed loads, including failures and requests aborted during transfer.
    fn get_finished(&mut self) -> Vec<LoadResult> {
        Vec::new()
    }

    /// Whether an otherwise idle executor can advance outstanding transfers.
    fn needs_worker(&self) -> bool {
        true
    }

    /// A request finished. Returns whether the connector takes its blocks: they then stay in
    /// the pool until `saves_done` confirms the connector no longer needs the sources.
    fn request_finished(&mut self, request_id: u64, blocks: &[BlockRef]) -> bool;

    /// The work for the executor's next batch; what was handed over leaves this side.
    fn build_connector_meta(&mut self) -> ConnectorMeta;

    /// Return the holds to release. Staged bytes may still be in transit to the store.
    fn saves_done(&mut self, request_ids: &[u64]) -> Vec<u64>;

    /// Whether finished requests are waiting for their blocks to be stored.
    fn has_pending_saves(&self) -> bool;
}

/// The executor's half of a connector, as vLLM v1's connector in the worker role; it runs on the
/// executor's thread, beside the cache bytes. Only this thread can access the pool.
pub trait WorkerConnector: Send {
    /// Takes the work of the next batch.
    fn bind_connector_meta(&mut self, meta: ConnectorMeta);

    /// Finish synchronous loads before forward. Asynchronous loads have no row in this batch.
    fn start_load_kv(&mut self, bytes: &mut KVBytes) -> Result<()>;

    /// Install asynchronous reads that became ready during a forward without
    /// waiting for another batch. Synchronous connectors have nothing to poll.
    fn poll_loads(&mut self, _bytes: &mut KVBytes) -> Result<()> {
        Ok(())
    }

    /// Return IDs whose save sources can be reused. A transfer can span batches.
    fn wait_for_save(&mut self, bytes: &KVBytes) -> Result<Vec<u64>>;
}

pub type ConnectorPair = (Box<dyn SchedulerConnector>, Box<dyn WorkerConnector>);

pub type ConnectorFactory = fn(&EngineConfig) -> Result<ConnectorPair>;
