use crate::config::EngineConfig;
use crate::engine::block_pool::BlockHash;
use crate::engine::kv_bytes::KVBytes;
use crate::error::Result;

/// What one pool block a connector stores or loads holds: key/value rows, or the recurrent state a
/// delta layer group kept at a block boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BlockKind {
    KeyValue,
    State { group: usize, fragment: usize },
}

/// One pool block a connector stores or loads, with the hash of the tokens it belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockRef {
    pub block_id: u32,
    pub hash: BlockHash,
    pub kind: BlockKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Matched {
    None,
    /// The store adds this many tokens beyond the local hit, a whole number of blocks.
    Tokens(usize),
    /// The store cannot say yet; the request waits and is asked again.
    Pending,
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

    /// A request finished. Returns whether the connector takes its blocks: they then stay in
    /// the pool until the executor stored them, which the core learns from `saves_done`.
    fn request_finished(&mut self, request_id: u64, blocks: &[BlockRef]) -> bool;

    /// The work for the executor's next batch; what was handed over leaves this side.
    fn build_connector_meta(&mut self) -> ConnectorMeta;

    /// The executor stored the blocks of these requests, so the pool may reuse them; returns
    /// the requests whose blocks were taken and are now released.
    fn saves_done(&mut self, request_ids: &[u64]) -> Vec<u64>;

    /// Whether finished requests are waiting for their blocks to be stored.
    fn has_pending_saves(&self) -> bool;
}

/// The executor's half of a connector, as vLLM v1's connector in the worker role; it runs on the
/// executor's thread, beside the cache bytes. Both operations finish before they return.
pub trait WorkerConnector: Send {
    /// Takes the work of the next batch.
    fn bind_connector_meta(&mut self, meta: ConnectorMeta);

    /// Fills the pool blocks of the batch's loads from the store, before the model reads them.
    fn start_load_kv(&mut self, bytes: &mut KVBytes) -> Result<()>;

    /// Stores the finished requests' blocks into the store; returns the requests stored.
    fn wait_for_save(&mut self, bytes: &KVBytes) -> Result<Vec<u64>>;
}

pub type ConnectorPair = (Box<dyn SchedulerConnector>, Box<dyn WorkerConnector>);

pub type ConnectorFactory = fn(&EngineConfig) -> Result<ConnectorPair>;
