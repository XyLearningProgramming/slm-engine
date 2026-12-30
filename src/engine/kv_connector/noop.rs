use super::BlockRef;
use super::ConnectorMeta;
use super::Matched;
use super::SchedulerConnector;
use super::WorkerConnector;
use crate::engine::block_pool::BlockHash;
use crate::engine::kv_bytes::KVBytes;
use crate::error::Result;

/// A connector that does nothing, the engine's default.
#[derive(Debug, Default)]
pub struct NoopConnector;

impl SchedulerConnector for NoopConnector {
    fn get_num_new_matched_tokens(&mut self, _: u64, _: &[BlockHash], _: usize) -> Matched {
        Matched::None
    }

    fn schedule_load(&mut self, _: u64, _: Vec<BlockRef>) {}

    fn request_finished(&mut self, _: u64, _: &[BlockRef]) -> bool {
        false
    }

    fn build_connector_meta(&mut self) -> ConnectorMeta {
        ConnectorMeta::default()
    }

    fn saves_done(&mut self, _: &[u64]) -> Vec<u64> {
        Vec::new()
    }

    fn has_pending_saves(&self) -> bool {
        false
    }
}

impl WorkerConnector for NoopConnector {
    fn bind_connector_meta(&mut self, _: ConnectorMeta) {}

    fn start_load_kv(&mut self, _: &mut KVBytes) -> Result<()> {
        Ok(())
    }

    fn wait_for_save(&mut self, _: &KVBytes) -> Result<Vec<u64>> {
        Ok(Vec::new())
    }
}
