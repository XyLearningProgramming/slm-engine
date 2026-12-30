use slm_engine::engine::BlockHash;
use slm_engine::engine::kv_connector::BlockRef;
use slm_engine::engine::kv_connector::ConnectorMeta;
use slm_engine::engine::kv_connector::Matched;
use slm_engine::engine::kv_connector::SchedulerConnector;

/// Returns one scripted answer, then reports misses.
pub struct FirstLookup(pub Matched);

impl SchedulerConnector for FirstLookup {
    fn get_num_new_matched_tokens(&mut self, _: u64, _: &[BlockHash], _: usize) -> Matched {
        std::mem::replace(&mut self.0, Matched::None)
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
