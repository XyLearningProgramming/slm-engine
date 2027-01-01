use super::super::block_pool::BlockHash;
use super::super::block_pool::BlockPool;
use super::super::block_pool::StatePage;
use super::super::sequence::Sequence;
use std::collections::HashMap;
use std::collections::VecDeque;

/// A sequence's two live state pages of one group. Step `s` reads the page in slot `s % 2` and
/// writes the other, so a step scheduled ahead of the one before it already knows its pages.
#[derive(Debug, Clone, Default)]
pub struct StateBlocks {
    live: Option<[StatePage; 2]>,
}

impl StateBlocks {
    pub fn pair(&self, step: usize) -> Option<(&[u32], &[u32])> {
        let live = self.live.as_ref()?;
        Some((&live[step % 2], &live[1 - step % 2]))
    }

    fn written(&self, step: usize) -> Option<&StatePage> {
        self.live.as_ref().map(|live| &live[1 - step % 2])
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Boundary {
    BeforeTail,
    Latest,
    Shared,
}

struct Checkpoint {
    /// The only request that can retire this checkpoint. A shared junction has no owner.
    owner: Option<u64>,
    before_tail: bool,
    pages: Vec<StatePage>,
}

/// The policy of the recurrent state's cache, as vLLM v1's `MambaManager`: a sequence holds two
/// live state pages per group, and the pages written at a block boundary are kept under the
/// boundary's hash. vLLM names its manager for the Mamba family; here a model declares any
/// recurrent state as `CacheSpec::RecurrentState`, which Qwen3.5's delta-net layers do.
pub(super) struct RecurrentStateManager {
    num_groups: usize,
    /// Every group's page spans the same number of blocks; `cache_layout` refuses the others.
    blocks_per_page: usize,
    zero: Vec<StatePage>,
    checkpoints: HashMap<BlockHash, Checkpoint>,
    checkpoint_order: VecDeque<BlockHash>,
    /// One unproven prefix across the pool, evicted before the regular LRU.
    fallback: Option<BlockHash>,
}

impl RecurrentStateManager {
    pub(super) fn new(num_groups: usize, blocks_per_page: usize) -> Self {
        Self {
            num_groups,
            blocks_per_page,
            zero: Vec::new(),
            checkpoints: HashMap::new(),
            checkpoint_order: VecDeque::new(),
            fallback: None,
        }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.num_groups == 0
    }

    pub(super) fn num_groups(&self) -> usize {
        self.num_groups
    }

    pub(super) fn blocks_per_page(&self) -> usize {
        self.blocks_per_page
    }

    /// The pool blocks that only checkpoints hold: no live sequence reads them. vLLM's free
    /// queue holds its cached blocks the same way, so usage counts them as free.
    pub(super) fn num_checkpoint_blocks(&self, pool: &BlockPool) -> usize {
        self.checkpoints
            .values()
            .flat_map(|checkpoint| checkpoint.pages.iter().flatten())
            .filter(|&&id| pool.ref_count(id) == 1)
            .count()
    }

    /// Only the state at the end of the prefix is needed, so search backwards.
    pub(super) fn find_longest_cache_hit(&self, hashes: &[BlockHash]) -> usize {
        if self.is_empty() {
            return hashes.len();
        }
        hashes
            .iter()
            .rposition(|hash| self.checkpoints.contains_key(hash))
            .map_or(0, |i| i + 1)
    }

    /// Makes room for `needed` blocks by evicting the fallback, then regular checkpoints in
    /// LRU order. Returns `false` when even every checkpoint is not enough. The check runs before
    /// anything is evicted. An evicted hold on the current write slot may avoid a copy even
    /// when it does not free the block.
    pub(super) fn ensure_pool_capacity(
        &mut self,
        pool: &mut BlockPool,
        needed: usize,
        protected: Option<BlockHash>,
        states: &[StateBlocks],
        step: usize,
    ) -> bool {
        let mut available = pool.num_free();
        if available >= needed {
            return true;
        }
        let mut evict = Vec::new();
        for &hash in self.fallback.iter().chain(&self.checkpoint_order) {
            if Some(hash) == protected {
                continue;
            }
            let checkpoint = &self.checkpoints[&hash];
            for (group, page) in checkpoint.pages.iter().enumerate() {
                available += page.iter().filter(|&&id| pool.ref_count(id) == 1).count();
                if states.get(group).and_then(|s| s.written(step)) == Some(page)
                    && page.iter().all(|&id| pool.ref_count(id) == 2)
                {
                    available += page.len();
                }
            }
            evict.push(hash);
            if available >= needed {
                for hash in evict {
                    self.drop_checkpoint(pool, hash);
                }
                return true;
            }
        }
        false
    }

    fn take_page(&mut self, pool: &mut BlockPool) -> StatePage {
        let page: StatePage = (0..self.blocks_per_page)
            .map(|_| pool.take().expect("reserved state page") as u32)
            .collect();
        // TODO(Phase 5): let delta_net start cold sequences from zero via has_initial_state.
        self.zero.push(page.clone());
        page
    }

    pub(super) fn take_zero_pages(&mut self) -> Vec<StatePage> {
        std::mem::take(&mut self.zero)
    }

    /// The blocks `allocate` takes next for these states: two pages for a group without live
    /// ones, or one when a checkpoint lends the read page; a fresh write page for a group whose
    /// write page a checkpoint also holds; nothing for the others.
    pub(super) fn blocks_needed(
        &self,
        pool: &BlockPool,
        states: &[StateBlocks],
        step: usize,
        borrowed_read: bool,
    ) -> usize {
        (0..self.num_groups)
            .map(|i| match states.get(i).and_then(|s| s.written(step)) {
                None => self.blocks_per_page * if borrowed_read { 1 } else { 2 },
                Some(page) if page.iter().any(|&id| pool.ref_count(id) > 1) => page.len(),
                Some(_) => 0,
            })
            .sum()
    }

    /// Only pages taken from the pool need clearing. A borrowed read page stays intact.
    pub(super) fn allocate(
        &mut self,
        pool: &mut BlockPool,
        states: &mut [StateBlocks],
        step: usize,
        checkpoint: Option<BlockHash>,
    ) {
        let read = checkpoint.map(|hash| {
            self.find_checkpoint(pool, hash)
                .expect("reserved checkpoint")
        });
        let mut reads = read.into_iter().flatten();
        for state in states {
            let Some(live) = &mut state.live else {
                let read = reads.next().unwrap_or_else(|| self.take_page(pool));
                let write = self.take_page(pool);
                state.live = Some([read, write]);
                continue;
            };
            let write = &mut live[1 - step % 2];
            if write.iter().any(|&id| pool.ref_count(id) > 1) {
                Self::free_page(pool, write);
                *write = self.take_page(pool);
            }
        }
    }

    pub(super) fn free_states(pool: &mut BlockPool, states: &mut [StateBlocks]) {
        for state in states {
            if let Some(live) = state.live.take() {
                for page in live {
                    Self::free_page(pool, &page);
                }
            }
        }
    }

    fn free_page(pool: &mut BlockPool, page: &[u32]) {
        for &id in page {
            pool.release(id as usize);
        }
    }

    pub(super) fn keep_checkpoint(
        &mut self,
        pool: &mut BlockPool,
        sequence: &mut Sequence,
        hash: BlockHash,
        completed_steps: usize,
        kind: Boundary,
    ) {
        // A request admitted before a junction was discovered can publish it again.
        let shared = kind == Boundary::Shared
            || self
                .checkpoints
                .get(&hash)
                .is_some_and(|c| c.owner.is_none());
        let owner = (!shared).then_some(sequence.request_id);
        if !shared
            && let Some(old) = sequence.replaceable_checkpoint.take()
            && let Some(previous) = self.checkpoints.get(&old)
            && previous.owner == owner
        {
            if previous.before_tail && kind == Boundary::Latest && self.fallback != Some(hash) {
                self.checkpoint_order.retain(|&h| h != old);
                if let Some(stale) = self.fallback.replace(old) {
                    self.drop_checkpoint(pool, stale);
                }
            } else {
                self.drop_checkpoint(pool, old);
            }
        }
        if !shared {
            // A sibling admitted earlier may catch up to the same fallback. Its next
            // boundary must not retire the pool's copy. A learned junction can promote it.
            if self.fallback == Some(hash) {
                return;
            }
            sequence.replaceable_checkpoint = Some(hash);
        }
        self.drop_checkpoint(pool, hash);
        let mut pages = Vec::with_capacity(sequence.state.len());
        for state in &sequence.state {
            let (page, _) = state
                .pair(completed_steps)
                .expect("a sequence holds state pages");
            for &block in page {
                pool.touch(block as usize);
            }
            pages.push(page.to_vec());
        }
        self.checkpoints.insert(
            hash,
            Checkpoint {
                owner,
                before_tail: kind == Boundary::BeforeTail,
                pages,
            },
        );
        self.checkpoint_order.push_back(hash);
    }

    pub(super) fn find_checkpoint(
        &mut self,
        pool: &mut BlockPool,
        hash: BlockHash,
    ) -> Option<Vec<StatePage>> {
        let pages = self.checkpoints.get(&hash)?.pages.clone();
        if self.fallback != Some(hash) {
            self.checkpoint_order.retain(|&h| h != hash);
            self.checkpoint_order.push_back(hash);
        }
        for &block in pages.iter().flatten() {
            pool.touch(block as usize);
        }
        Some(pages)
    }

    fn drop_checkpoint(&mut self, pool: &mut BlockPool, hash: BlockHash) {
        if let Some(checkpoint) = self.checkpoints.remove(&hash) {
            if self.fallback == Some(hash) {
                self.fallback = None;
            }
            self.checkpoint_order.retain(|&h| h != hash);
            for page in checkpoint.pages {
                Self::free_page(pool, &page);
            }
        }
    }

    pub(super) fn num_checkpoints(&self) -> usize {
        self.checkpoints.len()
    }
}
