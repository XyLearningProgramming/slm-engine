use super::super::block_pool::BlockHash;
use super::super::block_pool::BlockPool;
use super::super::block_pool::StatePage;
use std::collections::HashMap;
use std::collections::VecDeque;

/// A sequence's two live state pages of one group. Step `s` reads the page in slot `s % 2` and
/// writes the other, so a step scheduled ahead of the one before it already knows its pages.
#[derive(Debug, Clone, Default)]
pub struct StateBlocks {
    live: Option<[StatePage; 2]>,
    /// Only the publishing sequence can retire its previous checkpoint.
    checkpoint_id: Option<u64>,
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

struct Checkpoint {
    id: u64,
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
    checkpoints: HashMap<BlockHash, Checkpoint>,
    checkpoint_order: VecDeque<BlockHash>,
    next_id: u64,
}

impl RecurrentStateManager {
    pub(super) fn new(num_groups: usize, blocks_per_page: usize) -> Self {
        Self {
            num_groups,
            blocks_per_page,
            checkpoints: HashMap::new(),
            checkpoint_order: VecDeque::new(),
            next_id: 0,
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

    pub(super) fn contains(&self, hash: BlockHash) -> bool {
        self.checkpoints.contains_key(&hash)
    }

    /// Makes room for `needed` blocks in the whole pool, evicting checkpoints least recently
    /// used first; `false` when even every checkpoint is not enough. The check runs before
    /// anything is evicted. An evicted hold on the current write slot may avoid a copy even
    /// when it does not free the block.
    pub(super) fn ensure_capacity(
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
        for &hash in &self.checkpoint_order {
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

    fn take_page(pool: &mut BlockPool, blocks_per_page: usize) -> StatePage {
        (0..blocks_per_page)
            .map(|_| pool.take().expect("reserved state page") as u32)
            .collect()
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

    /// Takes what `blocks_needed` counted and returns the fresh pages, for the runner to zero.
    /// A group without pages gets a read page from `read`, the pages a checkpoint lends, or a
    /// fresh one; never zero a borrowed page.
    pub(super) fn allocate(
        &self,
        pool: &mut BlockPool,
        states: &mut [StateBlocks],
        step: usize,
        read: Option<Vec<StatePage>>,
    ) -> Vec<StatePage> {
        let mut fresh = Vec::new();
        let mut reads = read.into_iter().flatten();
        for state in states.iter_mut() {
            if state.live.is_some() {
                continue;
            }
            let read = reads.next().unwrap_or_else(|| {
                let page = Self::take_page(pool, self.blocks_per_page);
                fresh.push(page.clone());
                page
            });
            let write = Self::take_page(pool, self.blocks_per_page);
            fresh.push(write.clone());
            state.live = Some([read, write]);
        }
        for state in states.iter_mut() {
            let Some(live) = &mut state.live else {
                continue;
            };
            let write = &mut live[1 - step % 2];
            if write.iter().any(|&id| pool.ref_count(id) > 1) {
                let page = Self::take_page(pool, self.blocks_per_page);
                Self::free_page(pool, write);
                *write = page.clone();
                fresh.push(page);
            }
        }
        fresh
    }

    pub(super) fn free_states(pool: &mut BlockPool, states: &mut [StateBlocks]) {
        for state in states {
            state.checkpoint_id = None;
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
        hash: BlockHash,
        step: usize,
        states: &mut [StateBlocks],
        previous: &mut Option<BlockHash>,
    ) {
        if states.is_empty() {
            return;
        }
        if let Some(old) = previous.replace(hash)
            && self.checkpoints.get(&old).map(|c| c.id) == states[0].checkpoint_id
        {
            self.drop_checkpoint(pool, old);
        }
        self.drop_checkpoint(pool, hash);
        let id = self.next_id;
        self.next_id += 1;
        states[0].checkpoint_id = Some(id);
        let mut pages = Vec::with_capacity(states.len());
        for state in states {
            let page = state.written(step).expect("a sequence holds state pages");
            for &block in page {
                pool.touch(block as usize);
            }
            pages.push(page.clone());
        }
        self.checkpoints.insert(hash, Checkpoint { id, pages });
        self.checkpoint_order.push_back(hash);
    }

    /// Keeps the pages a step wrote under the junction's hash, as vLLM's shared-prefix
    /// checkpoint: the publishing sequence's next boundary does not retire it, so it leaves
    /// only when the pool needs its blocks.
    pub(super) fn keep_shared_checkpoint(
        &mut self,
        pool: &mut BlockPool,
        hash: BlockHash,
        step: usize,
        states: &mut [StateBlocks],
    ) {
        if states.is_empty() {
            return;
        }
        self.drop_checkpoint(pool, hash);
        // No state records this id, so no later publication of this sequence retires it.
        let id = self.next_id;
        self.next_id += 1;
        let mut pages = Vec::with_capacity(states.len());
        for state in states {
            let page = state.written(step).expect("a sequence holds state pages");
            for &block in page {
                pool.touch(block as usize);
            }
            pages.push(page.clone());
        }
        self.checkpoints.insert(hash, Checkpoint { id, pages });
        self.checkpoint_order.push_back(hash);
    }

    pub(super) fn find_checkpoint(
        &mut self,
        pool: &mut BlockPool,
        hash: BlockHash,
    ) -> Option<Vec<StatePage>> {
        let pages = self.checkpoints.get(&hash)?.pages.clone();
        self.checkpoint_order.retain(|&h| h != hash);
        self.checkpoint_order.push_back(hash);
        for &block in pages.iter().flatten() {
            pool.touch(block as usize);
        }
        Some(pages)
    }

    fn drop_checkpoint(&mut self, pool: &mut BlockPool, hash: BlockHash) {
        if let Some(checkpoint) = self.checkpoints.remove(&hash) {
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
