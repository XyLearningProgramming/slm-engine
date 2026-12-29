use super::super::block_pool::BlockHash;
use super::super::block_pool::BlockPool;
use super::super::block_pool::StatePage;
use super::super::kv_bytes::StateGroup;
use std::collections::HashMap;
use std::collections::VecDeque;

/// A sequence's two live state pages of one group, once the sequence holds any. A sequence's
/// steps alternate between the two: step `s` reads the page in slot `s % 2` and writes the
/// other, so which page a step uses follows from how many steps the sequence has run, and a
/// step scheduled ahead of the one before it already knows its pages.
#[derive(Debug, Clone, Default)]
pub struct StateBlocks {
    live: Option<[StatePage; 2]>,
    /// Whether each page is a kept checkpoint, which must not be written.
    pinned: [bool; 2],
}

impl StateBlocks {
    /// The page step `step` reads and the one it writes, in that order.
    pub fn pair(&self, step: usize) -> Option<(&[u32], &[u32])> {
        let live = self.live.as_ref()?;
        Some((&live[step % 2], &live[1 - step % 2]))
    }

    /// Whether the page step `step` writes is a kept checkpoint.
    pub fn write_pinned(&self, step: usize) -> bool {
        self.pinned[1 - step % 2]
    }

    /// Puts a kept checkpoint `page` in the slot step `step` reads and returns the page it
    /// replaces.
    pub fn replace_read(&mut self, step: usize, page: StatePage) -> StatePage {
        let live = self.live.as_mut().expect("a sequence holds state pages");
        self.pinned[step % 2] = true;
        std::mem::replace(&mut live[step % 2], page)
    }

    /// The page kept as a checkpoint, if either is.
    pub fn kept_page(&self) -> Option<&StatePage> {
        let live = self.live.as_ref()?;
        (0..2)
            .find(|&slot| self.pinned[slot])
            .map(|slot| &live[slot])
    }

    /// The page step `step` wrote.
    fn written(&self, step: usize) -> Option<&StatePage> {
        self.live.as_ref().map(|live| &live[1 - step % 2])
    }

    /// Marks the page step `step` wrote as a kept checkpoint.
    fn pin_written(&mut self, step: usize) {
        self.pinned[1 - step % 2] = true;
    }
}

/// The policy of the recurrent state groups' cache, as vLLM v1's `MambaManager`: a sequence
/// holds two live state pages per group and each step reads one and writes the other; the
/// pages a step wrote at a block boundary are kept under the boundary's hash, with the
/// key/value blocks of the same tokens, until a later sequence restores them.
pub(super) struct RecurrentStateManager {
    /// The state pages kept for each block boundary, one page per state group.
    checkpoints: HashMap<BlockHash, Vec<StatePage>>,
    /// The kept boundaries, the least recently used first.
    checkpoint_order: VecDeque<BlockHash>,
}

impl RecurrentStateManager {
    pub(super) fn new() -> Self {
        Self {
            checkpoints: HashMap::new(),
            checkpoint_order: VecDeque::new(),
        }
    }

    /// Takes a block for a state page; when no block is free, the oldest kept boundary gives
    /// up its pages first.
    fn take(&mut self, pool: &mut BlockPool) -> Option<usize> {
        loop {
            if let Some(id) = pool.take() {
                return Some(id);
            }
            if !self.evict_oldest(pool) {
                return None;
            }
        }
    }

    /// Fills `page` with a fresh page of group `group`; a page that cannot be finished gives
    /// its blocks back.
    fn take_page(
        &mut self,
        pool: &mut BlockPool,
        groups: &[StateGroup],
        group: usize,
        page: &mut StatePage,
    ) -> Option<()> {
        for _ in 0..groups[group].blocks_per_page {
            let Some(id) = self.take(pool) else {
                Self::free_page(pool, page);
                page.clear();
                return None;
            };
            page.push(id as u32);
        }
        Some(())
    }

    /// Hands out the two live state pages of every group; the returned pages are fresh and
    /// the runner zeroes them.
    pub(super) fn allocate_states(
        &mut self,
        pool: &mut BlockPool,
        groups: &[StateGroup],
        states: &mut [StateBlocks],
    ) -> Option<Vec<StatePage>> {
        let mut fresh = Vec::new();
        for (group, state) in states.iter_mut().enumerate() {
            if state.live.is_some() {
                continue;
            }
            let mut live = [StatePage::new(), StatePage::new()];
            let full = [0, 1].iter().all(|&slot| {
                self.take_page(pool, groups, group, &mut live[slot])
                    .is_some()
            });
            if !full {
                for page in &live {
                    Self::free_page(pool, page);
                }
                return None;
            }
            fresh.extend(live.iter().cloned());
            state.live = Some(live);
            state.pinned = [false; 2];
        }
        Some(fresh)
    }

    /// Swaps a kept state page for a fresh one before it would be written; the runner zeroes
    /// the returned pages.
    pub(super) fn ensure_writable(
        &mut self,
        pool: &mut BlockPool,
        groups: &[StateGroup],
        states: &mut [StateBlocks],
        step: usize,
    ) -> Option<Vec<StatePage>> {
        let mut fresh = Vec::new();
        for (group, state) in states.iter_mut().enumerate() {
            if !state.write_pinned(step) {
                continue;
            }
            let writing = 1 - step % 2;
            let mut page = StatePage::with_capacity(groups[group].blocks_per_page);
            self.take_page(pool, groups, group, &mut page)?;
            let old = std::mem::replace(
                &mut state.live.as_mut().expect("a sequence holds state pages")[writing],
                page.clone(),
            );
            state.pinned[writing] = false;
            Self::free_page(pool, &old);
            fresh.push(page);
        }
        Some(fresh)
    }

    /// Releases the live state pages of every group.
    pub(super) fn free_state(pool: &mut BlockPool, states: &mut [StateBlocks]) {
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

    /// Keeps the state pages a sequence wrote this step for the block boundary named by
    /// `hash`, replacing the boundary the sequence kept before. The pages stay held by the
    /// cache until they are evicted.
    pub(super) fn keep_checkpoint(
        &mut self,
        pool: &mut BlockPool,
        hash: BlockHash,
        step: usize,
        states: &mut [StateBlocks],
        previous: &mut Option<BlockHash>,
    ) {
        let mut pages = Vec::with_capacity(states.len());
        for state in states.iter_mut() {
            let page = state
                .written(step)
                .expect("a sequence holds state pages")
                .clone();
            for &id in &page {
                pool.touch(id as usize);
            }
            state.pin_written(step);
            pages.push(page);
        }
        self.checkpoints.insert(hash, pages);
        self.checkpoint_order.push_back(hash);
        if let Some(old) = previous.replace(hash) {
            self.drop_checkpoint(pool, &old);
        }
    }

    /// The kept state pages for a block boundary, held by one more sequence.
    pub(super) fn find_checkpoint(
        &mut self,
        pool: &mut BlockPool,
        hash: BlockHash,
    ) -> Option<Vec<StatePage>> {
        let pages = self.checkpoints.get(&hash)?.clone();
        for page in &pages {
            for &id in page {
                pool.touch(id as usize);
            }
        }
        Some(pages)
    }

    fn drop_checkpoint(&mut self, pool: &mut BlockPool, hash: &BlockHash) {
        if let Some(pages) = self.checkpoints.remove(hash) {
            self.checkpoint_order.retain(|h| h != hash);
            for page in pages {
                Self::free_page(pool, &page);
            }
        }
    }

    /// Drops the least recently used kept state; false when none is kept.
    fn evict_oldest(&mut self, pool: &mut BlockPool) -> bool {
        let Some(hash) = self.checkpoint_order.pop_front() else {
            return false;
        };
        if let Some(pages) = self.checkpoints.remove(&hash) {
            for page in pages {
                Self::free_page(pool, &page);
            }
        }
        true
    }

    /// How many block boundaries have their state kept.
    pub(super) fn num_checkpoints(&self) -> usize {
        self.checkpoints.len()
    }
}
