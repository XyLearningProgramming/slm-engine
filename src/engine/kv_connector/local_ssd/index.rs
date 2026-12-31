use super::super::{BlockKind, BlockRef, Matched};
use crate::engine::BlockHash;
use std::collections::{BTreeMap, HashMap};

type Key = (BlockHash, BlockKind);

fn key(block: &BlockRef) -> Key {
    (block.hash, block.kind)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    Writing,
    Ready,
    Failed,
}

struct Entry {
    slot: u64,
    state: State,
    holds: usize,
    stamp: u64,
}

/// Only the scheduler touches the index. Slots in use by either I/O thread
/// leave the eviction order until the last transfer releases them.
#[derive(Default)]
pub(super) struct Index {
    capacity: u64,
    entries: HashMap<Key, Entry>,
    idle: BTreeMap<u64, Key>,
    clock: u64,
    next: u64,
    free: Vec<u64>,
}

impl Index {
    pub(super) fn new(capacity: u64) -> Self {
        Self {
            capacity,
            ..Self::default()
        }
    }

    pub(super) fn lookup(
        &self,
        hashes: &[BlockHash],
        state: &[BlockKind],
        block_size: usize,
    ) -> Matched {
        let mut available = 0;
        for &hash in hashes {
            match self
                .entries
                .get(&(hash, BlockKind::KeyValue))
                .map(|v| v.state)
            {
                Some(State::Writing) => return Matched::Pending,
                Some(State::Ready) => available += 1,
                _ => break,
            }
        }
        'boundary: for end in (1..=available).rev() {
            for &kind in state {
                match self.entries.get(&(hashes[end - 1], kind)).map(|v| v.state) {
                    Some(State::Writing) => return Matched::Pending,
                    Some(State::Ready) => (),
                    _ => continue 'boundary,
                }
            }
            return Matched::Tokens(end * block_size);
        }
        Matched::None
    }

    fn hold(&mut self, key: Key) -> Option<u64> {
        let entry = self.entries.get_mut(&key)?;
        if entry.holds == 0 {
            self.idle.remove(&entry.stamp);
        }
        entry.holds += 1;
        Some(entry.slot)
    }

    pub(super) fn load(&mut self, blocks: &[BlockRef]) -> Vec<u64> {
        blocks
            .iter()
            .map(|block| self.hold(key(block)).expect("admitted disk hit"))
            .collect()
    }

    fn release(&mut self, key: Key) {
        let entry = self.entries.get_mut(&key).expect("held disk slot");
        entry.holds -= 1;
        if entry.holds == 0 {
            if entry.state == State::Failed {
                self.free.push(entry.slot);
                self.entries.remove(&key);
            } else {
                self.clock += 1;
                entry.stamp = self.clock;
                self.idle.insert(self.clock, key);
            }
        }
    }

    fn allocate(&mut self) -> u64 {
        if let Some(slot) = self.free.pop() {
            return slot;
        }
        if self.next < self.capacity {
            self.next += 1;
            return self.next - 1;
        }
        let (_, victim) = self.idle.pop_first().expect("reserved disk space");
        self.entries.remove(&victim).unwrap().slot
    }

    /// Protect the prefix itself while evicting. Decline the entire save if
    /// another transfer pins too many slots for the missing blocks to fit.
    pub(super) fn save(&mut self, blocks: &[BlockRef]) -> (Vec<BlockRef>, Vec<u64>) {
        if blocks.len() as u64 > self.capacity {
            return Default::default();
        }
        let mut held = Vec::new();
        let mut missing = Vec::new();
        for block in blocks {
            if self.hold(key(block)).is_some() {
                held.push(key(block));
            } else {
                missing.push(*block);
            }
        }
        let available = self.capacity - self.entries.len() as u64 + self.idle.len() as u64;
        if missing.len() as u64 > available {
            missing.clear();
        }
        let mut slots = Vec::with_capacity(missing.len());
        for block in &missing {
            let slot = self.allocate();
            self.entries.insert(
                key(block),
                Entry {
                    slot,
                    state: State::Writing,
                    holds: 1,
                    stamp: 0,
                },
            );
            slots.push(slot);
        }
        for key in held {
            self.release(key);
        }
        (missing, slots)
    }

    pub(super) fn finish(&mut self, blocks: &[BlockRef], success: bool) {
        for block in blocks {
            let key = key(block);
            let entry = self.entries.get_mut(&key).expect("held disk slot");
            if !success {
                entry.state = State::Failed;
            } else if entry.state == State::Writing {
                entry.state = State::Ready;
            }
            self.release(key);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blocks(hashes: &[BlockHash]) -> Vec<BlockRef> {
        BlockRef::from_groups(&vec![0; hashes.len()], hashes, std::iter::empty())
    }

    #[test]
    fn a_busy_slot_survives_eviction_until_both_readers_finish() {
        let mut index = Index::new(3);
        let initial = blocks(&[1, 2, 3]);
        let (saving, slots) = index.save(&initial);
        assert_eq!(slots, [0, 1, 2]);
        assert_eq!(index.lookup(&[1], &[], 4), Matched::Pending);
        assert!(index.save(&initial).0.is_empty());
        index.finish(&saving, true);

        let hit = &initial[..1];
        assert_eq!(index.load(hit), [0]);
        assert_eq!(index.load(hit), [0]);
        index.finish(hit, true);
        assert!(index.save(&blocks(&[4, 5, 6])).0.is_empty());
        assert_eq!(index.lookup(&[1, 2, 3], &[], 4), Matched::Tokens(12));
        let (saving, slots) = index.save(&blocks(&[1, 4]));
        assert_eq!(slots, [1]);
        assert_eq!(saving, blocks(&[4]));
        index.finish(&saving, true);
        assert_eq!(index.lookup(&[1, 2, 3], &[], 4), Matched::Tokens(4));
        index.finish(hit, true);
        assert_eq!(index.lookup(&[1, 4], &[], 4), Matched::Tokens(8));
        assert_eq!(index.idle.len(), 3);
    }

    #[test]
    fn only_a_complete_checkpoint_counts_and_failed_writes_can_retry() {
        let mut index = Index::new(10);
        let checkpoint =
            |hash| BlockRef::from_groups(&[1], &[hash], [&[2, 3][..], &[4, 5][..]].into_iter());
        let first = checkpoint(1);
        let second = checkpoint(2);
        let state: Vec<_> = first[1..].iter().map(|b| b.kind).collect();
        let (saving, _) = index.save(&first);
        index.finish(&saving, true);
        let (saving, _) = index.save(&second[..4]);
        index.finish(&saving, true);
        assert_eq!(index.lookup(&[1, 2], &state, 4), Matched::Tokens(4));
        for success in [false, true] {
            let (saving, _) = index.save(&second);
            assert_eq!(saving, second[4..]);
            assert_eq!(index.lookup(&[1, 2], &state, 4), Matched::Pending);
            index.finish(&saving, success);
            assert_eq!(
                index.lookup(&[1, 2], &state, 4),
                Matched::Tokens(if success { 8 } else { 4 })
            );
        }
        index.load(&second);
        index.finish(&second, false);
        assert_eq!(index.lookup(&[1, 2], &state, 4), Matched::Tokens(4));
    }
}
