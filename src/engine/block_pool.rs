use std::collections::HashMap;

/// The key of one full block of tokens: the hash of its tokens and of every token before them.
pub type BlockHash = u128;

pub fn hash_block_tokens(parent: BlockHash, tokens: &[u32]) -> BlockHash {
    // Two independent 64-bit streams make the 128-bit hash; each starts from the parent
    // hash, so a block's hash depends on its whole prefix.
    let mut low = parent as u64 ^ 0x9E37_79B9_7F4A_7C15;
    let mut high = (parent >> 64) as u64 ^ 0xBF58_476D_1CE4_E5B9;
    for &token in tokens {
        for (stream, byte) in [(&mut low, 0), (&mut high, 1)] {
            *stream ^= u64::from(token) << (byte * 8);
            *stream = stream.wrapping_mul(0x100_0000_01B3);
        }
    }
    let mix = |mut z: u64| {
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    (mix(high) as u128) << 64 | mix(low) as u128
}

/// The pool blocks a sequence's key/value rows lie in, one per `block_size` tokens.
pub type BlockTable = Vec<u32>;

/// Pool blocks of one recurrent group's state, in state layout order. The blocks need
/// not be adjacent, so the key/value block size can stay small.
pub type StatePage = Vec<u32>;

struct Block {
    refs: u32,
    /// The hash of the full block of tokens a released key/value block still holds.
    hash: Option<BlockHash>,
    prev_free: Option<usize>,
    next_free: Option<usize>,
}

/// The free blocks in the order they were last released, the least recently used first, as a
/// doubly linked list so a block can also leave the middle in one step.
#[derive(Default)]
struct FreeQueue {
    head: Option<usize>,
    tail: Option<usize>,
    len: usize,
}

impl FreeQueue {
    fn push_back(&mut self, blocks: &mut [Block], id: usize) {
        let link = blocks.get_mut(id).expect("a block of the pool");
        link.prev_free = self.tail;
        link.next_free = None;
        if let Some(tail) = self.tail {
            blocks[tail].next_free = Some(id);
        } else {
            self.head = Some(id);
        }
        self.tail = Some(id);
        self.len += 1;
    }

    fn pop_front(&mut self, blocks: &mut [Block]) -> Option<usize> {
        let id = self.head?;
        let next = blocks[id].next_free;
        self.head = next;
        match next {
            Some(next) => blocks[next].prev_free = None,
            None => self.tail = None,
        }
        blocks[id].prev_free = None;
        blocks[id].next_free = None;
        self.len -= 1;
        Some(id)
    }

    fn remove(&mut self, blocks: &mut [Block], id: usize) {
        let (prev, next) = (blocks[id].prev_free, blocks[id].next_free);
        match prev {
            Some(prev) => blocks[prev].next_free = next,
            None => self.head = next,
        }
        match next {
            Some(next) => blocks[next].prev_free = prev,
            None => self.tail = prev,
        }
        blocks[id].prev_free = None;
        blocks[id].next_free = None;
        self.len -= 1;
    }

    #[cfg(test)]
    fn order(&self, blocks: &[Block]) -> Vec<usize> {
        let mut order = Vec::with_capacity(self.len);
        let mut current = self.head;
        while let Some(id) = current {
            order.push(id);
            current = blocks[id].next_free;
        }
        order
    }
}

/// The pool of equally sized blocks every cache group draws from, as vLLM v1's block pool:
/// how many sequences hold each block, the free queue in release order, and the key/value blocks
/// kept for reuse under their hashes. A cached free block is taken only after the free blocks
/// that hold nothing.
pub struct BlockPool {
    blocks: Vec<Block>,
    free: FreeQueue,
    /// The key/value block holding the tokens of each hashed block.
    hashes: HashMap<BlockHash, usize>,
    /// Concurrent prefills can finish the same block before either sees a hit.
    /// Only those hashes need storage for additional IDs.
    duplicates: HashMap<BlockHash, Vec<usize>>,
}

impl BlockPool {
    pub fn new(num_blocks: usize) -> Self {
        let mut blocks = Vec::with_capacity(num_blocks);
        for _ in 0..num_blocks {
            blocks.push(Block {
                refs: 0,
                hash: None,
                prev_free: None,
                next_free: None,
            });
        }
        let mut free = FreeQueue::default();
        for id in 0..num_blocks {
            free.push_back(&mut blocks, id);
        }
        Self {
            blocks,
            free,
            hashes: HashMap::new(),
            duplicates: HashMap::new(),
        }
    }

    /// The least recently released block, which stops holding a cached block; `None` when
    /// every block is in use.
    pub(super) fn take(&mut self) -> Option<usize> {
        let id = self.free.pop_front(&mut self.blocks)?;
        if let Some(hash) = self.blocks[id].hash.take() {
            if let Some(others) = self.duplicates.get_mut(&hash) {
                if self.hashes[&hash] == id {
                    self.hashes.insert(hash, others.pop().unwrap());
                } else {
                    others.retain(|&other| other != id);
                }
                if others.is_empty() {
                    self.duplicates.remove(&hash);
                }
            } else {
                self.hashes.remove(&hash);
            }
        }
        self.blocks[id].refs = 1;
        Some(id)
    }

    /// Returns a block to the free queue when nothing holds it any more.
    pub(super) fn release(&mut self, id: usize) {
        let block = &mut self.blocks[id];
        assert!(block.refs > 0, "a released block is held");
        block.refs -= 1;
        if block.refs == 0 {
            self.free.push_back(&mut self.blocks, id);
        }
    }

    /// Marks a free block as held by one more sequence and takes it out of the free queue.
    pub(super) fn touch(&mut self, id: usize) {
        if self.blocks[id].refs == 0 {
            self.free.remove(&mut self.blocks, id);
        }
        self.blocks[id].refs += 1;
    }

    pub(super) fn ref_count(&self, id: u32) -> u32 {
        self.blocks[id as usize].refs
    }

    pub(super) fn cached_block(&self, hash: BlockHash) -> Option<usize> {
        self.hashes.get(&hash).copied()
    }

    /// Keep each copy under its hash without rewriting live block tables.
    pub(super) fn set_cached(&mut self, hash: BlockHash, id: usize) {
        if self.blocks[id].hash.is_some() {
            return;
        }
        self.blocks[id].hash = Some(hash);
        if *self.hashes.entry(hash).or_insert(id) != id {
            self.duplicates.entry(hash).or_default().push(id);
        }
    }

    /// How many blocks are free, including cached ones that can be reused.
    pub(super) fn num_free(&self) -> usize {
        self.free.len
    }

    /// How many blocks the pool holds.
    pub(super) fn num_blocks(&self) -> usize {
        self.blocks.len()
    }

    pub(super) fn num_cached(&self) -> usize {
        self.hashes.len()
    }

    /// The free blocks in release order, the least recently released first.
    #[cfg(test)]
    pub(super) fn free_order(&self) -> Vec<u32> {
        self.free
            .order(&self.blocks)
            .into_iter()
            .map(|id| id as u32)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_hash_survives_until_its_last_physical_copy_is_evicted() {
        for order in [[0, 1, 2], [1, 2, 0], [2, 0, 1]] {
            let mut pool = BlockPool::new(3);
            for id in 0..3 {
                assert_eq!(pool.take(), Some(id));
                pool.set_cached(42, id);
            }
            for id in order {
                pool.release(id);
            }
            for (i, id) in order.into_iter().enumerate() {
                assert_eq!(pool.take(), Some(id));
                if i == 2 {
                    assert_eq!(pool.cached_block(42), None);
                } else {
                    assert!(order[i + 1..].contains(&pool.cached_block(42).unwrap()));
                }
                pool.set_cached(80 + id as u128, id);
            }
            assert_eq!(pool.num_cached(), 3);
        }
    }
}
