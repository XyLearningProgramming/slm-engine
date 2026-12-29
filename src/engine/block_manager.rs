use crate::config::CacheConfig;
use crate::error::{Error, Result};
use crate::kernels::{KvLayout, as_f32};
use std::collections::{HashMap, VecDeque};
use std::mem::size_of;

/// The key of one full block of tokens: the hash of its tokens and of every token before
/// them, so a chain of hashes names a prefix.
pub type BlockHash = u128;

/// Hashes a full block of tokens together with the hash of the blocks before it.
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

/// What one group of a model's layers keeps in the cache, and how a sequence uses it. Every
/// group's blocks come from the one cache pool, and a pool block is one key/value page wide, so
/// whatever it holds has that many bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheSpec {
    /// Key/value rows for the model's attention layers, one row per token. A sequence holds a
    /// block per `block_size` tokens until it is released, and a full block is reusable by a
    /// later sequence with the same tokens.
    FullAttention {
        layers: usize,
        kv_heads: usize,
        head_dim: usize,
    },
    /// The recurrent state of one group of the model's delta-net layers. A sequence holds two
    /// state pages per group and each step reads one and writes the other, so the state from
    /// before the step stays in the page that was read; a page is reusable only at a block
    /// boundary, together with the key/value blocks of the same tokens. A page spans as many
    /// pool blocks as the state needs.
    RecurrentState {
        layers: usize,
        bytes_per_sequence: usize,
    },
}

pub type BlockTable = Vec<u32>;

/// The pool blocks holding one recurrent state page.
pub type StatePage = Vec<u32>;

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

    /// Marks the page step `step` wrote as a kept checkpoint.
    pub fn pin_written(&mut self, step: usize) {
        self.pinned[1 - step % 2] = true;
    }

    /// Puts a kept checkpoint `page` in the slot step `step` reads and returns the page it
    /// replaces.
    pub fn replace_read(&mut self, step: usize, page: StatePage) -> StatePage {
        let live = self.live.as_mut().expect("a sequence holds state pages");
        self.pinned[step % 2] = true;
        std::mem::replace(&mut live[step % 2], page)
    }
}

/// A block of the pool: how many sequences hold it, and its place in the free queue.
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
    /// Puts a block at the end, as the most recently released.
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

    /// Takes the least recently released block.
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

    /// Takes a block out of the queue wherever it is.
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

/// One recurrent state group. A pool block has two halves, one holding every block's key
/// pages and one every block's value pages, so a group reads its state from the same bytes
/// as equally sized pieces, some in each half; a layer's state runs through its pieces.
#[derive(Clone)]
struct StateGroup {
    /// 32-bit floats of one sequence's state in one layer.
    floats: usize,
    /// 32-bit floats in one piece.
    piece_floats: usize,
    /// Pieces one pool block holds for the group.
    pieces_per_block: usize,
    /// Pieces one layer's slot in a block counts.
    pieces_per_layer: usize,
    /// Pool blocks one state page spans.
    blocks_per_page: usize,
}

/// The cache pool: blocks of equal size, one free list, and every group of layers reading its
/// own pages in the same bytes of a block.
pub struct KVCacheManager {
    layout: KvLayout,
    groups: Vec<StateGroup>,
    blocks: Vec<Block>,
    free: FreeQueue,
    /// The key/value block holding the tokens of each hashed block.
    hashes: HashMap<BlockHash, usize>,
    /// The state pages kept for each block boundary, one page per state group.
    checkpoints: HashMap<BlockHash, Vec<StatePage>>,
    /// The kept boundaries, the least recently used first.
    checkpoint_order: VecDeque<BlockHash>,
    enable_prefix_caching: bool,
}

/// The bytes of the cache pool, which the model runner alone reads and writes: every block's
/// key pages, then every block's value pages, with each state group's pieces in the same bytes.
pub struct KVBytes {
    layout: KvLayout,
    bytes_per_block: usize,
    groups: Vec<StateGroup>,
    pool: Vec<u8>,
}

impl KVBytes {
    /// The caches of one step.
    pub fn store(&mut self) -> CacheStore<'_> {
        CacheStore {
            layout: self.layout,
            bytes_per_block: self.bytes_per_block,
            groups: &self.groups,
            pool: &mut self.pool,
        }
    }

    /// Sets freshly handed-out state pages to zero, in both halves of each of their blocks.
    pub fn zero_state_pages(&mut self, pages: &[StatePage]) {
        let half = self.bytes_per_block / 2;
        let pool_half = self.pool.len() / 2;
        for page in pages {
            for &block in page {
                let at = block as usize * half;
                self.pool[at..][..half].fill(0);
                self.pool[pool_half + at..][..half].fill(0);
            }
        }
    }

    /// The bytes of the pool.
    pub fn bytes(&self) -> usize {
        self.pool.len()
    }
}

/// The caches of one step, borrowed from the cache bytes.
pub struct CacheStore<'a> {
    layout: KvLayout,
    bytes_per_block: usize,
    groups: &'a [StateGroup],
    pool: &'a mut [u8],
}

impl CacheStore<'_> {
    pub fn layout(&self) -> KvLayout {
        self.layout
    }

    /// The key and value caches of attention layer `layer`: the pool from where that layer's
    /// key pages start, and from where its value pages start. The first half of the pool holds
    /// every block's key pages and the second half every block's value pages, one page per
    /// layer in each; the kernels find a block's page by its id and `KvLayout::pages_per_block`.
    pub fn kv(&mut self, layer: usize) -> (&mut [u8], &mut [u8]) {
        let page = self.layout.block_bytes();
        let (k, v) = self.pool.split_at_mut(self.pool.len() / 2);
        (&mut k[layer * page..], &mut v[layer * page..])
    }

    /// Where piece `piece` of the state of layer `layer` lies when state group `group` holds
    /// pool block `block`: (start in the pool, length in bytes).
    fn piece_range(
        &self,
        group: usize,
        layer: usize,
        block: u32,
        piece: usize,
    ) -> Option<(usize, usize)> {
        let group = &self.groups[group];
        let floats = (group.floats - group.piece_floats * piece).min(group.piece_floats);
        if floats == 0 {
            return None;
        }
        let per_half = group.pieces_per_block / 2;
        let local = layer * group.pieces_per_layer + piece % group.pieces_per_layer;
        let (half, in_half) = (local / per_half, local % per_half);
        let half_bytes = self.bytes_per_block / 2;
        let start = half * self.pool.len() / 2
            + block as usize * half_bytes
            + in_half * group.piece_floats * size_of::<f32>();
        Some((start, floats * size_of::<f32>()))
    }

    /// The recurrent state of layer `layer` in two different state pages of state group
    /// `group`, the first one returned for the first page. A page's pieces come in the order
    /// of the layer's state.
    pub fn state_pair(
        &mut self,
        group: usize,
        layer: usize,
        read: &[u32],
        write: &[u32],
    ) -> (Vec<&mut [f32]>, Vec<&mut [f32]>) {
        assert_ne!(
            read, write,
            "a sequence reads and writes different state pages"
        );
        let pieces_per_page = self.groups[group].pieces_per_layer * read.len();
        let mut ranges = Vec::with_capacity(2 * pieces_per_page);
        for page in [read, write] {
            for (block_index, &block) in page.iter().enumerate() {
                let first = block_index * self.groups[group].pieces_per_layer;
                for piece in first..first + self.groups[group].pieces_per_layer {
                    if let Some(range) = self.piece_range(group, layer, block, piece) {
                        ranges.push(range);
                    }
                }
            }
        }
        let pieces: Vec<&mut [f32]> = disjoint_mut(self.pool, &ranges)
            .into_iter()
            .map(as_f32)
            .collect();
        let write_at = ranges.len() / 2;
        let mut pieces = pieces.into_iter();
        let read = (0..write_at)
            .map(|_| pieces.next().expect("a piece per range"))
            .collect();
        let write = pieces.collect();
        (read, write)
    }
}

/// Splits out byte ranges of a slice that do not overlap, in the order given.
fn disjoint_mut<'a>(pool: &'a mut [u8], ranges: &[(usize, usize)]) -> Vec<&'a mut [u8]> {
    let mut order: Vec<usize> = (0..ranges.len()).collect();
    order.sort_unstable_by_key(|&i| ranges[i].0);
    let mut out: Vec<Option<&mut [u8]>> = (0..ranges.len()).map(|_| None).collect();
    let mut rest = pool;
    let mut cursor = 0;
    for i in order {
        let (start, len) = ranges[i];
        assert!(start >= cursor, "the ranges overlap");
        let (_, at) = rest.split_at_mut(start - cursor);
        let (piece, tail) = at.split_at_mut(len);
        out[i] = Some(piece);
        rest = tail;
        cursor = start + len;
    }
    out.into_iter()
        .map(|piece| piece.expect("every range gets its piece"))
        .collect()
}

impl KVCacheManager {
    pub fn new(specs: &[CacheSpec], config: &CacheConfig) -> Result<(Self, KVBytes)> {
        let mut layout = None;
        let mut groups = Vec::new();
        for spec in specs {
            match *spec {
                CacheSpec::FullAttention {
                    layers,
                    kv_heads,
                    head_dim,
                } => {
                    if layout.is_some() {
                        return Err(Error::Cache(
                            "the model asks for more than one key/value cache".into(),
                        ));
                    }
                    let kv_layout = KvLayout {
                        n_kv_heads: kv_heads,
                        head_dim,
                        block_tokens: config.block_size,
                        pages_per_block: layers,
                        format: config.kv_cache_dtype,
                    };
                    if layers * 2 * kv_layout.block_bytes() != config.bytes_per_block {
                        return Err(Error::Cache(format!(
                            "{} key/value layers of {} bytes do not fill a block of {} bytes",
                            layers,
                            2 * kv_layout.block_bytes(),
                            config.bytes_per_block
                        )));
                    }
                    layout = Some(kv_layout);
                }
                CacheSpec::RecurrentState {
                    layers,
                    bytes_per_sequence,
                } => {
                    if layers == 0 || bytes_per_sequence % size_of::<f32>() != 0 {
                        return Err(Error::Cache(
                            "a recurrent state group needs layers, and a state must be a whole number of 32-bit floats".into(),
                        ));
                    }
                    groups.push(state_group(
                        layers,
                        bytes_per_sequence,
                        config.bytes_per_block,
                    )?);
                }
            }
        }
        let Some(layout) = layout else {
            return Err(Error::Cache(
                "the model has no attention layers, so the size of a cache block is not set".into(),
            ));
        };
        let num_blocks = config.num_blocks;
        let bytes_per_block = config.bytes_per_block;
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
        let bytes = KVBytes {
            layout,
            bytes_per_block,
            groups: groups.clone(),
            pool: vec![0u8; num_blocks * bytes_per_block],
        };
        let manager = Self {
            layout,
            groups,
            blocks,
            free,
            hashes: HashMap::new(),
            checkpoints: HashMap::new(),
            checkpoint_order: VecDeque::new(),
            enable_prefix_caching: config.enable_prefix_caching,
        };
        Ok((manager, bytes))
    }

    /// Whether full key/value blocks and the state at block boundaries are kept for reuse.
    pub fn enable_prefix_caching(&self) -> bool {
        self.enable_prefix_caching
    }

    /// The number of state groups, one per `RecurrentState` spec.
    pub fn state_groups(&self) -> usize {
        self.groups.len()
    }

    /// Pool blocks one state page of group `group` spans.
    pub fn blocks_per_page(&self, group: usize) -> usize {
        self.groups[group].blocks_per_page
    }

    /// The page size when there are `groups` state groups, zero when there are none.
    pub fn blocks_per_page_of(&self, groups: usize) -> usize {
        groups.checked_sub(1).map_or(0, |g| self.blocks_per_page(g))
    }

    pub fn block_size(&self) -> usize {
        self.layout.block_tokens
    }

    /// The least recently released block, which becomes the next one in use; it stops
    /// holding a cached block. When no block is free, the oldest kept state is dropped.
    fn take(&mut self, what: &str) -> Result<usize> {
        let Some(id) = self.free.pop_front(&mut self.blocks) else {
            if self.evict_oldest_checkpoint() {
                return self.take(what);
            }
            return Err(Error::Cache(format!("the {what} blocks are all in use")));
        };
        if let Some(hash) = self.blocks[id].hash.take() {
            self.hashes.remove(&hash);
        }
        self.blocks[id].refs = 1;
        Ok(id)
    }

    /// Drops the least recently used kept state; false when none is kept.
    fn evict_oldest_checkpoint(&mut self) -> bool {
        let Some(hash) = self.checkpoint_order.pop_front() else {
            return false;
        };
        if let Some(pages) = self.checkpoints.remove(&hash) {
            for page in pages {
                self.free(&page);
            }
        }
        true
    }

    /// Marks a free block as held by one more sequence and takes it out of the free queue.
    fn touch(&mut self, id: usize) {
        if self.blocks[id].refs == 0 {
            self.free.remove(&mut self.blocks, id);
        }
        self.blocks[id].refs += 1;
    }

    /// The longest run of a prefix's block hashes that the cache still holds, touching each
    /// block so it stays.
    pub fn find_cache_hits(&mut self, hashes: &[BlockHash]) -> Vec<u32> {
        let mut hits = Vec::new();
        for &hash in hashes {
            let Some(&id) = self.hashes.get(&hash) else {
                break;
            };
            self.touch(id);
            hits.push(id as u32);
        }
        hits
    }

    /// Keeps the full blocks of a sequence's key/value table reusable under their hashes.
    pub fn cache_blocks(&mut self, table: &[u32], hashes: &[BlockHash], full_blocks: usize) {
        for i in 0..full_blocks.min(table.len()).min(hashes.len()) {
            let id = table[i] as usize;
            if self.blocks[id].hash.is_none() && !self.hashes.contains_key(&hashes[i]) {
                self.blocks[id].hash = Some(hashes[i]);
                self.hashes.insert(hashes[i], id);
            }
        }
    }

    /// Keeps the state pages a sequence wrote this step for the block boundary named by
    /// `hash`, replacing the boundary the sequence kept before. The pages stay held by the
    /// cache until they are evicted.
    pub fn keep_checkpoint(
        &mut self,
        hash: BlockHash,
        step: usize,
        states: &mut [StateBlocks],
        previous: &mut Option<BlockHash>,
    ) {
        let mut pages = Vec::with_capacity(states.len());
        let slot = 1 - step % 2;
        for state in states.iter_mut() {
            let live = state.live.as_mut().expect("a sequence holds state pages");
            let page = &live[slot];
            for &id in page {
                self.blocks[id as usize].refs += 1;
            }
            state.pinned[slot] = true;
            pages.push(page.clone());
        }
        self.checkpoints.insert(hash, pages);
        self.checkpoint_order.push_back(hash);
        if let Some(old) = previous.replace(hash) {
            self.drop_checkpoint(&old);
        }
    }

    /// The kept state pages for a block boundary, held by one more sequence.
    pub fn find_checkpoint(&mut self, hash: BlockHash) -> Option<Vec<StatePage>> {
        let pages = self.checkpoints.get(&hash)?.clone();
        for page in &pages {
            for &id in page {
                self.touch(id as usize);
            }
        }
        Some(pages)
    }

    fn drop_checkpoint(&mut self, hash: &BlockHash) {
        if let Some(pages) = self.checkpoints.remove(hash) {
            self.checkpoint_order.retain(|h| h != hash);
            for page in pages {
                self.free(&page);
            }
        }
    }

    /// How many key/value blocks and how many state boundaries are kept for reuse.
    pub fn num_cached(&self) -> (usize, usize) {
        (self.hashes.len(), self.checkpoints.len())
    }

    /// Returns a block to the free queue when nothing holds it any more.
    fn release(&mut self, id: usize) {
        let block = &mut self.blocks[id];
        assert!(block.refs > 0, "a released block is held");
        block.refs -= 1;
        if block.refs == 0 {
            self.free.push_back(&mut self.blocks, id);
        }
    }

    /// Grows a sequence's key/value table until it holds `num_computed_tokens + num_new_tokens`
    /// tokens. Fails when the pool has no block left.
    pub fn allocate_slots(
        &mut self,
        table: &mut BlockTable,
        num_computed_tokens: usize,
        num_new_tokens: usize,
    ) -> Result<()> {
        let needed = (num_computed_tokens + num_new_tokens).div_ceil(self.layout.block_tokens);
        let missing = needed.saturating_sub(table.len());
        if missing > self.free.len {
            return Err(Error::Cache("the key/value blocks are all in use".into()));
        }
        for _ in 0..missing {
            let id = self.take("key/value")?;
            table.push(id as u32);
        }
        Ok(())
    }

    /// Whether the pool could hold `tokens` more tokens for a sequence that has read
    /// `num_computed_tokens` so far, over the `table_len` blocks it already holds.
    pub fn has_slots_for(
        &self,
        table_len: usize,
        num_computed_tokens: usize,
        num_new_tokens: usize,
    ) -> bool {
        let needed = (num_computed_tokens + num_new_tokens).div_ceil(self.layout.block_tokens);
        needed.saturating_sub(table_len) <= self.free.len
    }

    pub fn free(&mut self, table: &[u32]) {
        for &id in table {
            self.release(id as usize);
        }
    }

    /// How many blocks are free, including cached ones that can be reused.
    pub fn num_free_blocks(&self) -> usize {
        self.free.len
    }

    /// Hands out a sequence's two state pages of every group, with their state set to zero.
    /// Groups whose pages the sequence already holds keep them. On failure the caller releases
    /// the sequence's state with `free_state`.
    /// Hands out the two live state pages of every group; the returned pages are fresh and
    /// the runner zeroes them.
    pub fn allocate_states(&mut self, states: &mut [StateBlocks]) -> Result<Vec<StatePage>> {
        let mut fresh = Vec::new();
        for (group, state) in states.iter_mut().enumerate() {
            if state.live.is_some() {
                continue;
            }
            let mut live = [StatePage::new(), StatePage::new()];
            for page in &mut live {
                for _ in 0..self.groups[group].blocks_per_page {
                    page.push(self.take("state")? as u32);
                }
                fresh.push(page.clone());
            }
            state.live = Some(live);
            state.pinned = [false; 2];
        }
        Ok(fresh)
    }

    /// Makes sure the page each group writes next is not a kept checkpoint, by swapping a
    /// kept one for a fresh page.
    /// Swaps a kept state page for a fresh one before it would be written; the runner zeroes
    /// the returned pages.
    pub fn ensure_writable(
        &mut self,
        states: &mut [StateBlocks],
        step: usize,
    ) -> Result<Vec<StatePage>> {
        let mut fresh = Vec::new();
        for (group, state) in states.iter_mut().enumerate() {
            if !state.write_pinned(step) {
                continue;
            }
            let writing = 1 - step % 2;
            let mut page = StatePage::with_capacity(self.groups[group].blocks_per_page);
            for _ in 0..self.groups[group].blocks_per_page {
                page.push(self.take("state")? as u32);
            }
            let old = std::mem::replace(
                &mut state.live.as_mut().expect("a sequence holds state pages")[writing],
                page.clone(),
            );
            state.pinned[writing] = false;
            self.free(&old);
            fresh.push(page);
        }
        Ok(fresh)
    }

    pub fn free_state(&mut self, states: &mut [StateBlocks]) {
        for state in states {
            if let Some(live) = state.live.take() {
                for page in live {
                    self.free(&page);
                }
            }
        }
    }

    /// Releases everything a sequence holds, so it starts over when it is scheduled again.
    /// Books a batch that came back: each of its entries has run its step, so its tokens are
    /// computed, and with prefix caching its full key/value blocks are kept and, where its
    /// step ended at a block boundary, the state it wrote. An entry in `dropped` did not run.
    /// Returns the sequences that finished earlier and now hold no step in flight, so their
    /// blocks are released here.
    pub fn complete(
        &mut self,
        sequences: &mut [crate::engine::Sequence],
        entries: &[crate::engine::model_runner::BatchEntry],
        dropped: &[usize],
    ) -> Vec<usize> {
        let mut released = Vec::new();
        for entry in entries {
            let sequence = &mut sequences[entry.index];
            sequence.in_flight -= 1;
            if !dropped.contains(&entry.index) {
                sequence.num_computed_tokens += entry.count;
                sequence.tokens_ahead -= entry.count;
                sequence.sampling_in_flight -= entry.samples() as usize;
                if self.enable_prefix_caching {
                    self.keep(sequence, entry.step);
                }
            } else {
                sequence.tokens_ahead -= entry.count;
                sequence.sampling_in_flight -= entry.samples() as usize;
            }
            if sequence.in_flight == 0 && sequence.status.finished() {
                self.free_sequence(sequence);
                released.push(entry.index);
            }
        }
        released
    }

    /// Keeps what a finished step allows another sequence to reuse: the key/value blocks that
    /// are now full, and the state the step wrote when it ended at a block boundary.
    fn keep(&mut self, sequence: &mut crate::engine::Sequence, step: usize) {
        let block_size = self.block_size();
        let full_blocks = sequence.num_computed_tokens / block_size;
        self.cache_blocks(&sequence.blocks, &sequence.block_hashes, full_blocks);
        if sequence.num_computed_tokens.is_multiple_of(block_size) {
            let hash = sequence.block_hashes[full_blocks - 1];
            self.keep_checkpoint(hash, step, &mut sequence.state, &mut sequence.checkpoint);
        }
    }

    pub fn free_sequence(&mut self, sequence: &mut crate::engine::Sequence) {
        self.free(&sequence.blocks);
        self.free_state(&mut sequence.state);
        sequence.blocks.clear();
        sequence.num_computed_tokens = 0;
    }

    /// The free blocks in the order they are handed out next.
    pub fn free_order(&self) -> Vec<u32> {
        self.free
            .order(&self.blocks)
            .into_iter()
            .map(|id| id as u32)
            .collect()
    }
}

/// Describes a recurrent state group whose layers share the bytes of a block.
fn state_group(
    layers: usize,
    bytes_per_sequence: usize,
    bytes_per_block: usize,
) -> Result<StateGroup> {
    let slot = bytes_per_block / layers;
    let half = bytes_per_block / 2;
    let piece = slot.min(half);
    if bytes_per_block == 0
        || slot * layers != bytes_per_block
        || !half.is_multiple_of(piece)
        || !slot.is_multiple_of(piece)
        || !piece.is_multiple_of(size_of::<f32>())
    {
        return Err(Error::Cache(format!(
            "a block of {bytes_per_block} bytes in two halves cannot give each of {layers} state layers an equal share in equally sized whole 32-bit floats"
        )));
    }
    let floats = bytes_per_sequence / size_of::<f32>();
    let piece_floats = piece / size_of::<f32>();
    Ok(StateGroup {
        floats,
        piece_floats,
        pieces_per_block: bytes_per_block / piece,
        pieces_per_layer: slot / piece,
        blocks_per_page: floats.div_ceil(piece_floats * (slot / piece)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::CacheFormat;

    /// Two attention layers of one key/value head of size 2: a block of 64 bytes holds four
    /// tokens of key/value rows, and one state layer's slice of a block is 64 bytes.
    fn config(num_blocks: usize) -> CacheConfig {
        CacheConfig {
            bytes_per_block: 64,
            block_size: 4,
            kv_cache_dtype: CacheFormat::F16,
            num_blocks,
            enable_prefix_caching: false,
        }
    }

    fn caching(num_blocks: usize) -> CacheConfig {
        CacheConfig {
            enable_prefix_caching: true,
            ..config(num_blocks)
        }
    }

    fn hashes(blocks: &[[u32; 4]]) -> Vec<BlockHash> {
        let mut parent = 0;
        blocks
            .iter()
            .map(|block| {
                parent = hash_block_tokens(parent, block);
                parent
            })
            .collect()
    }

    fn kv() -> CacheSpec {
        CacheSpec::FullAttention {
            layers: 2,
            kv_heads: 1,
            head_dim: 2,
        }
    }

    /// One delta layer with 12 bytes of state, which fits a block.
    fn small_state() -> CacheSpec {
        CacheSpec::RecurrentState {
            layers: 1,
            bytes_per_sequence: 12,
        }
    }

    /// One delta layer with 100 bytes of state: a page spans two blocks.
    fn state() -> CacheSpec {
        CacheSpec::RecurrentState {
            layers: 1,
            bytes_per_sequence: 100,
        }
    }

    #[test]
    fn grows_a_table_with_the_sequence() {
        let (mut manager, mut bytes) = KVCacheManager::new(&[kv(), state()], &config(8)).unwrap();
        let mut table = BlockTable::new();
        manager.allocate_slots(&mut table, 0, 3).unwrap();
        assert_eq!(table, [0]);
        manager.allocate_slots(&mut table, 3, 2).unwrap();
        assert_eq!(table, [0, 1]);
        let mut store = bytes.store();
        assert_eq!(store.layout().block_bytes(), 16);
        assert_eq!(store.layout().pages_per_block, 2);
        let (k, v) = store.kv(1);
        assert_eq!(k.len(), 64 * 8 / 2 - 16);
        assert_eq!(v.len(), 64 * 8 / 2 - 16);
        assert_eq!(manager.block_size(), 4);
    }

    #[test]
    fn refuses_a_sequence_beyond_the_pool() {
        let (mut manager, _bytes) = KVCacheManager::new(&[kv()], &config(2)).unwrap();
        let mut table = BlockTable::new();
        manager.allocate_slots(&mut table, 0, 8).unwrap();
        assert_eq!(table.len(), 2);
        let err = manager.allocate_slots(&mut table, 8, 1).err().unwrap();
        assert_eq!(
            err.to_string(),
            "cache: the key/value blocks are all in use"
        );
    }

    #[test]
    fn hands_out_freed_blocks_in_the_order_they_were_released() {
        let (mut manager, _bytes) = KVCacheManager::new(&[kv()], &config(3)).unwrap();
        let mut table = BlockTable::new();
        manager.allocate_slots(&mut table, 0, 12).unwrap();
        assert_eq!(table, [0, 1, 2]);
        manager.free(&[1]);
        manager.free(&[0]);
        assert_eq!(manager.free_order(), vec![1, 0]);
        let mut again = BlockTable::new();
        manager.allocate_slots(&mut again, 0, 4).unwrap();
        assert_eq!(again, [1]);
        let mut next = BlockTable::new();
        manager.allocate_slots(&mut next, 0, 4).unwrap();
        assert_eq!(next, [0]);
        assert_eq!(manager.num_free_blocks(), 0);
        manager.free(&[2]);
        manager.free(&next);
        assert_eq!(manager.free_order(), vec![2, 0]);
    }

    #[test]
    fn hands_out_zeroed_state_pages_in_pairs_and_swaps_them() {
        let (mut manager, mut bytes) = KVCacheManager::new(&[kv(), state()], &config(4)).unwrap();
        let mut states = vec![StateBlocks::default()];
        assert_eq!(states[0].pair(0), None);
        manager.allocate_states(&mut states).unwrap();
        assert_eq!(states[0].pair(0).map(|(r, _)| r.len()), Some(2));
        let (read, write) = {
            let (read, write) = states[0].pair(0).unwrap();
            (read.to_vec(), write.to_vec())
        };
        let (read, write) = (read.as_slice(), write.as_slice());
        {
            let mut store = bytes.store();
            let (previous, block) = store.state_pair(0, 0, read, write);
            assert!(previous.iter().all(|part| part.iter().all(|&v| v == 0.0)));
            assert_eq!(
                block.iter().map(|part| part.len()).collect::<Vec<_>>(),
                [8, 8, 8, 1]
            );
        }
        bytes.store().state_pair(0, 0, read, write).1[0].fill(1.0);
        {
            let mut store = bytes.store();
            let (previous, block) = store.state_pair(0, 0, read, write);
            assert!(previous.iter().all(|part| part.iter().all(|&v| v == 0.0)));
            assert!(block[0].iter().all(|&v| v == 1.0));
            assert!(block[1].iter().all(|&v| v == 0.0));
        }
        let (next_read, next_write) = states[0].pair(1).unwrap();
        assert_eq!((next_read, next_write), (write, read));
        manager.free_state(&mut states);
        assert_eq!(states[0].pair(0), None);
        // A page handed out again is fresh, and the runner zeroes it.
        let fresh = manager.allocate_states(&mut states).unwrap();
        bytes.zero_state_pages(&fresh);
        let (read, write) = states[0].pair(0).unwrap();
        let mut store = bytes.store();
        for (a, b) in [(read, write), (write, read)] {
            let (first, second) = store.state_pair(0, 0, a, b);
            for part in first.iter().chain(second.iter()) {
                assert!(part.iter().all(|&v| v == 0.0));
            }
        }
    }

    #[test]
    fn a_state_page_spans_blocks_that_need_not_be_adjacent() {
        // Three of four blocks go to one state page and the key/value table; the page's
        // second block is wherever the pool has a free block.
        let (mut manager, _bytes) = KVCacheManager::new(&[kv(), state()], &config(5)).unwrap();
        let mut table = BlockTable::new();
        manager.allocate_slots(&mut table, 0, 4).unwrap();
        assert_eq!(table, [0]);
        let mut states = vec![StateBlocks::default()];
        manager.allocate_states(&mut states).unwrap();
        let (read, write) = states[0].pair(0).unwrap();
        assert_eq!((read.len(), write.len()), (2, 2));
        assert_eq!(read, &[1, 2]);
        assert_eq!(write, &[3, 4]);
        assert_eq!(manager.num_free_blocks(), 0);
    }

    #[test]
    fn every_group_draws_from_the_one_pool() {
        let (mut manager, _bytes) =
            KVCacheManager::new(&[kv(), small_state()], &config(3)).unwrap();
        manager
            .allocate_states(&mut [StateBlocks::default()])
            .unwrap();
        let mut table = BlockTable::new();
        manager.allocate_slots(&mut table, 0, 4).unwrap();
        assert_eq!(manager.num_free_blocks(), 0);
        let err = manager.allocate_slots(&mut table, 8, 1).err().unwrap();
        assert_eq!(
            err.to_string(),
            "cache: the key/value blocks are all in use"
        );
        let err = manager
            .allocate_states(&mut [StateBlocks::default()])
            .err()
            .unwrap();
        assert_eq!(err.to_string(), "cache: the state blocks are all in use");
    }

    #[test]
    fn a_hash_depends_on_the_whole_prefix() {
        let a = hash_block_tokens(0, &[1, 2, 3, 4]);
        assert_eq!(a, hash_block_tokens(0, &[1, 2, 3, 4]));
        assert_ne!(a, hash_block_tokens(0, &[1, 2, 3, 5]));
        assert_ne!(a, hash_block_tokens(0, &[4, 3, 2, 1]));
        assert_ne!(a, hash_block_tokens(7, &[1, 2, 3, 4]));
    }

    #[test]
    fn finds_a_cached_prefix_and_reuses_its_blocks() {
        let blocks = [[1, 1, 1, 1], [2, 2, 2, 2], [3, 3, 3, 3]];
        let keys = hashes(&blocks);
        let (mut manager, _bytes) = KVCacheManager::new(&[kv()], &caching(3)).unwrap();
        let mut table = BlockTable::new();
        manager.allocate_slots(&mut table, 0, 12).unwrap();
        manager.cache_blocks(&table, &keys, 3);
        manager.free(&table);
        assert_eq!(manager.num_free_blocks(), 3);
        assert_eq!(manager.num_cached(), (3, 0));

        // The first two blocks of a prefix that shares them are found and held again, and a
        // prefix that shares nothing is not found at all.
        let next = hashes(&[blocks[0], blocks[1], [9, 9, 9, 9]]);
        assert_eq!(manager.find_cache_hits(&next), [0, 1]);
        assert_eq!(manager.num_free_blocks(), 1);
        assert_eq!(manager.find_cache_hits(&keys), [0, 1, 2]);
        assert!(manager.find_cache_hits(&hashes(&[[7, 7, 7, 7]])).is_empty());
        // Every hold of the three blocks goes back.
        manager.free(&[0, 0, 1, 1, 2]);
        assert_eq!(manager.num_free_blocks(), 3);

        // A new block takes the least recently released one and forgets its hash: the prefix
        // is then found only from its second block on, which is no longer a prefix hit.
        let mut fresh = BlockTable::new();
        manager.allocate_slots(&mut fresh, 0, 4).unwrap();
        assert_eq!(fresh, [0]);
        assert_eq!(manager.num_cached(), (2, 0));
        assert!(manager.find_cache_hits(&keys).is_empty());
    }

    #[test]
    fn keeps_the_state_at_a_boundary_until_it_is_replaced_or_evicted() {
        let (mut manager, _bytes) = KVCacheManager::new(&[kv(), state()], &caching(5)).unwrap();
        let mut states = vec![StateBlocks::default()];
        manager.allocate_states(&mut states).unwrap();
        assert_eq!(manager.num_free_blocks(), 1);
        let mut previous = None;
        manager.keep_checkpoint(11, 0, &mut states, &mut previous);
        assert_eq!(previous, Some(11));
        assert_eq!(manager.num_cached(), (0, 1));
        // The sequence gives up its pages; the kept ones stay held by the cache.
        manager.free_state(&mut states);
        assert_eq!(manager.num_free_blocks(), 3);
        let kept = manager.find_checkpoint(11).expect("the boundary is kept");
        assert_eq!(kept.len(), 1);
        // Finding it holds it for one more sequence; that hold goes back here.
        manager.free(&kept[0]);
        assert!(manager.find_checkpoint(12).is_none());

        // Three blocks are free; two more state pages need four, so the boundary is evicted.
        let mut more = vec![StateBlocks::default()];
        manager.allocate_states(&mut more).unwrap();
        assert_eq!(manager.num_free_blocks(), 1);
        assert!(manager.find_checkpoint(11).is_none());
        assert_eq!(manager.num_cached(), (0, 0));
        manager.free_state(&mut more);
        assert_eq!(manager.num_free_blocks(), 5);
    }
}
