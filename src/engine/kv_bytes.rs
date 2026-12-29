use crate::error::Error;
use crate::error::Result;
use crate::kernels::KvLayout;
use crate::kernels::as_f32;
use std::mem::size_of;

/// One recurrent state group. A pool block has two halves, one holding every block's key
/// pages and one every block's value pages, so a group reads its state from the same bytes
/// as equally sized pieces, some in each half; a layer's state runs through its pieces.
#[derive(Clone)]
pub(super) struct StateGroup {
    /// 32-bit floats of one sequence's state in one layer.
    floats: usize,
    /// 32-bit floats in one piece.
    piece_floats: usize,
    /// Pieces one pool block holds for the group.
    pieces_per_block: usize,
    /// Pieces one layer's slot in a block counts.
    pieces_per_layer: usize,
    /// Pool blocks one state page spans.
    pub(super) blocks_per_page: usize,
}

/// The layout of one recurrent state group in a pool block of `bytes_per_block` bytes.
pub(super) fn state_group(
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

/// The bytes of the cache pool, which the model runner alone reads and writes: every block's
/// key pages, then every block's value pages, with each state group's pieces in the same bytes.
pub struct KVBytes {
    layout: KvLayout,
    bytes_per_block: usize,
    groups: Vec<StateGroup>,
    pool: Vec<u8>,
}

impl KVBytes {
    pub(super) fn new(
        layout: KvLayout,
        bytes_per_block: usize,
        groups: Vec<StateGroup>,
        num_blocks: usize,
    ) -> Self {
        Self {
            layout,
            bytes_per_block,
            groups,
            pool: vec![0u8; num_blocks * bytes_per_block],
        }
    }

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
    pub fn zero_state_pages(&mut self, pages: &[super::block_pool::StatePage]) {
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

    /// The bytes of one pool block.
    pub fn bytes_per_block(&self) -> usize {
        self.bytes_per_block
    }

    /// Copies one pool block out: its key half, then its value half.
    pub fn read_block(&self, id: u32) -> Vec<u8> {
        let half = self.bytes_per_block / 2;
        let pool_half = self.pool.len() / 2;
        let at = id as usize * half;
        let mut out = Vec::with_capacity(self.bytes_per_block);
        out.extend_from_slice(&self.pool[at..at + half]);
        out.extend_from_slice(&self.pool[pool_half + at..pool_half + at + half]);
        out
    }

    /// Writes one pool block from its key half and value half, as `read_block` returns them.
    pub fn write_block(&mut self, id: u32, bytes: &[u8]) {
        let half = self.bytes_per_block / 2;
        let pool_half = self.pool.len() / 2;
        let at = id as usize * half;
        self.pool[at..at + half].copy_from_slice(&bytes[..half]);
        self.pool[pool_half + at..pool_half + at + half].copy_from_slice(&bytes[half..2 * half]);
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
