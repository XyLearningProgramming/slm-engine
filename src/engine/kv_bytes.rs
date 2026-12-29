use crate::error::Error;
use crate::error::Result;
use crate::kernels::KvLayout;
use crate::kernels::as_f32;
use std::mem::size_of;

/// One recurrent state group. A pool block has two halves, key pages and value pages, and a group
/// reads its state as equally sized pieces, some in each half; a layer's state runs through its pieces.
#[derive(Clone)]
pub(crate) struct StateGroup {
    /// 32-bit floats of one sequence's state in one layer.
    floats: usize,
    piece_floats: usize,
    pieces_per_block: usize,
    /// Pieces one layer's slot in a block counts.
    pieces_per_layer: usize,
    /// Pool blocks one state page spans.
    pub(crate) blocks_per_page: usize,
}

/// The layout of one recurrent state group in a pool block of `bytes_per_block` bytes.
pub(super) fn state_group(
    layers: usize,
    bytes_per_sequence: usize,
    bytes_per_block: usize,
) -> Result<StateGroup> {
    if layers == 0
        || bytes_per_sequence == 0
        || !bytes_per_sequence.is_multiple_of(size_of::<f32>())
        || bytes_per_block < 2
    {
        return Err(Error::Cache("empty recurrent state layout".into()));
    }
    let slot = bytes_per_block / layers;
    let half = bytes_per_block / 2;
    let piece = slot.min(half);
    if piece == 0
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
    ranges: Vec<(usize, usize)>,
    order: Vec<usize>,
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
            ranges: Vec::new(),
            order: Vec::new(),
        }
    }

    pub fn store(&mut self) -> CacheStore<'_> {
        CacheStore {
            layout: self.layout,
            bytes_per_block: self.bytes_per_block,
            groups: &self.groups,
            pool: &mut self.pool,
            ranges: &mut self.ranges,
            order: &mut self.order,
        }
    }

    /// Sets freshly handed-out state pages to zero.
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

    pub fn bytes(&self) -> usize {
        self.pool.len()
    }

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

pub struct CacheStore<'a> {
    layout: KvLayout,
    bytes_per_block: usize,
    groups: &'a [StateGroup],
    pool: &'a mut [u8],
    ranges: &'a mut Vec<(usize, usize)>,
    order: &'a mut Vec<usize>,
}

impl CacheStore<'_> {
    pub fn layout(&self) -> KvLayout {
        self.layout
    }

    /// The key and value caches of attention layer `layer`, as spans of the pool: the first half of the
    /// pool holds every block's key pages and the second half its value pages, one page per layer in
    /// each; the kernels find a block's page by its id and `KvLayout::pages_per_block`.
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
        let floats = group
            .floats
            .checked_sub(group.piece_floats * piece)?
            .min(group.piece_floats);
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

    /// The recurrent state of layer `layer` in two state pages of group `group`, the first returned for
    /// the first page; a page's pieces come in the order of the layer's state.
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
        assert_eq!(read.len(), self.groups[group].blocks_per_page);
        assert_eq!(write.len(), read.len());
        self.ranges.clear();
        for page in [read, write] {
            for (block_index, &block) in page.iter().enumerate() {
                let first = block_index * self.groups[group].pieces_per_layer;
                for piece in first..first + self.groups[group].pieces_per_layer {
                    if let Some(range) = self.piece_range(group, layer, block, piece) {
                        self.ranges.push(range);
                    }
                }
            }
        }
        let mut read = disjoint_mut(self.pool, self.ranges, self.order);
        let write = read.split_off(read.len() / 2);
        (read, write)
    }
}

fn disjoint_mut<'a>(
    pool: &'a mut [u8],
    ranges: &[(usize, usize)],
    order: &mut Vec<usize>,
) -> Vec<&'a mut [f32]> {
    order.clear();
    order.extend(0..ranges.len());
    order.sort_unstable_by_key(|&i| ranges[i].0);
    let mut out: Vec<&mut [f32]> = Vec::with_capacity(ranges.len());
    out.resize_with(ranges.len(), || &mut []);
    let mut rest = pool;
    let mut cursor = 0;
    for &i in order.iter() {
        let (start, len) = ranges[i];
        assert!(start >= cursor, "the ranges overlap");
        let (_, at) = rest.split_at_mut(start - cursor);
        let (piece, tail) = at.split_at_mut(len);
        out[i] = as_f32(piece);
        rest = tail;
        cursor = start + len;
    }
    out
}
