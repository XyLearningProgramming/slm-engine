/// One sequence's recurrent state in one layer: the layer's floats, split into the pieces
/// that fit the pool blocks of the state page. The convolution window can span many pieces.
pub struct DeltaNetState<'a, 'b> {
    chunks: &'b mut [&'a mut [f32]],
    chunk: usize,
    head_dim: usize,
}

impl<'a, 'b> DeltaNetState<'a, 'b> {
    pub fn floats(n_heads: usize, head_dim: usize, conv_width: usize, conv_kernel: usize) -> usize {
        n_heads * head_dim * head_dim + (conv_kernel - 1) * conv_width
    }

    pub(super) fn new(chunks: &'b mut [&'a mut [f32]], head_dim: usize) -> Self {
        let chunk = chunks.first().map_or(0, |c| c.len());
        assert!(
            chunks.iter().all(|c| c.len() <= chunk),
            "a state page's blocks hold equally many floats"
        );
        Self {
            chunks,
            chunk,
            head_dim,
        }
    }

    pub(super) fn set(&mut self, offset: usize, value: f32) {
        self.chunks[offset / self.chunk][offset % self.chunk] = value;
    }

    pub(super) fn row_mut(&mut self, offset: usize) -> (&mut [f32], &mut [f32]) {
        let (block, at) = (offset / self.chunk, offset % self.chunk);
        let first_len = (self.chunk - at).min(self.head_dim);
        let (before, after) = self.chunks.split_at_mut(block + 1);
        let first = &mut before[block][at..at + first_len];
        let rest = if first_len < self.head_dim {
            &mut after[0][..self.head_dim - first_len]
        } else {
            &mut []
        };
        (first, rest)
    }

    pub(super) fn at(&self, offset: usize) -> f32 {
        self.chunks[offset / self.chunk][offset % self.chunk]
    }

    pub(super) fn row(&self, offset: usize) -> (&[f32], &[f32]) {
        let (block, at) = (offset / self.chunk, offset % self.chunk);
        let first = &self.chunks[block][at..];
        if at + self.head_dim <= self.chunk {
            (&first[..self.head_dim], &[])
        } else {
            (
                first,
                &self.chunks[block + 1][..self.head_dim - first.len()],
            )
        }
    }
}

/// Part of a state page as one worker of the AVX2 variant sees it, or the history tail: whole
/// pieces or splits of them covering a contiguous range of the page that starts `base`
/// floats in. Piece lengths are arbitrary; a row may straddle two consecutive pieces.
#[cfg(target_arch = "x86_64")]
pub(super) struct PageView<'a> {
    pieces: Vec<&'a mut [f32]>,
    /// Where each piece starts within the view; the last entry is the view's length.
    bounds: Vec<usize>,
    base: usize,
    head_dim: usize,
}

#[cfg(target_arch = "x86_64")]
impl<'a> PageView<'a> {
    fn over(base: usize, pieces: Vec<&'a mut [f32]>, head_dim: usize) -> Self {
        let mut bounds = Vec::with_capacity(pieces.len() + 1);
        bounds.push(0);
        let mut at = 0;
        for piece in &pieces {
            at += piece.len();
            bounds.push(at);
        }
        Self {
            pieces,
            bounds,
            base,
            head_dim,
        }
    }

    /// The row at `offset` floats into the page, as its (up to) two pieces.
    pub(super) fn row_mut(&mut self, offset: usize) -> (&mut [f32], &mut [f32]) {
        let at = offset - self.base;
        let piece = self.bounds.partition_point(|&bound| bound <= at) - 1;
        let in_piece = at - self.bounds[piece];
        let first_len = (self.pieces[piece].len() - in_piece).min(self.head_dim);
        let (before, after) = self.pieces.split_at_mut(piece + 1);
        let first = &mut before[piece][in_piece..in_piece + first_len];
        let rest = if first_len < self.head_dim {
            &mut after[0][..self.head_dim - first_len]
        } else {
            &mut []
        };
        (first, rest)
    }

    pub(super) fn at(&self, offset: usize) -> f32 {
        let at = offset - self.base;
        let piece = self.bounds.partition_point(|&bound| bound <= at) - 1;
        self.pieces[piece][at - self.bounds[piece]]
    }

    pub(super) fn set(&mut self, offset: usize, value: f32) {
        let at = offset - self.base;
        let piece = self.bounds.partition_point(|&bound| bound <= at) - 1;
        self.pieces[piece][at - self.bounds[piece]] = value;
    }
}

/// Splits a state page into views at the given float offsets, in order and inside the page:
/// each cut ends one view and starts the next, and the last view runs to the page's end.
/// Every view covers a contiguous range of whole pieces or splits of them, no piece is
/// shared, and a cut never falls inside a row.
#[cfg(target_arch = "x86_64")]
pub(super) fn split_views<'a>(
    pieces: &mut [&'a mut [f32]],
    cuts: &[usize],
    head_dim: usize,
) -> Vec<PageView<'a>> {
    let mut views: Vec<(usize, Vec<&'a mut [f32]>)> = vec![(0, Vec::new())];
    let mut next_cut = 0;
    let mut at = 0;
    for piece in pieces.iter_mut() {
        let len = piece.len();
        let mut tail = std::mem::take(piece);
        let mut pos = at;
        while next_cut < cuts.len() && cuts[next_cut] < at + len {
            let cut = cuts[next_cut];
            let (head, rest) = tail.split_at_mut(cut - pos);
            let (_, view) = views.last_mut().expect("a view is open");
            view.push(head);
            views.push((cut, Vec::new()));
            tail = rest;
            pos = cut;
            next_cut += 1;
        }
        let (_, view) = views.last_mut().expect("a view is open");
        view.push(tail);
        at += len;
        if next_cut < cuts.len() && cuts[next_cut] == at {
            views.push((at, Vec::new()));
            next_cut += 1;
        }
    }
    views
        .into_iter()
        .map(|(base, pieces)| PageView::over(base, pieces, head_dim))
        .collect()
}

/// One sequence's state page before the step, read only: the same floats in the same pieces
/// as `DeltaNetState` writes, so a page several sequences read is shared between them.
pub(super) struct DeltaNetRead<'a> {
    chunks: &'a [&'a [f32]],
    chunk: usize,
    head_dim: usize,
}

impl<'a> DeltaNetRead<'a> {
    pub(super) fn new(chunks: &'a [&'a [f32]], head_dim: usize) -> Self {
        let chunk = chunks.first().map_or(0, |c| c.len());
        assert!(
            chunks.iter().all(|c| c.len() <= chunk),
            "a state page's blocks hold equally many floats"
        );
        Self {
            chunks,
            chunk,
            head_dim,
        }
    }

    pub(super) fn at(&self, offset: usize) -> f32 {
        self.chunks[offset / self.chunk][offset % self.chunk]
    }

    pub(super) fn row(&self, offset: usize) -> (&[f32], &[f32]) {
        let (block, at) = (offset / self.chunk, offset % self.chunk);
        let first = &self.chunks[block][at..];
        if at + self.head_dim <= self.chunk {
            (&first[..self.head_dim], &[])
        } else {
            (
                first,
                &self.chunks[block + 1][..self.head_dim - first.len()],
            )
        }
    }
}

/// One step's state pages of the layer's state group: per sequence, the pieces of the page it
/// reads before the step and the pieces of the page it writes, `pieces` each, in the order of
/// the layer's state. Sequences that resume one prefix read one page, so read pieces are
/// shared; each write page is one sequence's.
pub struct StepPages<'a> {
    reads: Vec<&'a [f32]>,
    writes: Vec<&'a mut [f32]>,
    pieces: usize,
}

impl<'a> StepPages<'a> {
    /// One step's pages from every sequence's pieces: `reads` and `writes` sequence by
    /// sequence, `pieces` pieces per page.
    pub fn new(reads: Vec<&'a [f32]>, writes: Vec<&'a mut [f32]>, pieces: usize) -> Self {
        assert_eq!(
            reads.len(),
            writes.len(),
            "one read page and one write page per sequence"
        );
        assert!(
            pieces > 0 && reads.len().is_multiple_of(pieces),
            "whole pages of {pieces} pieces"
        );
        Self {
            reads,
            writes,
            pieces,
        }
    }

    /// `sequence`'s pages for this step: the pieces it reads and the pieces it writes.
    pub fn sequence(&mut self, sequence: usize) -> (&[&'a [f32]], &mut [&'a mut [f32]]) {
        let at = sequence * self.pieces;
        let end = at + self.pieces;
        (&self.reads[at..end], &mut self.writes[at..end])
    }
}

/// One delta-net layer's weights, shape and working buffers, as the kernel reads them; vLLM's
/// op takes a layer name instead and looks the layer up in the forward context.
pub(crate) struct DeltaNetLayer<'a> {
    pub dt_bias: &'a [f32],
    pub a: &'a [f32],
    pub conv_weight: &'a [f32],
    pub n_heads: usize,
    pub n_k_heads: usize,
    pub head_dim: usize,
    pub conv_kernel: usize,
    pub conv: &'a mut [f32],
    pub eps: f32,
}
