/// The tokens of one step and what the layers need to know about them.
pub struct ForwardContext<'a> {
    /// `[T]`: the step's tokens, grouped by sequence.
    pub tokens: &'a [u32],
    /// `[T]`: each token's position in its sequence.
    pub positions: &'a [u32],
    /// `[B+1]`: where each of the `B` sequences' tokens start in `tokens`.
    pub queries: &'a [u32],
    /// `[B]`: each sequence's length after this step.
    pub seq_lens: &'a [u32],
    /// `[B][L]`: each sequence's key/value block table, padded to `L` entries.
    pub block_tables: &'a [u32],
    /// `[B]`: each sequence's state block.
    pub state_blocks: &'a [u32],
    /// `[S]`: the tokens that get a row of logits.
    pub logits_indices: &'a [u32],
}

impl ForwardContext<'_> {
    pub fn sequences(&self) -> usize {
        self.seq_lens.len()
    }

    pub fn block_table(&self, sequence: usize) -> &[u32] {
        let stride = self.block_tables.len() / self.sequences();
        &self.block_tables[sequence * stride..][..stride]
    }
}
