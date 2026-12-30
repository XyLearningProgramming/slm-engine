/// The tokens of one step and what the layers need to know about them.
pub struct ForwardContext<'a> {
    /// `[T]`: the step's tokens, grouped by sequence.
    pub tokens: &'a [u32],
    /// `[T]`: each token's position in its sequence.
    pub positions: &'a [u32],
    /// `[B+1]`: where each of the `B` sequences' tokens start in `tokens`.
    pub queries: &'a [u32],
    /// Physical KV row for each packed token, shared across attention layers.
    pub slot_mapping: &'a [usize],
    /// `[B]`: each sequence's length after this step.
    pub seq_lens: &'a [u32],
    /// `[B][L]`: each sequence's key/value block table, padded to `L` entries.
    pub block_tables: &'a [u32],
    /// The number of state groups, one per `CacheSpec::RecurrentState` of the model.
    pub state_groups: usize,
    /// Pool blocks one state page spans.
    pub state_page: usize,
    /// `[B][G][2][P]`: for each sequence and state group, the page this step reads and the one
    /// it writes, each a list of `state_page` pool blocks.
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

    /// The state pages of group `group` that this step reads and then writes for `sequence`.
    pub fn state_blocks_of(&self, sequence: usize, group: usize) -> (&[u32], &[u32]) {
        let per_group = 2 * self.state_page;
        let start = (sequence * self.state_groups + group) * per_group;
        let pair = &self.state_blocks[start..][..per_group];
        (&pair[..self.state_page], &pair[self.state_page..])
    }
}
