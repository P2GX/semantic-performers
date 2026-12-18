use foldhash::HashMap as FoldHashMap;
use std::hash::Hash;

/// Maps Term ID to u32's. This is purely for speedup.
pub(crate) struct TermNumbers<'t, TID> {
    term_to_id: FoldHashMap<&'t TID, u32>,
    term_count: u32,
}

impl<TID> Default for TermNumbers<'_, TID> {
    fn default() -> Self {
        Self {
            term_to_id: FoldHashMap::default(),
            term_count: 0,
        }
    }
}

impl<'t, TID: Eq + Hash> TermNumbers<'t, TID> {
    pub fn number(&mut self, term: &'t TID) -> u32 {
        *self.term_to_id.entry(term).or_insert_with(|| {
            self.term_count += 1;
            self.term_count - 1
        })
    }

    pub fn keys_and_values(&self) -> (Vec<&'t TID>, Vec<&u32>) {
        self.term_to_id.iter().unzip()
    }

    /// Term IDs indexed by their number: `terms_by_number()[n]` is the term that
    /// [`number`](Self::number) mapped to `n`. Unlike [`keys_and_values`](Self::keys_and_values),
    /// whose order follows the hash map, this can be indexed directly.
    pub fn terms_by_number(&self) -> Vec<&'t TID> {
        let mut terms: Vec<Option<&'t TID>> = vec![None; self.term_count as usize];
        for (&term, &n) in &self.term_to_id {
            terms[n as usize] = Some(term);
        }
        terms
            .into_iter()
            .map(|t| t.expect("term numbers are dense"))
            .collect()
    }
}
