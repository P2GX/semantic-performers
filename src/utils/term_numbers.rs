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
}
