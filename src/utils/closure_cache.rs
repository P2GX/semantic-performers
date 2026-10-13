use crate::error::SemperError;
use crate::ontology::traits::GetAncestorIDs;
use foldhash::{HashMap as FoldHashMap, HashMapExt};
use std::collections::hash_map::Entry;
use std::hash::Hash;

#[derive(Clone, Debug)]
pub(crate) struct ClosureCache<'a, TID, O> {
    inner: FoldHashMap<&'a TID, Box<[&'a TID]>>,
    ontology: &'a O,
}

impl<'a, TID, O> ClosureCache<'a, TID, O> {
    pub(crate) fn new(size: usize, ontology: &'a O) -> Self {
        Self {
            inner: FoldHashMap::with_capacity(size),
            ontology,
        }
    }
    pub(crate) fn get_or_add_ancestors(
        &mut self,
        term_id: &'a TID,
    ) -> Result<&[&'a TID], SemperError>
    where
        O: GetAncestorIDs<TermID = TID>,
        TID: Hash + Eq,
    {
        Ok(match self.inner.entry(term_id) {
            Entry::Occupied(e) => e.into_mut(),
            Entry::Vacant(e) => {
                let c: Box<[&'a TID]> = self.ontology.get_ancestor_ids(term_id)?.collect();
                e.insert(c)
            }
        })
    }
}
