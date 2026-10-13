use crate::error::SemperError;
use crate::ontology::traits::GetAncestorIDs;
use foldhash::{HashMap as FoldHashMap, HashMapExt};
use std::collections::hash_map::Entry;
use std::hash::Hash;

#[derive(Clone, Debug)]
pub(crate) struct ClosureCache<'ont, TID, O> {
    inner: FoldHashMap<&'ont TID, Box<[&'ont TID]>>,
    ontology: &'ont O,
}

impl<'ont, TID, O> ClosureCache<'ont, TID, O> {
    pub(crate) fn new(size: usize, ontology: &'ont O) -> Self {
        Self {
            inner: FoldHashMap::with_capacity(size),
            ontology,
        }
    }
    pub(crate) fn get_or_add_ancestors(
        &mut self,
        term_id: &'ont TID,
    ) -> Result<&[&'ont TID], SemperError>
    where
        O: GetAncestorIDs<TermID = TID>,
        TID: Hash + Eq,
    {
        Ok(match self.inner.entry(term_id) {
            Entry::Occupied(e) => e.into_mut(),
            Entry::Vacant(e) => {
                let c: Box<[&'ont TID]> = self.ontology.get_ancestor_ids(term_id)?.collect();
                e.insert(c)
            }
        })
    }
}
