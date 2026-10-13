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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::CountingOntology;

    fn sorted(ids: &[&String]) -> Vec<String> {
        let mut v: Vec<String> = ids.iter().map(|s| s.to_string()).collect();
        v.sort();
        v
    }

    fn get(cache: &mut ClosureCache<String, CountingOntology>, id: &'static str) -> Vec<String> {
        let id: &'static String = Box::leak(Box::new(id.to_string()));
        sorted(cache.get_or_add_ancestors(id).unwrap())
    }

    #[test]
    fn returns_transitive_ancestors_excluding_self() {
        let ontology = CountingOntology::default();
        let mut cache = ClosureCache::new(4, &ontology);

        assert_eq!(get(&mut cache, "H"), ["A", "B", "D", "E"]);
        assert_eq!(get(&mut cache, "I"), ["A", "B", "C", "E", "F", "G"]);
        assert_eq!(get(&mut cache, "L"), ["K"]);
    }

    #[test]
    fn roots_and_isolated_terms_have_no_ancestors() {
        let ontology = CountingOntology::default();
        let mut cache = ClosureCache::new(2, &ontology);

        assert!(get(&mut cache, "A").is_empty());
        assert!(get(&mut cache, "M").is_empty());
    }

    #[test]
    fn queries_ontology_once_per_term() {
        let ontology = CountingOntology::default();
        let mut cache = ClosureCache::new(2, &ontology);

        let first = get(&mut cache, "H");
        assert_eq!(ontology.calls.get(), 1);

        let second = get(&mut cache, "H");
        assert_eq!(ontology.calls.get(), 1);
        assert_eq!(first, second);

        get(&mut cache, "I");
        assert_eq!(ontology.calls.get(), 2);
        assert_eq!(get(&mut cache, "H"), first);
        assert_eq!(ontology.calls.get(), 2);
    }
}
