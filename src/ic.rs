use crate::error::SemperError;
use crate::ontology::traits::{GetAncestorIDs, GetDirectAncestorIDs};
use crate::traits::{GetFeatures, GetTermID, IdentifyEntity};
use crate::utils::closure_cache::ClosureCache;
use foldhash::HashMap as FoldHashMap;
use foldhash::HashSet as FoldHashSet;
use std::fmt::Debug;
use std::hash::Hash;
use std::iter::once;
use std::marker::PhantomData;

pub struct MarginalIC; // -log2(|G_φ| / |G|) - Resnik, Lin, Jiang–Conrath, ...
pub struct ConditionalIC; // -log2(|G_φ| / |G_pa(φ)|) - Phrank

#[derive(Clone, Debug)]
pub struct InformationContent<TID, Kind> {
    inner: FoldHashMap<TID, f64>,
    _kind: PhantomData<Kind>,
}

impl<TID, Kind> InformationContent<TID, Kind>
where
    TID: Eq + Hash,
{
    pub fn new(ic: impl IntoIterator<Item = (TID, f64)>) -> Self {
        Self {
            inner: FoldHashMap::from_iter(ic),
            _kind: Default::default(),
        }
    }

    pub fn get(&self, term_id: &TID) -> Option<f64> {
        self.inner.get(term_id).copied()
    }

    pub fn set(&mut self, key: impl Into<TID>, value: f64) {
        self.inner.insert(key.into(), value);
    }

    pub fn marginal_ic<ID, E, F, O>(
        entities: &[E],
        ontology: &O,
    ) -> Result<InformationContent<TID, MarginalIC>, SemperError>
    where
        ID: Hash + Eq,
        E: GetFeatures<Feature = F> + IdentifyEntity<ID>,
        F: GetTermID<O::TermID>,
        O: GetAncestorIDs<TermID = TID>,
        O::TermID: Hash + Eq + Clone,
    {
        let n_entities = entities.len() as f64;

        let mut seen: FoldHashSet<(&TID, &ID)> = FoldHashSet::default();
        let mut counts: FoldHashMap<&TID, usize> = FoldHashMap::default();

        let mut closure_cache: ClosureCache<TID, O> = ClosureCache::new(entities.len(), ontology);

        for entity in entities {
            for feature in entity.features() {
                let term_id = feature.term_id();

                let closure = closure_cache
                    .get_or_add_ancestors(term_id)?
                    .iter()
                    .chain(once(&term_id));

                for &term_id in closure {
                    if seen.insert((term_id, entity.entity_id())) {
                        *counts.entry(term_id).or_default() += 1;
                    }
                }
            }
        }

        let ic: FoldHashMap<TID, f64> = counts
            .into_iter()
            .map(|(term, count)| (term.clone(), -((count as f64) / n_entities).log2()))
            .collect();

        Ok(InformationContent::new(ic))
    }

    pub fn conditional_ic<ID, E, F, O>(
        entities: &[E],
        ontology: &O,
    ) -> Result<InformationContent<TID, ConditionalIC>, SemperError>
    where
        ID: Hash + Eq,
        TID: Hash + Eq + Clone + Debug,
        E: GetFeatures<Feature = F> + IdentifyEntity<ID>,
        F: GetTermID<TID>,
        O: GetAncestorIDs<TermID = TID> + GetDirectAncestorIDs<TermID = TID>,
    {
        let n_entities = entities.len() as f64;

        let mut annotated: FoldHashMap<&TID, FoldHashSet<&ID>> = FoldHashMap::default();
        let mut closure_cache: ClosureCache<TID, O> = ClosureCache::new(entities.len(), ontology);

        for entity in entities {
            for feature in entity.features() {
                let term_id = feature.term_id();

                let closure = closure_cache
                    .get_or_add_ancestors(term_id)?
                    .iter()
                    .chain(once(&term_id));

                for term_id in closure {
                    annotated
                        .entry(term_id)
                        .or_default()
                        .insert(entity.entity_id());
                }
            }
        }

        let mut ic = Vec::with_capacity(annotated.len());

        for (&term_id, entity_ids) in &annotated {
            let direct_ancestors: Vec<_> = ontology.get_direct_ancestor_ids(term_id)?.collect();

            let denom = if direct_ancestors.is_empty() {
                n_entities
            } else {
                let mut annotated_entities: Vec<&FoldHashSet<&ID>> = direct_ancestors
                    .iter()
                    .map(|p| {
                        annotated.get(p).ok_or_else(|| {
                            SemperError::MissingInformationContent(format!("{:?}", p))
                        })
                    })
                    .collect::<Result<Vec<&FoldHashSet<&ID>>, SemperError>>()?;

                if annotated_entities.len() == 1 {
                    annotated_entities[0].len() as f64
                } else {
                    annotated_entities.sort_unstable_by_key(|s| s.len());
                    let (smallest, rest) = annotated_entities.split_first().unwrap();
                    smallest
                        .iter()
                        .filter(|id| rest.iter().all(|s| s.contains(*id)))
                        .count() as f64
                }
            };

            let p = entity_ids.len() as f64 / denom;
            ic.push((term_id.clone(), -p.log2()));
        }

        Ok(InformationContent::new(ic))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::entity::Entity;
    use crate::test_utils::MockOntology;

    fn entity(id: &str, features: &[&str]) -> Entity<String, String> {
        let features: Vec<String> = features.iter().map(|s| s.to_string()).collect();
        Entity::new(id, features)
    }

    fn entities() -> Vec<Entity<String, String>> {
        vec![
            entity("e1", &["H"]),
            entity("e2", &["I"]),
            entity("e3", &["L"]),
            entity("e4", &["D", "E"]),
        ]
    }

    fn assert_ic<K>(ic: &InformationContent<String, K>, term: &str, expected: f64) {
        let actual = ic
            .get(&term.to_string())
            .unwrap_or_else(|| panic!("no IC for {term}"));
        assert!(
            (actual - expected).abs() < 1e-12,
            "IC({term}) = {actual}, expected {expected}"
        );
    }

    fn marginal() -> InformationContent<String, MarginalIC> {
        InformationContent::<String, MarginalIC>::marginal_ic::<String, _, _, _>(
            &entities(),
            &MockOntology::default(),
        )
        .unwrap()
    }

    fn conditional() -> InformationContent<String, ConditionalIC> {
        InformationContent::<String, ConditionalIC>::conditional_ic::<String, _, _, _>(
            &entities(),
            &MockOntology::default(),
        )
        .unwrap()
    }

    #[test]
    fn marginal_ic_counts_each_entity_once_per_term() {
        let ic = marginal();
        // A, B: e1, e2, e4 -> 3/4 (would be 4/4 = 0 if e4 were double-counted)
        assert_ic(&ic, "A", (4.0f64 / 3.0).log2());
        assert_ic(&ic, "B", (4.0f64 / 3.0).log2());
        assert_ic(&ic, "D", 1.0); // e1, e4 -> 2/4
        assert_ic(&ic, "H", 2.0); // e1 -> 1/4
        assert_ic(&ic, "K", 2.0); // second component, e3 -> 1/4
        assert_ic(&ic, "L", 2.0);
    }

    #[test]
    fn marginal_ic_skips_unannotated_terms() {
        let ic = marginal();
        assert!(ic.get(&"J".to_string()).is_none()); // descendant of H only
        assert!(ic.get(&"M".to_string()).is_none()); // isolated
    }

    #[test]
    fn conditional_ic_roots_use_corpus_size() {
        let ic = conditional();
        assert_ic(&ic, "A", (4.0f64 / 3.0).log2()); // 3/4
        assert_ic(&ic, "K", 2.0); // 1/4
    }

    #[test]
    fn conditional_ic_single_parent() {
        let ic = conditional();
        assert_ic(&ic, "B", 0.0); // 3 / |A| = 3/3
        assert_ic(&ic, "C", 3.0f64.log2()); // 1 / |A| = 1/3
        assert_ic(&ic, "D", (3.0f64 / 2.0).log2()); // 2 / |B| = 2/3
        assert_ic(&ic, "L", 0.0); // 1 / |K| = 1/1
    }

    #[test]
    fn conditional_ic_multiple_parents_use_intersection() {
        let ic = conditional();
        // H: D={e1,e4} ∩ E={e1,e2,e4} = {e1,e4}; H={e1} -> 1/2
        // (union would give 1/3)
        assert_ic(&ic, "H", 1.0);
        // I: E ∩ F={e2} ∩ G={e2} = {e2}; I={e2} -> 1/1
        assert_ic(&ic, "I", 0.0);
    }
}
