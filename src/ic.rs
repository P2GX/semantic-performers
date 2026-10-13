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
