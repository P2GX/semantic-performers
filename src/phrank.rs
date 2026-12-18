//! Phrank: phenotype set similarity after Jagadeesh et al. (2019), *Phrank
//! measures phenotype sets similarity to greatly improve Mendelian diagnostic
//! disease prioritization*, Genet. Med. 21:464–470.
//!
//! ```text
//! Phrank(A, B) = Σ_{φ ∈ anc*(A) ∩ anc*(B)} -log2(|G_φ| / |G_pa(φ)|)
//! ```
//!
//! The conditional IC table comes from
//! [`InformationContent::conditional_ic`](crate::ic::InformationContent::conditional_ic),
//! whose default [`ParentRule::AnyParent`](crate::ic::ParentRule::AnyParent)
//! matches the paper. The paper counts genes: to reproduce its scores, build the
//! IC table from one entity per gene (the union of its diseases' phenotypes) and
//! score a gene as its best-scoring disease.

use crate::error::SemperError;
use crate::ic::{ConditionalIC, InformationContent};
use crate::ontology::traits::GetAncestorIDs;
use crate::sim_matrix::{RectSimMatrix, SimMatrix};
use crate::traits::{
    CohortSimilarity, CrossSimilarity, GetFeatures, GetTermID, IdentifyEntity, PairSimilarity,
};
use std::cmp::Ordering;

use foldhash::HashSetExt;

use crate::utils::closed_entity::ClosedEntity;
use crate::utils::closure_cache::ClosureCache;
use crate::utils::cohort_similarity_computer::CohortSimilarityComputer;
use crate::utils::cross_similarity_computer::CrossSimilarityComputer;
use crate::utils::term_numbers::TermNumbers;
use foldhash::HashSet as FoldHashSet;
use std::fmt::Debug;
use std::hash::Hash;
use std::iter::once;

pub struct Phrank<O: GetAncestorIDs> {
    ontology: O,
    ic: InformationContent<O::TermID, ConditionalIC>,
}

impl<O: GetAncestorIDs> Phrank<O> {
    pub fn new(ontology: O, ic: InformationContent<O::TermID, ConditionalIC>) -> Self {
        Phrank { ontology, ic }
    }

    fn single_closure<'a>(
        &'a self,
        term_ids: &[&'a <O as GetAncestorIDs>::TermID],
    ) -> Result<FoldHashSet<&'a O::TermID>, SemperError>
    where
        O::TermID: Eq + Hash,
        O: GetAncestorIDs,
    {
        let mut closure: FoldHashSet<&O::TermID> = FoldHashSet::with_capacity(term_ids.len());
        for feature_id in term_ids {
            closure.insert(feature_id);

            for ancestor in self.ontology.get_ancestor_ids(feature_id)? {
                closure.insert(ancestor);
            }
        }

        Ok(closure)
    }

    fn close<'a, E, ID>(
        &'a self,
        entity: &'a E,
        numbers: &mut TermNumbers<'a, O::TermID>,
        closure_cache: &mut ClosureCache<'a, <O as GetAncestorIDs>::TermID, O>,
    ) -> Result<ClosedEntity<'a, ID>, SemperError>
    where
        E: IdentifyEntity<ID> + GetFeatures,
        E::Feature: GetTermID<O::TermID>,
        <O as GetAncestorIDs>::TermID: Eq + Hash + Clone,
    {
        let features = entity.features();

        // TODO: Add closure Cache here

        let mut closure: Vec<u32> = Vec::with_capacity(features.len() * 8);

        for f in features.iter() {
            let t_id = f.term_id();
            let ancestors = closure_cache.get_or_add_ancestors(t_id)?;
            closure.extend(
                ancestors
                    .iter()
                    .chain(once(&t_id))
                    .map(|tc| numbers.number(tc)),
            );
        }

        closure.sort_unstable();
        closure.dedup();

        Ok(ClosedEntity::new(entity.entity_id(), closure))
    }
}

impl<O, F> PairSimilarity<F> for Phrank<O>
where
    F: GetTermID<O::TermID>,
    O::TermID: Debug + Eq + Hash,
    O: GetAncestorIDs,
{
    fn pair_similarity(&self, features_a: &[F], features_b: &[F]) -> Result<f64, SemperError> {
        let term_ids_a: Vec<&O::TermID> =
            features_a.iter().map(|feature| feature.term_id()).collect();
        let term_ids_b: Vec<&O::TermID> =
            features_b.iter().map(|feature| feature.term_id()).collect();

        let closure_a: FoldHashSet<&O::TermID> = self.single_closure(term_ids_a.as_slice())?;
        let closure_b: FoldHashSet<&O::TermID> = self.single_closure(term_ids_b.as_slice())?;

        closure_a
            .intersection(&closure_b)
            .map(|key| {
                if let Some(information_content) = self.ic.get(*key) {
                    Ok(information_content)
                } else {
                    Err(SemperError::MissingInformationContent(format!("{key:?}")))
                }
            })
            .sum::<Result<f64, _>>()
    }
}

impl<ID, E, O> CohortSimilarity<ID, E> for Phrank<O>
where
    E: IdentifyEntity<ID> + GetFeatures + Sync,
    E::Feature: GetTermID<O::TermID>,
    O::TermID: Hash + Eq + Sync + Debug + Clone,
    O: GetAncestorIDs + Sync,
    ID: Clone + Eq + Hash + Sync,
{
    fn cohort_similarity(&self, cohort: &[E]) -> Result<SimMatrix<ID>, SemperError> {
        let mut numbers = TermNumbers::default();
        let mut closure_cache = ClosureCache::new(cohort.len(), &self.ontology);

        let closed_cohort: Vec<ClosedEntity<ID>> = cohort
            .iter()
            .map(|disease| self.close(disease, &mut numbers, &mut closure_cache))
            .collect::<Result<_, _>>()?;

        let terms = numbers.terms_by_number();
        let overlap = ClosureOverlap {
            ic: terms.iter().map(|term| self.ic.get(*term)).collect(),
            terms,
        };

        let csm = CohortSimilarityComputer::new(&overlap);
        csm.cohort_similarity(closed_cohort.as_slice())
    }
}

impl<ID, E, O, E2, F1, F2> CrossSimilarity<ID, E2, E> for Phrank<O>
where
    E: IdentifyEntity<ID> + GetFeatures<Feature = F1> + Sync,
    E2: IdentifyEntity<ID> + GetFeatures<Feature = F2> + Sync,
    F1: GetTermID<O::TermID> + Sync,
    F2: GetTermID<O::TermID> + Sync,
    O::TermID: Hash + Eq + Sync + Debug + Clone,
    O: GetAncestorIDs + Sync,
    ID: Clone + Eq + Hash + Sync,
{
    fn cross_similarity(
        &self,
        diseases: &[E2],
        cohort: &[E],
    ) -> Result<RectSimMatrix<ID>, SemperError> {
        let mut numbers = TermNumbers::default();

        let mut closure_cache: ClosureCache<'_, O::TermID, _> =
            ClosureCache::new(diseases.len().max(cohort.len()), &self.ontology);
        let closed_diseases: Vec<ClosedEntity<ID>> = diseases
            .iter()
            .map(|d| self.close(d, &mut numbers, &mut closure_cache))
            .collect::<Result<_, _>>()?;

        let closed_cohort: Vec<ClosedEntity<ID>> = cohort
            .iter()
            .map(|e| self.close(e, &mut numbers, &mut closure_cache))
            .collect::<Result<_, _>>()?;

        let terms = numbers.terms_by_number();
        let overlap = ClosureOverlap {
            ic: terms.iter().map(|term| self.ic.get(*term)).collect(),
            terms,
        };

        let csc = CrossSimilarityComputer::new(&overlap);
        csc.cross_similarity(closed_diseases.as_slice(), closed_cohort.as_slice())
    }
}

struct ClosureOverlap<'a, TID> {
    ic: Vec<Option<f64>>,
    terms: Vec<&'a TID>,
}

impl<T: Debug> PairSimilarity<u32> for ClosureOverlap<'_, T> {
    fn pair_similarity(&self, a: &[u32], b: &[u32]) -> Result<f64, SemperError> {
        let (mut i, mut j) = (0, 0);
        let mut sum = 0.0;

        while i < a.len() && j < b.len() {
            match a[i].cmp(&b[j]) {
                Ordering::Less => i += 1,
                Ordering::Greater => j += 1,
                Ordering::Equal => {
                    let term = a[i] as usize;
                    sum += self.ic[term].ok_or_else(|| {
                        SemperError::MissingInformationContent(format!("{:?}", self.terms[term]))
                    })?;
                    i += 1;
                    j += 1;
                }
            }
        }

        Ok(sum)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::MockOntology;
    use std::collections::HashMap;

    #[test]
    fn test_pair_similarity() {
        let ontology = MockOntology::default();
        let mut ic = InformationContent::new(HashMap::<String, f64>::new());
        ic.set("A", 0.0);
        ic.set("B", 0.5);
        ic.set("C", 0.5);

        let phrank = Phrank::new(ontology, ic);

        let similarity = phrank
            .pair_similarity(
                vec!["A".to_string(), "B".to_string()].as_slice(),
                vec!["B".to_string(), "C".to_string()].as_slice(),
            )
            .unwrap();

        assert_eq!(similarity, 0.5);
    }

    #[test]
    fn test_pair_similarity_no_shared() {
        let ontology = MockOntology::default();
        let mut ic = InformationContent::new(HashMap::<String, f64>::new());
        ic.set("A", 0.0);
        ic.set("B", 100.0);
        ic.set("C", 0.5);
        ic.set("D", 0.5);

        let phrank = Phrank::new(ontology, ic);

        let similarity = phrank
            .pair_similarity(
                vec!["A".to_string(), "B".to_string()].as_slice(),
                vec!["C".to_string(), "D".to_string()].as_slice(),
            )
            .unwrap();

        assert_eq!(similarity, 100.0);
    }

    #[test]
    fn test_pair_similarity_error() {
        let ontology = MockOntology::default();
        let mut ic = InformationContent::new(HashMap::<String, f64>::new());
        ic.set("A", 0.0);

        let phrank = Phrank::new(ontology, ic);

        let similarity = phrank.pair_similarity(
            vec!["B".to_string(), "B".to_string()].as_slice(),
            vec!["B".to_string(), "B".to_string()].as_slice(),
        );

        if let Err(SemperError::MissingInformationContent(v)) = similarity {
            assert_eq!(v, "\"B\"");
        }
    }

    #[test]
    fn test_semantic_closure() {
        let term = "I".to_string();
        let terms = vec![&term];
        let ontology = MockOntology::default();
        let ic = InformationContent::new(HashMap::<String, f64>::new());

        let phrank = Phrank::new(ontology, ic);
        let closure = phrank.single_closure(terms.as_slice()).unwrap();

        assert_eq!(
            closure,
            FoldHashSet::from_iter(vec![
                &"I".to_string(),
                &"F".to_string(),
                &"G".to_string(),
                &"C".to_string(),
                &"A".to_string(),
                &"E".to_string(),
                &"B".to_string()
            ])
        );
    }
    #[test]
    fn test_semantic_closure_root() {
        let term = "A".to_string();
        let terms = vec![&term];
        let ontology = MockOntology::default();
        let ic = InformationContent::new(HashMap::<String, f64>::new());

        let phrank = Phrank::new(ontology, ic);
        let closure = phrank.single_closure(terms.as_slice()).unwrap();

        assert_eq!(closure, FoldHashSet::from_iter(vec![&"A".to_string()]));
    }
}

#[cfg(test)]
mod cohort_consistency {
    use super::*;
    use crate::sim_matrix::SimilarityMatrix;
    use crate::test_utils::MockOntology;
    use std::collections::HashMap;

    struct Entity {
        id: String,
        features: Vec<String>,
    }
    impl IdentifyEntity<String> for Entity {
        fn entity_id(&self) -> &String {
            &self.id
        }
    }
    impl GetFeatures for Entity {
        type Feature = String;
        fn features(&self) -> &[String] {
            &self.features
        }
    }

    // Cohort and cross matrices must agree with pair_similarity. Distinct IC per
    // term, so a term picking up another term's IC changes the score.
    #[test]
    fn matrices_match_pair_similarity() {
        let mut ic = InformationContent::new(HashMap::<String, f64>::new());
        for (i, t) in ["A", "B", "C", "E", "F", "G", "I"].iter().enumerate() {
            ic.set(*t, (1 + i * i) as f64);
        }
        let p = Phrank::new(MockOntology::default(), ic);
        let e = |id: &str, f: &[&str]| Entity {
            id: id.into(),
            features: f.iter().map(|s| s.to_string()).collect(),
        };
        let cohort = vec![e("x", &["I"]), e("y", &["F", "G"]), e("z", &["C", "E"])];

        let m = p.cohort_similarity(&cohort).unwrap();
        let r = p.cross_similarity(&cohort, &cohort).unwrap();
        for (i, a) in cohort.iter().enumerate() {
            for (j, b) in cohort.iter().enumerate() {
                let expected = p.pair_similarity(&a.features, &b.features).unwrap();
                // CohortSimilarityComputer leaves the diagonal at 0.0.
                let expected_cohort = if i == j { 0.0 } else { expected };
                assert_eq!(
                    m.get(&a.id, &b.id).unwrap(),
                    expected_cohort,
                    "cohort {} {}",
                    a.id,
                    b.id
                );
                assert_eq!(
                    r.get(&a.id, &b.id).unwrap(),
                    expected,
                    "cross {} {}",
                    a.id,
                    b.id
                );
            }
        }
    }
}
