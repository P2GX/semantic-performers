use crate::cohort_similarity_computer::CohortSimilarityComputer;
use crate::cross_similarity_computer::CrossSimilarityComputer;
use crate::error::SemperError;
use crate::ic::{ConditionalIC, InformationContent};
use crate::ontology::traits::GetAncestorIDs;
use crate::sim_matrix::{RectSimMatrix, SimMatrix};
use crate::traits::{
    CohortSimilarity, CrossSimilarity, GetFeatures, GetTermID, IdentifyEntity, PairSimilarity,
};

use std::collections::HashSet;
use std::fmt::Debug;
use std::hash::Hash;

pub struct Phrank<O: GetAncestorIDs> {
    ontology: O,
    ic: InformationContent<O::TermID, ConditionalIC>,
}

impl<O: GetAncestorIDs> Phrank<O> {
    pub fn new(
        ontology: O,
        ic: InformationContent<O::TermID, ConditionalIC>,
    ) -> Result<Self, SemperError> {
        Ok(Phrank { ontology, ic })
    }

    fn single_closure<'i>(
        &'i self,
        term_ids: &'i [&O::TermID],
    ) -> Result<HashSet<&'i O::TermID>, SemperError>
    where
        O::TermID: Eq + Hash,
        O: GetAncestorIDs,
    {
        let mut closure: HashSet<&O::TermID> = HashSet::new();
        for feature_id in term_ids {
            closure.insert(feature_id);

            for ancestor in self.ontology.get_ancestor_ids(feature_id)? {
                closure.insert(ancestor);
            }
        }

        Ok(closure)
    }
}

impl<O, Feature> PairSimilarity<Feature> for Phrank<O>
where
    Feature: GetTermID<O::TermID>,
    O::TermID: Debug + Eq + Hash,
    O: GetAncestorIDs,
{
    fn pair_similarity(
        &self,
        features_a: &[Feature],
        features_b: &[Feature],
    ) -> Result<f64, SemperError> {
        let term_ids_a: Vec<&O::TermID> =
            features_a.iter().map(|feature| feature.term_id()).collect();
        let term_ids_b: Vec<&O::TermID> =
            features_b.iter().map(|feature| feature.term_id()).collect();

        let closure_a: HashSet<&O::TermID> = self.single_closure(term_ids_a.as_slice())?;
        let closure_b: HashSet<&O::TermID> = self.single_closure(term_ids_b.as_slice())?;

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

impl<ID, Indiv, O> CohortSimilarity<ID, Indiv> for Phrank<O>
where
    Indiv: IdentifyEntity<ID> + GetFeatures + Sync,
    Indiv::Feature: GetTermID<O::TermID>,
    O::TermID: Hash + Eq + Sync + Debug,
    O: GetAncestorIDs + Sync,
    ID: Clone + Eq + Hash,
{
    fn cohort_similarity(&self, cohort: &[Indiv]) -> Result<SimMatrix<ID>, SemperError> {
        let csm = CohortSimilarityComputer::new(self);
        csm.cohort_similarity(cohort)
    }
}

impl<ID, Indiv, O, Disease, Feature> CrossSimilarity<ID, Disease, Indiv> for Phrank<O>
where
    Indiv: IdentifyEntity<ID> + GetFeatures<Feature = Feature> + Sync,
    Disease: IdentifyEntity<ID> + GetFeatures<Feature = Feature> + Sync,
    Feature: GetTermID<O::TermID> + Sync,
    O::TermID: Hash + Eq + Sync + Debug,
    O: GetAncestorIDs + Sync,
    ID: Clone + Eq + Hash,
{
    fn cross_similarity(
        &self,
        diseases: &[Disease],
        cohort: &[Indiv],
    ) -> Result<RectSimMatrix<ID>, SemperError> {
        let csc: CrossSimilarityComputer<_, Feature> = CrossSimilarityComputer::new(self);
        csc.cross_similarity(diseases, cohort)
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

        let phrank = Phrank::new(ontology, ic).unwrap();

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

        let phrank = Phrank::new(ontology, ic).unwrap();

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

        let phrank = Phrank::new(ontology, ic).unwrap();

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

        let phrank = Phrank::new(ontology, ic).unwrap();
        let closure = phrank.single_closure(terms.as_slice()).unwrap();

        assert_eq!(
            closure,
            HashSet::from_iter(vec![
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

        let phrank = Phrank::new(ontology, ic).unwrap();
        let closure = phrank.single_closure(terms.as_slice()).unwrap();

        assert_eq!(closure, HashSet::from_iter(vec![&"A".to_string()]));
    }
}
