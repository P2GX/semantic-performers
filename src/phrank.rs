use crate::error::SemperError;
use crate::ic::{ConditionalIC, InformationContent};
use crate::ontology::traits::{GetAncestorIDs, TryIntoOntology};
use crate::sim_matrix::SimMatrix;
use crate::traits::{
    ComputeCohortSimilarity, ComputePairSimilarity, ComputeReferenceSimilarity, GetFeatures,
    GetTermID, IdentifyIndividual,
};
use rayon::iter::IndexedParallelIterator;
use rayon::iter::ParallelIterator;
use rayon::iter::{IntoParallelIterator, IntoParallelRefIterator};
use std::collections::{HashMap, HashSet};
use std::fmt::Debug;
use std::hash::Hash;

pub struct Phrank<O, TermID> {
    ontology: O,
    ic: InformationContent<TermID, ConditionalIC>,
}

impl<O, TermID> Phrank<O, TermID> {
    pub fn new(
        ontology: impl TryIntoOntology<O>,
        ic: InformationContent<TermID, ConditionalIC>,
    ) -> Result<Self, SemperError> {
        Ok(Phrank {
            ontology: ontology.try_into()?,
            ic,
        })
    }

    fn single_closure<'i>(
        &'i self,
        term_ids: &'i [&TermID],
    ) -> Result<HashSet<&'i TermID>, SemperError>
    where
        TermID: Eq + Hash,
        O: GetAncestorIDs<TermID = TermID>,
    {
        let mut closure: HashSet<&TermID> = HashSet::new();
        for feature_id in term_ids {
            closure.insert(feature_id);

            for ancestor in self.ontology.get_ancestor_ids(feature_id)? {
                closure.insert(ancestor);
            }
        }

        Ok(closure)
    }

    fn check_duplicate_ids<Indiv: IdentifyIndividual>(
        &self,
        cohort: &[Indiv],
    ) -> Result<(), SemperError> {
        if cohort
            .iter()
            .map(|entity| entity.individual_id())
            .collect::<HashSet<&str>>()
            .len()
            < cohort.len()
        {
            return Err(SemperError::DuplicateIDs);
        }
        Ok(())
    }
}

impl<TermID, O, Feature> ComputePairSimilarity<Feature> for Phrank<O, TermID>
where
    Feature: GetTermID<TermID = TermID>,
    TermID: Debug + Eq + Hash,
    O: GetAncestorIDs<TermID = TermID>,
{
    fn pair_similarity(
        &self,
        features_a: &[Feature],
        features_b: &[Feature],
    ) -> Result<f64, SemperError> {
        let term_ids_a: Vec<&TermID> = features_a.iter().map(|feature| feature.term_id()).collect();
        let term_ids_b: Vec<&TermID> = features_b.iter().map(|feature| feature.term_id()).collect();

        let closure_a: HashSet<&TermID> = self.single_closure(term_ids_a.as_slice())?;
        let closure_b: HashSet<&TermID> = self.single_closure(term_ids_b.as_slice())?;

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

impl<Indiv, O, TermID> ComputeCohortSimilarity<Indiv> for Phrank<O, TermID>
where
    Indiv: IdentifyIndividual + GetFeatures + Sync,
    Indiv::Feature: GetTermID<TermID = TermID>,
    TermID: Hash + Eq + Sync + Debug,
    O: GetAncestorIDs<TermID = TermID> + Sync,
{
    fn cohort_similarity(&self, cohort: &[Indiv]) -> Result<SimMatrix, SemperError> {
        self.check_duplicate_ids(cohort)?;

        let mut matrix = SimMatrix::new(cohort);

        // Each row is a disjoint slice of the matrix storage, so threads write
        // their scores in place. row[0] is the diagonal (left at 0.0);
        // row[1..] lines up with cohort[i + 1..].
        matrix
            .rows_mut()
            .into_par_iter()
            .enumerate()
            .try_for_each(|(i, row)| {
                let features_i = cohort[i].features();
                for (cell, other) in row[1..].iter_mut().zip(&cohort[i + 1..]) {
                    *cell = self.pair_similarity(features_i, other.features())?;
                }
                Ok::<(), SemperError>(())
            })?;

        Ok(matrix)
        let csm = CohortSimilarityComputer::new(self);
        csm.cohort_similarity(cohort)
    }
}

impl<Indiv, O, TermID, Feature> ComputeReferenceSimilarity<Indiv, Feature> for Phrank<O, TermID>
where
    Indiv: IdentifyIndividual + GetFeatures<Feature = Feature> + Sync,
    Feature: GetTermID<TermID = TermID> + Sync,
    TermID: Hash + Eq + Sync + Debug,
    O: GetAncestorIDs<TermID = TermID> + Sync,
{
    fn reference_similarity(
        &self,
        reference: &[Feature],
        cohort: &[Indiv],
    ) -> Result<HashMap<String, f64>, SemperError> {
        self.check_duplicate_ids(cohort)?;

        cohort
            .par_iter()
            .map(|individual| {
                let similarity = self.pair_similarity(reference, individual.features())?;
                Ok((individual.individual_id().to_string(), similarity))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::MockOntology;

    impl GetTermID for String {
        type TermID = String;

        fn term_id(&self) -> &Self::TermID {
            self
        }
    }

    #[test]
    fn test_pair_similarity() {
        let ontology = MockOntology::default();
        let mut ic = InformationContent::new(HashMap::<String, f64>::new());
        ic.set("A", 0.5);
        ic.set("B", 0.5);
        ic.set("C", 0.5);
        ic.set("D", 0.5);
        let phrank = Phrank::new(ontology, ic).unwrap();

        let similarity = phrank
            .pair_similarity(
                vec!["A".to_string(), "B".to_string()].as_slice(),
                vec!["B".to_string(), "C".to_string()].as_slice(),
            )
            .unwrap();

        assert_eq!(similarity, 0.5);
    }
}
