use crate::error::SemperError;
use crate::ic::{ConditionalIC, InformationContent};
use crate::ontology::traits::{GetAncestorIDs, TryIntoOntology};
use crate::sim_matrix::SimMatrix;
use crate::traits::{
    ComputeCohortSimilarity, ComputePairSimilarity, ComputeReferenceSimilarity, GetFeatures,
    GetTermID, GetTermIDs, IdentifyIndividual,
};
use itertools::Itertools;
use rayon::iter::IntoParallelRefIterator;
use rayon::iter::ParallelIterator;
use std::collections::{HashMap, HashSet};
use std::fmt::Debug;
use std::hash::Hash;

pub struct Phrank<O, TermID> {
    ic: InformationContent<TermID, ConditionalIC>,
    ontology: O,
}

impl<O, TermID> Phrank<O, TermID> {
    pub fn new(
        ic: InformationContent<TermID, ConditionalIC>,
        ontology: impl TryIntoOntology<O>,
    ) -> Result<Self, SemperError> {
        Ok(Phrank {
            ic,
            ontology: ontology.try_into()?,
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
    Indiv: IdentifyIndividual + GetTermIDs<TermID = TermID> + GetFeatures + Sync,
    Indiv::Feature: GetTermID<TermID = TermID>,
    O: GetAncestorIDs<TermID = TermID> + Sync,
    TermID: Hash + Eq + Sync + Debug,
{
    fn similarity(&self, cohort: &[Indiv]) -> Result<SimMatrix, SemperError> {
        self.check_duplicate_ids(cohort)?;

        let product: Vec<_> = cohort.iter().array_combinations::<2>().collect();

        let results: Vec<(&str, &str, f64)> = product
            .par_iter()
            .map(|&[individual_a, individual_b]| {
                let similarity =
                    self.pair_similarity(individual_a.features(), individual_b.features())?;
                Ok((
                    individual_a.individual_id(),
                    individual_b.individual_id(),
                    similarity,
                ))
            })
            .collect::<Result<Vec<_>, SemperError>>()?;

        let mut matrix = SimMatrix::new(cohort);
        for (row, col, sim) in results {
            matrix.insert(row, col, sim);
        }

        Ok(matrix)
    }
}

impl<Indiv, O, TermID> ComputeReferenceSimilarity<Indiv> for Phrank<O, TermID>
where
    Indiv: IdentifyIndividual + GetTermIDs<TermID = TermID> + GetFeatures + Sync,
    Indiv::Feature: GetTermID<TermID = TermID>,
    O: GetAncestorIDs<TermID = TermID> + Sync,
    TermID: Hash + Eq + Sync + Debug,
{
    fn reference_similarity(
        &self,
        reference: &Indiv,
        cohort: &[Indiv],
    ) -> Result<HashMap<String, f64>, SemperError> {
        self.check_duplicate_ids(cohort)?;

        cohort
            .par_iter()
            .map(|individual| {
                let similarity =
                    self.pair_similarity(reference.features(), individual.features())?;
                Ok((individual.individual_id().to_string(), similarity))
            })
            .collect()
    }
}
