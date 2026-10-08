use crate::error::SemperError;
use crate::ontology::traits::{GetAncestorIDs, TryIntoOntology};
use crate::sim_matrix::SimMatrix;
use crate::traits::{
    ComputeCohortSimilarity, ComputePairSimilarity, ComputeReferenceSimilarity, GetTermIDs,
    IdentifyIndividual,
};
use itertools::Itertools;
use rayon::iter::IndexedParallelIterator;
use rayon::iter::IntoParallelRefIterator;
use rayon::iter::ParallelIterator;
use std::collections::{HashMap, HashSet};
use std::fmt::Debug;
use std::hash::Hash;

pub struct Phrank<O, TermID> {
    ic: HashMap<TermID, f64>,
    ontology: O,
}

impl<O, TermID> Phrank<O, TermID> {
    pub fn new(
        ic: HashMap<TermID, f64>,
        ontology: impl TryIntoOntology<O>,
    ) -> Result<Self, SemperError> {
        Ok(Phrank {
            ic,
            ontology: ontology.try_into()?,
        })
    }

    fn single_closure<'i, Indiv>(
        &'i self,
        individual: &'i Indiv,
    ) -> Result<HashSet<&'i TermID>, SemperError>
    where
        Indiv: GetTermIDs<TermID = TermID>,
        TermID: Eq + Hash + Clone,
        O: GetAncestorIDs<TermID = TermID>,
    {
        let mut closure: HashSet<&TermID> = HashSet::new();
        for feature_id in individual.terms() {
            closure.insert(feature_id);

            for ancestor in self.ontology.get_ancestor_ids(feature_id)? {
                closure.insert(ancestor);
            }
        }

        Ok(closure)
    }
    fn closures<'i, Indiv>(
        &'i self,
        cohort: &'i [Indiv],
    ) -> Result<Vec<HashSet<&'i TermID>>, SemperError>
    where
        Indiv: GetTermIDs<TermID = TermID>,
        TermID: Eq + Hash + Clone,
        O: GetAncestorIDs<TermID = TermID>,
    {
        let mut closures = Vec::with_capacity(cohort.len());

        for individual in cohort.iter() {
            closures.push(self.single_closure(individual)?);
        }

        Ok(closures)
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

impl<TermID, O> ComputePairSimilarity<&TermID> for Phrank<O, TermID>
where
    TermID: Debug + Eq + Hash,
{
    fn pair_similarity(
        &self,
        terms_a: &[&TermID],
        terms_b: &[&TermID],
    ) -> Result<f64, SemperError> {
        let closure_a: HashSet<&TermID> = terms_a.iter().cloned().collect();
        let closure_b: HashSet<&TermID> = terms_b.iter().cloned().collect();

        closure_a
            .intersection(&closure_b)
            .map(|key| {
                if let Some(&information_content) = self.ic.get(key) {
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
    Indiv: IdentifyIndividual + GetTermIDs<TermID = TermID> + Sync,
    O: GetAncestorIDs<TermID = TermID> + Sync,
    TermID: Hash + Eq + Sync + Clone + Debug,
{
    fn similarity(&self, cohort: &[Indiv]) -> Result<SimMatrix, SemperError> {
        self.check_duplicate_ids(cohort)?;

        let closures = self.closures(cohort)?;

        let entities_with_closures: Vec<(&Indiv, HashSet<&TermID>)> =
            cohort.iter().zip(closures).collect();

        let product: Vec<_> = entities_with_closures
            .iter()
            .array_combinations::<2>()
            .collect();

        let results: Vec<(&str, &str, f64)> = product
            .par_iter()
            .map(
                |&[&(entity_1, ref closure_1), &(entity_2, ref closure_2)]| {
                    let closure_1: Vec<&TermID> = closure_1.iter().map(|c| *c).collect();
                    let closure_2: Vec<&TermID> = closure_2.iter().map(|c| *c).collect();
                    let similarity =
                        self.pair_similarity(closure_1.as_slice(), closure_2.as_slice())?;

                    Ok(vec![
                        (
                            entity_1.individual_id(),
                            entity_2.individual_id(),
                            similarity,
                        ),
                        (
                            entity_2.individual_id(),
                            entity_1.individual_id(),
                            similarity,
                        ),
                    ])
                },
            )
            .collect::<Result<Vec<_>, SemperError>>()?
            .into_iter()
            .flatten()
            .collect();

        let mut matrix = SimMatrix::new(cohort);
        for (row, col, sim) in results {
            matrix.insert(row, col, sim);
        }

        Ok(matrix)
    }
}

impl<'i, Indiv, O, Term> ComputeReferenceSimilarity<Indiv> for Phrank<O, Term>
where
    Indiv: IdentifyIndividual + GetTermIDs<TermID = Term> + Sync + 'i,
    &'i Indiv: IdentifyIndividual + GetTermIDs<TermID = Term>,
    O: GetAncestorIDs<TermID = Term> + Sync,
    Term: Hash + Eq + Copy + Sync + Debug,
{
    fn similarity(
        &self,
        reference: &Indiv,
        cohort: &[Indiv],
    ) -> Result<HashMap<String, f64>, SemperError> {
        self.check_duplicate_ids(cohort)?;

        let cohort_closures = self.closures(cohort)?;

        let reference_closure = self.single_closure(reference)?;
        let reference_closure_ref: Vec<&Term> = reference_closure.iter().map(|t| *t).collect();

        cohort
            .par_iter()
            .zip(cohort_closures.par_iter())
            .map(|(indiv, closure)| {
                let closure_indiv: Vec<&Term> = closure.iter().map(|t| *t).collect();
                let similarity = self.pair_similarity(&reference_closure_ref, &closure_indiv)?;
                Ok((indiv.individual_id().to_string(), similarity))
            })
            .collect()
    }
}
