use crate::error::SemperError;
use crate::sim_matrix::SimMatrix;
use crate::traits::{
    ComputeCohortSimilarity, ComputePairSimilarity, ComputeReferenceSimilarity, GetAncestorIDs,
    GetTermID, GetTerms, IdentifyIndividual,
};
use itertools::Itertools;
use rayon::iter::IntoParallelRefIterator;
use rayon::iter::ParallelIterator;
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::hash::Hash;

pub struct Phrank<'t, O, Term> {
    ic: HashMap<&'t Term, f64>,
    ontology: O,
}

impl<'t, O: GetAncestorIDs<Term = Term>, Term> Phrank<'t, O, Term> {
    pub fn new(ic: HashMap<&'t Term, f64>, ontology: O) -> Self {
        Phrank { ic, ontology }
    }

    fn closures<'i, Indiv>(
        &self,
        cohort: &'i [Indiv],
    ) -> Result<Vec<HashSet<Cow<'i, Term>>>, SemperError>
    where
        Indiv: GetTerms<Term = Term>,
        Term: Eq + Hash + Copy,
    {
        let mut closures = Vec::with_capacity(cohort.len());

        for entity in cohort.iter() {
            let mut closure: HashSet<Cow<Term>> = HashSet::new();
            for feature_id in entity.terms() {
                closure.insert(Cow::Borrowed(feature_id));

                for ancestor in self.ontology.get_ancestor_ids(&feature_id)? {
                    closure.insert(Cow::Owned(ancestor));
                }
            }
            closures.push(closure);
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

impl<'t, Term, O> ComputePairSimilarity<&'t Term> for Phrank<'t, O, Term>
where
    Term: GetTermID + Eq + Hash,
{
    fn pair_similarity(&self, terms_a: &[&Term], terms_b: &[&Term]) -> Result<f64, SemperError> {
        let closure_a: HashSet<&&Term> = terms_a.iter().collect();
        let closure_b: HashSet<&&Term> = terms_b.iter().collect();

        Ok(closure_a
            .intersection(&closure_b)
            .into_iter()
            .map(|key| {
                if let Some(&information_content) = self.ic.get(*key) {
                    Ok(information_content)
                } else {
                    Err(SemperError::MissingInformationContent(
                        key.term_id().to_string(),
                    ))
                }
            })
            .sum::<Result<f64, _>>()?)
    }
}

impl<'t, Indiv, O, Term> ComputeCohortSimilarity<Indiv> for Phrank<'t, O, Term>
where
    Indiv: IdentifyIndividual + GetTerms<Term = Term> + Sync,
    O: GetAncestorIDs<Term = Term> + Sync,
    Term: GetTermID + Hash + Eq + Sync + Copy,
{
    fn similarity(&self, cohort: &[Indiv]) -> Result<SimMatrix, SemperError> {
        self.check_duplicate_ids(cohort)?;

        let closures = self.closures(cohort)?;

        let entities_with_closures: Vec<(&Indiv, HashSet<Cow<Term>>)> =
            cohort.iter().zip(closures.into_iter()).collect();

        let product: Vec<_> = entities_with_closures
            .iter()
            .cartesian_product(entities_with_closures.iter())
            .collect();

        let results: Vec<(&str, &str, f64)> = product
            .par_iter()
            .map(
                |&(&(entity_1, ref closure_1), &(entity_2, ref closure_2))| {
                    let closure_1: Vec<&Term> = closure_1.iter().map(|c| c.as_ref()).collect();
                    let closure_2: Vec<&Term> = closure_2.iter().map(|c| c.as_ref()).collect();
                    let similarity =
                        self.pair_similarity(closure_1.as_slice(), closure_2.as_slice())?;

                    Ok((
                        entity_1.individual_id(),
                        entity_2.individual_id(),
                        similarity,
                    ))
                },
            )
            .collect::<Result<Vec<_>, SemperError>>()?;

        let mut matrix = SimMatrix::new(cohort);
        for (row, col, sim) in results {
            matrix.insert(row, col, sim);
        }

        Ok(matrix)
    }
}

impl<'t, 'i, Indiv, O, Term> ComputeReferenceSimilarity<Indiv> for Phrank<'t, O, Term>
where
    Indiv: IdentifyIndividual + GetTerms<Term = Term> + 'i,
    &'i Indiv: IdentifyIndividual + GetTerms<Term = Term>,
    O: GetAncestorIDs<Term = Term>,
    Term: Hash + Eq + Copy + GetTermID,
{
    fn similarity(
        &self,
        reference: &Indiv,
        cohort: &[Indiv],
    ) -> Result<HashMap<String, f64>, SemperError> {
        self.check_duplicate_ids(cohort)?;

        let cohort_closures = self.closures(cohort)?;
        let reference_closure = self.closures([reference].to_vec().as_slice())?[0];
        let reference_closure_ref: Vec<&Term> =
            reference_closure.iter().map(|t| t.as_ref()).collect();

        let mut similarities: HashMap<String, f64> = HashMap::with_capacity(cohort.len());

        for (indiv, closure) in cohort.iter().zip(&cohort_closures) {
            let closure_indiv: Vec<&Term> = closure.iter().map(AsRef::as_ref).collect();

            let similarity = self.pair_similarity(&reference_closure_ref, &closure_indiv)?;
            similarities.insert(indiv.individual_id().to_string(), similarity);
        }

        Ok(similarities)
    }
}
