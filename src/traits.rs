use crate::error::SemperError;
use crate::sim_matrix::SimMatrix;
use std::borrow::Cow;
use std::collections::HashMap;

pub trait GetAncestorIDs {
    type Term: GetTermID;
    fn get_ancestor_ids(&self, id: &Self::Term) -> Result<Vec<Self::Term>, SemperError>;
}

pub trait ComputePairSimilarity<Term> {
    fn pair_similarity(&self, terms_a: &[Term], terms_b: &[Term]) -> Result<f64, SemperError>;
}

pub trait ComputeCohortSimilarity<Indiv> {
    fn similarity(&self, cohort: &[Indiv]) -> Result<SimMatrix, SemperError>;
}

pub trait ComputeReferenceSimilarity<Indiv> {
    fn similarity(
        &self,
        reference: &Indiv,
        cohort: &[Indiv],
    ) -> Result<HashMap<String, f64>, SemperError>;
}

pub trait IdentifyIndividual {
    fn individual_id(&self) -> &str;
}

impl<T: IdentifyIndividual + ?Sized> IdentifyIndividual for &T {
    fn individual_id(&self) -> &str {
        (**self).individual_id()
    }
}

pub trait GetTerms {
    type Term: GetTermID;
    fn terms(&self) -> &[Self::Term];
}

pub trait GetTermID {
    fn term_id(&self) -> &str;
}

impl<Term: GetTermID + Clone> GetTermID for Cow<'_, Term> {
    fn term_id(&self) -> &str {
        (**self).term_id()
    }
}
impl<T: GetTermID + ?Sized> GetTermID for &T {
    fn term_id(&self) -> &str {
        (**self).term_id()
    }
}

pub trait GetExclusion {
    fn is_exclusion(&self) -> bool;
}
