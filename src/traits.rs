use crate::error::SemperError;
use crate::sim_matrix::SimMatrix;
use std::collections::HashMap;

pub trait ComputePairSimilarity<TermID> {
    fn pair_similarity(&self, terms_a: &[TermID], terms_b: &[TermID]) -> Result<f64, SemperError>;
}

pub trait ComputeCohortSimilarity<Indiv> {
    fn similarity(&self, cohort: &[Indiv]) -> Result<SimMatrix, SemperError>;
}

pub trait ComputeReferenceSimilarity<Indiv> {
    fn reference_similarity(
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

pub trait GetTermIDs {
    type TermID;
    fn terms(&self) -> &[Self::TermID];
}

// TODO: Seems not really need
// pub trait GetTermID {
//     fn term_id(&self) -> &str;
// }

// impl<Term: GetTermID + Clone> GetTermID for Cow<'_, Term> {
//     fn term_id(&self) -> &str {
//         (**self).term_id()
//     }
// }
// impl<T: GetTermID + ?Sized> GetTermID for &T {
//     fn term_id(&self) -> &str {
//         (**self).term_id()
//     }
// }

pub trait IsExcluded {
    fn is_excluded(&self) -> bool;
}
