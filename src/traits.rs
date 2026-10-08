use crate::error::SemperError;
use crate::sim_matrix::SimMatrix;
use std::collections::HashMap;

pub trait ComputePairSimilarity<Feature> {
    fn pair_similarity(
        &self,
        features_a: &[Feature],
        features_b: &[Feature],
    ) -> Result<f64, SemperError>;
}

pub trait ComputeCohortSimilarity<Indiv> {
    fn cohort_similarity(&self, cohort: &[Indiv]) -> Result<SimMatrix, SemperError>;
}

pub trait ComputeReferenceSimilarity<Indiv, Feature> {
    fn reference_similarity(
        &self,
        reference: &[Feature],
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

pub trait GetFeatures {
    type Feature: GetTermID;
    fn features(&self) -> &[Self::Feature];
}

pub trait GetTermID {
    type TermID: ?Sized;

    fn term_id(&self) -> &Self::TermID;
}

impl<T: GetTermID + ?Sized> GetTermID for &T {
    type TermID = T::TermID;

    fn term_id(&self) -> &T::TermID {
        (**self).term_id()
    }
}

impl<T: GetFeatures + ?Sized> GetFeatures for &T {
    type Feature = T::Feature;
    fn features(&self) -> &[Self::Feature] {
        (**self).features()
    }
}

pub trait IsExcluded {
    fn is_excluded(&self) -> bool;
}
