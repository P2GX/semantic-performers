use crate::error::SemperError;
use crate::sim_matrix::{RectSimMatrix, SimMatrix};

pub trait PairSimilarity<Feature> {
    fn pair_similarity(
        &self,
        features_a: &[Feature],
        features_b: &[Feature],
    ) -> Result<f64, SemperError>;
}

pub trait CohortSimilarity<Indiv> {
    fn cohort_similarity(&self, cohort: &[Indiv]) -> Result<SimMatrix, SemperError>;
}

pub trait CrossSimilarity<Row, Col> {
    fn cross_similarity(&self, rows: &[Row], cols: &[Col]) -> Result<RectSimMatrix, SemperError>;
}

pub trait IdentifyEntity {
    fn entity_id(&self) -> &str;
}

impl<T: IdentifyEntity + ?Sized> IdentifyEntity for &T {
    fn entity_id(&self) -> &str {
        (**self).entity_id()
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
