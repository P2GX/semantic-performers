use crate::error::SemperError;
use crate::sim_matrix::{RectSimMatrix, SimMatrix};

pub trait PairSimilarity<Feature> {
    fn pair_similarity(
        &self,
        features_a: &[Feature],
        features_b: &[Feature],
    ) -> Result<f64, SemperError>;
}

pub trait CohortSimilarity<ID, Indiv> {
    fn cohort_similarity(&self, cohort: &[Indiv]) -> Result<SimMatrix<ID>, SemperError>;
}

pub trait CrossSimilarity<ID, Row, Col> {
    fn cross_similarity(
        &self,
        rows: &[Row],
        cols: &[Col],
    ) -> Result<RectSimMatrix<ID>, SemperError>;
}

pub trait IdentifyEntity<ID: ?Sized> {
    fn entity_id(&self) -> &ID;
}

impl<ID, T: IdentifyEntity<ID> + ?Sized> IdentifyEntity<ID> for &T {
    fn entity_id(&self) -> &ID {
        (**self).entity_id()
    }
}

pub trait GetTermIDs {
    type TermID;
    fn terms(&self) -> &[Self::TermID];
}

pub trait GetFeatures {
    type Feature;
    fn features(&self) -> &[Self::Feature];
}

pub trait GetTermID<TermID> {
    fn term_id(&self) -> &TermID;
}

impl<T: GetTermID<T>> GetTermID<T> for &T {
    fn term_id(&self) -> &T {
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
