use crate::error::SemperError;
use crate::sim_matrix::{RectSimMatrix, SimMatrix};

pub trait PairSimilarity<F> {
    fn pair_similarity(&self, features_a: &[F], features_b: &[F]) -> Result<f64, SemperError>;
}

pub trait CohortSimilarity<ID, E> {
    fn cohort_similarity(&self, cohort: &[E]) -> Result<SimMatrix<ID>, SemperError>;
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

pub trait GetTermID<TID> {
    fn term_id(&self) -> &TID;
}

impl<TID: GetTermID<TID>> GetTermID<TID> for &TID {
    fn term_id(&self) -> &TID {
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
