use crate::error::SemperError;
use crate::sim_matrix::SimMatrix;
use crate::traits::{CohortSimilarity, GetFeatures, IdentifyEntity, PairSimilarity};
use rayon::iter::IntoParallelIterator;
use rayon::iter::{IndexedParallelIterator, ParallelIterator};
use std::marker::PhantomData;

pub(crate) struct CohortSimilarityComputer<'a, SimFn, Indiv, Feature> {
    sim_fn: &'a SimFn,
    feature: PhantomData<Feature>,
    indiv: PhantomData<Indiv>,
}

impl<'a, SimFn, Indiv, Feature> CohortSimilarityComputer<'a, SimFn, Indiv, Feature> {
    pub fn new(sim_fn: &'a SimFn) -> Self {
        Self {
            sim_fn,
            feature: Default::default(),
            indiv: Default::default(),
        }
    }
}

impl<'a, SimFn, Indiv, Feature> CohortSimilarity<Indiv>
    for CohortSimilarityComputer<'a, SimFn, Indiv, Feature>
where
    Indiv: IdentifyEntity + GetFeatures<Feature = Feature> + Sync,
    SimFn: PairSimilarity<Feature> + Sync,
{
    fn cohort_similarity(&self, cohort: &[Indiv]) -> Result<SimMatrix, SemperError> {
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
                    *cell = self.sim_fn.pair_similarity(features_i, other.features())?;
                }
                Ok::<(), SemperError>(())
            })?;

        Ok(matrix)
    }
}
