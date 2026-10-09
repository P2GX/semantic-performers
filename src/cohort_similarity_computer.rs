use crate::error::SemperError;
use crate::sim_matrix::SimMatrix;
use crate::traits::{
    ComputeCohortSimilarity, ComputePairSimilarity, GetFeatures, GetTermID, IdentifyIndividual,
};
use rayon::iter::IntoParallelIterator;
use rayon::iter::{IndexedParallelIterator, ParallelIterator};

pub(crate) struct CohortSimilarityComputer<'a, SimFn> {
    sim_fn: &'a SimFn,
}

impl<'a, SimFn> CohortSimilarityComputer<'a, SimFn> {
    pub fn new(sim_fn: &'a SimFn) -> Self {
        Self { sim_fn }
    }
}

impl<'a, Indiv, SimFn> ComputeCohortSimilarity<Indiv> for CohortSimilarityComputer<'a, SimFn>
where
    Indiv: IdentifyIndividual + GetFeatures + Sync,
    SimFn: ComputePairSimilarity<<Indiv as GetFeatures>::Feature> + Sync,
{
    fn cohort_similarity(&self, cohort: &[Indiv]) -> Result<SimMatrix, SemperError> {
        let mut matrix = SimMatrix::new(cohort.len());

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
