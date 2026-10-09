use crate::error::SemperError;
use crate::sim_matrix::RectSimMatrix;
use crate::traits::{CrossSimilarity, GetFeatures, IdentifyEntity, PairSimilarity};
use rayon::iter::{IndexedParallelIterator, ParallelIterator};
use rayon::iter::{IntoParallelIterator, IntoParallelRefIterator};
use std::marker::PhantomData;

pub(crate) struct CrossSimilarityComputer<'a, SimFn, Feature> {
    sim_fn: &'a SimFn,
    feature: PhantomData<Feature>,
}

impl<'a, SimFn, Feature> CrossSimilarityComputer<'a, SimFn, Feature> {
    pub fn new(sim_fn: &'a SimFn) -> Self {
        Self {
            sim_fn,
            feature: PhantomData,
        }
    }
}

impl<SimFn, Disease, Indiv, Feature> CrossSimilarity<Disease, Indiv>
    for CrossSimilarityComputer<'_, SimFn, Feature>
where
    Disease: IdentifyEntity + GetFeatures<Feature = Feature> + Sync,
    Indiv: IdentifyEntity + GetFeatures<Feature = Feature> + Sync,
    SimFn: PairSimilarity<Feature> + Sync,
    Feature: Sync,
{
    fn cross_similarity(
        &self,
        diseases: &[Disease],
        cohort: &[Indiv],
    ) -> Result<RectSimMatrix, SemperError> {
        let mut matrix = RectSimMatrix::from_ids(
            diseases.iter().map(|d| d.entity_id().to_owned()),
            cohort.iter().map(|r| r.entity_id().to_owned()),
        );

        matrix
            .rows_mut()
            .into_par_iter()
            .zip(diseases.par_iter())
            .try_for_each(|(row, disease)| {
                for (cell, reference) in row.iter_mut().zip(cohort) {
                    *cell = self
                        .sim_fn
                        .pair_similarity(reference.features(), disease.features())?;
                }
                Ok::<_, SemperError>(())
            })?;

        Ok(matrix)
    }
}
