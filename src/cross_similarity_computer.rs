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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ic::InformationContent;
    use crate::phrank::Phrank;
    use crate::test_utils::{CountingSim, Entity, LenSim, MockOntology};
    use std::collections::HashMap;
    use std::sync::atomic::Ordering;

    fn to_rows(matrix: &mut RectSimMatrix) -> Vec<Vec<f64>> {
        matrix
            .rows_mut()
            .into_iter()
            .map(|row| row.to_vec())
            .collect()
    }

    #[test]
    fn test_cross_similarity_shape_rows_are_diseases_cols_are_cohort() {
        let diseases = vec![Entity::new("D1", &["A"]), Entity::new("D2", &["B"])];
        let cohort = vec![
            Entity::new("P1", &["A"]),
            Entity::new("P2", &["B"]),
            Entity::new("P3", &["C"]),
        ];

        let computer = CrossSimilarityComputer::new(&LenSim);
        let mut matrix = computer.cross_similarity(&diseases, &cohort).unwrap();
        let rows = to_rows(&mut matrix);

        assert_eq!(rows.len(), 2);
        assert!(rows.iter().all(|r| r.len() == 3));
    }

    #[test]
    fn test_cross_similarity_cell_placement_and_argument_order() {
        let diseases = vec![Entity::new("D1", &["A"]), Entity::new("D2", &["A", "B"])];
        let cohort = vec![
            Entity::new("P1", &["A"]),
            Entity::new("P2", &["A", "B"]),
            Entity::new("P3", &["A", "B", "C"]),
        ];

        let computer = CrossSimilarityComputer::new(&LenSim);
        let mut matrix = computer.cross_similarity(&diseases, &cohort).unwrap();

        assert_eq!(
            to_rows(&mut matrix),
            vec![vec![11.0, 21.0, 31.0], vec![12.0, 22.0, 32.0]]
        );
    }

    #[test]
    fn test_cross_similarity_row_order_preserved_under_parallelism() {
        let diseases: Vec<Entity> = (0..500)
            .map(|i| Entity {
                id: format!("D{i}"),
                features: vec!["A".to_string(); i % 7],
            })
            .collect();
        let cohort = vec![Entity::new("P1", &[]), Entity::new("P2", &["A"])];

        let computer = CrossSimilarityComputer::new(&LenSim);
        let mut matrix = computer.cross_similarity(&diseases, &cohort).unwrap();
        let rows = to_rows(&mut matrix);

        for (i, row) in rows.iter().enumerate() {
            let d = (i % 7) as f64;
            assert_eq!(row, &vec![d, 10.0 + d], "row {i} out of place");
        }
    }

    #[test]
    fn test_cross_similarity_calls_sim_fn_once_per_cell() {
        let diseases = vec![
            Entity::new("D1", &["A"]),
            Entity::new("D2", &["B"]),
            Entity::new("D3", &["C"]),
        ];
        let cohort = vec![Entity::new("P1", &["A"]), Entity::new("P2", &["B"])];

        let sim = CountingSim::default();
        let computer = CrossSimilarityComputer::new(&sim);
        computer.cross_similarity(&diseases, &cohort).unwrap();

        assert_eq!(sim.calls.load(Ordering::SeqCst), 6);
    }

    #[test]
    fn test_cross_similarity_empty_diseases() {
        let diseases: Vec<Entity> = vec![];
        let cohort = vec![Entity::new("P1", &["A"])];

        let computer = CrossSimilarityComputer::new(&LenSim);
        let mut matrix = computer.cross_similarity(&diseases, &cohort).unwrap();

        assert!(to_rows(&mut matrix).is_empty());
    }

    #[test]
    fn test_cross_similarity_empty_cohort() {
        let diseases = vec![Entity::new("D1", &["A"]), Entity::new("D2", &["B"])];
        let cohort: Vec<Entity> = vec![];

        let computer = CrossSimilarityComputer::new(&LenSim);
        let mut matrix = computer.cross_similarity(&diseases, &cohort).unwrap();

        assert!(to_rows(&mut matrix).iter().all(|r| r.is_empty()));
    }

    #[test]
    fn test_cross_similarity_entities_without_features() {
        let diseases = vec![Entity::new("D1", &[])];
        let cohort = vec![Entity::new("P1", &[])];

        let computer = CrossSimilarityComputer::new(&LenSim);
        let mut matrix = computer.cross_similarity(&diseases, &cohort).unwrap();

        assert_eq!(to_rows(&mut matrix), vec![vec![0.0]]);
    }

    fn phrank() -> Phrank<MockOntology> {
        let ontology = MockOntology::default();
        let mut ic = InformationContent::new(HashMap::<String, f64>::new());
        ic.set("A", 0.0);
        ic.set("B", 100.0);
        ic.set("C", 0.5);
        ic.set("D", 0.5);
        Phrank::new(ontology, ic).unwrap()
    }

    #[test]
    fn test_cross_similarity_matches_phrank_pair_similarity() {
        let phrank = phrank();
        let diseases = vec![
            Entity::new("D1", &["A", "B"]),
            Entity::new("D2", &["C", "D"]),
        ];
        let cohort = vec![
            Entity::new("P1", &["C", "D"]),
            Entity::new("P2", &["A", "B"]),
        ];

        let computer = CrossSimilarityComputer::new(&phrank);
        let mut matrix = computer.cross_similarity(&diseases, &cohort).unwrap();
        let rows = to_rows(&mut matrix);

        for (i, disease) in diseases.iter().enumerate() {
            for (j, reference) in cohort.iter().enumerate() {
                let expected = phrank
                    .pair_similarity(reference.features(), disease.features())
                    .unwrap();
                assert_eq!(rows[i][j], expected, "mismatch at ({i}, {j})");
            }
        }

        assert_eq!(rows[0][0], 100.0);
    }
}
