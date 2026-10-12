use crate::error::SemperError;
use crate::sim_matrix::SimMatrix;
use crate::traits::{CohortSimilarity, GetFeatures, IdentifyEntity, PairSimilarity};
use rayon::iter::IntoParallelIterator;
use rayon::iter::{IndexedParallelIterator, ParallelIterator};
use std::hash::Hash;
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

impl<'a, ID, SimFn, Indiv, Feature> CohortSimilarity<ID, Indiv>
    for CohortSimilarityComputer<'a, SimFn, Indiv, Feature>
where
    Indiv: IdentifyEntity<ID> + GetFeatures<Feature = Feature> + Sync,
    SimFn: PairSimilarity<Feature> + Sync,
    ID: Clone + Eq + Hash,
{
    fn cohort_similarity(&self, cohort: &[Indiv]) -> Result<SimMatrix<ID>, SemperError> {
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

// Append to the bottom of the file containing `CohortSimilarityComputer`.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::entity::Entity;
    use crate::ic::InformationContent;
    use crate::phrank::Phrank;
    use crate::test_utils::{ConstSim, CountingSim, LenSim, MockOntology};
    use std::collections::HashMap;
    use std::sync::atomic::Ordering;

    fn to_rows<ID: Clone + Eq + Hash>(matrix: &mut SimMatrix<ID>) -> Vec<Vec<f64>> {
        matrix
            .rows_mut()
            .into_iter()
            .map(|row| row.to_vec())
            .collect()
    }

    #[test]
    fn test_cohort_similarity_rows_are_triangular() {
        let cohort: Vec<Entity<String, String>> = (0..4)
            .map(|i| Entity::new(format!("P{i}"), vec!["A".to_string()]))
            .collect();

        let computer = CohortSimilarityComputer::new(&LenSim);
        let mut matrix = computer.cohort_similarity(&cohort).unwrap();
        let lens: Vec<usize> = to_rows(&mut matrix).iter().map(Vec::len).collect();

        assert_eq!(lens, vec![4, 3, 2, 1]);
    }

    #[test]
    fn test_cohort_similarity_diagonal_stays_zero() {
        let cohort: Vec<Entity<String, String>> = (0..4)
            .map(|i| Entity::new(format!("P{i}"), vec!["A".to_string(), "B".to_string()]))
            .collect();

        let computer = CohortSimilarityComputer::new(&ConstSim(7.0));
        let mut matrix = computer.cohort_similarity(&cohort).unwrap();

        for (i, row) in to_rows(&mut matrix).iter().enumerate() {
            assert_eq!(row[0], 0.0, "diagonal of row {i} was written");
            assert!(row[1..].iter().all(|&v| v == 7.0), "row {i} not filled");
        }
    }

    #[test]
    fn test_cohort_similarity_cell_placement_and_argument_order() {
        let cohort: Vec<Entity<String, String>> = (0..3)
            .map(|i| Entity::new(format!("P{i}"), vec!["A".to_string(); i + 1]))
            .collect();

        let computer = CohortSimilarityComputer::new(&LenSim);
        let mut matrix = computer.cohort_similarity(&cohort).unwrap();

        assert_eq!(
            to_rows(&mut matrix),
            vec![vec![0.0, 12.0, 13.0], vec![0.0, 23.0], vec![0.0],]
        );
    }

    #[test]
    fn test_cohort_similarity_row_order_preserved_under_parallelism() {
        let n = 300;
        let cohort: Vec<Entity<String, String>> = (0..n)
            .map(|i| Entity::new(format!("P{i}"), vec!["A".to_string(); i % 7]))
            .collect();

        let computer = CohortSimilarityComputer::new(&LenSim);
        let mut matrix = computer.cohort_similarity(&cohort).unwrap();
        let rows = to_rows(&mut matrix);

        assert_eq!(rows.len(), n);
        for (i, row) in rows.iter().enumerate() {
            assert_eq!(row.len(), n - i);
            assert_eq!(row[0], 0.0);
            for (k, &v) in row[1..].iter().enumerate() {
                let j = i + 1 + k;
                let expected = ((i % 7) * 10 + j % 7) as f64;
                assert_eq!(v, expected, "mismatch at ({i}, {j})");
            }
        }
    }

    #[test]
    fn test_cohort_similarity_calls_sim_fn_once_per_pair() {
        let n = 6;
        let cohort: Vec<Entity<String, String>> = (0..n)
            .map(|i| Entity::new(format!("P{i}"), vec!["A".to_string()]))
            .collect();

        let sim = CountingSim::default();
        let computer = CohortSimilarityComputer::new(&sim);
        computer.cohort_similarity(&cohort).unwrap();

        assert_eq!(sim.calls.load(Ordering::SeqCst), n * (n - 1) / 2);
    }

    #[test]
    fn test_cohort_similarity_empty_cohort() {
        let cohort: Vec<Entity<String, String>> = vec![];

        let sim = CountingSim::default();
        let computer = CohortSimilarityComputer::new(&sim);
        let mut matrix = computer.cohort_similarity(&cohort).unwrap();

        assert!(to_rows(&mut matrix).is_empty());
        assert_eq!(sim.calls.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn test_cohort_similarity_single_individual() {
        let cohort: Vec<Entity<String, String>> = vec![Entity::new("P1", vec!["A".to_string()])];

        let sim = CountingSim::default();
        let computer = CohortSimilarityComputer::new(&sim);
        let mut matrix = computer.cohort_similarity(&cohort).unwrap();

        assert_eq!(to_rows(&mut matrix), vec![vec![0.0]]);
        assert_eq!(sim.calls.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn test_cohort_similarity_two_individuals() {
        let cohort: Vec<Entity<String, String>> = vec![
            Entity::new("P1", vec!["A".to_string()]),
            Entity::new("P2", vec!["A".to_string(), "B".to_string()]),
        ];

        let computer = CohortSimilarityComputer::new(&LenSim);
        let mut matrix = computer.cohort_similarity(&cohort).unwrap();

        assert_eq!(to_rows(&mut matrix), vec![vec![0.0, 12.0], vec![0.0]]);
    }

    #[test]
    fn test_cohort_similarity_entities_without_features() {
        let cohort: Vec<Entity<String, String>> = vec![
            Entity::<String, String>::new("P1", Vec::<String>::new()),
            Entity::new("P2", Vec::<String>::new()),
        ];

        let computer = CohortSimilarityComputer::new(&LenSim);
        let mut matrix = computer.cohort_similarity(&cohort).unwrap();

        assert_eq!(to_rows(&mut matrix), vec![vec![0.0, 0.0], vec![0.0]]);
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
    fn test_cohort_similarity_matches_phrank_pair_similarity() {
        let phrank = phrank();
        let cohort = vec![
            Entity::<String, String>::new("P1", vec!["A".to_string(), "B".to_string()]),
            Entity::new("P2", vec!["C".to_string(), "D".to_string()]),
            Entity::new("P3", vec!["B".to_string(), "E".to_string()]),
        ];

        let computer = CohortSimilarityComputer::new(&phrank);
        let mut matrix = computer.cohort_similarity(&cohort).unwrap();
        let rows = to_rows(&mut matrix);

        for i in 0..cohort.len() {
            assert_eq!(rows[i][0], 0.0);
            for j in (i + 1)..cohort.len() {
                let expected = phrank
                    .pair_similarity(cohort[i].features(), cohort[j].features())
                    .unwrap();
                assert_eq!(rows[i][j - i], expected, "mismatch at ({i}, {j})");
            }
        }

        assert_eq!(rows[0][1], 100.0);
    }
}
