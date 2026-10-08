use crate::traits::IdentifyIndividual;
use std::collections::HashMap;

pub struct SimMatrix {
    ids: HashMap<String, usize>,
    sim: Vec<f64>,
    n: usize,
}

impl SimMatrix {
    pub fn new(ids: impl IntoIterator<Item = impl IdentifyIndividual>) -> Self {
        let ids: HashMap<String, usize> = ids
            .into_iter()
            .enumerate()
            .map(|(i, id)| (id.individual_id().to_owned(), i))
            .collect();
        let n = ids.len();
        Self {
            ids,
            sim: vec![0.0; n * (n + 1) / 2],
            n,
        }
    }

    #[inline]
    fn offset(&self, i: usize, j: usize) -> usize {
        let (i, j) = if i <= j { (i, j) } else { (j, i) };
        i * self.n - i * (i + 1) / 2 + j
    }

    pub fn set_by_index(&mut self, i: usize, j: usize, value: f64) {
        let k = self.offset(i, j);
        self.sim[k] = value;
    }

    pub fn insert(&mut self, a: &str, b: &str, value: f64) -> Option<()> {
        let (i, j) = (*self.ids.get(a)?, *self.ids.get(b)?);
        self.set_by_index(i, j, value);
        Some(())
    }

    pub fn get(&self, a: &str, b: &str) -> Option<f64> {
        let (i, j) = (*self.ids.get(a)?, *self.ids.get(b)?);
        Some(self.sim[self.offset(i, j)])
    }

    pub(crate) fn rows_mut(&mut self) -> Vec<&mut [f64]> {
        let n = self.n;
        let mut rows = Vec::with_capacity(n);
        let mut rest = self.sim.as_mut_slice();
        for i in 0..n {
            let (row, tail) = std::mem::take(&mut rest).split_at_mut(n - i);
            rows.push(row);
            rest = tail;
        }
        rows
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    impl IdentifyIndividual for &str {
        fn individual_id(&self) -> &str {
            self
        }
    }

    #[test]
    fn test_insert() {
        let ids = ["a", "b"];
        let mut matrix = SimMatrix::new(ids);

        assert_eq!(matrix.insert(ids[0], ids[1], 1.0), Some(()));

        assert_eq!(matrix.ids.get("a"), Some(&0));
        assert_eq!(matrix.ids.get("b"), Some(&1));
        assert_eq!(matrix.sim, vec![0.0, 1.0, 0.0]);
    }

    #[test]
    fn test_get() {
        let mut matrix = SimMatrix::new(["a", "b"]);
        matrix.insert("a", "b", 1.0);
        assert_eq!(matrix.get("a", "b"), Some(1.0));
    }

    #[test]
    fn test_commutative_key() {
        let mut matrix = SimMatrix::new(["a", "b"]);
        matrix.insert("a", "b", 1.0);
        assert_eq!(matrix.get("b", "a"), Some(1.0));
    }

    #[test]
    fn test_rows_mut_layout() {
        let mut matrix = SimMatrix::new(["a", "b", "c"]);
        for (i, row) in matrix.rows_mut().into_iter().enumerate() {
            assert_eq!(row.len(), 3 - i);
            for (k, cell) in row.iter_mut().enumerate() {
                *cell = (10 * i + i + k) as f64;
            }
        }
        assert_eq!(matrix.get("a", "a"), Some(0.0));
        assert_eq!(matrix.get("a", "c"), Some(2.0));
        assert_eq!(matrix.get("c", "b"), Some(12.0));
        assert_eq!(matrix.get("c", "c"), Some(22.0));
    }
}
