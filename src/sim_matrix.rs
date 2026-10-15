use crate::traits::IdentifyEntity;
use std::collections::HashMap;
use std::hash::Hash;

fn index_ids<ID: Eq + Hash>(ids: impl IntoIterator<Item = ID>) -> HashMap<ID, usize> {
    let mut map = HashMap::new();
    for id in ids {
        let next = map.len();
        map.entry(id).or_insert(next);
    }
    map
}

fn owned_ids<ID: Clone>(
    ids: impl IntoIterator<Item = impl IdentifyEntity<ID>>,
) -> impl Iterator<Item = ID> {
    ids.into_iter().map(|id| id.entity_id().clone())
}

pub(crate) mod sealed {
    use std::collections::HashMap;

    pub trait Storage<ID> {
        fn row_ids(&self) -> &HashMap<ID, usize>;
        fn col_ids(&self) -> &HashMap<ID, usize>;
        fn offset(&self, i: usize, j: usize) -> usize;
        fn data(&self) -> &[f64];
        fn data_mut(&mut self) -> &mut [f64];
    }
}

pub trait SimilarityMatrix<ID: Hash + Eq>: sealed::Storage<ID> {
    fn shape(&self) -> (usize, usize);

    fn set_by_index(&mut self, i: usize, j: usize, value: f64) {
        let k = self.offset(i, j);
        self.data_mut()[k] = value;
    }

    fn insert(&mut self, row: &ID, col: &ID, value: f64) -> Option<()> {
        let (i, j) = (*self.row_ids().get(row)?, *self.col_ids().get(col)?);
        self.set_by_index(i, j, value);
        Some(())
    }

    fn get(&self, row: &ID, col: &ID) -> Option<f64> {
        let (i, j) = (*self.row_ids().get(row)?, *self.col_ids().get(col)?);
        Some(self.data()[self.offset(i, j)])
    }
}

pub struct SimMatrix<ID> {
    ids: HashMap<ID, usize>,
    sim: Vec<f64>,
    n: usize,
}

impl<ID: Clone + Eq + Hash> SimMatrix<ID> {
    pub fn new(ids: impl IntoIterator<Item = impl IdentifyEntity<ID>>) -> Self {
        Self::from_ids(owned_ids(ids))
    }
    pub fn from_ids(ids: impl IntoIterator<Item = ID>) -> Self {
        let ids = index_ids(ids);
        let n = ids.len();
        Self {
            ids,
            sim: vec![0.0; n * (n + 1) / 2],
            n,
        }
    }
}

impl<ID: Clone> SimMatrix<ID> {
    pub fn len(&self) -> usize {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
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

    pub fn into_rect(self) -> RectSimMatrix<ID> {
        let n = self.n;
        let mut sim = vec![0.0; n * n];

        let mut k = 0;
        for i in 0..n {
            for j in i..n {
                let v = self.sim[k];
                sim[i * n + j] = v;
                sim[j * n + i] = v;
                k += 1;
            }
        }
        RectSimMatrix {
            col_ids: self.ids.clone(),
            row_ids: self.ids,
            sim,
            n_rows: n,
            n_cols: n,
        }
    }
}

impl<ID> sealed::Storage<ID> for SimMatrix<ID> {
    fn row_ids(&self) -> &HashMap<ID, usize> {
        &self.ids
    }

    fn col_ids(&self) -> &HashMap<ID, usize> {
        &self.ids
    }

    #[inline]
    fn offset(&self, i: usize, j: usize) -> usize {
        let (i, j) = if i <= j { (i, j) } else { (j, i) };
        i * self.n - i * (i + 1) / 2 + j
    }

    fn data(&self) -> &[f64] {
        &self.sim
    }

    fn data_mut(&mut self) -> &mut [f64] {
        &mut self.sim
    }
}

impl<ID: Eq + Hash> SimilarityMatrix<ID> for SimMatrix<ID> {
    fn shape(&self) -> (usize, usize) {
        (self.n, self.n)
    }
}

/// Rectangular similarity matrix: row IDs on the left, column IDs across the top
/// (e.g. diseases x patients). Every cell is independent.
///
/// The two ID sets are separate, so the same string may appear in both, and
/// `get(col_id, row_id)` returns `None` rather than a wrong value.
pub struct RectSimMatrix<ID> {
    row_ids: HashMap<ID, usize>,
    col_ids: HashMap<ID, usize>,
    sim: Vec<f64>,
    n_rows: usize,
    n_cols: usize,
}

impl<ID: Clone + Hash + Eq> RectSimMatrix<ID> {
    pub fn new(
        rows: impl IntoIterator<Item = impl IdentifyEntity<ID>>,
        cols: impl IntoIterator<Item = impl IdentifyEntity<ID>>,
    ) -> Self {
        Self::from_ids(owned_ids(rows), owned_ids(cols))
    }

    pub fn from_ids(
        rows: impl IntoIterator<Item = ID>,
        cols: impl IntoIterator<Item = ID>,
    ) -> Self {
        let row_ids = index_ids(rows);
        let col_ids = index_ids(cols);
        let (n_rows, n_cols) = (row_ids.len(), col_ids.len());
        Self {
            row_ids,
            col_ids,
            sim: vec![0.0; n_rows * n_cols],
            n_rows,
            n_cols,
        }
    }

    pub fn row(&self, row: &ID) -> Option<impl ExactSizeIterator<Item = f64> + '_> {
        let i = *self.row_ids.get(row)?;
        let start = i * self.n_cols;
        Some(self.sim[start..start + self.n_cols].iter().copied())
    }

    pub fn col(&self, col: &ID) -> Option<impl ExactSizeIterator<Item = f64> + '_> {
        let j = *self.col_ids.get(col)?;
        Some((0..self.n_rows).map(move |i| self.sim[i * self.n_cols + j]))
    }

    pub(crate) fn rows_mut(&mut self) -> Vec<&mut [f64]> {
        if self.n_cols == 0 {
            return (0..self.n_rows).map(|_| <&mut [f64]>::default()).collect();
        }
        self.sim.chunks_mut(self.n_cols).collect()
    }
}

impl<ID> sealed::Storage<ID> for RectSimMatrix<ID> {
    fn row_ids(&self) -> &HashMap<ID, usize> {
        &self.row_ids
    }

    fn col_ids(&self) -> &HashMap<ID, usize> {
        &self.col_ids
    }

    #[inline]
    fn offset(&self, i: usize, j: usize) -> usize {
        i * self.n_cols + j
    }

    fn data(&self) -> &[f64] {
        &self.sim
    }

    fn data_mut(&mut self) -> &mut [f64] {
        &mut self.sim
    }
}

impl<ID: Eq + Hash> SimilarityMatrix<ID> for RectSimMatrix<ID> {
    fn shape(&self) -> (usize, usize) {
        (self.n_rows, self.n_cols)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim_matrix::sealed::Storage;

    impl IdentifyEntity<String> for String {
        fn entity_id(&self) -> &String {
            self
        }
    }

    fn s(x: &str) -> String {
        x.to_string()
    }

    fn collect(it: Option<impl Iterator<Item = f64>>) -> Option<Vec<f64>> {
        it.map(Iterator::collect)
    }

    fn ids<const N: usize>(xs: [&str; N]) -> [String; N] {
        xs.map(String::from)
    }

    #[test]
    fn index_ids_assigns_first_seen_order_and_dedups() {
        let map = index_ids(ids(["b", "a", "b", "c"]));
        assert_eq!(map.len(), 3);
        assert_eq!(map["b"], 0);
        assert_eq!(map["a"], 1);
        assert_eq!(map["c"], 2);
    }

    #[test]
    fn sim_new_is_zeroed_upper_triangle() {
        let m: SimMatrix<String> = SimMatrix::new(ids(["a", "b", "c"]));
        assert_eq!(m.len(), 3);
        assert!(!m.is_empty());
        assert_eq!(m.shape(), (3, 3));
        assert_eq!(m.sim, vec![0.0; 6]);
    }

    #[test]
    fn sim_duplicate_ids_collapse() {
        let m = SimMatrix::new(ids(["a", "b", "a"]));
        assert_eq!(m.len(), 2);
        assert_eq!(m.sim.len(), 3);
    }

    #[test]
    fn sim_empty() {
        let m = SimMatrix::from_ids(Vec::<String>::new());
        assert!(m.is_empty());
        assert_eq!(m.shape(), (0, 0));
        assert!(m.sim.is_empty());
        assert_eq!(m.get(&s("a"), &s("a")), None);
    }

    #[test]
    fn sim_insert_writes_expected_slot() {
        let mut m = SimMatrix::new(ids(["a", "b"]));
        assert_eq!(m.insert(&s("a"), &s("b"), 1.0), Some(()));
        assert_eq!(m.ids.get("a"), Some(&0));
        assert_eq!(m.ids.get("b"), Some(&1));
        assert_eq!(m.sim, vec![0.0, 1.0, 0.0]);
    }

    #[test]
    fn sim_get_is_symmetric() {
        let mut m = SimMatrix::new(ids(["a", "b"]));
        m.insert(&s("a"), &s("b"), 1.0);
        assert_eq!(m.get(&s("a"), &s("b")), Some(1.0));
        assert_eq!(m.get(&s("b"), &s("a")), Some(1.0));
    }

    #[test]
    fn sim_insert_reversed_overwrites_same_cell() {
        let mut m = SimMatrix::new(ids(["a", "b"]));
        m.insert(&s("a"), &s("b"), 1.0);
        m.insert(&s("b"), &s("a"), 2.0);
        assert_eq!(m.get(&s("a"), &s("b")), Some(2.0));
        assert_eq!(m.sim, vec![0.0, 2.0, 0.0]);
    }

    #[test]
    fn sim_unknown_ids_return_none_and_leave_data_untouched() {
        let mut m = SimMatrix::new(ids(["a", "b"]));
        assert_eq!(m.insert(&s("a"), &s("x"), 1.0), None);
        assert_eq!(m.insert(&s("x"), &s("a"), 1.0), None);
        assert_eq!(m.get(&s("x"), &s("a")), None);
        assert_eq!(m.get(&s("a"), &s("x")), None);
        assert_eq!(m.sim, vec![0.0; 3]);
    }

    #[test]
    fn sim_offset_is_a_bijection_onto_storage() {
        for n in 0..8 {
            let m = SimMatrix::from_ids((0..n).map(|i| i.to_string()));
            let mut seen = vec![false; m.sim.len()];
            for i in 0..n {
                for j in i..n {
                    let k = m.offset(i, j);
                    assert_eq!(k, m.offset(j, i), "offset not symmetric at ({i},{j})");
                    assert!(!seen[k], "offset collision at ({i},{j}) for n={n}");
                    seen[k] = true;
                }
            }
            assert!(seen.iter().all(|&s| s), "unused slot for n={n}");
        }
    }

    #[test]
    fn sim_rows_mut_layout() {
        let mut m = SimMatrix::new(ids(["a", "b", "c"]));
        // Row i holds columns j = i..n; encode each cell as 10*i + j.
        for (i, row) in m.rows_mut().into_iter().enumerate() {
            assert_eq!(row.len(), 3 - i);
            for (k, cell) in row.iter_mut().enumerate() {
                *cell = (10 * i + i + k) as f64;
            }
        }
        assert_eq!(m.get(&s("a"), &s("a")), Some(0.0));
        assert_eq!(m.get(&s("a"), &s("c")), Some(2.0));
        assert_eq!(m.get(&s("b"), &s("b")), Some(11.0));
        assert_eq!(m.get(&s("c"), &s("b")), Some(12.0));
        assert_eq!(m.get(&s("c"), &s("c")), Some(22.0));
    }

    #[test]
    fn sim_rows_mut_empty() {
        let mut m = SimMatrix::from_ids(Vec::<String>::new());
        assert!(m.rows_mut().is_empty());
    }

    #[test]
    fn sim_into_rect_mirrors_values() {
        let [a, b, c] = ids(["a", "b", "c"]);

        let all = [a.clone(), b.clone(), c.clone()];
        let mut m = SimMatrix::new(all.clone());
        m.insert(&a, &a, 1.0);
        m.insert(&a, &b, 2.0);
        m.insert(&c, &a, 3.0);
        m.insert(&b, &c, 4.0);

        let r = m.into_rect();
        assert_eq!(r.shape(), (3, 3));
        assert_eq!(r.sim.len(), 9);
        for x in all.iter() {
            for y in all.iter() {
                assert_eq!(r.get(x, y), r.get(y, x), "asymmetric at ({x},{y})");
            }
        }
        assert_eq!(r.get(&a, &a), Some(1.0));
        assert_eq!(r.get(&b, &a), Some(2.0));
        assert_eq!(r.get(&a, &c), Some(3.0));
        assert_eq!(r.get(&c, &b), Some(4.0));
        assert_eq!(r.get(&b, &b), Some(0.0));
        assert_eq!(collect(r.col(&a)), Some(vec![1.0, 2.0, 3.0]));
    }

    #[test]
    fn rect_new_shape_and_storage() {
        let m = RectSimMatrix::new(ids(["d1", "d2"]), ids(["p1", "p2", "p3"]));
        assert_eq!(m.shape(), (2, 3));
        assert_eq!(m.sim, vec![0.0; 6]);
    }

    #[test]
    fn rect_insert_get_row_major() {
        let mut m = RectSimMatrix::new(ids(["d1", "d2"]), ids(["p1", "p2", "p3"]));
        assert_eq!(m.insert(&s("d2"), &s("p1"), 5.0), Some(()));
        assert_eq!(m.insert(&s("d1"), &s("p3"), 7.0), Some(()));
        assert_eq!(m.get(&s("d2"), &s("p1")), Some(5.0));
        assert_eq!(m.get(&s("d1"), &s("p3")), Some(7.0));
        assert_eq!(m.sim, vec![0.0, 0.0, 7.0, 5.0, 0.0, 0.0]);
    }

    #[test]
    fn rect_is_not_symmetric() {
        let mut m = RectSimMatrix::new(ids(["d"]), ids(["p"]));
        m.insert(&s("d"), &s("p"), 1.0);

        assert_eq!(m.get(&s("p"), &s("d")), None);
        assert_eq!(m.insert(&s("p"), &s("d"), 2.0), None);
        assert_eq!(m.get(&s("d"), &s("p")), Some(1.0));
    }

    #[test]
    fn rect_same_id_in_rows_and_cols_are_independent() {
        let mut m = RectSimMatrix::new(ids(["x", "y"]), ids(["y", "x"]));
        m.insert(&s("x"), &s("y"), 1.0);
        m.insert(&s("y"), &s("x"), 2.0);
        assert_eq!(m.get(&s("x"), &s("y")), Some(1.0));
        assert_eq!(m.get(&s("y"), &s("x")), Some(2.0));
        assert_eq!(m.get(&s("x"), &s("x")), Some(0.0));
        assert_eq!(m.get(&s("y"), &s("y")), Some(0.0));
    }

    #[test]
    fn rect_unknown_ids() {
        let mut m = RectSimMatrix::new(ids(["d"]), ids(["p"]));
        assert_eq!(m.insert(&s("d"), &s("q"), 1.0), None);
        assert_eq!(m.get(&s("e"), &s("p")), None);
        assert_eq!(m.sim, vec![0.0]);
    }

    #[test]
    fn rect_row_yields_values_in_col_order() {
        let mut m = RectSimMatrix::new(ids(["d1", "d2"]), ids(["p1", "p2"]));
        m.insert(&s("d2"), &s("p1"), 3.0);
        m.insert(&s("d2"), &s("p2"), 4.0);
        assert_eq!(collect(m.row(&s("d1"))), Some(vec![0.0, 0.0]));
        assert_eq!(collect(m.row(&s("d2"))), Some(vec![3.0, 4.0]));
        assert_eq!(m.row(&s("d2")).map(|it| it.len()), Some(2));
    }

    #[test]
    fn rect_rows_mut_layout() {
        let mut m = RectSimMatrix::new(ids(["d1", "d2"]), ids(["p1", "p2", "p3"]));
        let rows = m.rows_mut();
        assert_eq!(rows.len(), 2);
        for (i, row) in rows.into_iter().enumerate() {
            assert_eq!(row.len(), 3);
            for (j, cell) in row.iter_mut().enumerate() {
                *cell = (10 * i + j) as f64;
            }
        }
        assert_eq!(m.get(&s("d1"), &s("p1")), Some(0.0));
        assert_eq!(m.get(&s("d1"), &s("p3")), Some(2.0));
        assert_eq!(m.get(&s("d2"), &s("p2")), Some(11.0));
        assert_eq!(m.get(&s("d2"), &s("p3")), Some(12.0));
    }

    #[test]
    fn rect_rows_mut_with_zero_cols_yields_one_empty_row_per_row() {
        let mut m = RectSimMatrix::from_ids(ids(["d1", "d2", "d3"]), Vec::<String>::new());
        assert_eq!(m.shape(), (3, 0));
        let rows = m.rows_mut();
        assert_eq!(rows.len(), 3);
        assert!(rows.iter().all(|r| r.is_empty()));
        assert_eq!(collect(m.row(&s("d1"))), Some(vec![]));
    }

    #[test]
    fn rect_rows_mut_with_zero_rows() {
        let mut m = RectSimMatrix::from_ids(Vec::<String>::new(), ids(["p"]));
        assert_eq!(m.shape(), (0, 1));
        assert!(m.rows_mut().is_empty());
    }
}
