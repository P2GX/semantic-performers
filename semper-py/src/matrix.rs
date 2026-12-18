//! A labelled, dense similarity (or p-value) matrix.

use numpy::ndarray::Array2;
use numpy::{PyArray1, PyArray2};
use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use semper::sim_matrix::{RectSimMatrix, SimMatrix};
use std::collections::HashMap;

/// Scores between row entities and column entities, labelled by entity ID.
///
/// Index it with IDs, `m["patient1", "OMIM:154700"]`, or convert it with
/// `numpy.asarray(m)` / `m.to_numpy()` / `m.to_pandas()`.
#[pyclass(name = "SimilarityMatrix", module = "semper", frozen)]
pub struct PySimilarityMatrix {
    row_ids: Vec<String>,
    col_ids: Vec<String>,
    row_index: HashMap<String, usize>,
    col_index: HashMap<String, usize>,
    /// Row-major.
    data: Vec<f64>,
}

fn index(ids: &[String]) -> HashMap<String, usize> {
    ids.iter()
        .enumerate()
        .map(|(i, id)| (id.clone(), i))
        .collect()
}

impl PySimilarityMatrix {
    /// Copies a core matrix in the given row and column order. Every ID must be
    /// in the matrix and appear once.
    pub(crate) fn from_rect(
        rect: &RectSimMatrix<String>,
        row_ids: Vec<String>,
        col_ids: Vec<String>,
    ) -> Self {
        let mut data = Vec::with_capacity(row_ids.len() * col_ids.len());
        for id in &row_ids {
            match rect.row(id) {
                Some(row) => data.extend(row),
                None => data.extend(std::iter::repeat_n(f64::NAN, col_ids.len())),
            }
        }
        debug_assert_eq!(data.len(), row_ids.len() * col_ids.len());
        Self {
            row_index: index(&row_ids),
            col_index: index(&col_ids),
            row_ids,
            col_ids,
            data,
        }
    }

    pub(crate) fn from_square(m: SimMatrix<String>, ids: Vec<String>) -> Self {
        Self::from_rect(&m.into_rect(), ids.clone(), ids)
    }

    pub(crate) fn set_diagonal(&mut self, values: &[f64]) {
        let n = self.col_ids.len();
        for (i, v) in values.iter().enumerate() {
            self.data[i * n + i] = *v;
        }
    }

    fn array<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        let a = Array2::from_shape_vec((self.row_ids.len(), self.col_ids.len()), self.data.clone())
            .expect("shape matches data");
        PyArray2::from_owned_array(py, a)
    }

    fn row_of(&self, id: &str) -> PyResult<usize> {
        self.row_index
            .get(id)
            .copied()
            .ok_or_else(|| PyKeyError::new_err(format!("no row {id:?}")))
    }

    fn col_of(&self, id: &str) -> PyResult<usize> {
        self.col_index
            .get(id)
            .copied()
            .ok_or_else(|| PyKeyError::new_err(format!("no column {id:?}")))
    }
}

#[pymethods]
impl PySimilarityMatrix {
    /// `(n_rows, n_cols)`.
    #[getter]
    fn shape(&self) -> (usize, usize) {
        (self.row_ids.len(), self.col_ids.len())
    }

    #[getter]
    fn row_ids(&self) -> Vec<String> {
        self.row_ids.clone()
    }

    #[getter]
    fn col_ids(&self) -> Vec<String> {
        self.col_ids.clone()
    }

    /// A new `float64` NumPy array with the scores.
    fn to_numpy<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.array(py)
    }

    /// A `pandas.DataFrame` indexed by row IDs, with column IDs as columns.
    fn to_pandas<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let pd = py.import("pandas")?;
        let kwargs = pyo3::types::PyDict::new(py);
        kwargs.set_item("index", self.row_ids.clone())?;
        kwargs.set_item("columns", self.col_ids.clone())?;
        pd.getattr("DataFrame")?
            .call((self.array(py),), Some(&kwargs))
    }

    /// The scores of one row entity against every column, as a NumPy array.
    fn row<'py>(&self, py: Python<'py>, id: &str) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let i = self.row_of(id)?;
        let n = self.col_ids.len();
        Ok(PyArray1::from_slice(py, &self.data[i * n..(i + 1) * n]))
    }

    /// The scores of every row against one column entity, as a NumPy array.
    fn col<'py>(&self, py: Python<'py>, id: &str) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let j = self.col_of(id)?;
        let n = self.col_ids.len();
        let v: Vec<f64> = (0..self.row_ids.len())
            .map(|i| self.data[i * n + j])
            .collect();
        Ok(PyArray1::from_vec(py, v))
    }

    /// `m[row_id, col_id]`.
    fn __getitem__(&self, key: (String, String)) -> PyResult<f64> {
        let (i, j) = (self.row_of(&key.0)?, self.col_of(&key.1)?);
        Ok(self.data[i * self.col_ids.len() + j])
    }

    #[pyo3(signature = (dtype = None, copy = None))]
    fn __array__<'py>(
        &self,
        py: Python<'py>,
        dtype: Option<&Bound<'py, PyAny>>,
        copy: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        if copy == Some(false) {
            return Err(PyValueError::new_err(
                "a SimilarityMatrix cannot be viewed as an array without a copy",
            ));
        }
        let a = self.array(py).into_any();
        match dtype {
            Some(dt) => a.call_method1("astype", (dt,)),
            None => Ok(a),
        }
    }

    fn __len__(&self) -> usize {
        self.row_ids.len()
    }

    fn __repr__(&self) -> String {
        format!(
            "SimilarityMatrix(shape=({}, {}))",
            self.row_ids.len(),
            self.col_ids.len()
        )
    }
}
