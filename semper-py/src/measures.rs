//! The similarity measures: Phrank, SetSim (NSetSim, RASetSim) and Phenomizer.

use crate::entity::{Ent, entities_from_py, entity_from_py};
use crate::errors::IntoPyResult;
use crate::ic::{PyConditionalIC, PyDeltaIC, PyMarginalIC};
use crate::matrix::PySimilarityMatrix;
use crate::ontology::{PyOntology, SharedOntology};
use crate::terms::{terms_from_py, type_name};
use ontolius::TermId;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use semper::entity::Feature;
use semper::phenomizer::{Phenomizer, PhenomizerScore};
use semper::phrank::Phrank;
use semper::setsim::{SetSim, SetSimNormalization};
use semper::traits::{
    CohortSimilarity, CrossSimilarity, GetFeatures, IdentifyEntity, PairSimilarity,
};
use std::collections::HashSet;
use std::sync::Arc;

pub(crate) type F = Feature<TermId>;

/// Features of an `Entity`, a phenopacket message, or an iterable of term IDs,
/// mapped to current term IDs.
pub(crate) fn query_features(
    ontology: &PyOntology,
    ob: &Bound<'_, PyAny>,
    what: &str,
) -> PyResult<Vec<F>> {
    let (owner, terms) = match entity_from_py(ob) {
        Ok(e) => (format!("entity '{}'", e.id), e.features),
        Err(_) => match terms_from_py(ob) {
            Ok(t) => (what.to_string(), t),
            Err(_) => {
                return Err(PyTypeError::new_err(format!(
                    "{what}: expected an Entity, a phenopacket message or an iterable of \
                     term IDs, got {}",
                    type_name(ob)
                )));
            }
        },
    };
    Ok(ontology
        .resolve_terms(&terms, &owner, false)?
        .into_iter()
        .map(Feature::new)
        .collect())
}

/// Resolved entities and their IDs. The core matrices are indexed by entity
/// ID, so an ID may appear only once.
pub(crate) fn unique_entities(
    ontology: &PyOntology,
    ob: &Bound<'_, PyAny>,
    what: &str,
) -> PyResult<(Vec<Ent>, Vec<String>)> {
    let ents = ontology.resolve_all(&entities_from_py(ob)?)?;
    let mut seen = HashSet::with_capacity(ents.len());
    let ids: Vec<String> = ents.iter().map(|e| e.entity_id().clone()).collect();
    for id in &ids {
        if !seen.insert(id) {
            return Err(PyValueError::new_err(format!(
                "{what}: entity ID '{id}' appears more than once; IDs label the matrix and must be unique"
            )));
        }
    }
    Ok((ents, ids))
}

fn pair<M>(
    py: Python<'_>,
    m: &Arc<M>,
    ontology: &PyOntology,
    a: &Bound<'_, PyAny>,
    b: &Bound<'_, PyAny>,
) -> PyResult<f64>
where
    M: PairSimilarity<F> + Send + Sync + 'static,
{
    let fa = query_features(ontology, a, "a")?;
    let fb = query_features(ontology, b, "b")?;
    let m = Arc::clone(m);
    py.detach(move || m.pair_similarity(&fa, &fb)).py()
}

fn cohort<M>(
    py: Python<'_>,
    m: &Arc<M>,
    ontology: &PyOntology,
    entities: &Bound<'_, PyAny>,
    diagonal: bool,
) -> PyResult<PySimilarityMatrix>
where
    M: CohortSimilarity<String, Ent> + PairSimilarity<F> + Send + Sync + 'static,
{
    let (ents, ids) = unique_entities(ontology, entities, "entities")?;
    let m = Arc::clone(m);
    let (matrix, diag) = py
        .detach(move || {
            let matrix = m.cohort_similarity(&ents)?;
            let diag = if diagonal {
                ents.iter()
                    .map(|e| m.pair_similarity(e.features(), e.features()))
                    .collect::<Result<Vec<f64>, _>>()?
            } else {
                Vec::new()
            };
            Ok((matrix, diag))
        })
        .py()?;
    let mut out = PySimilarityMatrix::from_square(matrix, ids);
    if diagonal {
        out.set_diagonal(&diag);
    }
    Ok(out)
}

fn cross<M>(
    py: Python<'_>,
    m: &Arc<M>,
    ontology: &PyOntology,
    rows: &Bound<'_, PyAny>,
    cols: &Bound<'_, PyAny>,
) -> PyResult<PySimilarityMatrix>
where
    M: CrossSimilarity<String, Ent, Ent> + Send + Sync + 'static,
{
    let (row_ents, row_ids) = unique_entities(ontology, rows, "rows")?;
    let (col_ents, col_ids) = unique_entities(ontology, cols, "cols")?;
    let m = Arc::clone(m);
    let rect = py
        .detach(move || m.cross_similarity(&row_ents, &col_ents))
        .py()?;
    Ok(PySimilarityMatrix::from_rect(&rect, row_ids, col_ids))
}

/// Phrank (Jagadeesh et al. 2019): the sum of conditional IC over the terms
/// shared by both annotation closures.
#[pyclass(name = "Phrank", module = "semper", frozen)]
pub struct PyPhrank {
    inner: Arc<Phrank<SharedOntology>>,
    ontology: Py<PyOntology>,
}

#[pymethods]
impl PyPhrank {
    #[new]
    fn new(ontology: Bound<'_, PyOntology>, ic: &Bound<'_, PyConditionalIC>) -> Self {
        let inner = Phrank::new(ontology.get().shared.clone(), ic.get().inner.clone());
        PyPhrank {
            inner: Arc::new(inner),
            ontology: ontology.unbind(),
        }
    }

    #[getter]
    fn ontology(&self, py: Python<'_>) -> Py<PyOntology> {
        self.ontology.clone_ref(py)
    }

    /// Score of two entities (or term lists).
    fn pair_similarity(
        &self,
        py: Python<'_>,
        a: &Bound<'_, PyAny>,
        b: &Bound<'_, PyAny>,
    ) -> PyResult<f64> {
        pair(py, &self.inner, self.ontology.get(), a, b)
    }

    /// All pairwise scores of `entities`. The diagonal is `0.0` unless
    /// `diagonal=True`, which fills in each entity's score with itself.
    #[pyo3(signature = (entities, *, diagonal = false))]
    fn cohort_similarity(
        &self,
        py: Python<'_>,
        entities: &Bound<'_, PyAny>,
        diagonal: bool,
    ) -> PyResult<PySimilarityMatrix> {
        cohort(py, &self.inner, self.ontology.get(), entities, diagonal)
    }

    /// Scores of every row entity (e.g. diseases) against every column entity
    /// (e.g. patients).
    fn cross_similarity(
        &self,
        py: Python<'_>,
        rows: &Bound<'_, PyAny>,
        cols: &Bound<'_, PyAny>,
    ) -> PyResult<PySimilarityMatrix> {
        cross(py, &self.inner, self.ontology.get(), rows, cols)
    }

    fn __repr__(&self) -> String {
        "Phrank()".to_string()
    }
}

fn parse_normalization(s: &str) -> PyResult<SetSimNormalization> {
    match s {
        "none" => Ok(SetSimNormalization::None),
        "union" => Ok(SetSimNormalization::Union),
        "reciprocal_average" => Ok(SetSimNormalization::ReciprocalAverage),
        _ => Err(PyValueError::new_err(format!(
            "normalization must be 'none' (SetSim), 'union' (NSetSim) or \
             'reciprocal_average' (RASetSim), got {s:?}"
        ))),
    }
}

fn normalization_name(n: SetSimNormalization) -> &'static str {
    match n {
        SetSimNormalization::None => "none",
        SetSimNormalization::Union => "union",
        SetSimNormalization::ReciprocalAverage => "reciprocal_average",
    }
}

/// SetSim, NSetSim and RASetSim (Coleman et al. 2025): delta IC summed over
/// the shared annotation closure, optionally normalised.
#[pyclass(name = "SetSim", module = "semper", frozen)]
pub struct PySetSim {
    inner: Arc<SetSim<SharedOntology>>,
    ontology: Py<PyOntology>,
}

#[pymethods]
impl PySetSim {
    #[new]
    #[pyo3(signature = (ontology, ic, normalization = "none"))]
    fn new(
        ontology: Bound<'_, PyOntology>,
        ic: &Bound<'_, PyDeltaIC>,
        normalization: &str,
    ) -> PyResult<Self> {
        let norm = parse_normalization(normalization)?;
        let inner =
            SetSim::with_normalization(ontology.get().shared.clone(), ic.get().inner.clone(), norm);
        Ok(PySetSim {
            inner: Arc::new(inner),
            ontology: ontology.unbind(),
        })
    }

    #[getter]
    fn ontology(&self, py: Python<'_>) -> Py<PyOntology> {
        self.ontology.clone_ref(py)
    }

    /// `'none'` (SetSim), `'union'` (NSetSim) or `'reciprocal_average'` (RASetSim).
    #[getter]
    fn normalization(&self) -> &'static str {
        normalization_name(self.inner.normalization())
    }

    /// Score of two entities (or term lists).
    fn pair_similarity(
        &self,
        py: Python<'_>,
        a: &Bound<'_, PyAny>,
        b: &Bound<'_, PyAny>,
    ) -> PyResult<f64> {
        pair(py, &self.inner, self.ontology.get(), a, b)
    }

    /// All pairwise scores of `entities`. The diagonal is `0.0` unless
    /// `diagonal=True`, which fills in each entity's score with itself.
    #[pyo3(signature = (entities, *, diagonal = false))]
    fn cohort_similarity(
        &self,
        py: Python<'_>,
        entities: &Bound<'_, PyAny>,
        diagonal: bool,
    ) -> PyResult<PySimilarityMatrix> {
        cohort(py, &self.inner, self.ontology.get(), entities, diagonal)
    }

    /// Scores of every row entity against every column entity.
    fn cross_similarity(
        &self,
        py: Python<'_>,
        rows: &Bound<'_, PyAny>,
        cols: &Bound<'_, PyAny>,
    ) -> PyResult<PySimilarityMatrix> {
        cross(py, &self.inner, self.ontology.get(), rows, cols)
    }

    fn __repr__(&self) -> String {
        format!("SetSim(normalization={:?})", self.normalization())
    }
}

fn parse_score(s: &str) -> PyResult<PhenomizerScore> {
    match s {
        "one_sided" => Ok(PhenomizerScore::OneSided),
        "symmetric" => Ok(PhenomizerScore::Symmetric),
        _ => Err(PyValueError::new_err(format!(
            "score must be 'one_sided' or 'symmetric', got {s:?}"
        ))),
    }
}

/// Phenomizer (Köhler et al. 2009): for each query term, the IC of the most
/// informative common ancestor with the best-matching disease term, averaged.
#[pyclass(name = "Phenomizer", module = "semper", frozen)]
pub struct PyPhenomizer {
    pub(crate) inner: Arc<Phenomizer<SharedOntology>>,
    pub(crate) ontology: Py<PyOntology>,
}

#[pymethods]
impl PyPhenomizer {
    #[new]
    #[pyo3(signature = (ontology, ic, score = "one_sided"))]
    fn new(
        ontology: Bound<'_, PyOntology>,
        ic: &Bound<'_, PyMarginalIC>,
        score: &str,
    ) -> PyResult<Self> {
        let score = parse_score(score)?;
        let inner =
            Phenomizer::with_score(ontology.get().shared.clone(), ic.get().inner.clone(), score);
        Ok(PyPhenomizer {
            inner: Arc::new(inner),
            ontology: ontology.unbind(),
        })
    }

    #[getter]
    fn ontology(&self, py: Python<'_>) -> Py<PyOntology> {
        self.ontology.clone_ref(py)
    }

    /// `'one_sided'` (Eq. 1, `sim(Q -> D)`) or `'symmetric'` (Eq. 2).
    #[getter]
    fn score(&self) -> &'static str {
        match self.inner.score() {
            PhenomizerScore::OneSided => "one_sided",
            PhenomizerScore::Symmetric => "symmetric",
        }
    }

    /// Score of query `a` against disease `b`; with `score='one_sided'` this is
    /// `sim(a -> b)` and the order matters.
    fn pair_similarity(
        &self,
        py: Python<'_>,
        a: &Bound<'_, PyAny>,
        b: &Bound<'_, PyAny>,
    ) -> PyResult<f64> {
        pair(py, &self.inner, self.ontology.get(), a, b)
    }

    /// All pairwise scores of `entities`, always with the symmetric score (a
    /// cohort matrix is symmetric). The diagonal is `0.0` unless
    /// `diagonal=True`.
    #[pyo3(signature = (entities, *, diagonal = false))]
    fn cohort_similarity(
        &self,
        py: Python<'_>,
        entities: &Bound<'_, PyAny>,
        diagonal: bool,
    ) -> PyResult<PySimilarityMatrix> {
        cohort(py, &self.inner, self.ontology.get(), entities, diagonal)
    }

    /// Scores of every row (disease `D`) against every column (query `Q`, e.g.
    /// a patient). With `score='one_sided'` each cell is `sim(Q -> D)`.
    fn cross_similarity(
        &self,
        py: Python<'_>,
        rows: &Bound<'_, PyAny>,
        cols: &Bound<'_, PyAny>,
    ) -> PyResult<PySimilarityMatrix> {
        cross(py, &self.inner, self.ontology.get(), rows, cols)
    }

    fn __repr__(&self) -> String {
        format!("Phenomizer(score={:?})", self.score())
    }
}
