//! Monte Carlo p-values for the one-sided Phenomizer score (OSS-PV).

use crate::entity::Ent;
use crate::errors::IntoPyResult;
use crate::matrix::PySimilarityMatrix;
use crate::measures::{PyPhenomizer, query_features, unique_entities};
use crate::ontology::{PyOntology, SharedOntology, resolve_pool};
use numpy::PyArray1;
use ontolius::TermId;
use ontolius::ontology::OntologyTerms;
use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use semper::phenomizer::Phenomizer;
use semper::phenomizer::p_values::{NullModelConfig, PhenomizerPValues};
use std::collections::HashMap;
use std::sync::Arc;

/// Everything the null model borrows from.
struct Owner {
    phenomizer: Arc<Phenomizer<SharedOntology>>,
    ontology: SharedOntology,
    diseases: Vec<Ent>,
    pool: Option<Vec<TermId>>,
}

type Model<'a> = PhenomizerPValues<'a, SharedOntology, String>;

self_cell::self_cell!(
    struct ModelCell {
        owner: Owner,
        #[covariant]
        dependent: Model,
    }
);

/// One disease's result for a query, from `PhenomizerPValues.rank()`.
#[pyclass(name = "DiseaseHit", module = "semper", frozen, get_all)]
pub struct PyDiseaseHit {
    /// The disease's entity ID.
    disease: String,
    /// One-sided Phenomizer score `sim(query -> disease)`.
    score: f64,
    p_value: f64,
    /// Benjamini–Hochberg adjusted over all diseases of the model.
    adjusted_p_value: f64,
}

#[pymethods]
impl PyDiseaseHit {
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "DiseaseHit(disease={}, score={}, p_value={}, adjusted_p_value={})",
            pyo3::types::PyString::new(py, &self.disease).repr()?,
            self.score,
            self.p_value,
            self.adjusted_p_value
        ))
    }
}

/// p-values of one-sided Phenomizer scores against a set of diseases, from a
/// null model of random queries built once at construction.
#[pyclass(name = "PhenomizerPValues", module = "semper", frozen)]
pub struct PyPhenomizerPValues {
    cell: ModelCell,
    ontology: Py<PyOntology>,
    disease_index: HashMap<String, usize>,
}

impl PyPhenomizerPValues {
    fn model(&self) -> &Model<'_> {
        self.cell.borrow_dependent()
    }
}

#[pymethods]
impl PyPhenomizerPValues {
    /// Builds the null model: for every disease and every query size up to
    /// `max_query_size`, `samples` random queries drawn from `pool` (default:
    /// every term of the ontology). This is the expensive step.
    #[new]
    #[pyo3(signature = (phenomizer, diseases, *, samples = 100_000, max_query_size = 10, seed = None, pool = None))]
    fn new(
        py: Python<'_>,
        phenomizer: &Bound<'_, PyPhenomizer>,
        diseases: &Bound<'_, PyAny>,
        samples: usize,
        max_query_size: usize,
        seed: Option<u64>,
        pool: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let p = phenomizer.get();
        let ontology_py = p.ontology.clone_ref(py);
        let ontology = ontology_py.get();
        let (diseases, ids) = unique_entities(ontology, diseases, "diseases")?;
        let pool = pool.map(|pool| resolve_pool(ontology, pool)).transpose()?;

        let config = NullModelConfig {
            samples,
            max_query_size,
            seed: seed.unwrap_or(NullModelConfig::default().seed),
        };
        let owner = Owner {
            phenomizer: Arc::clone(&p.inner),
            ontology: ontology.shared.clone(),
            diseases,
            pool,
        };

        let cell = py
            .detach(move || {
                ModelCell::try_new(owner, |o| {
                    let pool: Box<dyn Iterator<Item = &TermId>> = match &o.pool {
                        Some(pool) => Box::new(pool.iter()),
                        None => Box::new(o.ontology.0.iter_term_ids()),
                    };
                    PhenomizerPValues::with_pool(&o.phenomizer, &o.diseases, pool, config)
                })
            })
            .py()?;

        let disease_index = ids.into_iter().enumerate().map(|(i, id)| (id, i)).collect();
        Ok(PyPhenomizerPValues {
            cell,
            ontology: ontology_py,
            disease_index,
        })
    }

    /// Disease IDs in model order (the order they were given in).
    #[getter]
    fn disease_ids(&self) -> Vec<String> {
        self.model().disease_ids().to_vec()
    }

    #[getter]
    fn samples(&self) -> usize {
        self.model().config().samples
    }

    #[getter]
    fn max_query_size(&self) -> usize {
        self.model().config().max_query_size
    }

    #[getter]
    fn seed(&self) -> u64 {
        self.model().config().seed
    }

    fn __len__(&self) -> usize {
        self.disease_index.len()
    }

    fn __repr__(&self) -> String {
        let c = self.model().config();
        format!(
            "PhenomizerPValues(n_diseases={}, samples={}, max_query_size={})",
            self.disease_index.len(),
            c.samples,
            c.max_query_size
        )
    }

    /// Every disease with score, p-value and adjusted p-value for `query` (an
    /// `Entity`, phenopacket message or term IDs), best first: ascending
    /// p-value, ties by descending score.
    fn rank(&self, py: Python<'_>, query: &Bound<'_, PyAny>) -> PyResult<Vec<PyDiseaseHit>> {
        let q = query_features(self.ontology.get(), query, "query")?;
        let hits = py
            .detach(|| {
                self.model().rank(&q).map(|hits| {
                    hits.into_iter()
                        .map(|h| PyDiseaseHit {
                            disease: h.disease.clone(),
                            score: h.score,
                            p_value: h.p_value,
                            adjusted_p_value: h.adjusted_p_value,
                        })
                        .collect::<Vec<_>>()
                })
            })
            .py()?;
        Ok(hits)
    }

    /// One-sided scores of `query` against every disease (model order), and
    /// the number of distinct query terms.
    fn scores<'py>(
        &self,
        py: Python<'py>,
        query: &Bound<'_, PyAny>,
    ) -> PyResult<(Bound<'py, PyArray1<f64>>, usize)> {
        let q = query_features(self.ontology.get(), query, "query")?;
        let (scores, n) = py.detach(|| self.model().scores(&q)).py()?;
        Ok((PyArray1::from_vec(py, scores), n))
    }

    /// p-value of `score` against one disease (by ID) for a query of
    /// `query_size` distinct terms.
    fn p_value(&self, disease: &str, score: f64, query_size: usize) -> PyResult<f64> {
        let d = *self
            .disease_index
            .get(disease)
            .ok_or_else(|| PyKeyError::new_err(disease.to_string()))?;
        if !score.is_finite() {
            return Err(PyValueError::new_err("score must be finite"));
        }
        Ok(self.model().p_value(d, score, query_size))
    }

    /// p-values of every cohort entity (columns) against every disease (rows),
    /// as `(p_values, adjusted_p_values)`. Adjustment is per column.
    fn cross_p_values(
        &self,
        py: Python<'_>,
        cohort: &Bound<'_, PyAny>,
    ) -> PyResult<(PySimilarityMatrix, PySimilarityMatrix)> {
        let (ents, col_ids) = unique_entities(self.ontology.get(), cohort, "cohort")?;
        let m = py.detach(|| self.model().cross_p_values(&ents)).py()?;
        let rows = self.model().disease_ids().to_vec();
        Ok((
            PySimilarityMatrix::from_rect(&m.p_values, rows.clone(), col_ids.clone()),
            PySimilarityMatrix::from_rect(&m.adjusted_p_values, rows, col_ids),
        ))
    }
}
