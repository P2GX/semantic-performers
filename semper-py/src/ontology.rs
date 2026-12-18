//! The ontology: loading, browsing, and checking entities against it.

use crate::entity::{Ent, PyEntity, entities_from_py};
use crate::terms::{term_from_py, terms_from_py};
use flate2::read::GzDecoder;
use ontolius::io::OntologyLoaderBuilder;
use ontolius::ontology::csr::MinimalCsrOntology;
use ontolius::ontology::{MetadataAware, OntologyTerms, TaxonomyWalk};
use ontolius::term::MinimalTerm;
use ontolius::{Identified, TermId};
use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use semper::entity::{Entity, Feature};
use std::io::Read;
use std::path::PathBuf;
use std::sync::Arc;

/// A cheaply clonable, thread-safe handle on a loaded ontology.
///
/// `semper` takes its ontology by value and accepts anything that implements
/// ontolius' [`TaxonomyWalk`]; ontolius provides that for `&T` and `Box<T>`
/// but not for `Arc<T>`, so the handle delegates by hand. Through `semper`'s
/// blanket impls it then provides `GetAncestorIDs` and `GetDirectAncestorIDs`.
#[derive(Clone)]
pub(crate) struct SharedOntology(pub(crate) Arc<MinimalCsrOntology>);

impl TaxonomyWalk for SharedOntology {
    fn iter_parent_ids<'a, I: Identified>(&'a self, query: &I) -> impl Iterator<Item = &'a TermId> {
        self.0.iter_parent_ids(query)
    }

    fn iter_child_ids<'a, I: Identified>(&'a self, query: &I) -> impl Iterator<Item = &'a TermId> {
        self.0.iter_child_ids(query)
    }

    fn iter_ancestor_ids<'a, I: Identified>(
        &'a self,
        query: &I,
    ) -> impl Iterator<Item = &'a TermId> {
        self.0.iter_ancestor_ids(query)
    }

    fn iter_descendant_ids<'a, I: Identified>(
        &'a self,
        query: &I,
    ) -> impl Iterator<Item = &'a TermId> {
        self.0.iter_descendant_ids(query)
    }
}

/// An ontology loaded from an Obographs JSON file, such as `hp.json`.
#[pyclass(name = "Ontology", module = "semper", frozen)]
pub struct PyOntology {
    pub(crate) shared: SharedOntology,
    version: Option<String>,
    n_terms: usize,
}

impl PyOntology {
    fn from_bytes(py: Python<'_>, bytes: Vec<u8>) -> PyResult<Self> {
        py.detach(move || {
            let bytes = if bytes.starts_with(&[0x1f, 0x8b]) {
                let mut out = Vec::with_capacity(bytes.len() * 8);
                GzDecoder::new(&bytes[..])
                    .read_to_end(&mut out)
                    .map_err(|e| format!("cannot decompress the ontology: {e}"))?;
                out
            } else {
                bytes
            };

            let loader = OntologyLoaderBuilder::new().obographs_parser().build();
            let ontology: MinimalCsrOntology = loader
                .load_from_read(&bytes[..])
                .map_err(|e| format!("cannot load the ontology: {e:#}"))?;

            // ontolius panics when an ontology has no version; only ask when the
            // file mentions one.
            let version = if memchr::memmem::find(&bytes, b"versionInfo").is_some()
                || memchr::memmem::find(&bytes, b"\"version\"").is_some()
            {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    ontology.version().to_string()
                }))
                .ok()
            } else {
                None
            };

            let n_terms = ontology.iter_terms().count();
            Ok(PyOntology {
                shared: SharedOntology(Arc::new(ontology)),
                version,
                n_terms,
            })
        })
        .map_err(PyValueError::new_err::<String>)
    }

    pub(crate) fn inner(&self) -> &MinimalCsrOntology {
        &self.shared.0
    }

    /// The primary ID of `term`, or `None` if the ontology does not know it.
    /// Obsolete IDs that the ontology lists as alternatives resolve to their
    /// current term.
    pub(crate) fn primary(&self, term: &TermId) -> Option<&TermId> {
        self.inner().primary_term_id(term)
    }

    fn known(&self, term: &Bound<'_, PyAny>) -> PyResult<TermId> {
        let t = term_from_py(term)?;
        match self.primary(&t) {
            Some(p) => Ok(p.clone()),
            None => Err(PyKeyError::new_err(t.to_string())),
        }
    }

    /// Maps every feature to its primary term ID. Unknown terms are an error
    /// unless `drop_unknown`.
    pub(crate) fn resolve_terms(
        &self,
        terms: &[TermId],
        owner: &str,
        drop_unknown: bool,
    ) -> PyResult<Vec<TermId>> {
        let mut out = Vec::with_capacity(terms.len());
        for t in terms {
            match self.primary(t) {
                Some(p) => out.push(p.clone()),
                None if drop_unknown => {}
                None => {
                    return Err(PyValueError::new_err(format!(
                        "{owner}: {t} is not a term of this ontology \
                         (Ontology.normalize(entities, drop_unknown=True) drops unknown terms)"
                    )));
                }
            }
        }
        Ok(out)
    }

    /// The core entity for `e`, with every feature mapped to its primary term ID.
    pub(crate) fn resolve(&self, e: &PyEntity) -> PyResult<Ent> {
        let terms = self.resolve_terms(&e.features, &format!("entity '{}'", e.id), false)?;
        Ok(Entity::new(
            e.id.clone(),
            terms.into_iter().map(Feature::new),
        ))
    }

    pub(crate) fn resolve_all(&self, entities: &[PyEntity]) -> PyResult<Vec<Ent>> {
        entities.iter().map(|e| self.resolve(e)).collect()
    }

    fn walk(
        &self,
        term: &Bound<'_, PyAny>,
        include_self: bool,
        walk: Walk,
    ) -> PyResult<Vec<String>> {
        let t = self.known(term)?;
        let o = self.inner();
        let mut out: Vec<String> = Vec::new();
        if include_self {
            out.push(t.to_string());
        }
        match walk {
            Walk::Parents => out.extend(o.iter_parent_ids(&t).map(ToString::to_string)),
            Walk::Children => out.extend(o.iter_child_ids(&t).map(ToString::to_string)),
            Walk::Ancestors => out.extend(o.iter_ancestor_ids(&t).map(ToString::to_string)),
            Walk::Descendants => out.extend(o.iter_descendant_ids(&t).map(ToString::to_string)),
        }
        Ok(out)
    }
}

enum Walk {
    Parents,
    Children,
    Ancestors,
    Descendants,
}

#[pymethods]
impl PyOntology {
    /// Loads an ontology from an Obographs JSON file (plain or gzipped).
    #[staticmethod]
    fn load(py: Python<'_>, path: PathBuf) -> PyResult<Self> {
        let bytes = std::fs::read(&path).map_err(|e| {
            pyo3::exceptions::PyOSError::new_err(format!("cannot read {}: {e}", path.display()))
        })?;
        Self::from_bytes(py, bytes)
    }

    /// Loads an ontology from Obographs JSON given as `str` or `bytes`
    /// (gzipped `bytes` are accepted too).
    #[staticmethod]
    fn from_json(py: Python<'_>, data: &Bound<'_, PyAny>) -> PyResult<Self> {
        let bytes = if let Ok(b) = data.cast::<PyBytes>() {
            b.as_bytes().to_vec()
        } else {
            data.extract::<String>()?.into_bytes()
        };
        Self::from_bytes(py, bytes)
    }

    /// The ontology's release, e.g. `2025-01-16`, or `None` if the file has none.
    #[getter]
    fn version(&self) -> Option<&str> {
        self.version.as_deref()
    }

    /// Number of current (non-obsolete) terms.
    fn __len__(&self) -> usize {
        self.n_terms
    }

    /// `True` for a current term ID or an obsolete alternative ID of one.
    fn __contains__(&self, term: &Bound<'_, PyAny>) -> bool {
        term_from_py(term)
            .map(|t| self.primary(&t).is_some())
            .unwrap_or(false)
    }

    fn __repr__(&self) -> String {
        match &self.version {
            Some(v) => format!("Ontology(version={v:?}, n_terms={})", self.n_terms),
            None => format!("Ontology(n_terms={})", self.n_terms),
        }
    }

    /// IDs of all current terms.
    fn term_ids(&self) -> Vec<String> {
        self.inner()
            .iter_term_ids()
            .map(|t| t.to_string())
            .collect()
    }

    /// The term's name. Raises `KeyError` for an unknown term.
    fn label(&self, term: &Bound<'_, PyAny>) -> PyResult<String> {
        let t = self.known(term)?;
        Ok(self
            .inner()
            .term_by_id(&t)
            .map(|x| x.name().to_string())
            .unwrap_or_default())
    }

    /// The current ID of a term, resolving obsolete alternative IDs.
    /// Raises `KeyError` for an unknown term.
    fn primary_id(&self, term: &Bound<'_, PyAny>) -> PyResult<String> {
        Ok(self.known(term)?.to_string())
    }

    /// Direct parents (`is_a`) of a term.
    #[pyo3(signature = (term, include_self = false))]
    fn parents(&self, term: &Bound<'_, PyAny>, include_self: bool) -> PyResult<Vec<String>> {
        self.walk(term, include_self, Walk::Parents)
    }

    /// Direct children (`is_a`) of a term.
    #[pyo3(signature = (term, include_self = false))]
    fn children(&self, term: &Bound<'_, PyAny>, include_self: bool) -> PyResult<Vec<String>> {
        self.walk(term, include_self, Walk::Children)
    }

    /// All ancestors of a term, up to the root.
    #[pyo3(signature = (term, include_self = false))]
    fn ancestors(&self, term: &Bound<'_, PyAny>, include_self: bool) -> PyResult<Vec<String>> {
        self.walk(term, include_self, Walk::Ancestors)
    }

    /// All descendants of a term.
    #[pyo3(signature = (term, include_self = false))]
    fn descendants(&self, term: &Bound<'_, PyAny>, include_self: bool) -> PyResult<Vec<String>> {
        self.walk(term, include_self, Walk::Descendants)
    }

    /// Copies of `entities` with every feature mapped to its current term ID.
    ///
    /// Unknown terms raise `ValueError`, or are dropped with `drop_unknown=True`.
    #[pyo3(signature = (entities, drop_unknown = false))]
    fn normalize(
        &self,
        entities: &Bound<'_, PyAny>,
        drop_unknown: bool,
    ) -> PyResult<Vec<PyEntity>> {
        entities_from_py(entities)?
            .into_iter()
            .map(|e| {
                let features =
                    self.resolve_terms(&e.features, &format!("entity '{}'", e.id), drop_unknown)?;
                Ok(PyEntity { id: e.id, features })
            })
            .collect()
    }

    /// Current IDs for the given terms; unknown terms raise `KeyError`.
    fn primary_ids(&self, terms: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
        terms_from_py(terms)?
            .iter()
            .map(|t| {
                self.primary(t)
                    .map(|p| p.to_string())
                    .ok_or_else(|| PyKeyError::new_err(t.to_string()))
            })
            .collect()
    }
}

/// Resolves an optional pool of terms (for p-values) against the ontology.
pub(crate) fn resolve_pool(
    ontology: &PyOntology,
    pool: &Bound<'_, PyAny>,
) -> PyResult<Vec<TermId>> {
    let terms = terms_from_py(pool)?;
    ontology.resolve_terms(&terms, "pool", false)
}
