//! Reading term IDs from Python objects.

use ontolius::TermId;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::PyString;
use std::str::FromStr;

/// Parses a CURIE such as `HP:0001250`.
pub(crate) fn parse_term(curie: &str) -> PyResult<TermId> {
    TermId::from_str(curie)
        .map_err(|e| PyValueError::new_err(format!("invalid term ID {curie:?}: {e}")))
}

/// A term ID from a CURIE `str`, or from any object with `str` attributes
/// `prefix` and `id` (e.g. `hpotk.TermId`).
pub(crate) fn term_from_py(ob: &Bound<'_, PyAny>) -> PyResult<TermId> {
    if let Ok(s) = ob.cast::<PyString>() {
        return parse_term(s.to_str()?);
    }
    let py = ob.py();
    if let (Ok(prefix), Ok(id)) = (
        ob.getattr(intern!(py, "prefix")),
        ob.getattr(intern!(py, "id")),
    ) && let (Ok(prefix), Ok(id)) = (prefix.extract::<String>(), id.extract::<String>())
    {
        return parse_term(&format!("{prefix}:{id}"));
    }
    Err(PyTypeError::new_err(format!(
        "expected a term ID such as 'HP:0001250', got {}",
        type_name(ob)
    )))
}

/// Term IDs from any iterable of term IDs. A bare `str` is rejected rather than
/// read character by character.
pub(crate) fn terms_from_py(ob: &Bound<'_, PyAny>) -> PyResult<Vec<TermId>> {
    if ob.is_instance_of::<PyString>() {
        return Err(PyTypeError::new_err(
            "expected an iterable of term IDs, got a str; wrap a single term in a list",
        ));
    }
    ob.try_iter()
        .map_err(|_| {
            PyTypeError::new_err(format!(
                "expected an iterable of term IDs, got {}",
                type_name(ob)
            ))
        })?
        .map(|t| term_from_py(&t?))
        .collect()
}

pub(crate) fn type_name(ob: &Bound<'_, PyAny>) -> String {
    ob.get_type()
        .name()
        .map(|n| n.to_string())
        .unwrap_or_else(|_| "object".to_string())
}
