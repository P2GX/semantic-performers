//! Mapping of `semper` errors onto Python exceptions.

use pyo3::create_exception;
use pyo3::exceptions::{PyException, PyValueError};
use pyo3::prelude::*;
use semper::error::SemperError as CoreError;

create_exception!(
    _semper,
    SemperError,
    PyException,
    "Base class of the errors raised by semper."
);
create_exception!(
    _semper,
    MissingInformationContentError,
    SemperError,
    "A term needed for a score has no value in the information content table."
);
create_exception!(
    _semper,
    InconsistentOntologyError,
    SemperError,
    "The ontology's ancestor and parent relations disagree."
);

/// Converts a core error into the matching Python exception.
pub(crate) fn to_py(err: CoreError) -> PyErr {
    match err {
        CoreError::MissingInformationContent(term) => {
            MissingInformationContentError::new_err(format!(
                "missing information content for term {}",
                pretty_term(&term)
            ))
        }
        err @ CoreError::InconsistentOntology { .. } => {
            InconsistentOntologyError::new_err(err.to_string())
        }
        CoreError::InvalidInput(msg) => PyValueError::new_err(msg),
        err @ CoreError::Ontology(_) => SemperError::new_err(err.to_string()),
    }
}

/// The core crate reports terms with `{:?}`, which for an ontolius `TermId`
/// reads `TermId(Known(HP, 1250, 7))`. Rewrites that to the CURIE `HP:0001250`;
/// anything unrecognised is returned unchanged.
fn pretty_term(debug: &str) -> String {
    fn known(inner: &str) -> Option<String> {
        let body = inner.strip_prefix("Known(")?.strip_suffix(')')?;
        let mut parts = body.split(", ");
        let (prefix, id, width) = (parts.next()?, parts.next()?, parts.next()?);
        let id: u64 = id.parse().ok()?;
        let width: usize = width.parse().ok()?;
        Some(format!("{prefix}:{id:0>width$}"))
    }
    fn random(inner: &str) -> Option<String> {
        let body = inner.strip_prefix("Random(")?.strip_suffix(')')?;
        let (val, delim) = body.rsplit_once(", ")?;
        let val = val.strip_prefix('"')?.strip_suffix('"')?;
        let delim: usize = delim.parse().ok()?;
        Some(format!("{}:{}", val.get(..delim)?, val.get(delim..)?))
    }
    debug
        .strip_prefix("TermId(")
        .and_then(|s| s.strip_suffix(')'))
        .and_then(|inner| known(inner).or_else(|| random(inner)))
        .unwrap_or_else(|| debug.to_string())
}

/// `?`-friendly conversion: `core_result.map_err(to_py)?` reads poorly in
/// every method, so results are converted with `.py()`.
pub(crate) trait IntoPyResult<T> {
    fn py(self) -> PyResult<T>;
}

impl<T> IntoPyResult<T> for Result<T, CoreError> {
    fn py(self) -> PyResult<T> {
        self.map_err(to_py)
    }
}

#[cfg(test)]
mod tests {
    use super::pretty_term;
    use ontolius::TermId;

    #[test]
    fn debug_term_ids_become_curies() {
        for curie in ["HP:0035007", "OMIM:256000", "HP:0000001", "FOO:bar12"] {
            let t: TermId = curie.parse().unwrap();
            assert_eq!(pretty_term(&format!("{t:?}")), curie);
        }
        assert_eq!(pretty_term("\"A\""), "\"A\"");
    }
}
