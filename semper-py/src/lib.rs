//! Python bindings for [`semper`].
//!
//! All Python-facing types live in this crate; `semper` itself has no PyO3
//! dependency and is used here exactly as any other Rust user would use it.

mod entity;
mod errors;
mod ic;
mod matrix;
mod measures;
mod ontology;
mod pvalues;
mod terms;

use pyo3::prelude::*;

#[pymodule]
fn _semper(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;

    m.add_class::<ontology::PyOntology>()?;
    m.add_class::<entity::PyEntity>()?;
    m.add_function(wrap_pyfunction!(entity::entities_from_phenopackets, m)?)?;

    m.add_class::<ic::PyMarginalIC>()?;
    m.add_class::<ic::PyConditionalIC>()?;
    m.add_class::<ic::PyDeltaIC>()?;

    m.add_class::<measures::PyPhrank>()?;
    m.add_class::<measures::PySetSim>()?;
    m.add_class::<measures::PyPhenomizer>()?;
    m.add_class::<matrix::PySimilarityMatrix>()?;

    m.add_class::<pvalues::PyPhenomizerPValues>()?;
    m.add_class::<pvalues::PyDiseaseHit>()?;

    m.add("SemperError", py.get_type::<errors::SemperError>())?;
    m.add(
        "MissingInformationContentError",
        py.get_type::<errors::MissingInformationContentError>(),
    )?;
    m.add(
        "InconsistentOntologyError",
        py.get_type::<errors::InconsistentOntologyError>(),
    )?;
    Ok(())
}
