//! Entities (patients, diseases, genes, ...) and reading them from phenopackets.

use crate::errors::IntoPyResult;
use crate::terms::{terms_from_py, type_name};
use flate2::read::GzDecoder;
use ontolius::TermId;
use phenopackets::schema::v2::Phenopacket;
use prost::Message;
use pyo3::exceptions::{PyOSError, PyTypeError, PyValueError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes, PyDict, PyString};
use semper::entity::{Entity, Feature};
use semper::traits::{GetFeatures, GetTermID, IdentifyEntity};
use std::io::Read;
use std::path::Path;

/// The core crate's entity type as used by the bindings.
pub(crate) type Ent = Entity<String, Feature<TermId>>;

const PHENOPACKET_V2: &str = "org.phenopackets.schema.v2.Phenopacket";

/// Something annotated with ontology terms: a patient, a disease, a gene...
#[pyclass(name = "Entity", module = "semper", frozen, eq, hash)]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PyEntity {
    pub(crate) id: String,
    pub(crate) features: Vec<TermId>,
}

impl PyEntity {
    fn from_core(e: Ent) -> Self {
        PyEntity {
            id: e.entity_id().clone(),
            features: e.features().iter().map(|f| f.term_id().clone()).collect(),
        }
    }

    pub(crate) fn from_pp(pp: &Phenopacket) -> PyResult<Self> {
        // The core crate's phenopacket support: present (non-excluded)
        // phenotypic features become the entity's features.
        Ent::try_from(pp).py().map(Self::from_core)
    }
}

#[pymethods]
impl PyEntity {
    #[new]
    fn new(id: String, features: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(PyEntity {
            id,
            features: terms_from_py(features)?,
        })
    }

    /// Reads an entity from a phenopacket (schema v2).
    ///
    /// `phenopacket` may be a protobuf message from the `phenopackets` package,
    /// its serialized `bytes`, a `dict` or JSON `str` in the Phenopacket JSON
    /// format, or a path to a `.json` or binary (`.pb`) file, optionally gzipped.
    /// Excluded phenotypic features are left out.
    #[staticmethod]
    fn from_phenopacket(phenopacket: &Bound<'_, PyAny>) -> PyResult<Self> {
        Self::from_pp(&phenopacket_from_py(phenopacket)?)
    }

    #[getter]
    fn id(&self) -> &str {
        &self.id
    }

    /// The term IDs annotating this entity, in the order given.
    #[getter]
    fn features(&self) -> Vec<String> {
        self.features.iter().map(|t| t.to_string()).collect()
    }

    fn __len__(&self) -> usize {
        self.features.len()
    }

    /// Pickle support: `Entity(id, features)`.
    fn __getnewargs__(&self) -> (String, Vec<String>) {
        (self.id.clone(), self.features())
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let id = PyString::new(py, &self.id).repr()?;
        let features: Vec<String> = self.features.iter().map(|t| format!("'{t}'")).collect();
        Ok(format!("Entity({id}, [{}])", features.join(", ")))
    }
}

/// Entities from an iterable whose items are `Entity` objects or protobuf
/// phenopacket messages.
pub(crate) fn entities_from_py(ob: &Bound<'_, PyAny>) -> PyResult<Vec<PyEntity>> {
    if ob.is_instance_of::<PyString>() {
        return Err(PyTypeError::new_err(
            "expected an iterable of Entity objects, got a str",
        ));
    }
    let iter = ob.try_iter().map_err(|_| {
        PyTypeError::new_err(format!(
            "expected an iterable of Entity objects, got {}",
            type_name(ob)
        ))
    })?;
    iter.enumerate()
        .map(|(i, item)| {
            let item = item?;
            entity_from_py(&item).map_err(|e| {
                if e.is_instance_of::<PyTypeError>(ob.py()) {
                    PyTypeError::new_err(format!("item {i}: {}", e.value(ob.py())))
                } else {
                    e
                }
            })
        })
        .collect()
}

/// An `Entity`, or a protobuf phenopacket message converted to one.
pub(crate) fn entity_from_py(ob: &Bound<'_, PyAny>) -> PyResult<PyEntity> {
    if let Ok(e) = ob.cast::<PyEntity>() {
        return Ok(e.get().clone());
    }
    if is_phenopacket_message(ob) {
        return PyEntity::from_pp(&decode_message(ob)?);
    }
    Err(PyTypeError::new_err(format!(
        "expected an Entity or a phenopacket message, got {}",
        type_name(ob)
    )))
}

fn is_phenopacket_message(ob: &Bound<'_, PyAny>) -> bool {
    let py = ob.py();
    ob.getattr(intern!(py, "DESCRIPTOR"))
        .and_then(|d| d.getattr(intern!(py, "full_name")))
        .and_then(|n| n.extract::<String>())
        .is_ok_and(|n| n == PHENOPACKET_V2)
}

fn decode_message(ob: &Bound<'_, PyAny>) -> PyResult<Phenopacket> {
    let bytes = ob.call_method0(intern!(ob.py(), "SerializeToString"))?;
    decode_binary(bytes.cast::<PyBytes>()?.as_bytes()).map_err(PyValueError::new_err)
}

fn decode_binary(bytes: &[u8]) -> Result<Phenopacket, String> {
    Phenopacket::decode(bytes).map_err(|e| format!("cannot decode the phenopacket: {e}"))
}

fn decode_json(text: &[u8]) -> Result<Phenopacket, String> {
    serde_json::from_slice(text).map_err(|e| format!("cannot parse the phenopacket JSON: {e}"))
}

/// JSON if the first non-blank byte is `{`, otherwise binary protobuf.
fn decode_any(bytes: &[u8]) -> Result<Phenopacket, String> {
    match bytes.iter().find(|b| !b.is_ascii_whitespace()) {
        Some(b'{') => decode_json(bytes),
        _ => decode_binary(bytes),
    }
}

fn read_file(path: &Path) -> PyResult<Phenopacket> {
    let raw = std::fs::read(path)
        .map_err(|e| PyOSError::new_err(format!("cannot read {}: {e}", path.display())))?;
    let decoded = if raw.starts_with(&[0x1f, 0x8b]) {
        let mut out = Vec::new();
        GzDecoder::new(&raw[..])
            .read_to_end(&mut out)
            .map_err(|e| format!("cannot decompress: {e}"))
            .and_then(|_| decode_any(&out))
    } else {
        decode_any(&raw)
    };
    decoded.map_err(|e| PyValueError::new_err(format!("{}: {e}", path.display())))
}

/// A phenopacket from any of the forms [`PyEntity::from_phenopacket`] accepts.
pub(crate) fn phenopacket_from_py(ob: &Bound<'_, PyAny>) -> PyResult<Phenopacket> {
    let py = ob.py();
    if is_phenopacket_message(ob) {
        return decode_message(ob);
    }
    if let Ok(b) = ob.cast::<PyBytes>() {
        return decode_any(b.as_bytes()).map_err(PyValueError::new_err);
    }
    if let Ok(b) = ob.cast::<PyByteArray>() {
        return decode_any(&b.to_vec()).map_err(PyValueError::new_err);
    }
    if let Ok(s) = ob.cast::<PyString>() {
        let s = s.to_str()?;
        return if s.trim_start().starts_with('{') {
            decode_json(s.as_bytes()).map_err(PyValueError::new_err)
        } else {
            read_file(Path::new(s))
        };
    }
    if ob.is_instance_of::<PyDict>() {
        let json = py.import(intern!(py, "json"))?;
        let text: String = json.call_method1(intern!(py, "dumps"), (ob,))?.extract()?;
        return decode_json(text.as_bytes()).map_err(PyValueError::new_err);
    }
    if ob.hasattr(intern!(py, "__fspath__"))? {
        let path: std::path::PathBuf = ob.extract()?;
        return read_file(&path);
    }
    if ob.hasattr(intern!(py, "SerializeToString"))? {
        return Err(PyTypeError::new_err(format!(
            "expected a {PHENOPACKET_V2} message, got {}",
            type_name(ob)
        )));
    }
    Err(PyTypeError::new_err(format!(
        "cannot read a phenopacket from {}",
        type_name(ob)
    )))
}

/// `[Entity.from_phenopacket(p) for p in phenopackets]`.
#[pyfunction]
pub(crate) fn entities_from_phenopackets(
    phenopackets: &Bound<'_, PyAny>,
) -> PyResult<Vec<PyEntity>> {
    if phenopackets.is_instance_of::<PyString>() {
        return Err(PyTypeError::new_err(
            "expected an iterable of phenopackets, got a str; use Entity.from_phenopacket for one",
        ));
    }
    let pps = phenopackets
        .try_iter()?
        .map(|p| phenopacket_from_py(&p?))
        .collect::<PyResult<Vec<Phenopacket>>>()?;
    semper::phenopacket_support::entities_from_phenopackets::<String, TermId>(&pps)
        .py()
        .map(|v| v.into_iter().map(PyEntity::from_core).collect())
}
