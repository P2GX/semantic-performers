//! Information content tables.
//!
//! The core crate tags each table with a marker type (`MarginalIC`,
//! `ConditionalIC`, `DeltaIC`) so that a measure cannot be given the wrong kind.
//! The bindings keep that guarantee with one Python class per kind.

use crate::entity::entities_from_py;
use crate::errors::IntoPyResult;
use crate::ontology::PyOntology;
use crate::terms::term_from_py;
use ontolius::TermId;
use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyIterator, PyList};
use semper::ic::{
    ConditionalIC, DeltaIC, InformationContent, MarginalIC, ParentAggregate, ParentRule,
};

/// Reads `(term, value)` pairs from a mapping (or an iterable of pairs).
fn pairs_from_py(values: &Bound<'_, PyAny>) -> PyResult<Vec<(TermId, f64)>> {
    let items = if let Ok(d) = values.cast::<PyDict>() {
        d.items().into_any()
    } else if values.hasattr("items")? {
        values.call_method0("items")?
    } else {
        values.clone()
    };
    let mut pairs: Vec<(TermId, f64)> = Vec::new();
    for item in items.try_iter()? {
        let (k, v): (Bound<'_, PyAny>, f64) = item?.extract()?;
        let t = term_from_py(&k)?;
        if !v.is_finite() {
            return Err(PyValueError::new_err(format!(
                "IC of {t} is not finite: {v}"
            )));
        }
        pairs.push((t, v)); // a repeated term: the last value wins, as in the core crate
    }
    Ok(pairs)
}

fn parse_parent_rule(rule: &str) -> PyResult<ParentRule> {
    match rule {
        "any" => Ok(ParentRule::AnyParent),
        "all" => Ok(ParentRule::AllParents),
        _ => Err(PyValueError::new_err(format!(
            "parent_rule must be 'any' or 'all', got {rule:?}"
        ))),
    }
}

fn parse_aggregate(agg: &str) -> PyResult<ParentAggregate> {
    match agg {
        "mean" => Ok(ParentAggregate::Mean),
        "max" => Ok(ParentAggregate::Max),
        _ => Err(PyValueError::new_err(format!(
            "aggregate must be 'mean' or 'max', got {agg:?}"
        ))),
    }
}

/// Defines one table class with the methods every kind shares, plus `$extra`.
macro_rules! ic_class {
    ($rust:ident, $py_name:literal, $kind:ty, { $($extra:tt)* }) => {
        #[pyclass(name = $py_name, module = "semper", frozen)]
        pub struct $rust {
            pub(crate) inner: InformationContent<TermId, $kind>,
        }

        impl $rust {
            fn wrap(inner: InformationContent<TermId, $kind>) -> Self {
                Self { inner }
            }

            /// `(term, ic)` sorted by term, so that output is reproducible.
            fn sorted(&self) -> Vec<(&TermId, f64)> {
                let mut pairs: Vec<_> = self.inner.iter().collect();
                pairs.sort_unstable_by(|a, b| a.0.cmp(b.0));
                pairs
            }
        }

        #[pymethods]
        impl $rust {
            /// Builds a table from precomputed values, e.g. one saved with
            /// `to_dict()`. Values are taken as they are (in bits); nothing
            /// checks that they follow the table's definition.
            #[staticmethod]
            fn from_dict(values: &Bound<'_, PyAny>) -> PyResult<Self> {
                Ok(Self::wrap(InformationContent::new(pairs_from_py(values)?)))
            }

            /// `{term: ic}` for every term in the table, sorted by term.
            fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
                let d = PyDict::new(py);
                for (t, v) in self.sorted() {
                    d.set_item(t.to_string(), v)?;
                }
                Ok(d)
            }

            /// Terms with a value, sorted.
            fn keys(&self) -> Vec<String> {
                self.sorted().into_iter().map(|(t, _)| t.to_string()).collect()
            }

            /// Values in the order of `keys()`.
            fn values(&self) -> Vec<f64> {
                self.sorted().into_iter().map(|(_, v)| v).collect()
            }

            /// `(term, ic)` pairs, sorted by term.
            fn items(&self) -> Vec<(String, f64)> {
                self.sorted().into_iter().map(|(t, v)| (t.to_string(), v)).collect()
            }

            /// The value for `term`, or `default` if the table has none.
            #[pyo3(signature = (term, default = None))]
            fn get(&self, term: &Bound<'_, PyAny>, default: Option<f64>) -> PyResult<Option<f64>> {
                let t = term_from_py(term)?;
                Ok(self.inner.get(&t).or(default))
            }

            fn __getitem__(&self, term: &Bound<'_, PyAny>) -> PyResult<f64> {
                let t = term_from_py(term)?;
                self.inner
                    .get(&t)
                    .ok_or_else(|| PyKeyError::new_err(t.to_string()))
            }

            fn __contains__(&self, term: &Bound<'_, PyAny>) -> bool {
                term_from_py(term).is_ok_and(|t| self.inner.contains(&t))
            }

            fn __len__(&self) -> usize {
                self.inner.len()
            }

            fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyIterator>> {
                PyList::new(py, self.keys())?.try_iter()
            }

            fn __repr__(&self) -> String {
                format!("{}(n_terms={})", $py_name, self.inner.len())
            }

            /// Pickle support: rebuilt with `from_dict`.
            fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<(Bound<'py, PyAny>, (Bound<'py, PyDict>,))> {
                let from_dict = slf.get_type().getattr("from_dict")?;
                Ok((from_dict, (slf.get().to_dict(slf.py())?,)))
            }

            $($extra)*
        }
    };
}

ic_class!(PyMarginalIC, "MarginalIC", MarginalIC, {
    /// Marginal IC, `-log2(|G_t| / |G|)`, from an annotated corpus (bits).
    ///
    /// `G` are the entities and `G_t` those annotated with `t` or any of its
    /// descendants. Used by `Phenomizer`, and through `delta()` by `SetSim`.
    #[staticmethod]
    fn from_entities(
        py: Python<'_>,
        entities: &Bound<'_, PyAny>,
        ontology: &Bound<'_, PyOntology>,
    ) -> PyResult<Self> {
        let o = ontology.get();
        let ents = o.resolve_all(&entities_from_py(entities)?)?;
        let ont = o.shared.clone();
        let inner = py
            .detach(move || {
                InformationContent::<TermId, MarginalIC>::marginal_ic::<String, _, _, _>(
                    &ents, &ont,
                )
            })
            .py()?;
        Ok(Self::wrap(inner))
    }

    /// Delta IC, `IC(t) - agg_{p in parents(t)} IC(p)`, for `SetSim`.
    ///
    /// `aggregate` is `'mean'` (SetSim as published) or `'max'` (the paper's
    /// approximation of SORA).
    #[pyo3(signature = (ontology, aggregate = "mean"))]
    fn delta(
        &self,
        py: Python<'_>,
        ontology: &Bound<'_, PyOntology>,
        aggregate: &str,
    ) -> PyResult<PyDeltaIC> {
        let agg = parse_aggregate(aggregate)?;
        let ont = ontology.get().shared.clone();
        let inner = py.detach(|| self.inner.delta_ic_with(&ont, agg)).py()?;
        Ok(PyDeltaIC::wrap(inner))
    }
});

ic_class!(PyConditionalIC, "ConditionalIC", ConditionalIC, {
    /// Conditional IC, `-log2(|G_t| / |G_pa(t)|)`, for `Phrank` (bits).
    ///
    /// For terms with several parents, `parent_rule='any'` (the published
    /// Phrank definition) counts entities annotated with at least one parent,
    /// `'all'` those annotated with every parent.
    #[staticmethod]
    #[pyo3(signature = (entities, ontology, parent_rule = "any"))]
    fn from_entities(
        py: Python<'_>,
        entities: &Bound<'_, PyAny>,
        ontology: &Bound<'_, PyOntology>,
        parent_rule: &str,
    ) -> PyResult<Self> {
        let rule = parse_parent_rule(parent_rule)?;
        let o = ontology.get();
        let ents = o.resolve_all(&entities_from_py(entities)?)?;
        let ont = o.shared.clone();
        let inner = py
            .detach(move || {
                InformationContent::<TermId, ConditionalIC>::conditional_ic_with_rule::<
                    String,
                    _,
                    _,
                    _,
                >(&ents, &ont, rule)
            })
            .py()?;
        Ok(Self::wrap(inner))
    }
});

ic_class!(PyDeltaIC, "DeltaIC", DeltaIC, {});
