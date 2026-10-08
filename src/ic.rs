use std::collections::HashMap;
use std::hash::Hash;
use std::marker::PhantomData;

pub struct MarginalIC; // -log2(|G_φ| / |G|) - Resnik, Lin, Jiang–Conrath, ...
pub struct ConditionalIC; // -log2(|G_φ| / |G_pa(φ)|) - Phrank

pub struct InformationContent<TermID, Kind> {
    inner: HashMap<TermID, f64>,
    _kind: PhantomData<Kind>,
}

impl<TermID, Kind> InformationContent<TermID, Kind>
where
    TermID: Eq + Hash,
{
    pub fn new(ic: HashMap<TermID, f64>) -> Self {
        Self {
            inner: ic,
            _kind: Default::default(),
        }
    }

    pub fn get(&self, term_id: &TermID) -> Option<f64> {
        self.inner.get(term_id).copied()
    }

    pub fn set(&mut self, key: impl Into<TermID>, value: f64) {
        self.inner.insert(key.into(), value);
    }
}
