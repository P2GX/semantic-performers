use std::collections::HashMap;
use std::hash::Hash;
use std::marker::PhantomData;

pub struct MarginalIC; // -log2(|G_φ| / |G|) - Resnik, Lin, Jiang–Conrath, ...
pub struct ConditionalIC; // -log2(|G_φ| / |G_pa(φ)|) - Phrank

pub struct InformationContent<TID, Kind> {
    inner: HashMap<TID, f64>,
    _kind: PhantomData<Kind>,
}

impl<TID, Kind> InformationContent<TID, Kind>
where
    TID: Eq + Hash,
{
    pub fn new(ic: HashMap<TID, f64>) -> Self {
        Self {
            inner: ic,
            _kind: Default::default(),
        }
    }

    pub fn get(&self, term_id: &TID) -> Option<f64> {
        self.inner.get(term_id).copied()
    }

    pub fn set(&mut self, key: impl Into<TID>, value: f64) {
        self.inner.insert(key.into(), value);
    }
}
