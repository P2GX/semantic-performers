use std::collections::HashMap;
use std::hash::Hash;

pub struct InformationContent<TermID> {
    inner: HashMap<TermID, f64>,
}

impl<TermID> InformationContent<TermID>
where
    TermID: Eq + Hash,
{
    pub fn new(ic: HashMap<TermID, f64>) -> Self {
        Self { inner: ic }
    }

    pub fn get(&self, term_id: &TermID) -> Option<f64> {
        self.inner.get(term_id).copied()
    }

    pub fn set(&mut self, key: impl Into<TermID>, value: f64) {
        self.inner.insert(key.into(), value);
    }
}
