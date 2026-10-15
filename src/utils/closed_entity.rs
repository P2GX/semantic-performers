use crate::traits::{GetFeatures, IdentifyEntity};

/// An entity that holds the all terms and closures as u32. This is purely here for speed up.
pub(crate) struct ClosedEntity<'a, ID> {
    id: &'a ID,
    closure: Vec<u32>,
}

impl<'a, ID> ClosedEntity<'a, ID> {
    pub(crate) fn new(id: &'a ID, closure: Vec<u32>) -> Self {
        Self { id, closure }
    }
}

impl<ID> IdentifyEntity<ID> for ClosedEntity<'_, ID> {
    fn entity_id(&self) -> &ID {
        self.id
    }
}

impl<ID> GetFeatures for ClosedEntity<'_, ID> {
    type Feature = u32;

    fn features(&self) -> &[u32] {
        &self.closure
    }
}
