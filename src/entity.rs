use crate::traits::{GetFeatures, GetTermID, IdentifyEntity};

#[derive(Debug, Default, Clone, Hash, PartialEq, Eq, PartialOrd, Ord)]
pub struct Entity<ID, F> {
    id: ID,
    features: Vec<F>,
}

impl<ID, F> Entity<ID, F> {
    pub fn new(id: impl Into<ID>, features: impl IntoIterator<Item = impl Into<F>>) -> Self {
        Self {
            id: id.into(),
            features: features.into_iter().map(|f| f.into()).collect(),
        }
    }
}

impl<ID, F> IdentifyEntity<ID> for Entity<ID, F> {
    fn entity_id(&self) -> &ID {
        &self.id
    }
}

impl<ID, F> GetFeatures for Entity<ID, F> {
    type Feature = F;

    fn features(&self) -> &[Self::Feature] {
        self.features.as_slice()
    }
}
#[derive(Debug, Default, Clone, Hash, PartialEq, Eq, PartialOrd, Ord)]
pub struct Feature<TID> {
    term_id: TID,
}

impl<TID> Feature<TID> {
    pub fn new(term_id: TID) -> Self {
        Self { term_id }
    }
}

impl<TID> GetTermID<TID> for Feature<TID> {
    fn term_id(&self) -> &TID {
        &self.term_id
    }
}

impl<ID, F> From<(ID, F)> for Entity<ID, F>
where
    ID: Into<ID>,
    F: IntoIterator,
    F::Item: Into<F>,
{
    fn from((id, features): (ID, F)) -> Self {
        Entity::new(id, features)
    }
}
