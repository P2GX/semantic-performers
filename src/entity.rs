use crate::traits::{GetFeatures, GetTermID, IdentifyEntity};

pub struct Entity<ID, Feature> {
    id: ID,
    features: Vec<Feature>,
}

impl<ID, Feature> Entity<ID, Feature> {
    pub fn new(id: impl Into<ID>, features: impl IntoIterator<Item = impl Into<Feature>>) -> Self {
        Self {
            id: id.into(),
            features: features.into_iter().map(|f| f.into()).collect(),
        }
    }
}

impl<ID, Feature> IdentifyEntity<ID> for Entity<ID, Feature> {
    fn entity_id(&self) -> &ID {
        &self.id
    }
}

impl<ID, Feature> GetFeatures for Entity<ID, Feature> {
    type Feature = Feature;

    fn features(&self) -> &[Self::Feature] {
        self.features.as_slice()
    }
}

pub struct Feature<TermID> {
    term_id: TermID,
}

impl<TermID> Feature<TermID> {
    pub fn new(term_id: TermID) -> Self {
        Self { term_id }
    }
}

impl<TermID> GetTermID<TermID> for Feature<TermID> {
    fn term_id(&self) -> &TermID {
        &self.term_id
    }
}

impl<ID, Feature, Features> From<(ID, Features)> for Entity<ID, Feature>
where
    ID: Into<ID>,
    Features: IntoIterator,
    Features::Item: Into<Feature>,
{
    fn from((id, features): (ID, Features)) -> Self {
        Entity::new(id, features)
    }
}
