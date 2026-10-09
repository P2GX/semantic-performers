use crate::traits::{GetFeatures, GetTermID, IdentifyEntity};

pub struct Entity<Feature> {
    id: String,
    features: Vec<Feature>,
}

impl<Feature> Entity<Feature> {
    pub fn new(
        id: impl Into<String>,
        features: impl IntoIterator<Item = impl Into<Feature>>,
    ) -> Self {
        Self {
            id: id.into(),
            features: features.into_iter().map(|f| f.into()).collect(),
        }
    }
}

impl<Feature> IdentifyEntity for Entity<Feature> {
    fn entity_id(&self) -> &str {
        self.id.as_str()
    }
}

impl<Feature> GetFeatures for Entity<Feature> {
    type Feature = Feature;

    fn features(&self) -> &[Self::Feature] {
        self.features.as_slice()
    }
}

pub struct Feature<TermID> {
    term_id: TermID,
}

impl<TermID> GetTermID<TermID> for Feature<TermID> {
    fn term_id(&self) -> &TermID {
        &self.term_id
    }
}
