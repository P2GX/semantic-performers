use crate::ontology::error::OntologyError;

pub trait GetAncestorIDs {
    type TermID;
    fn get_ancestor_ids(
        &self,
        id: &Self::TermID,
    ) -> Result<impl Iterator<Item = &Self::TermID>, OntologyError>;
}

pub trait GetDirectAncestorIDs {
    type TermID;
    fn get_direct_ancestor_ids(
        &self,
        id: &Self::TermID,
    ) -> Result<impl Iterator<Item = &Self::TermID>, OntologyError>;
}

pub trait IterID {
    type TermID;

    fn iter_id(&self) -> impl Iterator<Item = &Self::TermID>;
}
