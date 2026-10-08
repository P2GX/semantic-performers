use crate::ontology::error::OntologyError;

pub trait GetAncestorIDs {
    type TermID;
    fn get_ancestor_ids(&self, id: &Self::TermID) -> Result<Vec<&Self::TermID>, OntologyError>;
}

pub trait TryIntoOntology<Ontology> {
    fn try_into(self) -> Result<Ontology, OntologyError>;
}
