use crate::ontology::error::OntologyError;
use thiserror::Error;

#[derive(Error, Debug)]
pub enum SemperError {
    #[error("Found duplicate ID's in cohort.")]
    DuplicateIDs,
    #[error("Missing Information Content for term {0}.")]
    MissingInformationContent(String),
    #[error(
        "Inconsistent ontology: {parent} is a direct parent of {term} \
         but was not returned among its ancestors"
    )]
    InconsistentOntology { parent: String, term: String },
    #[error("{0}")]
    InvalidInput(String),
    #[error(transparent)]
    Ontology(#[from] OntologyError),
}
