use crate::ontology::error::OntologyError;
use thiserror::Error;

#[derive(Error, Debug)]
pub enum SemperError {
    #[error("Found duplicate ID's in cohort.")]
    DuplicateIDs,
    #[error("Missing Information Content for term {0}.")]
    MissingInformationContent(String),
    #[error("{0}")]
    InvalidInput(String),
    #[error(transparent)]
    Ontology(#[from] OntologyError),
}
