use thiserror::Error;

#[derive(Error, Debug)]
pub enum OntologyError {
    #[error("Unable to find Term in Ontology.")]
    CantFindTerm(String),
    #[error("Can't load ontology: {0}.")]
    IO(String),
}
