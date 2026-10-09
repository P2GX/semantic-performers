use thiserror::Error;

#[derive(Error, Debug)]
pub enum OntologyError {
    #[error("Invalid Term id '{0}'.")]
    InvalidTermID(String),
    #[error("Can't load ontology: {0}.")]
    IO(String),
}
