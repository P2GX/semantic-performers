use thiserror::Error;

#[derive(Error, Debug)]
pub enum SemperError {
    #[error("Found duplicate ID's in cohort.")]
    DuplicateIDs,
    #[error("Missing Information Content for input {0}.")]
    MissingInformationContent(String),
}
