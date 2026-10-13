pub mod error;
pub mod ontology;
pub mod phrank;
pub mod sim_matrix;
#[cfg(test)]
pub(crate) mod test_utils;
pub mod traits;

pub(crate) mod cohort_similarity_computer;
pub(crate) mod cross_similarity_computer;
pub mod entity;
pub mod ic;
pub mod phenopacket_support;
pub(crate) mod utils;
