use crate::ontology::error::OntologyError;
use crate::ontology::traits::{GetAncestorIDs, TryIntoOntology};
use ontolius::TermId;
use ontolius::io::OntologyLoaderBuilder;
use ontolius::ontology::TaxonomyWalk;
use ontolius::ontology::csr::{FullCsrOntology, MinimalCsrOntology};
use std::fs::File;
use std::io::BufReader;
use std::path::PathBuf;
use std::sync::Arc;

impl GetAncestorIDs for FullCsrOntology {
    type TermID = TermId;

    fn get_ancestor_ids(&self, id: &Self::TermID) -> Result<Vec<&TermId>, OntologyError> {
        Ok(self.iter_ancestor_ids(id).collect())
    }
}

impl GetAncestorIDs for MinimalCsrOntology {
    type TermID = TermId;

    fn get_ancestor_ids(&self, id: &Self::TermID) -> Result<Vec<&TermId>, OntologyError> {
        Ok(self.iter_ancestor_ids(id).collect())
    }
}

impl TryIntoOntology<FullCsrOntology> for PathBuf {
    fn try_into(self) -> Result<FullCsrOntology, OntologyError> {
        let loader = OntologyLoaderBuilder::new().obographs_parser().build();

        let ontolius = loader
            .load_from_path(self)
            .map_err(|err| OntologyError::IO(err.to_string()))?;
        Ok(ontolius)
    }
}

impl TryIntoOntology<FullCsrOntology> for File {
    fn try_into(self) -> Result<FullCsrOntology, OntologyError> {
        let loader = OntologyLoaderBuilder::new().obographs_parser().build();

        let buf_reader = BufReader::new(self);

        let ontolius = loader
            .load_from_buf_read(buf_reader)
            .map_err(|err| OntologyError::IO(err.to_string()))?;
        Ok(ontolius)
    }
}

impl TryIntoOntology<FullCsrOntology> for &[u8] {
    fn try_into(self) -> Result<FullCsrOntology, OntologyError> {
        let loader = OntologyLoaderBuilder::new().obographs_parser().build();

        let ontolius = loader
            .load_from_read(self)
            .map_err(|err| OntologyError::IO(err.to_string()))?;
        Ok(ontolius)
    }
}

impl TryIntoOntology<FullCsrOntology> for FullCsrOntology {
    fn try_into(self) -> Result<FullCsrOntology, OntologyError> {
        Ok(self)
    }
}

impl TryIntoOntology<Arc<FullCsrOntology>> for PathBuf {
    fn try_into(self) -> Result<Arc<FullCsrOntology>, OntologyError> {
        let loader = OntologyLoaderBuilder::new().obographs_parser().build();

        let ontolius = loader
            .load_from_path(self)
            .map_err(|err| OntologyError::IO(err.to_string()))?;
        Ok(Arc::new(ontolius))
    }
}

impl TryIntoOntology<Arc<FullCsrOntology>> for File {
    fn try_into(self) -> Result<Arc<FullCsrOntology>, OntologyError> {
        let loader = OntologyLoaderBuilder::new().obographs_parser().build();

        let buf_reader = BufReader::new(self);

        let ontolius = loader
            .load_from_buf_read(buf_reader)
            .map_err(|err| OntologyError::IO(err.to_string()))?;
        Ok(Arc::new(ontolius))
    }
}

impl TryIntoOntology<Arc<FullCsrOntology>> for &[u8] {
    fn try_into(self) -> Result<Arc<FullCsrOntology>, OntologyError> {
        let loader = OntologyLoaderBuilder::new().obographs_parser().build();

        let ontolius = loader
            .load_from_read(self)
            .map_err(|err| OntologyError::IO(err.to_string()))?;
        Ok(Arc::new(ontolius))
    }
}

impl TryIntoOntology<Arc<FullCsrOntology>> for Arc<FullCsrOntology> {
    fn try_into(self) -> Result<Arc<FullCsrOntology>, OntologyError> {
        Ok(self)
    }
}
