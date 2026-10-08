use crate::ontology::error::OntologyError;
use crate::ontology::traits::GetAncestorIDs;
use ontolius::TermId;
use ontolius::ontology::TaxonomyWalk;
use ontolius::ontology::csr::{FullCsrOntology, MinimalCsrOntology};

impl GetAncestorIDs for FullCsrOntology {
    type Term = TermId;

    fn get_ancestor_ids(&self, id: &Self::Term) -> Result<Vec<&TermId>, OntologyError> {
        Ok(self.iter_ancestor_ids(id).collect())
    }
}

impl GetAncestorIDs for MinimalCsrOntology {
    type Term = TermId;

    fn get_ancestor_ids(&self, id: &Self::Term) -> Result<Vec<&TermId>, OntologyError> {
        Ok(self.iter_ancestor_ids(id).collect())
    }
}
