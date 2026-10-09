use crate::ontology::error::OntologyError;
use crate::ontology::traits::GetAncestorIDs;
use ontolius::TermId;
use ontolius::ontology::TaxonomyWalk;

impl<T: TaxonomyWalk> GetAncestorIDs for T {
    type TermID = TermId;

    fn get_ancestor_ids(&self, id: &Self::TermID) -> Result<Vec<&TermId>, OntologyError> {
        Ok(self.iter_ancestor_ids(id).collect())
    }
}
