use crate::ontology::error::OntologyError;
use crate::ontology::traits::{GetAncestorIDs, GetDirectAncestorIDs, IterID};
use ontolius::TermId;
use ontolius::ontology::{OntologyTerms, TaxonomyWalk};

impl<T: TaxonomyWalk> GetAncestorIDs for T {
    type TermID = TermId;
    fn get_ancestor_ids(
        &self,
        id: &Self::TermID,
    ) -> Result<impl Iterator<Item = &Self::TermID>, OntologyError> {
        Ok(self.iter_ancestor_ids(id))
    }
}

impl<T: TaxonomyWalk> GetDirectAncestorIDs for T {
    type TermID = TermId;

    fn get_direct_ancestor_ids(
        &self,
        id: &Self::TermID,
    ) -> Result<impl Iterator<Item = &Self::TermID>, OntologyError> {
        Ok(self.iter_parent_ids(id))
    }
}

impl<T: OntologyTerms> IterID for T {
    type TermID = TermId;

    fn iter_id(&self) -> impl Iterator<Item = &Self::TermID> {
        self.iter_term_ids()
    }
}
