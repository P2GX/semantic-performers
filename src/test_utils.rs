use crate::ontology::error::OntologyError;
use crate::ontology::traits::GetAncestorIDs;
use std::collections::{HashMap, HashSet, VecDeque};

#[derive(Default)]
pub(crate) struct MockOntology {
    ancestors: HashMap<String, Vec<String>>,
    children: HashMap<String, Vec<String>>,
}

impl MockOntology {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_relation(&mut self, parent: &str, child: &str) {
        self.ancestors
            .entry(child.to_string())
            .or_default()
            .push(parent.to_string());
        self.children
            .entry(parent.to_string())
            .or_default()
            .push(child.to_string());
    }

    fn transitive_closure<'b>(
        map: &'b HashMap<String, Vec<String>>,
        start: &str,
    ) -> Vec<&'b String> {
        let mut visited: HashSet<&String> = HashSet::new();
        // no unwrap: a root term simply has no ancestors
        let mut queue: VecDeque<&String> = map.get(start).into_iter().flatten().collect();
        let mut result = Vec::new();

        while let Some(id) = queue.pop_front() {
            if visited.insert(id) {
                result.push(id);
                if let Some(next) = map.get(id) {
                    queue.extend(next.iter());
                }
            }
        }
        result
    }
}

impl GetAncestorIDs for MockOntology {
    type TermID = String;

    fn get_ancestor_ids(&self, id: &String) -> Result<Vec<&String>, OntologyError> {
        Ok(Self::transitive_closure(&self.ancestors, id))
    }
}
