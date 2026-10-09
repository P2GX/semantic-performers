use crate::error::SemperError;
use crate::ontology::error::OntologyError;
use crate::ontology::traits::GetAncestorIDs;
use crate::traits::{GetFeatures, GetTermID, IdentifyEntity, PairSimilarity};
use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Edges (parent, child) of the default letter ontology.
///
/// ```text
///             A                K        M
///           /   \              |    (isolated)
///          B     C             L
///         / \   / \
///        D   E F   G
///         \ / \ /
///          H   I
///          |
///          J
/// ```
///
/// | Case                               | Terms            |
/// |------------------------------------|------------------|
/// | Root, no ancestors                 | A, K             |
/// | Single parent                      | B, C, D, L       |
/// | Siblings                           | B/C, D/E, F/G    |
/// | Diamond (B reached twice)          | H via D and E    |
/// | Parents in different branches      | I via E and F    |
/// | Deep chain (4 levels)              | J -> H -> D/E -> B -> A |
/// | Second, disconnected component     | K -> L           |
/// | Isolated term (no edges)           | M                |
/// | Leaves                             | G, I, J, L, M    |
const LETTER_EDGES: &[(&str, &str)] = &[
    ("A", "B"),
    ("A", "C"),
    ("B", "D"),
    ("B", "E"),
    ("C", "F"),
    ("C", "G"),
    ("D", "H"),
    ("E", "H"),
    ("E", "I"),
    ("F", "I"),
    ("G", "I"),
    ("H", "J"),
    ("K", "L"),
];

/// Terms that exist in the default ontology but have no relations.
const LETTER_ISOLATED: &[&str] = &["M"];

#[derive(Debug, Clone)]
pub(crate) struct MockOntology {
    terms: BTreeSet<String>,
    parents: HashMap<String, Vec<String>>,
    children: HashMap<String, Vec<String>>,
}

impl Default for MockOntology {
    fn default() -> Self {
        let mut ontology = Self::from_edges(LETTER_EDGES);
        for term in LETTER_ISOLATED {
            ontology.add_term(term);
        }
        ontology
    }
}

impl MockOntology {
    pub fn new(
        terms: BTreeSet<String>,
        parents: HashMap<String, Vec<String>>,
        children: HashMap<String, Vec<String>>,
    ) -> Self {
        Self {
            terms,
            parents,
            children,
        }
    }

    pub fn empty() -> Self {
        Self {
            terms: BTreeSet::new(),
            parents: HashMap::new(),
            children: HashMap::new(),
        }
    }

    pub fn from_edges(edges: &[(&str, &str)]) -> Self {
        let mut ontology = Self::empty();
        for (parent, child) in edges {
            ontology.add_relation(parent, child);
        }
        ontology
    }

    pub fn add_term(&mut self, id: &str) {
        self.terms.insert(id.to_string());
    }

    pub fn add_relation(&mut self, parent: &str, child: &str) {
        self.add_term(parent);
        self.add_term(child);

        let parents = self.parents.entry(child.to_string()).or_default();
        if parents.iter().any(|p| p == parent) {
            return;
        }
        parents.push(parent.to_string());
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

    fn get_ancestor_ids(
        &self,
        id: &String,
    ) -> Result<impl Iterator<Item = &String>, OntologyError> {
        Ok(Self::transitive_closure(&self.parents, id).into_iter())
    }
}

impl GetTermID for String {
    type TermID = String;

    fn term_id(&self) -> &Self::TermID {
        self
    }
}

// TODO: Make actual class
pub(crate) struct Entity {
    pub id: String,
    pub features: Vec<String>,
}

impl Entity {
    pub(crate) fn new(id: &str, features: &[&str]) -> Self {
        Self {
            id: id.to_string(),
            features: features.iter().map(|f| f.to_string()).collect(),
        }
    }

    pub(crate) fn with_len(id: impl Into<String>, n: usize) -> Self {
        Self {
            id: id.into(),
            features: vec!["A".to_string(); n],
        }
    }
}

impl IdentifyEntity for Entity {
    fn entity_id(&self) -> &str {
        &self.id
    }
}

impl GetFeatures for Entity {
    type Feature = String;
    fn features(&self) -> &[String] {
        &self.features
    }
}

pub(crate) struct LenSim;

impl PairSimilarity<String> for LenSim {
    fn pair_similarity(&self, a: &[String], b: &[String]) -> Result<f64, SemperError> {
        Ok((a.len() * 10 + b.len()) as f64)
    }
}

pub(crate) struct ConstSim(pub f64);

impl PairSimilarity<String> for ConstSim {
    fn pair_similarity(&self, _: &[String], _: &[String]) -> Result<f64, SemperError> {
        Ok(self.0)
    }
}

#[derive(Default)]
pub(crate) struct CountingSim {
    pub calls: AtomicUsize,
}

impl PairSimilarity<String> for CountingSim {
    fn pair_similarity(&self, _: &[String], _: &[String]) -> Result<f64, SemperError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(0.0)
    }
}
