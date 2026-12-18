use ontolius::io::OntologyLoaderBuilder;
use ontolius::ontology::csr::FullCsrOntology;
use semper::error::SemperError;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use crate::ranking::{evaluate_ranking, load_diagnoses};
use crate::store_loader::load_store;
use ontolius::TermId;
use ontolius::ontology::TaxonomyWalk;
use semper::ic::{ConditionalIC, InformationContent};
use semper::ontology::traits::{GetAncestorIDs, GetDirectAncestorIDs};
use semper::phrank::Phrank;
use semper::sim_matrix::SimilarityMatrix;
use semper::traits::{CrossSimilarity, GetFeatures, GetTermID, IdentifyEntity};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct Annotation {
    pub database_id: String, // OMIM:..., ORPHA:..., DECIPHER:...
    pub disease_name: String,
    pub negated: bool,  // qualifier == "NOT"
    pub hpo_id: TermId, // HP:0011097
    pub reference: String,
    pub evidence: String, // IEA, PCS, TAS
    pub onset: Option<String>,
    pub frequency: Option<String>, // "1/2", "45%", or an HP:004028x term
    pub sex: Option<String>,
    pub modifier: Option<String>,
    pub aspect: char, // P, I, C, M, H
    pub biocuration: String,
}

fn opt(s: &str) -> Option<String> {
    if s.is_empty() {
        None
    } else {
        Some(s.to_string())
    }
}

pub fn load_hpoa(path: &str) -> std::io::Result<Vec<Annotation>> {
    let reader = BufReader::new(File::open(path)?);
    let mut out = Vec::new();
    for line in reader.lines() {
        let line = line?;
        // skip "#..." metadata lines, the column header and blank lines
        if line.starts_with('#') || line.starts_with("database_id") || line.is_empty() {
            continue;
        }
        let f: Vec<&str> = line.split('\t').collect();
        if f.len() < 12 {
            continue;
        }
        out.push(Annotation {
            database_id: f[0].into(),
            disease_name: f[1].into(),
            negated: f[2] == "NOT",
            hpo_id: f[3].parse().unwrap(),
            reference: f[4].into(),
            evidence: f[5].into(),
            onset: opt(f[6]),
            frequency: opt(f[7]),
            sex: opt(f[8]),
            modifier: opt(f[9]),
            aspect: f[10].chars().next().unwrap_or('?'),
            biocuration: f[11].into(),
        });
    }
    Ok(out)
}

impl GetTermID<TermId> for Annotation {
    fn term_id(&self) -> &TermId {
        &self.hpo_id
    }
}

#[derive(Debug, Clone)]
pub struct Disease {
    pub id: TermId, // OMIM:619340, ORPHA:..., DECIPHER:...
    pub string_id: String,
    pub name: String,
    pub annotations: Vec<Annotation>,
}

impl IdentifyEntity<String> for Disease {
    fn entity_id(&self) -> &String {
        &self.string_id
    }
}

impl GetFeatures for Disease {
    type Feature = Annotation;
    fn features(&self) -> &[Annotation] {
        &self.annotations
    }
}

fn init_ontolius(ontology_path: PathBuf) -> Result<FullCsrOntology, SemperError> {
    let loader = OntologyLoaderBuilder::new().obographs_parser().build();

    let ontolius = loader
        .load_from_path(ontology_path)
        .map_err(|_| SemperError::MissingInformationContent("Ontology".to_string()))?;
    Ok(ontolius)
}

pub fn load_diseases(path: &str) -> std::io::Result<Vec<Disease>> {
    let mut index: HashMap<String, usize> = HashMap::new();
    let mut seen: HashSet<(String, TermId)> = HashSet::new();
    let mut diseases: Vec<Disease> = Vec::new();

    for a in load_hpoa(path)? {
        if a.aspect != 'P' || a.negated {
            continue;
        }
        if !seen.insert((a.database_id.clone(), a.hpo_id.clone())) {
            continue;
        }
        let i = *index.entry(a.database_id.clone()).or_insert_with(|| {
            diseases.push(Disease {
                id: a.database_id.parse().unwrap(),
                string_id: a.database_id.to_string(),
                name: a.disease_name.clone(),
                annotations: Vec::new(),
            });
            diseases.len() - 1
        });
        diseases[i].annotations.push(a);
    }
    Ok(diseases)
}
pub mod ranking;
pub mod store_loader;

#[test]
fn test_phrank() {
    let ontology = init_ontolius("/Users/rouvenreuter/Downloads/hp (1).json".into()).unwrap();

    let diseases = load_diseases("/Users/rouvenreuter/Downloads/phenotype (1).hpoa").unwrap();
    let start = Instant::now();
    let mut ic =
        InformationContent::<TermId, ConditionalIC>::conditional_ic(&diseases, &ontology).unwrap();
    println!("IC calculation took {:?}", start.elapsed());

    let pps = load_store("/Users/rouvenreuter/Downloads/0.1.27".into()).0;

    let mut missing_terms: HashSet<TermId> = HashSet::with_capacity(100);

    for e in pps.iter() {
        for f in e.features() {
            match ic.get(f.term_id()) {
                None => {
                    println!("Adding Missing term {}", f.term_id());
                    ic.set(f.term_id().clone(), 0.0);

                    let a = ontology.get_ancestor_ids(f.term_id()).unwrap();
                    for an in a {
                        if ic.get(an).is_none() {
                            ic.set(an.clone(), 0.0);
                        }
                    }
                    missing_terms.insert(f.term_id().clone());
                }
                _ => {}
            }
        }
    }

    println!("Missing terms: {}", missing_terms.len());
    let phrank = Phrank::new(ontology, ic);

    let start = Instant::now();
    let matrix = phrank
        .cross_similarity(diseases.as_slice(), pps.as_slice())
        .unwrap();
    println!("Similarity took {:?}", start.elapsed());

    println!("Matrix Shape {:?}", matrix.shape());
    let disease_ids: Vec<String> = diseases.iter().map(|d| d.entity_id().to_string()).collect();
    let patient_ids: Vec<String> = pps.iter().map(|p| p.entity_id().to_string()).collect();
    let diagnoses = load_diagnoses(Path::new("/Users/rouvenreuter/Downloads/0.1.27"));

    let (report, _) = evaluate_ranking(&disease_ids, &patient_ids, &diagnoses, |p| {
        let pid = pps[p].entity_id();
        diseases
            .iter()
            .map(|d| {
                matrix
                    .get(d.entity_id(), pid)
                    .expect("disease/patient missing from matrix")
            })
            .collect()
    });
    println!("{report}");
    println!("{} patient terms have no IC", missing_terms.len());

    // TODO: Use: https://docs.rs/jev-sdk/latest/jev_sdk/
}
