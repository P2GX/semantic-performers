//! SetSim / NSetSim / RASetSim against the reference Python package
//! (<https://github.com/P2GX/setsim>) on its toy HPO.
//!
//! `tests/data/setsim/golden.json` was written by
//! `tests/data/setsim/generate_golden.py`: the package's marginal and delta IC
//! tables and its full pairwise score matrices for 16 samples. The package
//! uses `ln`, this crate `log2`, so IC values and SetSim scores are compared
//! after multiplying by `ln 2`; NSetSim and RASetSim are scale-free.

use ontolius::TermId;
use ontolius::io::OntologyLoaderBuilder;
use ontolius::ontology::csr::MinimalCsrOntology;
use semper::entity::{Entity, Feature};
use semper::ic::{DeltaIC, InformationContent, MarginalIC, ParentAggregate};
use semper::setsim::{SetSim, SetSimNormalization};
use semper::sim_matrix::SimilarityMatrix;
use semper::traits::{CohortSimilarity, CrossSimilarity, GetFeatures, PairSimilarity};
use serde_json::Value;
use std::collections::HashMap;
use std::f64::consts::LN_2;
use std::fs::File;
use std::io::BufReader;
use std::str::FromStr;

type Ent = Entity<String, Feature<TermId>>;
const EPS: f64 = 1e-9;
const DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/setsim");

fn hpo() -> MinimalCsrOntology {
    let loader = OntologyLoaderBuilder::new().obographs_parser().build();
    loader
        .load_from_read(BufReader::new(
            File::open(format!("{DIR}/hp.toy.json")).unwrap(),
        ))
        .expect("toy HPO loads")
}

fn golden() -> Value {
    serde_json::from_reader(BufReader::new(
        File::open(format!("{DIR}/golden.json")).unwrap(),
    ))
    .unwrap()
}

fn tid(s: &str) -> TermId {
    TermId::from_str(s).unwrap()
}

fn samples(g: &Value) -> Vec<Ent> {
    g["samples"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| {
            let f: Vec<Feature<TermId>> = s["features"]
                .as_array()
                .unwrap()
                .iter()
                .map(|t| Feature::new(tid(t.as_str().unwrap())))
                .collect();
            Entity::new(s["id"].as_str().unwrap().to_string(), f)
        })
        .collect()
}

fn table(v: &Value) -> HashMap<String, f64> {
    v.as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| (k.clone(), v.as_f64().unwrap()))
        .collect()
}

fn matrix(v: &Value) -> Vec<Vec<f64>> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|r| {
            r.as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap())
                .collect()
        })
        .collect()
}

fn marginal(hpo: &MinimalCsrOntology, s: &[Ent]) -> InformationContent<TermId, MarginalIC> {
    InformationContent::<TermId, MarginalIC>::marginal_ic::<String, _, _, _>(s, hpo).unwrap()
}

fn assert_close(got: f64, want: f64, what: &str) {
    assert!(
        (got - want).abs() < EPS * want.abs().max(1.0),
        "{what}: got {got}, want {want}"
    );
}

#[test]
fn ic_tables_match_reference_package() {
    let (hpo, g) = (hpo(), golden());
    let s = samples(&g);
    let m = marginal(&hpo, &s);

    let want = table(&g["marginal_ic"]);
    assert!(want.len() > 50);
    for (t, v) in &want {
        assert_close(m.get(&tid(t)).unwrap() * LN_2, *v, &format!("IC({t})"));
    }

    for (name, agg) in [
        ("mean", ParentAggregate::Mean),
        ("max", ParentAggregate::Max),
    ] {
        let d = m.delta_ic_with(&hpo, agg).unwrap();
        for (t, v) in table(&g["delta_ic"][name]) {
            assert_close(
                d.get(&tid(&t)).unwrap() * LN_2,
                v,
                &format!("ΔIC_{name}({t})"),
            );
        }
        // The package stops at HP:0000118; above it, every sample shares HP:0000001.
        assert_eq!(d.get(&tid("HP:0000001")), Some(0.0));
    }
}

#[test]
fn scores_match_reference_package() {
    let (hpo, g) = (hpo(), golden());
    let s = samples(&g);
    let m = marginal(&hpo, &s);
    let mut checked = 0;

    for (agg_name, agg) in [
        ("mean", ParentAggregate::Mean),
        ("max", ParentAggregate::Max),
    ] {
        for (name, norm, scale) in [
            ("setsim", SetSimNormalization::None, LN_2),
            ("nsetsim", SetSimNormalization::Union, 1.0),
            ("rasetsim", SetSimNormalization::ReciprocalAverage, 1.0),
        ] {
            let want = matrix(&g["scores"][format!("{name}/{agg_name}").as_str()]);
            let sim = SetSim::with_normalization(&hpo, m.delta_ic_with(&hpo, agg).unwrap(), norm);
            let cohort = sim.cohort_similarity(&s).unwrap();
            let cross = sim.cross_similarity(&s, &s).unwrap();

            for (i, a) in s.iter().enumerate() {
                for (j, b) in s.iter().enumerate() {
                    let w = want[i][j];
                    let what = format!("{name}/{agg_name} {} {}", a.id(), b.id());
                    let pair = sim.pair_similarity(a.features(), b.features()).unwrap();
                    assert_close(pair * scale, w, &what);
                    assert_close(cross.get(a.id(), b.id()).unwrap() * scale, w, &what);
                    if i != j {
                        assert_close(cohort.get(a.id(), b.id()).unwrap() * scale, w, &what);
                    }
                    checked += 1;
                }
            }
        }
    }
    assert_eq!(checked, 2 * 3 * 16 * 16);
}

#[test]
fn package_delta_table_gives_package_scores_unscaled() {
    // Load the package's own (ln) ΔIC table; add HP:0000001, which the package
    // never scores. Scores must then match without any rescaling.
    let (hpo, g) = (hpo(), golden());
    let s = samples(&g);
    let mut delta: InformationContent<TermId, DeltaIC> = InformationContent::new(
        table(&g["delta_ic"]["mean"])
            .into_iter()
            .map(|(t, v)| (tid(&t), v)),
    );
    delta.set(tid("HP:0000001"), 0.0);
    let sim = SetSim::new(&hpo, delta);
    let want = matrix(&g["scores"]["setsim/mean"]);
    for (i, a) in s.iter().enumerate() {
        for (j, b) in s.iter().enumerate() {
            let got = sim.pair_similarity(a.features(), b.features()).unwrap();
            assert_close(got, want[i][j], &format!("{} {}", a.id(), b.id()));
        }
    }
}

trait Id {
    fn id(&self) -> &String;
}
impl Id for Ent {
    fn id(&self) -> &String {
        semper::traits::IdentifyEntity::entity_id(self)
    }
}
