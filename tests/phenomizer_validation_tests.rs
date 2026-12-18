//! Independent validation of `Phenomizer` + `InformationContent::marginal_ic`.
//!
//! Everything here is recomputed from first principles (literal set definitions,
//! no shortcuts) and compared against every public entry point:
//! `pair_similarity`, `cross_similarity` (one-sided and symmetric) and
//! `cohort_similarity`.

use semper::entity::Entity;
use semper::ic::{InformationContent, MarginalIC};
use semper::ontology::traits::GetAncestorIDs;
use semper::phenomizer::Phenomizer;
use semper::sim_matrix::SimilarityMatrix;
use semper::test_utils::MockOntology;
use semper::traits::{
    CohortSimilarity, CrossSimilarity, GetFeatures, IdentifyEntity, PairSimilarity,
};
use std::collections::{BTreeSet, HashMap};

type Ent = Entity<String, String>;

const EPS: f64 = 1e-9;

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() < EPS
}

// ---------------------------------------------------------------------------
// Reference implementation (literal definitions)
// ---------------------------------------------------------------------------

/// anc*(t): t and all its ancestors.
fn anc_star(o: &MockOntology, t: &str) -> BTreeSet<String> {
    let t = t.to_string();
    let mut s: BTreeSet<String> = o.get_ancestor_ids(&t).unwrap().cloned().collect();
    s.insert(t);
    s
}

/// IC(t) = -log2(|{d : t ∈ ∪_{x ∈ d} anc*(x)}| / |corpus|)
fn ref_ic(o: &MockOntology, corpus: &[Ent]) -> HashMap<String, f64> {
    let n = corpus.len() as f64;
    let mut counts: HashMap<String, usize> = HashMap::new();
    for e in corpus {
        let mut closure = BTreeSet::new();
        for t in GetFeatures::features(e) {
            closure.extend(anc_star(o, t));
        }
        for t in closure {
            *counts.entry(t).or_default() += 1;
        }
    }
    counts
        .into_iter()
        .map(|(t, c)| (t, -(c as f64 / n).log2()))
        .collect()
}

/// Literal Eq. 1 with set semantics: every query term against every disease term.
fn ref_one_sided(o: &MockOntology, ic: &HashMap<String, f64>, q: &[String], d: &[String]) -> f64 {
    let q: BTreeSet<&String> = q.iter().collect();
    let d: BTreeSet<&String> = d.iter().collect();
    if q.is_empty() {
        return 0.0;
    }
    let mut total = 0.0;
    for t1 in &q {
        let a1 = anc_star(o, t1);
        let mut best = 0.0f64; // no common ancestor -> 0 (multi-root ontologies)
        for t2 in &d {
            let a2 = anc_star(o, t2);
            for common in a1.intersection(&a2) {
                best = best.max(ic[common]);
            }
        }
        total += best;
    }
    total / q.len() as f64
}

fn ref_sym(o: &MockOntology, ic: &HashMap<String, f64>, q: &[String], d: &[String]) -> f64 {
    0.5 * ref_one_sided(o, ic, q, d) + 0.5 * ref_one_sided(o, ic, d, q)
}

// ---------------------------------------------------------------------------
// 1. Hand-computed toy example (Root -> A -> B, Root -> C)
// ---------------------------------------------------------------------------

fn s(v: &[&str]) -> Vec<String> {
    v.iter().map(|x| x.to_string()).collect()
}

#[test]
fn hand_computed_toy_example() {
    let o = MockOntology::from_edges(&[("Root", "A"), ("A", "B"), ("Root", "C")]);
    let diseases: Vec<Ent> = vec![
        Entity::new("D1", s(&["B"])),
        Entity::new("D2", s(&["A"])),
        Entity::new("D3", s(&["C"])),
        Entity::new("D4", s(&["B", "C"])),
    ];
    let ic =
        InformationContent::<String, MarginalIC>::marginal_ic::<String, _, _, _>(&diseases, &o)
            .unwrap();

    // Counts after propagation: Root 4, A 3, B 2, C 2 (of 4 diseases).
    let log2 = |x: f64| x.log2();
    assert!(close(ic.get("Root").unwrap(), 0.0));
    assert!(close(ic.get("A").unwrap(), -log2(3.0 / 4.0)));
    assert!(close(ic.get("B").unwrap(), 1.0));
    assert!(close(ic.get("C").unwrap(), 1.0));

    let p = Phenomizer::new(o.clone(), copy_ic(&ic, &o, &diseases));
    let ic_a = -log2(0.75);

    // Query {B}
    let q = s(&["B"]);
    let expected = [("D1", 1.0), ("D2", ic_a), ("D3", 0.0), ("D4", 1.0)];
    for (d, (_, want)) in diseases.iter().zip(expected) {
        let got = p.pair_similarity(&q, GetFeatures::features(d)).unwrap();
        assert!(close(got, want), "{{B}} vs {:?}: {got} != {want}", d);
    }

    // Query {B, C}: D4 = (1 + 1)/2 = 1, D1 = (1 + 0)/2 = 0.5
    let q = s(&["B", "C"]);
    assert!(close(p.pair_similarity(&q, &s(&["B", "C"])).unwrap(), 1.0));
    assert!(close(p.pair_similarity(&q, &s(&["B"])).unwrap(), 0.5));

    // Ranking for {B, C}: D4 first, then D1, then D3 (C matches, B -> Root),
    // with D2 = (IC(A) + 0)/2 last.
    let patients = vec![Entity::new("P", q.clone())];
    let m = p.cross_similarity(&diseases, &patients).unwrap();
    let col: Vec<f64> = m.col(&"P".to_string()).unwrap().collect();
    assert!(close(col[0], 0.5));
    assert!(close(col[1], ic_a / 2.0));
    assert!(close(col[2], 0.5));
    assert!(close(col[3], 1.0));
}

// ---------------------------------------------------------------------------
// 2. Randomised comparison on random DAGs
// ---------------------------------------------------------------------------

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545F4914F6CDD1D)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

fn name(i: usize) -> String {
    format!("T{i}")
}

/// Random DAG: `n_roots` roots, every other term gets 1–3 parents among earlier terms.
fn random_dag(rng: &mut Rng, n: usize, n_roots: usize) -> MockOntology {
    let mut o = MockOntology::empty();
    for i in 0..n_roots {
        o.add_term(&name(i));
    }
    for i in n_roots..n {
        let k = 1 + rng.below(3);
        for _ in 0..k {
            let p = rng.below(i);
            o.add_relation(&name(p), &name(i));
        }
    }
    o
}

fn random_entities(rng: &mut Rng, prefix: &str, count: usize, n_terms: usize) -> Vec<Ent> {
    (0..count)
        .map(|i| {
            let k = 1 + rng.below(6);
            // duplicates allowed on purpose
            let feats: Vec<String> = (0..k).map(|_| name(rng.below(n_terms))).collect();
            Entity::new(format!("{prefix}{i}"), feats)
        })
        .collect()
}

fn feats(e: &Ent) -> &[String] {
    GetFeatures::features(e)
}

#[test]
fn random_dags_all_entry_points_match_literal_definition() {
    let mut rng = Rng(0x9E3779B97F4A7C15);
    let mut checked = 0usize;

    for round in 0..60 {
        let n_terms = 8 + rng.below(40);
        let n_roots = if round % 4 == 0 { 2 } else { 1 };
        let o = random_dag(&mut rng, n_terms, n_roots);

        let nd = 5 + rng.below(25);
        let np = 3 + rng.below(10);
        let diseases = random_entities(&mut rng, "D", nd, n_terms);
        let patients = random_entities(&mut rng, "P", np, n_terms);

        // IC over diseases + patients, so symmetric scores never meet a term
        // without IC (that case is tested separately below).
        let corpus: Vec<Ent> = diseases.iter().chain(&patients).cloned().collect();
        let ic =
            InformationContent::<String, MarginalIC>::marginal_ic::<String, _, _, _>(&corpus, &o)
                .unwrap();
        let ric = ref_ic(&o, &corpus);

        // IC table matches the literal definition, term by term.
        assert_eq!(
            ric.len(),
            (0..n_terms).filter(|i| ic.get(&name(*i)).is_some()).count()
        );
        for (t, v) in &ric {
            assert!(close(ic.get(t).unwrap(), *v), "IC({t}) round {round}");
        }

        let one = Phenomizer::new(o.clone(), copy_ic(&ic, &o, &corpus));
        let sym = Phenomizer::symmetric(o.clone(), copy_ic(&ic, &o, &corpus));

        let m1 = one.cross_similarity(&diseases, &patients).unwrap();
        let m2 = sym.cross_similarity(&diseases, &patients).unwrap();

        for d in &diseases {
            for q in &patients {
                let want1 = ref_one_sided(&o, &ric, feats(q), feats(d));
                let want2 = ref_sym(&o, &ric, feats(q), feats(d));
                assert!(close(
                    one.pair_similarity(feats(q), feats(d)).unwrap(),
                    want1
                ));
                assert!(close(
                    sym.pair_similarity(feats(q), feats(d)).unwrap(),
                    want2
                ));
                assert!(close(
                    m1.get(&d.entity_id_owned(), &q.entity_id_owned()).unwrap(),
                    want1
                ));
                assert!(close(
                    m2.get(&d.entity_id_owned(), &q.entity_id_owned()).unwrap(),
                    want2
                ));
                checked += 1;
            }
        }

        // Cohort path: always Eq. 2, diagonal left at 0.
        let cm = one.cohort_similarity(&corpus).unwrap();
        for (i, a) in corpus.iter().enumerate() {
            for (j, b) in corpus.iter().enumerate() {
                let got = cm.get(&a.entity_id_owned(), &b.entity_id_owned()).unwrap();
                let want = if i == j {
                    0.0
                } else {
                    ref_sym(&o, &ric, feats(a), feats(b))
                };
                assert!(close(got, want), "cohort ({i},{j}) round {round}");
            }
        }
    }
    assert!(checked > 1000, "only {checked} cells checked");
}

#[test]
fn query_terms_outside_the_disease_corpus_are_fine_one_sided() {
    // IC built from diseases only; patients use terms no disease has.
    let mut rng = Rng(42);
    for _ in 0..30 {
        let n_terms = 30;
        let o = random_dag(&mut rng, n_terms, 1);
        // diseases only use the first half of the terms
        let diseases = random_entities(&mut rng, "D", 15, n_terms / 2);
        let patients = random_entities(&mut rng, "P", 8, n_terms);
        let ic =
            InformationContent::<String, MarginalIC>::marginal_ic::<String, _, _, _>(&diseases, &o)
                .unwrap();
        let ric = ref_ic(&o, &diseases);
        let p = Phenomizer::new(o.clone(), ic);
        let m = p.cross_similarity(&diseases, &patients).unwrap();
        for d in &diseases {
            for q in &patients {
                let want = ref_one_sided(&o, &ric, feats(q), feats(d));
                assert!(close(p.pair_similarity(feats(q), feats(d)).unwrap(), want));
                assert!(close(
                    m.get(&d.entity_id_owned(), &q.entity_id_owned()).unwrap(),
                    want
                ));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Invariants
// ---------------------------------------------------------------------------

#[test]
fn invariants_hold_on_random_dags() {
    let mut rng = Rng(7);
    for _ in 0..40 {
        let n_terms = 10 + rng.below(30);
        let o = random_dag(&mut rng, n_terms, 1);
        let diseases = random_entities(&mut rng, "D", 20, n_terms);
        let ic =
            InformationContent::<String, MarginalIC>::marginal_ic::<String, _, _, _>(&diseases, &o)
                .unwrap();
        let p = Phenomizer::new(o.clone(), copy_ic(&ic, &o, &diseases));

        // Marginal IC never decreases from ancestor to descendant.
        for i in 0..n_terms {
            if let Some(v) = ic.get(&name(i)) {
                for a in o.get_ancestor_ids(&name(i)).unwrap() {
                    assert!(ic.get(a).unwrap() <= v + EPS);
                }
            }
        }

        for q_ent in &diseases {
            let q = feats(q_ent);
            let uq: BTreeSet<&String> = q.iter().collect();
            let mean_ic: f64 =
                uq.iter().map(|t| ic.get(*t).unwrap()).sum::<f64>() / uq.len() as f64;

            // Self-match equals the mean IC of the query and is the maximum.
            let self_score = p.pair_similarity(q, q).unwrap();
            assert!(close(self_score, mean_ic));

            for d in &diseases {
                let sc = p.pair_similarity(q, feats(d)).unwrap();
                assert!(sc >= 0.0);
                assert!(sc <= mean_ic + EPS, "score above mean IC of query");

                // Order and duplicates do not matter.
                let mut rev: Vec<String> = q.iter().rev().cloned().collect();
                rev.extend(q.iter().cloned());
                assert!(close(p.pair_similarity(&rev, feats(d)).unwrap(), sc));

                // Replacing a query term by one of its ancestors never raises the score.
                let t = &q[0];
                for a in o.get_ancestor_ids(t).unwrap() {
                    let mut q2: Vec<String> = q.to_vec();
                    for x in q2.iter_mut() {
                        if x == t {
                            *x = a.clone();
                        }
                    }
                    // Only meaningful when the replacement does not collapse into
                    // another query term (that changes |Q|).
                    if !q.contains(a) {
                        let sc2 = p.pair_similarity(&q2, feats(d)).unwrap();
                        assert!(sc2 <= sc + EPS, "ancestor raised score");
                    }
                }

                // Adding disease terms never lowers the one-sided score.
                let mut d2: Vec<String> = feats(d).to_vec();
                d2.push(name(rng.below(n_terms)));
                // only if the extra term has IC-bearing ancestors (always true: root)
                if d2.iter().all(|t| ic.get(t).is_some()) {
                    assert!(p.pair_similarity(q, &d2).unwrap() + EPS >= sc);
                }
            }
        }
    }
}

trait OwnedId {
    fn entity_id_owned(&self) -> String;
}
impl OwnedId for Ent {
    fn entity_id_owned(&self) -> String {
        IdentifyEntity::entity_id(self).clone()
    }
}

/// `InformationContent<_, MarginalIC>` is not `Clone` (derive adds `MarginalIC: Clone`),
/// so copy it term by term.
fn copy_ic(
    ic: &InformationContent<String, MarginalIC>,
    o: &MockOntology,
    corpus: &[Ent],
) -> InformationContent<String, MarginalIC> {
    let terms: BTreeSet<String> = corpus
        .iter()
        .flat_map(|e| feats(e).iter().flat_map(|t| anc_star(o, t)))
        .collect();
    InformationContent::new(terms.into_iter().filter_map(|t| ic.get(&t).map(|v| (t, v))))
}
