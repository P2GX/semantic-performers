//! Independent validation of `Phrank` + `InformationContent::conditional_ic`
//! (integration test: public API only).
//!
//! Reference values are recomputed from literal set definitions and compared
//! against `pair_similarity`, `cross_similarity` and `cohort_similarity`.
//!
//! Multi-parent terms: the default `ParentRule::AnyParent` divides by the entities
//! annotated with at least one direct parent (union), as in the Phrank paper
//! (Jagadeesh et al. 2019, Fig. 1a, Methods) and the authors' `phrank` package;
//! `ParentRule::AllParents` uses the intersection. The reference implements both
//! and every check runs under both rules.

use semper::entity::{Entity, Feature};
use semper::error::SemperError;
use semper::ic::{ConditionalIC, InformationContent, MarginalIC, ParentRule};
use semper::ontology::error::OntologyError;
use semper::ontology::traits::{GetAncestorIDs, GetDirectAncestorIDs};
use semper::phrank::Phrank;
use semper::sim_matrix::{SimMatrix, SimilarityMatrix};
use semper::traits::{
    CohortSimilarity, CrossSimilarity, GetFeatures, IdentifyEntity, PairSimilarity,
};
use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};

type F = Feature<String>;
type Ent = Entity<String, F>;
const EPS: f64 = 1e-9;

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() < EPS
}
fn fs(v: &[&str]) -> Vec<F> {
    v.iter().map(|x| Feature::new(x.to_string())).collect()
}
fn ent(id: &str, terms: &[&str]) -> Ent {
    Entity::new(id, fs(terms))
}
fn feats(e: &Ent) -> &[F] {
    e.features()
}
fn names(f: &[F]) -> Vec<String> {
    f.iter()
        .map(|x| semper::traits::GetTermID::term_id(x).clone())
        .collect()
}
fn id(e: &Ent) -> String {
    e.entity_id().clone()
}

// ---------------------------------------------------------------------------
// Minimal ontology (the crate's MockOntology is crate-private)
// ---------------------------------------------------------------------------

#[derive(Clone, Default)]
struct Onto {
    parents: HashMap<String, Vec<String>>,
}

impl Onto {
    fn from_edges(edges: &[(&str, &str)]) -> Self {
        let mut o = Onto::default();
        for (p, c) in edges {
            o.add_relation(p, c);
        }
        o
    }
    fn add_relation(&mut self, parent: &str, child: &str) {
        self.parents.entry(parent.to_string()).or_default();
        let ps = self.parents.entry(child.to_string()).or_default();
        if !ps.iter().any(|p| p == parent) {
            ps.push(parent.to_string());
        }
    }
    fn add_term(&mut self, t: &str) {
        self.parents.entry(t.to_string()).or_default();
    }
    fn ancestors<'a>(&'a self, t: &String) -> Vec<&'a String> {
        let mut seen: HashSet<&String> = HashSet::new();
        let mut q: VecDeque<&String> = self.parents.get(t).into_iter().flatten().collect();
        let mut out = Vec::new();
        while let Some(x) = q.pop_front() {
            if seen.insert(x) {
                out.push(x);
                q.extend(self.parents.get(x).into_iter().flatten());
            }
        }
        out
    }
}

impl GetAncestorIDs for Onto {
    type TermID = String;
    fn get_ancestor_ids(
        &self,
        id: &String,
    ) -> Result<impl Iterator<Item = &String>, OntologyError> {
        Ok(self.ancestors(id).into_iter())
    }
}

impl GetDirectAncestorIDs for Onto {
    type TermID = String;
    fn get_direct_ancestor_ids(
        &self,
        id: &String,
    ) -> Result<impl Iterator<Item = &String>, OntologyError> {
        Ok(self.parents.get(id).into_iter().flatten())
    }
}

// ---------------------------------------------------------------------------
// Reference implementation
// ---------------------------------------------------------------------------

fn anc_star(o: &Onto, t: &str) -> BTreeSet<String> {
    let t = t.to_string();
    let mut s: BTreeSet<String> = o.ancestors(&t).into_iter().cloned().collect();
    s.insert(t);
    s
}

fn closure(o: &Onto, terms: &[F]) -> BTreeSet<String> {
    names(terms).iter().flat_map(|t| anc_star(o, t)).collect()
}

fn ref_conditional_ic(o: &Onto, corpus: &[Ent], rule: ParentRule) -> HashMap<String, f64> {
    let n = corpus.len();
    let mut g: HashMap<String, BTreeSet<usize>> = HashMap::new();
    for (i, e) in corpus.iter().enumerate() {
        for t in closure(o, feats(e)) {
            g.entry(t).or_default().insert(i);
        }
    }
    let mut ic = HashMap::new();
    for (t, members) in &g {
        let parents = &o.parents[t];
        let denom = if parents.is_empty() {
            n
        } else {
            let sets: Vec<&BTreeSet<usize>> = parents.iter().map(|p| &g[p]).collect();
            match rule {
                ParentRule::AllParents => (0..n)
                    .filter(|i| sets.iter().all(|s| s.contains(i)))
                    .count(),
                ParentRule::AnyParent => (0..n)
                    .filter(|i| sets.iter().any(|s| s.contains(i)))
                    .count(),
            }
        };
        ic.insert(t.clone(), -(members.len() as f64 / denom as f64).log2());
    }
    ic
}

fn ref_marginal_ic(o: &Onto, corpus: &[Ent]) -> HashMap<String, f64> {
    let n = corpus.len() as f64;
    let mut c: HashMap<String, usize> = HashMap::new();
    for e in corpus {
        for t in closure(o, feats(e)) {
            *c.entry(t).or_default() += 1;
        }
    }
    c.into_iter()
        .map(|(t, k)| (t, -(k as f64 / n).log2()))
        .collect()
}

/// Phrank(A, B) = Σ_{φ ∈ anc*(A) ∩ anc*(B)} IC(φ | pa(φ))
fn ref_phrank(o: &Onto, ic: &HashMap<String, f64>, a: &[F], b: &[F]) -> f64 {
    closure(o, a)
        .intersection(&closure(o, b))
        .map(|t| ic[t])
        .sum()
}

/// The crate's default rule.
fn crate_cic(corpus: &[Ent], o: &Onto) -> InformationContent<String, ConditionalIC> {
    InformationContent::<String, ConditionalIC>::conditional_ic::<String, _, _, _>(corpus, o)
        .unwrap()
}

fn crate_cic_with(
    corpus: &[Ent],
    o: &Onto,
    rule: ParentRule,
) -> InformationContent<String, ConditionalIC> {
    InformationContent::<String, ConditionalIC>::conditional_ic_with_rule::<String, _, _, _>(
        corpus, o, rule,
    )
    .unwrap()
}

// ---------------------------------------------------------------------------
// 1. Hand-computed diamond
// ---------------------------------------------------------------------------
//
//        R
//       / \
//      A   B
//       \ /
//        X
//
// E1 = {X}, E2 = {A}, E3 = {B}, E4 = {A, B}   (N = 4)
// G_R = 4, G_A = {E1,E2,E4} = 3, G_B = {E1,E3,E4} = 3, G_X = {E1} = 1
// G_A ∪ G_B = 4,  G_A ∩ G_B = {E1,E4} = 2
// IC(R) = 0, IC(A) = IC(B) = log2(4/3)
// IC(X) = log2(4/1) = 2 (any parent, default)  |  log2(2/1) = 1 (all parents)

fn diamond() -> (Onto, Vec<Ent>) {
    let o = Onto::from_edges(&[("R", "A"), ("R", "B"), ("A", "X"), ("B", "X")]);
    let corpus = vec![
        ent("E1", &["X"]),
        ent("E2", &["A"]),
        ent("E3", &["B"]),
        ent("E4", &["A", "B"]),
    ];
    (o, corpus)
}

#[test]
fn hand_computed_diamond() {
    let (o, corpus) = diamond();
    let ic = crate_cic(&corpus, &o);
    let l43 = (4.0f64 / 3.0).log2();
    assert!(close(ic.get("R").unwrap(), 0.0));
    assert!(close(ic.get("A").unwrap(), l43));
    assert!(close(ic.get("B").unwrap(), l43));
    assert!(close(ic.get("X").unwrap(), 2.0)); // any parent: 1 / |G_A ∪ G_B| = 1/4

    let p = Phrank::new(o.clone(), crate_cic(&corpus, &o));
    // {X} vs {X}: R + A + B + X
    assert!(close(
        p.pair_similarity(&fs(&["X"]), &fs(&["X"])).unwrap(),
        2.0 * l43 + 2.0
    ));
    // {X} vs {A}: shared closure {R, A}
    assert!(close(
        p.pair_similarity(&fs(&["X"]), &fs(&["A"])).unwrap(),
        l43
    ));
    // {A} vs {B}: only the root, IC 0
    assert!(close(
        p.pair_similarity(&fs(&["A"]), &fs(&["B"])).unwrap(),
        0.0
    ));
    // {X} vs {A, B}: {R, A, B}
    assert!(close(
        p.pair_similarity(&fs(&["X"]), &fs(&["A", "B"])).unwrap(),
        2.0 * l43
    ));

    let p_all = Phrank::new(
        o.clone(),
        crate_cic_with(&corpus, &o, ParentRule::AllParents),
    );
    assert!(close(
        p_all.pair_similarity(&fs(&["X"]), &fs(&["X"])).unwrap(),
        2.0 * l43 + 1.0
    ));
}

#[test]
fn default_rule_is_the_published_union() {
    let (o, corpus) = diamond();
    let any = ref_conditional_ic(&o, &corpus, ParentRule::AnyParent);
    let all = ref_conditional_ic(&o, &corpus, ParentRule::AllParents);
    assert!(close(any["X"], 2.0));
    assert!(close(all["X"], 1.0));
    assert_eq!(ParentRule::default(), ParentRule::AnyParent);
    assert!(close(crate_cic(&corpus, &o).get("X").unwrap(), any["X"]));
    assert!(close(
        crate_cic_with(&corpus, &o, ParentRule::AnyParent)
            .get("X")
            .unwrap(),
        any["X"]
    ));
    assert!(close(
        crate_cic_with(&corpus, &o, ParentRule::AllParents)
            .get("X")
            .unwrap(),
        all["X"]
    ));
}

// ---------------------------------------------------------------------------
// 2. Random DAGs: every entry point against the literal definition
// ---------------------------------------------------------------------------

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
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
fn random_dag(rng: &mut Rng, n: usize, n_roots: usize, max_parents: usize) -> Onto {
    let mut o = Onto::default();
    for i in 0..n_roots {
        o.add_term(&name(i));
    }
    for i in n_roots..n {
        let k = 1 + rng.below(max_parents);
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
            let f: Vec<F> = (0..k)
                .map(|_| Feature::new(name(rng.below(n_terms))))
                .collect();
            Entity::new(format!("{prefix}{i}"), f)
        })
        .collect()
}

const RULES: [ParentRule; 2] = [ParentRule::AnyParent, ParentRule::AllParents];

#[test]
fn random_dags_all_entry_points_match_literal_definition() {
    let mut rng = Rng(0xA5A5_1234_5678_9ABC);
    let mut cells = 0;
    for round in 0..60 {
        let n_terms = 8 + rng.below(40);
        let o = random_dag(&mut rng, n_terms, if round % 4 == 0 { 2 } else { 1 }, 3);
        let nd = 5 + rng.below(25);
        let np = 3 + rng.below(10);
        let diseases = random_entities(&mut rng, "D", nd, n_terms);
        let patients = random_entities(&mut rng, "P", np, n_terms);
        let corpus: Vec<Ent> = diseases.iter().chain(&patients).cloned().collect();

        for rule in RULES {
            let ric = ref_conditional_ic(&o, &corpus, rule);
            let ic = crate_cic_with(&corpus, &o, rule);
            for (t, v) in &ric {
                assert!(
                    close(ic.get(t).unwrap(), *v),
                    "IC({t}) round {round} {rule:?}"
                );
                assert!(*v >= 0.0);
            }
            assert_eq!(
                ric.len(),
                (0..n_terms).filter(|i| ic.get(&name(*i)).is_some()).count()
            );

            let p = Phrank::new(o.clone(), crate_cic_with(&corpus, &o, rule));
            let m = p.cross_similarity(&diseases, &patients).unwrap();
            for d in &diseases {
                for q in &patients {
                    let want = ref_phrank(&o, &ric, feats(q), feats(d));
                    assert!(close(p.pair_similarity(feats(q), feats(d)).unwrap(), want));
                    assert!(close(p.pair_similarity(feats(d), feats(q)).unwrap(), want));
                    assert!(close(m.get(&id(d), &id(q)).unwrap(), want));
                    cells += 1;
                }
            }
            let cm: SimMatrix<String> = p.cohort_similarity(&corpus).unwrap();
            for (i, a) in corpus.iter().enumerate() {
                for (j, b) in corpus.iter().enumerate() {
                    let want = if i == j {
                        0.0
                    } else {
                        ref_phrank(&o, &ric, feats(a), feats(b))
                    };
                    assert!(
                        close(cm.get(&id(a), &id(b)).unwrap(), want),
                        "cohort ({i},{j}) {rule:?}"
                    );
                }
            }
        }
    }
    assert!(cells > 2000);
}

// ---------------------------------------------------------------------------
// 3. Invariants
// ---------------------------------------------------------------------------

#[test]
fn on_trees_conditional_ic_telescopes_to_marginal_ic() {
    // With one parent per term, Σ_{φ ∈ anc*(t)} IC(φ | pa(φ)) = -log2(|G_t| / |G|),
    // so Phrank({t}, {t}) must equal the marginal IC of t, under either rule.
    let mut rng = Rng(99);
    for _ in 0..40 {
        let n_terms = 10 + rng.below(40);
        let o = random_dag(&mut rng, n_terms, 1, 1);
        let corpus = random_entities(&mut rng, "E", 25, n_terms);
        let marg =
            InformationContent::<String, MarginalIC>::marginal_ic::<String, _, _, _>(&corpus, &o)
                .unwrap();
        let rmarg = ref_marginal_ic(&o, &corpus);
        for rule in RULES {
            let p = Phrank::new(o.clone(), crate_cic_with(&corpus, &o, rule));
            for t in rmarg.keys() {
                let one = fs(&[t.as_str()]);
                assert!(close(
                    p.pair_similarity(&one, &one).unwrap(),
                    marg.get(t).unwrap()
                ));
            }
        }
    }
}

#[test]
fn invariants_hold_on_random_dags() {
    let mut rng = Rng(5);
    for _ in 0..40 {
        let n_terms = 10 + rng.below(30);
        let o = random_dag(&mut rng, n_terms, 1, 3);
        let corpus = random_entities(&mut rng, "E", 20, n_terms);
        for rule in RULES {
            let p = Phrank::new(o.clone(), crate_cic_with(&corpus, &o, rule));
            for a in &corpus {
                let self_a = p.pair_similarity(feats(a), feats(a)).unwrap();
                for b in &corpus {
                    let ab = p.pair_similarity(feats(a), feats(b)).unwrap();
                    assert!(ab >= 0.0);
                    // symmetric
                    assert!(close(ab, p.pair_similarity(feats(b), feats(a)).unwrap()));
                    // bounded by self-similarity
                    assert!(ab <= self_a + EPS);
                    // order and duplicates don't matter
                    let mut shuffled: Vec<F> = feats(a).iter().rev().cloned().collect();
                    shuffled.extend(feats(a).iter().cloned());
                    assert!(close(p.pair_similarity(&shuffled, feats(b)).unwrap(), ab));
                    // adding corpus terms to one side never lowers the score
                    let mut a2 = feats(a).to_vec();
                    a2.extend(feats(&corpus[rng.below(corpus.len())]).iter().cloned());
                    assert!(p.pair_similarity(&a2, feats(b)).unwrap() + EPS >= ab);
                    // replacing a term by an ancestor never raises the score
                    let t = names(&feats(a)[..1]).remove(0);
                    for anc in o.ancestors(&t) {
                        let a3: Vec<F> = names(feats(a))
                            .into_iter()
                            .map(|x| Feature::new(if x == t { anc.clone() } else { x }))
                            .collect();
                        assert!(p.pair_similarity(&a3, feats(b)).unwrap() <= ab + EPS);
                    }
                }
            }
        }
    }
}

#[test]
fn shared_term_outside_the_ic_corpus_is_an_error() {
    // IC built from the diamond corpus; Y is a valid but unannotated term.
    // The authors' package scores such a term as 0; this crate returns
    // MissingInformationContent, so a patient-patient cohort matrix fails.
    let (mut o, corpus) = diamond();
    o.add_relation("X", "Y");
    let p = Phrank::new(o.clone(), crate_cic(&corpus, &o));
    let r = p.pair_similarity(&fs(&["Y"]), &fs(&["Y"]));
    assert!(matches!(r, Err(SemperError::MissingInformationContent(_))));
    let patients = vec![ent("P1", &["Y"]), ent("P2", &["Y"])];
    let cm: Result<SimMatrix<String>, _> = p.cohort_similarity(&patients);
    assert!(cm.is_err());
    // against a disease it is fine: Y is not in the disease's closure
    assert!(p.pair_similarity(&fs(&["Y"]), &fs(&["X"])).is_ok());
}
