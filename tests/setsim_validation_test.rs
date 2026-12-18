//! Independent validation of `SetSim` + `InformationContent::delta_ic`
//! (integration test: public API only).
//!
//! Reference values are recomputed from literal set definitions (Coleman et al.
//! 2025, Eqs. 16–18 and §2.9) and compared against `pair_similarity`,
//! `cross_similarity` and `cohort_similarity`, for both parent aggregates and
//! all three normalisations.

use semper::entity::{Entity, Feature};
use semper::ic::{DeltaIC, InformationContent, MarginalIC, ParentAggregate};
use semper::ontology::error::OntologyError;
use semper::ontology::traits::{GetAncestorIDs, GetDirectAncestorIDs};
use semper::setsim::{SetSim, SetSimNormalization};
use semper::sim_matrix::{SimMatrix, SimilarityMatrix};
use semper::traits::{
    CohortSimilarity, CrossSimilarity, GetFeatures, GetTermID, IdentifyEntity, PairSimilarity,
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
fn names(f: &[F]) -> Vec<String> {
    f.iter().map(|x| x.term_id().clone()).collect()
}

#[derive(Clone, Default)]
struct Onto {
    parents: HashMap<String, Vec<String>>,
}

impl Onto {
    fn add_term(&mut self, t: &str) {
        self.parents.entry(t.to_string()).or_default();
    }
    fn add_relation(&mut self, parent: &str, child: &str) {
        self.add_term(parent);
        let ps = self.parents.entry(child.to_string()).or_default();
        if !ps.iter().any(|p| p == parent) {
            ps.push(parent.to_string());
        }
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

fn closure(o: &Onto, terms: &[F]) -> BTreeSet<String> {
    names(terms)
        .into_iter()
        .flat_map(|t| {
            let mut s: BTreeSet<String> = o.ancestors(&t).into_iter().cloned().collect();
            s.insert(t);
            s
        })
        .collect()
}

fn ref_marginal_ic(o: &Onto, corpus: &[Ent]) -> HashMap<String, f64> {
    let n = corpus.len() as f64;
    let mut c: HashMap<String, usize> = HashMap::new();
    for e in corpus {
        for t in closure(o, e.features()) {
            *c.entry(t).or_default() += 1;
        }
    }
    c.into_iter()
        .map(|(t, k)| (t, -(k as f64 / n).log2()))
        .collect()
}

/// Eq. 16 (mean) and the SORA approximation (max).
fn ref_delta(o: &Onto, ic: &HashMap<String, f64>, agg: ParentAggregate) -> HashMap<String, f64> {
    ic.iter()
        .map(|(t, v)| {
            let ps: Vec<f64> = o.parents[t].iter().map(|p| ic[p]).collect();
            let sub = if ps.is_empty() {
                0.0
            } else {
                match agg {
                    ParentAggregate::Mean => ps.iter().sum::<f64>() / ps.len() as f64,
                    ParentAggregate::Max => ps.iter().cloned().fold(f64::MIN, f64::max),
                }
            };
            (t.clone(), v - sub)
        })
        .collect()
}

fn info(d: &HashMap<String, f64>, s: &BTreeSet<String>) -> f64 {
    s.iter().map(|t| d[t]).sum()
}

fn ref_score(
    o: &Onto,
    d: &HashMap<String, f64>,
    norm: SetSimNormalization,
    a: &[F],
    b: &[F],
) -> f64 {
    let (ca, cb) = (closure(o, a), closure(o, b));
    let inter: BTreeSet<String> = ca.intersection(&cb).cloned().collect();
    let union: BTreeSet<String> = ca.union(&cb).cloned().collect();
    let i = info(d, &inter);
    match norm {
        SetSimNormalization::None => i,
        SetSimNormalization::Union => {
            let u = info(d, &union);
            if u == 0.0 { 0.0 } else { i / u }
        }
        SetSimNormalization::ReciprocalAverage => {
            let (ia, ib) = (info(d, &ca), info(d, &cb));
            if ia == 0.0 || ib == 0.0 {
                0.0
            } else {
                0.5 * (i / ia + i / ib)
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Random DAGs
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
        for _ in 0..1 + rng.below(max_parents) {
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

const AGGS: [ParentAggregate; 2] = [ParentAggregate::Mean, ParentAggregate::Max];
const NORMS: [SetSimNormalization; 3] = [
    SetSimNormalization::None,
    SetSimNormalization::Union,
    SetSimNormalization::ReciprocalAverage,
];

fn crate_delta(
    corpus: &[Ent],
    o: &Onto,
    agg: ParentAggregate,
) -> InformationContent<String, DeltaIC> {
    InformationContent::<String, MarginalIC>::marginal_ic::<String, _, _, _>(corpus, o)
        .unwrap()
        .delta_ic_with(o, agg)
        .unwrap()
}

#[test]
fn hand_computed_diamond() {
    //      R          E1 = {X}, E2 = {A}, E3 = {B}, E4 = {A, B}   (N = 4)
    //     / \         IC: R = 0, A = B = log2(4/3), X = 2
    //    A   B        ΔIC_mean(X) = 2 - log2(4/3),  ΔIC(A) = ΔIC(B) = log2(4/3)
    //     \ /
    //      X
    let mut o = Onto::default();
    for (p, c) in [("R", "A"), ("R", "B"), ("A", "X"), ("B", "X")] {
        o.add_relation(p, c);
    }
    let corpus = vec![
        Entity::new("E1", fs(&["X"])),
        Entity::new("E2", fs(&["A"])),
        Entity::new("E3", fs(&["B"])),
        Entity::new("E4", fs(&["A", "B"])),
    ];
    let l = (4.0f64 / 3.0).log2();
    let d = crate_delta(&corpus, &o, ParentAggregate::Mean);
    assert!(close(d.get("X").unwrap(), 2.0 - l));

    let ss = SetSim::new(o.clone(), d.clone());
    // {X} vs {X}: R + A + B + X = 2 + l (Phrank would give 2l + 2)
    assert!(close(
        ss.pair_similarity(&fs(&["X"]), &fs(&["X"])).unwrap(),
        2.0 + l
    ));
    assert!(close(
        ss.pair_similarity(&fs(&["X"]), &fs(&["A"])).unwrap(),
        l
    ));
    assert!(close(
        ss.pair_similarity(&fs(&["A"]), &fs(&["B"])).unwrap(),
        0.0
    ));

    let n = SetSim::normalized(o.clone(), d.clone());
    // {X} vs {A}: shared {R, A} = l, union {R, A, B, X} = 2 + l
    assert!(close(
        n.pair_similarity(&fs(&["X"]), &fs(&["A"])).unwrap(),
        l / (2.0 + l)
    ));

    let r = SetSim::reciprocal_average(o, d);
    // ½ (l / (2 + l) + l / l)
    assert!(close(
        r.pair_similarity(&fs(&["X"]), &fs(&["A"])).unwrap(),
        0.5 * (l / (2.0 + l) + 1.0)
    ));
}

#[test]
fn random_dags_all_entry_points_match_literal_definition() {
    let mut rng = Rng(0x5E75_1A20_2511_1700);
    let mut cells = 0;
    for round in 0..50 {
        let n_terms = 8 + rng.below(40);
        let o = random_dag(&mut rng, n_terms, if round % 4 == 0 { 2 } else { 1 }, 3);
        let (nd, np) = (5 + rng.below(20), 3 + rng.below(8));
        let diseases = random_entities(&mut rng, "D", nd, n_terms);
        let patients = random_entities(&mut rng, "P", np, n_terms);
        let corpus: Vec<Ent> = diseases.iter().chain(&patients).cloned().collect();
        let rmarg = ref_marginal_ic(&o, &corpus);

        for agg in AGGS {
            let rd = ref_delta(&o, &rmarg, agg);
            let d = crate_delta(&corpus, &o, agg);
            for (t, v) in &rd {
                assert!(
                    close(d.get(t).unwrap(), *v),
                    "ΔIC({t}) round {round} {agg:?}"
                );
                assert!(*v >= -EPS, "negative ΔIC({t}) = {v}");
            }
            assert_eq!(
                rd.len(),
                (0..n_terms).filter(|i| d.get(&name(*i)).is_some()).count()
            );

            for norm in NORMS {
                let p = SetSim::with_normalization(o.clone(), d.clone(), norm);
                let m = p.cross_similarity(&diseases, &patients).unwrap();
                for dd in &diseases {
                    for q in &patients {
                        let want = ref_score(&o, &rd, norm, q.features(), dd.features());
                        assert!(close(
                            p.pair_similarity(q.features(), dd.features()).unwrap(),
                            want
                        ));
                        assert!(close(
                            p.pair_similarity(dd.features(), q.features()).unwrap(),
                            want
                        ));
                        assert!(close(m.get(dd.entity_id(), q.entity_id()).unwrap(), want));
                        cells += 1;
                    }
                }
                let cm: SimMatrix<String> = p.cohort_similarity(&corpus).unwrap();
                for (i, a) in corpus.iter().enumerate() {
                    for (j, b) in corpus.iter().enumerate() {
                        let want = if i == j {
                            0.0
                        } else {
                            ref_score(&o, &rd, norm, a.features(), b.features())
                        };
                        assert!(
                            close(cm.get(a.entity_id(), b.entity_id()).unwrap(), want),
                            "cohort ({i},{j}) {agg:?} {norm:?}"
                        );
                    }
                }
            }
        }
    }
    assert!(cells > 3000, "{cells}");
}

// ---------------------------------------------------------------------------
// Invariants
// ---------------------------------------------------------------------------

#[test]
fn on_trees_setsim_self_similarity_telescopes_to_marginal_ic() {
    // One parent per term: Σ_{φ ∈ anc*(t)} ΔIC(φ) = IC(t), under either aggregate.
    let mut rng = Rng(17);
    for _ in 0..40 {
        let n_terms = 10 + rng.below(40);
        let o = random_dag(&mut rng, n_terms, 1, 1);
        let corpus = random_entities(&mut rng, "E", 25, n_terms);
        let rmarg = ref_marginal_ic(&o, &corpus);
        for agg in AGGS {
            let p = SetSim::new(o.clone(), crate_delta(&corpus, &o, agg));
            for (t, ic) in &rmarg {
                let one = fs(&[t.as_str()]);
                assert!(close(p.pair_similarity(&one, &one).unwrap(), *ic));
            }
        }
    }
}

#[test]
fn invariants_hold_on_random_dags() {
    let mut rng = Rng(23);
    for _ in 0..30 {
        let n_terms = 10 + rng.below(30);
        let o = random_dag(&mut rng, n_terms, 1, 3);
        let corpus = random_entities(&mut rng, "E", 20, n_terms);

        let mean = crate_delta(&corpus, &o, ParentAggregate::Mean);
        let max = crate_delta(&corpus, &o, ParentAggregate::Max);
        for i in 0..n_terms {
            if let (Some(a), Some(b)) = (mean.get(&name(i)), max.get(&name(i))) {
                assert!(b <= a + EPS, "max ΔIC above mean ΔIC");
            }
        }

        for agg in AGGS {
            let d = crate_delta(&corpus, &o, agg);
            let plain = SetSim::new(o.clone(), d.clone());
            let union = SetSim::normalized(o.clone(), d.clone());
            let ra = SetSim::reciprocal_average(o.clone(), d);
            for a in &corpus {
                let (fa, self_a) = (
                    a.features(),
                    plain.pair_similarity(a.features(), a.features()).unwrap(),
                );
                if self_a > EPS {
                    assert!(close(union.pair_similarity(fa, fa).unwrap(), 1.0));
                    assert!(close(ra.pair_similarity(fa, fa).unwrap(), 1.0));
                }
                for b in &corpus {
                    let fb = b.features();
                    let s = plain.pair_similarity(fa, fb).unwrap();
                    let n = union.pair_similarity(fa, fb).unwrap();
                    let r = ra.pair_similarity(fa, fb).unwrap();
                    assert!(s >= -EPS && s <= self_a + EPS);
                    assert!((-EPS..=1.0 + EPS).contains(&n));
                    assert!((-EPS..=1.0 + EPS).contains(&r));
                    // the union is never smaller than either side
                    assert!(n <= r + EPS);
                    assert!(close(s, plain.pair_similarity(fb, fa).unwrap()));
                    assert!(close(n, union.pair_similarity(fb, fa).unwrap()));
                    assert!(close(r, ra.pair_similarity(fb, fa).unwrap()));
                    // order and duplicates don't matter
                    let mut shuffled: Vec<F> = fa.iter().rev().cloned().collect();
                    shuffled.extend(fa.iter().cloned());
                    assert!(close(union.pair_similarity(&shuffled, fb).unwrap(), n));
                    // adding terms never lowers un-normalised SetSim
                    let mut a2 = fa.to_vec();
                    a2.extend(corpus[rng.below(corpus.len())].features().iter().cloned());
                    assert!(plain.pair_similarity(&a2, fb).unwrap() + EPS >= s);
                }
            }
        }
    }
}
