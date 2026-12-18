//! Phenomizer: ontological similarity search (OSS) after Köhler et al. (2009),
//! *Clinical diagnostics in human genetics with semantic similarity searches in
//! ontologies*, Am. J. Hum. Genet. 85:457–464.
//!
//! # Score
//!
//! The similarity of a query `Q` (e.g. a patient) to a disease `D` is the average,
//! over the query terms, of the best match among the disease terms, where a match
//! is scored by the information content of the most informative common ancestor
//! (MICA, Resnik):
//!
//! ```text
//! sim(Q → D) = 1/|Q| · Σ_{t1 ∈ Q} max_{t2 ∈ D} IC(MICA(t1, t2))        (Eq. 1)
//! sim_sym(Q, D) = ½ · sim(Q → D) + ½ · sim(D → Q)                     (Eq. 2)
//! ```
//!
//! `Q` and `D` are sets, as in the paper: a term listed twice counts once.
//! An empty query scores `0.0`. A query term that shares no ancestor with the
//! disease (only possible in an ontology with several roots) contributes `0.0`.
//!
//! The paper uses the natural logarithm for IC; this crate uses `log2`. That scales
//! every score by the same constant (1/ln 2), so rankings are unchanged.
//!
//! # Evaluation
//!
//! `max_{t2 ∈ D} IC(MICA(t1, t2))` is evaluated as the largest IC among the terms
//! that are both in `anc*(t1)` (`t1` and its ancestors) and in the annotation
//! closure of `D`: every common ancestor of `t1` and some `t2 ∈ D` lies in that
//! intersection, and every term in it is a common ancestor of `t1` and some
//! `t2 ∈ D`. This avoids comparing every query term with every disease term.
//!
//! # Which equation is used where
//!
//! * [`PairSimilarity`] and [`CrossSimilarity`] use the score chosen at
//!   construction: [`Phenomizer::new`] gives Eq. 1 (the paper's main method),
//!   [`Phenomizer::symmetric`] gives Eq. 2.
//! * [`CohortSimilarity`] always uses Eq. 2, because [`SimMatrix`] stores one
//!   triangle and therefore cannot hold an asymmetric score.
//!
//! The Monte Carlo p-values of the paper (OSS-PV) are in [`p_values`].

pub mod p_values;

use crate::error::SemperError;
use crate::ic::{InformationContent, MarginalIC};
use crate::ontology::traits::GetAncestorIDs;
use crate::sim_matrix::{RectSimMatrix, SimMatrix};
use crate::traits::{
    CohortSimilarity, CrossSimilarity, GetFeatures, GetTermID, IdentifyEntity, PairSimilarity,
};
use crate::utils::closed_entity::ClosedEntity;
use crate::utils::closure_cache::ClosureCache;
use crate::utils::cohort_similarity_computer::CohortSimilarityComputer;
use crate::utils::cross_similarity_computer::CrossSimilarityComputer;
use crate::utils::deduplicate::deduplicate;
use crate::utils::term_numbers::TermNumbers;
use foldhash::HashSet as FoldHashSet;
use foldhash::HashSetExt;
use std::fmt::Debug;
use std::hash::Hash;
use std::iter::once;

/// Which of the paper's two scores to compute.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PhenomizerScore {
    /// `sim(Q → D)`, Eq. 1: how well each query term is explained by the disease.
    /// Extra disease terms are not penalised.
    #[default]
    OneSided,
    /// `½ · sim(Q → D) + ½ · sim(D → Q)`, Eq. 2.
    Symmetric,
}

pub struct Phenomizer<O: GetAncestorIDs> {
    ontology: O,
    ic: InformationContent<O::TermID, MarginalIC>,
    score: PhenomizerScore,
}

impl<O: GetAncestorIDs> Phenomizer<O> {
    /// One-sided Phenomizer (Eq. 1), as evaluated in the paper.
    pub fn new(ontology: O, ic: InformationContent<O::TermID, MarginalIC>) -> Self {
        Self::with_score(ontology, ic, PhenomizerScore::OneSided)
    }

    /// Symmetric Phenomizer (Eq. 2).
    pub fn symmetric(ontology: O, ic: InformationContent<O::TermID, MarginalIC>) -> Self {
        Self::with_score(ontology, ic, PhenomizerScore::Symmetric)
    }

    pub fn with_score(
        ontology: O,
        ic: InformationContent<O::TermID, MarginalIC>,
        score: PhenomizerScore,
    ) -> Self {
        Phenomizer {
            ontology,
            ic,
            score,
        }
    }

    pub fn score(&self) -> PhenomizerScore {
        self.score
    }

    /// `sim(Q → D)` on raw term IDs. `query` must already be free of duplicates.
    fn one_sided(&self, query: &[&O::TermID], disease: &[&O::TermID]) -> Result<f64, SemperError>
    where
        O::TermID: Debug + Eq + Hash,
    {
        if query.is_empty() {
            return Ok(0.0);
        }

        let mut disease_closure: FoldHashSet<&O::TermID> =
            FoldHashSet::with_capacity(disease.len() * 8);
        for &t in disease {
            disease_closure.insert(t);
            disease_closure.extend(self.ontology.get_ancestor_ids(t)?);
        }

        let mut total = 0.0;
        for &t in query {
            let mut best: Option<f64> = None;
            for a in once(t).chain(self.ontology.get_ancestor_ids(t)?) {
                if disease_closure.contains(a) {
                    let ic = self
                        .ic
                        .get(a)
                        .ok_or_else(|| SemperError::MissingInformationContent(format!("{a:?}")))?;
                    best = Some(best.map_or(ic, |b| b.max(ic)));
                }
            }
            total += best.unwrap_or(0.0);
        }

        Ok(total / query.len() as f64)
    }

    /// Numbers an entity's terms and builds its [`ClosedEntity`].
    ///
    /// The closure vector holds two kinds of entries, kept apart by [`QUERY_BIT`]:
    /// the plain numbers of every term in the annotation closure, followed (after
    /// sorting) by the numbers of the annotated terms themselves with `QUERY_BIT`
    /// set. `term_ancestors[n]` receives `anc*(n)`, sorted, for every annotated
    /// term `n`.
    fn close<'a, E, ID>(
        &'a self,
        entity: &'a E,
        numbers: &mut TermNumbers<'a, O::TermID>,
        closure_cache: &mut ClosureCache<'a, <O as GetAncestorIDs>::TermID, O>,
        term_ancestors: &mut Vec<Box<[u32]>>,
    ) -> Result<ClosedEntity<'a, ID>, SemperError>
    where
        E: IdentifyEntity<ID> + GetFeatures,
        E::Feature: GetTermID<O::TermID>,
        <O as GetAncestorIDs>::TermID: Eq + Hash + Clone,
    {
        let features = entity.features();
        let mut closure: Vec<u32> = Vec::with_capacity(features.len() * 9);

        for f in features.iter() {
            let t_id = f.term_id();
            let ancestors = closure_cache.get_or_add_ancestors(t_id)?;

            let mut anc: Vec<u32> = ancestors
                .iter()
                .chain(once(&t_id))
                .map(|tc| numbers.number(tc))
                .collect();
            anc.sort_unstable();
            anc.dedup();

            let t_num = numbers.number(t_id);
            assert!(
                t_num < QUERY_BIT,
                "Phenomizer supports at most 2^31 distinct terms"
            );

            closure.extend_from_slice(&anc);
            closure.push(t_num | QUERY_BIT);

            let idx = t_num as usize;
            if term_ancestors.len() <= idx {
                term_ancestors.resize_with(idx + 1, Default::default);
            }
            if term_ancestors[idx].is_empty() {
                term_ancestors[idx] = anc.into_boxed_slice();
            }
        }

        closure.sort_unstable();
        closure.dedup();

        Ok(ClosedEntity::new(entity.entity_id(), closure))
    }
}

/// `features_a` is the query `Q`, `features_b` the disease `D`.
impl<O, F> PairSimilarity<F> for Phenomizer<O>
where
    F: GetTermID<O::TermID>,
    O::TermID: Debug + Eq + Hash,
    O: GetAncestorIDs,
{
    fn pair_similarity(&self, features_a: &[F], features_b: &[F]) -> Result<f64, SemperError> {
        let query = deduplicate(features_a);
        let disease = deduplicate(features_b);

        match self.score {
            PhenomizerScore::OneSided => self.one_sided(&query, &disease),
            PhenomizerScore::Symmetric => {
                Ok(0.5 * self.one_sided(&query, &disease)?
                    + 0.5 * self.one_sided(&disease, &query)?)
            }
        }
    }
}

/// Always symmetric (Eq. 2): [`SimMatrix`] stores one triangle, so it cannot
/// represent `sim(Q → D) != sim(D → Q)`.
impl<ID, E, O> CohortSimilarity<ID, E> for Phenomizer<O>
where
    E: IdentifyEntity<ID> + GetFeatures + Sync,
    E::Feature: GetTermID<O::TermID>,
    O::TermID: Hash + Eq + Sync + Debug + Clone,
    O: GetAncestorIDs + Sync,
    ID: Clone + Eq + Hash + Sync,
{
    fn cohort_similarity(&self, cohort: &[E]) -> Result<SimMatrix<ID>, SemperError> {
        let mut numbers = TermNumbers::default();
        let mut closure_cache = ClosureCache::new(cohort.len(), &self.ontology);
        let mut term_ancestors = Vec::new();

        let closed_cohort: Vec<ClosedEntity<ID>> = cohort
            .iter()
            .map(|e| self.close(e, &mut numbers, &mut closure_cache, &mut term_ancestors))
            .collect::<Result<_, _>>()?;

        let overlap = self.overlap(numbers, term_ancestors, PhenomizerScore::Symmetric);
        let csm = CohortSimilarityComputer::new(&overlap);
        csm.cohort_similarity(closed_cohort.as_slice())
    }
}

/// Rows are `diseases` (`D`), columns are `cohort` entities (`Q`, e.g. patients).
/// With [`PhenomizerScore::OneSided`] each cell is `sim(patient → disease)`.
impl<ID, E, O, E2, F> CrossSimilarity<ID, E2, E> for Phenomizer<O>
where
    E: IdentifyEntity<ID> + GetFeatures<Feature = F> + Sync,
    E2: IdentifyEntity<ID> + GetFeatures<Feature = F> + Sync,
    F: GetTermID<O::TermID> + Sync,
    O::TermID: Hash + Eq + Sync + Debug + Clone,
    O: GetAncestorIDs + Sync,
    ID: Clone + Eq + Hash + Sync,
{
    fn cross_similarity(
        &self,
        diseases: &[E2],
        cohort: &[E],
    ) -> Result<RectSimMatrix<ID>, SemperError> {
        let mut numbers = TermNumbers::default();
        let mut closure_cache: ClosureCache<'_, O::TermID, _> =
            ClosureCache::new(diseases.len().max(cohort.len()), &self.ontology);
        let mut term_ancestors = Vec::new();

        let closed_diseases: Vec<ClosedEntity<ID>> = diseases
            .iter()
            .map(|d| self.close(d, &mut numbers, &mut closure_cache, &mut term_ancestors))
            .collect::<Result<_, _>>()?;

        let closed_cohort: Vec<ClosedEntity<ID>> = cohort
            .iter()
            .map(|e| self.close(e, &mut numbers, &mut closure_cache, &mut term_ancestors))
            .collect::<Result<_, _>>()?;

        let overlap = self.overlap(numbers, term_ancestors, self.score);
        let csc = CrossSimilarityComputer::new(&overlap);
        csc.cross_similarity(closed_diseases.as_slice(), closed_cohort.as_slice())
    }
}

impl<O: GetAncestorIDs> Phenomizer<O> {
    fn overlap<'a>(
        &'a self,
        numbers: TermNumbers<'a, O::TermID>,
        mut term_ancestors: Vec<Box<[u32]>>,
        score: PhenomizerScore,
    ) -> MicaOverlap<'a, O::TermID>
    where
        O::TermID: Eq + Hash,
    {
        let terms = numbers.terms_by_number();
        let n_terms = terms.len();
        let ic = terms.iter().map(|term| self.ic.get(*term)).collect();

        term_ancestors.resize_with(n_terms, Default::default);
        MicaOverlap {
            ic,
            terms,
            term_ancestors,
            score,
        }
    }
}

/// Marks the numbers of an entity's annotated terms inside its closure vector.
/// Plain term numbers are always below it, so a sorted closure vector is the
/// annotation closure followed by the annotated terms.
const QUERY_BIT: u32 = 1 << 31;

#[inline]
fn split_closed(v: &[u32]) -> (&[u32], &[u32]) {
    v.split_at(v.partition_point(|&x| x < QUERY_BIT))
}

struct MicaOverlap<'a, TID> {
    /// IC by term number.
    ic: Vec<Option<f64>>,
    /// Term ID by term number, for error messages.
    terms: Vec<&'a TID>,
    /// `anc*(t)` by term number, sorted; empty for terms never annotated directly.
    term_ancestors: Vec<Box<[u32]>>,
    score: PhenomizerScore,
}

impl<T: Debug> MicaOverlap<'_, T> {
    /// `sim(Q → D)` from `Q`'s annotated terms (with `QUERY_BIT`) and `D`'s sorted
    /// closure.
    fn one_sided(&self, query_terms: &[u32], disease_closure: &[u32]) -> Result<f64, SemperError> {
        if query_terms.is_empty() {
            return Ok(0.0);
        }

        let mut total = 0.0;
        for &q in query_terms {
            let mut best: Option<f64> = None;
            // Both lists are sorted, so each search can start after the last hit.
            let mut rest = disease_closure;
            for &a in self.term_ancestors[(q & !QUERY_BIT) as usize].iter() {
                match rest.binary_search(&a) {
                    Ok(i) => {
                        let ic = self.ic[a as usize].ok_or_else(|| {
                            SemperError::MissingInformationContent(format!(
                                "{:?}",
                                self.terms[a as usize]
                            ))
                        })?;
                        best = Some(best.map_or(ic, |b| b.max(ic)));
                        rest = &rest[i + 1..];
                    }
                    Err(i) => rest = &rest[i..],
                }
            }
            total += best.unwrap_or(0.0);
        }

        Ok(total / query_terms.len() as f64)
    }
}

/// `a` is the query `Q`, `b` the disease `D`, the same order as the public
/// [`PairSimilarity`] impl. [`CrossSimilarityComputer`] calls
/// `pair_similarity(cohort entity, disease)`, so cross cells are `sim(Q → D)`.
impl<T: Debug> PairSimilarity<u32> for MicaOverlap<'_, T> {
    fn pair_similarity(&self, a: &[u32], b: &[u32]) -> Result<f64, SemperError> {
        let (a_closure, a_terms) = split_closed(a);
        let (b_closure, b_terms) = split_closed(b);

        match self.score {
            PhenomizerScore::OneSided => self.one_sided(a_terms, b_closure),
            PhenomizerScore::Symmetric => Ok(0.5 * self.one_sided(a_terms, b_closure)?
                + 0.5 * self.one_sided(b_terms, a_closure)?),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim_matrix::SimilarityMatrix;
    use crate::test_utils::MockOntology;
    use std::collections::HashMap;

    // Only facts about MockOntology already relied on by the Phrank tests are used:
    // the ancestors of "I" are exactly {F, G, C, A, E, B}, and "A" is the root.
    fn ic() -> InformationContent<String, MarginalIC> {
        let mut ic = InformationContent::new(HashMap::<String, f64>::new());
        for (t, v) in [
            ("A", 0.25),
            ("B", 1.0),
            ("C", 2.0),
            ("E", 3.0),
            ("F", 4.0),
            ("G", 5.0),
            ("I", 6.0),
        ] {
            ic.set(t, v);
        }
        ic
    }

    fn terms(ts: &[&str]) -> Vec<String> {
        ts.iter().map(|t| t.to_string()).collect()
    }

    fn assert_close(a: f64, b: f64) {
        assert!((a - b).abs() < 1e-12, "{a} != {b}");
    }

    #[test]
    fn identical_query_and_disease() {
        let p = Phenomizer::new(MockOntology::default(), ic());
        let s = p.pair_similarity(&terms(&["I"]), &terms(&["I"])).unwrap();
        assert_close(s, 6.0);
    }

    #[test]
    fn match_through_root_only() {
        // anc*(I) ∩ closure({A}) = {A}
        let p = Phenomizer::new(MockOntology::default(), ic());
        let s = p.pair_similarity(&terms(&["I"]), &terms(&["A"])).unwrap();
        assert_close(s, 0.25);
    }

    #[test]
    fn one_sided_is_asymmetric() {
        let p = Phenomizer::new(MockOntology::default(), ic());
        // Q → D: A matches A (0.25), I matches I (6.0) -> 3.125
        let q_to_d = p
            .pair_similarity(&terms(&["A", "I"]), &terms(&["I"]))
            .unwrap();
        // D → Q: I matches I (6.0)
        let d_to_q = p
            .pair_similarity(&terms(&["I"]), &terms(&["A", "I"]))
            .unwrap();
        assert_close(q_to_d, 3.125);
        assert_close(d_to_q, 6.0);

        let sym = Phenomizer::symmetric(MockOntology::default(), ic());
        let s = sym
            .pair_similarity(&terms(&["A", "I"]), &terms(&["I"]))
            .unwrap();
        assert_close(s, 0.5 * 3.125 + 0.5 * 6.0);
    }

    #[test]
    fn duplicate_query_terms_count_once() {
        let p = Phenomizer::new(MockOntology::default(), ic());
        let s = p
            .pair_similarity(&terms(&["I", "A", "I"]), &terms(&["I"]))
            .unwrap();
        assert_close(s, 3.125);
    }

    #[test]
    fn empty_query_scores_zero() {
        let p = Phenomizer::new(MockOntology::default(), ic());
        let s = p.pair_similarity(&terms(&[]), &terms(&["I"])).unwrap();
        assert_close(s, 0.0);
    }

    #[test]
    fn missing_ic_is_an_error() {
        let mut ic = InformationContent::new(HashMap::<String, f64>::new());
        ic.set("A", 0.0);
        let p = Phenomizer::new(MockOntology::default(), ic);
        let r = p.pair_similarity(&terms(&["I"]), &terms(&["I"]));
        assert!(matches!(r, Err(SemperError::MissingInformationContent(_))));
    }

    /// Literal Eq. 1: compare every query term with every disease term via MICA.
    fn brute_force(
        o: &MockOntology,
        ic: &InformationContent<String, MarginalIC>,
        q: &[String],
        d: &[String],
    ) -> f64 {
        let anc = |t: &String| -> FoldHashSet<String> {
            once(t.clone())
                .chain(o.get_ancestor_ids(t).unwrap().cloned())
                .collect()
        };
        let total: f64 = q
            .iter()
            .map(|t1| {
                d.iter()
                    .map(|t2| {
                        anc(t1)
                            .intersection(&anc(t2))
                            .map(|a| ic.get(a).unwrap())
                            .fold(f64::NEG_INFINITY, f64::max)
                    })
                    .fold(f64::NEG_INFINITY, f64::max)
            })
            .sum();
        total / q.len() as f64
    }

    #[test]
    fn shortcut_matches_literal_mica_on_all_small_sets() {
        // Deliberately non-monotone IC so the max is not always the deepest term.
        let pool = ["A", "B", "C", "E", "F", "G", "I"];
        let make_ic = || {
            let mut ic = InformationContent::new(HashMap::<String, f64>::new());
            for (t, v) in pool.iter().zip([0.5, 3.0, 1.0, 4.0, 0.7, 2.5, 1.5]) {
                ic.set(*t, v);
            }
            ic
        };
        let ic = make_ic();
        let o = MockOntology::default();
        let p = Phenomizer::new(MockOntology::default(), make_ic());

        let sets: Vec<Vec<String>> = (1u32..1 << pool.len())
            .filter(|m| m.count_ones() <= 3)
            .map(|m| {
                (0..pool.len())
                    .filter(|i| m >> i & 1 == 1)
                    .map(|i| pool[i].to_string())
                    .collect()
            })
            .collect();

        let diseases: Vec<Entity> = sets
            .iter()
            .enumerate()
            .map(|(i, s)| Entity {
                id: format!("d{i}"),
                features: s.clone(),
            })
            .collect();
        let patients: Vec<Entity> = sets
            .iter()
            .enumerate()
            .map(|(i, s)| Entity {
                id: format!("p{i}"),
                features: s.clone(),
            })
            .collect();
        let m = p.cross_similarity(&diseases, &patients).unwrap();

        for d in &diseases {
            for q in &patients {
                let expected = brute_force(&o, &ic, &q.features, &d.features);
                assert_close(
                    p.pair_similarity(&q.features, &d.features).unwrap(),
                    expected,
                );
                assert_close(m.get(&d.id, &q.id).unwrap(), expected);
            }
        }
    }

    struct Entity {
        id: String,
        features: Vec<String>,
    }

    impl IdentifyEntity<String> for Entity {
        fn entity_id(&self) -> &String {
            &self.id
        }
    }

    impl GetFeatures for Entity {
        type Feature = String;
        fn features(&self) -> &[String] {
            &self.features
        }
    }

    fn entity(id: &str, ts: &[&str]) -> Entity {
        Entity {
            id: id.to_string(),
            features: terms(ts),
        }
    }

    #[test]
    fn cross_similarity_matches_pair_similarity() {
        let diseases = vec![
            entity("d1", &["I"]),
            entity("d2", &["A", "I"]),
            entity("d3", &["C"]),
        ];
        let patients = vec![
            entity("p1", &["A", "I"]),
            entity("p2", &["I"]),
            entity("p3", &["G", "E"]),
        ];

        for p in [
            Phenomizer::new(MockOntology::default(), ic()),
            Phenomizer::symmetric(MockOntology::default(), ic()),
        ] {
            let m = p.cross_similarity(&diseases, &patients).unwrap();
            for d in &diseases {
                for q in &patients {
                    let expected = p.pair_similarity(&q.features, &d.features).unwrap();
                    assert_close(m.get(&d.id, &q.id).unwrap(), expected);
                }
            }
        }

        // Direction check: patient p1 = {A, I} against disease d1 = {I} is Q → D.
        let p = Phenomizer::new(MockOntology::default(), ic());
        let m = p.cross_similarity(&diseases, &patients).unwrap();
        assert_close(m.get(&"d1".to_string(), &"p1".to_string()).unwrap(), 3.125);
    }

    #[test]
    fn cohort_similarity_is_symmetric_score() {
        let cohort = vec![
            entity("x", &["A", "I"]),
            entity("y", &["I"]),
            entity("z", &["G", "E"]),
        ];
        // Even a one-sided Phenomizer fills the cohort matrix with Eq. 2.
        let p = Phenomizer::new(MockOntology::default(), ic());
        let sym = Phenomizer::symmetric(MockOntology::default(), ic());
        let m = p.cohort_similarity(&cohort).unwrap();
        for (i, a) in cohort.iter().enumerate() {
            for (j, b) in cohort.iter().enumerate() {
                // CohortSimilarityComputer leaves the diagonal at 0.0.
                let expected = if i == j {
                    0.0
                } else {
                    sym.pair_similarity(&a.features, &b.features).unwrap()
                };
                assert_close(m.get(&a.id, &b.id).unwrap(), expected);
            }
        }
    }
}
