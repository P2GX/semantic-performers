//! SetSim, NSetSim and RASetSim: set-based semantic similarity after Coleman,
//! Danis, Reese & Robinson (2025), *Performance of Information Theory Derived
//! Semantic Similarity Algorithms for Differential Diagnosis and Clustering*,
//! bioRxiv 10.1101/2025.11.17.688933. Reference implementation: the Python
//! package `setsim` (<https://github.com/P2GX/setsim>).
//!
//! # Score
//!
//! Each entity is replaced by its annotation closure `T` (its terms and all of
//! their ancestors, by the true-path rule). The total information of a closed
//! set is the sum of the *delta* IC of its terms, i.e. of the information each
//! term adds beyond its direct parents:
//!
//! ```text
//! ΔIC(t) = IC(t) - 1/|pa(t)| · Σ_{p ∈ pa(t)} IC(p)                (Eq. 16)
//! I(T)   = Σ_{t ∈ T} ΔIC(t)
//! ```
//!
//! The three scores differ only in how `I(Tᵢ ∩ Tⱼ)` is normalised:
//!
//! | [`SetSimNormalization`] | Paper name | Score                                              |
//! |-------------------------|------------|----------------------------------------------------|
//! | `None`                  | SetSim     | `I(Tᵢ ∩ Tⱼ)`                              (Eq. 17) |
//! | `Union`                 | NSetSim    | `I(Tᵢ ∩ Tⱼ) / I(Tᵢ ∪ Tⱼ)`                 (Eq. 18) |
//! | `ReciprocalAverage`     | RASetSim   | `½ · I(Tᵢ ∩ Tⱼ)/I(Tᵢ) + ½ · I(Tᵢ ∩ Tⱼ)/I(Tⱼ)` (§2.9) |
//!
//! All three are symmetric. A normalised score whose denominator is `0` is
//! `0.0`, as in the reference package. NSetSim and RASetSim lie in `[0, 1]`
//! for a table built by [`InformationContent::delta_ic`], and are `1` for two
//! entities with the same closure (unless that closure carries no information).
//!
//! # Delta IC table
//!
//! Build the table with
//! [`InformationContent::marginal_ic`] followed by
//! [`InformationContent::delta_ic`] (mean over parents, the paper's SetSim) or
//! [`delta_ic_with`](InformationContent::delta_ic_with) and
//! [`ParentAggregate::Max`](crate::ic::ParentAggregate::Max) (the paper's
//! approximation of SORA). Phrank, the third variant the paper compares, is
//! [`crate::phrank::Phrank`].
//!
//! # Differences from the Python package
//!
//! * IC is in bits (`log2`); the package uses `ln`. SetSim scores are therefore
//!   larger by the constant `1/ln 2`; rankings and the normalised scores
//!   (NSetSim, RASetSim) are unchanged.
//! * The package keeps only terms below a chosen root (by default *Phenotypic
//!   abnormality*, HP:0000118). This crate scores the whole closure, like
//!   [`Phrank`](crate::phrank::Phrank). With an IC table from
//!   [`InformationContent::marginal_ic`], ancestors shared by every entity
//!   (e.g. HP:0000001 *All*) have `ΔIC = 0` and change nothing; to match the
//!   package exactly, drop features outside the root before scoring.
//! * A closure term without a delta IC is an error
//!   ([`SemperError::MissingInformationContent`]) rather than an exception.
//!   With [`SetSimNormalization::None`] only shared terms need a value, as in
//!   [`Phrank`](crate::phrank::Phrank); the normalised scores need a value for
//!   every term of both closures.

use crate::error::SemperError;
use crate::ic::{DeltaIC, InformationContent};
use crate::ontology::traits::GetAncestorIDs;
use crate::sim_matrix::{RectSimMatrix, SimMatrix};
use crate::traits::{
    CohortSimilarity, CrossSimilarity, GetFeatures, GetTermID, IdentifyEntity, PairSimilarity,
};
use crate::utils::closed_entity::ClosedEntity;
use crate::utils::closure_cache::ClosureCache;
use crate::utils::cohort_similarity_computer::CohortSimilarityComputer;
use crate::utils::cross_similarity_computer::CrossSimilarityComputer;
use crate::utils::term_numbers::TermNumbers;
use foldhash::HashSet as FoldHashSet;
use foldhash::HashSetExt;
use std::cmp::Ordering;
use std::fmt::Debug;
use std::hash::Hash;
use std::iter::once;

/// How SetSim normalises the information of the shared closure; see the
/// [module docs](self).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SetSimNormalization {
    /// SetSim: `I(Tᵢ ∩ Tⱼ)`. Best for differential diagnosis in the paper.
    #[default]
    None,
    /// NSetSim: `I(Tᵢ ∩ Tⱼ) / I(Tᵢ ∪ Tⱼ)`, an IC-weighted Jaccard index on delta IC.
    Union,
    /// RASetSim: `½ · I(Tᵢ ∩ Tⱼ)/I(Tᵢ) + ½ · I(Tᵢ ∩ Tⱼ)/I(Tⱼ)`, the reciprocal
    /// average used by SORA. Best for clustering in the paper.
    ReciprocalAverage,
}

impl SetSimNormalization {
    /// Score from the information of the intersection, of the terms only in
    /// `Tᵢ`, and of the terms only in `Tⱼ`.
    #[inline]
    fn score(self, shared: f64, only_a: f64, only_b: f64) -> f64 {
        match self {
            SetSimNormalization::None => shared,
            SetSimNormalization::Union => {
                let union = shared + only_a + only_b;
                if union == 0.0 { 0.0 } else { shared / union }
            }
            SetSimNormalization::ReciprocalAverage => {
                let (a, b) = (shared + only_a, shared + only_b);
                if a == 0.0 || b == 0.0 {
                    0.0
                } else {
                    0.5 * (shared / a + shared / b)
                }
            }
        }
    }

    #[inline]
    fn needs_unshared(self) -> bool {
        !matches!(self, SetSimNormalization::None)
    }
}

pub struct SetSim<O: GetAncestorIDs> {
    ontology: O,
    ic: InformationContent<O::TermID, DeltaIC>,
    normalization: SetSimNormalization,
}

impl<O: GetAncestorIDs> SetSim<O> {
    /// SetSim (Eq. 17): the delta-IC sum over the shared closure.
    pub fn new(ontology: O, ic: InformationContent<O::TermID, DeltaIC>) -> Self {
        Self::with_normalization(ontology, ic, SetSimNormalization::None)
    }

    /// NSetSim (Eq. 18): SetSim divided by the information of the union.
    pub fn normalized(ontology: O, ic: InformationContent<O::TermID, DeltaIC>) -> Self {
        Self::with_normalization(ontology, ic, SetSimNormalization::Union)
    }

    /// RASetSim (§2.9): SetSim normalised by the reciprocal average.
    pub fn reciprocal_average(ontology: O, ic: InformationContent<O::TermID, DeltaIC>) -> Self {
        Self::with_normalization(ontology, ic, SetSimNormalization::ReciprocalAverage)
    }

    pub fn with_normalization(
        ontology: O,
        ic: InformationContent<O::TermID, DeltaIC>,
        normalization: SetSimNormalization,
    ) -> Self {
        SetSim {
            ontology,
            ic,
            normalization,
        }
    }

    pub fn normalization(&self) -> SetSimNormalization {
        self.normalization
    }

    fn single_closure<'a, F>(
        &'a self,
        features: &'a [F],
    ) -> Result<FoldHashSet<&'a O::TermID>, SemperError>
    where
        F: GetTermID<O::TermID>,
        O::TermID: Eq + Hash,
    {
        let mut closure: FoldHashSet<&O::TermID> = FoldHashSet::with_capacity(features.len() * 8);
        for f in features {
            let t = f.term_id();
            closure.insert(t);
            closure.extend(self.ontology.get_ancestor_ids(t)?);
        }
        Ok(closure)
    }

    fn delta(&self, term: &O::TermID) -> Result<f64, SemperError>
    where
        O::TermID: Debug + Eq + Hash,
    {
        self.ic
            .get(term)
            .ok_or_else(|| SemperError::MissingInformationContent(format!("{term:?}")))
    }

    fn close<'a, E, ID>(
        &'a self,
        entity: &'a E,
        numbers: &mut TermNumbers<'a, O::TermID>,
        closure_cache: &mut ClosureCache<'a, O::TermID, O>,
    ) -> Result<ClosedEntity<'a, ID>, SemperError>
    where
        E: IdentifyEntity<ID> + GetFeatures,
        E::Feature: GetTermID<O::TermID>,
        O::TermID: Eq + Hash + Clone,
    {
        let features = entity.features();
        let mut closure: Vec<u32> = Vec::with_capacity(features.len() * 8);

        for f in features {
            let t_id = f.term_id();
            let ancestors = closure_cache.get_or_add_ancestors(t_id)?;
            closure.extend(
                ancestors
                    .iter()
                    .chain(once(&t_id))
                    .map(|tc| numbers.number(tc)),
            );
        }

        closure.sort_unstable();
        closure.dedup();

        Ok(ClosedEntity::new(entity.entity_id(), closure))
    }

    fn overlap<'a>(&'a self, numbers: &TermNumbers<'a, O::TermID>) -> DeltaOverlap<'a, O::TermID>
    where
        O::TermID: Eq + Hash,
    {
        let terms = numbers.terms_by_number();
        DeltaOverlap {
            ic: terms.iter().map(|term| self.ic.get(*term)).collect(),
            terms,
            normalization: self.normalization,
        }
    }
}

impl<O, F> PairSimilarity<F> for SetSim<O>
where
    F: GetTermID<O::TermID>,
    O::TermID: Debug + Eq + Hash,
    O: GetAncestorIDs,
{
    fn pair_similarity(&self, features_a: &[F], features_b: &[F]) -> Result<f64, SemperError> {
        let closure_a = self.single_closure(features_a)?;
        let closure_b = self.single_closure(features_b)?;

        let mut shared = 0.0;
        for t in closure_a.intersection(&closure_b) {
            shared += self.delta(t)?;
        }

        let (mut only_a, mut only_b) = (0.0, 0.0);
        if self.normalization.needs_unshared() {
            for t in closure_a.difference(&closure_b) {
                only_a += self.delta(t)?;
            }
            for t in closure_b.difference(&closure_a) {
                only_b += self.delta(t)?;
            }
        }

        Ok(self.normalization.score(shared, only_a, only_b))
    }
}

/// The diagonal is left at `0.0`, as for every [`CohortSimilarity`] in this crate.
impl<ID, E, O> CohortSimilarity<ID, E> for SetSim<O>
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

        let closed_cohort: Vec<ClosedEntity<ID>> = cohort
            .iter()
            .map(|e| self.close(e, &mut numbers, &mut closure_cache))
            .collect::<Result<_, _>>()?;

        let overlap = self.overlap(&numbers);
        CohortSimilarityComputer::new(&overlap).cohort_similarity(closed_cohort.as_slice())
    }
}

/// Rows are `diseases`, columns are `cohort` entities. The score is symmetric,
/// so the orientation only decides the matrix layout.
impl<ID, E, O, E2, F1, F2> CrossSimilarity<ID, E2, E> for SetSim<O>
where
    E: IdentifyEntity<ID> + GetFeatures<Feature = F1> + Sync,
    E2: IdentifyEntity<ID> + GetFeatures<Feature = F2> + Sync,
    F1: GetTermID<O::TermID> + Sync,
    F2: GetTermID<O::TermID> + Sync,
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

        let closed_diseases: Vec<ClosedEntity<ID>> = diseases
            .iter()
            .map(|d| self.close(d, &mut numbers, &mut closure_cache))
            .collect::<Result<_, _>>()?;
        let closed_cohort: Vec<ClosedEntity<ID>> = cohort
            .iter()
            .map(|e| self.close(e, &mut numbers, &mut closure_cache))
            .collect::<Result<_, _>>()?;

        let overlap = self.overlap(&numbers);
        CrossSimilarityComputer::new(&overlap)
            .cross_similarity(closed_diseases.as_slice(), closed_cohort.as_slice())
    }
}

/// Scores two sorted, deduplicated closures of term numbers in one merge pass.
struct DeltaOverlap<'a, TID> {
    /// Delta IC by term number.
    ic: Vec<Option<f64>>,
    terms: Vec<&'a TID>,
    normalization: SetSimNormalization,
}

impl<TID: Debug> DeltaOverlap<'_, TID> {
    #[inline]
    fn delta(&self, term: u32) -> Result<f64, SemperError> {
        let n = term as usize;
        self.ic[n]
            .ok_or_else(|| SemperError::MissingInformationContent(format!("{:?}", self.terms[n])))
    }
}

impl<TID: Debug> PairSimilarity<u32> for DeltaOverlap<'_, TID> {
    fn pair_similarity(&self, a: &[u32], b: &[u32]) -> Result<f64, SemperError> {
        let unshared = self.normalization.needs_unshared();
        let (mut i, mut j) = (0, 0);
        let (mut shared, mut only_a, mut only_b) = (0.0, 0.0, 0.0);

        while i < a.len() && j < b.len() {
            match a[i].cmp(&b[j]) {
                Ordering::Less => {
                    if unshared {
                        only_a += self.delta(a[i])?;
                    }
                    i += 1;
                }
                Ordering::Greater => {
                    if unshared {
                        only_b += self.delta(b[j])?;
                    }
                    j += 1;
                }
                Ordering::Equal => {
                    shared += self.delta(a[i])?;
                    i += 1;
                    j += 1;
                }
            }
        }
        if unshared {
            for &t in &a[i..] {
                only_a += self.delta(t)?;
            }
            for &t in &b[j..] {
                only_b += self.delta(t)?;
            }
        }

        Ok(self.normalization.score(shared, only_a, only_b))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::entity::Entity;
    use crate::ic::{MarginalIC, ParentAggregate};
    use crate::sim_matrix::SimilarityMatrix;
    use crate::test_utils::MockOntology;

    const EPS: f64 = 1e-12;

    fn s(v: &[&str]) -> Vec<String> {
        v.iter().map(|x| x.to_string()).collect()
    }

    /// Hand-set delta IC on the letter ontology (see `MockOntology`), chosen so
    /// that every term has a distinct power of two and sums identify the set.
    fn delta() -> InformationContent<String, DeltaIC> {
        let mut ic = InformationContent::new(std::iter::empty::<(String, f64)>());
        for (i, t) in [
            "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M",
        ]
        .iter()
        .enumerate()
        {
            ic.set(*t, (1u32 << i) as f64);
        }
        ic
    }

    // Closures on the letter ontology:
    //   H -> {H, D, E, B, A}            = 128 + 8 + 16 + 2 + 1 = 155
    //   I -> {I, E, F, G, B, C, A}      = 256 + 16 + 32 + 64 + 2 + 4 + 1 = 375
    //   H ∩ I = {E, B, A}               = 19
    //   H ∪ I = {A..I}                  = 511
    //   L -> {L, K}                     = 2048 + 1024 = 3072

    #[test]
    fn setsim_sums_delta_ic_over_shared_closure() {
        let s_ = SetSim::new(MockOntology::default(), delta());
        assert_eq!(s_.pair_similarity(&s(&["H"]), &s(&["I"])).unwrap(), 19.0);
        assert_eq!(s_.pair_similarity(&s(&["H"]), &s(&["H"])).unwrap(), 155.0);
        // listing an ancestor or a duplicate adds nothing
        assert_eq!(
            s_.pair_similarity(&s(&["H", "B", "H"]), &s(&["I"]))
                .unwrap(),
            19.0
        );
        // disconnected components share nothing
        assert_eq!(s_.pair_similarity(&s(&["H"]), &s(&["L"])).unwrap(), 0.0);
    }

    #[test]
    fn nsetsim_divides_by_union() {
        let s_ = SetSim::normalized(MockOntology::default(), delta());
        assert!((s_.pair_similarity(&s(&["H"]), &s(&["I"])).unwrap() - 19.0 / 511.0).abs() < EPS);
        assert_eq!(s_.pair_similarity(&s(&["I"]), &s(&["I"])).unwrap(), 1.0);
        assert_eq!(s_.pair_similarity(&s(&["H"]), &s(&["L"])).unwrap(), 0.0);
    }

    #[test]
    fn rasetsim_uses_reciprocal_average() {
        let s_ = SetSim::reciprocal_average(MockOntology::default(), delta());
        let want = 0.5 * (19.0 / 155.0 + 19.0 / 375.0);
        assert!((s_.pair_similarity(&s(&["H"]), &s(&["I"])).unwrap() - want).abs() < EPS);
        assert_eq!(s_.pair_similarity(&s(&["L"]), &s(&["L"])).unwrap(), 1.0);
        // subset: {A} ⊂ closure(H): ½(1/1 + 1/155)
        let want = 0.5 * (1.0 + 1.0 / 155.0);
        assert!((s_.pair_similarity(&s(&["A"]), &s(&["H"])).unwrap() - want).abs() < EPS);
    }

    #[test]
    fn zero_denominator_scores_zero() {
        let mut ic = delta();
        ic.set("A", 0.0);
        for norm in [
            SetSimNormalization::Union,
            SetSimNormalization::ReciprocalAverage,
        ] {
            let s_ = SetSim::with_normalization(MockOntology::default(), ic.clone(), norm);
            assert_eq!(s_.pair_similarity(&s(&["A"]), &s(&["A"])).unwrap(), 0.0);
        }
    }

    #[test]
    fn empty_entities_score_zero() {
        for norm in [
            SetSimNormalization::None,
            SetSimNormalization::Union,
            SetSimNormalization::ReciprocalAverage,
        ] {
            let s_ = SetSim::with_normalization(MockOntology::default(), delta(), norm);
            assert_eq!(s_.pair_similarity(&s(&[]), &s(&["H"])).unwrap(), 0.0);
            assert_eq!(s_.pair_similarity(&s(&[]), &s(&[])).unwrap(), 0.0);
        }
    }

    #[test]
    fn missing_ic_is_an_error_only_where_needed() {
        let mut ic: InformationContent<String, DeltaIC> =
            InformationContent::new(std::iter::empty());
        for t in ["A", "B", "D", "E", "H"] {
            ic.set(t, 1.0);
        }
        // I's closure has C, F, G, I without IC, but only {A, B, E} is shared.
        let plain = SetSim::new(MockOntology::default(), ic.clone());
        assert_eq!(plain.pair_similarity(&s(&["H"]), &s(&["I"])).unwrap(), 3.0);

        let norm = SetSim::normalized(MockOntology::default(), ic);
        let r = norm.pair_similarity(&s(&["H"]), &s(&["I"]));
        assert!(matches!(r, Err(SemperError::MissingInformationContent(_))));
        let cohort = vec![
            Entity::<String, String>::new("x", s(&["H"])),
            Entity::new("y", s(&["I"])),
        ];
        assert!(norm.cohort_similarity(&cohort).is_err());
    }

    #[test]
    fn delta_ic_from_marginal_ic_on_letter_ontology() {
        // Corpus of ic.rs tests: e1={H}, e2={I}, e3={L}, e4={D, E}; N = 4.
        let corpus = vec![
            Entity::<String, String>::new("e1", s(&["H"])),
            Entity::new("e2", s(&["I"])),
            Entity::new("e3", s(&["L"])),
            Entity::new("e4", s(&["D", "E"])),
        ];
        let o = MockOntology::default();
        let marginal =
            InformationContent::<String, MarginalIC>::marginal_ic::<String, _, _, _>(&corpus, &o)
                .unwrap();
        let mean = marginal.delta_ic(&o).unwrap();
        let max = marginal.delta_ic_with(&o, ParentAggregate::Max).unwrap();

        let l = (4.0f64 / 3.0).log2(); // IC(A) = IC(B) = IC(E); IC(D) = 1; others 2
        let expect = |ic: &InformationContent<String, DeltaIC>, t: &str, v: f64| {
            let got = ic.get(t).unwrap();
            assert!((got - v).abs() < EPS, "ΔIC({t}) = {got}, expected {v}");
        };
        for ic in [&mean, &max] {
            expect(ic, "A", l); // root
            expect(ic, "B", 0.0);
            expect(ic, "C", 2.0 - l);
            expect(ic, "D", 1.0 - l);
            expect(ic, "E", 0.0);
            expect(ic, "F", 0.0);
            expect(ic, "K", 2.0);
            expect(ic, "L", 0.0);
        }
        expect(&mean, "H", 2.0 - (1.0 + l) / 2.0); // parents D, E
        expect(&max, "H", 1.0);
        expect(&mean, "I", 2.0 - (l + 4.0) / 3.0); // parents E, F, G
        expect(&max, "I", 0.0);
        assert!(mean.get("J").is_none() && mean.get("M").is_none());

        // SetSim({e4}, {e4}) on a tree-shaped closure telescopes to IC(D) + ΔIC(E):
        // {A, B, D, E} = l + 0 + (1 - l) + 0 = 1
        let ss = SetSim::new(o, mean);
        assert!(
            (ss.pair_similarity(&s(&["D", "E"]), &s(&["D", "E"]))
                .unwrap()
                - 1.0)
                .abs()
                < EPS
        );
    }

    #[test]
    fn delta_ic_missing_parent_is_an_error() {
        let mut marginal = InformationContent::<String, MarginalIC>::new(std::iter::empty());
        marginal.set("B", 1.0); // parent A missing
        let r = marginal.delta_ic(&MockOntology::default());
        assert!(matches!(r, Err(SemperError::MissingInformationContent(v)) if v == "\"A\""));
    }

    struct E {
        id: String,
        features: Vec<String>,
    }
    impl IdentifyEntity<String> for E {
        fn entity_id(&self) -> &String {
            &self.id
        }
    }
    impl GetFeatures for E {
        type Feature = String;
        fn features(&self) -> &[String] {
            &self.features
        }
    }

    #[test]
    fn matrices_match_pair_similarity() {
        let e = |id: &str, f: &[&str]| E {
            id: id.into(),
            features: s(f),
        };
        let cohort = vec![
            e("x", &["I"]),
            e("y", &["F", "G"]),
            e("z", &["C", "E"]),
            e("w", &["J", "L"]),
            e("v", &[]),
        ];
        for norm in [
            SetSimNormalization::None,
            SetSimNormalization::Union,
            SetSimNormalization::ReciprocalAverage,
        ] {
            let p = SetSim::with_normalization(MockOntology::default(), delta(), norm);
            let m = p.cohort_similarity(&cohort).unwrap();
            let r = p.cross_similarity(&cohort, &cohort).unwrap();
            for (i, a) in cohort.iter().enumerate() {
                for (j, b) in cohort.iter().enumerate() {
                    let want = p.pair_similarity(&a.features, &b.features).unwrap();
                    let want_cohort = if i == j { 0.0 } else { want };
                    let got = m.get(&a.id, &b.id).unwrap();
                    assert!((got - want_cohort).abs() < EPS, "{norm:?} cohort {i} {j}");
                    let got = r.get(&a.id, &b.id).unwrap();
                    assert!((got - want).abs() < EPS, "{norm:?} cross {i} {j}");
                }
            }
        }
    }
}
