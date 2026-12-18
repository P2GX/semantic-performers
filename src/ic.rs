//! Information content (IC) of ontology terms, estimated from an annotated corpus.
//!
//! The information content of a term measures how *specific* (or surprising) it is
//! to observe that term among a set of annotated entities: the rarer the term, the
//! higher its IC. IC values are the building block of most information-theoretic
//! semantic similarity measures.
//!
//! Two flavors are provided, distinguished at the type level by a marker type so
//! that one cannot accidentally be passed where the other is expected:
//!
//! | Marker            | Definition                              | Typical consumers                  |
//! |-------------------|-----------------------------------------|------------------------------------|
//! | [`MarginalIC`]    | `IC(φ) = -log2(|G_φ| / |G|)`            | Resnik, Lin, Jiang–Conrath, ...    |
//! | [`ConditionalIC`] | `IC(φ) = -log2(|G_φ| / |G_pa(φ)|)`      | Phrank                             |
//! | [`DeltaIC`]       | `IC(φ) - mean_{p ∈ pa(φ)} IC(p)`        | SetSim, NSetSim, RASetSim          |
//!
//! where
//!
//! * `G` is the set of all entities in the corpus,
//! * `G_φ` is the set of entities annotated with `φ` **or any of its descendants**
//!   (the true-path rule: an annotation to a term implies annotation to all of its
//!   ancestors), and
//! * `G_pa(φ)` is the set of entities annotated with **at least one** direct parent
//!   of `φ` (the union, as in Phrank). [`ParentRule::AllParents`] selects the
//!   intersection instead; see [`ParentRule`].
//!
//! IC values are in bits (base-2 logarithm) and are always `>= 0`.
//!
//! # Annotation propagation
//!
//! Both constructors propagate each entity's features up the ontology: an entity
//! annotated with `φ` is counted as annotated with `φ` and with every ancestor of
//! `φ`. Each entity is counted **at most once per term**, no matter how many of its
//! features share that term in their ancestor closure.
//!
//! # Terms without IC
//!
//! Only terms reached by at least one entity's annotation closure receive a value.
//! Terms that no entity is annotated with (directly or via a descendant) have no
//! entry, and [`InformationContent::get`] returns `None` for them. This avoids the
//! `-log2(0) = ∞` case; callers decide how to treat such terms.

use crate::error::SemperError;
use crate::ontology::traits::{GetAncestorIDs, GetDirectAncestorIDs};
use crate::traits::{GetFeatures, GetTermID, IdentifyEntity};
use crate::utils::closure_cache::ClosureCache;
use foldhash::HashMap as FoldHashMap;
use foldhash::HashSet as FoldHashSet;
use std::borrow::Borrow;
use std::fmt::Debug;
use std::hash::Hash;
use std::iter::once;
use std::marker::PhantomData;

#[derive(Clone, Copy, Debug, Default)]
pub struct MarginalIC;
#[derive(Clone, Copy, Debug, Default)]
pub struct ConditionalIC;
/// Marker for a table of *delta* IC values: the information a term adds beyond
/// its direct parents, `IC(φ) - agg_{p ∈ pa(φ)} IC(p)`, derived from a
/// [`MarginalIC`] table by [`InformationContent::delta_ic`]. Used by
/// [`SetSim`](crate::setsim::SetSim).
#[derive(Clone, Copy, Debug, Default)]
pub struct DeltaIC;

/// How [`InformationContent::delta_ic_with`] combines the marginal IC of several
/// direct parents into the IC subtracted from a term (Coleman et al. 2025,
/// *Performance of Information Theory Derived Semantic Similarity Algorithms for
/// Differential Diagnosis and Clustering*, bioRxiv 10.1101/2025.11.17.688933,
/// §2.6). Terms with zero or one parent are not affected.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ParentAggregate {
    /// `IC(φ) - 1/|pa(φ)| · Σ_{p ∈ pa(φ)} IC(p)` (Eq. 16). The SetSim definition. Default.
    #[default]
    Mean,
    /// `IC(φ) - max_{p ∈ pa(φ)} IC(p)`: the paper's approximation of SORA's
    /// extended IC (§2.6.2). Never higher than [`Mean`](Self::Mean).
    Max,
}

/// How [`InformationContent::conditional_ic`] builds the denominator `G_pa(φ)` for
/// a term with several direct parents. Terms with zero or one parent are not
/// affected.
///
/// Jagadeesh et al. (2019), *Phrank measures phenotype sets similarity to greatly
/// improve Mendelian diagnostic disease prioritization*, Genet. Med. 21:464–470,
/// define `|G_pa(φ)|` as "the number of genes associated with any parent
/// phenotype" (Methods) and write `G_pa(φ) = ⋃_{p ∈ pa(φ)} G_p` (Fig. 1a). The
/// same paragraph describes `P(φ | pa(φ))` as conditioned on *all* parents being
/// observed, which reads more naturally as the intersection. The two rules give
/// different values; only [`AnyParent`](Self::AnyParent) reproduces published
/// Phrank scores and the authors' `phrank` package.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ParentRule {
    /// `G_pa(φ) = ∪ G_p`: entities annotated with at least one direct parent.
    /// The published Phrank definition. Default.
    #[default]
    AnyParent,
    /// `G_pa(φ) = ∩ G_p`: entities annotated with every direct parent, an
    /// estimate of `P(φ | all parents observed)`. The denominator is never larger
    /// than with `AnyParent`, so a multi-parent term's IC is never higher.
    /// Not the published Phrank formula.
    AllParents,
}

#[derive(Clone, Debug)]
pub struct InformationContent<TID, Kind> {
    inner: FoldHashMap<TID, f64>,
    _kind: PhantomData<Kind>,
}

/// A table of information content values, keyed by term ID.
///
/// `TID` is the ontology's term identifier type. `Kind` is a zero-sized marker,
/// either [`MarginalIC`] or [`ConditionalIC`], recording which definition produced
/// the values. The two kinds are not interchangeable: a similarity measure that
/// needs marginal IC can require `InformationContent<TID, MarginalIC>` in its
/// signature and the compiler will reject a conditional table.
///
/// Values are in bits and are non-negative. A term missing from the table was not
/// observed in the corpus (see the [module docs](self#terms-without-ic)).
impl<TID, Kind> InformationContent<TID, Kind>
where
    TID: Eq + Hash,
{
    /// Builds a table directly from `(term, ic)` pairs.
    ///
    /// No validation is performed: the caller is responsible for ensuring the
    /// values actually follow the definition implied by `Kind`. If a term appears
    /// more than once, the last value wins.
    ///
    /// Prefer [`marginal_ic`](Self::marginal_ic) or
    /// [`conditional_ic`](Self::conditional_ic) to compute values from a corpus;
    /// use this to load precomputed tables.
    pub fn new(ic: impl IntoIterator<Item = (TID, f64)>) -> Self {
        Self {
            inner: FoldHashMap::from_iter(ic),
            _kind: Default::default(),
        }
    }

    pub fn get<Q>(&self, term_id: &Q) -> Option<f64>
    where
        TID: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.inner.get(term_id).copied()
    }

    pub fn set(&mut self, key: impl Into<TID>, value: f64)
    where
        TID: Clone,
    {
        self.inner.insert(key.into(), value);
    }

    /// Number of terms with a value.
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    /// `true` if no term has a value.
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// `true` if `term_id` has a value.
    pub fn contains<Q>(&self, term_id: &Q) -> bool
    where
        TID: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.inner.contains_key(term_id)
    }

    /// Iterates over `(term, ic)` pairs, in no particular order.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = (&TID, f64)> + '_ {
        self.inner.iter().map(|(t, &v)| (t, v))
    }

    /// Iterates over the terms with a value, in no particular order.
    pub fn term_ids(&self) -> impl ExactSizeIterator<Item = &TID> + '_ {
        self.inner.keys()
    }

    /// Computes marginal information content from an annotated corpus.
    ///
    /// For every term `φ` reached by at least one entity's annotation closure:
    ///
    /// ```text
    /// IC(φ) = -log2(|G_φ| / |G|)
    /// ```
    ///
    /// where `|G|` is `entities.len()` and `|G_φ|` is the number of distinct
    /// entities annotated with `φ` or any descendant of `φ`.
    ///
    /// # Counting rules
    ///
    /// * Each feature's term is expanded to itself plus all of its ancestors.
    /// * An entity contributes at most `1` to a term's count, even if several of
    ///   its features share that term as an ancestor (e.g. an entity annotated with
    ///   two sibling terms counts once towards their common parent).
    /// * Entities are distinguished by [`IdentifyEntity::entity_id`]. Two entries in
    ///   `entities` with the same ID are therefore merged for counting purposes,
    ///   but each still counts towards `|G|`.
    /// * Entities with no features still count towards `|G|`.
    /// * Terms with a count of zero are omitted rather than given infinite IC.
    ///
    /// # Type parameters
    ///
    /// * `ID` – entity identifier type.
    /// * `E` – entity type; exposes its features and its ID.
    /// * `F` – feature type; maps to an ontology term ID.
    /// * `O` – ontology; must be able to list the ancestors of a term.
    ///
    /// # Errors
    ///
    /// Propagates any [`SemperError`] raised by the ontology while resolving
    /// ancestors, e.g. when a feature refers to a term the ontology does not know.
    ///
    /// # Complexity
    ///
    /// Ancestor closures are memoised in a [`ClosureCache`], so each distinct term
    /// is resolved against the ontology only once. Overall cost is roughly
    /// proportional to the total size of all entities' annotation closures.
    pub fn marginal_ic<ID, E, F, O>(
        entities: &[E],
        ontology: &O,
    ) -> Result<InformationContent<TID, MarginalIC>, SemperError>
    where
        ID: Hash + Eq,
        E: GetFeatures<Feature = F> + IdentifyEntity<ID>,
        F: GetTermID<O::TermID>,
        O: GetAncestorIDs<TermID = TID>,
        O::TermID: Hash + Eq + Clone,
    {
        let n_entities = entities.len() as f64;

        let mut seen: FoldHashSet<(&TID, &ID)> = FoldHashSet::default();
        let mut counts: FoldHashMap<&TID, usize> = FoldHashMap::default();

        let mut closure_cache: ClosureCache<TID, O> = ClosureCache::new(entities.len(), ontology);

        for entity in entities {
            for feature in entity.features() {
                let term_id = feature.term_id();

                let closure = closure_cache
                    .get_or_add_ancestors(term_id)?
                    .iter()
                    .chain(once(&term_id));

                for &term_id in closure {
                    if seen.insert((term_id, entity.entity_id())) {
                        *counts.entry(term_id).or_default() += 1;
                    }
                }
            }
        }

        let ic: FoldHashMap<TID, f64> = counts
            .into_iter()
            .map(|(term, count)| (term.clone(), -((count as f64) / n_entities).log2()))
            .collect();

        Ok(InformationContent::new(ic))
    }

    /// Computes conditional (parent-relative) information content from an
    /// annotated corpus, as used by Phrank.
    ///
    /// For every term `φ` reached by at least one entity's annotation closure:
    ///
    /// ```text
    /// IC(φ) = -log2(|G_φ| / |G_pa(φ)|)
    /// ```
    ///
    /// where `|G_φ|` is the number of distinct entities annotated with `φ` or any
    /// of its descendants, and the denominator depends on `φ`'s direct parents:
    ///
    /// * **Root terms** (no direct parents): `|G|`, i.e. `entities.len()`. For
    ///   roots, conditional and marginal IC coincide.
    /// * **One parent `p`**: `|G_p|`.
    /// * **Several parents `p₁ … pₖ`**: `|G_p₁ ∪ … ∪ G_pₖ|`, the entities annotated
    ///   with *at least one* parent, as in Phrank (Jagadeesh et al. 2019, Fig. 1a).
    ///   Use [`conditional_ic_with_rule`](Self::conditional_ic_with_rule) with
    ///   [`ParentRule::AllParents`] for the intersection.
    ///
    /// Because `G_φ ⊆ G_pa(φ)` under either rule, the ratio is at most `1` and
    /// every value is `>= 0`. A value of `0` means `φ` adds no information beyond
    /// its parents: every entity counted in the denominator also has `φ`.
    ///
    /// Counting rules for entities (deduplication by ID, entities without
    /// features, omitted unobserved terms) are the same as for
    /// [`marginal_ic`](Self::marginal_ic).
    ///
    /// This is [`conditional_ic_with_rule`](Self::conditional_ic_with_rule) with
    /// [`ParentRule::default()`] (`AnyParent`).
    ///
    /// # Type parameters
    ///
    /// * `ID` – entity identifier type.
    /// * `E` – entity type; exposes its features and its ID.
    /// * `F` – feature type; maps to an ontology term ID.
    /// * `O` – ontology; must be able to list both all ancestors and the direct
    ///   parents of a term.
    ///
    /// # Errors
    ///
    /// * Propagates any [`SemperError`] raised by the ontology while resolving
    ///   ancestors or direct parents.
    /// * Returns [`SemperError::InconsistentOntology`] if a direct parent of an
    ///   observed term has no annotated entities. This cannot happen when the
    ///   ontology's [`GetAncestorIDs`] and [`GetDirectAncestorIDs`]
    ///   implementations agree, so in practice it signals an inconsistent
    ///   ontology.
    ///
    /// # Complexity
    ///
    /// Each observed term stores the set of entity IDs annotated with it, so
    /// memory is proportional to the total size of all annotation closures.
    pub fn conditional_ic<ID, E, F, O>(
        entities: &[E],
        ontology: &O,
    ) -> Result<InformationContent<TID, ConditionalIC>, SemperError>
    where
        ID: Hash + Eq,
        TID: Hash + Eq + Clone + Debug,
        E: GetFeatures<Feature = F> + IdentifyEntity<ID>,
        F: GetTermID<TID>,
        O: GetAncestorIDs<TermID = TID> + GetDirectAncestorIDs<TermID = TID>,
    {
        Self::conditional_ic_with_rule::<ID, E, F, O>(entities, ontology, ParentRule::default())
    }

    /// [`conditional_ic`](Self::conditional_ic) with an explicit rule for terms
    /// with several direct parents; see [`ParentRule`].
    ///
    /// For `AllParents`, the intersection is computed by scanning the smallest
    /// parent set and probing the others; for `AnyParent`, the union is counted
    /// with a scratch set.
    pub fn conditional_ic_with_rule<ID, E, F, O>(
        entities: &[E],
        ontology: &O,
        rule: ParentRule,
    ) -> Result<InformationContent<TID, ConditionalIC>, SemperError>
    where
        ID: Hash + Eq,
        TID: Hash + Eq + Clone + Debug,
        E: GetFeatures<Feature = F> + IdentifyEntity<ID>,
        F: GetTermID<TID>,
        O: GetAncestorIDs<TermID = TID> + GetDirectAncestorIDs<TermID = TID>,
    {
        let n_entities = entities.len() as f64;

        let mut annotated: FoldHashMap<&TID, FoldHashSet<&ID>> = FoldHashMap::default();
        let mut closure_cache: ClosureCache<TID, O> = ClosureCache::new(entities.len(), ontology);

        for entity in entities {
            for feature in entity.features() {
                let term_id = feature.term_id();

                let closure = closure_cache
                    .get_or_add_ancestors(term_id)?
                    .iter()
                    .chain(once(&term_id));

                for term_id in closure {
                    annotated
                        .entry(term_id)
                        .or_default()
                        .insert(entity.entity_id());
                }
            }
        }

        let mut ic = Vec::with_capacity(annotated.len());

        for (&term_id, entity_ids) in &annotated {
            let direct_ancestors: Vec<_> = ontology.get_direct_ancestor_ids(term_id)?.collect();

            let denom = if direct_ancestors.is_empty() {
                n_entities
            } else {
                let mut annotated_entities: Vec<&FoldHashSet<&ID>> = direct_ancestors
                    .iter()
                    .map(|p| {
                        annotated
                            .get(p)
                            .ok_or_else(|| SemperError::InconsistentOntology {
                                parent: format!("{:?}", p),
                                term: format!("{:?}", term_id),
                            })
                    })
                    .collect::<Result<Vec<&FoldHashSet<&ID>>, SemperError>>()?;

                if annotated_entities.len() == 1 {
                    annotated_entities[0].len() as f64
                } else {
                    match rule {
                        ParentRule::AnyParent => {
                            let total: usize = annotated_entities.iter().map(|s| s.len()).sum();
                            let mut union: FoldHashSet<&ID> = FoldHashSet::default();
                            union.reserve(total);
                            for s in &annotated_entities {
                                union.extend(s.iter().copied());
                            }
                            union.len() as f64
                        }
                        ParentRule::AllParents => {
                            annotated_entities.sort_unstable_by_key(|s| s.len());
                            let (smallest, rest) = annotated_entities.split_first().unwrap();
                            smallest
                                .iter()
                                .filter(|id| rest.iter().all(|s| s.contains(*id)))
                                .count() as f64
                        }
                    }
                }
            };

            let p = entity_ids.len() as f64 / denom;
            ic.push((term_id.clone(), -p.log2()));
        }

        Ok(InformationContent::new(ic))
    }
}

impl<TID> InformationContent<TID, MarginalIC>
where
    TID: Eq + Hash,
{
    /// Delta IC with [`ParentAggregate::Mean`], the table used by SetSim:
    ///
    /// ```text
    /// ΔIC(φ) = IC(φ) - 1/|pa(φ)| · Σ_{p ∈ pa(φ)} IC(p)       (Coleman et al. 2025, Eq. 16)
    /// ΔIC(φ) = IC(φ)                                          for roots
    /// ```
    ///
    /// See [`delta_ic_with`](Self::delta_ic_with).
    pub fn delta_ic<O>(&self, ontology: &O) -> Result<InformationContent<TID, DeltaIC>, SemperError>
    where
        TID: Clone + Debug,
        O: GetDirectAncestorIDs<TermID = TID>,
    {
        self.delta_ic_with(ontology, ParentAggregate::default())
    }

    /// Derives a [`DeltaIC`] table from this marginal table: one value for every
    /// term in the table, computed from the IC of its direct parents with `agg`.
    ///
    /// On a tree (one parent per term) the delta ICs of a term and its ancestors
    /// telescope, so their sum is the term's marginal IC. For a table built by
    /// [`marginal_ic`](Self::marginal_ic) every value is `>= 0`, because a term is
    /// never more frequent than any of its parents.
    ///
    /// # Errors
    ///
    /// * Propagates any [`SemperError`] raised by the ontology.
    /// * Returns [`SemperError::MissingInformationContent`] for a direct parent of
    ///   a tabled term that has no value itself. A table from
    ///   [`marginal_ic`](Self::marginal_ic) always holds every parent of every term
    ///   it holds; a hand-made table from [`new`](Self::new) may not. (The Python
    ///   `setsim` package instead skips such parents.)
    pub fn delta_ic_with<O>(
        &self,
        ontology: &O,
        agg: ParentAggregate,
    ) -> Result<InformationContent<TID, DeltaIC>, SemperError>
    where
        TID: Clone + Debug,
        O: GetDirectAncestorIDs<TermID = TID>,
    {
        let mut delta = Vec::with_capacity(self.inner.len());

        for (term_id, &term_ic) in &self.inner {
            let mut n_parents = 0usize;
            let mut sum = 0.0;
            let mut max = f64::NEG_INFINITY;

            for parent in ontology.get_direct_ancestor_ids(term_id)? {
                let parent_ic = self
                    .get(parent)
                    .ok_or_else(|| SemperError::MissingInformationContent(format!("{parent:?}")))?;
                n_parents += 1;
                sum += parent_ic;
                max = max.max(parent_ic);
            }

            let parent_ic = match (n_parents, agg) {
                (0, _) => 0.0,
                (_, ParentAggregate::Mean) => sum / n_parents as f64,
                (_, ParentAggregate::Max) => max,
            };
            delta.push((term_id.clone(), term_ic - parent_ic));
        }

        Ok(InformationContent::new(delta))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::entity::Entity;
    use crate::test_utils::MockOntology;

    fn entity(id: &str, features: &[&str]) -> Entity<String, String> {
        let features: Vec<String> = features.iter().map(|s| s.to_string()).collect();
        Entity::new(id, features)
    }

    fn entities() -> Vec<Entity<String, String>> {
        vec![
            entity("e1", &["H"]),
            entity("e2", &["I"]),
            entity("e3", &["L"]),
            entity("e4", &["D", "E"]),
        ]
    }

    fn assert_ic<K>(ic: &InformationContent<String, K>, term: &str, expected: f64) {
        let actual = ic
            .get(&term.to_string())
            .unwrap_or_else(|| panic!("no IC for {term}"));
        assert!(
            (actual - expected).abs() < 1e-12,
            "IC({term}) = {actual}, expected {expected}"
        );
    }

    fn marginal() -> InformationContent<String, MarginalIC> {
        InformationContent::<String, MarginalIC>::marginal_ic::<String, _, _, _>(
            &entities(),
            &MockOntology::default(),
        )
        .unwrap()
    }

    fn conditional() -> InformationContent<String, ConditionalIC> {
        InformationContent::<String, ConditionalIC>::conditional_ic::<String, _, _, _>(
            &entities(),
            &MockOntology::default(),
        )
        .unwrap()
    }

    #[test]
    fn marginal_ic_counts_each_entity_once_per_term() {
        let ic = marginal();
        // A, B: e1, e2, e4 -> 3/4 (would be 4/4 = 0 if e4 were double-counted)
        assert_ic(&ic, "A", (4.0f64 / 3.0).log2());
        assert_ic(&ic, "B", (4.0f64 / 3.0).log2());
        assert_ic(&ic, "D", 1.0); // e1, e4 -> 2/4
        assert_ic(&ic, "H", 2.0); // e1 -> 1/4
        assert_ic(&ic, "K", 2.0); // second component, e3 -> 1/4
        assert_ic(&ic, "L", 2.0);
    }

    #[test]
    fn accessors_list_every_term_once() {
        let ic = marginal();
        // Every term reached by e1..e4: A..I via H, I, D, E; K, L via L.
        let mut terms: Vec<&str> = ic.term_ids().map(String::as_str).collect();
        terms.sort_unstable();
        assert_eq!(
            terms,
            ["A", "B", "C", "D", "E", "F", "G", "H", "I", "K", "L"]
        );
        assert_eq!(ic.len(), terms.len());
        assert_eq!(ic.iter().len(), ic.len());
        assert!(!ic.is_empty());
        assert!(ic.contains("H"));
        assert!(!ic.contains("J"));
        for (t, v) in ic.iter() {
            assert_eq!(ic.get(t), Some(v));
        }

        let empty = InformationContent::<String, MarginalIC>::new([]);
        assert!(empty.is_empty());
        assert_eq!(empty.len(), 0);
        assert_eq!(empty.iter().count(), 0);
    }

    #[test]
    fn marginal_ic_skips_unannotated_terms() {
        let ic = marginal();
        assert!(ic.get(&"J".to_string()).is_none()); // descendant of H only
        assert!(ic.get(&"M".to_string()).is_none()); // isolated
    }

    #[test]
    fn conditional_ic_roots_use_corpus_size() {
        let ic = conditional();
        assert_ic(&ic, "A", (4.0f64 / 3.0).log2()); // 3/4
        assert_ic(&ic, "K", 2.0); // 1/4
    }

    #[test]
    fn conditional_ic_single_parent() {
        let ic = conditional();
        assert_ic(&ic, "B", 0.0); // 3 / |A| = 3/3
        assert_ic(&ic, "C", 3.0f64.log2()); // 1 / |A| = 1/3
        assert_ic(&ic, "D", (3.0f64 / 2.0).log2()); // 2 / |B| = 2/3
        assert_ic(&ic, "L", 0.0); // 1 / |K| = 1/1
    }

    fn conditional_with(rule: ParentRule) -> InformationContent<String, ConditionalIC> {
        InformationContent::<String, ConditionalIC>::conditional_ic_with_rule::<String, _, _, _>(
            &entities(),
            &MockOntology::default(),
            rule,
        )
        .unwrap()
    }

    #[test]
    fn conditional_ic_multiple_parents_default_is_union() {
        // Phrank (Jagadeesh et al. 2019, Fig. 1a): G_pa(φ) = ∪ G_p
        let ic = conditional();
        // H: D={e1,e4} ∪ E={e1,e2,e4} = {e1,e2,e4}; H={e1} -> 1/3
        assert_ic(&ic, "H", 3.0f64.log2());
        // I: E ∪ F={e2} ∪ G={e2} = {e1,e2,e4}; I={e2} -> 1/3
        assert_ic(&ic, "I", 3.0f64.log2());
        assert_eq!(ParentRule::default(), ParentRule::AnyParent);
    }

    #[test]
    fn conditional_ic_multiple_parents_all_parents_rule_uses_intersection() {
        let ic = conditional_with(ParentRule::AllParents);
        // H: D ∩ E = {e1,e4}; H={e1} -> 1/2
        assert_ic(&ic, "H", 1.0);
        // I: E ∩ F ∩ G = {e2}; I={e2} -> 1/1
        assert_ic(&ic, "I", 0.0);
    }

    #[test]
    fn conditional_ic_rules_agree_on_roots_and_single_parents() {
        let any = conditional_with(ParentRule::AnyParent);
        let all = conditional_with(ParentRule::AllParents);
        for t in ["A", "B", "C", "D", "E", "F", "G", "K", "L"] {
            let (a, b) = (any.get(t).unwrap(), all.get(t).unwrap());
            assert!((a - b).abs() < 1e-12, "{t}: {a} vs {b}");
        }
    }
}
