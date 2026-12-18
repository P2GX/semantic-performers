//! p-values for the one-sided Phenomizer score (OSS-PV, Köhler et al. 2009).
//!
//! A raw similarity score is hard to interpret on its own: it depends on how many
//! query terms there are, how specific they are, and how many terms annotate the
//! disease. The paper therefore asks, for every disease `D` and query size `q`:
//! how often does a query of `q` terms chosen *at random* score at least as well
//! against `D`? That fraction is the p-value of the observed score. p-values of
//! all diseases are then corrected for multiple testing with Benjamini–Hochberg,
//! and diseases are ranked by p-value, ties broken by score.
//!
//! # Null model (as in the paper)
//!
//! * For every disease and every `q` in `1..=max_query_size` (paper: 10),
//!   `samples` random queries (paper: 100,000) of `q` **distinct** terms are
//!   drawn uniformly from a term pool (by default every term of the ontology,
//!   see [`IterID`]).
//! * Scores are rounded to four decimals before they are compared, as the paper
//!   did when it stored the distributions.
//! * A query with more than `max_query_size` distinct terms uses the
//!   distribution for `max_query_size`.
//!
//! The p-value is `(k + 1) / (N + 1)`, where `k` of the `N` random queries
//! scored at least as high as the observed score. The `+ 1` (the usual Monte
//! Carlo estimator, Phipson & Smyth 2010) keeps p-values above zero; the paper
//! does not say which estimator it used.
//!
//! # How the sampling is made cheap
//!
//! For a fixed disease `D`, the one-sided score of a query is the mean of
//! `m_D(t) = max { IC(a) : a ∈ anc*(t) ∩ closure(D) }` over its terms. `m_D` is
//! computed once for every pool term, so a random query costs `q` lookups.
//! Moreover, the first `q` of `max_query_size` distinct terms drawn uniformly
//! (partial Fisher–Yates) are themselves a uniform random `q`-subset, so one
//! draw of `max_query_size` terms yields one sample for every `q` at once.
//!
//! # Storage and accuracy
//!
//! A `(disease, q)` distribution with few distinct rounded scores is stored
//! exactly. Otherwise only the scores at selected ranks are kept: the 100
//! highest samples, then ranks growing by 2%. Counts, and therefore p-values,
//! are exact for `p <= 100 / samples` and otherwise overestimated by at most
//! 2%, smaller than the Monte Carlo error of `samples = 100,000` for
//! `p < 0.03`. This keeps a distribution at about 2 KB, so 12,000 diseases with
//! the paper's settings need roughly 250 MB.
//!
//! Only the one-sided score (Eq. 1) is supported: the reverse direction of the
//! symmetric score depends on the whole random query and has no such shortcut.

use super::{Phenomizer, PhenomizerScore};
use crate::error::SemperError;
use crate::ontology::traits::{GetAncestorIDs, IterID};
use crate::sim_matrix::{RectSimMatrix, SimilarityMatrix};
use crate::traits::{GetFeatures, GetTermID, IdentifyEntity};
use crate::utils::deduplicate::deduplicate;
use foldhash::HashMap as FoldHashMap;
use rayon::prelude::*;
use std::borrow::Cow;
use std::fmt::Debug;
use std::hash::Hash;
use std::iter::once;

type TermOf<O> = <O as GetAncestorIDs>::TermID;

/// Scores are compared after rounding to this many units per bit (four decimals).
const SCORE_SCALE: f64 = 10_000.0;

/// Settings of the Monte Carlo null model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NullModelConfig {
    /// Random queries per disease and query size. Paper: 100,000. The smallest
    /// possible p-value is `1 / (samples + 1)`.
    pub samples: usize,
    /// Largest query size with its own distribution. Paper: 10.
    pub max_query_size: usize,
    /// Seed of the random number generator. The same seed, pool and diseases give
    /// the same null model, whatever the number of threads.
    pub seed: u64,
}

impl Default for NullModelConfig {
    fn default() -> Self {
        Self {
            samples: 100_000,
            max_query_size: 10,
            seed: 0x5EED_5EED_5EED_5EED,
        }
    }
}

/// One disease's result for a query, from [`PhenomizerPValues::rank`].
#[derive(Clone, Debug, PartialEq)]
pub struct DiseaseHit<'m, ID> {
    pub disease: &'m ID,
    /// One-sided score `sim(Q → D)`, as [`Phenomizer`]'s `pair_similarity` gives it.
    pub score: f64,
    pub p_value: f64,
    /// Benjamini–Hochberg adjusted over all diseases of the model.
    pub adjusted_p_value: f64,
}

/// p-values for a cohort against all diseases, from
/// [`PhenomizerPValues::cross_p_values`]. Rows are diseases, columns cohort
/// entities, as in [`CrossSimilarity`](crate::traits::CrossSimilarity).
pub struct PValueMatrices<ID> {
    pub p_values: RectSimMatrix<ID>,
    /// Benjamini–Hochberg adjusted within each column (each cohort entity).
    pub adjusted_p_values: RectSimMatrix<ID>,
}

/// Samples ranked by score, from the highest (rank 1) to the lowest (rank
/// `samples`), are stored at these ranks only: every rank up to [`EXACT_TOP`],
/// then ranks growing by [`RANK_STEP`]. Shared by all distributions of a model.
struct RankGrid {
    ranks: Box<[u32]>,
}

/// The most extreme samples are always stored exactly.
const EXACT_TOP: u32 = 100;
/// Beyond them, consecutive stored ranks differ by at most this factor, which
/// bounds the (conservative) relative error of a count, and so of a p-value.
const RANK_STEP: f64 = 1.02;

impl RankGrid {
    fn new(samples: u32) -> Self {
        let mut ranks = Vec::new();
        let mut r = 1u32;
        while r < samples {
            ranks.push(r);
            r = if r < EXACT_TOP {
                r + 1
            } else {
                (r + 1).max((r as f64 * RANK_STEP).ceil() as u32)
            };
        }
        ranks.push(samples);
        Self {
            ranks: ranks.into_boxed_slice(),
        }
    }
}

/// Distribution of rounded random-query scores for one disease and query size.
enum ScoreTail {
    /// Every distinct rounded score, ascending, with the number of samples at or
    /// above it. Used when there are few distinct scores (e.g. `q = 1`).
    Exact {
        keys: Box<[u32]>,
        at_least: Box<[u32]>,
    },
    /// `keys[i]` is the score of the sample at rank `grid.ranks[i]`
    /// (non-increasing in `i`).
    Grid { keys: Box<[u32]> },
}

impl ScoreTail {
    fn from_keys(mut keys: Vec<u32>, grid: &RankGrid) -> Self {
        keys.sort_unstable();
        let n = keys.len();

        let mut distinct = Vec::new();
        let mut at_least = Vec::new();
        let mut i = 0;
        while i < n && distinct.len() <= grid.ranks.len() / 2 {
            distinct.push(keys[i]);
            at_least.push((n - i) as u32);
            let k = keys[i];
            while i < n && keys[i] == k {
                i += 1;
            }
        }
        if i == n {
            return Self::Exact {
                keys: distinct.into_boxed_slice(),
                at_least: at_least.into_boxed_slice(),
            };
        }

        Self::Grid {
            keys: grid.ranks.iter().map(|&r| keys[n - r as usize]).collect(),
        }
    }

    /// Number of samples with a rounded score `>= key`: exact for the
    /// [`EXACT_TOP`] most extreme samples or when stored exactly, otherwise an
    /// upper bound at most [`RANK_STEP`] times the true count.
    fn count_at_least(&self, key: u32, grid: &RankGrid) -> u32 {
        match self {
            Self::Exact { keys, at_least } => {
                let i = keys.partition_point(|&k| k < key);
                at_least.get(i).copied().unwrap_or(0)
            }
            Self::Grid { keys } => {
                // Stored entries with score >= key form a prefix.
                let i = keys.partition_point(|&k| k >= key);
                match i {
                    0 => 0,
                    _ if i == keys.len() => grid.ranks[i - 1],
                    // The true count lies in ranks[i - 1] ..= ranks[i] - 1.
                    _ => grid.ranks[i] - 1,
                }
            }
        }
    }
}

/// Monte Carlo null model for a fixed set of diseases, ready to score queries.
pub struct PhenomizerPValues<'a, O: GetAncestorIDs, ID> {
    phenomizer: &'a Phenomizer<O>,
    config: NullModelConfig,
    /// Term ID -> number. Pool terms are `0..n_pool`.
    index: FoldHashMap<&'a TermOf<O>, u32>,
    /// Term ID by number.
    terms: Vec<&'a TermOf<O>>,
    /// IC by number.
    ic: Vec<Option<f64>>,
    /// `anc*(t)` (sorted numbers) for every pool term.
    pool_ancestors: Vec<Box<[u32]>>,
    disease_ids: Vec<ID>,
    /// Sorted numbers of every term in each disease's annotation closure.
    disease_closures: Vec<Box<[u32]>>,
    grid: RankGrid,
    /// `null[d][q - 1]`.
    null: Vec<Box<[ScoreTail]>>,
}

impl<'a, O, ID> PhenomizerPValues<'a, O, ID>
where
    O: GetAncestorIDs + Sync,
    TermOf<O>: Eq + Hash + Debug + Sync,
    ID: Clone + Eq + Hash + Send + Sync,
{
    /// Builds the null model, drawing random query terms from every term of the
    /// ontology.
    ///
    /// For the HPO you may prefer [`with_pool`](Self::with_pool) restricted to the
    /// descendants of *Phenotypic abnormality*, since clinical queries come from
    /// that branch.
    ///
    /// # Errors
    ///
    /// * [`SemperError::InvalidInput`] if `phenomizer` uses the symmetric score,
    ///   if `samples` or `max_query_size` is zero, or if the pool has fewer than
    ///   `max_query_size` terms.
    /// * [`SemperError::MissingInformationContent`] if a term in a disease's
    ///   closure has no IC (cannot happen when the IC was computed from these
    ///   diseases).
    /// * Ontology errors while resolving ancestors.
    pub fn new<E>(
        phenomizer: &'a Phenomizer<O>,
        diseases: &'a [E],
        config: NullModelConfig,
    ) -> Result<Self, SemperError>
    where
        O: IterID<TermID = TermOf<O>>,
        E: IdentifyEntity<ID> + GetFeatures,
        E::Feature: GetTermID<TermOf<O>>,
    {
        Self::with_pool(phenomizer, diseases, phenomizer.ontology.iter_id(), config)
    }

    /// Like [`new`](Self::new), drawing random query terms from `pool` instead.
    /// Duplicate pool entries are ignored.
    pub fn with_pool<E>(
        phenomizer: &'a Phenomizer<O>,
        diseases: &'a [E],
        pool: impl IntoIterator<Item = &'a TermOf<O>>,
        config: NullModelConfig,
    ) -> Result<Self, SemperError>
    where
        E: IdentifyEntity<ID> + GetFeatures,
        E::Feature: GetTermID<TermOf<O>>,
    {
        if phenomizer.score != PhenomizerScore::OneSided {
            return Err(SemperError::InvalidInput(
                "p-values are only defined for the one-sided Phenomizer score".to_string(),
            ));
        }
        if config.samples == 0 || config.max_query_size == 0 {
            return Err(SemperError::InvalidInput(
                "samples and max_query_size must be at least 1".to_string(),
            ));
        }
        if config.samples > u32::MAX as usize {
            return Err(SemperError::InvalidInput(format!(
                "samples must be at most {}",
                u32::MAX
            )));
        }

        let mut index: FoldHashMap<&'a TermOf<O>, u32> = FoldHashMap::default();
        let mut terms: Vec<&'a TermOf<O>> = Vec::new();
        let mut number = |t: &'a TermOf<O>, terms: &mut Vec<&'a TermOf<O>>| -> u32 {
            *index.entry(t).or_insert_with(|| {
                terms.push(t);
                (terms.len() - 1) as u32
            })
        };

        for t in pool {
            number(t, &mut terms);
        }
        let n_pool = terms.len();
        if n_pool < config.max_query_size {
            return Err(SemperError::InvalidInput(format!(
                "the term pool has {n_pool} terms, fewer than max_query_size = {}",
                config.max_query_size
            )));
        }

        let ontology = &phenomizer.ontology;
        let mut pool_ancestors = Vec::with_capacity(n_pool);
        for i in 0..n_pool {
            let t = terms[i];
            let mut anc: Vec<u32> = once(t)
                .chain(ontology.get_ancestor_ids(t)?)
                .map(|a| number(a, &mut terms))
                .collect();
            anc.sort_unstable();
            anc.dedup();
            pool_ancestors.push(anc.into_boxed_slice());
        }

        let mut disease_ids = Vec::with_capacity(diseases.len());
        let mut disease_closures = Vec::with_capacity(diseases.len());
        for d in diseases {
            let mut closure = Vec::new();
            for f in d.features() {
                let t = f.term_id();
                closure.push(number(t, &mut terms));
                for a in ontology.get_ancestor_ids(t)? {
                    closure.push(number(a, &mut terms));
                }
            }
            closure.sort_unstable();
            closure.dedup();
            disease_ids.push(d.entity_id().clone());
            disease_closures.push(closure.into_boxed_slice());
        }

        let ic: Vec<Option<f64>> = terms.iter().map(|t| phenomizer.ic.get(*t)).collect();
        let grid = RankGrid::new(config.samples as u32);

        let null = disease_closures
            .par_iter()
            .enumerate()
            .map(|(i, closure)| {
                build_null(
                    closure,
                    &pool_ancestors,
                    &ic,
                    &terms,
                    &config,
                    &grid,
                    disease_seed(config.seed, i),
                )
            })
            .collect::<Result<Vec<_>, _>>()?;

        Ok(Self {
            phenomizer,
            config,
            index,
            terms,
            ic,
            pool_ancestors,
            disease_ids,
            disease_closures,
            grid,
            null,
        })
    }

    pub fn config(&self) -> &NullModelConfig {
        &self.config
    }

    /// Disease IDs in model order (the order they were given in).
    pub fn disease_ids(&self) -> &[ID] {
        &self.disease_ids
    }

    /// p-value of `score` against the disease at `disease` (model order) for a
    /// query of `query_size` distinct terms. `query_size == 0` gives `1.0`.
    ///
    /// # Panics
    ///
    /// If `disease` is out of range.
    pub fn p_value(&self, disease: usize, score: f64, query_size: usize) -> f64 {
        if query_size == 0 {
            return 1.0;
        }
        let q = query_size.min(self.config.max_query_size);
        let at_least = self.null[disease][q - 1].count_at_least(score_key(score), &self.grid);
        (at_least as f64 + 1.0) / (self.config.samples as f64 + 1.0)
    }

    /// One-sided scores of `query` against every disease (model order), and the
    /// number of distinct query terms.
    pub fn scores<F>(&self, query: &[F]) -> Result<(Vec<f64>, usize), SemperError>
    where
        F: GetTermID<TermOf<O>> + Sync,
    {
        let query_ancestors = self.query_ancestors(query)?;
        let q = query_ancestors.len();
        let scores = (0..self.disease_closures.len())
            .into_par_iter()
            .map(|d| self.score_against(&query_ancestors, d))
            .collect::<Result<Vec<_>, _>>()?;
        Ok((scores, q))
    }

    /// Every disease with its score, p-value and Benjamini–Hochberg adjusted
    /// p-value, best first: ascending p-value, ties by descending score, then
    /// model order.
    pub fn rank<F>(&self, query: &[F]) -> Result<Vec<DiseaseHit<'_, ID>>, SemperError>
    where
        F: GetTermID<TermOf<O>> + Sync,
    {
        let (scores, q) = self.scores(query)?;
        let p: Vec<f64> = (0..scores.len())
            .map(|d| self.p_value(d, scores[d], q))
            .collect();
        let adjusted = benjamini_hochberg(&p);

        let mut order: Vec<usize> = (0..scores.len()).collect();
        order.sort_by(|&a, &b| {
            p[a].total_cmp(&p[b])
                .then(scores[b].total_cmp(&scores[a]))
                .then(a.cmp(&b))
        });

        Ok(order
            .into_iter()
            .map(|d| DiseaseHit {
                disease: &self.disease_ids[d],
                score: scores[d],
                p_value: p[d],
                adjusted_p_value: adjusted[d],
            })
            .collect())
    }

    /// p-values of every cohort entity (columns) against every disease (rows).
    /// Adjusted p-values are corrected within each column.
    pub fn cross_p_values<E>(&self, cohort: &[E]) -> Result<PValueMatrices<ID>, SemperError>
    where
        E: IdentifyEntity<ID> + GetFeatures + Sync,
        E::Feature: GetTermID<TermOf<O>> + Sync,
    {
        let columns = cohort
            .par_iter()
            .map(|e| {
                let (scores, q) = self.scores(e.features())?;
                let p: Vec<f64> = (0..scores.len())
                    .map(|d| self.p_value(d, scores[d], q))
                    .collect();
                let adjusted = benjamini_hochberg(&p);
                Ok((p, adjusted))
            })
            .collect::<Result<Vec<_>, SemperError>>()?;

        let col_ids: Vec<ID> = cohort.iter().map(|e| e.entity_id().clone()).collect();
        let mut p_values =
            RectSimMatrix::from_ids(self.disease_ids.iter().cloned(), col_ids.iter().cloned());
        let mut adjusted_p_values =
            RectSimMatrix::from_ids(self.disease_ids.iter().cloned(), col_ids);
        for (j, (p, adj)) in columns.iter().enumerate() {
            for d in 0..p.len() {
                p_values.set_by_index(d, j, p[d]);
                adjusted_p_values.set_by_index(d, j, adj[d]);
            }
        }
        Ok(PValueMatrices {
            p_values,
            adjusted_p_values,
        })
    }

    /// `anc*(t)` as sorted term numbers for each distinct query term. Ancestors
    /// that no pool term or disease uses are dropped: they cannot match.
    fn query_ancestors<F>(&self, query: &[F]) -> Result<Vec<Cow<'_, [u32]>>, SemperError>
    where
        F: GetTermID<TermOf<O>>,
    {
        deduplicate(query)
            .into_iter()
            .map(|t| match self.index.get(t) {
                Some(&n) if (n as usize) < self.pool_ancestors.len() => {
                    Ok(Cow::Borrowed(&*self.pool_ancestors[n as usize]))
                }
                _ => {
                    let mut anc: Vec<u32> = once(t)
                        .chain(self.phenomizer.ontology.get_ancestor_ids(t)?)
                        .filter_map(|a| self.index.get(a).copied())
                        .collect();
                    anc.sort_unstable();
                    anc.dedup();
                    Ok(Cow::Owned(anc))
                }
            })
            .collect()
    }

    fn score_against(
        &self,
        query_ancestors: &[Cow<'_, [u32]>],
        disease: usize,
    ) -> Result<f64, SemperError> {
        if query_ancestors.is_empty() {
            return Ok(0.0);
        }
        let closure = &self.disease_closures[disease];
        let mut total = 0.0;
        for anc in query_ancestors {
            total += best_match(anc, closure, &self.ic, &self.terms)?;
        }
        Ok(total / query_ancestors.len() as f64)
    }
}

/// `max { IC(a) : a ∈ anc ∩ closure }`, `0.0` if the intersection is empty.
/// Both slices are sorted.
fn best_match<T: Debug>(
    anc: &[u32],
    closure: &[u32],
    ic: &[Option<f64>],
    terms: &[&T],
) -> Result<f64, SemperError> {
    let mut best: Option<f64> = None;
    let mut rest = closure;
    for &a in anc {
        match rest.binary_search(&a) {
            Ok(i) => {
                let v = ic[a as usize].ok_or_else(|| {
                    SemperError::MissingInformationContent(format!("{:?}", terms[a as usize]))
                })?;
                best = Some(best.map_or(v, |b| b.max(v)));
                rest = &rest[i + 1..];
            }
            Err(i) => rest = &rest[i..],
        }
    }
    Ok(best.unwrap_or(0.0))
}

fn build_null<T: Debug>(
    closure: &[u32],
    pool_ancestors: &[Box<[u32]>],
    ic: &[Option<f64>],
    terms: &[&T],
    config: &NullModelConfig,
    grid: &RankGrid,
    seed: u64,
) -> Result<Box<[ScoreTail]>, SemperError> {
    // m_D(t) for every pool term, with D's closure as a bitset (one bit test per
    // ancestor instead of a binary search).
    let mut in_closure = vec![0u64; ic.len().div_ceil(64)];
    for &c in closure {
        in_closure[c as usize / 64] |= 1 << (c % 64);
    }
    let mut values: Vec<f64> = pool_ancestors
        .iter()
        .map(|anc| {
            let mut best: Option<f64> = None;
            for &a in anc.iter() {
                if in_closure[a as usize / 64] >> (a % 64) & 1 == 1 {
                    let v = ic[a as usize].ok_or_else(|| {
                        SemperError::MissingInformationContent(format!("{:?}", terms[a as usize]))
                    })?;
                    best = Some(best.map_or(v, |b| b.max(v)));
                }
            }
            Ok(best.unwrap_or(0.0))
        })
        .collect::<Result<_, SemperError>>()?;

    let max_q = config.max_query_size;
    let n_pool = values.len() as u64;
    let mut keys: Vec<Vec<u32>> = (0..max_q)
        .map(|_| Vec::with_capacity(config.samples))
        .collect();
    let mut rng = SplitMix64(seed);

    for _ in 0..config.samples {
        // Partial Fisher–Yates: values[..max_q] becomes a uniform random ordered
        // sample of distinct pool terms, whatever order `values` was in.
        let mut sum = 0.0;
        for i in 0..max_q {
            let j = i + rng.below(n_pool - i as u64) as usize;
            values.swap(i, j);
            sum += values[i];
            keys[i].push(score_key(sum / (i + 1) as f64));
        }
    }

    Ok(keys
        .into_iter()
        .map(|k| ScoreTail::from_keys(k, grid))
        .collect())
}

#[inline]
fn score_key(score: f64) -> u32 {
    (score * SCORE_SCALE).round().max(0.0) as u32
}

/// Benjamini–Hochberg adjusted p-values, in input order.
fn benjamini_hochberg(p: &[f64]) -> Vec<f64> {
    let m = p.len();
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| p[a].total_cmp(&p[b]));
    let mut adjusted = vec![0.0; m];
    let mut running_min = 1.0f64;
    for rank in (0..m).rev() {
        let i = order[rank];
        running_min = running_min.min(p[i] * m as f64 / (rank + 1) as f64);
        adjusted[i] = running_min;
    }
    adjusted
}

fn disease_seed(seed: u64, disease: usize) -> u64 {
    let mut s = SplitMix64(seed ^ (disease as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    s.next_u64()
}

/// SplitMix64 (Steele, Lea & Flood 2014): small, fast and well distributed.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `0..n` without modulo bias (Lemire 2019). `n > 0`.
    fn below(&mut self, n: u64) -> u64 {
        let mut m = self.next_u64() as u128 * n as u128;
        if (m as u64) < n {
            let threshold = n.wrapping_neg() % n;
            while (m as u64) < threshold {
                m = self.next_u64() as u128 * n as u128;
            }
        }
        (m >> 64) as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::entity::Entity;
    use crate::ic::{InformationContent, MarginalIC};
    use crate::test_utils::MockOntology;
    use crate::traits::PairSimilarity;

    type Ent = Entity<String, String>;

    fn diseases() -> Vec<Ent> {
        vec![
            Entity::new("D1", ["J", "I"]),
            Entity::new("D2", ["G"]),
            Entity::new("D3", ["H", "F"]),
            Entity::new("D4", ["L"]),
            Entity::new("D5", ["D", "G", "L"]),
        ]
    }

    fn phenomizer(diseases: &[Ent]) -> Phenomizer<MockOntology> {
        let o = MockOntology::default();
        let ic = InformationContent::<String, MarginalIC>::marginal_ic(diseases, &o).unwrap();
        Phenomizer::new(o, ic)
    }
    fn pool() -> Vec<String> {
        MockOntology::default().iter_id().cloned().collect()
    }

    /// All `k`-subsets of `items`.
    fn subsets<T: Clone>(items: &[T], k: usize) -> Vec<Vec<T>> {
        if k == 0 {
            return vec![vec![]];
        }
        let mut out = Vec::new();
        for i in 0..items.len() {
            for mut rest in subsets(&items[i + 1..], k - 1) {
                rest.insert(0, items[i].clone());
                out.push(rest);
            }
        }
        out
    }

    #[test]
    fn scores_match_pair_similarity() {
        let ds = diseases();
        let p = phenomizer(&ds);
        let m = PhenomizerPValues::new(
            &p,
            &ds,
            NullModelConfig {
                samples: 10,
                ..Default::default()
            },
        )
        .unwrap();
        for query in [
            vec!["J"],
            vec!["I", "C", "I"],
            vec!["M"],
            vec!["L", "B"],
            vec![],
        ] {
            let query: Vec<String> = query.into_iter().map(String::from).collect();
            let (scores, q) = m.scores(&query).unwrap();
            assert_eq!(q, deduplicate::<String, String>(&query).len());
            for (d, disease) in ds.iter().enumerate() {
                let expected = p.pair_similarity(&query, disease.features()).unwrap();
                assert!((scores[d] - expected).abs() < 1e-12);
            }
        }
    }

    /// Monte Carlo p-values agree with exact ones obtained by scoring every
    /// possible query of size q with `pair_similarity`.
    #[test]
    fn monte_carlo_matches_exact_enumeration() {
        let ds = diseases();
        let p = phenomizer(&ds);
        let n = 40_000;
        let config = NullModelConfig {
            samples: n,
            max_query_size: 4,
            seed: 7,
        };
        let m = PhenomizerPValues::new(&p, &ds, config).unwrap();
        let pool = pool();

        let mut worst: f64 = 0.0;
        for q in 1..=4 {
            let all = subsets(&pool, q);
            for (d, disease) in ds.iter().enumerate() {
                let exact_keys: Vec<u32> = all
                    .iter()
                    .map(|s| score_key(p.pair_similarity(s, disease.features()).unwrap()))
                    .collect();
                let mut thresholds = exact_keys.clone();
                thresholds.sort_unstable();
                thresholds.dedup();
                for &k in &thresholds {
                    let exact =
                        exact_keys.iter().filter(|&&x| x >= k).count() as f64 / all.len() as f64;
                    let mc = m.p_value(d, k as f64 / SCORE_SCALE, q);
                    let sd = (exact * (1.0 - exact) / n as f64).sqrt();
                    let z = (mc - exact).abs() / (sd + 1.0 / n as f64);
                    worst = worst.max(z);
                    assert!(z < 5.0, "q={q} d={d} key={k}: mc {mc} vs exact {exact}");
                }
            }
        }
        assert!(worst > 0.0);
    }

    #[test]
    fn larger_queries_use_the_largest_distribution() {
        let ds = diseases();
        let p = phenomizer(&ds);
        let config = NullModelConfig {
            samples: 1000,
            max_query_size: 3,
            seed: 1,
        };
        let m = PhenomizerPValues::new(&p, &ds, config).unwrap();
        for d in 0..ds.len() {
            for s in [0.0, 0.5, 1.0, 2.0] {
                assert_eq!(m.p_value(d, s, 3), m.p_value(d, s, 7));
            }
            assert_eq!(m.p_value(d, 1.0, 0), 1.0);
        }
    }

    #[test]
    fn deterministic_for_a_seed() {
        let ds = diseases();
        let p = phenomizer(&ds);
        let config = NullModelConfig {
            samples: 2000,
            max_query_size: 3,
            seed: 42,
        };
        let a = PhenomizerPValues::new(&p, &ds, config).unwrap();
        let b = PhenomizerPValues::new(&p, &ds, config).unwrap();
        let query = vec!["I".to_string(), "D".to_string()];
        assert_eq!(a.rank(&query).unwrap(), b.rank(&query).unwrap());
    }

    #[test]
    fn rank_orders_by_p_then_score_and_adjusts() {
        let ds = diseases();
        let p = phenomizer(&ds);
        let m = PhenomizerPValues::new(
            &p,
            &ds,
            NullModelConfig {
                samples: 5000,
                ..Default::default()
            },
        )
        .unwrap();
        let query = vec!["J".to_string(), "I".to_string()];
        let hits = m.rank(&query).unwrap();
        assert_eq!(hits.len(), ds.len());
        assert_eq!(hits[0].disease, "D1");
        for w in hits.windows(2) {
            assert!(
                w[0].p_value < w[1].p_value
                    || (w[0].p_value == w[1].p_value && w[0].score >= w[1].score)
            );
        }
        let raw: Vec<f64> = hits.iter().map(|h| h.p_value).collect();
        let adj = benjamini_hochberg(&raw);
        for (h, a) in hits.iter().zip(adj) {
            assert_eq!(h.adjusted_p_value, a);
            assert!(h.adjusted_p_value >= h.p_value && h.adjusted_p_value <= 1.0);
        }
    }

    #[test]
    fn benjamini_hochberg_reference() {
        // Hand-computed: m = 5, sorted p = .01 .02 .03 .04 .5
        // raw p*m/rank: .05 .05 .05 .05 .5 -> step-up min keeps them.
        let adj = benjamini_hochberg(&[0.04, 0.5, 0.01, 0.03, 0.02]);
        let expected = [0.05, 0.5, 0.05, 0.05, 0.05];
        for (a, e) in adj.iter().zip(expected) {
            assert!((a - e).abs() < 1e-12, "{adj:?}");
        }
        let adj = benjamini_hochberg(&[0.01, 0.04, 0.03]);
        // .01*3/1 = .03; .03*3/2 = .045; .04*3/3 = .04 -> min from the top: .04, .04, .03
        let expected = [0.03, 0.04, 0.04];
        for (a, e) in adj.iter().zip(expected) {
            assert!((a - e).abs() < 1e-12, "{adj:?}");
        }
    }

    #[test]
    fn cross_p_values_match_rank() {
        let ds = diseases();
        let p = phenomizer(&ds);
        let m = PhenomizerPValues::new(
            &p,
            &ds,
            NullModelConfig {
                samples: 3000,
                ..Default::default()
            },
        )
        .unwrap();
        let cohort: Vec<Ent> = vec![
            Entity::new("P1", ["J", "I"]),
            Entity::new("P2", ["G"]),
            Entity::new("P3", ["M"]),
        ];
        let mats = m.cross_p_values(&cohort).unwrap();
        for patient in &cohort {
            for hit in m.rank(patient.features()).unwrap() {
                assert_eq!(
                    mats.p_values.get(hit.disease, patient.entity_id()),
                    Some(hit.p_value)
                );
                assert_eq!(
                    mats.adjusted_p_values.get(hit.disease, patient.entity_id()),
                    Some(hit.adjusted_p_value)
                );
            }
        }
    }

    #[test]
    fn query_terms_outside_the_pool_are_scored() {
        let ds = diseases();
        let p = phenomizer(&ds);
        // Pool without I and J: they are still valid query terms.
        let pool: Vec<String> = pool()
            .into_iter()
            .filter(|t| t != "I" && t != "J")
            .collect();
        let m = PhenomizerPValues::with_pool(
            &p,
            &ds,
            pool.iter(),
            NullModelConfig {
                samples: 10,
                max_query_size: 3,
                seed: 0,
            },
        )
        .unwrap();
        let query = vec!["J".to_string(), "I".to_string()];
        let (scores, _) = m.scores(&query).unwrap();
        for (d, disease) in ds.iter().enumerate() {
            let expected = p.pair_similarity(&query, disease.features()).unwrap();
            assert!((scores[d] - expected).abs() < 1e-12);
        }
    }

    #[test]
    fn invalid_configurations_are_rejected() {
        let ds = diseases();
        let sym = {
            let o = MockOntology::default();
            let ic = InformationContent::<String, MarginalIC>::marginal_ic(&ds, &o).unwrap();
            Phenomizer::symmetric(o, ic)
        };
        assert!(matches!(
            PhenomizerPValues::<_, String>::new(&sym, &ds, NullModelConfig::default()),
            Err(SemperError::InvalidInput(_))
        ));

        let p = phenomizer(&ds);
        for config in [
            NullModelConfig {
                samples: 0,
                ..Default::default()
            },
            NullModelConfig {
                max_query_size: 0,
                ..Default::default()
            },
            NullModelConfig {
                max_query_size: 14,
                ..Default::default()
            }, // pool has 13 terms
        ] {
            assert!(matches!(
                PhenomizerPValues::<_, String>::new(&p, &ds, config),
                Err(SemperError::InvalidInput(_))
            ));
        }
    }

    #[test]
    fn grid_counts_are_exact_in_the_tail_and_conservative_elsewhere() {
        let n = 100_000u32;
        let grid = RankGrid::new(n);
        let mut rng = SplitMix64(11);
        // Many distinct values and many ties.
        let keys: Vec<u32> = (0..n)
            .map(|_| (rng.below(30_000) + rng.below(30_000)) as u32 / 3)
            .collect();
        let tail = ScoreTail::from_keys(keys.clone(), &grid);
        assert!(matches!(tail, ScoreTail::Grid { .. }));

        let mut sorted = keys;
        sorted.sort_unstable();
        let exact = |k: u32| (sorted.len() - sorted.partition_point(|&x| x < k)) as u32;
        for k in (0..=21_000).step_by(7).chain([u32::MAX, 0]) {
            let (e, g) = (exact(k), tail.count_at_least(k, &grid));
            assert!(g >= e, "key {k}: {g} < exact {e}");
            assert!(
                g as f64 <= (e as f64 * RANK_STEP).max(e as f64 + 1.0),
                "key {k}: {g} vs {e}"
            );
            if e <= EXACT_TOP {
                assert_eq!(g, e, "key {k}");
            }
        }
    }

    #[test]
    fn few_distinct_scores_are_stored_exactly() {
        let grid = RankGrid::new(1000);
        let keys: Vec<u32> = (0..1000).map(|i| (i % 5) * 10).collect();
        let tail = ScoreTail::from_keys(keys, &grid);
        assert!(matches!(tail, ScoreTail::Exact { .. }));
        assert_eq!(tail.count_at_least(0, &grid), 1000);
        assert_eq!(tail.count_at_least(31, &grid), 200);
        assert_eq!(tail.count_at_least(41, &grid), 0);
    }

    #[test]
    fn below_is_in_range_and_roughly_uniform() {
        let mut rng = SplitMix64(3);
        let mut counts = [0usize; 7];
        for _ in 0..70_000 {
            counts[rng.below(7) as usize] += 1;
        }
        for c in counts {
            assert!((9_000..11_000).contains(&c), "{counts:?}");
        }
    }
}
