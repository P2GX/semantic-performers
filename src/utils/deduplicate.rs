use crate::traits::GetTermID;
use foldhash::HashSet as FoldHashSet;
use foldhash::HashSetExt;
use std::hash::Hash;

pub(crate) fn deduplicate<'a, F, TID>(features: &'a [F]) -> Vec<&'a TID>
where
    F: GetTermID<TID>,
    TID: Eq + Hash + 'a,
{
    let mut seen = FoldHashSet::with_capacity(features.len());
    features
        .iter()
        .map(|f| f.term_id())
        .filter(|t| seen.insert(*t))
        .collect()
}
