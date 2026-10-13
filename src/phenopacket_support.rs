//#![cfg(feature = "phenopackets")]
use crate::entity::{Entity, Feature};
use crate::error::SemperError;
use phenopackets::schema::v2::Phenopacket;
use std::fmt::{Debug, Display};
use std::str::FromStr;

impl<ID, TID> TryFrom<&Phenopacket> for Entity<ID, Feature<TID>>
where
    TID: FromStr,
    TID::Err: Display + Debug,
    ID: From<String>,
{
    type Error = SemperError;

    fn try_from(pp: &Phenopacket) -> Result<Self, Self::Error> {
        let term_ids = pp
            .phenotypic_features
            .iter()
            .filter(|pf| !pf.excluded)
            .map(|pf| {
                let oc = pf.r#type.as_ref().ok_or_else(|| {
                    SemperError::InvalidInput(format!("{}: phenotypic feature without type", pp.id))
                })?;
                oc.id.parse::<TID>().map_err(|e| {
                    SemperError::InvalidInput(format!("{}: invalid term id {}: {e}", pp.id, oc.id))
                })
            })
            .collect::<Result<Vec<TID>, _>>()?;

        Ok(Entity::new(
            pp.id.clone(),
            term_ids.into_iter().map(Feature::new),
        ))
    }
}

impl<ID, TID> TryFrom<Phenopacket> for Entity<ID, Feature<TID>>
where
    TID: FromStr,
    TID::Err: Display + Debug,
    ID: From<String>,
{
    type Error = SemperError;

    fn try_from(pp: Phenopacket) -> Result<Self, Self::Error> {
        Entity::try_from(&pp)
    }
}

pub fn entities_from_phenopackets<'a, ID, TID>(
    pps: impl IntoIterator<Item = &'a Phenopacket>,
) -> Result<Vec<Entity<ID, Feature<TID>>>, SemperError>
where
    TID: FromStr,
    TID::Err: Display + Debug,
    ID: From<String>,
{
    pps.into_iter().map(Entity::try_from).collect()
}
