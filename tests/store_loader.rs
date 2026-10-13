use phenopackets::schema::v2::Phenopacket;
use semper::entity::{Entity, Feature};
use std::fmt::Debug;
use std::fs;
use std::path::{Path, PathBuf};
use walkdir::WalkDir;

pub fn read_phenopacket(path: &Path) -> Result<Phenopacket, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut value: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    fill_proto_defaults(&mut value);
    serde_json::from_value(value).map_err(|e| format!("{}: {e}", path.display()))
}

/// Protobuf JSON omits fields that hold their default value, but the `phenopackets`
/// crate's serde derive requires `vitalStatus.survivalTimeInDays`. Put the default back.
fn fill_proto_defaults(v: &mut serde_json::Value) {
    if let Some(vs) = v
        .pointer_mut("/subject/vitalStatus")
        .and_then(|x| x.as_object_mut())
    {
        vs.entry("survivalTimeInDays")
            .or_insert(serde_json::json!(0));
    }
}

/// Loads every phenopacket under `root`.
/// Works on the unzipped release (`<root>/0.1.27/<GENE>/<id>.json`)
/// and on a GitHub checkout (`notebooks/<GENE>/phenopackets/<id>.json`).
pub fn load_store<ID, TID>(root: PathBuf) -> (Vec<Entity<ID, Feature<TID>>>, Vec<String>)
where
    Entity<ID, Feature<TID>>: TryFrom<Phenopacket> + Debug,
    <Entity<ID, Feature<TID>> as TryFrom<Phenopacket>>::Error: Debug,
{
    let files: Vec<PathBuf> = WalkDir::new(root)
        .into_iter()
        .filter_map(Result::ok)
        .map(|e| e.into_path())
        .filter(|p| p.extension().is_some_and(|x| x == "json"))
        .filter(|p| is_phenopacket_path(p))
        .collect();

    let mut patients = Vec::with_capacity(files.len());
    let mut errors = Vec::new();
    for path in files {
        match read_phenopacket(&path) {
            Ok(pp) => match Entity::try_from(pp) {
                Ok(entity) => patients.push(entity),
                Err(e) => errors.push(format!("{}: {e:?}", path.display())),
            },
            Err(e) => errors.push(e),
        }
    }
    (patients, errors)
}

/// In a GitHub checkout, only files in `phenopackets/` folders are phenopackets
/// (`notebooks/` also contains other JSON). In the release, every JSON file is one.
fn is_phenopacket_path(p: &Path) -> bool {
    let in_repo = p.components().any(|c| c.as_os_str() == "notebooks");
    !in_repo
        || p.parent()
            .and_then(|d| d.file_name())
            .is_some_and(|n| n == "phenopackets")
}
