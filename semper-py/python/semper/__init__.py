"""Semantic similarity over biomedical ontologies, backed by the `semper` Rust crate.

Typical use::

    import semper

    hpo = semper.Ontology.load("hp.json")
    diseases = [semper.Entity("OMIM:154700", ["HP:0001166", "HP:0001519"]), ...]
    patients = semper.entities_from_phenopackets(paths)

    ic = semper.MarginalIC.from_entities(diseases, hpo)
    phenomizer = semper.Phenomizer(hpo, ic)
    scores = phenomizer.cross_similarity(diseases, patients)   # diseases x patients
    scores.to_pandas()
"""

from ._semper import (
    ConditionalIC,
    DeltaIC,
    DiseaseHit,
    Entity,
    InconsistentOntologyError,
    MarginalIC,
    MissingInformationContentError,
    Ontology,
    Phenomizer,
    PhenomizerPValues,
    Phrank,
    SemperError,
    SetSim,
    SimilarityMatrix,
    __version__,
    entities_from_phenopackets,
)

__all__ = [
    "ConditionalIC",
    "DeltaIC",
    "DiseaseHit",
    "Entity",
    "InconsistentOntologyError",
    "MarginalIC",
    "MissingInformationContentError",
    "Ontology",
    "Phenomizer",
    "PhenomizerPValues",
    "Phrank",
    "SemperError",
    "SetSim",
    "SimilarityMatrix",
    "__version__",
    "entities_from_phenopackets",
]
