"""Rank diseases for a patient with each measure, on the toy HPO in the repository.

Run from `semper-py/` after `maturin develop`:

    python examples/quickstart.py
"""

from pathlib import Path

import semper

DATA = Path(__file__).resolve().parents[2] / "tests" / "data" / "setsim"

hpo = semper.Ontology.load(DATA / "hp.toy.json")
print(hpo)

# Diseases and their phenotypes (in practice: parsed from phenotype.hpoa).
diseases = [
    semper.Entity("DISEASE:1", ["HP:0004026", "HP:0003981", "HP:0001166"]),
    semper.Entity("DISEASE:2", ["HP:0004021", "HP:0032648"]),
    semper.Entity("DISEASE:3", ["HP:0001433", "HP:0002813", "HP:0025032"]),
    semper.Entity("DISEASE:4", ["HP:0001631", "HP:0011153", "HP:0040072"]),
]

# A patient, e.g. from a phenopacket: semper.Entity.from_phenopacket("patient.json")
patient = semper.Entity("patient-1", ["HP:0004026", "HP:0001166"])

# Information content comes from the annotated corpus.
marginal = semper.MarginalIC.from_entities(diseases, hpo)
conditional = semper.ConditionalIC.from_entities(diseases, hpo)
delta = semper.MarginalIC.from_entities(diseases + [patient], hpo).delta(hpo)

phenomizer = semper.Phenomizer(hpo, marginal)
measures: dict[str, semper.Phenomizer | semper.Phrank | semper.SetSim] = {
    "Phenomizer": phenomizer,
    "Phrank": semper.Phrank(hpo, conditional),
    "RASetSim": semper.SetSim(hpo, delta, normalization="reciprocal_average"),
}

for name, measure in measures.items():
    scores = measure.cross_similarity(diseases, [patient])  # diseases x patients
    column = scores.col(patient.id)
    best = int(column.argmax())
    print(f"{name:>10}: best match {scores.row_ids[best]}, score {column[best]:.3f}")

# p-values for the one-sided Phenomizer score.
model = semper.PhenomizerPValues(
    phenomizer,
    diseases,
    samples=10_000,
    max_query_size=4,
    pool=hpo.descendants("HP:0000118"),
)
for hit in model.rank(patient):
    print(f"{hit.disease}: score={hit.score:.3f} p={hit.p_value:.4f} adjusted={hit.adjusted_p_value:.4f}")
