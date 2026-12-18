# semper (Python)

Python bindings for [`semper`](../), the Rust crate that unifies semantic
similarity algorithms over biomedical ontologies: **Phrank**, **SetSim /
NSetSim / RASetSim** and **Phenomizer** (with Monte Carlo p-values).

All the work happens in Rust, in parallel, with the GIL released. The bindings
live entirely in this directory: the `semper` crate has no PyO3 dependency and
stays a plain Rust crate.

## Install

Building needs a Rust toolchain and [maturin](https://www.maturin.rs/).

```bash
cd semper-py
pip install .                     # or: maturin develop --release (inside a venv)
pip install ".[test]"             # with pytest, pandas and phenopackets
```

One `abi3` wheel works on every CPython ≥ 3.10: `maturin build --release`.

## Quick start

```python
from pathlib import Path

import semper

hpo = semper.Ontology.load("hp.json")          # Obographs JSON, plain or .gz

diseases = [
    semper.Entity("OMIM:154700", ["HP:0001166", "HP:0001519", "HP:0000545"]),
    semper.Entity("OMIM:609192", ["HP:0001166", "HP:0004322"]),
    # ...
]

# Patients straight from phenopackets (files, JSON, dicts or protobuf messages).
patients = semper.entities_from_phenopackets(sorted(Path("cohort/").glob("*.json")))

ic = semper.MarginalIC.from_entities(diseases, hpo)
phenomizer = semper.Phenomizer(hpo, ic)

scores = phenomizer.cross_similarity(diseases, patients)   # rows: diseases, cols: patients
scores["OMIM:154700", "patient-1"]
scores.to_pandas()                                          # or numpy.asarray(scores)
```

See [`examples/quickstart.py`](examples/quickstart.py) for a runnable version
on the toy HPO in this repository.

## API at a glance

| Python                                   | Rust (`semper`)                                        |
|------------------------------------------|--------------------------------------------------------|
| `Ontology.load(path)`                    | `ontolius` `MinimalCsrOntology`                        |
| `Entity(id, features)`                   | `Entity<String, Feature<TermId>>`                      |
| `Entity.from_phenopacket(pp)`            | `TryFrom<&Phenopacket>` (`phenopackets` feature)       |
| `entities_from_phenopackets(pps)`        | `phenopacket_support::entities_from_phenopackets`      |
| `MarginalIC.from_entities(es, o)`        | `InformationContent::marginal_ic`                      |
| `ConditionalIC.from_entities(es, o, parent_rule="any"\|"all")` | `conditional_ic_with_rule`       |
| `marginal.delta(o, aggregate="mean"\|"max")` | `delta_ic_with`                                    |
| `Phrank(o, conditional)`                 | `Phrank`                                               |
| `SetSim(o, delta, normalization="none"\|"union"\|"reciprocal_average")` | `SetSim::with_normalization` |
| `Phenomizer(o, marginal, score="one_sided"\|"symmetric")` | `Phenomizer::with_score`              |
| `m.pair_similarity(a, b)`                | `PairSimilarity`                                       |
| `m.cohort_similarity(es, diagonal=False)`| `CohortSimilarity`                                     |
| `m.cross_similarity(rows, cols)`         | `CrossSimilarity`                                      |
| `PhenomizerPValues(phenomizer, diseases, samples=, max_query_size=, seed=, pool=)` | `PhenomizerPValues::with_pool` |

Each IC kind is its own class, so — as in Rust — a measure rejects the wrong
kind of table (`Phrank(hpo, MarginalIC(...))` raises `TypeError`). IC values
are in bits; tables can be saved and restored with `to_dict()` /
`from_dict()` and are picklable.

### Inputs

* **Term IDs** are CURIE strings (`"HP:0001250"`) or any object with `prefix`
  and `id` attributes (e.g. `hpotk.TermId`).
* **Entities** are `Entity` objects or `phenopackets.Phenopacket` messages,
  given as any iterable. `pair_similarity` and `PhenomizerPValues.rank` also
  take a plain list of term IDs.
* **Phenopackets** (`Entity.from_phenopacket`) may be a protobuf message, its
  serialized `bytes`, a `dict` or JSON `str`, or a path to a `.json` / binary
  file, optionally gzipped. Excluded phenotypic features are left out.

### What the bindings add on top of the crate

* **Term IDs are checked against the ontology.** Obsolete alternative IDs are
  mapped to their current term, and a term the ontology does not know raises
  `ValueError` naming the entity. `hpo.normalize(entities, drop_unknown=True)`
  returns copies with unknown terms dropped instead.
* **Entity IDs must be unique** in `cohort_similarity`, `cross_similarity` and
  `PhenomizerPValues`: they label the matrix rows and columns.
* **`cohort_similarity(..., diagonal=True)`** fills the diagonal with each
  entity's self-similarity; by default it is `0.0`, as in the crate.
* Results come back as a `SimilarityMatrix` labelled by entity ID, with
  NumPy (`numpy.asarray(m)`, `m.row(id)`, `m.col(id)`) and pandas
  (`m.to_pandas()`) conversion.

### Things to know

* **Phenomizer direction.** `pair_similarity(query, disease)`; in
  `cross_similarity(diseases, patients)` every cell is `sim(patient → disease)`
  with the one-sided score. The cohort matrix is always symmetric.
* **NSetSim / RASetSim** need a delta IC for every term of both closures, so
  build the table from a corpus that covers everything you will score (e.g.
  `MarginalIC.from_entities(diseases + patients, hpo).delta(hpo)`); otherwise
  `MissingInformationContentError` is raised.
* **p-values.** The null model is built once, in the constructor; paper
  settings (`samples=100_000`, `max_query_size=10`) take a while on the full
  disease set. For the HPO pass `pool=hpo.descendants("HP:0000118")`.

### Errors

| Exception                           | When                                                |
|-------------------------------------|-----------------------------------------------------|
| `ValueError`                        | invalid CURIE, unknown term, duplicate entity ID, bad option |
| `TypeError`                         | wrong kind of argument (e.g. wrong IC class)        |
| `semper.MissingInformationContentError` | a term needed for a score has no IC             |
| `semper.InconsistentOntologyError`  | parent and ancestor relations disagree              |
| `semper.SemperError`                | base class of the two above                         |

## Development

```bash
cd semper-py
python -m venv .venv && source .venv/bin/activate
pip install maturin pytest pandas phenopackets mypy
maturin develop --release
pytest                                   # Python tests (incl. the SetSim golden data)
python -m mypy.stubtest semper._semper   # stubs match the extension
cargo clippy --all-targets && cargo test
```

`semper-py` is its own Cargo workspace, so `cargo test` in the repository root
only builds and tests the `semper` crate, exactly as before.

### Layout

```
semper-py/
├── Cargo.toml              # cdylib `_semper`, depends on `semper` with `phenopackets`
├── pyproject.toml          # maturin build, Python package `semper`
├── src/
│   ├── lib.rs              # module definition
│   ├── ontology.rs         # Ontology + Arc-backed ontology handle for the crate
│   ├── entity.rs           # Entity + phenopacket decoding (protobuf / JSON)
│   ├── ic.rs               # MarginalIC, ConditionalIC, DeltaIC
│   ├── measures.rs         # Phrank, SetSim, Phenomizer
│   ├── pvalues.rs          # PhenomizerPValues, DiseaseHit
│   ├── matrix.rs           # SimilarityMatrix
│   ├── terms.rs            # term ID parsing
│   └── errors.rs           # exception mapping
├── python/semper/          # __init__.py, _semper.pyi (type stubs), py.typed
├── tests/                  # pytest suite
└── examples/quickstart.py
```
