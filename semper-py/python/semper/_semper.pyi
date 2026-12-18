"""Type stubs for the compiled `semper._semper` extension."""

import os
from collections.abc import Iterable, Iterator, Mapping
from typing import Any, Literal, Protocol, SupportsFloat, final

import numpy as np
import numpy.typing as npt
from typing_extensions import Self, TypeAlias

__all__ = [
    "__version__",
    "Ontology",
    "Entity",
    "entities_from_phenopackets",
    "MarginalIC",
    "ConditionalIC",
    "DeltaIC",
    "Phrank",
    "SetSim",
    "Phenomizer",
    "SimilarityMatrix",
    "PhenomizerPValues",
    "DiseaseHit",
    "SemperError",
    "MissingInformationContentError",
    "InconsistentOntologyError",
]

__version__: str

class _TermIdLike(Protocol):
    """An object with `prefix` and `id`, such as `hpotk.TermId`."""

    @property
    def prefix(self) -> str: ...
    @property
    def id(self) -> str: ...

_Term: TypeAlias = str | _TermIdLike
"""A CURIE such as ``"HP:0001250"``, or an object with `prefix` and `id`."""

_Phenopacket: TypeAlias = Any
"""A ``phenopackets.Phenopacket`` (schema v2) protobuf message, its serialized
``bytes``, a ``dict`` or JSON ``str`` in Phenopacket JSON, or a path to a
``.json`` / binary file (optionally gzipped)."""

_EntityLike: TypeAlias = Entity | Any
"""An `Entity`, or a ``phenopackets.Phenopacket`` protobuf message."""

_Query: TypeAlias = _EntityLike | Iterable[_Term]
"""An `Entity`, a phenopacket message, or term IDs."""

_ICValues: TypeAlias = Mapping[_Term, float] | Iterable[tuple[_Term, float]]

class SemperError(Exception):
    """Base class of the errors raised by semper."""

class MissingInformationContentError(SemperError):
    """A term needed for a score has no value in the information content table."""

class InconsistentOntologyError(SemperError):
    """The ontology's ancestor and parent relations disagree."""

# --- ontology and entities ---------------------------------------------------------

@final
class Ontology:
    """An ontology loaded from an Obographs JSON file, such as ``hp.json``."""

    @staticmethod
    def load(path: str | os.PathLike[str]) -> Ontology:
        """Load an Obographs JSON file (plain or gzipped)."""
    @staticmethod
    def from_json(data: str | bytes) -> Ontology:
        """Load Obographs JSON given as text or bytes (gzipped bytes are accepted)."""
    @property
    def version(self) -> str | None:
        """The ontology release, or ``None`` if the file has none."""
    def __len__(self) -> int:
        """Number of current (non-obsolete) terms."""
    def __contains__(self, term: object, /) -> bool:
        """``True`` for a current term ID, or an obsolete alternative ID of one."""
    def term_ids(self) -> list[str]:
        """IDs of all current terms."""
    def label(self, term: _Term) -> str:
        """The term's name. Raises `KeyError` for an unknown term."""
    def primary_id(self, term: _Term) -> str:
        """The current ID of a term (resolves obsolete alternative IDs)."""
    def primary_ids(self, terms: Iterable[_Term]) -> list[str]:
        """`primary_id` for each term."""
    def parents(self, term: _Term, include_self: bool = False) -> list[str]: ...
    def children(self, term: _Term, include_self: bool = False) -> list[str]: ...
    def ancestors(self, term: _Term, include_self: bool = False) -> list[str]: ...
    def descendants(self, term: _Term, include_self: bool = False) -> list[str]: ...
    def normalize(
        self, entities: Iterable[_EntityLike], drop_unknown: bool = False
    ) -> list[Entity]:
        """Copies of `entities` with every feature mapped to its current term ID.

        Unknown terms raise `ValueError`, or are dropped with ``drop_unknown=True``.
        """

@final
class Entity:
    """Something annotated with ontology terms: a patient, a disease, a gene...

    Entities are immutable, hashable, picklable and compare by ID and features.
    """

    def __new__(cls, id: str, features: Iterable[_Term]) -> Self: ...
    @staticmethod
    def from_phenopacket(phenopacket: _Phenopacket) -> Entity:
        """Read an entity from a phenopacket (schema v2).

        The ID is the phenopacket ID and the features are its present (not
        excluded) phenotypic features.
        """
    @property
    def id(self) -> str: ...
    @property
    def features(self) -> list[str]: ...
    def __len__(self) -> int: ...
    def __eq__(self, value: object, /) -> bool: ...
    def __hash__(self) -> int: ...
    def __getnewargs__(self) -> tuple[str, list[str]]: ...

def entities_from_phenopackets(phenopackets: Iterable[_Phenopacket]) -> list[Entity]:
    """``[Entity.from_phenopacket(p) for p in phenopackets]``."""

# --- information content -------------------------------------------------------------
#
# Values are in bits (log2). Each kind is its own class so that a measure cannot
# be given the wrong kind of table.
# Iteration, `keys()`, `values()`, `items()` and `to_dict()` are sorted by term.

@final
class MarginalIC:
    """``IC(t) = -log2(|G_t| / |G|)``: for `Phenomizer`, and via `delta` for `SetSim`."""

    @staticmethod
    def from_entities(entities: Iterable[_EntityLike], ontology: Ontology) -> MarginalIC:
        """Compute marginal IC from an annotated corpus (annotations propagate to ancestors)."""
    @staticmethod
    def from_dict(values: _ICValues) -> MarginalIC:
        """A table from precomputed values (e.g. saved with `to_dict`), unchecked."""
    def delta(
        self, ontology: Ontology, aggregate: Literal["mean", "max"] = "mean"
    ) -> DeltaIC:
        """``IC(t) - agg over parents p of IC(p)``, the table `SetSim` uses."""
    def to_dict(self) -> dict[str, float]: ...
    def keys(self) -> list[str]: ...
    def values(self) -> list[float]: ...
    def items(self) -> list[tuple[str, float]]: ...
    def get(self, term: _Term, default: float | None = None) -> float | None: ...
    def __getitem__(self, key: _Term, /) -> float: ...
    def __contains__(self, key: object, /) -> bool: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[str]: ...
    def __reduce__(self) -> tuple[Any, tuple[dict[str, float]]]: ...

@final
class ConditionalIC:
    """``IC(t) = -log2(|G_t| / |G_pa(t)|)``: the table `Phrank` uses."""

    @staticmethod
    def from_entities(
        entities: Iterable[_EntityLike],
        ontology: Ontology,
        parent_rule: Literal["any", "all"] = "any",
    ) -> ConditionalIC:
        """Compute conditional IC. ``'any'`` is the published Phrank definition."""
    @staticmethod
    def from_dict(values: _ICValues) -> ConditionalIC:
        """A table from precomputed values (e.g. saved with `to_dict`), unchecked."""
    def to_dict(self) -> dict[str, float]: ...
    def keys(self) -> list[str]: ...
    def values(self) -> list[float]: ...
    def items(self) -> list[tuple[str, float]]: ...
    def get(self, term: _Term, default: float | None = None) -> float | None: ...
    def __getitem__(self, key: _Term, /) -> float: ...
    def __contains__(self, key: object, /) -> bool: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[str]: ...
    def __reduce__(self) -> tuple[Any, tuple[dict[str, float]]]: ...

@final
class DeltaIC:
    """Delta IC for `SetSim`; build it with `MarginalIC.delta`."""

    @staticmethod
    def from_dict(values: _ICValues) -> DeltaIC:
        """A table from precomputed values (e.g. saved with `to_dict`), unchecked."""
    def to_dict(self) -> dict[str, float]: ...
    def keys(self) -> list[str]: ...
    def values(self) -> list[float]: ...
    def items(self) -> list[tuple[str, float]]: ...
    def get(self, term: _Term, default: float | None = None) -> float | None: ...
    def __getitem__(self, key: _Term, /) -> float: ...
    def __contains__(self, key: object, /) -> bool: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Iterator[str]: ...
    def __reduce__(self) -> tuple[Any, tuple[dict[str, float]]]: ...

# --- results ---------------------------------------------------------------------------

@final
class SimilarityMatrix:
    """Scores between row and column entities, labelled by entity ID.

    ``m[row_id, col_id]`` reads one cell; ``numpy.asarray(m)``, `to_numpy` and
    `to_pandas` convert the whole matrix.
    """

    @property
    def shape(self) -> tuple[int, int]: ...
    @property
    def row_ids(self) -> list[str]: ...
    @property
    def col_ids(self) -> list[str]: ...
    def to_numpy(self) -> npt.NDArray[np.float64]: ...
    def to_pandas(self) -> Any:
        """A ``pandas.DataFrame`` (requires pandas)."""
    def row(self, id: str) -> npt.NDArray[np.float64]: ...
    def col(self, id: str) -> npt.NDArray[np.float64]: ...
    def __getitem__(self, key: tuple[str, str], /) -> float: ...
    def __array__(
        self, dtype: npt.DTypeLike | None = None, copy: bool | None = None
    ) -> npt.NDArray[Any]: ...
    def __len__(self) -> int: ...

# --- measures --------------------------------------------------------------------------
#
# Every measure has `pair_similarity(a, b)`, `cohort_similarity(entities)` (all
# pairs; the diagonal is 0.0 unless `diagonal=True`) and
# `cross_similarity(rows, cols)` (e.g. diseases x patients). Entity IDs label the
# matrices and must be unique.

@final
class Phrank:
    """Phrank (Jagadeesh et al. 2019)."""

    def __new__(cls, ontology: Ontology, ic: ConditionalIC) -> Self: ...
    @property
    def ontology(self) -> Ontology: ...
    def pair_similarity(self, a: _Query, b: _Query) -> float: ...
    def cohort_similarity(
        self, entities: Iterable[_EntityLike], *, diagonal: bool = False
    ) -> SimilarityMatrix: ...
    def cross_similarity(
        self, rows: Iterable[_EntityLike], cols: Iterable[_EntityLike]
    ) -> SimilarityMatrix: ...

@final
class SetSim:
    """SetSim (``'none'``), NSetSim (``'union'``) and RASetSim
    (``'reciprocal_average'``), after Coleman et al. 2025.

    The normalised scores need a delta IC for every term of both closures, so
    build the table from a corpus that covers every entity you will score.
    """

    def __new__(
        cls,
        ontology: Ontology,
        ic: DeltaIC,
        normalization: Literal["none", "union", "reciprocal_average"] = "none",
    ) -> Self: ...
    @property
    def ontology(self) -> Ontology: ...
    @property
    def normalization(self) -> Literal["none", "union", "reciprocal_average"]: ...
    def pair_similarity(self, a: _Query, b: _Query) -> float: ...
    def cohort_similarity(
        self, entities: Iterable[_EntityLike], *, diagonal: bool = False
    ) -> SimilarityMatrix: ...
    def cross_similarity(
        self, rows: Iterable[_EntityLike], cols: Iterable[_EntityLike]
    ) -> SimilarityMatrix: ...

@final
class Phenomizer:
    """Phenomizer (Köhler et al. 2009).

    `pair_similarity(a, b)` scores query `a` against disease `b`;
    `cross_similarity(diseases, patients)` has diseases as rows. The cohort
    matrix always uses the symmetric score.
    """

    def __new__(
        cls,
        ontology: Ontology,
        ic: MarginalIC,
        score: Literal["one_sided", "symmetric"] = "one_sided",
    ) -> Self: ...
    @property
    def ontology(self) -> Ontology: ...
    @property
    def score(self) -> Literal["one_sided", "symmetric"]: ...
    def pair_similarity(self, a: _Query, b: _Query) -> float: ...
    def cohort_similarity(
        self, entities: Iterable[_EntityLike], *, diagonal: bool = False
    ) -> SimilarityMatrix: ...
    def cross_similarity(
        self, rows: Iterable[_EntityLike], cols: Iterable[_EntityLike]
    ) -> SimilarityMatrix: ...

# --- p-values ---------------------------------------------------------------------------

@final
class DiseaseHit:
    """One disease's result for a query."""

    @property
    def disease(self) -> str: ...
    @property
    def score(self) -> float: ...
    @property
    def p_value(self) -> float: ...
    @property
    def adjusted_p_value(self) -> float:
        """Benjamini–Hochberg adjusted over all diseases of the model."""

@final
class PhenomizerPValues:
    """Monte Carlo p-values for the one-sided Phenomizer score (OSS-PV).

    Building the null model is the expensive step (paper settings:
    ``samples=100_000``, ``max_query_size=10``). For the HPO, a pool of
    ``hpo.descendants("HP:0000118")`` matches clinical queries better than the
    default (every ontology term).
    """

    def __new__(
        cls,
        phenomizer: Phenomizer,
        diseases: Iterable[_EntityLike],
        *,
        samples: int = 100_000,
        max_query_size: int = 10,
        seed: int | None = None,
        pool: Iterable[_Term] | None = None,
    ) -> Self: ...
    @property
    def disease_ids(self) -> list[str]: ...
    @property
    def samples(self) -> int: ...
    @property
    def max_query_size(self) -> int: ...
    @property
    def seed(self) -> int: ...
    def __len__(self) -> int: ...
    def rank(self, query: _Query) -> list[DiseaseHit]:
        """All diseases, best first (ascending p-value, ties by descending score)."""
    def scores(self, query: _Query) -> tuple[npt.NDArray[np.float64], int]:
        """Scores against every disease (model order) and the number of distinct query terms."""
    def p_value(self, disease: str, score: SupportsFloat, query_size: int) -> float: ...
    def cross_p_values(
        self, cohort: Iterable[_EntityLike]
    ) -> tuple[SimilarityMatrix, SimilarityMatrix]:
        """``(p_values, adjusted_p_values)``, diseases x cohort; adjusted per column."""
