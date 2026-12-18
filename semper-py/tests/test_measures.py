import itertools
import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import semper
from conftest import hp

LN2 = math.log(2)


# --- independent reference implementations -----------------------------------


def closure(o: semper.Ontology, terms) -> set[str]:
    return {a for t in terms for a in o.ancestors(t, include_self=True)}


def ref_phrank(o, ic, a, b) -> float:
    return sum(ic[t] for t in closure(o, a) & closure(o, b))


def ref_phenomizer_one_sided(o, ic, q, d) -> float:
    q = list(dict.fromkeys(q))
    if not q:
        return 0.0
    cd = closure(o, d)
    total = 0.0
    for t in q:
        common = [ic[a] for a in o.ancestors(t, include_self=True) if a in cd]
        total += max(common, default=0.0)
    return total / len(q)


# --- fixtures ------------------------------------------------------------------


@pytest.fixture(scope="module")
def diseases(samples):
    return samples[:8]


@pytest.fixture(scope="module")
def patients(samples):
    return samples[8:]


# --- SetSim against the reference package ---------------------------------------


@pytest.mark.parametrize("agg", ["mean", "max"])
@pytest.mark.parametrize(
    "name,normalization,scale",
    [("setsim", "none", LN2), ("nsetsim", "union", 1.0), ("rasetsim", "reciprocal_average", 1.0)],
)
def test_setsim_matches_reference_package(toy_hpo, samples, golden, agg, name, normalization, scale):
    ic = semper.MarginalIC.from_entities(samples, toy_hpo).delta(toy_hpo, aggregate=agg)
    sim = semper.SetSim(toy_hpo, ic, normalization=normalization)
    assert sim.normalization == normalization
    want = np.array(golden["scores"][f"{name}/{agg}"])

    cross = sim.cross_similarity(samples, samples)
    np.testing.assert_allclose(np.asarray(cross) * scale, want, rtol=1e-9, atol=1e-12)

    cohort = sim.cohort_similarity(samples, diagonal=True)
    np.testing.assert_allclose(cohort.to_numpy() * scale, want, rtol=1e-9, atol=1e-12)

    for (i, a), (j, b) in itertools.product(enumerate(samples[:5]), repeat=2):
        assert sim.pair_similarity(a, b) * scale == pytest.approx(want[i, j], rel=1e-9, abs=1e-12)


def test_setsim_with_the_reference_packages_own_table(toy_hpo, samples, golden):
    table = dict(golden["delta_ic"]["mean"])
    table["HP:0000001"] = 0.0
    sim = semper.SetSim(toy_hpo, semper.DeltaIC.from_dict(table))
    want = np.array(golden["scores"]["setsim/mean"])
    np.testing.assert_allclose(sim.cross_similarity(samples, samples).to_numpy(), want, rtol=1e-9)


def test_setsim_rejects_unknown_normalization(toy_hpo, samples):
    ic = semper.MarginalIC.from_entities(samples, toy_hpo).delta(toy_hpo)
    with pytest.raises(ValueError, match="normalization"):
        semper.SetSim(toy_hpo, ic, normalization="jaccard")


# --- Phrank and Phenomizer against first principles -----------------------------------


def test_phrank_matches_reference(toy_hpo, samples, diseases, patients):
    ic = semper.ConditionalIC.from_entities(samples, toy_hpo)
    phrank = semper.Phrank(toy_hpo, ic)
    cross = phrank.cross_similarity(diseases, patients)
    assert cross.shape == (len(diseases), len(patients))
    for d, p in itertools.product(diseases, patients):
        want = ref_phrank(toy_hpo, ic, d.features, p.features)
        assert cross[d.id, p.id] == pytest.approx(want)
        assert phrank.pair_similarity(d, p) == pytest.approx(want)
        assert phrank.pair_similarity(d.features, p.features) == pytest.approx(want)


@pytest.mark.parametrize("score", ["one_sided", "symmetric"])
def test_phenomizer_matches_reference(toy_hpo, samples, diseases, patients, score):
    ic = semper.MarginalIC.from_entities(diseases, toy_hpo)
    phen = semper.Phenomizer(toy_hpo, ic, score=score)
    assert phen.score == score

    def ref(q, d):
        one = ref_phenomizer_one_sided(toy_hpo, ic, q, d)
        if score == "one_sided":
            return one
        return 0.5 * one + 0.5 * ref_phenomizer_one_sided(toy_hpo, ic, d, q)

    # Patient terms may be missing from an IC built from diseases only: Phenomizer
    # only looks up common ancestors, which all lie in the disease closure.
    cross = phen.cross_similarity(diseases, patients)
    for d, p in itertools.product(diseases, patients):
        want = ref(p.features, d.features)
        assert cross[d.id, p.id] == pytest.approx(want), (d.id, p.id)
        assert phen.pair_similarity(p, d) == pytest.approx(want)


def test_phenomizer_cohort_is_symmetric(toy_hpo, samples, diseases):
    ic = semper.MarginalIC.from_entities(samples, toy_hpo)
    one_sided = semper.Phenomizer(toy_hpo, ic)
    symmetric = semper.Phenomizer(toy_hpo, ic, score="symmetric")
    m = one_sided.cohort_similarity(diseases)
    a = m.to_numpy()
    np.testing.assert_allclose(a, a.T)
    for x, y in itertools.combinations(diseases, 2):
        assert m[x.id, y.id] == pytest.approx(symmetric.pair_similarity(x, y))


# --- matrix behaviour -----------------------------------------------------------


@pytest.fixture(scope="module")
def phrank(toy_hpo, samples):
    return semper.Phrank(toy_hpo, semper.ConditionalIC.from_entities(samples, toy_hpo))


def test_cohort_matrix(phrank, samples):
    m = phrank.cohort_similarity(samples)
    ids = [s.id for s in samples]
    assert m.shape == (len(ids), len(ids)) and len(m) == len(ids)
    assert m.row_ids == ids and m.col_ids == ids
    a = np.asarray(m)
    assert a.dtype == np.float64
    np.testing.assert_array_equal(np.diag(a), 0.0)  # as in the core crate
    np.testing.assert_allclose(a, a.T)

    d = phrank.cohort_similarity(samples, diagonal=True).to_numpy()
    for i, s in enumerate(samples):
        assert d[i, i] == pytest.approx(phrank.pair_similarity(s, s))
    off = ~np.eye(len(ids), dtype=bool)
    np.testing.assert_array_equal(d[off], a[off])


def test_matrix_accessors(phrank, samples):
    rows, cols = samples[:3], samples[3:7]
    m = phrank.cross_similarity(rows, cols)
    a = m.to_numpy()
    np.testing.assert_array_equal(m.row(rows[1].id), a[1])
    np.testing.assert_array_equal(m.col(cols[2].id), a[:, 2])
    assert m[rows[0].id, cols[0].id] == a[0, 0]
    assert np.asarray(m, dtype=np.float32).dtype == np.float32
    with pytest.raises(KeyError):
        m["nope", cols[0].id]
    with pytest.raises(KeyError):
        m.row(cols[0].id)  # a column ID is not a row ID
    assert "shape=(3, 4)" in repr(m)


def test_to_pandas(phrank, samples):
    pd = pytest.importorskip("pandas")
    df = phrank.cross_similarity(samples[:2], samples[2:5]).to_pandas()
    assert isinstance(df, pd.DataFrame)
    assert list(df.index) == [s.id for s in samples[:2]]
    assert list(df.columns) == [s.id for s in samples[2:5]]


def test_empty_inputs(phrank, samples):
    assert phrank.cohort_similarity([]).shape == (0, 0)
    assert phrank.cross_similarity([], samples).to_numpy().shape == (0, len(samples))
    assert phrank.pair_similarity([], samples[0]) == 0.0


# --- input handling ----------------------------------------------------------------


def test_duplicate_ids_are_rejected(phrank, samples):
    dup = samples[:3] + [semper.Entity(samples[0].id, samples[5].features)]
    with pytest.raises(ValueError, match="more than once"):
        phrank.cohort_similarity(dup)
    with pytest.raises(ValueError, match="cols"):
        phrank.cross_similarity(samples, dup)


def test_unknown_terms_are_rejected(phrank, samples):
    bad = semper.Entity("bad", ["HP:7777777"])
    with pytest.raises(ValueError, match="entity 'bad'"):
        phrank.cross_similarity([bad], samples)
    with pytest.raises(ValueError, match="HP:7777777"):
        phrank.pair_similarity(["HP:7777777"], samples[0])


def test_bad_argument_types(phrank, samples):
    with pytest.raises(TypeError, match="iterable of Entity"):
        phrank.cohort_similarity("HP:0004026")
    with pytest.raises(TypeError, match="item 1"):
        phrank.cohort_similarity([samples[0], "HP:0004026"])
    with pytest.raises(TypeError, match="expected an Entity"):
        phrank.pair_similarity(3, samples[0])
    with pytest.raises(TypeError):
        semper.Entity("x", "HP:0004026")  # a str is not a list of terms


def test_generators_and_sets_are_accepted(phrank, samples):
    m = phrank.cross_similarity((s for s in samples[:2]), iter(samples[2:4]))
    assert m.shape == (2, 2)
    a, b = samples[3], samples[5]
    assert phrank.pair_similarity(set(a.features), tuple(b.features)) == pytest.approx(
        phrank.pair_similarity(a, b)
    )


def test_missing_ic_raises(toy_hpo, samples):
    phrank = semper.Phrank(toy_hpo, semper.ConditionalIC.from_dict({}))
    with pytest.raises(semper.MissingInformationContentError, match=r"for term HP:\d{7}$"):
        phrank.pair_similarity(samples[0], samples[0])
    assert issubclass(semper.MissingInformationContentError, semper.SemperError)


def test_threads_run_in_parallel_safely(phrank, samples):
    want = phrank.cohort_similarity(samples).to_numpy()
    with ThreadPoolExecutor(4) as pool:
        got = list(pool.map(lambda _: phrank.cohort_similarity(samples).to_numpy(), range(8)))
    for g in got:
        np.testing.assert_array_equal(g, want)


def test_entity_basics():
    e = semper.Entity("p1", ["HP:0004026", "HP:0003981"])
    assert e.id == "p1" and len(e) == 2
    assert e.features == ["HP:0004026", "HP:0003981"]
    assert e == semper.Entity("p1", ("HP:0004026", "HP:0003981"))
    assert len({e, semper.Entity("p1", ["HP:0004026", "HP:0003981"])}) == 1
    assert repr(e) == "Entity('p1', ['HP:0004026', 'HP:0003981'])"
    with pytest.raises(ValueError):
        semper.Entity("p1", ["HP0004026"])


def test_pickle(letters, letter_corpus):
    import pickle

    e = letter_corpus[3]
    assert pickle.loads(pickle.dumps(e)) == e
    ic = semper.MarginalIC.from_entities(letter_corpus, letters)
    again = pickle.loads(pickle.dumps(ic))
    assert isinstance(again, semper.MarginalIC)
    assert again.to_dict() == ic.to_dict()
    delta = ic.delta(letters)
    assert type(pickle.loads(pickle.dumps(delta))) is semper.DeltaIC
