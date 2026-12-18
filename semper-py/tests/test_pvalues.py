import numpy as np
import pytest

import semper

SAMPLES = 2_000


@pytest.fixture(scope="module")
def setup(toy_hpo, samples):
    diseases, patients = samples[:10], samples[10:]
    phen = semper.Phenomizer(toy_hpo, semper.MarginalIC.from_entities(diseases, toy_hpo))
    pool = toy_hpo.descendants("HP:0000118")
    model = semper.PhenomizerPValues(
        phen, diseases, samples=SAMPLES, max_query_size=5, seed=7, pool=pool
    )
    return phen, model, diseases, patients, pool


def test_model_properties(setup):
    _, model, diseases, _, _ = setup
    assert model.disease_ids == [d.id for d in diseases]
    assert len(model) == len(diseases)
    assert (model.samples, model.max_query_size, model.seed) == (SAMPLES, 5, 7)
    assert "n_diseases=10" in repr(model)


def test_rank(setup):
    phen, model, diseases, patients, _ = setup
    query = patients[0]
    hits = model.rank(query)
    assert sorted(h.disease for h in hits) == sorted(d.id for d in diseases)

    keys = [(h.p_value, -h.score) for h in hits]
    assert keys == sorted(keys)
    for h in hits:
        assert 1 / (SAMPLES + 1) <= h.p_value <= 1.0
        assert h.p_value <= h.adjusted_p_value <= 1.0
        d = next(d for d in diseases if d.id == h.disease)
        assert h.score == pytest.approx(phen.pair_similarity(query, d))
        assert model.p_value(h.disease, h.score, len(set(query.features))) == h.p_value
    assert "DiseaseHit(" in repr(hits[0])


def test_scores(setup):
    phen, model, diseases, patients, _ = setup
    scores, n = model.scores(patients[1].features)
    assert n == len(set(patients[1].features))
    want = [phen.pair_similarity(patients[1], d) for d in diseases]
    np.testing.assert_allclose(scores, want)


def test_cross_p_values(setup):
    _, model, diseases, patients, _ = setup
    p, adj = model.cross_p_values(patients)
    assert p.shape == adj.shape == (len(diseases), len(patients))
    assert p.row_ids == model.disease_ids and p.col_ids == [x.id for x in patients]
    for patient in patients:
        for h in model.rank(patient):
            assert p[h.disease, patient.id] == h.p_value
            assert adj[h.disease, patient.id] == pytest.approx(h.adjusted_p_value)


def test_same_seed_same_model(setup, toy_hpo):
    phen, model, diseases, patients, pool = setup
    again = semper.PhenomizerPValues(
        phen, diseases, samples=SAMPLES, max_query_size=5, seed=7, pool=pool
    )
    q = patients[2]
    assert [(h.disease, h.p_value) for h in again.rank(q)] == [
        (h.disease, h.p_value) for h in model.rank(q)
    ]


def test_invalid_models(setup, toy_hpo, samples):
    phen, _, diseases, _, _ = setup
    symmetric = semper.Phenomizer(toy_hpo, semper.MarginalIC.from_entities(diseases, toy_hpo), score="symmetric")
    with pytest.raises(ValueError, match="one-sided"):
        semper.PhenomizerPValues(symmetric, diseases, samples=10)
    with pytest.raises(ValueError, match="at least 1"):
        semper.PhenomizerPValues(phen, diseases, samples=0)
    with pytest.raises(ValueError, match="fewer than max_query_size"):
        semper.PhenomizerPValues(phen, diseases, samples=10, pool=["HP:0004026"])
    with pytest.raises(ValueError, match="more than once"):
        semper.PhenomizerPValues(phen, diseases + diseases[:1], samples=10)
    with pytest.raises(KeyError):
        semper.PhenomizerPValues(phen, diseases, samples=10, max_query_size=1).p_value("nope", 1.0, 1)
