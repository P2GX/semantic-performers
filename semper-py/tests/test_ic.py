import math

import pytest

import semper
from conftest import hp

LN2 = math.log(2)


def test_marginal_ic_matches_core_unit_tests(letters, letter_corpus):
    ic = semper.MarginalIC.from_entities(letter_corpus, letters)
    assert ic[hp("A")] == pytest.approx(math.log2(4 / 3))
    assert ic[hp("B")] == pytest.approx(math.log2(4 / 3))
    assert ic[hp("D")] == pytest.approx(1.0)
    assert ic[hp("H")] == pytest.approx(2.0)
    assert ic[hp("K")] == pytest.approx(2.0)
    assert ic[hp("L")] == pytest.approx(2.0)
    # J (below H only) and M (isolated) are never annotated.
    assert hp("J") not in ic and hp("M") not in ic
    assert ic.get(hp("J")) is None
    assert ic.get(hp("J"), 0.0) == 0.0
    with pytest.raises(KeyError):
        ic[hp("J")]


def test_conditional_ic_matches_core_unit_tests(letters, letter_corpus):
    any_ = semper.ConditionalIC.from_entities(letter_corpus, letters)
    assert any_[hp("A")] == pytest.approx(math.log2(4 / 3))
    assert any_[hp("B")] == pytest.approx(0.0)
    assert any_[hp("C")] == pytest.approx(math.log2(3))
    assert any_[hp("D")] == pytest.approx(math.log2(3 / 2))
    assert any_[hp("H")] == pytest.approx(math.log2(3))  # union of parents
    assert any_[hp("I")] == pytest.approx(math.log2(3))

    all_ = semper.ConditionalIC.from_entities(letter_corpus, letters, parent_rule="all")
    assert all_[hp("H")] == pytest.approx(1.0)  # intersection of parents
    assert all_[hp("I")] == pytest.approx(0.0)

    with pytest.raises(ValueError, match="parent_rule"):
        semper.ConditionalIC.from_entities(letter_corpus, letters, parent_rule="some")


def test_delta_ic_is_ic_minus_mean_or_max_parent_ic(letters, letter_corpus):
    ic = semper.MarginalIC.from_entities(letter_corpus, letters)
    for agg, f in (("mean", lambda xs: sum(xs) / len(xs)), ("max", max)):
        delta = ic.delta(letters, aggregate=agg)
        assert isinstance(delta, semper.DeltaIC)
        assert set(delta) == set(ic)
        for t in ic:
            parents = letters.parents(t)
            want = ic[t] - (f([ic[p] for p in parents]) if parents else 0.0)
            assert delta[t] == pytest.approx(want), (agg, t)
    with pytest.raises(ValueError, match="aggregate"):
        ic.delta(letters, aggregate="median")


def test_golden_tables_of_reference_package(toy_hpo, samples, golden):
    # The reference package uses ln, semper log2.
    m = semper.MarginalIC.from_entities(samples, toy_hpo)
    for t, v in golden["marginal_ic"].items():
        assert m[t] * LN2 == pytest.approx(v, rel=1e-9, abs=1e-12), t
    for agg in ("mean", "max"):
        d = m.delta(toy_hpo, aggregate=agg)
        for t, v in golden["delta_ic"][agg].items():
            assert d[t] * LN2 == pytest.approx(v, rel=1e-9, abs=1e-12), (agg, t)


def test_mapping_interface_and_round_trip(letters, letter_corpus):
    ic = semper.MarginalIC.from_entities(letter_corpus, letters)
    d = ic.to_dict()
    assert len(ic) == len(d) == len(ic.keys()) == len(ic.values()) == len(ic.items())
    assert list(ic) == ic.keys() == list(d) == sorted(d)
    assert ic.values() == [d[k] for k in ic.keys()]
    assert dict(ic.items()) == d
    assert hp("A") in ic and "garbage" not in ic

    again = semper.MarginalIC.from_dict(d)
    assert again.to_dict() == d
    assert semper.DeltaIC.from_dict(list(d.items())).to_dict() == d
    assert "MarginalIC(n_terms=" in repr(ic)

    with pytest.raises(ValueError, match="not finite"):
        semper.MarginalIC.from_dict({hp("A"): float("nan")})


def test_ic_kinds_are_not_interchangeable(letters, letter_corpus):
    marginal = semper.MarginalIC.from_entities(letter_corpus, letters)
    conditional = semper.ConditionalIC.from_entities(letter_corpus, letters)
    with pytest.raises(TypeError):
        semper.Phrank(letters, marginal)
    with pytest.raises(TypeError):
        semper.Phenomizer(letters, conditional)
    with pytest.raises(TypeError):
        semper.SetSim(letters, marginal)


def test_alt_ids_count_towards_their_primary_term(letters, letter_corpus):
    from conftest import ALT_OF_J

    corpus = letter_corpus + [semper.Entity("e5", [ALT_OF_J])]
    ic = semper.MarginalIC.from_entities(corpus, letters)
    assert ic[hp("J")] == pytest.approx(math.log2(5))
    assert ALT_OF_J not in ic


def test_unknown_terms_are_rejected(letters):
    with pytest.raises(ValueError, match="HP:7777777"):
        semper.MarginalIC.from_entities([semper.Entity("x", ["HP:7777777"])], letters)
