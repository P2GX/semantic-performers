import gzip
import json
from dataclasses import dataclass

import pytest

import semper
from conftest import ALT_OF_J, DATA, hp, letter_obographs


def test_load_plain_and_gzipped(tmp_path, toy_hpo):
    raw = (DATA / "hp.toy.json").read_bytes()
    gz = tmp_path / "hp.json.gz"
    gz.write_bytes(gzip.compress(raw))

    for o in (semper.Ontology.load(gz), semper.Ontology.from_json(raw), semper.Ontology.from_json(gzip.compress(raw))):
        assert len(o) == len(toy_hpo)
        assert o.version == "2023-04-05"


def test_load_errors(tmp_path):
    with pytest.raises(OSError):
        semper.Ontology.load(tmp_path / "missing.json")
    with pytest.raises(ValueError, match="cannot load"):
        semper.Ontology.from_json("{not json")


def test_metadata(letters):
    assert letters.version == "letters-1"
    assert len(letters) == 13
    assert "letters-1" in repr(letters)
    assert sorted(letters.term_ids()) == sorted(hp(x) for x in "ABCDEFGHIJKLM")


def test_ontology_without_version():
    data = letter_obographs()
    del data["graphs"][0]["meta"]
    assert semper.Ontology.from_json(json.dumps(data)).version is None


def test_browse(letters):
    assert letters.label(hp("H")) == "Term H"
    assert sorted(letters.parents(hp("I"))) == sorted([hp("E"), hp("F"), hp("G")])
    assert sorted(letters.children(hp("A"))) == sorted([hp("B"), hp("C")])
    assert sorted(letters.ancestors(hp("J"))) == sorted(hp(x) for x in "HDEBA")
    assert letters.ancestors(hp("A")) == []
    assert letters.ancestors(hp("J"), include_self=True)[0] == hp("J")
    assert sorted(letters.descendants(hp("K"))) == [hp("L")]


def test_alternative_ids(letters):
    assert ALT_OF_J in letters
    assert letters.primary_id(ALT_OF_J) == hp("J")
    assert letters.primary_ids([ALT_OF_J, hp("A")]) == [hp("J"), hp("A")]
    assert sorted(letters.ancestors(ALT_OF_J)) == sorted(letters.ancestors(hp("J")))


def test_unknown_and_invalid_terms(letters):
    assert "HP:7777777" not in letters
    assert "not a curie" not in letters
    assert 42 not in letters
    with pytest.raises(KeyError):
        letters.label("HP:7777777")
    with pytest.raises(ValueError, match="invalid term ID"):
        letters.parents("nonsense")
    with pytest.raises(TypeError):
        letters.parents(3.5)


def test_term_objects_with_prefix_and_id(letters):
    @dataclass
    class TermId:
        prefix: str
        id: str

    assert letters.label(TermId("HP", "0000008")) == "Term H"


def test_normalize(letters):
    e = semper.Entity("p", [ALT_OF_J, hp("A"), "HP:7777777"])
    with pytest.raises(ValueError, match="HP:7777777"):
        letters.normalize([e])
    [n] = letters.normalize([e], drop_unknown=True)
    assert n.id == "p"
    assert n.features == [hp("J"), hp("A")]
