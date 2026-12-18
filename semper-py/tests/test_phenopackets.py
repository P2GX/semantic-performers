import gzip

import pytest

import semper

pps = pytest.importorskip("phenopackets")
json_format = pytest.importorskip("google.protobuf.json_format")


def make_phenopacket(pid: str, present: list[str], excluded: list[str] = ()) -> "pps.Phenopacket":
    features = [pps.PhenotypicFeature(type=pps.OntologyClass(id=t, label=t)) for t in present]
    features += [
        pps.PhenotypicFeature(type=pps.OntologyClass(id=t, label=t), excluded=True)
        for t in excluded
    ]
    return pps.Phenopacket(
        id=pid,
        subject=pps.Individual(id=f"{pid}-subject"),
        phenotypic_features=features,
        meta_data=pps.MetaData(created_by="test", phenopacket_schema_version="2.0"),
    )


@pytest.fixture
def pp():
    return make_phenopacket("pp1", ["HP:0004026", "HP:0003981"], excluded=["HP:0004021"])


def expected() -> semper.Entity:
    return semper.Entity("pp1", ["HP:0004026", "HP:0003981"])


def test_from_message(pp):
    assert semper.Entity.from_phenopacket(pp) == expected()


def test_from_bytes_json_and_dict(pp):
    assert semper.Entity.from_phenopacket(pp.SerializeToString()) == expected()
    assert semper.Entity.from_phenopacket(bytearray(pp.SerializeToString())) == expected()
    assert semper.Entity.from_phenopacket(json_format.MessageToJson(pp)) == expected()
    assert semper.Entity.from_phenopacket(json_format.MessageToDict(pp)) == expected()


def test_from_files(pp, tmp_path):
    js = tmp_path / "pp1.json"
    js.write_text(json_format.MessageToJson(pp))
    pb = tmp_path / "pp1.pb"
    pb.write_bytes(pp.SerializeToString())
    gz = tmp_path / "pp1.json.gz"
    gz.write_bytes(gzip.compress(js.read_bytes()))

    for p in (js, str(js), pb, gz):
        assert semper.Entity.from_phenopacket(p) == expected(), p


def test_entities_from_phenopackets(pp, tmp_path):
    other = make_phenopacket("pp2", ["HP:0004021"])
    path = tmp_path / "pp2.json"
    path.write_text(json_format.MessageToJson(other))
    ents = semper.entities_from_phenopackets([pp, path])
    assert [e.id for e in ents] == ["pp1", "pp2"]
    assert ents[1].features == ["HP:0004021"]


def test_messages_can_be_used_as_entities(pp, toy_hpo, samples):
    ic = semper.MarginalIC.from_entities(samples + [pp], toy_hpo)
    assert len(ic) > 0
    phen = semper.Phenomizer(toy_hpo, semper.MarginalIC.from_entities(samples, toy_hpo))
    m = phen.cross_similarity(samples, [pp])
    assert m.col_ids == ["pp1"]
    assert phen.pair_similarity(pp, samples[0]) == pytest.approx(
        phen.pair_similarity(expected(), samples[0])
    )
    assert toy_hpo.normalize([pp]) == [expected()]


def test_errors(tmp_path):
    with pytest.raises(ValueError, match="phenopacket JSON"):
        semper.Entity.from_phenopacket("{ not json")
    with pytest.raises(OSError):
        semper.Entity.from_phenopacket(tmp_path / "missing.json")
    with pytest.raises(TypeError, match="v2.Phenopacket"):
        semper.Entity.from_phenopacket(pps.Family(id="fam"))
    with pytest.raises(TypeError):
        semper.Entity.from_phenopacket(42)
    no_type = pps.Phenopacket(id="x", phenotypic_features=[pps.PhenotypicFeature()])
    with pytest.raises(ValueError, match="without type"):
        semper.Entity.from_phenopacket(no_type)
    bad_id = make_phenopacket("y", ["not-a-curie"])
    with pytest.raises(ValueError, match="invalid term id"):
        semper.Entity.from_phenopacket(bad_id)
