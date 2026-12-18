import json
from pathlib import Path

import pytest

import semper

DATA = Path(__file__).resolve().parents[2] / "tests" / "data" / "setsim"

# The letter ontology of the core crate's `MockOntology` (src/test_utils.rs),
# with letters mapped to HP-style IDs so it can be written as Obographs:
#
#             A                K        M
#           /   \              |    (isolated)
#          B     C             L
#         / \   / \
#        D   E F   G
#         \ / \ /
#          H   I
#          |
#          J
LETTERS = "ABCDEFGHIJKLM"
EDGES = [
    ("A", "B"), ("A", "C"), ("B", "D"), ("B", "E"), ("C", "F"), ("C", "G"),
    ("D", "H"), ("E", "H"), ("E", "I"), ("F", "I"), ("G", "I"), ("H", "J"),
    ("K", "L"),
]  # (parent, child)
ALT_OF_J = "HP:0009999"


def hp(letter: str) -> str:
    return f"HP:{LETTERS.index(letter) + 1:07d}"


def iri(curie: str) -> str:
    return "http://purl.obolibrary.org/obo/" + curie.replace(":", "_")


def letter_obographs() -> dict:
    nodes = []
    for x in LETTERS:
        node = {"id": iri(hp(x)), "type": "CLASS", "lbl": f"Term {x}"}
        if x == "J":
            node["meta"] = {
                "basicPropertyValues": [
                    {
                        "pred": "http://www.geneontology.org/formats/oboInOwl#hasAlternativeId",
                        "val": ALT_OF_J,
                    }
                ]
            }
        nodes.append(node)
    edges = [{"sub": iri(hp(c)), "pred": "is_a", "obj": iri(hp(p))} for p, c in EDGES]
    meta = {
        "basicPropertyValues": [
            {"pred": "http://www.w3.org/2002/07/owl#versionInfo", "val": "letters-1"}
        ]
    }
    return {"graphs": [{"id": "letters", "meta": meta, "nodes": nodes, "edges": edges}]}


@pytest.fixture(scope="session")
def letters() -> semper.Ontology:
    return semper.Ontology.from_json(json.dumps(letter_obographs()))


@pytest.fixture(scope="session")
def letter_corpus() -> list[semper.Entity]:
    """The corpus of the core crate's IC unit tests."""
    return [
        semper.Entity("e1", [hp("H")]),
        semper.Entity("e2", [hp("I")]),
        semper.Entity("e3", [hp("L")]),
        semper.Entity("e4", [hp("D"), hp("E")]),
    ]


@pytest.fixture(scope="session")
def toy_hpo() -> semper.Ontology:
    return semper.Ontology.load(DATA / "hp.toy.json")


@pytest.fixture(scope="session")
def golden() -> dict:
    return json.loads((DATA / "golden.json").read_text())


@pytest.fixture(scope="session")
def samples(golden) -> list[semper.Entity]:
    return [semper.Entity(s["id"], s["features"]) for s in golden["samples"]]
