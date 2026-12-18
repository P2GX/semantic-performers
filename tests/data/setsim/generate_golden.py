"""Generate golden SetSim / NSetSim / RASetSim values with the reference Python
package (https://github.com/P2GX/setsim), for tests/setsim_golden_test.rs.

    pip install git+https://github.com/P2GX/setsim
    python tests/data/setsim/generate_golden.py

Writes tests/data/setsim/golden.json next to this script. The cohort is the
package's test phenopackets that have features (Bill, Kayla, Matt, Tom) plus synthetic
samples drawn (seeded) from terms below Phenotypic abnormality, biased towards
terms with several parents. All values use the package's natural-log IC.
"""
import json
import os
import random

import hpotk
import setsim
from setsim.model import Sample
from setsim.sim import IcCalculator, IcTransformer
from setsim.sim import SimIciSimilarityKernel, SimGciSimilarityKernel
from setsim.sim._roxas import RoxasSimilarityKernel

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = "HP:0000118"


def main(setsim_tests_data: str):
    hpo = hpotk.load_minimal_ontology(os.path.join(HERE, "hp.toy.json"))
    under_root = set(hpo.graph.get_descendants(ROOT, include_source=True))

    samples = sorted(setsim.io.read_folder(os.path.join(setsim_tests_data, "test_phenopackets"), hpo),
                     key=lambda s: s.label)
    # The package drops featureless samples (Jed) from |G|; this crate counts them.
    samples = [s for s in samples if len(s.phenotypic_features) > 0]

    rng = random.Random(20251117)
    terms = sorted(under_root, key=lambda t: t.value)
    multi = [t for t in terms if len(list(hpo.graph.get_parents(t))) > 1]
    for i in range(12):
        k = rng.randint(1, 5)
        feats = {rng.choice(multi if rng.random() < 0.6 else terms) for _ in range(k)}
        samples.append(Sample(phenotypic_features=sorted(feats, key=lambda t: t.value),
                              label=f"S{i}", hpo=hpo))

    for s in samples:
        assert all(f in under_root for f in s.phenotypic_features), s.label
        assert len(s.phenotypic_features) > 0, s.label

    ic = IcCalculator(hpo, multiprocess=False).calculate_ic_from_samples(samples)
    transformer = IcTransformer(hpo, samples=samples)

    out = {
        "source": "P2GX/setsim (Python), natural-log IC",
        "root": ROOT,
        "samples": [{"id": s.label, "features": [t.value for t in s.phenotypic_features]} for s in samples],
        "marginal_ic": {},
        "delta_ic": {},
        "scores": {},
    }

    observed = set(a for s in samples for f in s.phenotypic_features
                   for a in hpo.graph.get_ancestors(f, include_source=True)) & under_root
    out["marginal_ic"] = {t.value: ic[t] for t in sorted(observed, key=lambda t: t.value)}

    for strategy in ("mean", "max"):
        delta = transformer.transform(ic, strategy=strategy)
        out["delta_ic"][strategy] = {t.value: delta[t] for t in sorted(observed, key=lambda t: t.value)}
        kernels = {
            "setsim": SimIciSimilarityKernel(hpo, delta),
            "nsetsim": SimGciSimilarityKernel(hpo, delta),
            "rasetsim": RoxasSimilarityKernel(hpo, delta),
        }
        for name, kernel in kernels.items():
            rows = []
            for a in samples:
                rows.append([kernel.compute(a, b).similarity for b in samples])
            out["scores"][f"{name}/{strategy}"] = rows

    with open(os.path.join(HERE, "golden.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"{len(samples)} samples, {len(observed)} observed terms")


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..", "..", "..", "setsim", "tests", "data"))
