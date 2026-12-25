"""84-compound RDKit SMARTS mutual-exclusion and 43-head DAG audit tests (v1.2.0).

Verifies that the clean recursive SMARTS in ``ml.ftir_ontology`` and
``ml.fg_smarts_library`` produce 0 unintended label leaks and 0 missed
reference labels across the 84-compound diagnostic matrix, that all 9 new
v1.2.0 specific heads compile and match diagnostic compounds cleanly, and
that the 33-edge Specific -> Family DAG matches the bundled ONNX metadata.
"""

from __future__ import annotations

import json

import pytest

rdkit = pytest.importorskip("rdkit")
from rdkit import Chem  # noqa: E402

from ml.fg_smarts_library import SMARTS_ENTRIES  # noqa: E402
from ml.ftir_ontology import (  # noqa: E402
    TRAINABLE_43H_V4,
    TRAINABLE_FAMILY_V4,
    TRAINABLE_SPECIFIC_43H_V4,
    TRAINABLE_SPECIFIC_NEW_V4,
    TRAINABLE_SPECIFIC_V4,
    V4_DAG_EDGES_43H,
    V4_FAMILY_SMARTS,
    V4_NEW_SPECIFIC_SMARTS,
)
from ml.student_onnx_infer import DEFAULT_STUDENT_ONNX_META  # noqa: E402

# (name, SMILES, category)
SUITE = [
 # esters & lactones
 ("n-heptyl acetate", "CCCCCCCOC(C)=O", "ester"),
 ("ethyl acetate", "CCOC(C)=O", "ester"),
 ("methyl benzoate", "COC(=O)c1ccccc1", "ester"),
 ("phenyl acetate", "CC(=O)Oc1ccccc1", "ester"),
 ("gamma-butyrolactone", "O=C1CCCO1", "ester"),
 ("vinyl acetate", "CC(=O)OC=C", "ester"),
 ("dimethyl phthalate", "COC(=O)c1ccccc1C(=O)OC", "ester"),
 ("ethyl formate", "CCOC=O", "ester"),
 ("methyl formate", "COC=O", "ester"),
 # ethers, aryl ethers, acetals
 ("diethyl ether", "CCOCC", "ether"),
 ("THF", "C1CCOC1", "ether"),
 ("anisole", "COc1ccccc1", "ether"),
 ("diphenyl ether", "c1ccc(Oc2ccccc2)cc1", "ether"),
 ("1,4-dioxane", "C1COCCO1", "ether"),
 ("dimethoxymethane", "COCOC", "acetal"),
 ("furan", "c1ccoc1", "heteroaromatic"),
 ("ethyl vinyl ether", "CCOC=C", "ether"),
 ("ethylene oxide", "C1CO1", "ether"),
 # carbonates, carbamates, anhydrides, ureas, imides
 ("diethyl carbonate", "CCOC(=O)OCC", "carbonate"),
 ("ethylene carbonate", "O=C1OCCO1", "carbonate"),
 ("ethyl carbamate", "CCOC(=O)N", "carbamate"),
 ("N-methyl ethyl carbamate", "CCOC(=O)NC", "carbamate"),
 ("acetic anhydride", "CC(=O)OC(C)=O", "anhydride"),
 ("phthalic anhydride", "O=C1OC(=O)c2ccccc12", "anhydride"),
 ("N,N'-dimethylurea", "CNC(=O)NC", "urea"),
 ("succinimide", "O=C1CCC(=O)N1", "imide"),
 ("N-methylsuccinimide", "CN1C(=O)CCC1=O", "imide"),
 # aldehydes & ketones
 ("hexanal", "CCCCCC=O", "aldehyde"),
 ("benzaldehyde", "O=Cc1ccccc1", "aldehyde"),
 ("formaldehyde", "C=O", "aldehyde"),
 ("acetone", "CC(C)=O", "ketone"),
 ("acetophenone", "CC(=O)c1ccccc1", "ketone"),
 ("cyclohexanone", "O=C1CCCCC1", "ketone"),
 ("2-cyclohexen-1-one", "O=C1C=CCCC1", "ketone"),
 ("acetylacetone (diketo)", "CC(=O)CC(C)=O", "ketone"),
 ("acetylacetone (enol)", "CC(=O)C=C(C)O", "ketone"),
 ("1,4-benzoquinone", "O=C1C=CC(=O)C=C1", "quinone"),
 # acids
 ("benzoic acid", "OC(=O)c1ccccc1", "acid"),
 ("acetic acid", "CC(=O)O", "acid"),
 ("salicylic acid", "OC(=O)c1ccccc1O", "acid"),
 ("acrylic acid", "C=CC(=O)O", "acid"),
 ("formic acid", "OC=O", "acid"),
 ("sodium acetate", "CC(=O)[O-].[Na+]", "carboxylate"),
 # amides
 ("acetamide", "CC(N)=O", "amide"),
 ("N-methylacetamide", "CNC(C)=O", "amide"),
 ("DMF", "CN(C)C=O", "amide"),
 ("formamide", "NC=O", "amide"),
 ("N,N-dimethylacetamide", "CC(=O)N(C)C", "amide"),
 ("benzamide", "NC(=O)c1ccccc1", "amide"),
 ("epsilon-caprolactam", "O=C1CCCCCN1", "amide"),
 ("2-pyridone", "O=c1cccc[nH]1", "amide"),
 # alkenes, alkynes, aromatics
 ("1-hexene", "C=CCCCC", "alkene"),
 ("trans-2-hexene", "C/C=C/CCC", "alkene"),
 ("styrene", "C=Cc1ccccc1", "alkene"),
 ("benzene", "c1ccccc1", "aromatic"),
 ("toluene", "Cc1ccccc1", "aromatic"),
 ("naphthalene", "c1ccc2ccccc2c1", "aromatic"),
 ("pyridine", "c1ccncc1", "aromatic"),
 ("pyrrole", "c1cc[nH]c1", "aromatic"),
 ("thiophene", "c1ccsc1", "aromatic"),
 ("1-hexyne", "C#CCCCC", "alkyne"),
 ("phenylacetylene", "C#Cc1ccccc1", "alkyne"),
 # alcohols, phenols, amines, nitro, nitriles, S, Si, halogens
 ("ethanol", "CCO", "alcohol"),
 ("2-propanol", "CC(C)O", "alcohol"),
 ("tert-butanol", "CC(C)(C)O", "alcohol"),
 ("phenol", "Oc1ccccc1", "phenol"),
 ("catechol", "Oc1ccccc1O", "phenol"),
 ("butylamine", "CCCCN", "amine"),
 ("diethylamine", "CCNCC", "amine"),
 ("triethylamine", "CCN(CC)CC", "amine"),
 ("aniline", "Nc1ccccc1", "amine"),
 ("N,N-dimethylaniline", "CN(C)c1ccccc1", "amine"),
 ("piperidine", "C1CCNCC1", "amine"),
 ("morpholine", "C1COCCN1", "amine"),
 ("nitrobenzene", "O=[N+]([O-])c1ccccc1", "nitro"),
 ("nitromethane", "C[N+](=O)[O-]", "nitro"),
 ("acetonitrile", "CC#N", "nitrile"),
 ("benzonitrile", "N#Cc1ccccc1", "nitrile"),
 ("DMSO", "CS(C)=O", "sulfoxide"),
 ("methyl phenyl sulfone", "CS(=O)(=O)c1ccccc1", "sulfone"),
 ("methanesulfonamide", "CS(N)(=O)=O", "sulfonamide"),
 ("hexamethyldisiloxane", "C[Si](C)(C)O[Si](C)(C)C", "siloxane"),
 ("chlorobenzene", "Clc1ccccc1", "halide"),
 ("1-chlorobutane", "CCCCCl", "halide"),
]

# Reference (ontology) labels for the diagnostic suite.
# Family heads are broad parents; specific heads follow Checkmol-style maximal-context classes.
# 'ether' = aliphatic (dialkyl / enol / acetal / epoxide) ether only; 'aryl_ether' = >=1 aryl on the ether O.
def _s(*xs: str) -> set[str]:
    return set(xs)

EXPECTED = {
 "n-heptyl acetate": (_s("carbonyl_containing","C_O_containing"), _s("ester")),
 "ethyl acetate": (_s("carbonyl_containing","C_O_containing"), _s("ester")),
 "methyl benzoate": (_s("carbonyl_containing","aromatic_system","C_O_containing"), _s("ester","aromatic")),
 "phenyl acetate": (_s("carbonyl_containing","aromatic_system","C_O_containing"), _s("ester","aromatic")),
 "gamma-butyrolactone": (_s("carbonyl_containing","C_O_containing"), _s("ester")),
 "vinyl acetate": (_s("carbonyl_containing","C_O_containing","unsaturation_possible"), _s("ester","alkene")),
 "dimethyl phthalate": (_s("carbonyl_containing","aromatic_system","C_O_containing"), _s("ester","aromatic")),
 "ethyl formate": (_s("carbonyl_containing","C_O_containing"), _s("ester")),
 "methyl formate": (_s("carbonyl_containing","C_O_containing"), _s("ester")),
 "diethyl ether": (_s("C_O_containing"), _s("ether")),
 "THF": (_s("C_O_containing"), _s("ether")),
 "anisole": (_s("aromatic_system","C_O_containing"), _s("aryl_ether","aromatic")),
 "diphenyl ether": (_s("aromatic_system","C_O_containing"), _s("aryl_ether","aromatic")),
 "1,4-dioxane": (_s("C_O_containing"), _s("ether")),
 "dimethoxymethane": (_s("C_O_containing"), _s("ether")),
 "furan": (_s("aromatic_system"), _s("aromatic","heteroaromatic")),
 "ethyl vinyl ether": (_s("C_O_containing","unsaturation_possible"), _s("ether","alkene")),
 "ethylene oxide": (_s("C_O_containing"), _s("ether")),
 "diethyl carbonate": (_s("carbonyl_containing","C_O_containing"), _s("carbonate")),
 "ethylene carbonate": (_s("carbonyl_containing","C_O_containing"), _s("carbonate")),
 "ethyl carbamate": (_s("carbonyl_containing","nitrogen_containing","C_O_containing"), _s("urethane")),
 "N-methyl ethyl carbamate": (_s("carbonyl_containing","nitrogen_containing","C_O_containing"), _s("urethane")),
 "acetic anhydride": (_s("carbonyl_containing","C_O_containing"), _s()),
 "phthalic anhydride": (_s("carbonyl_containing","aromatic_system","C_O_containing"), _s("aromatic")),
 "N,N'-dimethylurea": (_s("carbonyl_containing","nitrogen_containing"), _s()),
 "succinimide": (_s("carbonyl_containing","nitrogen_containing"), _s()),
 "N-methylsuccinimide": (_s("carbonyl_containing","nitrogen_containing"), _s()),
 "hexanal": (_s("carbonyl_containing"), _s("aldehyde")),
 "benzaldehyde": (_s("carbonyl_containing","aromatic_system"), _s("aldehyde","aromatic")),
 "formaldehyde": (_s("carbonyl_containing"), _s("aldehyde")),
 "acetone": (_s("carbonyl_containing"), _s("ketone")),
 "acetophenone": (_s("carbonyl_containing","aromatic_system"), _s("ketone","aromatic")),
 "cyclohexanone": (_s("carbonyl_containing"), _s("ketone")),
 "2-cyclohexen-1-one": (_s("carbonyl_containing","unsaturation_possible"), _s("ketone","alkene")),
 "acetylacetone (diketo)": (_s("carbonyl_containing"), _s("ketone")),
 "acetylacetone (enol)": (_s("hydroxy_containing","carbonyl_containing","unsaturation_possible"), _s("alcohol","ketone","alkene")),
 "1,4-benzoquinone": (_s("carbonyl_containing","unsaturation_possible"), _s("ketone","alkene")),
 "benzoic acid": (_s("hydroxy_containing","carbonyl_containing","aromatic_system"), _s("carboxylic_acid","aromatic")),
 "acetic acid": (_s("hydroxy_containing","carbonyl_containing"), _s("carboxylic_acid")),
 "salicylic acid": (_s("hydroxy_containing","carbonyl_containing","aromatic_system"), _s("phenol","carboxylic_acid","aromatic")),
 "acrylic acid": (_s("hydroxy_containing","carbonyl_containing","unsaturation_possible"), _s("carboxylic_acid","alkene")),
 "formic acid": (_s("hydroxy_containing","carbonyl_containing"), _s("carboxylic_acid")),
 "sodium acetate": (_s("carbonyl_containing"), _s()),
 "acetamide": (_s("carbonyl_containing","nitrogen_containing"), _s("amide")),
 "N-methylacetamide": (_s("carbonyl_containing","nitrogen_containing"), _s("amide")),
 "DMF": (_s("carbonyl_containing","nitrogen_containing"), _s("amide")),
 "formamide": (_s("carbonyl_containing","nitrogen_containing"), _s("amide")),
 "N,N-dimethylacetamide": (_s("carbonyl_containing","nitrogen_containing"), _s("amide")),
 "benzamide": (_s("carbonyl_containing","aromatic_system","nitrogen_containing"), _s("amide","aromatic")),
 "epsilon-caprolactam": (_s("carbonyl_containing","nitrogen_containing"), _s("amide")),
 "2-pyridone": (_s("carbonyl_containing","nitrogen_containing","aromatic_system"), _s("amide","aromatic","heteroaromatic")),
 "1-hexene": (_s("unsaturation_possible"), _s("alkene")),
 "trans-2-hexene": (_s("unsaturation_possible"), _s("alkene")),
 "styrene": (_s("aromatic_system","unsaturation_possible"), _s("alkene","aromatic")),
 "benzene": (_s("aromatic_system"), _s("aromatic")),
 "toluene": (_s("aromatic_system"), _s("aromatic")),
 "naphthalene": (_s("aromatic_system"), _s("aromatic")),
 "pyridine": (_s("aromatic_system"), _s("aromatic","heteroaromatic")),
 "pyrrole": (_s("aromatic_system","nitrogen_containing"), _s("pyrrole_like_NH","aromatic","heteroaromatic")),
 "thiophene": (_s("aromatic_system"), _s("aromatic","heteroaromatic")),
 "1-hexyne": (_s("unsaturation_possible"), _s("alkyne")),
 "phenylacetylene": (_s("aromatic_system","unsaturation_possible"), _s("alkyne","aromatic")),
 "ethanol": (_s("hydroxy_containing"), _s("alcohol")),
 "2-propanol": (_s("hydroxy_containing"), _s("alcohol")),
 "tert-butanol": (_s("hydroxy_containing"), _s("alcohol")),
 "phenol": (_s("hydroxy_containing","aromatic_system"), _s("phenol","aromatic")),
 "catechol": (_s("hydroxy_containing","aromatic_system"), _s("phenol","aromatic")),
 "butylamine": (_s("nitrogen_containing"), _s("primary_amine","aliphatic_amine")),
 "diethylamine": (_s("nitrogen_containing"), _s("secondary_amine","aliphatic_amine")),
 "triethylamine": (_s("nitrogen_containing"), _s("tertiary_amine","aliphatic_amine")),
 "aniline": (_s("nitrogen_containing","aromatic_system"), _s("primary_amine","aniline_like_amine","aromatic")),
 "N,N-dimethylaniline": (_s("nitrogen_containing","aromatic_system"), _s("tertiary_amine","aromatic")),
 "piperidine": (_s("nitrogen_containing"), _s("secondary_amine","aliphatic_amine","cyclic_amine")),
 "morpholine": (_s("nitrogen_containing","C_O_containing"), _s("secondary_amine","aliphatic_amine","cyclic_amine","ether")),
 "nitrobenzene": (_s("aromatic_system","nitro_family"), _s("nitro","aromatic")),
 "nitromethane": (_s("nitro_family"), _s("nitro")),
 "acetonitrile": (_s("nitrogen_containing"), _s("nitrile")),
 "benzonitrile": (_s("nitrogen_containing","aromatic_system"), _s("nitrile","aromatic")),
 "DMSO": (_s(), _s()),
 "methyl phenyl sulfone": (_s("aromatic_system"), _s("aromatic")),
 "methanesulfonamide": (_s("nitrogen_containing"), _s()),
 "hexamethyldisiloxane": (_s("silicon_oxygen_family"), _s("siloxane","silicone_or_silane")),
 "chlorobenzene": (_s("aromatic_system"), _s("aromatic")),
 "1-chlorobutane": (_s(), _s()),
}


def _repo_family_and_core_specific_smarts() -> tuple[dict[str, str], dict[str, str]]:
    fam = dict(V4_FAMILY_SMARTS)
    assert list(fam) == list(TRAINABLE_FAMILY_V4)
    spec: dict[str, str] = {}
    for entry in SMARTS_ENTRIES:
        if entry.label in TRAINABLE_SPECIFIC_V4 and entry.label not in spec:
            spec[entry.label] = entry.smarts
    missing = [lbl for lbl in TRAINABLE_SPECIFIC_V4 if lbl not in spec]
    assert not missing, f"Missing SMARTS entries for core specific heads: {missing}"
    return fam, {lbl: spec[lbl] for lbl in TRAINABLE_SPECIFIC_V4}


def test_84_compound_smarts_mutual_exclusion_zero_leaks_zero_misses() -> None:
    """All 84 diagnostic compounds must have 0 unintended leaks and 0 missed labels."""
    assert len(SUITE) == 84
    assert len(EXPECTED) == 84

    fam_smarts, spec_smarts = _repo_family_and_core_specific_smarts()
    fam_pats = {k: Chem.MolFromSmarts(v) for k, v in fam_smarts.items()}
    spec_pats = {k: Chem.MolFromSmarts(v) for k, v in spec_smarts.items()}
    assert all(p is not None for p in fam_pats.values())
    assert all(p is not None for p in spec_pats.values())

    leaks: list[tuple[str, str, str]] = []
    misses: list[tuple[str, str, str]] = []

    for name, smi, _cat in SUITE:
        mol = Chem.MolFromSmiles(smi)
        assert mol is not None, f"Invalid SMILES for {name}: {smi}"
        got_f = {k for k, p in fam_pats.items() if mol.HasSubstructMatch(p)}
        got_s = {k for k, p in spec_pats.items() if mol.HasSubstructMatch(p)}
        exp_f, exp_s = EXPECTED[name]
        for lvl, got, exp in (("family", got_f, exp_f), ("specific", got_s, exp_s)):
            leaks.extend((name, lvl, lbl) for lbl in sorted(got - exp))
            misses.extend((name, lvl, lbl) for lbl in sorted(exp - got))

    assert leaks == [], f"Unintended SMARTS leaks ({len(leaks)}): {leaks[:10]}"
    assert misses == [], f"Missed reference SMARTS labels ({len(misses)}): {misses[:10]}"


def test_nine_new_specific_heads_smarts_and_specificity() -> None:
    """All 9 new specific heads compile, match canonical molecules, and stay negative on n-heptyl acetate."""
    assert tuple(k for k, _ in V4_NEW_SPECIFIC_SMARTS) == TRAINABLE_SPECIFIC_NEW_V4
    lib_map = {e.label: e.smarts for e in SMARTS_ENTRIES if e.label in TRAINABLE_SPECIFIC_NEW_V4}
    assert lib_map == dict(V4_NEW_SPECIFIC_SMARTS)

    pats = {k: Chem.MolFromSmarts(v) for k, v in V4_NEW_SPECIFIC_SMARTS}
    assert all(p is not None for p in pats.values())

    positives = {
        "alpha_beta_unsaturated_carbonyl": "CC(=O)C=C",
        "aryl_conjugated_carbonyl": "CC(=O)c1ccccc1",
        "conjugated_diene": "C=CC=C",
        "organofluorine": "Fc1ccccc1",
        "organochlorine": "Clc1ccccc1",
        "organobromine": "Brc1ccccc1",
        "organoiodine": "Ic1ccccc1",
        "sulfonyl": "CS(=O)(=O)C",
        "phosphoryl": "COP(=O)(OC)OC",
    }
    for head, smi in positives.items():
        mol = Chem.MolFromSmiles(smi)
        assert mol is not None
        assert mol.HasSubstructMatch(pats[head]), f"{head} failed to match {smi}"

    heptyl_acetate = Chem.MolFromSmiles("CCCCCCCOC(C)=O")
    assert heptyl_acetate is not None
    for head, pat in pats.items():
        assert not heptyl_acetate.HasSubstructMatch(pat), f"{head} leaked onto n-heptyl acetate"


def test_43_head_layout_and_33_edge_dag_match_bundled_onnx_meta() -> None:
    """43-head label order and 33-edge DAG match the bundled ONNX metadata JSON."""
    assert len(TRAINABLE_FAMILY_V4) == 8
    assert len(TRAINABLE_SPECIFIC_V4) == 26
    assert len(TRAINABLE_SPECIFIC_NEW_V4) == 9
    assert len(TRAINABLE_SPECIFIC_43H_V4) == 35
    assert len(TRAINABLE_43H_V4) == 43
    assert len(V4_DAG_EDGES_43H) == 33
    assert ("nitro", "nitrogen_containing") not in V4_DAG_EDGES_43H
    assert ("ester", "C_O_containing") not in V4_DAG_EDGES_43H

    meta = json.loads(DEFAULT_STUDENT_ONNX_META.read_text(encoding="utf-8"))
    assert tuple(meta["label_names"]) == TRAINABLE_43H_V4
    meta_edges = tuple(
        (meta["label_names"][c], meta["label_names"][p]) for c, p in meta["dag_edges"]
    )
    assert meta_edges == V4_DAG_EDGES_43H
