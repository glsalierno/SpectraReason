"""RDKit SMARTS matrix for the 26 trainable v4 specific heads.

Each head is checked on canonical positive molecules and on its primary
confounders. The matrix also pins the cleaned label definitions: aniline-like
amines are N attached to an aromatic carbon and exclude anilides, aliphatic
amines exclude aniline-like nitrogens and no longer inherit primary/secondary
amine fallbacks, tertiary amines exclude nitro/nitrate nitrogen, alcohols exclude
carboxylic-acid O-H, and
carboxylic_acid_OH is no longer a trainable specific head.
"""

from __future__ import annotations

import pytest

Chem = pytest.importorskip("rdkit.Chem")

from ml.ftir_ontology import TRAINABLE_SPECIFIC_V4, infer_v4_specific_smarts  # noqa: E402

EXPECTED_HEADS = (
    "alcohol",
    "phenol",
    "primary_amine",
    "secondary_amine",
    "tertiary_amine",
    "aniline_like_amine",
    "aliphatic_amine",
    "amide",
    "pyrrole_like_NH",
    "cyclic_amine",
    "ketone",
    "aldehyde",
    "ester",
    "carboxylic_acid",
    "carbonate",
    "urethane",
    "ether",
    "aryl_ether",
    "nitrile",
    "nitro",
    "alkene",
    "alkyne",
    "aromatic",
    "heteroaromatic",
    "siloxane",
    "silicone_or_silane",
)

SMILES = {
    "ethanol": "CCO",
    "phenol": "Oc1ccccc1",
    "benzyl alcohol": "OCc1ccccc1",
    "benzoic acid": "OC(=O)c1ccccc1",
    "acetic acid": "CC(=O)O",
    "aniline": "Nc1ccccc1",
    "N-methylaniline": "CNc1ccccc1",
    "benzylamine": "NCc1ccccc1",
    "ethylamine": "CCN",
    "diethylamine": "CCNCC",
    "triethylamine": "CCN(CC)CC",
    "piperidine": "C1CCNCC1",
    "indole": "c1ccc2[nH]ccc2c1",
    "pyrrole": "c1cc[nH]c1",
    "pyridine": "c1ccncc1",
    "acetamide": "CC(N)=O",
    "acetanilide": "CC(=O)Nc1ccccc1",
    "ethyl acetate": "CCOC(C)=O",
    "dimethyl carbonate": "COC(=O)OC",
    "ethyl carbamate": "CCOC(N)=O",
    "nitrobenzene": "O=[N+]([O-])c1ccccc1",
    "acetonitrile": "CC#N",
    "acetone": "CC(C)=O",
    "acetaldehyde": "CC=O",
    "diethyl ether": "CCOCC",
    "anisole": "COc1ccccc1",
    "cyclohexene": "C1CCC=CC1",
    "phenylacetylene": "C#Cc1ccccc1",
    "benzene": "c1ccccc1",
    "hexamethyldisiloxane": "C[Si](C)(C)O[Si](C)(C)C",
    "trimethylsilane": "C[SiH](C)C",
    "N,N-dimethylaniline": "CN(C)c1ccccc1",
    "N-methylpiperidine": "CN1CCCCC1",
    "nitromethane": "C[N+](=O)[O-]",
    "methyl nitrate": "CO[N+](=O)[O-]",
    "N-nitrosodimethylamine": "CN(C)N=O",
    "N,N-dimethylformamide": "CN(C)C=O",
    "N-methylacetanilide": "CC(=O)N(C)c1ccccc1",
    "methyl N-phenylcarbamate": "COC(=O)Nc1ccccc1",
    "diphenylamine": "c1ccc(Nc2ccccc2)cc1",
    "4-aminopyridine": "Nc1ccncc1",
}

# label -> (positive molecule names, negative / confounder molecule names)
MATRIX: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "alcohol": (("ethanol", "benzyl alcohol"), ("phenol", "benzoic acid", "acetic acid")),
    "phenol": (("phenol",), ("ethanol", "benzyl alcohol", "benzoic acid")),
    "primary_amine": (("aniline", "benzylamine", "ethylamine"), ("acetamide", "diethylamine")),
    "secondary_amine": (("diethylamine", "N-methylaniline", "piperidine"), ("ethylamine", "acetamide")),
    "tertiary_amine": (
        ("triethylamine", "N,N-dimethylaniline", "N-methylpiperidine"),
        (
            "diethylamine",
            "ethylamine",
            "nitrobenzene",
            "nitromethane",
            "methyl nitrate",
            "N-nitrosodimethylamine",
            "N,N-dimethylformamide",
            "N-methylacetanilide",
        ),
    ),
    "aniline_like_amine": (
        ("aniline", "N-methylaniline", "diphenylamine", "4-aminopyridine"),
        ("benzylamine", "ethylamine", "acetamide", "acetanilide", "methyl N-phenylcarbamate", "N,N-dimethylaniline"),
    ),
    "aliphatic_amine": (
        ("benzylamine", "ethylamine", "diethylamine", "triethylamine", "piperidine"),
        (
            "acetamide",
            "indole",
            "aniline",
            "N-methylaniline",
            "N,N-dimethylaniline",
            "diphenylamine",
            "4-aminopyridine",
            "nitrobenzene",
            "nitromethane",
            "methyl nitrate",
        ),
    ),
    "amide": (("acetamide", "acetanilide"), ("ethylamine", "ethyl acetate")),
    "pyrrole_like_NH": (("indole", "pyrrole"), ("aniline", "pyridine")),
    "cyclic_amine": (("piperidine",), ("diethylamine", "pyrrole")),
    "ketone": (("acetone",), ("acetaldehyde", "ethyl acetate", "benzoic acid")),
    "aldehyde": (("acetaldehyde",), ("acetone", "ethanol")),
    "ester": (("ethyl acetate",), ("benzoic acid", "acetamide", "diethyl ether")),
    "carboxylic_acid": (("benzoic acid", "acetic acid"), ("ethyl acetate", "ethanol", "phenol")),
    "carbonate": (("dimethyl carbonate",), ("ethyl acetate", "acetone")),
    "urethane": (("ethyl carbamate",), ("acetamide", "ethyl acetate")),
    "ether": (("diethyl ether",), ("anisole", "ethyl acetate", "ethanol", "phenol")),
    "aryl_ether": (("anisole",), ("diethyl ether", "phenol")),
    "nitrile": (("acetonitrile",), ("phenylacetylene", "ethylamine")),
    "nitro": (("nitrobenzene",), ("aniline", "acetonitrile")),
    "alkene": (("cyclohexene",), ("benzene", "phenylacetylene")),
    "alkyne": (("phenylacetylene",), ("acetonitrile", "cyclohexene")),
    "aromatic": (("benzene", "phenol", "aniline"), ("cyclohexene", "ethanol")),
    "heteroaromatic": (("pyrrole", "indole", "pyridine"), ("benzene", "phenol")),
    "siloxane": (("hexamethyldisiloxane",), ("trimethylsilane", "diethyl ether")),
    "silicone_or_silane": (("trimethylsilane", "hexamethyldisiloxane"), ("ethanol", "benzene")),
}


def _labels(name: str) -> dict[str, int]:
    mol = Chem.MolFromSmiles(SMILES[name])
    assert mol is not None, name
    return infer_v4_specific_smarts(mol)


def test_specific_head_list_has_26_distinct_heads_without_carboxylic_acid_oh() -> None:
    assert tuple(TRAINABLE_SPECIFIC_V4) == EXPECTED_HEADS
    assert len(TRAINABLE_SPECIFIC_V4) == 26
    assert "carboxylic_acid_OH" not in TRAINABLE_SPECIFIC_V4
    assert set(MATRIX) == set(EXPECTED_HEADS)


@pytest.mark.parametrize("label", EXPECTED_HEADS)
def test_specific_head_matches_targets_and_rejects_confounders(label: str) -> None:
    positives, negatives = MATRIX[label]
    for name in positives:
        assert _labels(name)[label] == 1, f"{label} should match {name}"
    for name in negatives:
        assert _labels(name)[label] == 0, f"{label} should not match {name}"


def test_aniline_like_amine_is_distinct_from_primary_amine() -> None:
    aniline = _labels("aniline")
    benzylamine = _labels("benzylamine")
    assert aniline["aniline_like_amine"] == 1 and aniline["primary_amine"] == 1
    assert benzylamine["primary_amine"] == 1 and benzylamine["aniline_like_amine"] == 0


def test_aniline_like_and_aliphatic_amine_heads_partition_amines() -> None:
    # Aniline-type nitrogens belong to aniline_like_amine only; benzylamine is aliphatic.
    for name in ("aniline", "N-methylaniline"):
        labels = _labels(name)
        assert labels["aniline_like_amine"] == 1 and labels["aliphatic_amine"] == 0, name
    benzyl = _labels("benzylamine")
    assert benzyl["aliphatic_amine"] == 1 and benzyl["aniline_like_amine"] == 0
    dma = _labels("N,N-dimethylaniline")
    assert dma["tertiary_amine"] == 1 and dma["aliphatic_amine"] == 0 and dma["aniline_like_amine"] == 0
    acetanilide = _labels("acetanilide")
    assert acetanilide["amide"] == 1 and acetanilide["aniline_like_amine"] == 0


def test_nitro_groups_do_not_count_as_amines() -> None:
    for name in ("nitrobenzene", "nitromethane"):
        labels = _labels(name)
        assert labels["nitro"] == 1, name
        assert labels["tertiary_amine"] == 0 and labels["aliphatic_amine"] == 0, name
    # Nitrate ester (R-O-NO2) is excluded from nitro and must never leak into amines
    nitrate = _labels("methyl nitrate")
    assert nitrate["nitro"] == 0
    assert nitrate["tertiary_amine"] == 0 and nitrate["aliphatic_amine"] == 0


def test_carboxylic_acid_oh_request_falls_back_to_own_smarts_only() -> None:
    # Asking for the retired head explicitly must not copy the carboxylic_acid label.
    mol = Chem.MolFromSmiles(SMILES["ethanol"])
    out = infer_v4_specific_smarts(mol, ["carboxylic_acid_OH", "carboxylic_acid"])
    assert out["carboxylic_acid_OH"] == 0
