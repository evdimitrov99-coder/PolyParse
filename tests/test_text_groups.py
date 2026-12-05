"""Condensed text groups are read by rule (polymer_eval.condensed), and R with one lowercase letter is a generic
group, not an element."""
import pytest
from rdkit import Chem

from polymer_eval import condensed
from polymer_eval import polymer as P
from polymer_eval.score import score

LEVELS = ["exact", "core", "sru", "end_groups", "polymer_full"]


def sg(smi, lab="n", exclude=()):
    base, _, ext = smi.partition(" |")
    m = Chem.MolFromSmiles(base, sanitize=False)
    idx = [a.GetIdx() for a in m.GetAtoms() if a.GetSymbol() != "*" and a.GetIdx() not in exclude]
    parts = [ext.rstrip("|")] if ext else []
    parts.append(f"Sg:n:{','.join(map(str, idx))}:{lab}:ht:::")
    return base + " |" + ",".join(parts) + "|"


def lsg(smi, labels, exclude=()):
    m = Chem.MolFromSmiles(smi, sanitize=False)
    x = smi + " |$" + ";".join(labels.get(i, "") for i in range(m.GetNumAtoms())) + "$"
    idx = [a.GetIdx() for a in m.GetAtoms() if (a.GetSymbol() != "*" or a.GetIdx() in labels) and a.GetIdx() not in exclude]
    return x + f",Sg:n:{','.join(map(str, idx))}:n:ht:::|"


def fails(gold, pred, cat="polymer"):
    base, s = score(gold, gold, cat, "x"), score(gold, pred, cat, "x")
    return [k for k in LEVELS if base.get(k) and not s.get(k)]


g1 = sg("*OCCCOC(=O)CC*")
g2 = sg("*NCCCCCCNC(=O)CCCCC(=O)*")
gE = sg("*CC(*)C(=O)OCC")
OR = lsg("*CC(*)C(=O)O*", {7: "R"})
F13 = sg("*CC(*)C(=O)OCCC(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F")
QUAT = sg("*CC(*)C(=O)OCC[N+](C)(C)C.[Cl-]")

SAME = [
    ("(CH2) in chain", g1, lsg("*OC*COC(=O)CC*", {3: "(CH2)"})),
    ("H2C in chain", g1, lsg("*OC*COC(=O)CC*", {3: "H2C"})),
    ("(CH2)3 in chain", g1, lsg("*O*OC(=O)CC*", {2: "(CH2)3"})),
    ("CH2CH2CH2", g1, lsg("*O*OC(=O)CC*", {2: "CH2CH2CH2"})),
    ("(H2C)3", g1, lsg("*O*OC(=O)CC*", {2: "(H2C)3"})),
    ("NH in chain", g2, lsg("**CCCCCCNC(=O)CCCCC(=O)*", {1: "NH"})),
    ("HN in chain", g2, lsg("**CCCCCCNC(=O)CCCCC(=O)*", {1: "HN"})),
    ("OCH2CH3", gE, lsg("*CC(*)C(=O)*", {6: "OCH2CH3"})),
    ("OC2H5", gE, lsg("*CC(*)C(=O)*", {6: "OC2H5"})),
    ("CH2CH3 on O", gE, lsg("*CC(*)C(=O)O*", {7: "CH2CH3"})),
    ("OCH2Ph", sg("*CC(*)C(=O)OCc1ccccc1"), lsg("*CC(*)C(=O)*", {6: "OCH2Ph"})),
    ("sec-Bu", sg("*CC(*)C(C)CC"), lsg("*CC(*)*", {4: "sec-Bu"})),
    ("CH(CH3)2", sg("*CC(*)C(C)C"), lsg("*CC(*)*", {4: "CH(CH3)2"})),
    ("OR4", OR, lsg("*CC(*)C(=O)*", {6: "OR4"})),
    ("R4O", OR, lsg("*CC(*)C(=O)*", {6: "R4O"})),
    ("COOR4", OR, lsg("*CC(*)*", {4: "COOR4"})),
    ("R5OOC", OR, lsg("*CC(*)*", {4: "R5OOC"})),
    ("R5COO", lsg("*CC(*)OC(=O)*", {7: "R"}), lsg("*CC(*)*", {4: "R5COO"})),
    ("OCOR5", lsg("*CC(*)OC(=O)*", {7: "R"}), lsg("*CC(*)*", {4: "OCOR5"})),
    ("(CF2)5CF3", F13, lsg("*CC(*)C(=O)OCC*", {9: "(CF2)5CF3"})),
    ("C22H45", sg("*CC(*)C(=O)O" + "C" * 22), lsg("*CC(*)C(=O)O*", {7: "C22H45"})),
    ("NMe3+", QUAT, lsg("*CC(*)C(=O)OCC*.[Cl-]", {9: "NMe3+"})),
    ("N+(CH3)3", QUAT, lsg("*CC(*)C(=O)OCC*.[Cl-]", {9: "N+(CH3)3"})),
    ("CH2CH2OH", sg("*CC(*)C(=O)OCCO"), lsg("*CC(*)C(=O)O*", {7: "CH2CH2OH"})),
    ("COCl", sg("*CC(*)C(=O)Cl"), lsg("*CC(*)*", {4: "COCl"})),
    ("CH=CH2", sg("*CC(*)C=C"), lsg("*CC(*)*", {4: "CH=CH2"})),
    ("Si(CH3)2 in chain", sg("*O[Si](C)(C)*"), lsg("*O**", {2: "Si(CH3)2"})),
    ("C6H4 in chain (para)", sg("*Oc1ccc(cc1)C(C)(C)*"), lsg("*O*C(C)(C)*", {2: "C6H4"})),
] + [(f"generic R vs {b}", lsg("*CC(*)C(=O)O*", {7: "R"}), lsg("*CC(*)C(=O)O*", {7: b}))
     for b in ("R1", "R'", "Ar", "Ra", "Rb", "Rf", "Re", "Rh", "R4")]

DIFFERENT = [
    ("OR vs RCOO", lsg("*CC(*)C(=O)*", {6: "OR"}), lsg("*CC(*)C(=O)*", {6: "RCOO"})),
    ("OR vs ROCO", lsg("*CC(*)C(=O)*", {6: "OR"}), lsg("*CC(*)C(=O)*", {6: "ROCO"})),
    ("ethyl vs propyl ester", gE, lsg("*CC(*)C(=O)*", {6: "OC3H7"})),
    ("(CH2)3 vs (CH2)4", g1, lsg("*O*OC(=O)CC*", {2: "(CH2)4"})),
]


@pytest.mark.parametrize("name,gold,pred", SAME, ids=[x[0] for x in SAME])
def test_same(name, gold, pred):
    assert fails(gold, pred) == []


@pytest.mark.parametrize("name,gold,pred", DIFFERENT, ids=[x[0] for x in DIFFERENT])
def test_different(name, gold, pred):
    assert fails(gold, pred) != []


@pytest.mark.parametrize("lab", ["C8H13", "C10H25", "MMMBTs", "Gua"])
def test_not_a_formula(lab):
    assert condensed.resolve(lab) is None


def test_lowercase_r_is_not_an_element():
    assert all(P._element_label(x) is None for x in ("Ra", "Rb", "Rf", "Re", "Rh"))
    assert P._element_label("Br") == "Br"
