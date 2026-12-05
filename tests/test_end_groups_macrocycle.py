"""a macrocycle RDKit perceives as aromatic as a whole (aryl-C#C-aryl ring,
BA-0062 form) with one unit bracketed: the drawn units outside the bracket are cut on a Kekulé copy, so the piece is a
valid molecule and a gold scores itself on end groups."""
import sys
from pathlib import Path

from rdkit import Chem

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from polymer_eval.polymer import _mol, read  # noqa: E402
from polymer_eval.score import score  # noqa: E402


def _cx(smiles):
    m = Chem.MolFromSmiles(smiles)
    sg = Chem.CreateMolSubstanceGroup(m, "SRU")
    for a in m.GetAtoms():
        if a.GetAtomMapNum():
            sg.AddAtomWithIdx(a.GetIdx())
            a.SetAtomMapNum(0)
    sg.SetProp("LABEL", "n")
    sg.SetProp("CONNECT", "HT")
    return Chem.MolToCXSmiles(m)


# the BA-0062 skeleton with OMe for OC14H29: RDKit perceives the whole aryl-C#C-aryl / N-methylamide macrocycle as
# aromatic (c#c); one C#C is bracketed, so the rest of the ring is cut out as the piece outside the bracket
SKELETON = ("COc1cc2c#cc3ccccc3n(C)c(=O)c3ccc(c#cc4ccccc4n(C)c(=O)c4ccc(c#cc5ccccc5n(C)c(=O)c1cc2)cc4OC)cc3OC")


def _ring_with_one_alkyne_bracketed():
    m = Chem.MolFromSmiles(SKELETON)
    b = next(b for b in m.GetBonds() if b.GetBondType() == Chem.BondType.TRIPLE)
    assert b.GetIsAromatic()  # the form that broke the end groups
    sg = Chem.CreateMolSubstanceGroup(m, "SRU")
    for i in (b.GetBeginAtomIdx(), b.GetEndAtomIdx()):
        sg.AddAtomWithIdx(i)
    sg.SetProp("LABEL", "n")
    sg.SetProp("CONNECT", "HT")
    return Chem.MolToCXSmiles(m)


def test_macrocycle_rest_is_a_valid_piece_and_the_gold_scores_itself():
    g = _ring_with_one_alkyne_bracketed()
    p = read(g)
    assert p.end_groups and all(_mol(e) is not None for e in p.end_groups)  # parses back
    assert all("#" in e for e in p.end_groups)  # the C#C outside the bracket stays a triple bond
    s = score(g, g, "polymer", "cyclic")
    assert s["end_groups"] is True and s["core"] is True and s["sru"] is True


def test_linear_end_groups_unchanged():
    g = "CC(C)(C#N)[CH2:1][CH:1]([c:1]1[cH:1][cH:1][cH:1][cH:1][cH:1]1)Br"
    p = read(_cx(g))
    assert sorted(p.end_groups) == sorted(["*Br", "*C(C)(C)C#N"])
