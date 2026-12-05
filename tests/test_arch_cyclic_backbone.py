"""Cyclic backbone: a tadpole (ring + linear tail) and a cyclic brush (ring with bracketed side
chains) are architecture cyclic; a ring inside a repeat unit (benzene, sugar, imide) never makes a polymer cyclic."""
import sys
from pathlib import Path

from rdkit import Chem

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from polymer_eval import polymer as P  # noqa: E402
from polymer_eval.polymer import architecture_of, read  # noqa: E402


def _cx(smiles: str, labels: dict | None = None) -> str:
    """Atom-map numbers mark bracket membership, one digit per bracket (12 = in brackets 1 and 2, i.e. nested);
    labels n, m, p ...; returns CXSMILES with SRU Sgroups."""
    m = Chem.MolFromSmiles(smiles)
    groups = {}
    for a in m.GetAtoms():
        if a.GetAtomMapNum():
            for d in str(a.GetAtomMapNum()):
                groups.setdefault(int(d), []).append(a.GetIdx())
            a.SetAtomMapNum(0)
    for k, atoms in sorted(groups.items()):
        sg = Chem.CreateMolSubstanceGroup(m, "SRU")
        for i in atoms:
            sg.AddAtomWithIdx(i)
        sg.SetProp("LABEL", (labels or {}).get(k, "nmpq"[k - 1]))
        sg.SetProp("CONNECT", "HT")
    return Chem.MolToCXSmiles(m)


# ring: [CH2-CH(Ph)] unit closed through an ester linker
CYCLIC = "[CH:1]1([c:1]2[cH:1][cH:1][cH:1][cH:1][cH:1]2)[CH2:1]C(=O)OCCO1"
# tadpole: the same ring with a linear PEG tail (its own bracket) on the linker
TADPOLE = "[CH:1]1([c:1]2[cH:1][cH:1][cH:1][cH:1][cH:1]2)[CH2:1]C(=O)OC(C[O:2][CH2:2][CH2:2]OC)CO1"
# tadpole with an open-ended tail
TADPOLE_OPEN = "[CH:1]1([c:1]2[cH:1][cH:1][cH:1][cH:1][cH:1]2)[CH2:1]C(=O)OC(C[O:2][CH2:2][CH2:2]*)CO1"
# cyclic brush: ring unit carrying a bracketed PEG side chain
BRUSH = "[CH:1]1([C:1](=[O:1])[O:1][CH2:12][CH2:12][O:12][CH3:1])[CH2:1]C(=O)OCCO1"
# controls: polystyrene (benzene inside the unit), a sugar backbone unit, a ladder strand pair
PS = "*[CH2:1][CH:1]([c:1]1[cH:1][cH:1][cH:1][cH:1][cH:1]1)*"
SUGAR = "*[O:1][CH:1]1[CH:1]([OH:1])[CH:1]([OH:1])[CH:1]([O:1]*)[O:1][CH:1]1[CH2:1][OH:1]"


def test_plain_cyclic_unchanged():
    assert architecture_of(read(_cx(CYCLIC))) == "cyclic"


def test_tadpole_is_cyclic():
    p = read(_cx(TADPOLE))
    assert p.cyclic is False and p.cyclic_backbone is True
    assert architecture_of(p) == "cyclic"
    assert architecture_of(read(_cx(TADPOLE_OPEN))) == "cyclic"


def test_cyclic_brush_is_cyclic():
    p = read(_cx(BRUSH))
    assert p.cyclic is False and p.cyclic_backbone is True
    assert architecture_of(p) == "cyclic"


def test_rings_inside_a_unit_do_not_make_it_cyclic():
    for s in (PS, SUGAR):
        p = read(_cx(s))
        assert p.cyclic_backbone is False and architecture_of(p) != "cyclic"


def test_flag_off_keeps_the_old_classes(monkeypatch):
    monkeypatch.setattr(P, "CYCLIC_BACKBONE", False)
    assert architecture_of(read(_cx(TADPOLE))) != "cyclic"
    assert architecture_of(read(_cx(BRUSH))) == "graft_comb"


def test_bracket_across_a_small_ring_is_not_a_cyclic_backbone():
    # a bracket drawn across a cyclobutane (two ring atoms inside, two outside): an artefact, not a macrocycle
    p = read(_cx("C1C[CH:1]([OH:1])[CH:1]1[OH:1]"))
    assert p.cyclic_backbone is False


# the paper style of a small cyclic chain: the unit's ring closed by ONE drawn CH2 / CH outside the brackets
PDMS3 = "[CH3:1][Si:1]1([CH3:1])C[O:1]1"                                  # 3-ring
PDMS3_TADPOLE = "[CH3:1][Si:1]1([CH3:1])C([CH2:2][CH2:2][O:2]C)[O:1]1"     # the CH carries a bracketed tail
PDMS3_BRUSH = "[Si:1]1([CH3:1])([CH2:1][CH2:12][O:12][CH3:1])C[O:1]1"      # nested side-chain bracket
LAC5 = "[CH3:1][CH:1]1[CH2:1][C:1](=[O:1])C[O:1]1"                          # 5-ring
LAC5_TADPOLE = "[CH3:1][CH:1]1[CH2:1][C:1](=[O:1])C([CH2:2][CH2:2][O:2]C)[O:1]1"
LAC5_BRUSH = "[CH:1]1([CH2:1][CH2:12][O:12][CH3:1])[CH2:1][C:1](=[O:1])C[O:1]1"


def test_one_ch2_small_rings_are_cyclic():
    for s in (PDMS3, PDMS3_TADPOLE, PDMS3_BRUSH, LAC5, LAC5_TADPOLE, LAC5_BRUSH):
        assert architecture_of(read(_cx(s))) == "cyclic", s


def test_one_ch2_exception_off_keeps_small_tadpoles_and_brushes_old(monkeypatch):
    monkeypatch.setattr(P, "CYCLIC_ONE_CH2", False)
    for s in (PDMS3_TADPOLE, PDMS3_BRUSH, LAC5_TADPOLE, LAC5_BRUSH):
        assert read(_cx(s)).cyclic_backbone is False, s


def test_fixed_count_ring_is_a_core_and_keeps_its_old_class(monkeypatch):
    s = _cx(TADPOLE, {1: "4"})  # the ring unit drawn as [unit]4: a defined core with one arm
    old = (monkeypatch.setattr(P, "CYCLIC_BACKBONE", False), architecture_of(read(s)))[1]
    monkeypatch.setattr(P, "CYCLIC_BACKBONE", True)
    assert read(s).cyclic_backbone is False and architecture_of(read(s)) == old != "cyclic"


def test_network_closed_through_a_macrocycle_keeps_its_old_class(monkeypatch):
    # two chains (open ends) joined by two bridges into a ring: each chain bracket has 4 crossing bonds
    s = _cx("*[CH2:1][CH:1]1[CH2:1][CH:1](*)COC[CH:2]([CH2:2]*)[CH2:2][CH:2](*)COC1")
    p = read(s)
    assert p.cyclic_backbone is False and architecture_of(p) == "network"


def test_ab2_on_a_ring_keeps_its_old_class(monkeypatch):
    s = _cx("[CH:1]1([CH2:12][CH:12]([O:12]*)[O:12]*)[CH2:1]C(=O)OCCO1")  # AB2 unit (3 crossing bonds) on the ring
    monkeypatch.setattr(P, "CYCLIC_BACKBONE", False)
    old = architecture_of(read(s))
    monkeypatch.setattr(P, "CYCLIC_BACKBONE", True)
    assert read(s).cyclic_backbone is False and architecture_of(read(s)) == old


# cases: two units on one ring, tadpole on such a ring, brush on a ring unit + linker
PH = "[c:1]2[cH:1][cH:1][cH:1][cH:1][cH:1]2"
CYC2 = f"[CH:1]1({PH})[CH2:1][CH:2]([C:2](=[O:2])[O:2][CH3:2])[CH2:2]C(=O)OCCO1"     # cyclic copolymer, ring >= 7
CYC2_SMALL = f"[CH:1]1({PH})[CH2:1][CH:2]([C:2](=[O:2])[O:2][CH3:2])[CH2:2]C1"       # one CH2 closes the ring
TAD2 = f"[CH:1]1({PH})[CH2:1][CH:2]([C:2](=[O:2])[O:2][CH3:2])[CH2:2]C(=O)OC(C[O:3][CH2:3][CH2:3]OC)CO1"
TAD2_SMALL = f"[CH:1]1({PH})[CH2:1][CH:2]([C:2](=[O:2])[O:2][CH3:2])[CH2:2]C1[CH2:3][CH2:3][O:3]C"
BRUSH_NOT_NESTED = "[CH:1]1([C:1](=[O:1])[O:1][CH2:2][CH2:2][O:2]C)[CH2:1]C(=O)OCCO1"
BRUSH_NOT_NESTED_SMALL = "[CH:1]1([C:1](=[O:1])[O:1][CH2:2][CH2:2][O:2]C)[CH2:1]C1"


def test_two_units_on_one_ring_stay_cyclic_by_the_old_rule():
    for s in (CYC2, CYC2_SMALL):
        p = read(_cx(s))
        assert p.cyclic is True and architecture_of(p) == "cyclic"


def test_tadpole_on_a_two_unit_ring_is_cyclic():
    for s in (TAD2, TAD2_SMALL):
        p = read(_cx(s))
        assert p.cyclic is False and p.cyclic_backbone is True and architecture_of(p) == "cyclic"


def test_brush_with_a_top_level_side_bracket_on_the_ring_unit_keeps_its_old_class():
    # narrow rule (not widened): the side chain's own bracket bonds straight to the ring bracket, which then has 3
    # crossing bonds (2 ring + 1 not) -> not ring-closed and fails the 'no bracket with 3+ crossings' guard; the old
    # rules read the three-ended ring unit as dendritic. Drawn with the side bracket nested (BRUSH) it is cyclic.
    for s in (BRUSH_NOT_NESTED, BRUSH_NOT_NESTED_SMALL):
        p = read(_cx(s))
        assert p.cyclic_backbone is False and architecture_of(p) == "dendritic_hyperbranched"
