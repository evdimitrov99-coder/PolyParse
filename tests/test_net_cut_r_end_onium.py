"""The network bridge-cut rule (net_cut), the broad R-end rule (r_end) and onium text groups (onium), each with
its flag in polymer_eval.polymer."""
import pytest
from rdkit import Chem

from polymer_eval import polymer as P
from polymer_eval import r_end
from polymer_eval.evaluate import score_item


def sgs(smi, *units, labels=None):
    """CXSMILES with atom labels and one SRU (label n) per atom list."""
    m = Chem.MolFromSmiles(smi, sanitize=False)
    ext = []
    if labels:
        ext.append("$" + ";".join(labels.get(i, "") for i in range(m.GetNumAtoms())) + "$")
    ext += [f"Sg:n:{','.join(map(str, u))}:n:ht:::" for u in units]
    return smi + " |" + ",".join(ext) + "|"


def item(gold, arch="homopolymer"):
    return {"id": "T", "category": "polymer", "architecture": arch, "gold_smiles": gold}


def levels(g, pred, ch3=True):
    return score_item(g, pred, [], ch3)[1]


@pytest.fixture
def flags():
    old = (P.NET_CUT, P.R_END_BROAD, P.ONIUM)
    yield
    P.NET_CUT, P.R_END_BROAD, P.ONIUM = old
    P._onium_sync()


# network: two main chains joined by an ester bridge; the gold cuts the bridge between atoms 7 and 8, the reading between 6 and 7
NET = "*CC(*)C(=O)OCCOC(=O)C(*)C*"
NET_GOLD = sgs(NET, [1, 2, 4, 5, 6, 7], [8, 9, 10, 11, 12, 14])
NET_READ = sgs(NET, [1, 2, 4, 5, 6], [7, 8, 9, 10, 11, 12, 14])


def test_network_bridge_cut_elsewhere_is_equal(flags):
    s = levels(item(NET_GOLD, "network"), NET_READ)
    assert s["sru"] and s["core"]


def test_network_flag_off_is_the_old_verdict(flags):
    P.NET_CUT = False
    assert not levels(item(NET_GOLD, "network"), NET_READ)["sru"]


def test_network_rule_only_for_network_golds(flags):
    assert not levels(item(NET_GOLD, "graft_comb"), NET_READ)["sru"]


# R-end: a generic R / Ar / X / bare [k*] outside every bracket counts as an open end, on both sides
PS_GOLD = sgs("*CC(*)c1ccccc1", [1, 2, 4, 5, 6, 7, 8, 9])


@pytest.mark.parametrize("lab", ["R", "R1", "Ar", "X", "Hal"])
def test_generic_end_outside_brackets_is_an_open_end(flags, lab):
    pred = sgs("*CC(*)c1ccccc1", [1, 2, 4, 5, 6, 7, 8, 9], labels={0: lab})
    s = levels(item(PS_GOLD), pred)
    assert s["sru"] and s["end_groups"] and s["polymer_full"]


def test_bare_isotope_dummy_end_is_an_open_end(flags):
    s = levels(item(PS_GOLD), sgs("[3*]CC(*)c1ccccc1", [1, 2, 4, 5, 6, 7, 8, 9]))
    assert s["end_groups"] and s["polymer_full"]


def test_r_end_flag_off_is_the_old_verdict(flags):
    P.R_END_BROAD = False
    s = levels(item(PS_GOLD), sgs("*CC(*)c1ccccc1", [1, 2, 4, 5, 6, 7, 8, 9], labels={0: "R"}))
    assert not s["end_groups"]


def test_r_end_only_for_polymer_items(flags):
    # BM-0412 form: the gold's R is inside its bracket, the reading puts the bracket after it. In a markush item R is a
    # scheme variable: the old verdict (core true) stays; the same pair as a polymer item is read with R as an open end.
    smi = "*C(=O)N(CC#C)CCO"
    gold = sgs(smi, [0, 1, 2, 3, 7, 8], labels={0: "R"})
    pred = sgs(smi, [1, 2, 3, 7, 8], labels={0: "R"})
    mk = {"id": "T", "category": "markush", "architecture": "", "gold_smiles": gold}
    assert levels(mk, pred)["core"]
    P.R_END_BROAD = False
    assert levels(mk, pred)["core"]  # the same as with the rule switched off
    P.R_END_BROAD = True
    # as a polymer item the rule only forgives, so the reading right without the rule stays right
    s, by_level = score_item(item(gold), pred, [], True)[1], score_item(item(gold), pred, [], True)[3]
    assert s["core"] and "core=r_end_off" in by_level


def test_r_end_forgives_bm0462_form(flags):
    # BM-0462 form: R ends on the gold's chain outside its bracket, the reading draws the same R inside its
    # bracket. With the rule alone core failed; forgiving keeps the reading right, and a reading right with the rule
    # (an open end for the R) is still right.
    smi = "*CC(*)C(=O)OCC*"
    gold = sgs(smi, [1, 2, 4, 5, 6, 7, 8], labels={0: "R", 9: "R"})
    pred = sgs(smi, [0, 1, 2, 4, 5, 6, 7, 8], labels={0: "R", 9: "R"})
    assert levels(item(gold), pred)["core"]
    assert levels(item(gold), sgs("*CC(*)C(=O)OCC*", [1, 2, 4, 5, 6, 7, 8]))["core"]


def test_r_inside_a_unit_stays_r():
    m = P._mol(sgs("*CC(*)C(=O)O*", [1, 2, 4, 5, 6, 7], labels={7: "R"}))
    assert r_end.r_end_atoms(m, "broad") == []
    m2 = P._mol(sgs("*CC(*)C(=O)O*", [1, 2, 4, 5, 6], labels={7: "R"}))
    assert len(r_end.r_end_atoms(m2, "broad")) == 1  # the same R outside the bracket is an end


def test_r_end_restored_after_scoring():
    orig = P._mark_r_groups
    levels(item(PS_GOLD), PS_GOLD)
    assert P._mark_r_groups is orig


# onium: a charged text group with its counter-ion
QUAT = sgs("*CC(*)C(=O)OCC[N+](C)(C)C.[Cl-]", [1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13])
SULF = sgs("*CC(*)C(=O)OCC[S+](C)C.[Cl-]", [1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12])


@pytest.mark.parametrize("gold,lab", [(QUAT, "NMe3Cl"), (QUAT, "Me3NCl"), (SULF, "SMe2Cl")])
def test_onium_label_expands(flags, gold, lab):
    pred = sgs("*CC(*)C(=O)OCC*", [1, 2, 4, 5, 6, 7, 8, 9], labels={9: lab})
    s = levels(item(gold), pred)
    assert s["core"] and s["sru"] and s["polymer_full"]


def test_onium_sr2cl_is_known(flags):
    P._onium_sync()
    assert P.SUPERATOMS.get("SR2Cl") == "[S+]([1*])([1*]).[Cl-]"
    assert P.SUPERATOMS.get("NMe3Cl") == "[N+](C)(C)(C).[Cl-]"


def test_onium_flag_off_is_the_old_verdict(flags):
    P.ONIUM = False
    P._onium_sync()
    assert "NMe3Cl" not in P.SUPERATOMS
    pred = sgs("*CC(*)C(=O)OCC*", [1, 2, 4, 5, 6, 7, 8, 9], labels={9: "NMe3Cl"})
    assert not levels(item(QUAT), pred)["core"]
