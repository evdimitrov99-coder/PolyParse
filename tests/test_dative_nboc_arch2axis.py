"""(a) A dative bond is a single bond, gold and reading (DATIVE_AS_SINGLE); (b) NBoc / NBOC = NHBoc
(ABBREV_NBOC); (c) the architecture level is topology x homo|copolymer (ARCH_2AXIS)."""
import csv
from pathlib import Path

import pytest
from rdkit import Chem

from polymer_eval import arch2axis as A2
from polymer_eval import dative_single as DS
from polymer_eval import polymer as P
from polymer_eval.evaluate import score_item
from polymer_eval.score import score

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def flags():
    old = (P.DATIVE_AS_SINGLE, P.ABBREV_NBOC, P.ARCH_2AXIS)
    yield
    P.DATIVE_AS_SINGLE, P.ABBREV_NBOC, P.ARCH_2AXIS = old
    P._abbrev_sync()


def lsg(smi, labels, units):
    m = Chem.MolFromSmiles(smi, sanitize=False)
    x = smi + " |$" + ";".join(labels.get(i, "") for i in range(m.GetNumAtoms())) + "$"
    return x + "," + ",".join(f"Sg:n:{','.join(map(str, u))}:{lab}:ht:::" for u, lab in units) + "|"


# (a) dative = single, both sides: a cis-Pt bis(pyridine) drawn with arrows vs the same complex with plain single bonds
DATIVE_GOLD = "Cl[Pt](Cl)(<-[n]1ccccc1)<-[n]1ccccc1"
SINGLE_READ = "Cl[Pt](Cl)([n]1ccccc1)[n]1ccccc1"


def test_dative_is_single_on_both_sides(flags):
    s = score(DATIVE_GOLD, SINGLE_READ, "small")
    assert s["exact"] and s["core"]
    assert score(SINGLE_READ, DATIVE_GOLD, "small")["exact"]


def test_dative_flag_off_is_the_old_verdict(flags):
    P.DATIVE_AS_SINGLE = False
    assert not score(DATIVE_GOLD, SINGLE_READ, "small")["exact"]


def test_dative_single_never_proxies_itself(flags):
    score("C", "C")
    assert type(DS.Chem).__name__ != "_Proxy"


# (b) NBoc
NHBOC = "*CC(*)C(=O)NC(=O)OC(C)(C)C |Sg:n:1,2,4,5,6,7,8,9,10,11,12:n:ht:::|"
NBOC = lsg("*CC(*)C(=O)*", {6: "NBoc"}, [([1, 2, 4, 5, 6], "n")])


@pytest.mark.parametrize("lab", ["NBoc", "NBOC"])
def test_nboc_is_nhboc(flags, lab):
    s = score(NHBOC, lsg("*CC(*)C(=O)*", {6: lab}, [([1, 2, 4, 5, 6], "n")]), "polymer", "homopolymer")
    assert s["exact"] and s["core"]


def test_nboc_flag_off_is_the_old_verdict(flags):
    P.ABBREV_NBOC = False
    P._abbrev_sync()
    assert "NBoc" not in P.SUPERATOMS
    assert not score(NHBOC, NBOC, "polymer", "homopolymer")["core"]


# (c) two axes: topology x homo|copolymer
def test_axes_block_equals_random():
    assert all(v is not False for v in A2.match("linear", {"block"}, ("linear", "random")).values())


def test_axes_homo_is_not_co():
    assert A2.match("linear", {"homo"}, ("linear", "block"))["sequence"] is False


def test_axes_star_co_is_not_star_homo():
    assert A2.match("star", {"random"}, ("star", "homo"))["sequence"] is False


def test_axes_linear_co_is_not_graft_co():
    m = A2.match("linear", {"block"}, ("graft", "block"))
    assert m["topology"] is False and m["sequence"] is True


DIBLOCK = "*CC(c1ccccc1)CC(*)C(=O)OC |Sg:n:1,2,3,4,5,6,7,8:x:ht:::,Sg:n:9,10,12,13,14,15:y:ht:::|"
RANDOM = "*CC(c1ccccc1)CC(*)C(=O)OC |Sg:n:1,2,3,4,5,6,7,8:x:ht:::,Sg:n:9,10,12,13,14,15:1-x:ht:::|"
HOMO = "*CC(*)c1ccccc1 |Sg:n:1,2,4,5,6,7,8,9:n:ht:::|"


def item(gold, tag):
    return {"id": "T", "category": "polymer", "architecture": tag, "gold_smiles": gold, "sequence": ""}


def test_block_gold_random_reading_is_right(flags):
    assert score_item(item(DIBLOCK, "block"), RANDOM, [], True)[1]["architecture"]


def test_homopolymer_gold_copolymer_reading_is_wrong(flags):
    assert score_item(item(HOMO, "homopolymer"), DIBLOCK, [], True)[1]["architecture"] is False


def test_2axis_replaces_the_verdict_in_polymer_full(flags):
    s = score_item(item(DIBLOCK, "block"), RANDOM, [], True)[1]
    assert s["polymer_full"] == all(s[k] is not False for k in ("sru", "end_groups", "architecture"))
