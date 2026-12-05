"""A completely correct polymer (polymer_full) also needs a correct core (flag FULL_NEEDS_CORE in polymer_eval.polymer).
The reading below puts an extra * between two backbone carbons: its repeat units, end groups and architecture match the
reference, but its core does not."""
import pytest

from polymer_eval import arch2axis as A2
from polymer_eval import polymer as P
from polymer_eval.evaluate import _full_needs_core, score_item
from polymer_eval.score import score

ITEM = {"id": "BA-0194", "category": "polymer", "architecture": "block", "sequence": "", "arch_not_drawn": "False", "gold_smiles": "*CC(CC(*)(C)C(=O)OC1(CC)C2CC3CC(C2)CC1C3)c1ccc(O)cc1 |Sg:n:1,2,22,23,24,25,26,27,28:x:ht:::,Sg:n:3,4,6,7,8,9,10,11,12,13,18,17,16,15,14,21,20,19:y:ht:::|"}
PRED = "*CC(*CC(*)(C)C(=O)OC1(CC)C2CC3CC(C2)CC1C3)c1ccc(O)cc1 |Sg:n:1,2,23,24,25,26,27,28,29:x:ht:::,Sg:n:4,5,7,8,9,10,11,12,13,14,19,18,17,16,15,22,21,20:y:ht:::|"


@pytest.fixture
def rule_off():
    P.FULL_NEEDS_CORE = False
    yield
    P.FULL_NEEDS_CORE = True


def test_flag_on_by_default():
    assert P.FULL_NEEDS_CORE


@pytest.mark.parametrize("open_ch3", [True, False])
def test_ba0194_reading_is_not_completely_correct(open_ch3):
    s = score_item(ITEM, PRED, [], open_ch3)[1]
    assert s["core"] is False and s["polymer_full"] is False


@pytest.mark.parametrize("open_ch3", [True, False])
def test_rule_off_gives_the_old_verdict(rule_off, open_ch3):
    s = score_item(ITEM, PRED, [], open_ch3)[1]
    assert s["core"] is False and s["polymer_full"] is True  # the verdict


@pytest.mark.parametrize("open_ch3", [True, False])
def test_a_correct_reading_stays_completely_correct(open_ch3):
    s = score_item(ITEM, ITEM["gold_smiles"], [], open_ch3)[1]
    assert s["core"] is True and s["polymer_full"] is True


def test_plain_score_requires_core():
    s = score(ITEM["gold_smiles"], PRED, "polymer", "")
    assert s["core"] is False and s["polymer_full"] is False
    t = score("*CC(*)c1ccccc1 |Sg:n:1,2,3,4,5,6,7,8:n:ht:::|", "*CC(*)c1ccccc1 |Sg:n:1,2,3,4,5,6,7,8:n:ht:::|", "polymer", "homopolymer")
    assert t["core"] is True and t["polymer_full"] is True


def test_two_axis_recompute_requires_core():
    s = dict(valid=True, core=False, sru=True, end_groups=True, architecture=False, polymer_full=False)
    assert A2.apply(s, True)["polymer_full"] is False
    assert A2.apply(dict(s, core=True), True)["polymer_full"] is True


def test_row_check_after_merges():
    merged = dict(core=False, sru=True, end_groups=True, architecture=True, polymer_full=True)  # levels OR-merged one by one
    assert _full_needs_core("polymer", merged, "gold", "")[1]["polymer_full"] is False
    ok = dict(merged, core=True)
    assert _full_needs_core("polymer", ok, "gold", "")[1]["polymer_full"] is True
