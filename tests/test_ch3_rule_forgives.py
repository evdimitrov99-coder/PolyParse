"""the open-ch3-ends rule only forgives (evaluate.score_item)."""
from polymer_eval import polymer
from polymer_eval.evaluate import score_item
from polymer_eval.score import score

# BA-0096 (PEGMA): the drawn methyl after the PEG bracket is real; the rule alone turns it into an open end
GOLD = {"id": "BA-0096", "category": "polymer", "architecture": "linear",
        "gold_smiles": "C=C(C)C(=O)OCCOC |Sg:n:6,7,8:8-9:ht:::|"}
COMO = "C=C(C)C(=O)OCCOC"  # the right atoms, written without a bracket


def _with_rule_only(gold, pred):
    old = polymer.OPEN_CH3_ENDS
    polymer.OPEN_CH3_ENDS = True
    try:
        return score(gold["gold_smiles"], pred, gold["category"], gold["architecture"])
    finally:
        polymer.OPEN_CH3_ENDS = old


def test_rule_alone_failed_the_real_methyl():
    assert not _with_rule_only(GOLD, COMO)["core"]


def test_forgive_only_passes_it():
    _, s, _, by_level = score_item(GOLD, COMO, [], open_ch3_ends=True)
    assert s["core"] and "core=ch3_off" in by_level


def test_never_worse_than_the_rule_and_flag_restored():
    old = polymer.OPEN_CH3_ENDS
    for pred in (COMO, "*OCCOC(=O)C(=C)C |Sg:n:1,2,3:8-9:ht:::|", "CCO", None):
        ruled = _with_rule_only(GOLD, pred)
        _, s, _, _ = score_item(GOLD, pred, [], open_ch3_ends=True)
        for k, v in ruled.items():
            if k in s and v:
                assert s[k], (pred, k)
    assert polymer.OPEN_CH3_ENDS == old


def test_variant_off_unchanged():
    _, s, _, by_level = score_item(GOLD, COMO, [], open_ch3_ends=False)
    t = score(GOLD["gold_smiles"], COMO, "polymer", "linear")
    assert {k: s[k] for k in t if k in s} == {k: t[k] for k in t if k in s} and by_level == ""
