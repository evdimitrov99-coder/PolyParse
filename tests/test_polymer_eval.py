import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from polymer_eval import read, same_sru, score


def test_frame_shift_and_direction():
    assert same_sru("*OCC*", "*CCO*")
    assert same_sru("*CC(*)c1ccccc1", "*C(CC*)c1ccccc1".replace("CC*", "C*"))  # PS written from the other end
    assert same_sru("*CC(C)(*)C(=O)OC", "*C(C)(C(=O)OC)C*")                    # PMMA


def test_doubled_unit_is_same_polymer():
    assert same_sru("*CC*", "*CCCC*")
    assert same_sru("*OCC*", "*OCCOCC*")
    assert not same_sru("*OCC*", "*OCCC*")


def test_different_polymers():
    assert not same_sru("*CC(*)c1ccccc1", "*CC(*)C")
    assert not same_sru("*CC(*)C(=O)OC", "*CC(*)OC(C)=O")  # PMA vs PVAc (isomers)


def test_cxsmiles_sru_with_end_groups():
    # Br-[CH2-CH(Ph)]n-C(CH3)3 : SRU atoms 1..8, end groups Br and tBu
    p = read("BrCC(c1ccccc1)C(C)(C)C |Sg:n:1,2,3,4,5,6,7,8::ht|")
    assert p.ok and len(p.srus) == 1
    assert same_sru(p.srus[0], "*CC(*)c1ccccc1")
    assert sorted(p.end_groups) == sorted(["*Br", "*C(C)(C)C"])


def test_molparser_style_sgroup_including_stars():
    p = read("*/C=C/c1ccc(*)cc1 |Sg:n:0,1,2,3,4,5,6,7,8,9:n:ht:::|")
    assert p.ok and len(p.srus) == 1 and not p.end_groups
    assert same_sru(p.srus[0], "*C=Cc1ccc(*)cc1")


def test_score_levels():
    s = score("*C=Cc1ccc(*)cc1", "*/C=C/c1ccc(*)cc1 |Sg:n:0,1,2,3,4,5,6,7,8,9:n:ht:::|", "polymer")
    assert s["sru"] and s["polymer_full"] and s["core"]
    capped = score("*C=Cc1ccc(*)cc1", "C/C=C/c1ccc(C)cc1", "polymer")
    assert not capped["sru"] and not capped["core"] and capped["core_capped"]
    small = score("CC(=O)O", "OC(C)=O", "other")
    assert small["exact"] and small["sru"] is None


def test_end_groups_scored_only_when_gold_has_them():
    gold = "BrCC(c1ccccc1)C(C)(C)C |Sg:n:1,2,3,4,5,6,7,8::ht|"
    s = score(gold, "*CC(*)c1ccccc1", "polymer")
    assert s["sru"] and s["end_groups"] is False and not s["polymer_full"]
    assert score(gold, gold, "polymer")["polymer_full"]


def test_molparser_esmiles_local_repeat():
    # MeO-[CH2CH2O]n-Me: atoms 0 C, 1 O, 2 C, 3 C, 4 O, 5 C; ports 2:1 and 4:5 enclose C2-C3-O4
    p = read("COCCOC<sep><g>[2:1]:[4:5]:|Sg:n|</g>")
    assert len(p.srus) == 1 and same_sru(p.srus[0], "*CCO*")
    assert sorted(p.end_groups) == sorted(["*OC", "*C"])
    whole = read("*CCO*<sep><d>0:<dum></d><d>4:<dum></d>|Sg:n|")
    assert len(whole.srus) == 1 and same_sru(whole.srus[0], "*CCO*")


def test_invented_end_groups_are_wrong_when_the_gold_has_open_ends():
    """Independent review: an answer with made-up end groups scored polymer_full."""
    gold = "*CC(*)c1ccccc1 |Sg:n:1,2,4,5,6,7,8,9:n:ht:::|"
    s = score(gold, "CCC(C)c1ccccc1 |Sg:n:1,2,4,5,6,7,8,9:n:ht:::|", "polymer")
    assert s["sru"] and s["end_groups"] is False and not s["polymer_full"]
    assert score(gold, gold, "polymer")["polymer_full"]


def test_abbreviation_labels_are_expanded_and_r_groups_kept():
    # MarkushGlyph-style answer: phenyl and nitro written as labels on dummy atoms
    assert score("O=[N+]([O-])c1ccc(cc1)CC", "*CC |$Ph;;$|".replace("*CC", "*CC"), "small")["valid"]
    s = score("CCc1ccccc1", "CC* |$;;Ph$|", "small")
    assert s["exact"]
    s = score("CC[N+](=O)[O-]", "CC* |$;;NO2$|", "small")
    assert s["exact"]
    r = score("*CC(*)[1*] |$;;;;R1$,Sg:n:1,2,4:n:ht:::|", "*CC(*)* |$;;;;R$,Sg:n:1,2,4:n:ht:::|", "polymer")
    assert r["sru"]  # generic R labels compare equal whatever their number


def test_named_pseudo_atoms_keep_their_identity():
    """PEG vs PS must differ, R vs R1 must match."""
    peg = "*CC(*)* |$;;;;PEG$,Sg:n:1,2:n:ht:::|"
    assert score(peg, peg, "polymer")["polymer_full"]
    assert not score(peg, "*CC(*)* |$;;;;PS$,Sg:n:1,2:n:ht:::|", "polymer")["exact"]
    assert score("*CC(*)* |$;;;;PEO$,Sg:n:1,2:n:ht:::|", peg, "polymer")["exact"]  # PEO = PEG
    assert score("*CC(*)* |$;;;;R$,Sg:n:1,2:n:ht:::|", "*CC(*)* |$;;;;R1$,Sg:n:1,2:n:ht:::|", "polymer")["exact"]


def test_bridge_between_composition_brackets_is_network():  # (WR-0049 form A)
    from polymer_eval import polymer as P
    a = "*CC(*)C(=O)OCCCCOC(=O)C(*)C* |Sg:n:1,2,4,5:x:ht:::,Sg:n:12,13,14,16:1-x:ht:::|"
    assert P.architecture_of(P.read(a)) == "network"
    assert score(a, a, "polymer", "network")["polymer_full"]
    try:
        P.EARLY_NETWORK = False
        assert P.architecture_of(P.read(a)) == "random_alternating"
    finally:
        P.EARLY_NETWORK = True


def test_composition_without_bridge_stays_random():  # control: x / 1-x, no bridge
    from polymer_eval import polymer as P
    b = "*CC(c1ccccc1)CC(C)(C(=O)OC)* |Sg:n:1,2,3,4,5,6,7,8:x:ht:::,Sg:n:9,10,11,12,13,14,15:1-x:ht:::|"
    assert P.architecture_of(P.read(b)) == "random_alternating"


def test_second_accepted_gold():  # label and model reading both correct
    from polymer_eval.score import with_alts
    gold = "*CC(CC(*)c1ccc(S(=O)(=O)[O-])cc1)C(=O)O.[Na+] |Sg:n:1,2,16,17,18:n:ht:::,Sg:n:3,4,6,7,8,9,10,11,12,13,14,15,19:m:ht:::|"
    alt = "*CC(CCCC(*)c1ccc(S(=O)(=O)[O-])cc1)C(=O)O.[Na+] |Sg:n:1,2,18,19,20:n:ht:::,Sg:n:5,6,8,9,10,11,12,13,14,15,16,17,21:m:ht:::|"
    other = "*CC(*)c1ccccc1 |Sg:n:1,2,3,4,5,6,7,8:n:ht:::|"
    for g_, a_ in ((gold, alt), (alt, gold)):  # each one scores itself
        assert score(g_, g_, "polymer", "block")["polymer_full"]
    s, m, _ = with_alts(score(gold, alt, "polymer", "block"), [alt], alt, "polymer", "block")
    assert s["polymer_full"] and m == "alt:1"
    s, m, _ = with_alts(score(gold, gold, "polymer", "block"), [alt], gold, "polymer", "block")
    assert s["polymer_full"] and m == "gold"
    s, m, _ = with_alts(score(gold, other, "polymer", "block"), [alt], other, "polymer", "block")
    assert not s["polymer_full"] and m == "gold"


def test_gold_alt_guards(tmp_path):  # safeguards
    import json, pytest
    from polymer_eval.score import with_alts as _wa
    from polymer_eval.evaluate import bench_alt_sha1, load_alts
    gold = "*CC(*)c1ccccc1 |Sg:n:1,2,3,4,5,6,7,8:n:ht:::|"
    alt = "*CCO* |Sg:n:1,2,3:n:ht:::|"
    s, m, by = _wa(score(gold, alt, "polymer", "homopolymer"), [alt], alt, "polymer", "homopolymer")
    assert m == "alt:1" and "exact=alt:1" in by and "polymer_full=alt:1" in by
    missing = tmp_path / "none.csv"
    assert load_alts(missing) == {}  # dev: a warning only
    with pytest.raises(SystemExit):
        load_alts(missing, bench=True)
    f = tmp_path / "alt.csv"
    head = "id,alt_smiles,decided_by,decided_at,reason\n"
    f.write_text(head + f'BM-0001,"{alt}",author,2026-11-12T10:00:00Z,test\nPS-0001,"{alt}",author,,dev\n', encoding="utf-8")
    fr = tmp_path / "FROZEN.json"
    fr.write_text(json.dumps(dict(frozen_at="2026-11-12T09:00:00Z")), encoding="utf-8")
    with pytest.raises(SystemExit):  # a benchmark alt decided after the freeze
        load_alts(f, frozen_path=fr)
    f.write_text(head + f'BM-0001,"{alt}",author,2026-11-11T10:00:00Z,test\nPS-0001,"{alt}",author,,dev\n', encoding="utf-8")
    import csv as _csv
    sha = bench_alt_sha1(list(_csv.DictReader(open(f, encoding="utf-8"))))
    fr.write_text(json.dumps(dict(frozen_at="2026-11-12T09:00:00Z", gold_alt_bench_sha1=sha)), encoding="utf-8")
    assert set(load_alts(f, bench=True, frozen_path=fr)) == {"BM-0001", "PS-0001"}  # a dev alt without a date is free
    f.write_text(f.read_text(encoding="utf-8") + f'PS-0002,"{alt}",author,,dev\n', encoding="utf-8")
    assert "PS-0002" in load_alts(f, bench=True, frozen_path=fr)  # adding a dev alt keeps the benchmark sha1
    f.write_text(f.read_text(encoding="utf-8").replace("test", "changed"), encoding="utf-8")
    with pytest.raises(SystemExit):
        load_alts(f, bench=True, frozen_path=fr)


def test_small_molecule_fixed_count_written_out():  # benchmark (option 1): small molecules only
    from polymer_eval import polymer as P
    b = "COCCO |Sg:n:1,2,3:3:ht:::|"  # CH3-(OCH2CH2)3-OH
    assert score(b, "COCCOCCOCCO", "small", "")["exact"] and score(b, b, "small", "")["exact"]
    try:
        P.FIXED_COUNT_SMALL = False
        assert not score(b, "COCCOCCOCCO", "small", "")["exact"]
    finally:
        P.FIXED_COUNT_SMALL = True
    dp = "CCOCC |Sg:n:1,2,3:10:ht:::|"  # a polymer with CH3 ends and a DP: unchanged
    assert score(dp, dp, "polymer", "homopolymer")["polymer_full"]


def test_small_molecule_with_two_fixed_counts():  # BM-0283-like: every numbered bracket written out
    lin = r"CC/C=C\C/C=C\CC(=O)O |Sg:n:1:4:ht:::,Sg:n:7:7:ht:::|"  # CH3(CH2)4CH=CHCH2CH=CH(CH2)7COOH
    assert score(lin, r"CCCCC/C=C\C/C=C\CCCCCCCC(=O)O", "small", "")["exact"]
    two = "COCCOC(=O)CSC |Sg:n:1,2,3:3:ht:::,Sg:n:7,8:2:ht:::|"
    assert score(two, "COCCOCCOCCOC(=O)CSCSC", "small", "")["exact"] and score(two, two, "small", "")["exact"]
