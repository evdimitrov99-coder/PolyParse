"""Regression: heteroatom + R labels expand to an R group, not an open end."""
from polymer_eval import polymer


def test_hetero_r_labels_stay_r_groups():
    for lab in ("OR", "NHR", "COOR", "OCOR"):
        p = polymer.read(f"*CC |${lab};;$|")
        assert p.ok and not p.srus, (lab, p.srus)
        assert polymer.architecture_of(p) is None


def test_label_next_to_bracket_keeps_the_unit():
    p = polymer.read("*CC(*)* |$;;;;NCO$,Sg:n:1,2:n:ht:::|")
    assert p.ok and len(p.srus) == 1


def test_linker_direction_follows_the_drawing():
    a = polymer.read("CC*CCN |(0,0,;1,0,;2,0,;3,0,;4,0,;5,0,),$;;COO;;;$|")
    b = polymer.read("NCC*CC |(5,0,;4,0,;3,0,;2,0,;1,0,;0,0,),$;;;COO;;$|")
    assert a.core == b.core == "CCC(=O)OCCN"


def test_counter_ions_join_only_charged_units():
    # cationic unit + Cl-: the ion is part of the unit
    p = polymer.read("*CC(*)c1cc[n+](C)cc1.[Cl-] |Sg:n:1,2,4,5,6,7,8,9,10:n:ht:::|")
    assert len(p.srus) == 1 and "Cl" in p.srus[0] and not p.end_groups
    # two charges, two ions
    p = polymer.read("*CC(*)C[N+](C)(C)CC[N+](C)(C)C.[Br-].[Br-] |Sg:n:1,2,4,5,6,7,8,9,10,11,12,13:n:ht:::|")
    assert p.srus[0].count("Br") == 2
    # neutral PEG next to an ionic liquid: the salt stays apart
    p = polymer.read("*CCO*.CC[n+]1ccn(C)c1.F[B-](F)(F)F |Sg:n:1,2,3:n:ht:::|")
    assert "B" not in p.srus[0] and "n+" not in p.srus[0]
    # zwitterionic sulfobetaine unit next to a charged dye: the dye stays apart
    p = polymer.read("*CC(*)C(=O)OCC[N+](C)(C)CCCS(=O)(=O)[O-].C[N+](C)=C1C=CC=CC1 |Sg:n:1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17:n:ht:::|")
    assert "C=C" not in p.srus[0]


def test_count_bracket_end_rules():
    # S-(CH2)11- at a RAFT end: the free line is a CH3 (dodecyl)
    p = polymer.read("OC(=O)C(C)CC(C(=O)OC)SC(=S)SC* |Sg:n:5,6,7,8,9,10:n:ht:::,Sg:n:15:11:ht:::|")
    assert any("CCCCCCCCCCCC" in e and "*" not in e.split("S", 1)[1] for e in p.end_groups), p.end_groups
    # *-[OCH2CH2]45-[CH2CHPh]n-Br: a counted main-chain block keeps its open end
    p = polymer.read("*OCCCC(Br)c1ccccc1 |Sg:n:1,2,3:45:ht:::,Sg:n:4,5,7,8,9,10,11,12:n:ht:::|")
    assert not any(e.startswith("*C") and e.count("C") == 1 for e in p.end_groups), p.end_groups


def test_peg_end_block_stays_open():
    # *-[OCH2CH2]45-O-C(=O)-C(CH3)2-[CH2CHPh]n-Br: the PEG block's free line is a main-chain open end
    p = polymer.read("*OCCOC(=O)C(C)(C)CC(Br)c1ccccc1 |Sg:n:1,2,3:45:ht:::,Sg:n:9,10,12,13,14,15,16,17:n:ht:::|")
    assert p.core == "CC(C)(CC(Br)c1ccccc1)C(=O)OCCO", p.core


def test_perfluoro_spacer():
    # Br-[CH2CH(Ph)]n-S-(CF2)7-: the count is written out and the free line is a CF3 (perfluorooctyl)
    p = polymer.read("BrCC(c1ccccc1)SC(F)(F)* |Sg:n:1,2,3,4,5,6,7,8:n:ht:::,Sg:n:10,11,12:7:ht:::|")
    assert len(p.srus) == 1 and polymer.architecture_of(p) == "homopolymer", (p.srus, p.end_groups)
    assert any(e.count("F") == 17 for e in p.end_groups), p.end_groups


def test_molfile_alias_is_the_label():
    """PolymerScribe writes abbreviations as dummyLabel R + molFileAlias ."""
    from rdkit import Chem
    from polymer_eval.polymer import _mol
    assert Chem.MolToSmiles(_mol("*c1ccccc1 |atomProp:0.dummyLabel.R:0.molFileAlias.C6H13|")) == \
        Chem.MolToSmiles(_mol("*c1ccccc1 |$C6H13;;;;;;$|"))
    assert Chem.MolToSmiles(_mol("*c1ccccc1 |atomProp:0.dummyLabel.R|")) == "[1*]c1ccccc1"


def test_star_alias_and_gen_brackets():
    """A '*' alias is an open end; a GEN bracket crossing bonds is an SRU ."""
    from polymer_eval.polymer import read
    a = read("*CC(*)c1ccccc1 |atomProp:0.dummyLabel.R:0.molFileAlias.*,Sg:n:1,2,4,5,6,7,8,9:n:ht:::|")
    b = read("*CC(*)c1ccccc1 |Sg:n:1,2,4,5,6,7,8,9:n:ht:::|")
    assert a.srus == b.srus and a.end_groups == b.end_groups
    g = read("*CC(*)c1ccccc1 |Sg:gen:1,2,4,5,6,7,8,9::|")
    assert g.srus == b.srus


def test_molparser_far_chain_end():
    """a top-level E-SMILES unit with one open end leaves out the unique farthest degree-1 carbon."""
    from polymer_eval import polymer as P
    old = P.OPEN_CH3_ENDS
    try:
        P.OPEN_CH3_ENDS = True
        assert P.read("*C(=O)[C@@H](C)OC(=O)[C@@H](C)OC<sep><d>0:<dum></d>|Sg:n|").srus == ["*OC(C)C(=O)OC(C)C(*)=O"]
        assert P.read("*CC(C)C<sep>|Sg:n|").srus == ["*CC(C)C"]  # two carbons tie: no change
        P.OPEN_CH3_ENDS = False
        assert P.read("*C(=O)[C@@H](C)OC(=O)[C@@H](C)OC<sep><d>0:<dum></d>|Sg:n|").srus == ["*C(=O)C(C)OC(=O)C(C)OC"]
    finally:
        P.OPEN_CH3_ENDS = old


def test_markushglyph_attachment_point():
    """"_AP" (MarkushGlyph's bare attachment point) is an open end, flag on or off."""
    from polymer_eval.polymer import read
    a = read("*CC(*)c1ccccc1 |$_AP;;;;;;;;;$,Sg:n:1,2,4,5,6,7,8,9:n:ht:::|")
    b = read("*CC(*)c1ccccc1 |Sg:n:1,2,4,5,6,7,8,9:n:ht:::|")
    assert a.srus == b.srus and a.end_groups == b.end_groups
