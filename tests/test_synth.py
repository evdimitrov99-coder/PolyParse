import json, random, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rdkit import Chem

from polymer_eval import read, same_sru
from synth import generate as G
from synth.library import SRUS


def _plain(smiles):
    m = Chem.MolFromSmiles(smiles)
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
    return Chem.MolToSmiles(m)


def test_labels_round_trip_through_the_metric_reader():
    rng = random.Random(7)
    n_homo = 0
    for _ in range(150):
        m, arch, meta, subs = G.sample(rng)
        for a in m.GetAtoms():
            a.ClearProp("tag")
        cx = Chem.MolToCXSmiles(m, Chem.SmilesWriteParams(), G.CX_FLAGS)
        p = read(cx)
        assert p.ok, cx
        n_sru = sum(1 for g in Chem.GetMolSubstanceGroups(m) if g.GetProp("TYPE") == "SRU")
        assert len(p.srus) == n_sru, cx
        if arch == "homopolymer" and "." not in cx.split(" |")[0] and "r_groups" not in meta:  # salts, R groups: not library units
            n_homo += 1
            # the unit read back from the label is the library unit
            assert any(same_sru(p.srus[0], _plain(s)) for s in SRUS.values() if "." not in s), cx
        if arch == "star":
            assert len(p.srus) == meta["arms"]
    assert n_homo > 20


def test_draw_produces_an_image():
    rng = random.Random(3)
    m, *_ = G.sample(rng)
    img, style = G.draw(m, rng)
    assert img.width >= 32 and "size" in style


def test_lp3_style_labels_and_architecture():
    from polymer_eval.polymer import architecture_of
    from synth import lp3_style
    rng = random.Random(11)
    seen = set()
    for _ in range(60):
        spec, arch = lp3_style.sample_spec(rng)
        p = read(lp3_style.label(spec))
        assert p.ok and p.srus, spec
        if arch != "cyclic":  # a ring is not visible from the string
            assert architecture_of(p) == arch, (arch, lp3_style.label(spec))
        seen.add(arch)
    assert {"homopolymer", "block", "random_alternating", "star", "graft_comb"} <= seen


def test_rdkit_style_architecture():
    from polymer_eval.polymer import architecture_of
    rng = random.Random(5)
    for _ in range(80):
        m, arch, meta, subs = G.sample(rng)
        for a in m.GetAtoms():
            a.ClearProp("tag")
        p = read(Chem.MolToCXSmiles(m, Chem.SmilesWriteParams(), G.CX_FLAGS))
        from polymer_eval.score import arch_class  # block = random_alternating (x / 1-x labels read as a composition)
        assert arch_class(architecture_of(p)) == arch_class(arch), (arch, Chem.MolToCXSmiles(m, Chem.SmilesWriteParams(), G.CX_FLAGS))


def test_crowded_lp3_layout_is_detected():
    from rdkit.Geometry import Point3D
    from synth.lp3_style import crowded
    m = Chem.MolFromSmiles("CCCC")
    m.AddConformer(Chem.Conformer(4), assignId=True)
    for i, (x, y) in enumerate([(0, 0), (1.5, 0), (3.0, 0), (1.6, 0.1)]):  # atom 3 drawn on atom 1
        m.GetConformer().SetAtomPosition(i, Point3D(x, y, 0))
    assert crowded(m)
    for i, (x, y) in enumerate([(0, 0), (1.3, 0.75), (2.6, 0), (3.9, 0.75)]):
        m.GetConformer().SetAtomPosition(i, Point3D(x, y, 0))
    assert not crowded(m)


def test_count_goes_to_the_right_hand_closing_bracket():
    """A unit drawn left to right gets its count at the ']' bracket, also on a star arm pointing left."""
    import numpy as np
    from synth.lp3poly.polymer_drawing import _count_spots
    left_bracket = (True, True, [np.array([0.0, -5]), np.array([0.0, 5])], np.array([0.0, 0]), np.array([-1.0, 0]))
    right_bracket = (True, False, [np.array([20.0, -5]), np.array([20.0, 5])], np.array([20.0, 0]), np.array([1.0, 0]))
    spots = _count_spots([left_bracket, right_bracket], 6.0)
    assert spots and all(x > 20 for x, _ in spots)  # right of ']', never in front of '['
    assert _count_spots([left_bracket], 6.0) == []  # only '[': refused rather than misplaced


def test_junctions_are_chemically_plausible():
    """no O-O or O-S bonds where blocks meet (PGA or PPS arms on an O-ended core)."""
    from synth.chemcheck import junction_problem
    from synth import lp3_style
    m = Chem.MolFromSmiles("CCC(COOCC(=O)O)CO")  # core O bonded to the O head of a PGA unit
    oo = next(b for b in m.GetBonds() if {b.GetBeginAtom().GetSymbol(), b.GetEndAtom().GetSymbol()} == {"O"})
    assert junction_problem(m, oo.GetBeginAtomIdx(), oo.GetEndAtomIdx()) == "O-O bond"
    acyl = Chem.MolFromSmiles("CC(=O)Br")
    assert junction_problem(acyl, 1, 3) == "acyl halide"
    assert junction_problem(Chem.MolFromSmiles("CCOC(=O)C"), 2, 3) is None  # an ester is fine
    rng = random.Random(9)
    for _ in range(40):
        m, *_ = G.sample(rng)
        from synth.chemcheck import tag_junctions
        assert all(junction_problem(m, i, j) is None for i, j in tag_junctions(m))
        spec, arch = lp3_style.sample_spec(rng)
        from synth.lp3poly.polymer_structure import build_chain
        chain = build_chain(spec, collapse=True)
        assert all(junction_problem(chain.mol, a, b) is None for a, b, *_ in chain.links)


def test_new_architectures_are_recognised_from_their_labels():
    """more architectures. Each builder's label reads back as its class
    (a dendrimer is drawn in full, without brackets, so it has no class from the string)."""
    from synth.architectures import BUILDERS
    from polymer_eval.polymer import architecture_of
    for arch, fns in BUILDERS.items():
        for fn in set(fns):
            ok = 0
            for seed in range(30):
                try:
                    m, a, meta, subs = fn(random.Random(seed))
                except ValueError:
                    continue
                for at in m.GetAtoms():
                    at.ClearProp("tag")
                got = architecture_of(read(Chem.MolToCXSmiles(m, Chem.SmilesWriteParams(), G.CX_FLAGS)))
                assert got == (None if meta["subtype"] == "dendrimer" else a), (fn.__name__, got)
                ok += 1
            assert ok >= 5, fn.__name__
