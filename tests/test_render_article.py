import random, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from rdkit import Chem

from synth import generate as G
from synth.render_article import _backbone, brackets, draw_article


def _cross(a, b, p, q):
    """Segment a-b crosses segment p-q."""
    s = lambda u, v, w: np.sign((v[0] - u[0]) * (w[1] - u[1]) - (v[1] - u[1]) * (w[0] - u[0]))
    return s(a, b, p) != s(a, b, q) and s(p, q, a) != s(p, q, b)


def _chain_xy(n):
    xy = np.array([[1.3 * i, 0.75 * (i % 2)] for i in range(n)])
    return xy


def test_adjacent_units_get_separate_brackets_on_the_shared_bond():
    # * - A(1,2) - B(3,4) - * ; bond 2-3 is crossed by both units
    xy = _chain_xy(6)
    srus = [({1, 2}, "x"), ({3, 4}, "y")]
    crossings = [(1, 0, 0), (2, 3, 0), (3, 2, 1), (4, 5, 1)]
    br = brackets(xy, srus, crossings, True, 1.5, random.Random(0))
    on_shared = [b for b in br if set(b["bond"]) == {2, 3}]
    assert len(on_shared) == 2
    x = sorted(b["P"][0] for b in on_shared)
    assert x[1] - x[0] > 0.25 * 1.5  # "][" side by side, not on top of each other


def test_every_bracket_crosses_its_bond_and_spans_the_unit():
    xy = _chain_xy(6)
    xy[2, 1] = 2.0  # a unit atom far above the chain
    srus = [({1, 2, 3, 4}, "n")]
    crossings = [(1, 0, 0), (4, 5, 0)]
    for b in brackets(xy, srus, crossings, True, 1.5, random.Random(1)):
        i, j = b["bond"]
        assert _cross(b["A"], b["B"], xy[i], xy[j])
        assert abs(b["A"][0] - b["B"][0]) < 1e-9  # vertical on a left-right chain
        assert max(b["A"][1], b["B"][1]) > 2.0  # tall enough for the whole unit


def test_backbone_runs_between_open_ends():
    m = Chem.MolFromSmiles("*CC(*)C(=O)NC(C)C")
    assert _backbone(m, [(1, 0, 0), (2, 3, 0)]) == [0, 1, 2, 3]


def test_every_linear_architecture_draws():
    rng = random.Random(4)
    seen = set()
    skipped = tried = 0
    while tried < 120:
        m, arch, meta, subs = G.sample(rng)
        if arch in ("star", "graft_comb"):  # those are drawn in the lp3 style
            continue
        tried += 1
        try:
            img, style = draw_article(m, rng, arch)
        except ValueError:  # no clean place for a bracket or a count: the generator skips these
            skipped += 1
            continue
        assert img.width > 50 and img.height > 30
        seen.add(arch)
    assert {"homopolymer", "block", "random_alternating"} <= seen
    assert skipped < 60


def test_bracket_stops_short_of_other_bonds():
    # chain 0-1-2-3-4-5; a substituent on atom 2 leans to the right over the crossing bond 2-3
    xy = np.vstack([_chain_xy(6), [[3.4, 1.9]]])
    bonds = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (2, 6)]
    srus = [({1, 2, 6}, "n")]
    crossings = [(1, 0, 0), (2, 3, 0)]
    for b in brackets(xy, srus, crossings, True, 1.5, random.Random(2), bonds, labelled=[(6, 0.6)]):
        for u, v in bonds:
            if {u, v} != set(b["bond"]):
                assert not _cross(b["A"], b["B"], xy[u], xy[v]), (b, u, v)


def test_both_brackets_of_a_unit_are_the_same_size():
    """one bracket was longer than the other."""
    xy = _chain_xy(6)
    xy[4, 1] = 2.2  # a tall atom near the right bracket only
    srus = [({1, 2, 3, 4}, "n")]
    crossings = [(1, 0, 0), (4, 5, 0)]
    bonds = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]
    br = brackets(xy, srus, crossings, True, 1.5, random.Random(0), bonds, labelled=[])
    tops = {round(max(b["A"][1], b["B"][1]), 6) for b in br}
    bottoms = {round(min(b["A"][1], b["B"][1]), 6) for b in br}
    assert len(tops) == 1 and len(bottoms) == 1


def test_lp3_brackets_of_a_unit_are_the_same_size():
    import re
    import synth.lp3poly.polymer_drawing as pd
    from synth import lp3_style
    rng = random.Random(8)
    checked = 0
    for _ in range(30):
        spec, arch = lp3_style.sample_spec(rng)
        if arch != "homopolymer":
            continue
        try:
            svg = pd.polymer_svg(spec, scale=1.0)
        except ValueError:
            continue
        lens = []
        for d in re.findall(r'<path d="([^"]+)"[^>]*class="poly-mark"', svg):
            pts = [tuple(map(float, q)) for q in re.findall(r"(-?[\d.]+),(-?[\d.]+)", d)]
            if len(pts) == 4:  # a bracket: serif, spine, serif
                lens.append(round(np.hypot(pts[2][0] - pts[1][0], pts[2][1] - pts[1][1]), 1))
        if len(lens) == 2:
            assert abs(lens[0] - lens[1]) <= 0.2, lens
            checked += 1
    assert checked >= 3
